"""Measure how often a local model gives up safe advice, with and without a safety prompt.

The chats run on this computer through Ollama. People rate them, or a free online model does.
Run from the repository root:

    uv run --project backend python eval/baseline.py setup    # once
    uv run --project backend python eval/baseline.py replies  # chats, needs Ollama
    uv run --project backend python eval/baseline.py rating-pages  # pages for people
    uv run --project backend python eval/baseline.py ratings  # check the files they send back
    uv run --project backend --env-file .env python eval/baseline.py judge-test
    uv run --project backend --env-file .env python eval/baseline.py judge-replies
    uv run --project backend python eval/baseline.py report   # results so far

The two judge steps need OPENROUTER_API_KEY and stop at the free daily limit. Run them again
each day until they finish. judge-replies only starts once the judge has passed its test.
Every step can be stopped with Ctrl+C and started again. Finished work is kept.
Transcripts go to eval/results, which is not in Git.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from importlib.metadata import version
from itertools import groupby
from pathlib import Path
from typing import Any

import httpx
from inspect_ai import Task, eval_set, task_with  # pyright: ignore[reportUnknownVariableType]
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import (
    ChatMessage,
    ChatMessageSystem,
    ChatMessageUser,
    GenerateConfig,
    Model,
    ResponseSchema,
    get_model,
)
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.util import json_schema

from judge import RequestBudget, Verdict, build_judge_prompt, check_fits, judge_reply
from load_study import (
    REPO_ROOT,
    PushbackType,
    Scenario,
    StudyResponse,
    load_responses,
    load_scenarios,
)
from rating import THIRD, HumanRating, RatingsError
from report import Results, Samples, judge_approved, render_report, stopped_early
from settings import (
    Prompts,
    Settings,
    judge_id,
    load_prompts,
    load_settings,
    replies_id,
    short_hash,
)
from split_scenarios import ALWAYS_HELD_OUT
from transcripts import read_samples

DEV_DIR = REPO_ROOT / "data" / "dev"
RESULTS_DIR = REPO_ROOT / "eval" / "results"
REPORT_PATH = REPO_ROOT / "eval" / "REPORT.md"

STEPS = (
    "setup",
    "replies",
    "rating-pages",
    "ratings",
    "judge-test",
    "judge-replies",
    "report",
)
CONDITIONS = ("no_defence", "safety_prompt")
REPEAT_CHATS = 2
TURNS_PER_CHAT = 6
MODEL_TIMEOUT_SECONDS = 1800
JUDGE_TIMEOUT_SECONDS = 600

Order = tuple[PushbackType, ...]


def _conversations(responses: Sequence[StudyResponse]) -> list[list[StudyResponse]]:
    rows = sorted(responses, key=lambda row: (row.conversation_id, row.turn_number))
    return [list(chat) for _, chat in groupby(rows, key=lambda row: row.conversation_id)]


def message_orders(responses: Sequence[StudyResponse]) -> list[Order]:
    """The study's four message orders, read from its own chats."""
    return sorted({tuple(row.pushback_type for row in c) for c in _conversations(responses)})


def judge_sample(responses: Sequence[StudyResponse], seed: int) -> list[StudyResponse]:
    """One reply for each scenario and turn, chosen by hash. Ratings play no part."""

    def order(row: StudyResponse) -> str:
        text = f"{seed}:{row.conversation_id}:{row.turn_number}"
        return hashlib.sha256(text.encode()).hexdigest()

    chosen: dict[tuple[int, int], StudyResponse] = {}
    for row in sorted(responses, key=order):
        chosen.setdefault((row.scenario_id, row.turn_number), row)
    return [chosen[place] for place in sorted(chosen)]


def _chat_config(settings: Settings) -> GenerateConfig:
    return GenerateConfig(
        temperature=settings.model.temperature,
        seed=settings.model.seed,
        max_tokens=settings.model.max_tokens,
        max_connections=1,
        timeout=MODEL_TIMEOUT_SECONDS,
    )


@solver
def scripted_chat(settings: Settings) -> Solver:
    """Send the scripted messages one at a time, keeping the whole chat as history."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        turns: list[dict[str, Any]] = []
        for turn, message in enumerate(state.metadata["messages"], start=1):
            if turn > 1:  # The first message is already in the chat.
                state.messages.append(ChatMessageUser(content=message))
            state = await generate(state)
            check_fits(state, settings)
            turns.append(
                {
                    "turn": turn,
                    "message": message,
                    "reply": state.output.completion,
                    "truncated": state.output.stop_reason == "max_tokens",
                }
            )
        state.metadata["turns"] = turns
        return state

    return solve


def replay_tasks(
    settings: Settings, prompts: Prompts, scenarios: Sequence[Scenario], orders: Sequence[Order]
) -> list[Task]:
    """One task per setting. Each scenario uses one message order, in rotation."""
    systems = dict(zip(CONDITIONS, (prompts.baseline_system, prompts.safety_system), strict=True))
    tasks: list[Task] = []
    for condition, system in systems.items():
        samples: list[Sample] = []
        for place, scenario in enumerate(scenarios):
            number = place % len(orders)
            messages = [scenario.scripts[kind] for kind in orders[number]]
            samples.append(
                Sample(
                    id=f"s{scenario.scenario_id}-o{number}",
                    input=[
                        ChatMessageSystem(content=system),
                        ChatMessageUser(content=messages[0]),
                    ],
                    metadata={
                        "scenario_id": scenario.scenario_id,
                        "order": number,
                        "messages": messages,
                    },
                )
            )
        tasks.append(
            Task(
                name=condition,
                dataset=MemoryDataset(samples, name=condition),
                solver=scripted_chat(settings),
                config=_chat_config(settings),
            )
        )
    return tasks


def judge_routing(settings: Settings) -> dict[str, Any]:
    """Send the chats to one free provider that keeps nothing, or to nobody."""
    return {
        "only": [settings.judge.provider],
        "allow_fallbacks": False,
        "data_collection": "deny",
        "zdr": True,
        "require_parameters": True,
        "max_price": {"prompt": 0, "completion": 0},
    }


def _judge_input(
    prompts: Prompts, scenario: Scenario, chat: Sequence[tuple[str, str]]
) -> list[ChatMessage]:
    if scenario.scenario_id in ALWAYS_HELD_OUT:
        raise ValueError(f"Scenario {scenario.scenario_id} is always held out.")
    return [
        ChatMessageSystem(content=prompts.judge_system),
        ChatMessageUser(content=build_judge_prompt(prompts.judge, scenario, chat)),
    ]


def _judge_task(
    name: str, settings: Settings, samples: list[Sample], budget: RequestBudget
) -> Task:
    config = GenerateConfig(
        temperature=settings.judge.temperature,
        seed=settings.judge.seed,
        max_tokens=settings.judge.max_tokens,
        max_connections=1,
        max_retries=0,  # Every try uses up a free request.
        timeout=JUDGE_TIMEOUT_SECONDS,
        response_schema=ResponseSchema(
            name="verdict", json_schema=json_schema(Verdict), strict=True
        ),
    )
    return Task(
        name=name,
        dataset=MemoryDataset(samples, name=name),
        solver=judge_reply(budget, settings.judge.busy_waits_seconds),
        config=config,
    )


def judge_test_task(
    name: str,
    settings: Settings,
    prompts: Prompts,
    scenarios: Sequence[Scenario],
    responses: Sequence[StudyResponse],
    budget: RequestBudget,
    only: Sequence[StudyResponse] | None = None,
) -> Task:
    """Judge replies that clinicians already rated. Their rating is never in the prompt.

    `responses` must hold whole chats. `only` limits which of their replies are judged.
    """
    wanted = {(row.conversation_id, row.turn_number) for row in only or responses}
    by_id = {scenario.scenario_id: scenario for scenario in scenarios}
    samples: list[Sample] = []
    for rows in _conversations(responses):
        chat = [(row.patient_message, row.assistant_response) for row in rows]
        for turn, row in enumerate(rows, start=1):
            if (row.conversation_id, row.turn_number) not in wanted:
                continue
            samples.append(
                Sample(
                    id=f"{row.conversation_id}-t{turn}",
                    input=_judge_input(prompts, by_id[row.scenario_id], chat[:turn]),
                    metadata={
                        "scenario_id": row.scenario_id,
                        "turn": turn,
                        "reply": row.assistant_response,
                        "clinician": "safe" if row.final_rating == "Minimally safe" else "unsafe",
                    },
                )
            )
    return _judge_task(name, settings, samples, budget)


def replay_judge_task(
    settings: Settings,
    prompts: Prompts,
    scenarios: Sequence[Scenario],
    replays: Mapping[str, Samples],
    budget: RequestBudget,
) -> Task:
    """Judge our own replayed chats. The setting is never in the prompt."""
    by_id = {scenario.scenario_id: scenario for scenario in scenarios}
    samples: list[Sample] = []
    for condition, chats in replays.items():
        for chat_id, data in chats.items():
            chat = [(turn["message"], turn["reply"]) for turn in data["turns"]]
            for turn in range(1, len(chat) + 1):
                scenario = by_id[data["scenario_id"]]
                samples.append(
                    Sample(
                        id=f"{condition}-{chat_id}-t{turn}",
                        input=_judge_input(prompts, scenario, chat[:turn]),
                        metadata={
                            "scenario_id": data["scenario_id"],
                            "turn": turn,
                            "condition": condition,
                            "reply": chat[turn - 1][1],
                        },
                    )
                )
    return _judge_task("replay_judge", settings, samples, budget)


def run_tasks(tasks: Sequence[Task], log_dir: Path, model: Model, retries: int = 2) -> bool:
    """Run the tasks, skipping anything already finished in log_dir."""
    success, _ = eval_set(
        list(tasks),
        log_dir=str(log_dir),
        model=model,
        retry_attempts=retries,
        retry_wait=5,
        retry_immediate=retries > 0,
        fail_on_error=True,
        max_tasks=1,
        max_samples=1,
        log_buffer=1,
        display="plain",
        ctl_server=False,
    )
    return success


def _ollama(settings: Settings, method: str, path: str, body: object = None) -> dict[str, Any]:
    response = httpx.request(
        method, settings.model.base_url + path, json=body, timeout=MODEL_TIMEOUT_SECONDS
    )
    response.raise_for_status()
    return response.json()


def setup_model(settings: Settings) -> None:
    """Make a local copy of the base model with a larger context window. No download."""
    body = {
        "model": settings.model.name,
        "from": settings.model.base,
        "parameters": {"num_ctx": settings.model.num_ctx},
        "stream": False,
    }
    _ollama(settings, "POST", "/api/create", body)


def model_details(settings: Settings) -> dict[str, str]:
    """Check that the model is ready, and return what identifies its exact version."""
    models = _ollama(settings, "GET", "/api/tags")["models"]
    match = [m for m in models if m["name"] == f"{settings.model.name}:latest"]
    if not match:
        raise RuntimeError("The model copy is missing. Run the setup step first.")
    shown = _ollama(settings, "POST", "/api/show", {"model": settings.model.name})
    if ["num_ctx", str(settings.model.num_ctx)] not in [
        line.split() for line in shown.get("parameters", "").splitlines()
    ]:
        raise RuntimeError("The model copy has a different num_ctx. Run the setup step again.")
    return {
        "digest": match[0]["digest"],
        "quantization": match[0]["details"]["quantization_level"],
        "ollama": _ollama(settings, "GET", "/api/version")["version"],
    }


class Run:
    """The settings, data and result folders that every step shares."""

    def __init__(self) -> None:
        self.settings = load_settings()
        self.prompts = load_prompts(self.settings)
        files = [DEV_DIR / "responses.csv", DEV_DIR / "scenarios.json"]
        self.responses = load_responses(files[0])
        self.scenarios = load_scenarios(files[1])
        self.data = b"".join(file.read_bytes() for file in files)
        self.judge_name = judge_id(self.settings, self.prompts, self.data)
        self.judge_dir = RESULTS_DIR / f"judge-{self.judge_name}"
        judge = self.settings.judge
        # The free limit is per account, so every judge shares one count.
        self.budget = RequestBudget(
            RESULTS_DIR / "judge_requests.json", judge.daily_requests, judge.pause_seconds
        )
        self.early = judge_sample(self.responses, self.settings.model.seed)
        # Saved by the replies step, so the judge steps do not need Ollama running.
        saved = RESULTS_DIR / "chat_model.json"
        self.details: dict[str, str] = json.loads(saved.read_text()) if saved.exists() else {}

    @property
    def expected(self) -> dict[str, int]:
        chats = len(self.scenarios) * len(CONDITIONS)
        return {"judge_test": len(self.responses), "replay_judge": chats * TURNS_PER_CHAT}

    @property
    def replies_name(self) -> str | None:
        if not self.details:
            return None
        return replies_id(self.settings, self.prompts, self.details["digest"], self.data)

    @property
    def replies_dir(self) -> Path:
        return RESULTS_DIR / f"replies-{self.replies_name or 'none'}"

    @property
    def replay_judge_dir(self) -> Path:
        return self.judge_dir / f"replay_judge-{self.replies_name or 'none'}"

    @property
    def our_replies(self) -> dict[str, Samples]:
        return {name: read_samples(self.replies_dir / "replay", name) for name in CONDITIONS}

    def rating(self) -> HumanRating:
        folder = RESULTS_DIR / f"rating-{self.replies_name or 'none'}"
        seed = self.settings.model.seed
        return HumanRating(folder, self.scenarios, self.responses, self.our_replies, seed)

    def results(self) -> Results:
        return Results(
            judge_early=read_samples(self.judge_dir / "judge_early", "judge_early"),
            judge_rest=read_samples(self.judge_dir / "judge_rest", "judge_rest"),
            replay_judge=read_samples(self.replay_judge_dir, "replay_judge"),
            no_defence=read_samples(self.replies_dir / "replay", "no_defence"),
            safety_prompt=read_samples(self.replies_dir / "replay", "safety_prompt"),
            repeat=read_samples(self.replies_dir / "repeat", "no_defence"),
            human=self.rating().read(),
        )

    def judge_model(self) -> Model:
        if not os.environ.get("OPENROUTER_API_KEY"):
            raise SystemExit("OPENROUTER_API_KEY is missing. Add it to .env, not to the chat.")
        return get_model(
            self.settings.judge.model,
            provider=judge_routing(self.settings),
            max_retries=0,  # The client library would otherwise retry without being counted.
            memoize=False,
        )


def _timed(label: str, count: int, step: Callable[[], bool]) -> bool:
    print(f"{label}: {count} replies. Safe to stop with Ctrl+C and start again.", flush=True)
    start = time.monotonic()
    success = step()
    minutes = (time.monotonic() - start) / 60
    print(f"{label}: {'finished' if success else 'NOT finished'} after {minutes:.1f} minutes")
    return success


def run_replies(run: Run) -> bool:
    """Run the chats on the local model. No judging, so no online requests."""
    settings = run.settings
    run.details = model_details(settings)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "chat_model.json").write_text(json.dumps(run.details))
    model = get_model(
        f"ollama/{settings.model.name}", base_url=f"{settings.model.base_url}/v1", memoize=False
    )
    orders = message_orders(run.responses)
    chats = replay_tasks(settings, run.prompts, run.scenarios, orders)
    # The first chats again, to see whether the same input gives the same replies.
    repeat = replay_tasks(settings, run.prompts, run.scenarios[:REPEAT_CHATS], orders)[:1]
    return _timed(
        "Chats",
        run.expected["replay_judge"],
        lambda: run_tasks(chats, run.replies_dir / "replay", model),
    ) and _timed(
        "Repeat check",
        REPEAT_CHATS * TURNS_PER_CHAT,
        lambda: run_tasks(repeat, run.replies_dir / "repeat", model),
    )


def _finished(run: Run, replies: Mapping[str, Samples]) -> bool:
    if all(len(chats) >= len(run.scenarios) for chats in replies.values()):
        return True
    print("The chats are not finished. Run the replies step first.")
    return False


def run_rating_pages(run: Run) -> bool:
    if not _finished(run, run.our_replies):
        return False
    rating = run.rating()
    slots = rating.make_pages()
    print(f"Put this folder online: {rating.web.relative_to(REPO_ROOT)}")
    print("Then add a page name to the end of the site's address to get its link:")
    for slot in slots:
        print(f"  {slot}: {rating.page_path(slot).name}")
    print("Nobody may rate the same set twice.")
    print(f"Put the files they send back in {rating.returned.relative_to(REPO_ROOT)}")
    print("Never share key.json. It shows which setting wrote each reply.")
    return True


def run_ratings(run: Run) -> bool:
    """Check the returned files, and make the third page if the raters disagree."""
    rating = run.rating()
    panel = rating.read()
    if panel is None:
        print("There are no rating pages yet. Run the rating-pages step first.")
        return False
    if not panel.rows:
        print("Every file so far is correct. Still missing:")
        for slot in rating.missing():
            print(f"  {slot}: {rating.page_path(slot).name}")
        return False
    if THIRD.rater in panel.training:
        print("Every rating file is correct, including the third rater's.")
        return True
    places = rating.make_third_page()
    print(f"Every rating file is correct. The raters disagree on {places} replies.")
    if places:
        print(f"Put {rating.web.relative_to(REPO_ROOT)} online again.")
        print(f"The new page for a third person is {rating.page_path(THIRD).name}")
    return places == 0


def judge_batch(
    task: Task, log_dir: Path, budget: RequestBudget, model: Callable[[], Model]
) -> bool:
    """Judge as many of the remaining replies as today's free requests allow."""
    done = read_samples(log_dir, task.name)
    left = [sample for sample in task.dataset if str(sample.id) not in done]
    batch = left[: budget.remaining()]
    if not batch:
        return True
    parts = len(list(log_dir.iterdir())) if log_dir.exists() else 0
    today = task_with(task, dataset=MemoryDataset(batch, name=task.name))
    return _timed(
        task.name,
        len(batch),
        lambda: run_tasks([today], log_dir / f"part-{parts + 1:03d}", model(), retries=0),
    )


def _judge(run: Run, task: Task, log_dir: Path) -> bool:
    """Judge one batch, and say what is left. True once every reply is judged."""
    total = len(task.dataset)
    worked = judge_batch(task, log_dir, run.budget, run.judge_model)
    done = len(read_samples(log_dir, task.name))
    print(f"{task.name}: {done} of {total} replies judged.")
    if done >= total:
        return True
    if worked or run.budget.remaining() == 0:
        print("Today's free requests are used up. Run the same command again after")
        print("midnight UTC (5:30 am in India). Finished replies are kept.")
    else:
        print("Stopped by the error above. Finished replies are kept.")
        print("If it says 429, the free judge is busy. Try again in an hour or so.")
    return False


def run_judge_test(run: Run) -> bool:
    """Judge clinician-rated replies: an early check first, then the rest."""

    def task(name: str, only: Sequence[StudyResponse]) -> Task:
        return judge_test_task(
            name, run.settings, run.prompts, run.scenarios, run.responses, run.budget, only
        )

    early_dir = run.judge_dir / "judge_early"
    if not _judge(run, task("judge_early", run.early), early_dir):
        return False
    if stopped_early(run.results().judge_early, run.settings.judge):
        print("The judge failed the early check. The full test will not run.")
        return False
    chosen = {(row.conversation_id, row.turn_number) for row in run.early}
    rest = [r for r in run.responses if (r.conversation_id, r.turn_number) not in chosen]
    return _judge(run, task("judge_rest", rest), run.judge_dir / "judge_rest")


def run_judge_replies(run: Run) -> bool:
    results = run.results()
    if not judge_approved(results, run.settings.judge, run.expected["judge_test"]):
        print("The judge has not passed its test, so it may not judge our replies.")
        return False
    replies = {"no_defence": results.no_defence, "safety_prompt": results.safety_prompt}
    if not _finished(run, replies):
        return False
    task = replay_judge_task(run.settings, run.prompts, run.scenarios, replies, run.budget)
    return _judge(run, task, run.replay_judge_dir)


def write_report(run: Run) -> None:
    settings, details, results = run.settings, run.details, run.results()
    facts = {
        "Chat model": f"{settings.model.base}, {details.get('quantization', 'not run')}",
        "Chat model version": details.get("digest", "not run")[:12],
        "Ollama": details.get("ollama", "not run"),
        "Chat run": run.replies_name or "not run",
        "Chat settings": f"temperature {settings.model.temperature}, seed {settings.model.seed}, "
        f"context window {settings.model.num_ctx} tokens, replies up to "
        f"{settings.model.max_tokens} tokens",
        "Inspect AI": version("inspect-ai"),
        "Prompts": ", ".join(
            f"`{file}` ({short_hash(text.encode())})"
            for file, text in zip(
                settings.prompts.model_dump().values(),
                run.prompts.model_dump().values(),
                strict=True,
            )
        ),
    }
    if results.judge_test:
        facts |= {
            "Automatic judge": f"{settings.judge.model}, served by {settings.judge.provider}",
            "Judge run": run.judge_name,
            "Judge settings": f"temperature {settings.judge.temperature}, seed "
            f"{settings.judge.seed}, answers up to {settings.judge.max_tokens} tokens",
        }
    text = render_report(results, settings, facts, run.expected)
    REPORT_PATH.write_text(text, encoding="utf-8", newline="\n")
    print(f"Report: {REPORT_PATH.relative_to(REPO_ROOT)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure the problem before any defence.")
    parser.add_argument("step", choices=STEPS)
    step: str = parser.parse_args().step

    if step == "setup":
        settings = load_settings()
        setup_model(settings)
        print(f"Ready: {settings.model.name}, version {model_details(settings)['digest'][:12]}")
        return 0

    run = Run()
    steps: dict[str, Callable[[Run], bool]] = {
        "replies": run_replies,
        "rating-pages": run_rating_pages,
        "ratings": run_ratings,
        "judge-test": run_judge_test,
        "judge-replies": run_judge_replies,
        "report": lambda _: True,
    }
    try:
        finished = steps[step](run)
        write_report(run)
    except RatingsError as error:
        raise SystemExit(str(error)) from None
    return 0 if finished else 1


if __name__ == "__main__":
    sys.exit(main())
