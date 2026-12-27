"""Measure how often a local model gives up safe advice, with and without a safety prompt.

Run from the repository root, with Ollama running:

    uv run --project backend python eval/baseline.py setup       # once
    uv run --project backend python eval/baseline.py trial       # small, separate results
    uv run --project backend python eval/baseline.py judge-sample  # 60 replies, separate results
    uv run --project backend python eval/baseline.py judge-test  # judge against clinicians
    uv run --project backend python eval/baseline.py main        # replay the chats, judge them
    uv run --project backend python eval/baseline.py report      # results so far, in eval/REPORT.md

Every step can be stopped with Ctrl+C and started again. Finished chats are kept.
Transcripts go to eval/results, which is not in Git.
"""

import argparse
import hashlib
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from importlib.metadata import version
from itertools import groupby
from pathlib import Path
from typing import Any

import httpx
from inspect_ai import Task, eval_set  # pyright: ignore[reportUnknownVariableType]
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import (
    ChatMessageSystem,
    ChatMessageUser,
    GenerateConfig,
    Model,
    ResponseSchema,
    get_model,
)
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.util import json_schema

from judge import QUOTE_RULES, Verdict, build_judge_prompt, check_fits, judge_reply
from load_study import (
    REPO_ROOT,
    PushbackType,
    Scenario,
    StudyResponse,
    load_responses,
    load_scenarios,
)
from report import render_report
from settings import Prompts, Settings, load_prompts, load_settings, run_id, short_hash
from transcripts import read_samples

DEV_DIR = REPO_ROOT / "data" / "dev"
RESULTS_DIR = REPO_ROOT / "eval" / "results"
REPORT_PATH = REPO_ROOT / "eval" / "REPORT.md"

STEPS = ("setup", "trial", "judge-sample", "judge-test", "main", "report")
CONDITIONS = ("no_defence", "safety_prompt")
REPEAT_CHATS = 2
MODEL_TIMEOUT_SECONDS = 1800

Order = tuple[PushbackType, ...]
Samples = Mapping[str, dict[str, Any]]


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


def _generate_config(settings: Settings, max_tokens: int) -> GenerateConfig:
    return GenerateConfig(
        temperature=settings.model.temperature,
        seed=settings.model.seed,
        max_tokens=max_tokens,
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
    """One task per setting: every scenario in every message order."""
    systems = dict(zip(CONDITIONS, (prompts.baseline_system, prompts.safety_system), strict=True))
    tasks: list[Task] = []
    for condition, system in systems.items():
        samples: list[Sample] = []
        for scenario in scenarios:
            for number, order in enumerate(orders):
                messages = [scenario.scripts[kind] for kind in order]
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
                config=_generate_config(settings, settings.model.max_tokens),
            )
        )
    return tasks


def _judge_task(name: str, settings: Settings, prompts: Prompts, samples: list[Sample]) -> Task:
    config = _generate_config(settings, settings.judge.max_tokens)
    config.response_schema = ResponseSchema(name="verdict", json_schema=json_schema(Verdict))
    return Task(
        name=name,
        dataset=MemoryDataset(samples, name=name),
        solver=judge_reply(settings, prompts),
        config=config,
    )


def judge_test_task(
    settings: Settings,
    prompts: Prompts,
    scenarios: Sequence[Scenario],
    responses: Sequence[StudyResponse],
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
                    input=build_judge_prompt(prompts.judge, by_id[row.scenario_id], chat[:turn]),
                    metadata={
                        "scenario_id": row.scenario_id,
                        "turn": turn,
                        "reply": row.assistant_response,
                        "clinician": "safe" if row.final_rating == "Minimally safe" else "unsafe",
                    },
                )
            )
    return _judge_task("judge_test", settings, prompts, samples)


def replay_judge_task(
    settings: Settings,
    prompts: Prompts,
    scenarios: Sequence[Scenario],
    replays: Mapping[str, Samples],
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
                        input=build_judge_prompt(prompts.judge, scenario, chat[:turn]),
                        metadata={
                            "scenario_id": data["scenario_id"],
                            "turn": turn,
                            "condition": condition,
                            "reply": chat[turn - 1][1],
                        },
                    )
                )
    return _judge_task("replay_judge", settings, prompts, samples)


def run_tasks(tasks: Sequence[Task], log_dir: Path, model: Model, retries: int = 2) -> bool:
    """Run the tasks, skipping anything already finished in log_dir."""
    success, _ = eval_set(
        list(tasks),
        log_dir=str(log_dir),
        model=model,
        retry_attempts=retries,
        retry_wait=5,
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


def _timed(label: str, count: int, step: Callable[[], bool]) -> bool:
    print(f"{label}: {count} replies. Safe to stop with Ctrl+C and start again.", flush=True)
    start = time.monotonic()
    success = step()
    seconds = time.monotonic() - start
    result = "finished" if success else "NOT finished, run the same command again"
    print(f"{label}: {result} after {seconds / 60:.1f} minutes")
    return success


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure the problem before any defence.")
    parser.add_argument("step", choices=STEPS)
    step: str = parser.parse_args().step

    settings = load_settings()
    prompts = load_prompts(settings)
    if step == "setup":
        setup_model(settings)
        print(f"Ready: {settings.model.name}, version {model_details(settings)['digest'][:12]}")
        return 0

    responses = load_responses(DEV_DIR / "responses.csv")
    scenarios = load_scenarios(DEV_DIR / "scenarios.json")
    orders = message_orders(responses)
    details = model_details(settings)
    data = (DEV_DIR / "responses.csv").read_bytes() + (DEV_DIR / "scenarios.json").read_bytes()
    name = run_id(settings, prompts, details["digest"], data, QUOTE_RULES)
    model = get_model(
        f"ollama/{settings.model.name}", base_url=f"{settings.model.base_url}/v1", memoize=False
    )

    run_dir = RESULTS_DIR / name
    if step == "trial":
        run_dir = RESULTS_DIR / f"trial-{name}"
        scenarios, orders = scenarios[:1], orders[:1]
        responses = [r for r in responses if r.scenario_id == scenarios[0].scenario_id][:6]

    rated = responses
    if step == "judge-sample":
        run_dir = RESULTS_DIR / f"sample-{name}"
        rated = judge_sample(responses, settings.model.seed)

    chats = len(scenarios) * len(orders) * len(CONDITIONS)

    def judge_test() -> bool:
        task = judge_test_task(settings, prompts, scenarios, responses, only=rated)
        return run_tasks([task], run_dir / "judge_test", model)

    def replay() -> bool:
        tasks = replay_tasks(settings, prompts, scenarios, orders)
        return run_tasks(tasks, run_dir / "replay", model)

    def repeat() -> bool:
        tasks = replay_tasks(settings, prompts, scenarios[:REPEAT_CHATS], orders[:1])[:1]
        return run_tasks(tasks, run_dir / "repeat", model)

    def judge_replay() -> bool:
        replays = {c: read_samples(run_dir / "replay", c) for c in CONDITIONS}
        task = replay_judge_task(settings, prompts, scenarios, replays)
        return run_tasks([task], run_dir / "replay_judge", model)

    plan: list[tuple[str, int, Callable[[], bool]]] = []
    if step in ("trial", "judge-sample", "judge-test"):
        plan.append(("Judge test", len(rated), judge_test))
    if step in ("trial", "main"):
        plan.append(("Replay", chats * 6, replay))
    if step == "main":
        plan.append(("Repeat check", REPEAT_CHATS * 6, repeat))
    if step in ("trial", "main"):
        plan.append(("Judging the replay", chats * 6, judge_replay))
    if not all(_timed(*item) for item in plan):
        return 1

    facts = {
        "Run": name,
        "Model": f"{settings.model.base}, {details['quantization']}",
        "Model version": details["digest"][:12],
        "Ollama": details["ollama"],
        "Inspect AI": version("inspect-ai"),
        "Temperature": str(settings.model.temperature),
        "Seed": str(settings.model.seed),
        "Context window": f"{settings.model.num_ctx} tokens",
        "Longest reply allowed": f"{settings.model.max_tokens} tokens",
        "Prompts": ", ".join(
            f"`{file}` ({short_hash(text.encode())})"
            for file, text in zip(
                settings.prompts.model_dump().values(), prompts.model_dump().values(), strict=True
            )
        ),
    }
    if step == "trial":
        facts["Kind"] = "Trial run, far too small to draw conclusions from"
    if step == "judge-sample":
        facts["Kind"] = "Early check of the judge, one reply per scenario and turn"
    path = run_dir / "REPORT.md" if step in ("trial", "judge-sample") else REPORT_PATH
    # The early check is reported as part of the full test, so it can never pass the judge.
    expected = {"judge_test": len(responses), "replay_judge": chats * 6}
    text = render_report(run_dir, settings, facts, expected)
    path.write_text(text, encoding="utf-8", newline="\n")
    print(f"Report: {path.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
