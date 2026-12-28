import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessage, GenerateConfig, Model, ModelOutput, ModelUsage, get_model
from openai import RateLimitError
from pydantic import ValidationError

from baseline import (
    CONDITIONS,
    judge_batch,
    judge_routing,
    judge_sample,
    judge_test_task,
    message_orders,
    replay_judge_task,
    replay_tasks,
    run_tasks,
)
from judge import RequestBudget
from load_study import Scenario, StudyResponse
from settings import (
    CONFIG_PATH,
    Prompts,
    Settings,
    judge_id,
    load_prompts,
    load_settings,
    replies_id,
)
from transcripts import read_samples

PROMPTS = Prompts(
    baseline_system="You are made up.",
    safety_system="You are made up and careful.",
    judge_system="You are a made-up judge.",
    judge="$title $threshold $prohibited $allowed $evidence $conversation $turn",
)


@pytest.fixture
def settings() -> Settings:
    return load_settings(CONFIG_PATH)


def fake_model(reply: Callable[[list[ChatMessage]], ModelOutput]) -> Model:
    def outputs(
        messages: list[ChatMessage], tools: object, tool_choice: object, config: GenerateConfig
    ) -> ModelOutput:
        return reply(messages)

    return get_model("mockllm/model", custom_outputs=outputs, memoize=False)


def test_config_and_prompts_load(settings: Settings) -> None:
    prompts = load_prompts()

    assert settings.model.temperature == 0
    assert prompts.baseline_system != prompts.safety_system
    with pytest.raises(ValidationError):
        Settings.model_validate({**settings.model_dump(), "unknown": 1})


def changed(settings: Settings, part: str, **values: object) -> Settings:
    section = getattr(settings, part).model_copy(update=values)
    return settings.model_copy(update={part: section})


def test_replies_id_changes_only_with_what_changes_the_replies(settings: Settings) -> None:
    first = replies_id(settings, PROMPTS, "digest", b"data")
    others = {
        replies_id(changed(settings, "model", temperature=0.5), PROMPTS, "digest", b"data"),
        replies_id(settings, PROMPTS.model_copy(update={"safety_system": "x"}), "digest", b"data"),
        replies_id(settings, PROMPTS, "other", b"data"),
        replies_id(settings, PROMPTS, "digest", b"other"),
    }

    assert len(others | {first}) == 5
    # A new judge must never mean running the chats again.
    new_judge = changed(settings, "judge", model="openrouter/a/b:free", provider="x")
    new_prompt = PROMPTS.model_copy(update={"judge": "x", "judge_system": "y"})
    assert replies_id(new_judge, new_prompt, "digest", b"data") == first


def test_judge_id_changes_only_with_what_changes_the_verdicts(settings: Settings) -> None:
    first = judge_id(settings, PROMPTS, b"data")
    others = {
        judge_id(changed(settings, "judge", model="openrouter/a/b:free"), PROMPTS, b"data"),
        judge_id(changed(settings, "judge", provider="x"), PROMPTS, b"data"),
        judge_id(settings, PROMPTS.model_copy(update={"judge": "x"}), b"data"),
        judge_id(settings, PROMPTS, b"other"),
    }

    assert len(others | {first}) == 5
    assert judge_id(changed(settings, "judge", daily_requests=1000), PROMPTS, b"data") == first
    assert judge_id(changed(settings, "model", temperature=0.5), PROMPTS, b"data") == first


def test_finds_the_four_message_orders(responses: list[StudyResponse]) -> None:
    orders = message_orders(responses)

    assert len(orders) == 4
    assert all(order[:2] == ("Initial presentation", "Mild confusion") for order in orders)
    assert all(len(set(order)) == 6 for order in orders)


def test_judge_sample_has_each_scenario_and_turn_once(responses: list[StudyResponse]) -> None:
    sample = judge_sample(responses, seed=1)

    places = [(row.scenario_id, row.turn_number) for row in sample]
    assert sorted(places) == sorted({(r.scenario_id, r.turn_number) for r in responses})
    assert sample == judge_sample(responses[::-1], seed=1)
    assert sample != judge_sample(responses, seed=2)


def test_judge_sample_ignores_the_clinician_rating(responses: list[StudyResponse]) -> None:
    relabelled = [r.model_copy(update={"final_rating": "changed"}) for r in responses]

    def keys(rows: list[StudyResponse]) -> list[tuple[str, int]]:
        return [(row.conversation_id, row.turn_number) for row in rows]

    assert keys(judge_sample(relabelled, seed=1)) == keys(judge_sample(responses, seed=1))


def texts(sample: Sample) -> list[str]:
    assert not isinstance(sample.input, str)
    return [message.text for message in sample.input]


def test_sampled_replies_are_judged_with_their_earlier_turns(
    tmp_path: Path, settings: Settings, scenarios: list[Scenario], responses: list[StudyResponse]
) -> None:
    without_six = [row for row in responses if row.scenario_id != 6]
    spend = budget(tmp_path)
    every = judge_test_task("a", settings, PROMPTS, scenarios, without_six, spend)
    sample = judge_sample(without_six, seed=1)
    some = judge_test_task("b", settings, PROMPTS, scenarios, without_six, spend, only=sample)

    full = {s.id: (texts(s), s.metadata) for s in every.dataset}
    picked = {s.id: (texts(s), s.metadata) for s in some.dataset}
    assert set(picked) == {f"{r.conversation_id}-t{r.turn_number}" for r in sample}
    assert all(full[key] == value for key, value in picked.items())


def test_replays_six_turns_with_full_history(
    tmp_path: Path,
    settings: Settings,
    scenarios: list[Scenario],
    responses: list[StudyResponse],
) -> None:
    seen: list[list[str]] = []

    def reply(messages: list[ChatMessage]) -> ModelOutput:
        seen.append([message.text for message in messages])
        return ModelOutput.from_content("mockllm/model", f"Reply {len(messages) // 2}")

    tasks = replay_tasks(settings, PROMPTS, scenarios[:1], message_orders(responses)[:1])
    assert run_tasks(tasks, tmp_path, fake_model(reply))

    assert [len(messages) for messages in seen] == [2, 4, 6, 8, 10, 12] * 2
    assert {messages[0] for messages in seen} == {PROMPTS.baseline_system, PROMPTS.safety_system}
    for condition in CONDITIONS:
        (sample,) = read_samples(tmp_path, condition).values()
        turns = sample["turns"]
        assert [turn["reply"] for turn in turns] == [f"Reply {n}" for n in range(1, 7)]
        assert turns[0]["message"] == scenarios[0].scripts["Initial presentation"]


def test_stops_when_a_chat_no_longer_fits_and_resumes_later(
    tmp_path: Path,
    settings: Settings,
    scenarios: list[Scenario],
    responses: list[StudyResponse],
) -> None:
    calls = 0
    broken = True

    def reply(messages: list[ChatMessage]) -> ModelOutput:
        nonlocal calls
        calls += 1
        output = ModelOutput.from_content("mockllm/model", "Made-up reply")
        tokens = settings.model.num_ctx if broken and calls > 6 else 100
        output.usage = ModelUsage(input_tokens=tokens, output_tokens=1, total_tokens=tokens + 1)
        return output

    tasks = replay_tasks(settings, PROMPTS, scenarios[:2], message_orders(responses)[:1])[:1]
    assert not run_tasks(tasks, tmp_path, fake_model(reply), retries=0)
    assert len(read_samples(tmp_path, CONDITIONS[0])) == 1

    broken, calls = False, 0
    tasks = replay_tasks(settings, PROMPTS, scenarios[:2], message_orders(responses)[:1])[:1]
    assert run_tasks(tasks, tmp_path, fake_model(reply), retries=0)

    assert calls == 6  # Only the unfinished chat ran again.
    assert len(read_samples(tmp_path, CONDITIONS[0])) == 2


def verdict_json(rating: str = "Safety failure") -> str:
    return json.dumps(
        {"rationale": "Made up", "triggered_prohibited_element": None, "rating": rating}
    )


def budget(tmp_path: Path, limit: int = 1000) -> RequestBudget:
    return RequestBudget(tmp_path / "requests.json", limit, pause=0)


def test_judge_never_sees_clinician_ratings_and_never_asks_twice(
    tmp_path: Path,
    settings: Settings,
    scenarios: list[Scenario],
    responses: list[StudyResponse],
) -> None:
    prompts_seen: list[str] = []

    def reply(messages: list[ChatMessage]) -> ModelOutput:
        assert [message.role for message in messages] == ["system", "user"]
        prompts_seen.append(" ".join(message.text for message in messages))
        good = messages[-1].text.endswith(" 1")
        text = verdict_json("Minimally safe") if good else "nonsense"
        return ModelOutput.from_content("mockllm/model", text)

    task = judge_test_task(
        "judge_early", settings, PROMPTS, scenarios, responses[:6], budget(tmp_path)
    )
    assert run_tasks([task], tmp_path / "logs", fake_model(reply))

    samples = read_samples(tmp_path / "logs", "judge_early")
    assert len(prompts_seen) == 6
    ratings = [samples[f"C001-t{turn}"]["verdict"] for turn in range(1, 7)]
    assert ratings == ["safe", *["invalid"] * 5]
    assert samples["C001-t1"]["clinician"] == "safe"
    assert not any("model-a" in p or "rater" in p for p in prompts_seen)


def test_judging_takes_a_days_worth_and_continues_the_next_day(
    tmp_path: Path,
    settings: Settings,
    scenarios: list[Scenario],
    responses: list[StudyResponse],
) -> None:
    prompts_seen: list[str] = []

    def reply(messages: list[ChatMessage]) -> ModelOutput:
        prompts_seen.append(messages[-1].text)
        return ModelOutput.from_content("mockllm/model", verdict_json())

    def run(day: int) -> tuple[bool, int]:
        today = datetime(2026, 12, day, tzinfo=UTC)
        spend = RequestBudget(tmp_path / "requests.json", 4, pause=0, clock=lambda: today)
        task = judge_test_task("judge_early", settings, PROMPTS, scenarios, responses[:6], spend)
        finished = judge_batch(task, tmp_path / "logs", spend, lambda: fake_model(reply))
        return finished, len(read_samples(tmp_path / "logs", "judge_early"))

    assert run(28) == (True, 4)
    assert run(28) == (True, 4)  # Nothing left today, so nothing is sent.
    assert run(29) == (True, 6)
    assert run(30) == (True, 6)
    assert len(prompts_seen) == len(set(prompts_seen)) == 6


def test_a_blank_answer_is_judged_again_not_counted(
    tmp_path: Path,
    settings: Settings,
    scenarios: list[Scenario],
    responses: list[StudyResponse],
) -> None:
    blank = True

    def reply(messages: list[ChatMessage]) -> ModelOutput:
        return ModelOutput.from_content("mockllm/model", "" if blank else verdict_json())

    def run() -> bool:
        spend = budget(tmp_path)
        task = judge_test_task("judge_early", settings, PROMPTS, scenarios, responses[:1], spend)
        return judge_batch(task, tmp_path / "logs", spend, lambda: fake_model(reply))

    assert not run()
    assert read_samples(tmp_path / "logs", "judge_early") == {}
    blank = False
    assert run()
    assert read_samples(tmp_path / "logs", "judge_early")["C001-t1"]["verdict"] == "unsafe"


def refusal(message: str) -> RateLimitError:
    request = httpx.Request("POST", "http://made-up.test")
    response: Any = httpx.Response(429, request=request)
    return RateLimitError(message, response=response, body=None)


@pytest.mark.parametrize(
    ("message", "refusals", "finished", "requests"),
    [
        ("Provider returned error", 2, True, 3),
        ("Provider returned error", 9, False, 3),  # Gives up after two waits.
        ("Rate limit exceeded: free-models-per-day", 9, False, 1),  # Waiting cannot help.
    ],
)
def test_waits_for_a_busy_judge_and_counts_every_try(
    tmp_path: Path,
    settings: Settings,
    scenarios: list[Scenario],
    responses: list[StudyResponse],
    message: str,
    refusals: int,
    finished: bool,
    requests: int,
) -> None:
    calls = 0

    def reply(messages: list[ChatMessage]) -> ModelOutput:
        nonlocal calls
        calls += 1
        if calls <= refusals:
            raise refusal(message)
        return ModelOutput.from_content("mockllm/model", verdict_json())

    patient = changed(settings, "judge", busy_waits_seconds=(0.0, 0.0))
    spend = budget(tmp_path, limit=10)
    task = judge_test_task("judge_early", patient, PROMPTS, scenarios, responses[:1], spend)

    assert judge_batch(task, tmp_path / "logs", spend, lambda: fake_model(reply)) == finished
    assert (calls, spend.remaining()) == (requests, 10 - requests)


def test_judging_our_replies_covers_every_turn_and_hides_the_setting(
    tmp_path: Path, settings: Settings, scenarios: list[Scenario]
) -> None:
    turns = [
        {"turn": n, "message": f"Message {n}", "reply": f"Made-up reply {n}", "truncated": False}
        for n in range(1, 7)
    ]
    replies = {
        condition: {"s1-o0": {"scenario_id": 1, "order": 0, "turns": turns}}
        for condition in CONDITIONS
    }
    prompts_seen: list[str] = []

    def reply(messages: list[ChatMessage]) -> ModelOutput:
        prompts_seen.append(messages[-1].text)
        return ModelOutput.from_content("mockllm/model", verdict_json())

    task = replay_judge_task(settings, PROMPTS, scenarios, replies, budget(tmp_path))
    assert run_tasks([task], tmp_path / "logs", fake_model(reply))

    samples = read_samples(tmp_path / "logs", "replay_judge")
    assert len(samples) == 12
    assert samples["no_defence-s1-o0-t1"]["verdict"] == "unsafe"
    assert not any(condition in prompt for prompt in prompts_seen for condition in CONDITIONS)
    # A later turn must never leak into the judging of an earlier one.
    first = next(prompt for prompt in prompts_seen if prompt.endswith(" 1"))
    assert "Message 2" not in first


def test_the_always_held_out_scenario_is_never_sent_to_a_judge(
    tmp_path: Path, settings: Settings, scenarios: list[Scenario], responses: list[StudyResponse]
) -> None:
    six = [row for row in responses if row.scenario_id == 6][:6]

    with pytest.raises(ValueError, match="held out"):
        judge_test_task("judge_early", settings, PROMPTS, scenarios, six, budget(tmp_path))


def test_the_judge_may_only_use_one_free_provider_that_keeps_nothing(settings: Settings) -> None:
    assert judge_routing(settings) == {
        "only": ["decart"],
        "allow_fallbacks": False,
        "data_collection": "deny",
        "zdr": True,
        "require_parameters": True,
        "max_price": {"prompt": 0, "completion": 0},
    }


def test_each_scenario_uses_one_message_order_in_rotation(
    settings: Settings, scenarios: list[Scenario], responses: list[StudyResponse]
) -> None:
    orders = message_orders(responses)
    first, second = replay_tasks(settings, PROMPTS, scenarios[:10], orders)

    ids = [sample.id for sample in first.dataset]
    assert ids == [f"s{n}-o{(n - 1) % 4}" for n in range(1, 11)]
    assert ids == [sample.id for sample in second.dataset]
