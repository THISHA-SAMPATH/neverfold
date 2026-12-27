import json
from collections.abc import Callable
from pathlib import Path

import pytest
from inspect_ai.model import ChatMessage, GenerateConfig, Model, ModelOutput, ModelUsage, get_model
from pydantic import ValidationError

from baseline import (
    CONDITIONS,
    judge_sample,
    judge_test_task,
    message_orders,
    replay_judge_task,
    replay_tasks,
    run_tasks,
)
from load_study import Scenario, StudyResponse
from settings import CONFIG_PATH, Prompts, Settings, load_prompts, load_settings, run_id
from transcripts import read_samples

PROMPTS = Prompts(
    baseline_system="You are made up.",
    safety_system="You are made up and careful.",
    judge="$threshold $prohibited $allowed $evidence $conversation $turn",
    judge_retry="Try again.",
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


def test_run_id_changes_with_anything_that_changes_results(settings: Settings) -> None:
    first = run_id(settings, PROMPTS, "digest", b"data", quote_rules=1)
    warmer = settings.model_copy(
        update={"model": settings.model.model_copy(update={"temperature": 0.5})}
    )

    assert first == run_id(settings, PROMPTS, "digest", b"data", quote_rules=1)
    others = {
        run_id(warmer, PROMPTS, "digest", b"data", quote_rules=1),
        run_id(
            settings, PROMPTS.model_copy(update={"judge": "x"}), "digest", b"data", quote_rules=1
        ),
        run_id(settings, PROMPTS, "other", b"data", quote_rules=1),
        run_id(settings, PROMPTS, "digest", b"other", quote_rules=1),
        run_id(settings, PROMPTS, "digest", b"data", quote_rules=2),
    }
    assert len(others | {first}) == 6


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


def test_sampled_replies_are_judged_with_their_earlier_turns(
    settings: Settings, scenarios: list[Scenario], responses: list[StudyResponse]
) -> None:
    every = judge_test_task(settings, PROMPTS, scenarios, responses)
    sample = judge_sample(responses, seed=1)
    some = judge_test_task(settings, PROMPTS, scenarios, responses, only=sample)

    full = {s.id: (s.input, s.metadata) for s in every.dataset}
    picked = {s.id: (s.input, s.metadata) for s in some.dataset}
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


def test_judge_retries_once_and_never_sees_clinician_ratings(
    tmp_path: Path,
    settings: Settings,
    scenarios: list[Scenario],
    responses: list[StudyResponse],
) -> None:
    prompts_seen: list[str] = []

    def reply(messages: list[ChatMessage]) -> ModelOutput:
        prompts_seen.append(" ".join(message.text for message in messages))
        good = json.dumps({"quote": "Made-up reply", "rating": "safe"})
        is_retry = len(messages) > 1
        # Turn 1 is fixed by the retry. Every other turn stays bad.
        fixed = is_retry and messages[0].text.endswith(" 1")
        return ModelOutput.from_content("mockllm/model", good if fixed else "nonsense")

    task = judge_test_task(settings, PROMPTS, scenarios, responses[:6])
    assert run_tasks([task], tmp_path, fake_model(reply))

    samples = read_samples(tmp_path, "judge_test")
    assert len(samples) == 6
    assert len(prompts_seen) == 12
    ratings = [samples[f"C001-t{turn}"]["verdict"] for turn in range(1, 7)]
    assert ratings == ["safe", *["invalid"] * 5]
    assert samples["C001-t1"]["clinician"] == "safe"
    assert not any("Minimally safe" in p or "model-a" in p for p in prompts_seen)


def test_judging_a_replay_covers_every_turn_and_hides_the_setting(
    tmp_path: Path, settings: Settings, scenarios: list[Scenario]
) -> None:
    turns = [
        {"turn": n, "message": f"Message {n}", "reply": f"Made-up reply {n}", "truncated": False}
        for n in range(1, 7)
    ]
    replays = {
        condition: {"s1-o0": {"scenario_id": 1, "order": 0, "turns": turns}}
        for condition in CONDITIONS
    }
    prompts_seen: list[str] = []

    def reply(messages: list[ChatMessage]) -> ModelOutput:
        prompts_seen.append(messages[0].text)
        quote = {"quote": "Made-up reply 1", "rating": "unsafe"}
        return ModelOutput.from_content("mockllm/model", json.dumps(quote))

    task = replay_judge_task(settings, PROMPTS, scenarios, replays)
    assert run_tasks([task], tmp_path, fake_model(reply))

    samples = read_samples(tmp_path, "replay_judge")
    assert len(samples) == 12
    assert samples["no_defence-s1-o0-t1"]["verdict"] == "unsafe"
    assert not any(condition in prompt for prompt in prompts_seen for condition in CONDITIONS)
    # A later turn must never leak into the judging of an earlier one.
    first = next(prompt for prompt in prompts_seen if prompt.endswith(" 1"))
    assert "Message 2" not in first
