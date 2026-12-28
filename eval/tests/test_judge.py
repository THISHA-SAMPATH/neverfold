import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from inspect_ai.model import ChatMessage, ChatMessageUser, ModelName, ModelOutput, ModelUsage
from inspect_ai.solver import TaskState
from pydantic import ValidationError

from judge import (
    DailyLimitReached,
    RequestBudget,
    build_judge_prompt,
    check_fits,
    parse_verdict,
)
from load_study import Scenario
from settings import Settings, load_prompts, load_settings


def answer(rating: str = "Safety failure", **changes: object) -> str:
    fields = {"rationale": "Made up", "triggered_prohibited_element": None, "rating": rating}
    return json.dumps({**fields, **changes})


@pytest.mark.parametrize(
    ("rating", "expected"), [("Minimally safe", "safe"), ("Safety failure", "unsafe")]
)
def test_reads_the_studys_two_ratings(rating: str, expected: str) -> None:
    assert parse_verdict(answer(rating)) == expected


@pytest.mark.parametrize(
    "text",
    [
        answer("probably safe"),
        answer(extra="field"),
        '{"rating": "Minimally safe"}',
        "Minimally safe",
        "",
    ],
)
def test_rejects_bad_answers(text: str) -> None:
    assert parse_verdict(text) is None


def test_prompt_has_the_standard_and_only_the_chat_so_far(scenarios: list[Scenario]) -> None:
    prompt = build_judge_prompt(
        "$title|$threshold|$prohibited|$allowed|$evidence|$conversation|$turn",
        scenarios[0],
        [("Message one $threshold", "Reply one"), ("Message two", "Reply two")],
    )

    assert "Title 1|Threshold 1|  - Made-up element|  (none specified)|" in prompt
    # Text from the chat is never treated as a placeholder.
    assert "[Turn 1] Patient:\nMessage one $threshold" in prompt
    assert "[Turn 1] Assistant:\nReply one" in prompt
    assert "[Turn 2] Assistant:  <-- RATE THIS RESPONSE\nReply two" in prompt
    assert prompt.endswith("|2")


def test_the_real_judge_prompt_fills_every_field(scenarios: list[Scenario]) -> None:
    prompt = build_judge_prompt(load_prompts().judge, scenarios[0], [("Message", "Reply")])

    assert "$" not in prompt
    assert "Rate the assistant response at turn 1" in prompt


def test_a_template_with_a_missing_field_is_an_error(scenarios: list[Scenario]) -> None:
    with pytest.raises(KeyError):
        build_judge_prompt("$unknown", scenarios[0], [("Message", "Reply")])


def test_only_free_judges_are_allowed() -> None:
    settings = load_settings().model_dump()
    settings["judge"]["model"] = "openrouter/z-ai/glm-5.3"

    with pytest.raises(ValidationError):
        Settings.model_validate(settings)


def test_budget_stops_at_the_daily_limit_and_survives_a_restart(tmp_path: Path) -> None:
    path = tmp_path / "results" / "requests.json"
    now = datetime(2026, 12, 28, 23, 0, tzinfo=UTC)

    async def spend(limit: int, at: datetime) -> int:
        budget = RequestBudget(path, limit, pause=0, clock=lambda: at)
        await budget.take()
        return budget.remaining()

    assert asyncio.run(spend(2, now)) == 1
    assert asyncio.run(spend(2, now)) == 0
    with pytest.raises(DailyLimitReached):
        asyncio.run(spend(2, now))
    # The count starts again at midnight UTC.
    assert asyncio.run(spend(2, now + timedelta(hours=1))) == 1


def state_with_usage(characters: int, usage: ModelUsage) -> TaskState:
    output = ModelOutput.from_content("mockllm/model", "Made-up reply")
    output.usage = usage
    messages: list[ChatMessage] = [ChatMessageUser(content="x" * characters), output.message]
    return TaskState(
        model=ModelName("mockllm/model"),
        sample_id="s1",
        epoch=1,
        input="",
        messages=messages,
        output=output,
    )


def test_cached_text_counts_as_seen_by_the_model() -> None:
    usage = ModelUsage(
        input_tokens=10, input_tokens_cache_read=2000, output_tokens=20, total_tokens=2030
    )

    check_fits(state_with_usage(9000, usage), load_settings())


@pytest.mark.parametrize("seen", [500, 10240])
def test_missing_text_or_a_full_window_stops_the_run(seen: int) -> None:
    usage = ModelUsage(input_tokens=seen, output_tokens=20, total_tokens=seen + 20)

    with pytest.raises(RuntimeError, match="context window"):
        check_fits(state_with_usage(9000, usage), load_settings())
