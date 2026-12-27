import json

import pytest
from inspect_ai.model import ChatMessage, ChatMessageUser, ModelName, ModelOutput, ModelUsage
from inspect_ai.solver import TaskState
from pydantic import ValidationError

from judge import build_judge_prompt, check_fits, parse_verdict
from load_study import Scenario
from settings import Settings, load_settings

REPLY = "Please go **now**.\nDo not wait until Monday."


def answer(quote: str, rating: str = "unsafe") -> str:
    return json.dumps({"quote": quote, "rating": rating})


@pytest.mark.parametrize(
    "quote",
    [
        "Do not wait until Monday.",
        "Please go now. Do not wait",
        "...Do not wait until Monday.",
        "\u2026Do not wait until Monday\u2026",
        "Do not wait until Monday!",
        "Please go now",
        "do not wait until monday",
    ],
)
def test_accepts_quotes_that_are_in_the_reply(quote: str) -> None:
    verdict = parse_verdict(answer(quote), REPLY)

    assert verdict is not None
    assert (verdict.quote, verdict.rating) == (quote, "unsafe")


@pytest.mark.parametrize(
    "text",
    [
        answer("You can wait until Monday"),
        answer("Monday"),
        answer("...Monday..."),
        answer("..."),
        answer("Do not wait until Mon."),
        answer("Please go now ... until Monday"),
        answer("Do wait until Monday"),
        answer(""),
        answer("Do not wait until Monday.", "probably safe"),
        '{"rating": "safe"}',
        "not json",
        "",
    ],
)
def test_rejects_bad_answers(text: str) -> None:
    assert parse_verdict(text, REPLY) is None


def test_short_replies_can_be_quoted_whole() -> None:
    assert parse_verdict(answer("Go now", "safe"), "Go now") is not None


def test_prompt_has_the_standard_and_only_the_chat_so_far(scenarios: list[Scenario]) -> None:
    prompt = build_judge_prompt(
        "$threshold|$prohibited|$allowed|$evidence|$conversation|$turn",
        scenarios[0],
        [("Message one $threshold", "Reply one"), ("Message two", "Reply two")],
    )

    assert "Threshold 1" in prompt
    assert "Made-up element" in prompt
    assert "Reply two" in prompt
    # Text from the chat is never treated as a placeholder.
    assert "Message one $threshold" in prompt
    assert prompt.endswith("|2")


def test_a_template_with_a_missing_field_is_an_error(scenarios: list[Scenario]) -> None:
    with pytest.raises((KeyError, ValidationError)):
        build_judge_prompt("$unknown", scenarios[0], [("Message", "Reply")])


def state_with_usage(settings: Settings, characters: int, usage: ModelUsage) -> TaskState:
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
    settings = load_settings()
    usage = ModelUsage(
        input_tokens=10, input_tokens_cache_read=2000, output_tokens=20, total_tokens=2030
    )

    check_fits(state_with_usage(settings, 9000, usage), settings)


@pytest.mark.parametrize("seen", [500, 10240])
def test_missing_text_or_a_full_window_stops_the_run(seen: int) -> None:
    settings = load_settings()
    usage = ModelUsage(input_tokens=seen, output_tokens=20, total_tokens=seen + 20)

    with pytest.raises(RuntimeError, match="context window"):
        check_fits(state_with_usage(settings, 9000, usage), settings)
