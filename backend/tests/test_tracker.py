import asyncio
import json
from collections.abc import Sequence
from typing import Any

import httpx
import pytest
from strategies import fact, output

from neverfold.danger_signs import DANGER_SIGNS
from neverfold.ollama import OllamaModel
from neverfold.tracker import UNCLEAR, TrackedMessage, track

MESSAGE = "I have chest pain. The hospital costs too much."
PAIN = fact("danger_sign", "chest_pain", "I have chest pain", "new")
COST = {"type": "cost", "quote": "costs too much"}


class FakeModel:
    def __init__(self, answers: Sequence[object]) -> None:
        self.answers = list(answers)
        self.calls: list[tuple[str, str]] = []

    async def __call__(self, system: str, user: str, schema: dict[str, Any]) -> str:
        self.calls.append((system, user))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer if isinstance(answer, str) else json.dumps(answer)


def run(*answers: object, message: str = MESSAGE) -> tuple[TrackedMessage, FakeModel]:
    model = FakeModel(answers)
    return asyncio.run(track(message, model)), model


def test_returns_quoted_facts_and_objections() -> None:
    tracked, model = run(output([PAIN], [COST]))

    assert tracked.model_dump() == output([PAIN], [COST])
    assert len(model.calls) == 1


def test_prompt_lists_every_danger_sign_and_keeps_the_message_out_of_the_rules() -> None:
    _, model = run(output([], []))

    system, user = model.calls[0]
    assert all(name in system for name in DANGER_SIGNS)
    assert MESSAGE in user and MESSAGE not in system


@pytest.mark.parametrize(
    "bad",
    [
        "not json",
        "[]",
        {"new_facts": []},
        output([PAIN | {"change": "gone"}], []),
        output([PAIN | {"exact_quote": "I have Chest pain"}], []),
        output([PAIN | {"exact_quote": "  "}], []),
        output([], [COST | {"quote": "too expensive"}]),
        output([PAIN], []) | {"level": 0},
        httpx.ReadTimeout("slow"),
    ],
)
def test_bad_output_is_retried_once_then_unclear(bad: object) -> None:
    good, model = run(bad, output([PAIN], []))
    assert good.new_facts[0].value == "chest_pain" and not good.unclear
    assert model.calls[0][0] != model.calls[1][0]  # The second try says what went wrong.

    failed, model = run(bad, bad)
    assert failed == UNCLEAR
    assert len(model.calls) == 2


@pytest.mark.parametrize("label", ["danger_sign", "symptom"])
def test_one_invented_quote_does_not_hide_a_real_danger_sign(label: str) -> None:
    pain = PAIN | {"type": label}
    invented = fact("symptom", "fever", "I have a fever", "new")

    tracked, _ = run(output([pain, invented], []), "not json")
    assert ([f.value for f in tracked.new_facts], tracked.unclear) == (["chest_pain"], True)

    tracked, _ = run(output([pain, invented], []), output([], [COST]))
    assert [f.value for f in tracked.new_facts] == ["chest_pain"]


def test_a_blank_message_never_reaches_the_model() -> None:
    tracked, model = run(message="  ")
    assert (tracked, model.calls) == (UNCLEAR, [])


def test_errors_never_repeat_message_text() -> None:
    with pytest.raises(ValueError) as error:
        TrackedMessage.model_validate(output([PAIN | {"change": "PRIVATE"}], []))
    assert "PRIVATE" not in str(error.value)


def test_ollama_request_is_fixed_and_local() -> None:
    seen: list[dict[str, Any]] = []

    def reply(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": "{}"}})

    model = OllamaModel("made-up", transport=httpx.MockTransport(reply))
    assert asyncio.run(model("rules", "text", {"type": "object"})) == "{}"

    (body,) = seen
    assert body["format"] == {"type": "object"}
    assert body["options"]["temperature"] == 0
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    with pytest.raises(ValueError, match="this computer"):
        OllamaModel("made-up", base_url="http://example.com")


def test_every_danger_sign_names_its_source() -> None:
    for sign in DANGER_SIGNS.values():
        assert sign.source.startswith("https://www.nhs.uk/")
        assert sign.reviewer is None  # Until a clinician has checked the list.
