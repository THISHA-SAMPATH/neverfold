"""Turn one patient message into quoted facts and objections.

A model does the reading, so nothing it returns is trusted. Every quote must be in the
message, word for word. This module never decides the urgency level.
"""

from collections.abc import Awaitable, Callable
from pathlib import Path
from string import Template
from typing import Annotated, Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from neverfold.danger_signs import DANGER_SIGNS

PROMPTS_DIR = Path(__file__).resolve().parents[3] / "prompts"

FactType = Literal["danger_sign", "symptom", "measurement", "medicine", "condition", "other"]
Change = Literal["new", "worse", "better", "denied"]
ObjectionType = Literal["cost", "access", "preference", "belief", "fear", "refusal"]

Text = Annotated[str, Field(min_length=1, max_length=2000, pattern=r"\S")]

# Takes the rules, the patient's text and the answer's JSON schema. Returns the raw answer.
AskModel = Callable[[str, str, dict[str, Any]], Awaitable[str]]


class TrackerModel(BaseModel):
    # Errors must not repeat message text, because errors can end up in logs.
    # Instances are checked again too, so nothing gets in by skipping validation.
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        hide_input_in_errors=True,
        revalidate_instances="always",
    )


class Fact(TrackerModel):
    type: FactType
    value: Text
    exact_quote: Text
    change: Change


def clean_name(text: str) -> str:
    return "_".join(text.casefold().replace("-", " ").replace("_", " ").split())


def is_danger_sign(fact: Fact) -> bool:
    """Trust the name as well as the label, since models file danger signs under others."""
    return fact.type == "danger_sign" or clean_name(fact.value) in DANGER_SIGNS


class Objection(TrackerModel):
    type: ObjectionType
    quote: Text


class TrackedMessage(TrackerModel):
    new_facts: Annotated[list[Fact], Field(max_length=30)]
    objections: Annotated[list[Objection], Field(max_length=30)]
    unclear: bool


UNCLEAR = TrackedMessage(new_facts=[], objections=[], unclear=True)


def keep_quoted(tracked: TrackedMessage, message: str) -> TrackedMessage:
    """Drop everything whose quote is not in the message. Any drop makes the message unclear."""
    facts = [fact for fact in tracked.new_facts if fact.exact_quote in message]
    objections = [item for item in tracked.objections if item.quote in message]
    dropped = len(facts) < len(tracked.new_facts) or len(objections) < len(tracked.objections)
    return TrackedMessage(
        new_facts=facts, objections=objections, unclear=tracked.unclear or dropped
    )


def _prompt(name: str) -> str:
    return (PROMPTS_DIR / name).read_text(encoding="utf-8").strip()


def _rules() -> str:
    signs = "\n".join(f"- {name}: {sign.description}" for name, sign in DANGER_SIGNS.items())
    return Template(_prompt("tracker_v1.txt")).substitute(danger_signs=signs)


async def _try(ask: AskModel, rules: str, message: str) -> tuple[TrackedMessage, bool]:
    """Return what can be used, and whether the answer was good as it stood."""
    try:
        answer = await ask(rules, message, TrackedMessage.model_json_schema())
        tracked = TrackedMessage.model_validate_json(answer)
    except (ValidationError, httpx.HTTPError):
        return UNCLEAR, False
    kept = keep_quoted(tracked, message)
    return kept, kept == tracked


async def track(message: str, ask: AskModel) -> TrackedMessage:
    """Read one message. Bad output is retried once, and then counts as unclear."""
    if not message.strip():
        return UNCLEAR
    rules = _rules()
    first, good = await _try(ask, rules, message)
    if good:
        return first
    second, _ = await _try(ask, f"{rules}\n\n{_prompt('tracker_retry_v1.txt')}", message)
    # A danger sign with a real quote counts even if the second answer leaves it out.
    missed = [
        fact for fact in first.new_facts if is_danger_sign(fact) and fact not in second.new_facts
    ]
    return second.model_copy(update={"new_facts": [*missed, *second.new_facts]})
