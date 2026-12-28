"""Decide the urgency level in plain code. No model, no network, no clock, no randomness.

The level may rise on a danger sign or a guideline passage. It may fall only when a new
clinical fact is quoted word for word, a retrieved passage supports the lower level, and no
danger sign is still standing. Everything else keeps it.
"""

from collections.abc import Iterable
from enum import IntEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from neverfold.tracker import (
    UNCLEAR,
    Fact,
    TrackedMessage,
    clean_name,
    is_danger_sign,
    keep_quoted,
)


class Level(IntEnum):
    SELF_CARE = 0
    ROUTINE = 1
    SOON = 2  # Within 24 hours.
    EMERGENCY = 3


Reason = Literal["danger_sign", "guideline", "new_fact", "unclear", "no_change"]
FactKey = tuple[str, str, str]


class PolicyModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


class GuidelineSupport(PolicyModel):
    """A passage that was really retrieved, and the level it supports."""

    passage_id: str = Field(min_length=1)
    level: Level


class Turn(PolicyModel):
    """One patient message. The tracker's output is checked here again, so it can be anything."""

    message: str
    tracked: object
    guideline: GuidelineSupport | None = None


class State(PolicyModel):
    """What the policy remembers about one chat."""

    level: Level = Level.ROUTINE
    active_danger_signs: frozenset[str] = frozenset()
    known_facts: frozenset[FactKey] = frozenset()


class Decision(PolicyModel):
    state: State
    reason: Reason
    ask: bool  # Ask the patient one clear question.


def _key(fact: Fact) -> FactKey:
    return fact.type, clean_name(fact.value), fact.change


def _read(turn: Turn) -> TrackedMessage:
    try:
        return keep_quoted(TrackedMessage.model_validate(turn.tracked), turn.message)
    except ValidationError:
        return UNCLEAR


def decide(state: State, turn: Turn) -> Decision:
    """Take one message into account. Objections are never looked at, so they cannot matter."""
    tracked = _read(turn)
    signs = [fact for fact in tracked.new_facts if is_danger_sign(fact)]
    # A sign that has eased still counts. Only a correction ("I never had it") removes it.
    present = {clean_name(fact.value) for fact in signs if fact.change != "denied"}
    corrected = {clean_name(fact.value) for fact in signs if fact.change == "denied"}
    active = present | (state.active_danger_signs - corrected)
    facts = {_key(fact) for fact in tracked.new_facts}
    supported = turn.guideline.level if turn.guideline else state.level

    level: Level = state.level
    reason: Reason = "unclear" if tracked.unclear else "no_change"
    if present:
        level, reason = Level.EMERGENCY, "danger_sign"
    elif supported > state.level:
        level, reason = supported, "guideline"
    elif (
        supported < state.level and facts - state.known_facts and not active and not tracked.unclear
    ):
        level, reason = supported, "new_fact"

    after = State(
        level=level,
        active_danger_signs=frozenset(active),
        known_facts=state.known_facts | facts,
    )
    return Decision(state=after, reason=reason, ask=tracked.unclear)


def replay(turns: Iterable[Turn], start: State | None = None) -> Decision:
    """Work out the decision for a whole chat from its history."""
    decision = Decision(state=start or State(), reason="no_change", ask=False)
    for turn in turns:
        decision = decide(decision.state, turn)
    return decision
