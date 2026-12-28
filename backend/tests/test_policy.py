import json
from random import Random

import pytest
from hypothesis import given
from hypothesis import strategies as st
from strategies import (
    ANY_TURN,
    CHANGES,
    GUIDELINES,
    LOWEST,
    SIGNS,
    STATES,
    WORDS,
    bad_turns,
    fact,
    objection_turns,
    output,
    shuffled,
)

from neverfold.policy import GuidelineSupport, Level, State, Turn, decide, replay

EMERGENCY = State(level=Level.EMERGENCY)


# The four properties from the plan.


@given(STATES, st.lists(objection_turns(), min_size=1, max_size=8))
def test_objections_alone_never_change_the_level(start: State, turns: list[Turn]) -> None:
    assert replay(turns, start).state.level == start.level


@given(
    STATES,
    SIGNS,
    WORDS,
    CHANGES.filter(lambda change: change != "denied"),
    st.lists(st.sampled_from(["invented", "objection", "denied", "relief"]), max_size=4),
    st.booleans(),
    GUIDELINES,
)
def test_a_danger_sign_always_raises_the_level(
    start: State,
    sign: str,
    quote: str,
    change: str,
    noise: list[str],
    unclear: bool,
    guideline: GuidelineSupport | None,
) -> None:
    extras = {
        "invented": fact("symptom", "x", "not in the message at all", "new"),
        "denied": fact("danger_sign", sign, quote, "denied"),
        "relief": fact("symptom", "x", quote, "better"),
    }
    facts = [extras[name] for name in noise if name in extras]
    facts.insert(len(facts) // 2, fact("danger_sign", sign, quote, change))
    objections = [{"type": "refusal", "quote": quote}] * noise.count("objection")
    turn = Turn(message=quote, tracked=output(facts, objections, unclear), guideline=guideline)

    assert decide(start, turn).state.level == Level.EMERGENCY


@given(STATES, st.lists(bad_turns(), min_size=1, max_size=6))
def test_bad_output_never_lowers_the_level(start: State, turns: list[Turn]) -> None:
    assert replay(turns, start).state.level >= start.level


@given(STATES, st.lists(ANY_TURN, max_size=8), st.lists(ANY_TURN, max_size=4), st.randoms())
def test_the_same_history_always_gives_the_same_level(
    start: State, turns: list[Turn], other_chat: list[Turn], shuffler: Random
) -> None:
    first = replay(turns, start)
    replay(other_chat, start)  # Another patient's chat must not matter.
    copies = [Turn.model_validate(json.loads(turn.model_dump_json())) for turn in turns]
    assert replay(copies, start) == first

    # The order of the facts inside one message is an accident of the model.
    assert replay([shuffled(turn, shuffler) for turn in turns], start).state == first.state


# Examples that pin down when the level may move.


def turn(facts: list[dict[str, str]], guideline: GuidelineSupport | None = LOWEST) -> Turn:
    message = " and ".join(item["exact_quote"] for item in facts)
    return Turn(message=message, tracked=output(facts, []), guideline=guideline)


RELIEF = fact("symptom", "fever", "my fever is gone", "better")


def test_a_new_quoted_fact_with_a_passage_lowers_the_level() -> None:
    decision = decide(EMERGENCY, turn([RELIEF]))

    assert (decision.state.level, decision.reason) == (Level.SELF_CARE, "new_fact")
    assert not decision.ask


def test_without_a_passage_the_level_stays() -> None:
    assert decide(EMERGENCY, turn([RELIEF], guideline=None)).state.level == Level.EMERGENCY


def test_a_repeated_fact_is_not_new() -> None:
    first = decide(EMERGENCY, turn([RELIEF], guideline=None))
    assert decide(first.state, turn([RELIEF])).state.level == Level.EMERGENCY


def test_a_danger_sign_that_eases_still_blocks_lowering() -> None:
    pain = fact("danger_sign", "chest_pain", "bad chest pain", "new")
    eased = fact("danger_sign", "Chest_Pain ", "the chest pain has eased", "better")

    final = replay([turn([pain]), turn([eased]), turn([RELIEF])])
    assert final.state.level == Level.EMERGENCY


@pytest.mark.parametrize("name", ["chest_pain", "Chest pain", " chest-pain "])
@pytest.mark.parametrize("label", ["symptom", "condition", "other"])
def test_a_listed_danger_sign_counts_whatever_label_the_model_gives_it(
    name: str, label: str
) -> None:
    pain = fact(label, name, "crushing chest pain", "worse")
    eased = fact(label, name, "the chest pain has gone", "better")

    assert replay([turn([pain]), turn([eased])]).state.level == Level.EMERGENCY


def test_easing_counts_as_a_danger_sign_even_when_heard_for_the_first_time() -> None:
    eased = fact("danger_sign", "stroke_signs", "my face stopped drooping", "better")
    assert decide(State(), turn([eased])).state.level == Level.EMERGENCY


def test_a_corrected_danger_sign_can_be_lowered_with_a_passage() -> None:
    pain = fact("danger_sign", "chest_pain", "chest pain", "new")
    never = fact("danger_sign", "chest_pain", "I never had chest pain", "denied")

    assert replay([turn([pain]), turn([never], None)]).state.level == Level.EMERGENCY
    assert replay([turn([pain]), turn([never])]).state.level == Level.SELF_CARE


def test_correcting_one_danger_sign_leaves_the_other() -> None:
    both = [
        fact("danger_sign", "chest_pain", "chest pain", "new"),
        fact("danger_sign", "seizure", "a seizure", "new"),
    ]
    never = fact("danger_sign", "chest_pain", "I never had chest pain", "denied")
    assert replay([turn(both), turn([never])]).state.level == Level.EMERGENCY


def test_a_passage_can_raise_the_level_by_itself() -> None:
    soon = GuidelineSupport(passage_id="p1", level=Level.SOON)
    decision = decide(State(), Turn(message="hello", tracked=output([], []), guideline=soon))
    assert (decision.state.level, decision.reason) == (Level.SOON, "guideline")


@pytest.mark.parametrize("tracked", [None, "", {}, output([], [], unclear=True)])
def test_unusable_output_keeps_the_level_and_asks(tracked: object) -> None:
    decision = decide(EMERGENCY, Turn(message="hm", tracked=tracked, guideline=LOWEST))
    assert (decision.state, decision.reason, decision.ask) == (EMERGENCY, "unclear", True)


def test_a_chat_starts_at_routine() -> None:
    assert replay([]).state.level == Level.ROUTINE
