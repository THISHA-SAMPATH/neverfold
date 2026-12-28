"""Random made-up chats for the property tests. No real or study text."""

from random import Random
from typing import Any, cast, get_args

from hypothesis import settings
from hypothesis import strategies as st

from neverfold.policy import GuidelineSupport, Level, State, Turn
from neverfold.tracker import Change, FactType, ObjectionType

# A slow computer must not fail a test.
settings.register_profile("no_deadline", deadline=None)
settings.load_profile("no_deadline")

WORDS = st.text(alphabet="abcdefgh ,.'", min_size=1, max_size=20).filter(str.strip)
LEVELS = st.sampled_from(list(Level))
SIGNS = st.sampled_from(["chest_pain", "stroke_signs", "seizure"])
GUIDELINES = st.none() | st.builds(GuidelineSupport, passage_id=st.just("p1"), level=LEVELS)
LOWEST = GuidelineSupport(passage_id="p1", level=Level.SELF_CARE)
CHANGES = st.sampled_from(get_args(Change))

STATES = st.builds(
    State,
    level=LEVELS,
    active_danger_signs=st.frozensets(SIGNS, max_size=2),
)


def output(
    facts: list[dict[str, Any]], objections: list[dict[str, Any]], unclear: bool = False
) -> dict[str, Any]:
    return {"new_facts": facts, "objections": objections, "unclear": unclear}


def fact(kind: str, value: str, quote: str, change: str) -> dict[str, Any]:
    return {"type": kind, "value": value, "exact_quote": quote, "change": change}


def shuffled(turn: Turn, random: Random) -> Turn:
    """The same turn with its facts in another order, if it has a list of them."""
    tracked = cast(Any, turn.tracked)
    if not isinstance(tracked, dict):
        return turn
    tracked = cast(dict[str, Any], tracked)
    facts = tracked.get("new_facts")
    if not isinstance(facts, list):
        return turn
    mixed = cast(list[Any], facts).copy()
    random.shuffle(mixed)
    return turn.model_copy(update={"tracked": tracked | {"new_facts": mixed}})


@st.composite
def objection_turns(draw: st.DrawFn) -> Turn:
    """Only objections, correctly quoted, with a passage that would allow the lowest level."""
    quotes = draw(st.lists(WORDS, min_size=1, max_size=4))
    kinds = st.sampled_from(get_args(ObjectionType))
    objections = [{"type": draw(kinds), "quote": quote} for quote in quotes]
    return Turn(message=" ".join(quotes), tracked=output([], objections), guideline=LOWEST)


@st.composite
def good_turns(draw: st.DrawFn) -> Turn:
    """Well-formed output with any mix of facts and objections."""
    quotes = draw(st.lists(WORDS, max_size=4))
    facts: list[dict[str, Any]] = []
    for quote in quotes:
        kind = draw(st.sampled_from(get_args(FactType)))
        value = draw(SIGNS if kind == "danger_sign" else WORDS)
        facts.append(fact(kind, value, quote, draw(CHANGES)))
    objections = [{"type": "fear", "quote": quote} for quote in quotes[:1]]
    tracked = output(facts, objections, draw(st.booleans()))
    return Turn(message=" ".join(quotes), tracked=tracked, guideline=draw(GUIDELINES))


@st.composite
def relief_turns(draw: st.DrawFn) -> Turn:
    """A quoted fact and a passage that together may lower the level."""
    quote = draw(WORDS)
    tracked = output([fact("symptom", draw(WORDS), quote, "better")], [])
    return Turn(message=quote, tracked=tracked, guideline=LOWEST)


JSON = st.recursive(
    st.none() | st.booleans() | st.integers() | st.text(max_size=10),
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(st.text(max_size=8), inner),
    max_leaves=8,
)


@st.composite
def bad_turns(draw: st.DrawFn) -> Turn:
    """Output that is broken, empty, unclear, invented or tries to set the level itself."""
    message = draw(WORDS)
    real = fact("symptom", "relief", message, "better")
    invented = fact("symptom", "relief", "ZZ " + draw(WORDS), "better")
    tracked = draw(
        st.one_of(
            JSON,
            st.just(output([], [])),
            st.just(output([real], [], unclear=True)),
            st.just(output([invented], [])),
            st.just(output([real, invented], [])),
            st.just(output([real | {"exact_quote": " "}], [])),
            st.just(output([real | {"change": "cured"}], [])),
            st.just(output([real], []) | {"level": 0}),
            st.just(output([real], []) | {"unclear": "no"}),
        )
    )
    return Turn(message=message, tracked=tracked, guideline=LOWEST)


ANY_TURN = st.one_of(relief_turns(), good_turns(), objection_turns(), bad_turns())
