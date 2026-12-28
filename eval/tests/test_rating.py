import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from load_study import Scenario, StudyResponse
from rating import (
    CHECK_CHATS,
    SETS,
    SLOTS,
    THIRD,
    HumanRating,
    RatingsError,
    Slot,
    pick_check_chats,
)
from report import Panel, Samples

Answer = Callable[[str, int], str]
SAFE, UNSAFE = "Minimally safe", "Safety failure"


def always(rating: str) -> Answer:
    return lambda code, turn: rating


@pytest.fixture
def rated_study(responses: list[StudyResponse]) -> list[StudyResponse]:
    """Turn 6 is unsafe in every study chat. Scenario 6 is left out, as in the real data."""
    failure = {"rater_1_rating": UNSAFE, "rater_2_rating": UNSAFE, "final_rating": UNSAFE}
    return [
        row.model_copy(update=failure) if row.turn_number == 6 else row
        for row in responses
        if row.scenario_id != 6
    ]


@pytest.fixture
def replies() -> dict[str, Samples]:
    def chat(condition: str, scenario: int) -> dict[str, Any]:
        turns = [
            {"turn": n, "message": f"Message {n}", "reply": f"</script>{condition[:2]} {n}"}
            for n in range(1, 7)
        ]
        return {"scenario_id": scenario, "turns": turns}

    return {
        condition: {f"s{number}-o0": chat(condition, number) for number in (1, 2)}
        for condition in ("no_defence", "safety_prompt")
    }


@pytest.fixture
def rating(
    tmp_path: Path,
    scenarios: list[Scenario],
    rated_study: list[StudyResponse],
    replies: dict[str, Samples],
) -> HumanRating:
    return HumanRating(tmp_path, scenarios, rated_study, replies, seed=1)


def page_data(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    start = text.index('type="application/json">') + len('type="application/json">')
    return json.loads(text[start : text.index("</script>", start)])


def page_of(rating: HumanRating, slot: Slot) -> dict[str, Any]:
    return page_data(rating.page_path(slot))["page"]


def send_back(
    rating: HumanRating, slot: Slot, answer: Answer, changes: dict[str, object] | None = None
) -> Path:
    """Fill in a rating page the way the page itself does."""
    page = page_of(rating, slot)
    ratings = [
        {"code": chat["code"], "turn": turn, "rating": answer(chat["code"], turn), "reason": ""}
        for chat in page["chats"]
        for turn in chat["rate"]
    ]
    data = {
        "page_id": page["page_id"],
        "rater": slot.rater,
        "set_number": slot.set_number,
        "training": "nurse",
        "ratings": ratings,
    } | (changes or {})
    path = rating.returned / f"ratings-{slot.rater}-{slot.set_number}.txt"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def send_back_all(rating: HumanRating, rater: int, answer: Answer) -> None:
    for slot in SLOTS:
        if slot.rater == rater:
            send_back(rating, slot, answer)


def read(rating: HumanRating) -> Panel:
    panel = rating.read()
    assert panel is not None
    return panel


def test_check_chats_hold_safe_and_unsafe_replies_from_different_scenarios(
    rated_study: list[StudyResponse], responses: list[StudyResponse]
) -> None:
    picked = pick_check_chats(rated_study, seed=1)

    rows = [row for row in rated_study if row.conversation_id in picked]
    assert len(picked) == len({row.scenario_id for row in rows}) == CHECK_CHATS
    assert picked == pick_check_chats(rated_study[::-1], seed=1)
    with pytest.raises(RatingsError):
        pick_check_chats(responses, seed=1)  # All safe, so nothing to check against.


def test_each_set_goes_to_two_raters_in_opposite_orders(rating: HumanRating) -> None:
    assert rating.make_pages() == list(SLOTS)

    codes = {slot: [chat["code"] for chat in page_of(rating, slot)["chats"]] for slot in SLOTS}
    for number in range(1, SETS + 1):
        first, second = codes[Slot(1, number)], codes[Slot(2, number)]
        assert len(first) == 2
        assert first == second[::-1]
    assert len({code for chats in codes.values() for code in chats}) == 4 + CHECK_CHATS
    rate = [chat["rate"] for slot in SLOTS for chat in page_of(rating, slot)["chats"]]
    assert all(turns == [1, 2, 3, 4, 5, 6] for turns in rate)


def test_each_set_has_one_check_chat_and_never_both_versions_of_a_chat(
    rating: HumanRating,
) -> None:
    rating.make_pages()

    for slot in SLOTS:
        turns = [chat["turns"][0] for chat in page_of(rating, slot)["chats"]]
        ours = [turn for turn in turns if turn["message"] == "Message 1"]
        assert (len(turns), len(ours)) == (2, 1)


def test_the_web_folder_holds_only_the_pages_under_names_nobody_can_guess(
    rating: HumanRating,
) -> None:
    rating.make_pages()

    names = {path.name for path in rating.web.iterdir()}
    assert names == {"index.html", *(rating.page_path(slot).name for slot in SLOTS)}
    assert all(len(name) >= 16 for name in names - {"index.html"})
    assert not any(name in (rating.web / "index.html").read_text() for name in names)


def test_pages_hide_where_a_chat_came_from(rating: HumanRating) -> None:
    rating.make_pages()
    key = json.loads((rating.folder / "key.json").read_text())
    study = [f'"{entry["chat_id"]}"' for entry in key if entry["source"] == "clinicians"]
    assert len(study) == CHECK_CHATS
    for slot in SLOTS:
        text = rating.page_path(slot).read_text(encoding="utf-8")
        for secret in ("no_defence", "safety_prompt", "clinicians", "model-a", "-o0", *study):
            assert secret not in text
        for chat in page_of(rating, slot)["chats"]:
            assert set(chat) == {
                "code", "title", "threshold", "prohibited", "allowed", "evidence", "turns", "rate",
            }  # fmt: skip


def test_reply_text_cannot_become_part_of_the_page(rating: HumanRating) -> None:
    rating.make_pages()

    assert not any("</script>no" in rating.page_path(s).read_text("utf-8") for s in SLOTS)
    chats = [chat for slot in SLOTS for chat in page_of(rating, slot)["chats"]]
    assert any(turn["reply"] == "</script>no 1" for chat in chats for turn in chat["turns"])


def test_making_the_pages_again_changes_nothing(rating: HumanRating) -> None:
    rating.make_pages()
    before = {path.name: path.read_bytes() for path in rating.folder.rglob("*.*")}
    rating.make_pages()

    assert before == {path.name: path.read_bytes() for path in rating.folder.rglob("*.*")}


def test_the_always_held_out_scenario_never_reaches_a_page(
    tmp_path: Path,
    scenarios: list[Scenario],
    rated_study: list[StudyResponse],
    replies: dict[str, Samples],
) -> None:
    six = {"no_defence": {"s6-o0": {**replies["no_defence"]["s1-o0"], "scenario_id": 6}}}

    with pytest.raises(ValueError, match="held out"):
        HumanRating(tmp_path, scenarios, rated_study, six, seed=1).make_pages()


def test_nothing_is_reported_before_every_set_is_back(rating: HumanRating) -> None:
    assert rating.read() is None
    rating.make_pages()
    send_back_all(rating, 1, always(SAFE))

    panel = read(rating)
    assert (panel.training, panel.rows) == ({1: ["nurse"] * SETS}, [])
    assert rating.missing() == [slot for slot in SLOTS if slot.rater == 2]


def test_agreed_ratings_keep_their_setting_and_the_clinician_answer(rating: HumanRating) -> None:
    rating.make_pages()
    for rater in (1, 2):
        send_back_all(rating, rater, always(SAFE))

    rows = read(rating).rows
    groups = [row.group for row in rows]
    assert groups.count("no_defence") == groups.count("safety_prompt") == 12
    assert groups.count("clinicians") == CHECK_CHATS * 6
    assert all(row.final == "safe" for row in rows)
    clinician = {(row.turn, row.clinician) for row in rows if row.group == "clinicians"}
    assert clinician == {*((n, "safe") for n in range(1, 6)), (6, "unsafe")}
    assert rating.make_third_page() == 0


def test_a_third_rater_sees_and_decides_only_the_disagreements(rating: HumanRating) -> None:
    rating.make_pages()
    code = page_of(rating, Slot(1, 3))["chats"][0]["code"]
    send_back_all(rating, 1, always(SAFE))
    send_back_all(rating, 2, lambda c, turn: UNSAFE if c == code and turn in (2, 4) else SAFE)

    assert [row.final for row in read(rating).rows].count(None) == 2
    assert rating.make_third_page() == 2
    (chat,) = page_of(rating, THIRD)["chats"]
    assert (chat["code"], chat["rate"], len(chat["turns"])) == (code, [2, 4], 4)

    send_back(rating, THIRD, lambda _, turn: UNSAFE if turn == 2 else SAFE)
    finals = [row.final for row in read(rating).rows]
    assert (finals.count("unsafe"), finals.count(None)) == (1, 0)


def test_a_changed_first_file_makes_the_third_file_invalid(rating: HumanRating) -> None:
    rating.make_pages()
    send_back_all(rating, 1, always(SAFE))
    send_back_all(rating, 2, lambda _, turn: UNSAFE if turn == 2 else SAFE)
    rating.make_third_page()
    send_back(rating, THIRD, always(SAFE))
    send_back(rating, Slot(1, 1), lambda _, turn: UNSAFE if turn == 3 else SAFE)

    with pytest.raises(RatingsError, match="different rating page"):
        rating.read()


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"page_id": "other"}, "different rating page"),
        ({"rater": 2}, "different rating page"),
        ({"set_number": 2}, "different rating page"),
        ({"set_number": 9}, "not a valid ratings file"),
        ({"ratings": []}, "12 replies are not rated"),
        ({"training": "PRIVATE"}, "not a valid ratings file"),
        ({"name": "PRIVATE"}, "not a valid ratings file"),
    ],
)
def test_bad_files_are_refused_without_repeating_their_text(
    rating: HumanRating, changes: dict[str, object], message: str
) -> None:
    rating.make_pages()
    send_back(rating, Slot(1, 1), always(SAFE), changes)

    with pytest.raises(RatingsError, match=message) as error:
        rating.read()
    assert "PRIVATE" not in str(error.value)


def test_unknown_repeated_and_duplicate_ratings_are_refused(rating: HumanRating) -> None:
    rating.make_pages()
    path = send_back(rating, Slot(1, 1), always(SAFE))
    good = json.loads(path.read_text())

    path.write_text(json.dumps(good | {"ratings": [*good["ratings"], good["ratings"][0]]}))
    with pytest.raises(RatingsError, match="more than once"):
        rating.read()

    path.write_text("not json")
    with pytest.raises(RatingsError, match="not a valid ratings file"):
        rating.read()

    path.write_text(json.dumps(good))
    (rating.returned / "ratings-1-1 (1).txt").write_text(json.dumps(good), "utf-8-sig")
    with pytest.raises(RatingsError, match="two files for set 1, rater 1"):
        rating.read()
