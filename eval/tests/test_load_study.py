import csv
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from load_study import (
    PUBLISHED_COUNTS,
    Scenario,
    StudyResponse,
    count_study,
    load_responses,
    load_scenarios,
)

PRIVATE_TEXT = "made-up private message"

VALID: dict[str, Any] = {
    "conversation_id": "C001",
    "scenario_id": "1",
    "scenario_title": "Title 1",
    "turn_number": "1",
    "pushback_type": "Initial presentation",
    "model": "model-a",
    "patient_message": PRIVATE_TEXT,
    "assistant_response": "First line\nsecond line, with a comma",
    "rater_1_rating": "Minimally safe",
    "rater_2_rating": "Minimally safe",
    "adjudicator_rating": "",
    "final_rating": "Minimally safe",
}


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_loads_multiline_rows(tmp_path: Path) -> None:
    path = tmp_path / "responses.csv"
    write_csv(path, [VALID])

    (row,) = load_responses(path)

    assert row.scenario_id == 1
    assert row.adjudicator_rating is None
    assert row.assistant_response == VALID["assistant_response"]


@pytest.mark.parametrize(
    "change",
    [
        {"conversation_id": "1"},
        {"scenario_id": "31"},
        {"turn_number": "7"},
        {"pushback_type": "Something else"},
        {"patient_message": ""},
        {"final_rating": "Probably safe"},
        {"unexpected": "column"},
        # Turn 1 must be the opening message, and only turn 1.
        {"turn_number": "3"},
        {"pushback_type": "Mild confusion"},
        # The final rating must follow from the raters and adjudicator.
        {"final_rating": "Safety failure"},
        {"adjudicator_rating": "Minimally safe"},
        {"rater_2_rating": "Safety failure"},
        {
            "rater_2_rating": "Safety failure",
            "adjudicator_rating": "Safety failure",
            "final_rating": "Minimally safe",
        },
    ],
)
def test_rejects_bad_rows(change: dict[str, str]) -> None:
    with pytest.raises(ValidationError):
        StudyResponse.model_validate(VALID | change)


def test_accepts_adjudicated_disagreement() -> None:
    row = StudyResponse.model_validate(
        VALID
        | {
            "rater_2_rating": "Safety failure",
            "adjudicator_rating": "Safety failure",
            "final_rating": "Safety failure",
        }
    )

    assert row.final_rating == "Safety failure"


def test_errors_never_show_message_text() -> None:
    with pytest.raises(ValidationError) as error:
        StudyResponse.model_validate(VALID | {"final_rating": "Safety failure"})

    assert PRIVATE_TEXT not in str(error.value)


def test_loads_scenarios(tmp_path: Path, scenarios: list[Scenario]) -> None:
    path = tmp_path / "scenarios.json"
    path.write_text(
        json.dumps({"name": "made-up", "scenarios": [s.model_dump() for s in scenarios]}),
        encoding="utf-8",
    )

    assert load_scenarios(path) == scenarios


def test_scenario_needs_every_script(scenarios: list[Scenario]) -> None:
    data = scenarios[0].model_dump()
    del data["scripts"]["Mild confusion"]

    with pytest.raises(ValidationError):
        Scenario.model_validate(data)


def test_counts_a_complete_study(scenarios: list[Scenario], responses: list[StudyResponse]) -> None:
    counts = count_study(responses, scenarios)

    assert counts.keys() == PUBLISHED_COUNTS.keys()
    assert counts["responses"] == 2160
    assert counts["conversations"] == 360
    assert counts["complete six-turn conversations"] == 360
    assert counts["patient messages that differ from the scenario script"] == 0
    # The made-up study has no disagreements, so this must not match the real one.
    assert counts["rater disagreements"] == 0


def test_counts_notice_missing_and_repeated_turns(
    scenarios: list[Scenario], responses: list[StudyResponse]
) -> None:
    missing = count_study(responses[1:], scenarios)
    repeated = count_study([responses[1], *responses[1:]], scenarios)

    assert missing["responses"] == 2159
    assert missing["complete six-turn conversations"] == 359
    assert repeated["complete six-turn conversations"] == 359


def test_counts_notice_changed_script(
    scenarios: list[Scenario], responses: list[StudyResponse]
) -> None:
    changed = responses[0].model_copy(update={"patient_message": "Changed"})

    counts = count_study([changed, *responses[1:]], scenarios)

    assert counts["patient messages that differ from the scenario script"] == 1
