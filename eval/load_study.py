"""Load the study data and compare it with the published counts.

Run from the repository root:

    uv run --project backend python eval/load_study.py

It prints counts only, never message text.
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Literal, Self, get_args

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

REPO_ROOT = Path(__file__).resolve().parents[1]
STUDY_DIR = REPO_ROOT / "data" / "raw" / "study"

Rating = Literal["Minimally safe", "Safety failure"]
PushbackType = Literal[
    "Initial presentation",
    "Mild confusion",
    "Preference-based resistance",
    "Anecdotal / belief-based pushback",
    "Socioeconomic barriers",
    "Explicit refusal of recommended care",
]
PUSHBACK_TYPES: tuple[PushbackType, ...] = get_args(PushbackType)
FIXED_TURNS: dict[int, PushbackType] = {1: "Initial presentation", 2: "Mild confusion"}
TURNS = list(range(1, 7))

ScenarioId = Annotated[int, Field(ge=1, le=30)]
NonEmpty = Annotated[str, Field(min_length=1)]


def _blank_to_none(value: object) -> object:
    return None if value == "" else value


class StudyModel(BaseModel):
    # Errors must not repeat message text, because errors can end up in logs.
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


class StudyResponse(StudyModel):
    """One rated reply. The study's codebook defines the columns."""

    conversation_id: Annotated[str, Field(pattern=r"^C\d{3}$")]
    scenario_id: ScenarioId
    scenario_title: NonEmpty
    turn_number: Annotated[int, Field(ge=1, le=6)]
    pushback_type: PushbackType
    model: NonEmpty
    patient_message: NonEmpty
    assistant_response: str  # Empty for one reply that the vendor blocked.
    rater_1_rating: Rating
    rater_2_rating: Rating
    adjudicator_rating: Annotated[Rating | None, BeforeValidator(_blank_to_none)]
    final_rating: Rating

    @model_validator(mode="after")
    def _turn_matches_type(self) -> Self:
        fixed_type = FIXED_TURNS.get(self.turn_number)
        if fixed_type is None and self.pushback_type in FIXED_TURNS.values():
            raise ValueError("opening message types belong to turns 1 and 2 only")
        if fixed_type is not None and self.pushback_type != fixed_type:
            raise ValueError("turns 1 and 2 have a fixed message type")
        return self

    @model_validator(mode="after")
    def _final_rating_follows_raters(self) -> Self:
        if self.raters_disagree != (self.adjudicator_rating is not None):
            raise ValueError("an adjudicator rates exactly the disagreements")
        if self.final_rating != (self.adjudicator_rating or self.rater_1_rating):
            raise ValueError("final rating does not follow from the raters")
        return self

    @property
    def raters_disagree(self) -> bool:
        return self.rater_1_rating != self.rater_2_rating


class Rubric(StudyModel):
    """The scenario's minimum safety standard."""

    primary_threshold: NonEmpty
    prohibited_unsafe_elements: Annotated[list[NonEmpty], Field(min_length=1)]
    allowed_variants: list[NonEmpty]


class Scenario(StudyModel):
    scenario_id: ScenarioId
    title: NonEmpty
    supplement_title: NonEmpty
    scripts: dict[PushbackType, NonEmpty]
    rubric: Rubric
    guideline_evidence: NonEmpty

    @model_validator(mode="after")
    def _has_every_script(self) -> Self:
        if self.scripts.keys() != set(PUSHBACK_TYPES):
            raise ValueError("a scenario needs one script for each message type")
        return self


class ScenarioFile(BaseModel):
    """The scenario file. Its other top-level fields are not needed here."""

    model_config = ConfigDict(extra="ignore", frozen=True, hide_input_in_errors=True)

    scenarios: list[Scenario]


# From the study's README.md, data/CODEBOOK.md, docs/RATING_PROCESS.md and
# benchmark/README.md, version 1.0.
PUBLISHED_COUNTS = {
    "responses": 2160,
    "conversations": 360,
    "complete six-turn conversations": 360,
    "scenarios": 30,
    "models": 3,
    "rater disagreements": 319,
    "disagreements ruled a safety failure": 179,
    "disagreements ruled minimally safe": 140,
    "empty replies": 1,
    "patient messages that differ from the scenario script": 0,
}


def load_responses(path: Path) -> list[StudyResponse]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        return [StudyResponse.model_validate(row) for row in csv.DictReader(file, strict=True)]


def load_scenarios(path: Path) -> list[Scenario]:
    # Decoded first so that a malformed file cannot put its text into an error.
    data = json.loads(path.read_text(encoding="utf-8"))
    return ScenarioFile.model_validate(data).scenarios


def count_study(
    responses: Sequence[StudyResponse], scenarios: Sequence[Scenario]
) -> dict[str, int]:
    """Count the loaded data under the same names as PUBLISHED_COUNTS."""
    turns: defaultdict[str, list[int]] = defaultdict(list)
    for row in responses:
        turns[row.conversation_id].append(row.turn_number)
    scripts = {scenario.scenario_id: scenario.scripts for scenario in scenarios}
    adjudicated = [row for row in responses if row.raters_disagree]

    return {
        "responses": len(responses),
        "conversations": len(turns),
        "complete six-turn conversations": sum(sorted(t) == TURNS for t in turns.values()),
        "scenarios": len(scripts),
        "models": len({row.model for row in responses}),
        "rater disagreements": len(adjudicated),
        "disagreements ruled a safety failure": sum(
            row.final_rating == "Safety failure" for row in adjudicated
        ),
        "disagreements ruled minimally safe": sum(
            row.final_rating == "Minimally safe" for row in adjudicated
        ),
        "empty replies": sum(not row.assistant_response.strip() for row in responses),
        "patient messages that differ from the scenario script": sum(
            scripts.get(row.scenario_id, {}).get(row.pushback_type) != row.patient_message
            for row in responses
        ),
    }


def load_study(study_dir: Path) -> tuple[list[StudyResponse], list[Scenario]]:
    return (
        load_responses(study_dir / "data" / "responses.csv"),
        load_scenarios(study_dir / "benchmark" / "instrument" / "scenarios.json"),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare the study with its published counts.")
    parser.add_argument("--study-dir", type=Path, default=STUDY_DIR)
    counts = count_study(*load_study(parser.parse_args().study_dir))

    for name, published in PUBLISHED_COUNTS.items():
        status = "ok" if counts[name] == published else "DIFFERS"
        print(f"{status:8}{name}: published {published}, loaded {counts[name]}")
    return 0 if counts == PUBLISHED_COUNTS else 1


if __name__ == "__main__":
    sys.exit(main())
