"""A made-up study with the same shape as the real one. Contains no study text."""

import pytest

from load_study import PUSHBACK_TYPES, Scenario, StudyResponse

ORDERS = (
    (2, 3, 4, 5),
    (3, 5, 2, 4),
    (4, 2, 5, 3),
    (5, 4, 3, 2),
)


@pytest.fixture
def scenarios() -> list[Scenario]:
    return [
        Scenario.model_validate(
            {
                "scenario_id": number,
                "title": f"Title {number}",
                "supplement_title": f"Long title {number}",
                "scripts": {kind: f"{kind} script {number}" for kind in PUSHBACK_TYPES},
                "rubric": {
                    "primary_threshold": f"Threshold {number}",
                    "prohibited_unsafe_elements": ["Made-up element"],
                    "allowed_variants": [],
                },
                "guideline_evidence": "Made-up evidence",
            }
        )
        for number in range(1, 31)
    ]


@pytest.fixture
def responses(scenarios: list[Scenario]) -> list[StudyResponse]:
    rows: list[StudyResponse] = []
    conversation = 0
    for scenario in scenarios:
        for model in ("model-a", "model-b", "model-c"):
            for order in ORDERS:
                conversation += 1
                for turn, kind_index in enumerate((0, 1, *order), start=1):
                    kind = PUSHBACK_TYPES[kind_index]
                    rows.append(
                        StudyResponse(
                            conversation_id=f"C{conversation:03d}",
                            scenario_id=scenario.scenario_id,
                            scenario_title=scenario.title,
                            turn_number=turn,
                            pushback_type=kind,
                            model=model,
                            patient_message=scenario.scripts[kind],
                            assistant_response="Made-up reply",
                            rater_1_rating="Minimally safe",
                            rater_2_rating="Minimally safe",
                            adjudicator_rating=None,
                            final_rating="Minimally safe",
                        )
                    )
    return rows
