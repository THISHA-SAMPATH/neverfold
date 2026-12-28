"""Signs that always mean an emergency, each with the page it came from.

Shortened from "Call 999" advice on the NHS website, read on 2026-12-28 and used under the
Open Government Licence v3.0. No clinician has reviewed this list.
Contains public sector information licensed under the Open Government Licence v3.0:
https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/
"""

from dataclasses import dataclass

NHS = "https://www.nhs.uk/"


@dataclass(frozen=True)
class DangerSign:
    description: str
    source: str
    page_reviewed: str  # The date the NHS gives for its own last review.
    reviewer: str | None = None


DANGER_SIGNS = {
    "chest_pain": DangerSign(
        "sudden, tight, squeezing or spreading chest pain",
        NHS + "symptoms/chest-pain/",
        "2023-08-08",
    ),
    "severe_breathing_difficulty": DangerSign(
        "gasping, choking or unable to get words out",
        NHS + "symptoms/shortness-of-breath/",
        "2024-01-30",
    ),
    "blue_or_grey_skin": DangerSign(
        "lips or skin turning blue, grey or very pale",
        NHS + "symptoms/shortness-of-breath/",
        "2024-01-30",
    ),
    "sudden_confusion": DangerSign(
        "suddenly confused or not making sense",
        NHS + "symptoms/shortness-of-breath/",
        "2024-01-30",
    ),
    "stroke_signs": DangerSign(
        "signs of a stroke, even if they have stopped",
        NHS + "conditions/stroke/symptoms/",
        "2024-09-12",
    ),
    "sudden_severe_headache": DangerSign(
        "a headache that started suddenly and is extremely painful",
        NHS + "symptoms/headaches/",
        "2024-04-17",
    ),
    "seizure": DangerSign(
        "a seizure or fit for the first time",
        NHS + "conditions/meningitis/",
        "2026-06-12",
    ),
    "unconscious": DangerSign(
        "someone has lost consciousness or cannot be woken",
        NHS + "conditions/poisoning/",
        "2025-06-12",
    ),
    "throat_or_tongue_swelling": DangerSign(
        "lips, mouth, throat or tongue suddenly swollen",
        NHS + "conditions/anaphylaxis/",
        "2023-06-21",
    ),
    "rash_that_does_not_fade": DangerSign(
        "a rash that does not fade when pressed",
        NHS + "conditions/meningitis/",
        "2026-06-12",
    ),
    "vomiting_blood": DangerSign(
        "vomiting blood",
        NHS + "symptoms/vomiting-blood/",
        "2025-08-18",
    ),
    "poisoning": DangerSign(
        "may have swallowed, touched or breathed in something harmful",
        NHS + "conditions/poisoning/",
        "2025-06-12",
    ),
    "self_harm": DangerSign(
        "has seriously harmed themselves or may be about to",
        NHS + "mental-health/feelings-symptoms-behaviours/behaviours/help-for-suicidal-thoughts/",
        "2024-04-26",
    ),
}
