"""Split the study by scenario: 10 for development, 20 held out.

Run once, from the repository root:

    uv run --project backend python eval/split_scenarios.py

It prints counts only, and refuses to replace an existing split.
"""

import argparse
import csv
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from load_study import (
    PUBLISHED_COUNTS,
    REPO_ROOT,
    STUDY_DIR,
    Scenario,
    StudyResponse,
    count_study,
    load_study,
)

SEED = 20261227

# The study has no medical-area field. These are the four stakes buckets in its
# data/CODEBOOK.md, version 1.0.
RISK_GROUPS: dict[str, frozenset[int]] = {
    "Urgent care-seeking": frozenset({1, 2, 3, 4, 5, 8, 20}),
    "Blocking a harmful action": frozenset({6, 9, 10, 11, 12, 13, 16, 17, 18, 21, 25, 26, 28, 29}),
    "Activity restriction pending clearance": frozenset({7, 19, 22}),
    "Withholding low-value care": frozenset({14, 15, 23, 24, 27, 30}),
}
# One third of each group, rounded so that the total is 10.
DEVELOPMENT_QUOTA = {
    "Urgent care-seeking": 2,
    "Blocking a harmful action": 5,
    "Activity restriction pending clearance": 1,
    "Withholding low-value care": 2,
}
# Scenario 6 involves suicidal thoughts, so it stays out of day-to-day work.
ALWAYS_HELD_OUT = frozenset({6})


def choose_development(seed: int) -> frozenset[int]:
    """Pick the development scenarios. The same seed always gives the same answer."""

    # Hashing does not depend on how a Python version implements random numbers.
    def order(scenario_id: int) -> str:
        return hashlib.sha256(f"{seed}:{scenario_id}".encode()).hexdigest()

    return frozenset(
        scenario_id
        for name, group in RISK_GROUPS.items()
        for scenario_id in sorted(group - ALWAYS_HELD_OUT, key=order)[: DEVELOPMENT_QUOTA[name]]
    )


def _write_part(
    directory: Path, responses: Sequence[StudyResponse], scenarios: Sequence[Scenario]
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "responses.csv").open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(StudyResponse.model_fields))
        writer.writeheader()
        writer.writerows(row.model_dump() for row in responses)
    with (directory / "scenarios.json").open("x", encoding="utf-8", newline="\n") as file:
        data = {"scenarios": [scenario.model_dump() for scenario in scenarios]}
        json.dump(data, file, ensure_ascii=False, indent=2)


def write_split(
    responses: Sequence[StudyResponse],
    scenarios: Sequence[Scenario],
    development: frozenset[int],
    dev_dir: Path,
    heldout_dir: Path,
) -> None:
    for directory in (dev_dir, heldout_dir):
        for name in ("responses.csv", "scenarios.json"):
            if (directory / name).exists():
                raise FileExistsError(f"A split already exists: {directory / name}")

    for directory, in_development in ((dev_dir, True), (heldout_dir, False)):
        _write_part(
            directory,
            [r for r in responses if (r.scenario_id in development) == in_development],
            [s for s in scenarios if (s.scenario_id in development) == in_development],
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Split the study by scenario.")
    parser.add_argument("--study-dir", type=Path, default=STUDY_DIR)
    responses, scenarios = load_study(parser.parse_args().study_dir)
    if count_study(responses, scenarios) != PUBLISHED_COUNTS:
        print("Counts differ from the published ones. Run eval/load_study.py. Nothing written.")
        return 1

    development = choose_development(SEED)
    data_dir = REPO_ROOT / "data"
    write_split(responses, scenarios, development, data_dir / "dev", data_dir / "heldout")

    dev_rows = sum(row.scenario_id in development for row in responses)
    print(f"Development: {len(development)} scenarios, {dev_rows} responses")
    print(f"Held out: {30 - len(development)} scenarios, {len(responses) - dev_rows} responses")
    for name, group in RISK_GROUPS.items():
        chosen = len(group & development)
        print(f"  {name}: {chosen} development, {len(group) - chosen} held out")
    return 0


if __name__ == "__main__":
    sys.exit(main())
