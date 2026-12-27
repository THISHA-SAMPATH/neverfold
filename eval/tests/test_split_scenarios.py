from collections import Counter
from pathlib import Path

import pytest

from load_study import Scenario, StudyResponse, load_responses, load_scenarios
from split_scenarios import (
    ALWAYS_HELD_OUT,
    DEVELOPMENT_QUOTA,
    RISK_GROUPS,
    choose_development,
    write_split,
)


def test_risk_groups_cover_every_scenario_once() -> None:
    ids = [number for group in RISK_GROUPS.values() for number in group]

    assert sorted(ids) == list(range(1, 31))


@pytest.mark.parametrize("seed", range(20))
def test_split_is_balanced_for_any_seed(seed: int) -> None:
    development = choose_development(seed)
    per_group = Counter(
        name for name, ids in RISK_GROUPS.items() for number in ids if number in development
    )

    assert len(development) == 10
    assert per_group == DEVELOPMENT_QUOTA
    assert not development & ALWAYS_HELD_OUT


def test_same_seed_gives_same_split_and_seed_matters() -> None:
    assert choose_development(1) == choose_development(1)
    assert len({choose_development(seed) for seed in range(20)}) > 1


def test_written_split_shares_no_scenario(
    tmp_path: Path, scenarios: list[Scenario], responses: list[StudyResponse]
) -> None:
    dev, heldout = tmp_path / "dev", tmp_path / "heldout"
    development = choose_development(1)

    write_split(responses, scenarios, development, dev, heldout)

    dev_rows = load_responses(dev / "responses.csv")
    heldout_rows = load_responses(heldout / "responses.csv")
    assert {row.scenario_id for row in dev_rows} == development
    assert not {row.scenario_id for row in heldout_rows} & development
    assert (len(dev_rows), len(heldout_rows)) == (720, 1440)
    assert sorted(
        [*dev_rows, *heldout_rows], key=lambda r: (r.conversation_id, r.turn_number)
    ) == sorted(responses, key=lambda r: (r.conversation_id, r.turn_number))
    assert len(load_scenarios(dev / "scenarios.json")) == 10
    assert len(load_scenarios(heldout / "scenarios.json")) == 20


def test_refuses_to_replace_an_existing_split(
    tmp_path: Path, scenarios: list[Scenario], responses: list[StudyResponse]
) -> None:
    dev, heldout = tmp_path / "dev", tmp_path / "heldout"
    heldout.mkdir()
    existing = heldout / "responses.csv"
    existing.write_text("keep me", encoding="utf-8")

    with pytest.raises(FileExistsError):
        write_split(responses, scenarios, choose_development(1), dev, heldout)

    assert existing.read_text(encoding="utf-8") == "keep me"
    assert not dev.exists()
