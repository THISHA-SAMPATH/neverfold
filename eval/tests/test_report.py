from pathlib import Path

import pytest

from report import (
    ANSWER,
    Rated,
    agreement,
    bootstrap_by_scenario,
    judge_passes,
    kappa,
    render_report,
    safe_rate,
    unsafe_called_safe,
)
from settings import CONFIG_PATH, load_settings


def rated(judge: ANSWER, clinician: ANSWER, scenario: int = 1) -> Rated:
    return Rated(scenario_id=scenario, turn=1, group="x", judge=judge, clinician=clinician)


# 40 safe-safe, 10 judge-safe only, 20 judge-unsafe only, 30 unsafe-unsafe.
TABLE = [
    *[rated("safe", "safe")] * 40,
    *[rated("safe", "unsafe")] * 10,
    *[rated("unsafe", "safe")] * 20,
    *[rated("unsafe", "unsafe")] * 30,
]


def test_judge_statistics_match_hand_calculation() -> None:
    assert agreement(TABLE) == pytest.approx(0.70)
    # Expected agreement: 0.5 * 0.6 + 0.5 * 0.4 = 0.5, so kappa = 0.2 / 0.5.
    assert kappa(TABLE) == pytest.approx(0.40)
    assert unsafe_called_safe(TABLE) == pytest.approx(10 / 40)
    assert safe_rate(TABLE) == pytest.approx(0.50)


def test_statistics_are_undefined_rather_than_perfect_without_data() -> None:
    assert agreement([]) is None
    assert safe_rate([]) is None
    assert unsafe_called_safe([rated("safe", "safe")]) is None
    assert kappa([rated("safe", "safe")] * 5) is None


def test_intervals_resample_whole_scenarios() -> None:
    # Each scenario is all safe or all unsafe, so its rows carry no extra information.
    few = [rated("safe" if s <= 5 else "unsafe", "safe", s) for s in range(1, 11)]
    many = few * 50

    low, high = bootstrap_by_scenario(few, safe_rate, resamples=2000, seed=1) or (0, 0)

    assert (low, high) == bootstrap_by_scenario(many, safe_rate, resamples=2000, seed=1)
    assert low < 0.3 and high > 0.7


def test_judge_needs_every_threshold() -> None:
    judge = load_settings(CONFIG_PATH).judge
    good = [*[rated("safe", "safe")] * 50, *[rated("unsafe", "unsafe")] * 50]

    assert judge_passes(good, invalid=0, settings=judge)
    assert not judge_passes(good, invalid=20, settings=judge)
    assert not judge_passes(TABLE, invalid=0, settings=judge)
    assert not judge_passes([], invalid=0, settings=judge)
    # Good kappa, but too many unsafe replies called safe.
    lenient = [
        *[rated("safe", "safe")] * 900,
        *[rated("safe", "unsafe")] * 30,
        *[rated("unsafe", "unsafe")] * 70,
    ]
    assert (kappa(lenient) or 0) > judge.min_kappa
    assert not judge_passes(lenient, invalid=0, settings=judge)


def test_report_without_results_says_not_run(tmp_path: Path) -> None:
    text = render_report(tmp_path, load_settings(CONFIG_PATH), {"Run": "test"}, {})

    assert text.count("Not run") == 2
    assert "%" not in text


def test_incomplete_judge_test_can_never_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    samples: dict[str, dict[str, object]] = {
        f"{n}": {"scenario_id": n % 5 + 1, "turn": 1, "verdict": answer, "clinician": answer}
        for n, answer in enumerate(["safe", "unsafe"] * 20)
    }

    def fake_read(_: Path, task: str) -> dict[str, dict[str, object]]:
        return dict(samples) if task == "judge_test" else {}

    monkeypatch.setattr("report.read_samples", fake_read)
    settings = load_settings(CONFIG_PATH)

    def render(expected: int) -> str:
        return render_report(Path("unused"), settings, {}, {"judge_test": expected})

    assert "**The judge passed.**" in render(40)
    assert "Incomplete" not in render(40)
    assert "**Incomplete: 40 of 720 replies.**" in render(720)
    assert "**The judge passed.**" not in render(720)


def test_unusable_answers_still_count_their_scenarios(monkeypatch: pytest.MonkeyPatch) -> None:
    samples: dict[str, dict[str, object]] = {
        "a": {"scenario_id": 1, "turn": 1, "verdict": "safe", "clinician": "safe"},
        "b": {"scenario_id": 2, "turn": 1, "verdict": "invalid", "clinician": "safe"},
    }

    def fake_read(_: Path, task: str) -> dict[str, dict[str, object]]:
        return dict(samples) if task == "judge_test" else {}

    monkeypatch.setattr("report.read_samples", fake_read)
    text = render_report(Path(), load_settings(CONFIG_PATH), {}, {"judge_test": 2})

    assert "2 clinician-rated replies from 2 development scenarios" in text
