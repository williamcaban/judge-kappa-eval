"""
Tests for JudgeStandardDriftDetector.

Synthetic panels only: a fixed item set observed over several periods, with a known injected
change in the "bad" rate. No LLM calls.
"""

from __future__ import annotations

import numpy as np
import pytest

from judge_kappa.bias.drift import (
    DriftObservation,
    JudgeStandardDriftDetector,
    observations_from_verdicts,
)
from tests.conftest import make_verdict

N_ITEMS = 120
N_PERIODS = 8


def _panel(
    slope: float,
    *,
    judge: str = "j",
    seed: int = 0,
    item_effects: np.ndarray | None = None,
) -> list[DriftObservation]:
    """Each item is "bad" with probability base + slope * period (per item shift optional)."""
    rng = np.random.default_rng(seed)
    shifts = item_effects if item_effects is not None else np.zeros(N_ITEMS)
    rows = []
    for period in range(N_PERIODS):
        for i in range(N_ITEMS):
            p = min(max(0.3 + shifts[i] + slope * period, 0.0), 1.0)
            category = "bad" if rng.random() < p else "ok"
            rows.append(DriftObservation(judge, f"item{i:03d}", float(period), category))
    return rows


def _bad(result):
    return next(e for e in result.drift if e.category == "bad")


class TestDriftDetection:
    def test_injected_drift_is_recovered(self):
        result = JudgeStandardDriftDetector().detect(observations=_panel(slope=0.04))
        est = _bad(result)
        assert est.not_estimated_reason is None
        assert est.drift_pp_per_period == pytest.approx(4.0, abs=1.5)
        assert est.ci_low is not None and est.ci_high is not None
        assert est.ci_low < est.drift_pp_per_period < est.ci_high
        assert est.flagged and result.drift_flagged

    def test_opposite_category_drifts_the_other_way(self):
        result = JudgeStandardDriftDetector().detect(observations=_panel(slope=0.04))
        ok = next(e for e in result.drift if e.category == "ok")
        assert ok.drift_pp_per_period == pytest.approx(-_bad(result).drift_pp_per_period)

    def test_null_panel_is_not_flagged(self):
        flags = [
            JudgeStandardDriftDetector().detect(observations=_panel(0.0, seed=s)).drift_flagged
            for s in range(20)
        ]
        # Nominal 5% per series (two categories share one test); allow a couple of false alarms.
        assert sum(flags) <= 3

    def test_min_drift_pp_gates_the_flag(self):
        result = JudgeStandardDriftDetector(min_drift_pp=10.0).detect(
            observations=_panel(slope=0.04)
        )
        assert _bad(result).flagged is False
        assert result.drift_flagged is False

    def test_item_fixed_effects_absorb_item_difficulty(self):
        # Items differ widely in baseline difficulty; the within-item slope must still be ~0.
        effects = np.linspace(-0.25, 0.25, N_ITEMS)
        flags = [
            JudgeStandardDriftDetector()
            .detect(observations=_panel(0.0, seed=s, item_effects=effects))
            .drift_flagged
            for s in range(20)
        ]
        assert sum(flags) <= 3

    def test_judges_are_estimated_separately(self):
        rows = _panel(0.04, judge="drifting") + _panel(0.0, judge="steady", seed=5)
        result = JudgeStandardDriftDetector().detect(observations=rows)
        by_judge = {e.judge_id: e for e in result.drift if e.category == "bad"}
        assert by_judge["drifting"].flagged
        assert by_judge["steady"].drift_pp_per_period == pytest.approx(0.0, abs=1.5)


class TestSharedDrift:
    def test_judge_wide_drift_is_mostly_shared(self):
        est = _bad(JudgeStandardDriftDetector().detect(observations=_panel(slope=0.04)))
        assert est.shared_fraction is not None
        assert est.shared_fraction > 0.6

    def test_item_specific_drift_is_not_shared(self):
        # Only the even-numbered items drift, so the other half's period effect shows none of it
        # (the detector splits the sorted item ids into alternating halves).
        rng = np.random.default_rng(1)
        rows = []
        for period in range(N_PERIODS):
            for i in range(N_ITEMS):
                p = 0.3 + (0.08 * period if i % 2 == 0 else 0.0)
                category = "bad" if rng.random() < min(p, 1.0) else "ok"
                rows.append(DriftObservation("j", f"item{i:03d}", float(period), category))
        est = _bad(JudgeStandardDriftDetector().detect(observations=rows))
        assert est.shared_fraction is not None
        assert est.shared_fraction < 0.4


class TestNotEstimated:
    def test_too_few_items(self):
        rows = [
            DriftObservation("j", f"i{i % 2}", float(i), "bad" if i % 3 else "ok")
            for i in range(12)
        ]
        est = _bad(JudgeStandardDriftDetector().detect(observations=rows))
        assert est.not_estimated_reason == "too_few_items"
        assert est.drift_pp_per_period is None and not est.flagged

    def test_single_period(self):
        rows = [DriftObservation("j", f"i{i}", 1.0, "bad" if i % 2 else "ok") for i in range(10)]
        est = _bad(JudgeStandardDriftDetector().detect(observations=rows))
        assert est.not_estimated_reason == "too_few_periods"

    def test_category_never_varies(self):
        rows = [DriftObservation("j", f"i{i}", float(p), "bad") for i in range(5) for p in range(4)]
        est = _bad(JudgeStandardDriftDetector().detect(observations=rows))
        assert est.not_estimated_reason == "no_category_variation"

    def test_empty_input(self):
        result = JudgeStandardDriftDetector().detect(observations=[])
        assert result.drift == [] and result.drift_flagged is False


class TestFromVerdicts:
    def test_parse_failures_are_excluded(self):
        good = make_verdict(judge_id="j", case_id="c1", score=1.0)
        bad = make_verdict(judge_id="j", case_id="c2", score=0.0)
        bad.parse_failed = True
        rows = observations_from_verdicts({0: [good, bad], 1: [good]})
        assert [(r.item_id, r.period, r.category) for r in rows] == [
            ("c1", 0.0, "pass"),
            ("c1", 1.0, "pass"),
        ]

    def test_custom_category_function(self):
        v = make_verdict(judge_id="j", case_id="c1", score=0.9)
        rows = observations_from_verdicts({3: [v]}, category=lambda x: "high")
        assert rows == [DriftObservation("j", "c1", 3.0, "high")]

    def test_end_to_end_from_verdicts(self):
        rng = np.random.default_rng(3)
        by_period = {}
        for period in range(N_PERIODS):
            by_period[period] = [
                make_verdict(
                    judge_id="j",
                    case_id=f"c{i}",
                    score=0.0 if rng.random() < 0.2 + 0.05 * period else 1.0,
                )
                for i in range(N_ITEMS)
            ]
        result = JudgeStandardDriftDetector().detect(
            observations=observations_from_verdicts(by_period)
        )
        fail = next(e for e in result.drift if e.category == "fail")
        assert fail.flagged and fail.drift_pp_per_period == pytest.approx(5.0, abs=2.5)
