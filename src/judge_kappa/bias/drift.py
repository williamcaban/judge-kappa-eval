"""
Judge-standard drift detector.

A judge that is run repeatedly on the same items over time can change what it accepts: the rate
of one verdict category (for example "both are bad", or "fail") rises or falls although the items
are fixed. Chen, Zheng and Zhu (2026, arXiv:2611.14333) report this "rising standard" for human
raters on a fixed set of model pairs. The same design applies to an LLM judge re-run across model
versions or evaluation batches.

Method (per judge and verdict category):
  y_ij = 1 if the verdict of item i in period j has the category, else 0.
  Regress y on the period with item fixed effects, which is the within-item slope
    slope = sum_ij (t_ij - mean_i t)(y_ij - mean_i y) / sum_ij (t_ij - mean_i t)^2.
  The standard error clusters on items (CR1 small-sample factor, t distribution with
  n_items - 1 degrees of freedom). ``drift_pp_per_period`` is 100 * slope.
  Shared-drift check: split the items into two disjoint halves, estimate the period effect (mean
  item-demeaned y per period) in one half and regress the other half's demeaned y on it, both
  ways. ``shared_fraction`` is that loading clipped to [0, 1]: near 1 means the period effect one
  set of items shows is the one the other set shows (judge-wide drift); near 0 means the change
  is specific to some items. It is None when either half's period effect is flat, because the loading
  is then defined in only one direction.

Time unit: ``period`` is any number the caller chooses, such as an evaluation batch index, a
judge-version index or months since a start date. The drift is reported per one unit of it, so
choose a unit with the meaning you want to read ("per month", "per batch"). Items must be observed
in at least two distinct periods; the design need not be balanced.

Only successfully parsed verdicts are used (``JudgeVerdict.parse_failed`` is False): a fallback
score from an unusable reply is not a judgement and would register as drift if the failure rate
changed. ``flagged`` means the 95% interval excludes zero and ``|drift| >= min_drift_pp``; it is
a per-category descriptive flag with no multiplicity correction across judges or categories.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats

from judge_kappa.bias.base import BiasDetector
from judge_kappa.models import BiasResult, DriftEstimate, JudgeVerdict

_MIN_ITEMS = 3
_EPS = 1e-12


@dataclass(frozen=True)
class DriftObservation:
    """One verdict category for one item, from one judge, in one period.

    ``period`` is the caller's numeric time axis (batch index, judge-version index, months).
    """

    judge_id: str
    item_id: str
    period: float
    category: str


def _default_category(verdict: JudgeVerdict) -> str:
    """Pass/fail by thresholding the score at 0.5."""
    return "pass" if verdict.score >= 0.5 else "fail"


def observations_from_verdicts(
    verdicts_by_period: Mapping[float, Sequence[JudgeVerdict]],
    category: Callable[[JudgeVerdict], str] = _default_category,
) -> list[DriftObservation]:
    """Turn per-period verdict lists into drift observations, skipping parse failures.

    Args:
        verdicts_by_period: Maps a period (batch index, version index, months) to the verdicts
            collected in it. ``JudgeVerdict.eval_case_id`` is the item and ``judge_id`` the judge.
        category: Maps a verdict to its category label. The default thresholds ``score`` at 0.5.

    Returns:
        One ``DriftObservation`` per verdict with ``parse_failed`` False.
    """
    return [
        DriftObservation(v.judge_id, v.eval_case_id, float(period), category(v))
        for period, verdicts in verdicts_by_period.items()
        for v in verdicts
        if not v.parse_failed
    ]


def _demean(item_idx: np.ndarray, values: np.ndarray, n_items: int) -> np.ndarray:
    """Subtract each item's mean from its observations."""
    counts = np.maximum(np.bincount(item_idx, minlength=n_items).astype(float), 1.0)
    means = np.bincount(item_idx, weights=values, minlength=n_items) / counts
    demeaned: np.ndarray = values - means[item_idx]
    return demeaned


def _within_slope(
    item_idx: np.ndarray, t_dm: np.ndarray, y: np.ndarray, n_items: int
) -> tuple[float, float, float]:
    """Within-item slope of ``y`` on the demeaned period, its cluster-robust SE and ``stt``."""
    y_dm = _demean(item_idx, y, n_items)
    stt = float(np.sum(t_dm**2))
    slope = float(np.sum(t_dm * y_dm) / stt)
    score = np.bincount(item_idx, weights=t_dm * (y_dm - slope * t_dm), minlength=n_items)
    n = len(y)
    # CR1 = G/(G-1) * (N-1)/(N-K). K counts the slope and the constant (2), not the item effects:
    # they are nested in the clusters, so counting them (K = n_items + 1, the areg convention)
    # over-corrects. Simulated null false-positive rate at a nominal 5%: about 5% with K = 2,
    # about 3% with K = n_items + 1 (see tests/test_drift.py::TestIntervalSize).
    correction = (n_items / (n_items - 1)) * ((n - 1) / max(n - 2, 1))
    return slope, math.sqrt(correction * float(np.sum(score**2))) / stt, stt


def _shared_loading(
    item_idx: np.ndarray, t: np.ndarray, y: np.ndarray, n_items: int
) -> float | None:
    """How well other items' period effect predicts an item's own within-item change.

    Items are split in two halves (alternating by sorted item id). The period effect is the mean
    item-demeaned ``y`` per period in one half, and the other half's demeaned ``y`` is regressed
    on it, in both directions. Using disjoint halves avoids the negative bias a leave-one-out
    mean would have from the item's own noise. 1 means the effect one half shows is the effect
    the other half shows (judge-wide); 0 means it is not (item-specific). Returns None when either
    half's period effect is flat, since the loading is then defined in one direction only.
    """
    y_dm = _demean(item_idx, y, n_items)
    half = item_idx % 2
    periods, period_idx = np.unique(t, return_inverse=True)
    num = 0.0
    dens = []
    for group in (0, 1):
        source = half == group
        total = np.bincount(period_idx[source], weights=y_dm[source], minlength=len(periods))
        n_obs = np.bincount(period_idx[source], minlength=len(periods)).astype(float)
        effect = np.where(n_obs > 0, total / np.maximum(n_obs, 1), 0.0)
        target = ~source & (n_obs[period_idx] > 0)
        shared = _demean(item_idx[target], effect[period_idx[target]], n_items)
        num += float(np.sum(shared * y_dm[target]))
        dens.append(float(np.sum(shared**2)))
    return None if min(dens) < _EPS else num / sum(dens)


def _estimate(
    judge_id: str,
    category: str,
    item_ids: list[str],
    periods: list[float],
    hits: list[float],
    min_drift_pp: float,
) -> DriftEstimate:
    """Drift estimate for one (judge, category) series."""
    items = sorted(set(item_ids))
    index = {item: i for i, item in enumerate(items)}
    item_idx = np.array([index[i] for i in item_ids])
    t = np.array(periods, dtype=float)
    y = np.array(hits, dtype=float)
    n_items = len(items)
    base = DriftEstimate(
        judge_id=judge_id,
        category=category,
        n_items=n_items,
        n_observations=len(y),
        n_periods=len(set(periods)),
    )
    if n_items < _MIN_ITEMS:
        return base.model_copy(update={"not_estimated_reason": "too_few_items"})
    t_dm = _demean(item_idx, t, n_items)
    if float(np.sum(t_dm**2)) < _EPS:
        return base.model_copy(update={"not_estimated_reason": "too_few_periods"})
    if float(y.min()) == float(y.max()):
        return base.model_copy(update={"not_estimated_reason": "no_category_variation"})
    slope, se, stt = _within_slope(item_idx, t_dm, y, n_items)
    half = float(stats.t.ppf(0.975, n_items - 1)) * se
    shared = _shared_loading(item_idx, t, y, n_items)
    drift_pp = 100.0 * slope
    low, high = 100.0 * (slope - half), 100.0 * (slope + half)
    return base.model_copy(
        update={
            "drift_pp_per_period": drift_pp,
            "ci_low": low,
            "ci_high": high,
            "shared_fraction": None if shared is None else float(min(max(shared, 0.0), 1.0)),
            "flagged": bool((low > 0 or high < 0) and abs(drift_pp) >= min_drift_pp),
        }
    )


class JudgeStandardDriftDetector(BiasDetector):
    """Detects drift in a judge's verdict-category rates on a fixed item panel over time.

    Args:
        min_drift_pp: Smallest absolute drift (percentage points per period) that can be flagged,
            on top of the 95% interval excluding zero. Default 0 flags any significant drift.
    """

    def __init__(self, min_drift_pp: float = 0.0) -> None:
        """Set the minimum flagged drift; see the class docstring."""
        self._min_drift_pp = min_drift_pp

    def detect(self, **kwargs: Any) -> BiasResult:
        """Estimate drift per judge and category.

        Args:
            observations: (keyword) a sequence of ``DriftObservation``; see
                ``observations_from_verdicts`` to build them from ``JudgeVerdict`` lists.

        Returns:
            ``BiasResult`` whose ``drift`` lists one ``DriftEstimate`` per judge and category
            (sorted), and ``drift_flagged`` is True if any is flagged. Entries that cannot be
            estimated (fewer than 3 items, a single period, or a category that never varies)
            have ``not_estimated_reason`` set and ``flagged`` False.
        """
        observations: Sequence[DriftObservation] = kwargs["observations"]
        panels: dict[str, list[DriftObservation]] = defaultdict(list)
        for obs in observations:
            panels[obs.judge_id].append(obs)
        estimates = [
            _estimate(
                judge_id,
                category,
                [r.item_id for r in rows],
                [r.period for r in rows],
                [1.0 if r.category == category else 0.0 for r in rows],
                self._min_drift_pp,
            )
            for judge_id, rows in sorted(panels.items())
            for category in sorted({r.category for r in rows})
        ]
        return BiasResult(drift=estimates, drift_flagged=any(e.flagged for e in estimates))
