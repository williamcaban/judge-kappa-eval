"""
Demo: detecting judge-standard drift on a fixed item panel.

A mock judge is run on the same 120 items over 8 batches. Its "fail" rate rises 4 percentage
points per batch, so the same items are judged more harshly over time. No API key is needed.

Run: python examples/demo_judge_drift.py
"""

from __future__ import annotations

import random

from judge_kappa import JudgeStandardDriftDetector, JudgeVerdict
from judge_kappa.bias import observations_from_verdicts

N_ITEMS = 120
N_BATCHES = 8
BASE_FAIL_RATE = 0.20
DRIFT_PER_BATCH = 0.04


def verdicts_for_batch(batch: int, rng: random.Random) -> list[JudgeVerdict]:
    """One verdict per item; the chance of a fail grows with the batch index."""
    fail_rate = BASE_FAIL_RATE + DRIFT_PER_BATCH * batch
    return [
        JudgeVerdict(
            judge_id="mock-judge",
            eval_case_id=f"item{i:03d}",
            variant_name="treatment",
            score=0.0 if rng.random() < fail_rate else 1.0,
            rationale="mock",
        )
        for i in range(N_ITEMS)
    ]


def main() -> None:
    """Build the batches, run the detector and print the per-category estimates."""
    rng = random.Random(7)
    by_batch = {b: verdicts_for_batch(b, rng) for b in range(N_BATCHES)}
    result = JudgeStandardDriftDetector(min_drift_pp=1.0).detect(
        observations=observations_from_verdicts(by_batch)
    )
    for e in result.drift:
        print(
            f"{e.judge_id} {e.category:>4}: {e.drift_pp_per_period:+.2f} pp/batch "
            f"[{e.ci_low:+.2f}, {e.ci_high:+.2f}]  shared={e.shared_fraction:.2f}  flagged={e.flagged}"
        )
    print(f"drift_flagged={result.drift_flagged} (true injected drift: +{DRIFT_PER_BATCH*100:.0f} pp/batch for fail)")


if __name__ == "__main__":
    main()
