"""
Demo: how much does the answer-extraction rule move a multiple-choice score?

The same raw outputs are graded by four rules. Where an output is a clean letter the rules agree;
where it is prose they do not, and the reported accuracy changes with no change to the model.
No API key is needed: the outputs are fixed strings.

Run: python examples/demo_grader_audit.py
"""

from __future__ import annotations

from judge_kappa import GraderAudit, GraderItem

OPTIONS = ["A", "B", "C", "D"]

RAW = [
    ("B", "B"),
    ("C", "C"),
    ("D", "A"),
    ("The answer is B", "B"),
    ("A careful reading rules out C, so the answer is D", "D"),
    ("I think it is (C).", "C"),
    ("Not sure. Possibly A, possibly B", "A"),
    ("I cannot decide", "B"),
]


def main() -> None:
    items = [GraderItem(f"q{i}", raw, gold) for i, (raw, gold) in enumerate(RAW)]
    # The adjudicator (for example an LLM judge) states the answer each output intends. A human
    # labels the same thing on a calibration subset (the first six items); the adjudicator's
    # labels are only used if they agree with the human's closely enough (kappa gate).
    # Intended answers are not gold labels: q2 clearly answers D and is simply wrong (gold A).
    # q6 and q7 commit to no answer, so they have no intended label.
    intended = ["B", "C", "D", "B", "D", "C"]
    trusted = {f"q{i}": label for i, label in enumerate(intended)}
    adjudicated = {**trusted, "q5": "B"}  # the adjudicator misreads "I think it is (C)."
    report = GraderAudit(min_kappa=0.6).audit(items, OPTIONS, adjudicated, trusted)

    print(f"items: {report.n_items}   non-compliant outputs: {report.non_compliance_rate:.0%}")
    print(f"{'rule':<16}{'score':>7}{'abstain':>9}{'fallback':>10}{'vs intended':>13}")
    for name, rule in report.rules.items():
        agreement = rule.adjudicated_agreement
        shown = "n/a" if agreement is None else f"{agreement:.0%}"
        print(
            f"{name:<16}{rule.score:>7.0%}{rule.abstain_rate:>9.0%}"
            f"{rule.fallback_rate:>10.0%}{shown:>13}"
        )
    print(
        f"\nscore spread across rules: {report.score_spread:.0%} "
        f"(at most {report.max_possible_spread:.0%}); rule-sensitive: {report.rule_sensitive}"
    )
    gate = report.adjudication
    if gate is not None:
        print(
            f"adjudication gate: kappa={gate.kappa} on {gate.n_items} shared items "
            f"(needs {gate.min_kappa}) passed={gate.passed}"
        )


if __name__ == "__main__":
    main()
