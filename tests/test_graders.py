"""Tests for the grader fallback-rule audit. Synthetic outputs only; no LLM calls."""

from __future__ import annotations

import time

import pytest

from judge_kappa.graders import (
    GraderAudit,
    GraderItem,
    RuleOutcome,
    abstain,
    is_clean_answer,
    regex_first,
    regex_last,
    snap_to_closest,
)

OPTIONS = ["A", "B", "C", "D"]


def _items(rows: list[tuple[str, str]]) -> list[GraderItem]:
    return [GraderItem(f"q{i}", raw, gold) for i, (raw, gold) in enumerate(rows)]


def _always_a(text: str, options: list[str]) -> RuleOutcome:
    return RuleOutcome("A", True)


class TestRules:
    @pytest.mark.parametrize("text", ["B", " b ", "(B)", "B.", " (b). ", "B)"])
    def test_clean_answers(self, text):
        assert is_clean_answer(text, OPTIONS) == "B"

    @pytest.mark.parametrize("text", ["", "The answer is B", "BC", "E", "A or B", "B because"])
    def test_not_clean(self, text):
        assert is_clean_answer(text, OPTIONS) is None

    def test_clean_answer_returns_label_as_written(self):
        assert is_clean_answer("b", ["A", "B"]) == "B"

    def test_all_rules_agree_on_clean_output(self):
        for rule in (abstain, regex_first, regex_last, snap_to_closest):
            assert rule("C", OPTIONS) == RuleOutcome("C", False)

    def test_abstain_refuses_prose(self):
        assert abstain("The answer is B", OPTIONS) == RuleOutcome(None)

    def test_regex_first_vs_last_on_prose(self):
        text = "A careful read suggests it is not C, so the answer is B"
        assert regex_first(text, OPTIONS) == RuleOutcome("A", True)    # the article "A"
        assert regex_last(text, OPTIONS) == RuleOutcome("B", True)

    def test_regex_ignores_letters_inside_words(self):
        assert regex_first("Because", OPTIONS) == RuleOutcome(None)

    def test_regex_prefers_longer_labels(self):
        assert regex_first("answer: AB", ["A", "AB"]) == RuleOutcome("AB", True)

    def test_snap_never_abstains(self):
        outcome = snap_to_closest("no idea at all", OPTIONS)
        assert outcome.label in OPTIONS and outcome.fallback

    @pytest.mark.parametrize("text", ["red apple", " Red Apple. ", "(red apple)", "red apple)"])
    def test_multi_word_option_is_clean(self, text):
        assert is_clean_answer(text, ["red apple", "blue whale"]) == "red apple"

    def test_multi_word_option_is_not_non_compliant(self):
        options = ["red apple", "blue whale"]
        items = _items([("red apple", "red apple"), ("Blue Whale", "blue whale")])
        report = GraderAudit().audit(items, options)
        assert report.non_compliance_rate == 0.0
        assert report.rules["abstain"].abstain_rate == 0.0
        assert report.rules["abstain"].score == 1.0
        assert report.score_spread == 0.0

    def test_multi_word_option_inside_prose_is_found_case_insensitively(self):
        options = ["red apple", "blue whale"]
        assert regex_first("I pick the RED APPLE here", options) == RuleOutcome("red apple", True)

    def test_single_letter_labels_match_prose_case_sensitively(self):
        # lower-case "a" is an ordinary word, so it is not an option token; "b" is not "B".
        assert regex_first("a good guess is b", OPTIONS) == RuleOutcome(None)
        assert regex_first("a good guess is B", OPTIONS) == RuleOutcome("B", True)

    def test_clean_answer_is_case_insensitive_but_prose_is_not(self):
        assert abstain("b", OPTIONS) == RuleOutcome("B")
        assert regex_last("the answer is b", OPTIONS) == RuleOutcome(None)

    def test_snap_chooses_most_similar_option_text(self):
        options = ["red apple", "blue whale"]
        assert snap_to_closest("a blue whale", options).label == "blue whale"


class TestAudit:
    def test_clean_outputs_give_no_spread(self):
        report = GraderAudit().audit(_items([("A", "A"), ("B", "C"), ("D", "D")]), OPTIONS)
        assert report.non_compliance_rate == 0.0
        assert report.score_spread == 0.0
        assert not report.rule_sensitive
        assert all(r.score == pytest.approx(2 / 3, abs=1e-6) for r in report.rules.values())
        assert all(d.rate == 0.0 for d in report.pairwise_disagreement)

    def test_rule_choice_moves_score_only_through_unclean_outputs(self):
        rows = [
            ("A", "A"),                                                   # clean, right
            ("C", "B"),                                                   # clean, wrong
            ("The answer is B", "B"),                                     # prose
            ("A careful read: not C, so the answer is D", "D"),           # article trap
            ("I cannot decide", "A"),                                     # no label
        ]
        report = GraderAudit().audit(_items(rows), OPTIONS)
        assert report.non_compliance_rate == pytest.approx(0.6)
        scores = {n: r.score for n, r in report.rules.items()}
        assert scores["abstain"] == pytest.approx(0.2)
        assert scores["regex_first"] == pytest.approx(0.4)      # q2 right, q3 trapped by "A"
        assert scores["regex_last"] == pytest.approx(0.6)       # q2 and q3 right
        assert report.rules["abstain"].abstain_rate == pytest.approx(0.6)
        assert report.rules["regex_last"].abstain_rate == pytest.approx(0.2)
        assert report.rules["regex_last"].fallback_rate == pytest.approx(0.4)
        assert report.rules["snap_to_closest"].abstain_rate == 0.0
        assert report.score_spread == pytest.approx(max(scores.values()) - min(scores.values()))
        assert report.rule_sensitive
        assert report.score_spread <= report.max_possible_spread <= report.non_compliance_rate

    def test_pairwise_disagreement_counts_label_differences(self):
        rows = [("A", "A"), ("A careful read: not C, so B", "B")]
        report = GraderAudit().audit(_items(rows), OPTIONS)
        rates = {(d.rule_a, d.rule_b): d.rate for d in report.pairwise_disagreement}
        assert rates[("regex_first", "regex_last")] == 0.5
        assert rates[("abstain", "regex_last")] == 0.5

    def test_threshold_controls_flag(self):
        rows = [("A", "A")] * 49 + [("the answer is B", "B")]
        loose = GraderAudit(spread_threshold=0.05).audit(_items(rows), OPTIONS)
        tight = GraderAudit(spread_threshold=0.0).audit(_items(rows), OPTIONS)
        assert loose.score_spread == pytest.approx(0.02)
        assert not loose.rule_sensitive
        assert tight.rule_sensitive

    def test_custom_rule_registry(self):
        report = GraderAudit(rules={"strict": abstain, "always_a": _always_a}).audit(
            _items([("B", "B"), ("junk", "A")]), OPTIONS
        )
        assert report.rules["always_a"].score == 0.5
        assert report.rules["strict"].score == 0.5

    def test_bound_holds_for_custom_rules_that_disagree_on_clean_output(self):
        report = GraderAudit(rules={"strict": abstain, "always_a": _always_a}).audit(
            _items([("B", "B")]), OPTIONS
        )
        assert report.non_compliance_rate == 0.0
        assert report.score_spread == 1.0
        assert report.max_possible_spread == 1.0
        assert report.score_spread <= report.max_possible_spread

    def test_report_round_trips_through_json(self):
        rows = [("A", "A"), ("A careful read: not C, so B", "B")]
        labels = {"q0": "A", "q1": "B"}
        report = GraderAudit().audit(_items(rows), OPTIONS, labels, dict(labels))
        restored = type(report).model_validate_json(report.model_dump_json())
        assert restored == report
        assert restored.pairwise_disagreement[0].rule_a == "abstain"

    def test_validation(self):
        with pytest.raises(ValueError, match="at least two rules"):
            GraderAudit(rules={"only": abstain})
        with pytest.raises(ValueError, match="spread_threshold"):
            GraderAudit(spread_threshold=1.5)
        audit = GraderAudit()
        with pytest.raises(ValueError, match="items must not be empty"):
            audit.audit([], OPTIONS)
        with pytest.raises(ValueError, match="options must not be empty"):
            audit.audit(_items([("A", "A")]), [])
        dup = [GraderItem("x", "A", "A"), GraderItem("x", "B", "B")]
        with pytest.raises(ValueError, match="unique"):
            audit.audit(dup, OPTIONS)


class TestAdjudicationGate:
    ROWS = [("The answer is B", "B"), ("not C, so D", "D"), ("A", "A"), ("C", "C")]

    def test_gate_passes_and_reports_agreement(self):
        items = _items(self.ROWS)
        labels = {"q0": "B", "q1": "D", "q2": "A", "q3": "C"}
        report = GraderAudit().audit(items, OPTIONS, labels, dict(labels))
        assert report.adjudication is not None and report.adjudication.passed
        assert report.adjudication.kappa == 1.0
        assert report.rules["regex_last"].adjudicated_agreement == 1.0
        assert report.rules["abstain"].adjudicated_agreement == pytest.approx(0.5)

    def test_gate_fails_below_min_kappa_and_withholds_agreement(self):
        items = _items(self.ROWS)
        adjudicated = {"q0": "A", "q1": "A", "q2": "A", "q3": "C"}
        trusted = {"q0": "B", "q1": "D", "q2": "A", "q3": "C"}
        report = GraderAudit(min_kappa=0.9).audit(items, OPTIONS, adjudicated, trusted)
        assert report.adjudication is not None and not report.adjudication.passed
        assert report.adjudication.kappa is not None and report.adjudication.kappa < 0.9
        assert all(r.adjudicated_agreement is None for r in report.rules.values())

    def test_gate_without_trusted_labels_cannot_pass(self):
        report = GraderAudit().audit(_items(self.ROWS), OPTIONS, {"q0": "B"})
        assert report.adjudication is not None
        assert not report.adjudication.passed
        assert report.adjudication.not_estimated_reason == "too_few_items"
        assert all(r.adjudicated_agreement is None for r in report.rules.values())

    def test_gate_with_one_label_is_not_estimated(self):
        labels = {"q2": "A", "q3": "A"}
        report = GraderAudit().audit(_items(self.ROWS), OPTIONS, labels, dict(labels))
        assert report.adjudication is not None
        assert report.adjudication.kappa is None
        assert report.adjudication.not_estimated_reason == "no_label_variation"

    def test_no_adjudication_means_no_gate(self):
        assert GraderAudit().audit(_items(self.ROWS), OPTIONS).adjudication is None

    def test_gate_with_a_disagreeing_adjudicator_is_estimated_below_one(self):
        # The demo's scenario: the adjudicator misreads one of six calibration items.
        gold = ["B", "C", "A", "B", "D", "C", "A", "B"]
        items = _items([("x", g) for g in gold])
        adjudicated = {f"q{i}": g for i, g in enumerate(gold)}
        adjudicated["q5"] = "B"
        trusted = {f"q{i}": g for i, g in enumerate(gold[:6])}
        gate = GraderAudit(min_kappa=0.6).audit(items, OPTIONS, adjudicated, trusted).adjudication
        assert gate is not None and gate.n_items == 6
        assert gate.kappa is not None and 0.6 <= gate.kappa < 1.0 and gate.passed


class TestReviewRegressions:
    @pytest.mark.parametrize("text", ["Yes.", "(Yes.)", "(yes.).", "Yes.)"])
    def test_option_punctuation_survives_wrappers(self, text):
        report = GraderAudit().audit([GraderItem("q", text, "Yes.")], ["Yes.", "No."])
        assert report.non_compliance_rate == 0.0
        assert report.rules["abstain"].labels["q"] == "Yes."

    def test_unicode_case_folding_match_does_not_raise(self):
        report = GraderAudit().audit([GraderItem("q", "I say ye\u017f", "yes")], ["yes", "no"])
        assert report.rules["regex_first"].labels["q"] == "yes"

    def test_spread_is_computed_before_rounding(self):
        from judge_kappa.graders import RuleOutcome

        rules = {
            "one": lambda text, options: RuleOutcome("A" if text == "x" else "B"),
            "two": lambda text, options: RuleOutcome("A" if text in ("x", "y") else "B"),
        }
        items = [GraderItem(t, t, "A") for t in ("x", "y", "z")]
        report = GraderAudit(rules=rules, spread_threshold=1 / 3).audit(items, ["A", "B"])
        assert report.score_spread == report.max_possible_spread == 0.333333
        assert not report.rule_sensitive

    def test_gate_ignores_calibration_ids_from_another_batch(self):
        labels = {"other1": "A", "other2": "B"}
        report = GraderAudit().audit(
            [GraderItem("q", "A", "A")], ["A", "B"], adjudicated={**labels, "q": "A"},
            trusted=labels,
        )
        assert report.adjudication is not None
        assert not report.adjudication.passed
        assert report.adjudication.n_items == 0
        assert all(r.adjudicated_agreement is None for r in report.rules.values())

    def test_long_whitespace_run_does_not_backtrack(self):
        start = time.perf_counter()
        assert is_clean_answer("A" + " " * 50_000 + "X", ["A", "B"]) is None
        assert time.perf_counter() - start < 2.0
