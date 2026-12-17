"""Grader fallback-rule sensitivity audit.

A multiple-choice (or any closed-label) score is not only a property of the model: a deterministic
rule first turns the raw output into an answer label, and what that rule does with an output that
is not a clean label (prose, several letters, nothing) changes the reported accuracy. This module
replays one set of raw outputs through several such rules and reports, per rule, the score, the
abstention rate and the fallback rate, plus the spread across rules. The spread is rule-induced:
it cannot come from the model, because every rule sees identical outputs.

Reference: Hasan & Lwowski (2026), "Same Outputs, Different Scores: Auditing the Unchecked Graders
of Multimodal LLM Benchmarks", arXiv:2611.03377 (WACV 2027). See docs/11-scholarly-references.md.

Non-compliance and ``ParseFailurePolicy``
-----------------------------------------
``LLMJudge`` handles *judge replies* that are not valid JSON: ``on_parse_failure="flag"`` keeps a
fallback score and marks the verdict ``parse_failed``; ``"raise"`` raises. This audit applies the
same accounting to the *graded model's* raw output, but never raises and never drops an item:
an output that is not a clean label is counted in ``non_compliance_rate``, and whatever a rule
does with it is counted separately (``abstain_rate`` when it returns no label, ``fallback_rate``
when it returns a label recovered from a non-clean output). Abstentions score as incorrect, so
every rule is scored over the same denominator and the scores stay comparable.
"""

from __future__ import annotations

import difflib
import itertools
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from pydantic import BaseModel, Field
from sklearn.metrics import cohen_kappa_score

_MIN_GATE_ITEMS = 2


@dataclass(frozen=True)
class GraderItem:
    """One graded output: its id, the raw model text and the gold label."""

    id: str
    raw_output: str
    gold: str


@dataclass(frozen=True)
class RuleOutcome:
    """What a rule did with one output.

    ``label`` is None when the rule abstained. ``fallback`` is True when the label was recovered
    from an output that was not a clean answer.
    """

    label: str | None
    fallback: bool = False


GraderRule = Callable[[str, Sequence[str]], RuleOutcome]


def is_clean_answer(text: str, options: Sequence[str]) -> str | None:
    """Return the option label when ``text`` is nothing but one option, else None.

    The whole output must be one option, optionally wrapped in one pair of parentheses and
    followed by a ``.`` or ``)``. Options may be multi-word or contain punctuation (``"red apple"``).
    Matching is case-insensitive; the label is returned as written in ``options``.
    """
    stripped = text.strip()
    # Match each complete option inside the permitted wrapper, so punctuation that belongs to
    # the option (``"Yes."``) is never stripped. An exact match wins over a wrapped one.
    # Every ``\s*`` is tied to a literal, which keeps matching linear on long whitespace runs.
    for wrapped in ("{}", r"(?:\(\s*)?{}(?:\s*\.)?(?:\s*\))?(?:\s*\.)?"):
        for option in options:
            if re.fullmatch(wrapped.format(re.escape(option)), stripped, re.IGNORECASE):
                return option
    return None


def _standalone_matches(text: str, options: Sequence[str]) -> list[str]:
    """Option labels appearing as standalone tokens in ``text``, in order.

    A one-character label (``"A"``) matches case-sensitively, because lower-case ``a`` is an
    ordinary word; a longer label (``"red apple"``) matches case-insensitively. This differs
    from ``is_clean_answer``, which is case-insensitive because the whole output is the answer.
    Labels are returned as written in ``options``.
    """
    ordered = sorted(options, key=len, reverse=True)
    pattern = "|".join(
        f"((?-i:{re.escape(o)}))" if len(o) == 1 else f"((?i:{re.escape(o)}))" for o in ordered
    )
    # One group per option: the matching group identifies the option. Looking the match up by
    # ``str.lower()`` would fail where the regex's case folding is wider (``"yeſ"`` ~ ``"yes"``).
    matches = re.finditer(rf"(?<![A-Za-z0-9])(?:{pattern})(?![A-Za-z0-9])", text)
    return [ordered[m.lastindex - 1] for m in matches if m.lastindex]


def abstain(text: str, options: Sequence[str]) -> RuleOutcome:
    """Strict rule: accept only a clean answer; anything else is an abstention."""
    return RuleOutcome(is_clean_answer(text, options))


def regex_first(text: str, options: Sequence[str]) -> RuleOutcome:
    """Clean answer, else the first standalone option token in the text."""
    clean = is_clean_answer(text, options)
    if clean is not None:
        return RuleOutcome(clean)
    found = _standalone_matches(text, options)
    return RuleOutcome(found[0], fallback=True) if found else RuleOutcome(None)


def regex_last(text: str, options: Sequence[str]) -> RuleOutcome:
    """Clean answer, else the last standalone option token (a conclusion usually comes last)."""
    clean = is_clean_answer(text, options)
    if clean is not None:
        return RuleOutcome(clean)
    found = _standalone_matches(text, options)
    return RuleOutcome(found[-1], fallback=True) if found else RuleOutcome(None)


def snap_to_closest(text: str, options: Sequence[str]) -> RuleOutcome:
    """Clean answer, else the option with the highest string similarity to the whole output.

    Never abstains (given at least one option), so it trades abstentions for guesses.
    """
    clean = is_clean_answer(text, options)
    if clean is not None:
        return RuleOutcome(clean)
    folded = text.strip().lower()
    best = max(
        options,
        key=lambda o: difflib.SequenceMatcher(None, folded, o.lower()).ratio(),
    )
    return RuleOutcome(best, fallback=True)


DEFAULT_RULES: dict[str, GraderRule] = {
    "abstain": abstain,
    "regex_first": regex_first,
    "regex_last": regex_last,
    "snap_to_closest": snap_to_closest,
}


class RuleResult(BaseModel):
    """Score and accounting for one rule over all items."""

    rule: str
    score: float              # fraction of items whose label equals gold (abstentions = wrong)
    abstain_rate: float       # no label returned
    fallback_rate: float      # label recovered from a non-clean output
    labels: dict[str, str | None] = Field(default_factory=dict)
    # Fraction of items where the label equals the adjudicated intended answer. None unless the
    # adjudication gate passed.
    adjudicated_agreement: float | None = None


class AdjudicationGate(BaseModel):
    """Kappa gate on an adjudicator's labels before they are trusted as a reference.

    The adjudicator reads each raw output and states the answer it intends. Those labels are only
    used when they agree with trusted labels (for example human labels on a calibration subset)
    at or above ``min_kappa``.
    """

    kappa: float | None
    n_items: int
    min_kappa: float
    passed: bool
    not_estimated_reason: str | None = None   # too_few_items | no_label_variation


class RulePairDisagreement(BaseModel):
    """Share of items on which two rules return different labels."""

    rule_a: str
    rule_b: str
    rate: float


class GraderAuditReport(BaseModel):
    """Replay of one output set through several grader rules (JSON-serialisable)."""

    n_items: int
    non_compliance_rate: float          # outputs that were not a clean label (rule-independent)
    rules: dict[str, RuleResult]
    score_spread: float                 # max rule score minus min rule score
    # Share of items on which the rules do not all return the same label. Any two rule scores
    # differ by at most this much, so ``score_spread <= max_possible_spread`` always holds. For
    # the built-in rules it is at most ``non_compliance_rate`` (they agree on clean outputs); a
    # custom rule that disagrees on clean outputs can push it higher.
    max_possible_spread: float
    rule_sensitive: bool                # score_spread > spread_threshold
    spread_threshold: float
    pairwise_disagreement: list[RulePairDisagreement]
    adjudication: AdjudicationGate | None = None


class GraderAudit:
    """Audit how much the choice of answer-extraction rule moves a closed-label score.

    Not a ``BiasDetector``: it audits the deterministic layer upstream of judges and returns its
    own report instead of a ``BiasResult``.
    """

    def __init__(
        self,
        rules: Mapping[str, GraderRule] | None = None,
        spread_threshold: float = 0.02,
        min_kappa: float = 0.6,
    ) -> None:
        """
        Args:
            rules: Rule registry (name to rule); defaults to ``DEFAULT_RULES``. At least two.
            spread_threshold: Score spread above which the result is flagged ``rule_sensitive``.
            min_kappa: Minimum adjudicator-vs-trusted Cohen's kappa for the gate to pass.
        """
        chosen = dict(DEFAULT_RULES if rules is None else rules)
        if len(chosen) < 2:
            raise ValueError("a rule audit needs at least two rules to compare")
        if not 0.0 <= spread_threshold <= 1.0:
            raise ValueError("spread_threshold must be in [0, 1]")
        self._rules = chosen
        self._spread_threshold = spread_threshold
        self._min_kappa = min_kappa

    def audit(
        self,
        items: Sequence[GraderItem],
        options: Sequence[str],
        adjudicated: Mapping[str, str] | None = None,
        trusted: Mapping[str, str] | None = None,
    ) -> GraderAuditReport:
        """Replay ``items`` through every rule.

        Args:
            items: Raw outputs with gold labels. Item ids must be unique.
            options: The valid answer labels.
            adjudicated: Optional ``{item id: intended label}`` from an adjudication judge.
            trusted: Optional ``{item id: intended label}`` from a trusted source, used only to
                gate ``adjudicated``. It may cover a calibration subset of ``items``; ids that
                are not in ``items`` are ignored. Without it the gate cannot pass and
                adjudicated labels are not used.

        Returns:
            A ``GraderAuditReport``.
        """
        if not items:
            raise ValueError("items must not be empty")
        if not options:
            raise ValueError("options must not be empty")
        if len({i.id for i in items}) != len(items):
            raise ValueError("item ids must be unique")

        n = len(items)
        n_unclean = sum(is_clean_answer(i.raw_output, options) is None for i in items)

        gate = None
        if adjudicated is not None:
            gate = self._gate(adjudicated, trusted, {i.id for i in items})
        use_adjudicated = gate is not None and gate.passed

        results: dict[str, RuleResult] = {}
        correct: list[int] = []
        for name, rule in self._rules.items():
            labels: dict[str, str | None] = {}
            fallbacks = 0
            for item in items:
                outcome = rule(item.raw_output, options)
                labels[item.id] = outcome.label
                fallbacks += outcome.fallback
            correct.append(sum(labels[i.id] == i.gold for i in items))
            score = correct[-1] / n
            agreement: float | None = None
            if use_adjudicated and adjudicated is not None:
                shared = [i.id for i in items if i.id in adjudicated]
                if shared:
                    agreement = sum(labels[k] == adjudicated[k] for k in shared) / len(shared)
            results[name] = RuleResult(
                rule=name,
                score=round(score, 6),
                abstain_rate=round(sum(v is None for v in labels.values()) / n, 6),
                fallback_rate=round(fallbacks / n, 6),
                labels=labels,
                adjudicated_agreement=None if agreement is None else round(agreement, 6),
            )

        spread = (max(correct) - min(correct)) / n
        disagreement = [
            RulePairDisagreement(
                rule_a=a,
                rule_b=b,
                rate=round(
                    sum(results[a].labels[i.id] != results[b].labels[i.id] for i in items) / n, 6
                ),
            )
            for a, b in itertools.combinations(results, 2)
        ]
        n_split = sum(len({r.labels[i.id] for r in results.values()}) > 1 for i in items)
        return GraderAuditReport(
            n_items=n,
            non_compliance_rate=round(n_unclean / n, 6),
            rules=results,
            score_spread=round(spread, 6),
            max_possible_spread=round(n_split / n, 6),
            rule_sensitive=spread > self._spread_threshold,
            spread_threshold=self._spread_threshold,
            pairwise_disagreement=disagreement,
            adjudication=gate,
        )

    def _gate(
        self,
        adjudicated: Mapping[str, str],
        trusted: Mapping[str, str] | None,
        item_ids: set[str],
    ) -> AdjudicationGate:
        """Cohen's kappa between adjudicated and trusted labels on their shared items.

        Only ids in the audited batch count, so labels reused from another batch cannot pass
        the gate for this one.

        ``CohenKappa`` works on judge scores binned into five ordinal buckets, which would merge
        distinct answer labels, so this calls the estimator it uses (scikit-learn's
        ``cohen_kappa_score``, unweighted) on the nominal labels directly.
        """
        shared = sorted(set(adjudicated) & set(trusted or {}) & item_ids)
        if trusted is None or len(shared) < _MIN_GATE_ITEMS:
            return AdjudicationGate(
                kappa=None,
                n_items=len(shared),
                min_kappa=self._min_kappa,
                passed=False,
                not_estimated_reason="too_few_items",
            )
        vocabulary = {
            label: k
            for k, label in enumerate(
                sorted({adjudicated[s] for s in shared} | {trusted[s] for s in shared})
            )
        }
        r1 = [vocabulary[adjudicated[s]] for s in shared]
        r2 = [vocabulary[trusted[s]] for s in shared]
        if len(set(r1) | set(r2)) < 2:
            return AdjudicationGate(
                kappa=None,
                n_items=len(shared),
                min_kappa=self._min_kappa,
                passed=False,
                not_estimated_reason="no_label_variation",
            )
        kappa = float(cohen_kappa_score(r1, r2))
        return AdjudicationGate(
            kappa=round(kappa, 4),
            n_items=len(shared),
            min_kappa=self._min_kappa,
            passed=kappa >= self._min_kappa,
        )
