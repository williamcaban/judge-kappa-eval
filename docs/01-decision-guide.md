# Decision Guide

Use this tree to pick the right mode for your situation.

---

## Q1 — What is your input format?

```
├─ SKILL.md + evals/evals.json  ──────────────────────────────── skill mode
│   "Did adding this skill improve outputs?"
│   Measures uplift (treatment − control).
│   → examples/config_skill_minimal.yaml  (single judge, fastest)
│   → examples/config_skill.yaml          (multi-judge panel + agreement)
│
└─ JSONL dataset  ─────────────────────────────────────────────── dataset mode
    "How good are these outputs? Did prompt B beat prompt A?"
    Measures absolute quality + A/B between system prompt variants.
    → examples/config_dataset.yaml         (diverse jury)
    → examples/config_dataset_panel.yaml   (homogeneous panel, verify rubric)
```

---

## Q2 — What do you want from multiple judges?

```
├─ "Are my judges consistent with each other?"  ──────────────── JudgePanel
│   All judges share the same rubric.
│   Krippendorff α → 1.0: rubric is unambiguous; scores are trustworthy.
│   Low α is actionable: add ICL calibration examples or tighten wording.
│   → examples/config_skill.yaml
│   → examples/config_dataset_panel.yaml
│
└─ "I want diverse perspectives, not consensus."  ────────────── JudgeJury
    Different judges cover different quality dimensions.
    Low α is expected and healthy — diversity is the point.
    Aggregate with weighted_mean to prioritise trusted judges.
    → examples/config_dataset.yaml
```

---

## Q3 — Do you need to detect judge bias?

```
├─ Positional bias ("does first position always win?")
│   Runs A/B swap test per case. Adds 2× calls for the positional judge.
│   Rate > 15%: the judge is position-biased; scores are unreliable.
│   → add positional_judge: section to any config
│   → examples/config_regulatory.yaml
│
└─ Verbosity bias ("do longer outputs score higher?")
    Spearman ρ > threshold AND p < 0.05 → flag.
    Default threshold: 0.30; stricter for regulatory use: 0.25.
    → verbosity_bias_threshold: 0.25
    → examples/config_regulatory.yaml
│
└─ Judge-standard drift ("does the same judge get stricter on the same items over time?")
    Re-run the judge on a fixed item panel across batches, versions or months.
    Item-fixed-effects slope of a category rate; flag when the 95% interval excludes 0.
    → JudgeStandardDriftDetector (Python API only; no config switch)
    → examples/demo_judge_drift.py
```

---

## Q4 — How many systems are you comparing?

```
├─ Exactly 2  ────────────────────────────────────────────────── Pairwise
│   Want preference rates ("judges preferred B 68% of cases")?
│   → evaluate_pairwise_dataset() → PairwiseReport
│   → examples/config_pairwise.yaml
│   See: docs/03-pairwise-tournament.md
│
├─ 3–6 systems  ──────────────────────────────────────────────── Tournament
│   Full round-robin: every pair compared; produces Elo-scale leaderboard.
│   Order-aware BTL ratings with bootstrap CIs and a judge order effect (v0.3).
│   Cost: N(N−1) × M judge calls (with bias detection).
│   → TournamentEvaluator
│   See: docs/03-pairwise-tournament.md
│
└─ 7+ systems  — choose by situation:
    │
    ├─ Quick first-pass / cost-constrained  ─────────────────── RankJudge
    │   All N outputs ranked in one prompt per case. O(N) calls.
    │   Then run TournamentEvaluator on top-k finalists.
    │   → RankJudge(judge, backend, max_systems=12)
    │   → examples/demo_rank_judge.py
    │   See: docs/03-pairwise-tournament.md § RankJudge
    │
    └─ Incremental (new model vs current best)  ─────────────── Champion-challenger
        Run each challenger only against the current champion.
        Cost: (N−1) × 2M judge calls (linear).
        See: docs/03-pairwise-tournament.md § Champion-challenger
```

---

## Q5 — Do your judges come from different providers?

```
Anthropic + OpenRouter + vLLM + Ollama in one panel?
→ Use api_key_env per backend — each resolves its own key independently.
→ examples/config_mixed_panel.yaml
→ See: docs/05-key-management.md
```

---

## Q6 — Do you need statistical rigor or scientific reporting?

```
├─ Confidence intervals on agreement (α)
│   → KrippendorffAlpha(bootstrap_ci=True, n_bootstrap=2000)
│   → AgreementResult.alpha_ci_low / alpha_ci_high
│
├─ Significance test for uplift
│   → JuryEvaluator(compute_significance=True)
│   → EvalReport.significance (McNemar χ² + bootstrap CI)
│
├─ Why do judges disagree? (systematic bias vs. random noise)
│   → ICC(2,k) via compute_icc(verdicts)
│   → AgreementResult.icc / icc_interpretation
│
├─ Which specific judges are unreliable?
│   → PersonFitAnalyzer().analyze(verdicts)
│   → EvalReport.judge_fit  (per-judge outfit MNSQ t-statistic)
│
├─ IRT-derived weights instead of hand-tuned panel weights
│   → IRTJudgeWeighter().fit(judge_scores, human_scores).weights()
│
├─ Which eval cases are biased toward a judge model family?
│   → DifferentialItemFunctioningDetector().analyze(verdicts)
│
├─ Cross-condition consistency (does prompt framing change model behavior?)
│   → BehavioralAlignmentMetric().compute(condition_verdicts)
│
└─ Closed-label scores (multiple choice, verdict classes): does the answer-extraction rule
    change the number?
    → GraderAudit().audit(items, options)
    → GraderAuditReport.score_spread / non_compliance_rate / rule_sensitive

See: docs/10-psychometric-methods.md  (full guide)
     examples/demo_psychometric.py    (runnable, no API key)
     examples/demo_irt_weighting.py   (runnable, no API key)
     examples/demo_grader_audit.py    (runnable, no API key)
```

---

## Quick reference

| Goal | Mode / class | Reference |
|---|---|---|
| Skill evaluation (minimal) | skill + assertion + 1 judge | `config_skill_minimal.yaml` |
| Skill + rubric clarity check | skill + assertion + panel | `config_skill.yaml` |
| RAG / LLM quality scoring | dataset + rubric + jury | `config_dataset.yaml` |
| Rubric consistency check | dataset + rubric + panel | `config_dataset_panel.yaml` |
| Compare two live endpoints | endpoints + assertion + panel | `config_endpoints.yaml` |
| Score pre-recorded outputs | prerecorded + rubric + panel | `config_prerecorded.yaml` |
| A/B preference rates | pairwise | `config_pairwise.yaml` |
| N-system leaderboard (N ≤ 6) | TournamentEvaluator | Python API |
| Resume an interrupted run / make a re-run free and exact | `CachedBackend` or `backend.cache_path` | `demo_reliability_controls.py` |
| Know how much judge output was unusable | `report.data_quality`, `on_parse_failure="raise"` | `demo_reliability_controls.py` |
| Run faster without changing results | `max_workers=N` | `demo_reliability_controls.py` |
| Quantify a judge's first-position preference (with CI) | PositionalBiasDetector.estimate_order_effect / TournamentEvaluator | `demo_order_aware_ranking.py` |
| N-system ranking (N ≥ 7) | RankJudge | `demo_rank_judge.py` |
| Check whether the answer-extraction rule moves a multiple-choice score | GraderAudit | `demo_grader_audit.py` |
| Regulatory evidence | skill/dataset + regulatory config | `config_regulatory.yaml` |
| Mixed providers (4 backends) | any panel/jury | `config_mixed_panel.yaml` |
| Bootstrap CI for α | KrippendorffAlpha(bootstrap_ci=True) | `demo_psychometric.py` |
| McNemar significance test | JuryEvaluator(compute_significance=True) | `demo_psychometric.py` |
| IRT judge weighting | IRTJudgeWeighter | `demo_irt_weighting.py` |
| DIF case-level bias | DifferentialItemFunctioningDetector | `demo_psychometric.py` |
| Judge drift on a fixed item panel over time | JudgeStandardDriftDetector | `demo_judge_drift.py` |
| Behavioral alignment | BehavioralAlignmentMetric | `demo_psychometric.py` |
