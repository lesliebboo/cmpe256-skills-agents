---
name: ds-modeling-validation
description: Train, select, and honestly evaluate tabular models. Use after feature engineering, and whenever a model claim needs to be checked against a baseline and a hold-out.
sources:
  - Emily2040/data-science-agent-skills (baseline-ablation-lab, evaluation-reality-check, metric-design-review-board, small-data-power-planner)
  - ericwang915/data-scientist-skills (ds-machine-learning: model selection, XGBoost/LightGBM)
  - wenmin-wu/ds-skills (tabular model patterns from Kaggle notebooks)
  - K-Dense-AI/scientific-agent-skills (validation patterns)
---

# Skill: Modeling & Validation

## Mission

Produce a model claim that survives contact with unseen data: baseline
first, selection on validation only, and the final number from a test set
touched exactly once.

**Primary failure mode prevented:** reward hacking — tuning on the test
set, reporting the best of many metrics, or beating no baseline at all
and calling it a result.

## When to use

- After feature engineering, for model training and selection.
- Whenever a model's reported score needs verification.
- Before any claim of "the model works" leaves the notebook.

## Operating rules

1. Baseline first. A majority-class baseline and a simple logistic
   regression run before any stronger model. A complex model must beat the
   simple baseline by a stated margin or the verdict is `fix-first`/`stop`.
2. Stratified split, fixed seed. Train/validation/test (e.g. 60/20/20),
   stratified on the target, `random_state` recorded. The test set is
   evaluated exactly once, at the end; test metrics are the final numbers.
3. All preprocessing lives inside the `Pipeline` and is fitted on train
   only. No `fit`/`fit_transform` on the full frame, ever.
4. Multi-metric reporting, decided before seeing results: accuracy,
   precision, recall, F1, ROC-AUC, plus the confusion matrix — for every
   model, on the same split. No metric shopping after the fact.
5. Selection on validation only. The test set never influences model choice,
   threshold choice, or feature choice.
6. A suspiciously good score is a red flag to investigate, not a success to
   report. Refuse to rubber-stamp a `go` while red flags are unresolved.

## What this skill must do

- Build one `Pipeline` per model (features → preprocessing → estimator).
- Run stratified cross-validation on train as a selection signal, then fit
  on train and score on validation.
- Compare every model against the baselines on all five metrics; pick the
  winner by a pre-declared rule (e.g. highest validation F1, ROC-AUC
  tie-break) — declared before the test set is touched.
- Evaluate the winner on the test set exactly once and report those numbers
  as final, with the confusion matrix.
- Return a verdict (`go` / `fix-first` / `stop`) with the full results table.

## Deterministic checks (run before drafting the recommendation)

```bash
python -c "
import pandas as pd
from sklearn.model_selection import train_test_split
df = pd.read_csv('data/train.csv')
X, y = df.drop(columns=['Survived']), df['Survived']
Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.40, stratify=y, random_state=42)
Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.50, stratify=ytmp, random_state=42)
print('sizes:', len(Xtr), len(Xva), len(Xte))
print('rates:', round(ytr.mean(),4), round(yva.mean(),4), round(yte.mean(),4))
assert not set(Xtr['PassengerId']) & set(Xte['PassengerId'])
print('splits disjoint: OK')
"
```

## Workflow

1. Declare the split, the seed, the metric set, and the winner rule — in
   writing, before fitting anything.
2. Fit baselines first; record their validation metrics.
3. Fit candidate models in pipelines; cross-validate on train; score on
   validation.
4. Pick the winner by the pre-declared rule. If no model beats the simple
   baseline meaningfully, say so.
5. Evaluate the winner on the test set exactly once; report final metrics
   and the confusion matrix; issue the verdict.

## Red flags (any one forces `fix-first` or `stop`)

- No baseline, or the baseline is missing from the results table.
- Test set used for selection, tuning, or threshold-picking.
- A single metric reported, or the metric chosen after seeing results.
- Preprocessing fitted on the full frame or on validation/test.
- A score jump with no explanation (e.g. validation accuracy far above
  cross-validation accuracy).
- The winner rule changed after the results were seen.

## Output contract

Always return these eight sections, in this order:

1. `Problem` — what is predicted, on what split, with what seed.
2. `Inputs` — feature registry, pipeline definitions, split sizes and rates.
3. `Checks performed` — split audit, CV outputs, validation metrics.
4. `Findings` — evidence table (`Finding | Evidence | Confidence |
   Owner action`), including the full results table.
5. `Decision` — `go` | `fix-first` | `stop` | `proceed-with-risk` |
   `needs-owner-review`.
6. `Risks` — small-data variance, threshold sensitivity, shift risk.
7. `Next actions` — concrete steps, in order, with an owner per step.
8. `Artifacts` — results table, confusion matrices, pipeline code, the
   single test evaluation.

## Verdict ladder

- `go` — baselines beaten by a stated margin, winner rule followed, test
  evaluated once, all metrics reported.
- `fix-first` — a concrete blocker (e.g. no baseline, leaky preprocessing)
  can be fixed.
- `stop` — the evaluation cannot be trusted as run, or no model beats the
  baseline.
- `proceed-with-risk` — the owner accepts named risks and monitoring is set.
- `needs-owner-review` — the agent cannot decide without a human owner.

## Final checks

- Every factual finding cites the exact file, column, or script output.
- The results table lists every model on all five metrics plus confusion
  matrices.
- The test set was evaluated exactly once; the count is recorded.
