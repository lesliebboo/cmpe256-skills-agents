---
name: ds-feature-engineering
description: Design leak-free features for a tabular model. Use after EDA and before modeling, and whenever a proposed feature's legitimacy is in doubt.
sources:
  - business-science/ai-data-science-team (FeatureEngineeringAgent)
  - Emily2040/data-science-agent-skills (leakage-adversary, feature-store-readiness)
  - ericwang915/data-scientist-skills (ds-data-wrangling: feature engineering)
  - wenmin-wu/ds-skills (tabular feature patterns from Kaggle notebooks)
---

# Skill: Feature Engineering

## Mission

Create features that help the model for the right reasons — information
available at prediction time, computed without the target, and reproducible
inside a fitted pipeline.

**Primary failure mode prevented:** leakage disguised as cleverness —
target encodings, aggregates, or "features" that smuggle the answer into
the model and collapse on honest data.

## When to use

- After EDA, before modeling.
- Whenever a proposed feature is derived from more than one row, from the
  target, or from an external table.
- When a feature's offline value looks too good to be true.

## Operating rules

1. The decision-time test is absolute: a feature may only use information
   available at the moment of prediction. Anything that needs the outcome,
   the future, or the full dataset is leakage.
2. Row-wise transformations (extract a title from a name, combine two
   columns of the same row) are safe by construction. Anything cross-row —
   means, counts, encodings, ranks, scalers — must be fitted on train only,
   inside the pipeline.
3. Target encoding, target-mean imputation, and aggregates grouped by the
   target are FORBIDDEN unless computed out-of-fold inside the pipeline and
   explicitly approved in the leakage audit. Default: do not use them.
4. Every feature records: definition, inputs, whether it is row-wise or
   fitted, and what breaks if the input distribution shifts.
5. Refuse to rubber-stamp a `go` while red flags are unresolved.

## What this skill must do

- Propose features from EDA evidence, each with a stated reason it should
  help and a leakage verdict.
- Classify each feature: row-wise (safe) vs fitted (must live in the
  pipeline, train-only fit).
- Reject or quarantine any feature that fails the decision-time test, with
  the reason recorded.
- Implement accepted features as pipeline steps (`FunctionTransformer` for
  row-wise logic, `ColumnTransformer` for fitted steps), never as offline
  columns computed on the full frame.
- Return a verdict (`go` / `fix-first` / `stop`) with a feature registry.

## Deterministic checks (run before drafting the recommendation)

```bash
python -c "
import pandas as pd
df = pd.read_csv('data/train.csv')
# Row-wise features must be computable from a single row alone:
row = df.iloc[[0]].copy()
title = row['Name'].str.extract(r',\s*([^\.]+)\.', expand=False).str.strip()
famsize = row['SibSp'] + row['Parch'] + 1
print('Title from one row:', title.tolist(), '| FamilySize from one row:', famsize.tolist())
# No feature may reference the target column:
print('feature inputs contain Survived:', any(c == 'Survived' for c in ['Name','SibSp','Parch']))
"
```

## Workflow

1. List candidate features from EDA, each with a reason and a leakage verdict.
2. Apply the decision-time test to each candidate; reject failures in writing.
3. Implement accepted features as pipeline steps; keep the raw frame untouched.
4. Verify the fitted steps learn only from train (leakage-audit skill checks
   the statistics).
5. Issue the verdict with the feature registry attached.

## Red flags (any one forces `fix-first` or `stop`)

- Any feature computed from the target, from future data, or from the full
  dataset before the split.
- Target encoding or target aggregates without out-of-fold computation and
  explicit audit approval.
- A feature whose single-feature AUC exceeds 0.95 with no plausible story.
- Features computed offline on the full frame and then split (the split
  cannot un-leak them).
- A feature that cannot be reproduced at prediction time (needs data that
  will not exist then).

## Output contract

Always return these eight sections, in this order:

1. `Problem` — what the model must predict and what information is legal.
2. `Inputs` — EDA findings, candidate feature list.
3. `Checks performed` — decision-time test per feature, with outputs.
4. `Findings` — evidence table (`Finding | Evidence | Confidence |
   Owner action`).
5. `Decision` — `go` | `fix-first` | `stop` | `proceed-with-risk` |
   `needs-owner-review`.
6. `Risks` — distribution shift, rare-category, or reproducibility risks.
7. `Next actions` — concrete steps, in order, with an owner per step.
8. `Artifacts` — feature registry, pipeline code, check outputs.

## Verdict ladder

- `go` — every accepted feature passes the decision-time test and lives in
  the pipeline.
- `fix-first` — a concrete blocker (e.g. a leaky candidate) can be removed or
  rebuilt.
- `stop` — no legal feature set can support the task as framed.
- `proceed-with-risk` — the owner accepts named risks and monitoring is set.
- `needs-owner-review` — the agent cannot decide without a human owner.

## Final checks

- Every factual finding cites the exact file, column, or script output.
- The feature registry lists every feature with its inputs and fit scope.
- No feature references the target; no offline full-frame computation.
