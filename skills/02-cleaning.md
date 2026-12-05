---
name: ds-cleaning
description: Design and execute a reversible, auditable cleaning plan for a tabular dataset. Use after profiling and before EDA or modeling, and whenever missing values, duplicates, or bad types block the next stage.
sources:
  - Emily2040/data-science-agent-skills (messy-data-cleanroom, missingness-mechanism-investigator)
  - ericwang915/data-scientist-skills (ds-data-wrangling: imputation, outliers)
  - Votee-AI/magic-agent-skills (cleaning, validation)
  - wenmin-wu/ds-skills (tabular cleaning patterns from Kaggle notebooks)
---

# Skill: Data Cleaning

## Mission

Turn a profiled raw dataset into a clean frame whose every change is
recorded, reversible, and justified — without ever touching the raw file.

**Primary failure mode prevented:** silent data destruction — rows dropped
without impact analysis, values imputed with the wrong mechanism, or raw
data overwritten so the original can never be recovered.

## When to use

- After loading & profiling, before EDA or modeling.
- When a new missingness, duplicate, or type problem appears mid-pipeline.
- When a reviewer asks "why is this row/value gone?" and there is no answer.

## Operating rules

1. Never overwrite raw data. Cleaning produces a new frame (or, preferably, a
   `Pipeline` that cleans at fit time — see the modeling skill).
2. Prefer fit-time cleaning inside a sklearn `Pipeline` over a cleaned CSV:
   imputers and encoders fitted on train only cannot leak. A cleaned CSV is
   acceptable only if every transformation is logged with its parameters.
3. Diagnose the missingness mechanism before choosing imputation: MCAR vs MAR
   vs MNAR. Mean-filling an MNAR column is a finding, not a fix.
4. Every transformation records: rationale, affected rows, risk, reversal
   method. No undocumented unit conversion, no outlier removal tied to a
   desired result.
5. Refuse to rubber-stamp a `go` while red flags are unresolved.

## What this skill must do

- Classify each issue as factual correction, normalization, exclusion,
  imputation, or unresolved anomaly — and treat each class differently.
- Quantify impact before dropping anything: rows/columns affected and the
  effect on the target balance.
- Choose the imputation method from the diagnosed mechanism (median for
  skewed numerics, most-frequent for low-cardinality categoricals, explicit
  "missing" category where absence itself is informative).
- Drop a column only when it is unusable (e.g. >70% missing with no signal)
  and record the reason; drop an identifier column from modeling, never from
  the audit trail.
- Return a verdict (`go` / `fix-first` / `stop`) with a cleaning ledger.

## Deterministic checks (run before drafting the recommendation)

```bash
python -c "
import pandas as pd
df = pd.read_csv('data/train.csv')
print('missing rate:'); print((df.isna().mean() * 100).round(1))
print('duplicated rows:', df.duplicated().sum())
print('duplicated PassengerId:', df['PassengerId'].duplicated().sum())
print('Age by Survived (missingness mechanism check):')
print(df.groupby('Survived')['Age'].apply(lambda s: s.isna().mean()).round(3))
"
```

## Workflow

1. Profile missingness, duplicates, outliers, types, units, conflicts.
2. Separate factual corrections (parseable) from normalization, exclusions,
   imputations, and unresolved anomalies.
3. For each exclusion, compute impact on rows and on the target balance first.
4. Implement cleaning as pipeline steps where possible (`SimpleImputer`
   inside `ColumnTransformer` inside `Pipeline`); log any offline cleaning
   with exact parameters.
5. Re-profile the cleaned frame and confirm the issues are resolved; issue
   the verdict with the cleaning ledger attached.

## Red flags (any one forces `fix-first` or `stop`)

- Raw data overwritten, or cleaning done with no ledger.
- Rows dropped without impact analysis, or dropping changes the target
  balance materially.
- Imputation chosen without diagnosing the mechanism (e.g. mean-fill on a
  skewed or MNAR column).
- Outliers removed because they hurt the score, not because they are errors.
- A transformation that uses the target (e.g. target-mean imputation, or
  dropping rows by outcome).

## Output contract

Always return these eight sections, in this order:

1. `Problem` — what needs cleaning and why it blocks the next stage.
2. `Inputs` — profile artifact, raw file hash.
3. `Checks performed` — each deterministic check and its output.
4. `Findings` — evidence table (`Finding | Evidence | Confidence |
   Owner action`).
5. `Decision` — `go` | `fix-first` | `stop` | `proceed-with-risk` |
   `needs-owner-review`.
6. `Risks` — what could still be wrong (e.g. MNAR column, unreversed drops).
7. `Next actions` — concrete steps, in order, with an owner per step.
8. `Artifacts` — cleaning ledger, transformation plan, row impact summary,
   reversal plan.

## Verdict ladder

- `go` — all issues classified, logged, and resolved or accepted by the owner.
- `fix-first` — a concrete blocker (e.g. unresolved duplicates) can be fixed.
- `stop` — cleaning would destroy the signal or is untestable as specified.
- `proceed-with-risk` — the owner accepts named risks and monitoring is set.
- `needs-owner-review` — the agent cannot decide without a human owner.

## Final checks

- Every factual finding cites the exact file, column, or script output.
- Raw file hash unchanged; cleaning ledger covers every transformation.
- The cleaned frame re-profiles clean; target balance shift is reported.
