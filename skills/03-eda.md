---
name: ds-eda
description: Explore a cleaned tabular dataset and report what the data says about the target. Use after cleaning and before feature engineering or modeling, and whenever a modeling result needs a data-level explanation.
sources:
  - business-science/ai-data-science-team (EDAToolsAgent)
  - Emily2040/data-science-agent-skills (evaluation-reality-check, small-data-power-planner)
  - ericwang915/data-scientist-skills (ds-exploratory-analysis)
  - wenmin-wu/ds-skills (tabular EDA patterns from Kaggle notebooks)
---

# Skill: Exploratory Data Analysis

## Mission

Replace guesses about the data with checked facts: distributions, target
relationships, and anomalies — reported with numbers, not adjectives.

**Primary failure mode prevented:** modeling on unexamined data — a
target relationship that is actually a leak, a class imbalance nobody
noticed, or a "pattern" that is three outliers.

## When to use

- After cleaning, before feature engineering or modeling.
- When a model result is surprising and needs a data-level explanation.
- When deciding the split strategy (random vs stratified vs grouped).

## Operating rules

1. EDA reads the data; it never transforms the modeling frame. Plots and
   tables are artifacts, not pipeline steps.
2. Every claimed relationship gets a number (rate, correlation, group size).
   "Women survived more" is not a finding; "74.2% of women survived vs 18.9%
   of men (n=314 vs n=577)" is.
3. Report group sizes alongside every rate. A 100% survival rate on n=2 is
   noise, not signal.
4. Check the target relationship for leakage before celebrating it: a feature
   that predicts the target almost perfectly is a suspect, not a success.
5. Separate executed checks from judgment; refuse to rubber-stamp a `go`
   while red flags are unresolved.

## What this skill must do

- Describe univariate distributions (numeric and categorical) and flag skew,
  rare categories, and anomalies.
- Quantify bivariate relationships with the target (group rates, means,
  correlations) with group sizes.
- Visualize missingness and check whether missingness itself predicts the
  target.
- Recommend the split strategy from the evidence (stratified when classes
  are imbalanced; grouped when entities repeat).
- Return a verdict (`go` / `fix-first` / `stop`) with the EDA artifacts.

## Deterministic checks (run before drafting the recommendation)

```bash
python -c "
import pandas as pd
df = pd.read_csv('data/train.csv')
print('survival by Sex:'); print(df.groupby('Sex')['Survived'].agg(['mean','count']).round(3))
print('survival by Pclass:'); print(df.groupby('Pclass')['Survived'].agg(['mean','count']).round(3))
print('survival by Embarked:'); print(df.groupby('Embarked')['Survived'].agg(['mean','count']).round(3))
print('numeric correlation with Survived:'); print(df.corr(numeric_only=True)['Survived'].round(3))
print('missingness vs target:'); print(df.groupby('Survived')['Age'].apply(lambda s: s.isna().mean()).round(3))
"
```

## Workflow

1. Univariate pass: distributions, skew, rare categories, anomalies.
2. Bivariate pass: every candidate feature against the target, with group
   sizes and a number attached.
3. Missingness pass: does missingness itself carry signal?
4. Leakage smell test: any near-perfect predictor gets investigated, not
   celebrated.
5. Split recommendation and verdict, with plots and tables as artifacts.

## Red flags (any one forces `fix-first` or `stop`)

- A feature predicts the target near-perfectly (AUC > 0.95 on a single
  feature) with no plausible causal story — investigate for leakage.
- A reported rate rests on a tiny group (n < 20) with no caveat.
- Class imbalance ignored in the split plan (random split on a 90/10 target).
- Missingness predicts the target but the plan says nothing about it.
- A "pattern" supported only by a plot with no numbers behind it.

## Output contract

Always return these eight sections, in this order:

1. `Problem` — what question the EDA answers.
2. `Inputs` — cleaned frame, row/column counts.
3. `Checks performed` — each deterministic check and its output.
4. `Findings` — evidence table (`Finding | Evidence | Confidence |
   Owner action`).
5. `Decision` — `go` | `fix-first` | `stop` | `proceed-with-risk` |
   `needs-owner-review`.
6. `Risks` — what could still mislead (small groups, unexamined slices).
7. `Next actions` — concrete steps, in order, with an owner per step.
8. `Artifacts` — plots, summary tables, check outputs.

## Verdict ladder

- `go` — distributions understood, target relationships quantified, no
  unexamined red flags.
- `fix-first` — a concrete blocker (e.g. suspected leak) needs investigation.
- `stop` — the data cannot answer the question as framed.
- `proceed-with-risk` — the owner accepts named risks and monitoring is set.
- `needs-owner-review` — the agent cannot decide without a human owner.

## Final checks

- Every factual finding cites the exact file, column, or script output.
- Every rate is accompanied by its group size.
- No EDA step modified the modeling frame.
