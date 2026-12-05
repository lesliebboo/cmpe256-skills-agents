---
name: ds-load-profile
description: Load a tabular dataset and profile it before any analysis. Use when starting a new dataset, before cleaning, EDA, or modeling, and whenever the data's shape, types, or provenance are in doubt.
sources:
  - business-science/ai-data-science-team (DataLoaderToolsAgent)
  - Emily2040/data-science-agent-skills (ai-data-readiness-triage, dataset-contract-forensics)
  - ericwang915/data-scientist-skills (ds-data-wrangling, ds-exploratory-analysis)
  - Votee-AI/magic-agent-skills (loading, profiling)
---

# Skill: Data Loading & Profiling

## Mission

Produce a trustworthy, checkable record of what the data *is* before anyone
reasons about what it *means*.

**Primary failure mode prevented:** analysis built on a misunderstood file —
wrong grain, silent type coercion, duplicated rows, or a train/test mix-up
discovered only after results are reported.

## When to use

- At the start of any dataset task, before cleaning, EDA, or modeling.
- When a dataset arrives from a new source, mirror, or teammate.
- When results look suspicious and the data itself has not been re-checked.

## Operating rules

1. Never modify the raw file. Work on a copy; keep the original byte-identical.
2. Record provenance first: source URL, download date, SHA-256 hash, row/column
   counts. A dataset without a hash is unverified.
3. Run deterministic checks before asking anyone for context already on disk.
4. Separate executed checks from judgment. A check either ran and produced
   output, or it did not run — never present an unrun check as evidence.
5. Refuse to rubber-stamp a `go` while red flags are unresolved.

## What this skill must do

- Load the file and report: shape, column names, dtypes, row grain (what one
  row represents), primary-key candidate and its uniqueness.
- Profile every column: missing rate, distinct count, min/max/mean for
  numerics, most frequent values for categoricals.
- Verify the target (if any): name, type, class balance, and whether the
  target column is present in every file it should — or absent where it must
  be (e.g. an unlabeled test set).
- Check train/test identity: are the files disjoint on the key? Do they share
  the same schema?
- Return a verdict (`go` / `fix-first` / `stop`) with named evidence.

## Deterministic checks (run before drafting the recommendation)

```bash
sha256sum data/train.csv data/test.csv
python -c "
import pandas as pd
tr = pd.read_csv('data/train.csv'); te = pd.read_csv('data/test.csv')
print(tr.shape, te.shape)
print(tr.dtypes)
print('missing train:'); print(tr.isna().sum()[tr.isna().sum() > 0])
print('duplicated train rows:', tr.duplicated().sum())
print('target balance:'); print(tr['Survived'].value_counts(normalize=True))
print('key overlap train/test:', len(set(tr['PassengerId']) & set(te['PassengerId'])))
"
```

## Workflow

1. Record provenance (source, date, SHA-256, shape) in `data/DATA_SOURCE.md`.
2. Load and profile every column; save the profile as an artifact.
3. Verify the row grain and the key: one row = one passenger; `PassengerId`
   unique in each file; train/test disjoint on it.
4. Verify the target: present in train, absent in test, balance reported.
5. List findings as red flags or clean passes; issue the verdict.

## Red flags (any one forces `fix-first` or `stop`)

- Hash mismatch with the documented source, or no hash recorded.
- Duplicated key values, or train/test key overlap.
- Target column missing where expected, or present where it must be absent.
- A column's dtype contradicts its meaning (e.g. a numeric ID read as text
  with mixed formats, dates read as strings with multiple formats).
- Row count far from the documented count with no explanation.

## Output contract

Always return these eight sections, in this order:

1. `Problem` — what dataset is being loaded and for what task.
2. `Inputs` — file paths, hashes, source URLs.
3. `Checks performed` — each deterministic check and its output.
4. `Findings` — evidence table (`Finding | Evidence | Confidence |
   Owner action`).
5. `Decision` — `go` | `fix-first` | `stop` | `proceed-with-risk` |
   `needs-owner-review`.
6. `Risks` — what could still be wrong and what it would cost.
7. `Next actions` — concrete steps, in order, with an owner per step.
8. `Artifacts` — profile file, provenance note, check outputs.

## Verdict ladder

- `go` — evidence is sufficient; no red flags, or all are accepted by the owner.
- `fix-first` — a concrete blocker (e.g. key overlap) can be remediated first.
- `stop` — the data cannot support the task as stated (wrong grain, no target,
  unverifiable source).
- `proceed-with-risk` — the owner accepts named risks and monitoring is set.
- `needs-owner-review` — the agent cannot decide without a human owner.

## Final checks

- Every factual finding cites the exact file, column, or script output.
- The profile artifact exists on disk and matches the numbers in the report.
- No raw file was modified (hash unchanged after the run).
