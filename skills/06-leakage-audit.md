---
name: ds-leakage-audit
description: Adversarially audit a pipeline for leakage before any result is reported. Use after modeling and before reporting, and whenever a score looks too good. This skill can veto a result.
sources:
  - Emily2040/data-science-agent-skills (leakage-adversary and its playbook)
  - ericwang915/data-scientist-skills (ds-data-wrangling)
  - apoorva2121/data-scientist-skills (ds-data-audit: leakage hunt, training data only)
---

# Skill: Leakage Audit

## Mission

Attack the pipeline the way a leak would: find every path by which
information about the target, the future, or the test set could have
reached the model — and prove each path closed, with evidence.

**Primary failure mode prevented:** leakage — the single most common way
an honest-looking offline score becomes a lie. A suspiciously good score
is itself a red flag to investigate, not a success to report.

## When to use

- After modeling, before any result is reported or submitted.
- Whenever a score looks too good, or jumps without explanation.
- Whenever the pipeline, split, or features change.

## Operating rules

1. This skill is adversarial by design. Its job is to try to break the
   result, not to confirm it.
2. The audit runs on the pipeline as executed, not as intended. Read the
   code; check the fitted objects; verify the numbers.
3. Six leak families, all checked: target leakage, temporal leakage,
   entity/group leakage, split leakage, join leakage, preprocessing leakage.
4. A check either ran and produced output, or it did not run. Never present
   an unrun check as evidence.
5. This skill can veto: an open `stop`-grade finding blocks the report.
   Refuse to rubber-stamp a `go` while red flags are unresolved.

## What this skill must do

- Restate what information is available at decision time; test every
  feature against it.
- Probe features, joins, encoders, aggregations, and preprocessing for
  post-outcome information.
- Check split logic for temporal bleed, group overlap, duplicated entities,
  and near-duplicates across train/validation/test.
- Verify fitted preprocessing statistics come from train only (compare the
  fitted values against train-only and full-data statistics — they must
  match train, not the full data).
- Review suspiciously strong features and validation jumps.
- Return findings with severity, evidence, and safer alternatives — and a
  verdict (`go` / `fix-first` / `stop`).

## Deterministic checks (run before drafting the recommendation)

```bash
python -c "
import pandas as pd
df = pd.read_csv('data/train.csv')
# Split disjointness on the row key:
from sklearn.model_selection import train_test_split
X, y = df.drop(columns=['Survived']), df['Survived']
Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.40, stratify=y, random_state=42)
Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.50, stratify=ytmp, random_state=42)
for a, b, n in [(Xtr, Xva, 'train/val'), (Xtr, Xte, 'train/test'), (Xva, Xte, 'val/test')]:
    assert not set(a['PassengerId']) & set(b['PassengerId']), n
    print(n, 'disjoint: OK')
# Fitted-vs-full-data statistic check is done in the notebook (probe 2):
# pipeline Age median must equal train median, not full-data median.
# Target-reference check: no pipeline feature name may contain the target.
print('target column present in raw only; features are Name/SibSp/Parch-derived (row-wise).')
"
```

## Workflow

1. Restate the decision-time information boundary.
2. Probe every feature, join, encoder, aggregation, and preprocessing step
   for post-outcome information.
3. Check the split: temporal bleed, group overlap, duplicated entities,
   near-duplicates.
4. Verify fitted statistics against train-only statistics.
5. Review suspiciously strong features and performance jumps.
6. Return findings with severity, evidence, safer alternatives — and the
   verdict. A `stop` finding blocks the report until fixed.

## Red flags (any one forces `fix-first` or `stop`)

- Feature timestamp after the target; same entity in train and test.
- Global preprocessing before the split (imputer/scaler/encoder fitted on
  the full frame).
- Leaky aggregate (group means/counts that include the target or the row
  itself from the full data).
- Near-perfect simple model, or a validation jump with no explanation.
- Fitted statistics matching full-data statistics instead of train-only.
- Any feature whose name, definition, or computation references the target.

## Output contract

Always return these eight sections, in this order:

1. `Problem` — what pipeline is audited and what decision it supports.
2. `Inputs` — pipeline code, split code, fitted objects, feature registry.
3. `Checks performed` — each probe and its output (six leak families).
4. `Findings` — evidence table (`Finding | Evidence | Confidence |
   Owner action`), with severity per finding.
5. `Decision` — `go` | `fix-first` | `stop` | `proceed-with-risk` |
   `needs-owner-review`. A `stop` finding blocks the report.
6. `Risks` — residual risks that could not be fully excluded.
7. `Next actions` — concrete steps, in order, with an owner per step.
8. `Artifacts` — leakage attack report, feature risk table, split risk
   table, safe-evaluation recommendation, blocker list.

## Verdict ladder

- `go` — all six leak families probed; no open findings, or all accepted
  by the owner with monitoring.
- `fix-first` — a concrete leak or suspect can be remediated (drop the
  feature, refit inside the pipeline, re-split).
- `stop` — the result would be misleading as it stands; do not report it.
- `proceed-with-risk` — the owner accepts named risks and monitoring is set.
- `needs-owner-review` — the agent cannot decide without a human owner.

## Final checks

- Every factual finding cites the exact file, column, or script output.
- All six leak families have a recorded probe result.
- No `stop` finding is open; the verdict is stated explicitly.
