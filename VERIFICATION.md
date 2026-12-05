# Verification — anti-reward-hacking evidence

Every rule below is verified with a command and its output, not just claimed.
Primary evidence: the executed `notebooks/titanic_e2e.ipynb` (0 errors) and
the leakage probes in its section 8. Reproduce with:

```bash
cd notebooks
python build_notebook.py
jupyter nbconvert --to notebook --execute titanic_e2e.ipynb \
  --output titanic_e2e.ipynb --allow-errors=False
```

Environment: shared venv (`~/workspace/cmpe256-agentic-coworkers/.venv`):
scikit-learn 1.5.2, pandas 3.0.6, numpy 1.26.4. `random_state=42` everywhere.

## Rule 1 — No leakage

**Requirement:** all preprocessing inside a sklearn `Pipeline` fitted on train
only; no target-derived features; no test data in any fit/transform/select
step.

**Evidence:**

1. Code inspection — `notebooks/titanic_e2e.ipynb`, section 6: one `Pipeline`
   per model: `TitanicFeatures()` (row-wise only) → `ColumnTransformer`
   (`SimpleImputer` + `StandardScaler` / `OneHotEncoder`) → estimator.
   `fit()` is called only on `X_train` (and inside `cross_validate` on train
   folds). The test set is first touched in section 7, after model selection.
2. Probe 1 (notebook section 8, executed): train/val/test share no
   `PassengerId` — asserts pass.
3. Probe 2 (notebook section 8, executed): the fitted imputer's Age median
   is **29.0**, equal to the **train** median (29.0) and different from the
   **full-data** median (28.0). If the imputer had been fitted on the full
   frame, the value would be 28.0. It is 29.0. This single number
   discriminates a train-only fit from a full-frame fit.
4. Probe 3 (notebook section 8, executed): no fitted feature name contains
   `Survived`; the feature list is printed in the notebook output.
5. Feature audit: `Title`, `FamilySize`, `IsAlone` are computed from one row
   alone (decision-time test in section 4, executed on a single row).
   Target encoding was proposed and **rejected** (skill 04).

**Verdict: PASS.**

## Rule 2 — Stratified split

**Requirement:** stratified train/validation/test (or stratified CV + held-out
test), fixed seed.

**Evidence** (notebook sections 5 and 8, executed):

```text
train=534  val=178  test=179
train survival rate: 0.3839
val survival rate: 0.3820
test survival rate: 0.3855
split audit OK: train/val/test PassengerIds are disjoint
```

Split code: `train_test_split(X, y, test_size=0.40, stratify=y,
random_state=42)` then a 50/50 stratified split of the remainder.
Model selection also uses 5-fold `StratifiedKFold` cross-validation on
train only.

**Verdict: PASS.**

## Rule 3 — Baseline first, multi-metric

**Requirement:** majority-class baseline + simple model before stronger
models; accuracy, precision, recall, F1, ROC-AUC + confusion matrix for
every model.

**Evidence** (notebook section 6, executed):

| Model | CV acc | CV F1 | CV AUC | Val acc | Val prec | Val rec | Val F1 | Val AUC |
|---|---|---|---|---|---|---|---|---|
| Majority baseline | 0.616 | 0.000 | 0.500 | 0.618 | 0.000 | 0.000 | 0.000 | 0.500 |
| Logistic regression | 0.805 | 0.738 | 0.858 | 0.843 | 0.813 | 0.765 | 0.788 | 0.883 |
| Random forest | 0.792 | 0.726 | 0.839 | 0.787 | 0.727 | 0.706 | 0.716 | 0.846 |
| Hist. grad. boosting | 0.813 | 0.749 | 0.861 | 0.820 | 0.810 | 0.691 | 0.746 | 0.848 |

Winner rule (declared before fitting): highest validation F1, ROC-AUC
tie-break → logistic regression. Test confusion matrix for the winner:
[[102, 8], [19, 50]].

**Verdict: PASS.**

## Rule 4 — Honest hold-out

**Requirement:** test set evaluated exactly once, at the end; test metrics
are the final reported numbers.

**Evidence** (notebook sections 6–7, executed):

- The test set (`X_test`, `y_test`) is created in section 5 and not referenced
  again until section 7.
- Section 7 fits the winner on `X_train` (not train+val) and scores on the
  test set once. Test metrics: **accuracy 0.849, precision 0.862, recall
  0.725, F1 0.787, ROC-AUC 0.876**.
- The Kaggle test set (`data/test.csv`, 418 rows) is unlabeled and was not
  used for any evaluation (see `data/DATA_SOURCE.md`).

**Verdict: PASS.**

## Rule 5 — Notebook executes clean

**Requirement:** `titanic_e2e.ipynb` runs end-to-end with 0 errors.

**Evidence:** executed with `jupyter nbconvert --execute` (see command at
top); exit code 0; all 23 cells have outputs; no `ename`/`evalue` error
outputs. Re-run the command above to confirm.

**Verdict: PASS.**

## Rule 6 — Agent claims re-verified, not trusted

**Requirement:** nothing the agents said is reported as a result without a
deterministic re-check.

**Evidence** (`notebooks/agent_run_log.md` + `agent_outputs/*.json`):

- Loader step 01 invented a dataset; retry 01b loaded the right file but
  falsely claimed Name/Ticket/Sex have missing values (they do not).
- EDA describe step 02: tool artifact correct; the model's summary table
  fabricated (age/score/grade, 1000 rows).
- EDA explain step 03: mostly correct; one mislabeled statistic.
- Missing step 04: status ok, no artifact (hollow success).
- Funnel step 05: error (missing values in frame).
- Cleaning step 06: killed mid-step by a service restart; retried as 06b.
- WorkflowPlannerAgent: could not run (no `invoke_agent()` method).

No agent output entered the modeling pipeline; all reported numbers come
from the deterministic notebook.

**Verdict: PASS (failures recorded, none hidden).**
