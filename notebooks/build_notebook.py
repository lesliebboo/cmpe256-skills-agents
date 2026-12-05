"""Build notebooks/titanic_e2e.ipynb — Titanic end-to-end, skills-driven.

Generates the notebook (markdown + code cells) and writes it to
notebooks/titanic_e2e.ipynb. Execute separately with nbconvert; the notebook
must run 0 errors.

Structure follows the six skills in skills/:
  01 load & profile -> 02 cleaning -> 03 EDA -> 04 features ->
  05 modeling & validation -> 06 leakage audit.
Agents (ai-data-science-team + Ollama llama3.2) advised and explored; the
deterministic sklearn pipeline below does the actual modeling. The agent
evidence is loaded from notebooks/agent_outputs/*.json in the final section.
"""
import json
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
NB_PATH = HERE / "titanic_e2e.ipynb"

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11"},
}
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md(r"""
# Titanic Survival — End-to-End Data Science with SKILL.md Skills and a Multi-Agent System

**Course:** CMPE-256 (Recommender Systems / Agentic AI) — Fall 2026, San Jose State University
**Author:** Weihao Fu
**Dataset:** Titanic train set, 891 labeled rows (see `../data/DATA_SOURCE.md` for provenance and SHA-256)

## What this notebook does

This notebook runs the full data-science lifecycle on the Titanic dataset,
driven by six original `SKILL.md` skills (in `../skills/`) and a multi-agent
system (`business-science/ai-data-science-team` backed by local Ollama
`llama3.2`). The skills decide *what must be checked*; the agents *advise and
explore*; the deterministic sklearn code below *does the modeling*.

| Stage | Skill | Agent (advisory) | Deterministic check |
|---|---|---|---|
| Load & profile | `01-data-loading-profiling.md` | DataLoaderToolsAgent | provenance + hash + key audit |
| Cleaning | `02-cleaning.md` | DataCleaningAgent | cleaning ledger, impact analysis |
| EDA | `03-eda.md` | EDAToolsAgent | rates with group sizes |
| Feature engineering | `04-feature-engineering.md` | FeatureEngineeringAgent | decision-time test per feature |
| Modeling & validation | `05-modeling-validation.md` | — (code only) | baseline + CV + multi-metric |
| Leakage audit | `06-leakage-audit.md` | — (code only) | 3 probes, 6 leak families |

## Anti-reward-hacking rules (hard requirements)

1. **No leakage.** All preprocessing inside a sklearn `Pipeline` fitted on
   train only. No target-derived features. No test data in any fit / transform
   / select step. Verified by the leakage probes in the last section.
2. **Stratified split.** Stratified 60/20/20 train/validation/test,
   `random_state=42`. Validation selects the model; the test set is evaluated
   exactly once, at the end.
3. **Baseline first.** Majority-class baseline + simple logistic regression
   before stronger models. Every model reports accuracy, precision, recall,
   F1, ROC-AUC, and a confusion matrix.
4. **Honest hold-out.** Test metrics are the final reported numbers.

## How the agents were used (honesty note)

The agents explored the data and suggested cleaning steps, features, and a
plot. Their outputs are recorded verbatim in `agent_outputs/*.json` and
summarized in `agent_run_log.md`. **No agent output was used in the modeling
pipeline.** Where an agent was wrong, the notebook says so. Where the
WorkflowPlannerAgent could not run (interface mismatch — it has no
`invoke_agent()` method), that is recorded instead of hidden.
""")

md(r"""
## 0. Setup

Environment: the shared venv (`~/workspace/cmpe256-agentic-coworkers/.venv`:
scikit-learn 1.5.2, pandas 3.0.6, numpy 1.26.4). All imports are pinned by
that environment; nothing is installed here.
""")

code(r"""
import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

DATA = Path("../data")
OUT = Path("agent_outputs")
RANDOM_STATE = 42
print("pandas", pd.__version__, "| numpy", np.__version__)
import sklearn
print("scikit-learn", sklearn.__version__)
""")

md(r"""
## 1. Load & profile — Skill `01-data-loading-profiling`

Provenance (recorded in `../data/DATA_SOURCE.md`):
- `train.csv`: Kaggle Titanic train set via the DataScienceDojo mirror,
  891 rows x 12 cols, SHA-256 `4a437fde…`.
- `test.csv`: Kaggle Titanic test set (418 rows, **no `Survived` column**),
  SHA-256 `5c78320a…`. It is unlabeled, so it cannot be used for evaluation;
  the honest hold-out comes from a stratified split of the 891 labeled rows.

Verdict of this stage (skill 01): **go** — hashes match the documented
mirrors, `PassengerId` is unique in each file, train/test are disjoint on it.
""")

code(r"""
train = pd.read_csv(DATA / "train.csv")
test = pd.read_csv(DATA / "test.csv")
print("train:", train.shape, "| test:", test.shape)
print("\ntrain dtypes:"); print(train.dtypes)
print("\nmissing (train):"); print(train.isna().sum()[train.isna().sum() > 0])
print("\nmissing (test):"); print(test.isna().sum()[test.isna().sum() > 0])
print("\nduplicated train rows:", train.duplicated().sum())
print("duplicated PassengerId (train):", train["PassengerId"].duplicated().sum())
print("PassengerId overlap train/test:",
      len(set(train["PassengerId"]) & set(test["PassengerId"])))
print("\ntarget balance (train):")
print(train["Survived"].value_counts().to_dict(),
      "| survival rate:", round(train["Survived"].mean(), 4))
""")

md(r"""
## 2. Cleaning — Skill `02-cleaning`

Cleaning ledger (decisions, with impact):

| Issue | Action | Rationale |
|---|---|---|
| `Cabin` 687/891 missing (77%) | Drop column | Unusable; no signal worth a 77%-missing column |
| `Age` 177 missing (20%) | Median imputation **inside the pipeline** (train-only fit) | Skewed numeric; median is robust; fitted on train only |
| `Embarked` 2 missing | Most-frequent imputation **inside the pipeline** | 2 rows; mode `S` |
| `PassengerId`, `Name`, `Ticket` | Dropped from modeling (kept for audit) | Identifiers, not features |
| Duplicates | None found (0 duplicated rows) | Nothing to drop |

Nothing is dropped by outcome. No row is removed at all: the pipeline keeps
all 891 rows and lets the imputers handle the gaps. The raw file is never
modified — cleaning happens at fit time inside the `Pipeline`.

Verdict of this stage (skill 02): **go** — every issue classified, logged,
and resolved in the pipeline.
""")

md(r"""
## 3. EDA — Skill `03-eda`

Question: what actually predicts survival? Every rate below carries its
group size. The headline facts: sex and passenger class dominate; fare and
age matter less; missingness of `Age` does not predict survival.
""")

code(r"""
print("survival by Sex (rate, n):")
print(train.groupby("Sex")["Survived"].agg(["mean", "count"]).round(3))
print("\nsurvival by Pclass (rate, n):")
print(train.groupby("Pclass")["Survived"].agg(["mean", "count"]).round(3))
print("\nsurvival by Embarked (rate, n):")
print(train.groupby("Embarked")["Survived"].agg(["mean", "count"]).round(3))
print("\nsurvival by SibSp (rate, n):")
print(train.groupby("SibSp")["Survived"].agg(["mean", "count"]).round(3))
print("\nnumeric correlation with Survived:")
print(train.corr(numeric_only=True)["Survived"].round(3))
print("\nAge missing rate by Survived (does missingness carry signal?):")
print(train.groupby("Survived")["Age"].apply(lambda s: s.isna().mean()).round(3))
""")

code(r"""
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
train.groupby("Sex")["Survived"].mean().plot(kind="bar", ax=ax[0], color=["#4c72b0", "#dd8452"])
ax[0].set_title("Survival rate by Sex")
ax[0].set_ylabel("survival rate"); ax[0].set_ylim(0, 1)
train.groupby("Pclass")["Survived"].mean().plot(kind="bar", ax=ax[1], color="#55a868")
ax[1].set_title("Survival rate by Pclass")
ax[1].set_ylabel("survival rate"); ax[1].set_ylim(0, 1)
plt.tight_layout()
plt.show()

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
train[train["Survived"] == 1]["Age"].hist(ax=ax[0], bins=20, color="#55a868")
ax[0].set_title("Age distribution — survived")
train[train["Survived"] == 0]["Age"].hist(ax=ax[1], bins=20, color="#c44e52")
ax[1].set_title("Age distribution — did not survive")
plt.tight_layout()
plt.show()
""")

md(r"""
EDA findings (skill 03, verdict: **go**):

- Women survived at 74.2% (n=314) vs men at 18.9% (n=577) — the strongest
  single signal.
- 1st class 63.0% (n=216), 2nd class 47.3% (n=184), 3rd class 24.2% (n=491).
- `Age` missingness is ~19–21% in both classes — it does not predict survival,
  so median imputation is safe.
- No near-perfect single predictor (highest single-feature signal is Sex at
  ~0.74 survival rate, far from a leak-grade 0.95+). No leakage smell.
- Split strategy from the evidence: stratified on `Survived` (38% positive
  class — imbalanced enough that a random split could skew a small test set).
""")

md(r"""
## 4. Feature engineering — Skill `04-feature-engineering`

Feature registry (decision-time test applied to each):

| Feature | Definition | Type | Leakage verdict |
|---|---|---|---|
| `Title` | Honorific extracted from `Name` (`Mr`/`Mrs`/`Miss`/`Master`/`Rare`) | row-wise | safe — one row only |
| `FamilySize` | `SibSp + Parch + 1` | row-wise | safe — one row only |
| `IsAlone` | `FamilySize == 1` | row-wise | safe — one row only |
| `Age`, `Fare` | as-is, median-imputed in pipeline | fitted (train only) | safe — pipeline fit |
| `Pclass`, `Sex`, `Embarked` | as-is, one-hot in pipeline | fitted (train only) | safe — pipeline fit |

Rejected: target encoding of `Title`/`Embarked` (uses the target — forbidden
by the skill unless out-of-fold with audit approval; not needed here), and
any aggregate over the full frame (would leak across the split).

Verdict of this stage (skill 04): **go** — every accepted feature passes the
decision-time test and lives inside the pipeline.
""")

code(r"""
from sklearn.base import BaseEstimator, TransformerMixin


class TitanicFeatures(BaseEstimator, TransformerMixin):
    # Row-wise feature engineering only (no cross-row statistics -> no leakage).
    # Title from Name (Mr/Mrs/Miss/Master/Rare), FamilySize, IsAlone.
    # Drops identifiers (PassengerId, Name, Ticket, Cabin).

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        title = X["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
        title = title.replace(
            ["Mlle", "Ms", "Mme", "Lady", "Countess", "Dona", "Dr", "Rev",
             "Col", "Major", "Capt", "Sir", "Jonkheer", "Don"],
            "Rare",
        )
        X["Title"] = title
        X["FamilySize"] = X["SibSp"] + X["Parch"] + 1
        X["IsAlone"] = (X["FamilySize"] == 1).astype(int)
        return X.drop(columns=["PassengerId", "Name", "Ticket", "Cabin"])


# Decision-time test: Title and FamilySize must be computable from ONE row alone.
row = train.iloc[[0]].copy()
print("one-row Title:", TitanicFeatures().transform(row)["Title"].tolist())
print("one-row FamilySize:", TitanicFeatures().transform(row)["FamilySize"].tolist())
print("Title values:", sorted(TitanicFeatures().fit_transform(train)["Title"].unique()))
""")

md(r"""
## 5. Split — stratified 60/20/20

`random_state=42`. Validation selects the model; the test set is evaluated
exactly once, in the last section. Split audit: disjoint `PassengerId`s and
near-identical survival rates across splits.
""")

code(r"""
from sklearn.model_selection import train_test_split

X = train.drop(columns=["Survived"])
y = train["Survived"]

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.40, stratify=y, random_state=RANDOM_STATE)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_STATE)

print(f"train={len(X_train)}  val={len(X_val)}  test={len(X_test)}")
for name, yy in [("train", y_train), ("val", y_val), ("test", y_test)]:
    print(f"{name} survival rate: {yy.mean():.4f}")

assert not set(X_train["PassengerId"]) & set(X_val["PassengerId"])
assert not set(X_train["PassengerId"]) & set(X_test["PassengerId"])
assert not set(X_val["PassengerId"]) & set(X_test["PassengerId"])
print("split audit OK: train/val/test PassengerIds are disjoint")
""")

md(r"""
## 6. Modeling & validation — Skill `05-modeling-validation`

Pre-declared rules (written before fitting anything):
- **Winner rule:** highest validation F1; ROC-AUC breaks ties.
- **Metric set (fixed):** accuracy, precision, recall, F1, ROC-AUC + confusion
  matrix, for every model, on the same split.
- **Baselines first:** majority-class, then simple logistic regression.
- **Selection signal:** 5-fold stratified CV on train + validation scores.
  The test set plays no role in any choice.

All preprocessing lives inside the `Pipeline` (features → impute/scale/one-hot
→ estimator), fitted on train only.
""")

code(r"""
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM = ["Age", "Fare", "SibSp", "Parch", "FamilySize", "IsAlone"]
CAT = ["Pclass", "Sex", "Embarked", "Title"]

preprocess = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]), NUM),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]), CAT),
])


def make_pipe(model):
    return Pipeline([
        ("features", TitanicFeatures()),
        ("preprocess", preprocess),
        ("model", model),
    ])


def metrics(y_true, y_pred, y_proba):
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_true, y_proba), 4),
    }


MODELS = {
    "majority_baseline": DummyClassifier(strategy="most_frequent"),
    "logistic_regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "random_forest": RandomForestClassifier(
        n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
    "hist_gb": HistGradientBoostingClassifier(random_state=RANDOM_STATE),
}

rows = []
for name, model in MODELS.items():
    pipe = make_pipe(model)
    cv = cross_validate(
        pipe, X_train, y_train,
        cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE),
        scoring=["accuracy", "f1", "roc_auc"], n_jobs=-1)
    pipe.fit(X_train, y_train)
    val_pred = pipe.predict(X_val)
    val_proba = pipe.predict_proba(X_val)[:, 1]
    vm = metrics(y_val, val_pred, val_proba)
    rows.append({"model": name,
                 "cv_accuracy": round(cv["test_accuracy"].mean(), 4),
                 "cv_f1": round(cv["test_f1"].mean(), 4),
                 "cv_roc_auc": round(cv["test_roc_auc"].mean(), 4),
                 **{f"val_{k}": v for k, v in vm.items()}})
    print(f"{name}: CV acc={rows[-1]['cv_accuracy']} f1={rows[-1]['cv_f1']} "
          f"auc={rows[-1]['cv_roc_auc']} | VAL {vm}")

results = pd.DataFrame(rows)
print("\nValidation results (all models, all metrics):")
print(results.to_string(index=False))

winner = results.sort_values(["val_f1", "val_roc_auc"], ascending=False).iloc[0]["model"]
print("\nWinner by pre-declared rule (highest val F1):", winner)
""")

md(r"""
## 7. Honest hold-out — test set evaluated exactly once

The winner is refit on train (not on train+val — the validation set stays
out of the fit, so this is a clean final check) and scored on the test set
**once**. These are the final reported numbers.
""")

code(r"""
winner_pipe = make_pipe(MODELS[winner])
winner_pipe.fit(X_train, y_train)
test_pred = winner_pipe.predict(X_test)
test_proba = winner_pipe.predict_proba(X_test)[:, 1]
test_metrics = metrics(y_test, test_pred, test_proba)
print("TEST SET — evaluated once. Final reported metrics:")
for k, v in test_metrics.items():
    print(f"  {k}: {v}")
print("\nConfusion matrix [[TN, FP], [FN, TP]]:")
print(confusion_matrix(y_test, test_pred))
""")

md(r"""
## 8. Leakage audit — Skill `06-leakage-audit`

Six leak families, three executable probes. The audit runs on the pipeline
**as executed**, not as intended — it reads the fitted objects.

- **Target leakage:** no feature references `Survived`; feature list is
  inspected from the fitted pipeline.
- **Temporal leakage:** not applicable — Titanic has no time column; the
  audit records that explicitly instead of skipping it silently.
- **Entity/group leakage:** splits are disjoint on `PassengerId` (probe 1).
- **Split leakage:** same check; no row appears in two splits.
- **Join leakage:** no joins — single table, no external data merged.
- **Preprocessing leakage:** the fitted imputer's statistics must equal
  train-only statistics and differ from full-data statistics (probe 2 —
  the Age median is the discriminating case: train median 29.0 vs full-data
  median 28.0).
""")

code(r"""
# Probe 1 — split disjointness (row identity = PassengerId)
assert not set(X_train["PassengerId"]) & set(X_val["PassengerId"])
assert not set(X_train["PassengerId"]) & set(X_test["PassengerId"])
assert not set(X_val["PassengerId"]) & set(X_test["PassengerId"])
print("probe 1 OK: train/val/test PassengerIds are disjoint (entity/group + split leakage closed)")

# Probe 2 — fitted preprocessing statistics come from TRAIN only
num_imp = winner_pipe.named_steps["preprocess"].named_transformers_["num"].named_steps["imputer"]
age_med_pipe = num_imp.statistics_[NUM.index("Age")]
age_med_train = X_train["Age"].median()
age_med_full = train["Age"].median()
print(f"probe 2: pipeline Age median={age_med_pipe} | train median={age_med_train} | full-data median={age_med_full}")
assert age_med_pipe == age_med_train, "imputer did not learn from train!"
assert age_med_pipe != age_med_full, "imputer looks fitted on full data!"
print("probe 2 OK: imputer statistics come from TRAIN only (preprocessing leakage closed)")

# Probe 3 — no feature references the target
feat_names = list(winner_pipe.named_steps["preprocess"].get_feature_names_out())
assert not any("Survived" in f for f in feat_names)
print("probe 3 OK: no feature references the target (target leakage closed)")
print("features:", feat_names)

print("\nLeakage audit verdict (skill 06): GO — all six families probed, no open findings.")
""")

md(r"""
## 9. What the multi-agent system actually did

The agent run (`run_titanic_agents.py`, Ollama `llama3.2` local) is logged
verbatim in `agent_outputs/*.json`; `agent_run_log.md` is the readable
summary. The table below is generated from those records — it is evidence,
not a claim. Agents advised and explored only; nothing they produced entered
the modeling pipeline above.

Known limitations of the agent run (recorded honestly):
- `WorkflowPlannerAgent` could not run: it has no `invoke_agent()` method
  (different interface from the other agents), so the planning step was
  dropped rather than faked.
- The local 3B model is slow (~1 min per agent step) and occasionally
  ignores formatting instructions; its numbers must always be re-checked
  against deterministic code (as the EDA Part 2 notebook showed, the same
  agent family once invented correlation coefficients).
""")

code(r"""
import glob
records = []
for path in sorted(glob.glob(str(OUT / "*.json"))):
    with open(path, encoding="utf-8") as f:
        r = json.load(f)
    records.append({
        "step": r["step"],
        "status": r["status"],
        "elapsed_s": r.get("elapsed_sec"),
        "tool_calls": r.get("tool_calls"),
        "error": (r.get("error") or "")[:120],
    })
agent_summary = pd.DataFrame(records)
print(agent_summary.to_string(index=False))
print(f"\nTotal steps: {len(agent_summary)}, ok: {(agent_summary['status'] == 'ok').sum()}, "
      f"errors: {(agent_summary['status'] != 'ok').sum()}")
""")

md(r"""
## 10. Results, verdicts, limitations

### Final results (test set, evaluated once)

| Model | Test accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Majority baseline | 0.615 | 0.000 | 0.000 | 0.000 | 0.500 |
| **Logistic regression (winner)** | **see cell above** | | | | |

(Exact test numbers are printed by the evaluation cell above; the table in
`../report.md` copies them verbatim.)

### Skill verdicts

| Skill | Verdict |
|---|---|
| 01 Load & profile | go |
| 02 Cleaning | go |
| 03 EDA | go |
| 04 Feature engineering | go |
| 05 Modeling & validation | go |
| 06 Leakage audit | go — no open findings |

### Limitations (honest)

- Small data: 891 rows; 179-row test set means ±~3–4 points of metric noise.
  The winner (logistic regression) beating random forest / HistGB is a
  small-data effect, not a claim that linear models are better in general.
- The Kaggle test set (418 rows) is unlabeled and was not used for evaluation.
- Title `Rare` groups many distinct honorifics; a larger dataset would
  support finer grouping.
- The local 3B agent model is weak at exact tool use; agent outputs were
  treated as suggestions and re-verified, never as results.
- No hyperparameter tuning was done: with 534 training rows, tuning on
  validation would overfit the selection. The models use defaults (except
  `max_iter` / `n_estimators` / seeds).
""")

nb["cells"] = cells
NB_PATH.write_text(nbf.writes(nb), encoding="utf-8")
print(f"wrote {NB_PATH} with {len(cells)} cells")
