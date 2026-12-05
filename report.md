# Titanic Survival — Project Report

**Course:** CMPE-256, Fall 2026, San Jose State University
**Author:** Weihao Fu
**Date:** 2026-12-04

## 1. Approach

This project answers the assignment in two layers:

1. **Six original SKILL.md skills** (`skills/`) that encode *how* each stage of
   a data-science task must be done, each with an explicit anti-reward-hacking
   contract and a `go / fix-first / stop` verdict. The contract pattern (an
   eight-section output contract, a five-state verdict ladder, red-flag lists,
   and an evidence table) is adapted from
   [Emily2040/data-science-agent-skills](https://github.com/Emily2040/data-science-agent-skills)
   (25 judgment-heavy skills; no license file was visible, so ideas only were
   adapted, no text copied). Lifecycle coverage draws on
   [ericwang915/data-scientist-skills](https://github.com/ericwang915/data-scientist-skills)
   (MIT) and concrete technique patterns on
   [wenmin-wu/ds-skills](https://github.com/wenmin-wu/ds-skills) (MIT).
   Process-supervision thinking (verify the process, not just the final
   score; silent errors are the dominant failure) comes from
   [zjunlp/DataMind](https://github.com/zjunlp/DataMind) (DataPRM /
   LongDS-Bench). Layered validation (schema → constraints → content →
   sanity) and cleaning-plan discipline come from
   [Votee-AI/magic-agent-skills](https://github.com/Votee-AI/magic-agent-skills)
   (Apache-2.0). The case-based reasoning idea (retrieve a past solution,
   adapt it, revise from execution feedback) is from
   [DS-Agent](https://github.com/guosyjlu/DS-Agent) (ICML 2024; note the
   correct owner is `guosyjlu`, not `guosyju` as printed in the assignment).
   The scientific skill library's split-before-fit rules are from
   [K-Dense-AI/scientific-agent-skills](https://github.com/K-Dense-AI/scientific-agent-skills).
2. **A multi-agent system** —
   [business-science/ai-data-science-team](https://github.com/business-science/ai-data-science-team)
   (v0.0.0.9017), run locally with Ollama `llama3.2:3b`. The alternative
   framework,
   [K-Dense-AI/agentic-data-scientist](https://github.com/K-Dense-AI/agentic-data-scientist),
   was studied and *not* used: it requires paid OpenRouter + Anthropic keys
   and has no local-model path, while ai-data-science-team documents Ollama
   support and maps directly onto a tabular pipeline (loader → cleaner →
   feature engineering → EDA → evaluation). Its `ModelEvaluationAgent`
   prefers cross-validation holdout predictions over a random split and
   labels the fallback as potentially optimistic — a stance this project
   shares.

**Division of labor (the key design decision):** the agents advise and
explore only. All modeling is deterministic sklearn code. Agent outputs were
treated as suggestions and re-verified; the agent log (`agent_run_log.md`)
records their failures verbatim, including invented numbers.

## 2. Data

Titanic train set, 891 rows x 12 columns, via the DataScienceDojo mirror
(SHA-256 in `data/DATA_SOURCE.md`). Survival rate 38.4%. Missing: Age 177,
Cabin 687, Embarked 2. The Kaggle test set (418 rows) is unlabeled and was
not used for evaluation; the honest hold-out is a stratified 60/20/20 split
of the 891 labeled rows (`random_state=42`): train 534 / validation 178 /
test 179, survival rates 0.384 / 0.382 / 0.386.

## 3. Method

- **Cleaning:** `Cabin` dropped (77% missing); `Age` median-imputed and
  `Embarked` mode-imputed *inside the pipeline* (train-only fit); no rows
  dropped; raw file never modified.
- **Features (all row-wise, leak-free by construction):** `Title` from `Name`,
  `FamilySize = SibSp + Parch + 1`, `IsAlone`. Target encoding rejected by
  the feature skill. All preprocessing inside one sklearn `Pipeline` per
  model (features → impute/scale/one-hot → estimator).
- **Split:** stratified 60/20/20, fixed seed; validation selects the model;
  test evaluated exactly once.
- **Models:** majority-class baseline, logistic regression, random forest
  (300 trees), histogram gradient boosting. Winner rule declared before
  fitting: highest validation F1, ROC-AUC tie-break.
- **Metrics (fixed set):** accuracy, precision, recall, F1, ROC-AUC +
  confusion matrix, for every model.

## 4. Results

| Model | CV acc | CV F1 | CV AUC | Val acc | Val prec | Val rec | Val F1 | Val AUC |
|---|---|---|---|---|---|---|---|---|
| Majority baseline | 0.616 | 0.000 | 0.500 | 0.618 | 0.000 | 0.000 | 0.000 | 0.500 |
| Logistic regression | 0.805 | 0.738 | 0.858 | 0.843 | 0.813 | 0.765 | 0.788 | 0.883 |
| Random forest | 0.792 | 0.726 | 0.839 | 0.787 | 0.727 | 0.706 | 0.716 | 0.846 |
| Hist. grad. boosting | 0.813 | 0.749 | 0.861 | 0.820 | 0.810 | 0.691 | 0.746 | 0.848 |

Winner: **logistic regression** (highest validation F1).

**Test set — evaluated once:**

| Metric | Value |
|---|---|
| Accuracy | 0.849 |
| Precision | 0.862 |
| Recall | 0.725 |
| F1 | 0.787 |
| ROC-AUC | 0.876 |

Confusion matrix [[TN, FP], [FN, TP]] = [[102, 8], [19, 50]].

Reading: a simple, well-regularized linear model beats the trees on 534
training rows — a small-data effect, not a general claim. The model is good
at not crying wolf (precision 0.862) and weaker at finding every survivor
(recall 0.725): 19 of 69 test survivors were missed.

## 5. Leakage audit

Skill `06-leakage-audit` probed all six leak families; three executable
probes are in the notebook:

1. **Split disjointness** — train/val/test share no `PassengerId`.
2. **Fitted statistics are train-only** — the fitted imputer's Age median is
   29.0, equal to the train median and *different* from the full-data median
   (28.0). This single number discriminates a train-only fit from a
   full-frame fit.
3. **No target reference** — no pipeline feature name contains `Survived`;
   all features are row-wise or pipeline-fitted.

Temporal leakage: not applicable (no time column) — recorded explicitly.
Join leakage: none (single table, no external merge). Verdict: **go**, no
open findings. Full evidence in `VERIFICATION.md`.

## 6. What the agents actually did

Five agent classes ran (see `notebooks/agent_run_log.md` for the verbatim
record):

| Step | Agent | Result |
|---|---|---|
| 01 | DataLoaderToolsAgent | **Failed honestly** — invented `/path/to/mydata.csv` and a 100-row, 5-column dataset (id/name/age/city/salary) instead of using the data. Retried as 01b with the absolute path. |
| 02 | EDAToolsAgent (describe) | Tool output correct (real Titanic stats); the model's own summary table was **fabricated** (age/score/grade, 1000 rows). |
| 03 | EDAToolsAgent (explain) | Mostly correct (891 rows, 38.38% survival, correct means); one mislabeled statistic (Age mean pasted under Pclass). |
| 04 | EDAToolsAgent (missing) | Status ok but **no artifact** — hollow success. |
| 05 | EDAToolsAgent (funnel) | **Error** — `binarize()` failed on missing Age/Embarked (frame not imputed before the funnel; our preparation fault + wrong tool choice). |
| 06 | DataCleaningAgent | Run killed mid-step by a service restart; retried as 06b (see log). |
| — | WorkflowPlannerAgent | Could not run: no `invoke_agent()` method (different interface). Recorded, not faked. |

Lesson: the same agent family that invented correlation coefficients in the
CMPE-255 EDA Part 2 notebook did it again here. The design held — agents
suggest, deterministic code decides, and every agent claim is re-checked.

## 7. Limitations

- **Small data.** 891 rows; a 179-row test set means ±3–4 points of metric
  noise. Do not over-read the ranking between logistic regression and the
  trees.
- **Unlabeled Kaggle test set** was not used; the hold-out is an internal
  split, not an external validation.
- **No hyperparameter tuning** (deliberate): with 534 training rows, tuning
  on validation would overfit the selection.
- **`Title=Rare`** groups many distinct honorifics; finer grouping needs
  more data.
- **Local 3B agent model** is weak at exact tool use and slow (~2 min per
  step on CPU); its outputs are suggestions, never results.
- **Class imbalance** (38% positive) is mild; no resampling was applied, and
  recall (0.725) shows the cost.
