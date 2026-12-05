# Titanic Survival — SKILL.md Skills + Multi-Agent Data Science

**Course:** CMPE-256, Fall 2026, San Jose State University
**Author:** Weihao Fu
**Dataset:** Titanic train set (891 labeled rows)

## What this is

An end-to-end data-science project built on two ideas from the assignment:

1. **SKILL.md skills** — six original skills in `skills/`, each with an explicit
   anti-reward-hacking contract and a `go / fix-first / stop` verdict.
   Adapted (own wording, sources cited in each file header) from
   [Emily2040/data-science-agent-skills](https://github.com/Emily2040/data-science-agent-skills)
   (decision contracts, leakage probes),
   [ericwang915/data-scientist-skills](https://github.com/ericwang915/data-scientist-skills)
   (lifecycle coverage),
   [wenmin-wu/ds-skills](https://github.com/wenmin-wu/ds-skills) (Kaggle
   patterns), and
   [apoorva2121/data-scientist-skills](https://github.com/apoorva2121/data-scientist-skills)
   (staged gates with evidence).
2. **A multi-agent system** —
   [business-science/ai-data-science-team](https://github.com/business-science/ai-data-science-team)
   (v0.0.0.9017), run locally with Ollama `llama3.2:3b`. Five agent classes
   ran on the Titanic data: loader, EDA tools, cleaning, feature
   engineering, visualization. Their outputs are recorded verbatim in
   `notebooks/agent_outputs/` and summarized in
   `notebooks/agent_run_log.md` — including the failures.

The agents **advise and explore only**. All modeling is deterministic
sklearn code in `notebooks/titanic_e2e.ipynb`, verified independently.

## Repo layout

```text
.
├── README.md
├── report.md                  # write-up: approach, results, leakage audit, limitations
├── VERIFICATION.md            # evidence for every anti-reward-hacking rule
├── skills/                    # six original SKILL.md skills
│   ├── 01-data-loading-profiling.md
│   ├── 02-cleaning.md
│   ├── 03-eda.md
│   ├── 04-feature-engineering.md
│   ├── 05-modeling-validation.md
│   └── 06-leakage-audit.md
├── notebooks/
│   ├── titanic_e2e.ipynb      # fully executed, 0 errors
│   ├── build_notebook.py      # generates the notebook
│   ├── run_titanic_agents.py  # the multi-agent run (Ollama llama3.2)
│   ├── agent_run_log.md       # what the agents actually did (incl. failures)
│   └── agent_outputs/         # verbatim JSON record per agent step
├── data/
│   ├── train.csv              # Titanic train, 891x12
│   ├── test.csv               # Titanic test, 418x11 (unlabeled — not used for eval)
│   └── DATA_SOURCE.md         # provenance + SHA-256
└── scripts/
    └── video-script.md        # ~9-10 min narration for the explanation video
```

## Skills ↔ agents map

| Stage | Skill | Agent (advisory) | Deterministic check |
|---|---|---|---|
| Load & profile | `01-data-loading-profiling.md` | DataLoaderToolsAgent | provenance + hash + key audit |
| Cleaning | `02-cleaning.md` | DataCleaningAgent | cleaning ledger, impact analysis |
| EDA | `03-eda.md` | EDAToolsAgent | rates with group sizes |
| Feature engineering | `04-feature-engineering.md` | FeatureEngineeringAgent | decision-time test per feature |
| Modeling & validation | `05-modeling-validation.md` | — (code only) | baseline + CV + multi-metric |
| Leakage audit | `06-leakage-audit.md` | — (code only) | 3 probes, 6 leak families |

## Results (test set, evaluated once)

Stratified 60/20/20 split (`random_state=42`): train 534 / validation 178 /
test 179. Winner by pre-declared rule (highest validation F1): logistic
regression.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Majority baseline | 0.615 | 0.000 | 0.000 | 0.000 | 0.500 |
| Logistic regression | 0.849 | 0.862 | 0.725 | 0.787 | 0.876 |
| Random forest | — (validation only) | | | | |
| Hist. gradient boosting | — (validation only) | | | | |

Validation (model selection): logistic regression acc 0.843 / F1 0.788 /
AUC 0.883; random forest F1 0.716; HistGB F1 0.746. Test confusion matrix
(winner): [[102, 8], [19, 50]].

Full numbers in `report.md`; evidence in `VERIFICATION.md`.

## Anti-reward-hacking rules (verified, not claimed)

1. **No leakage.** All preprocessing inside a sklearn `Pipeline` fitted on
   train only. No target-derived features. Leakage probes pass (see
   `VERIFICATION.md` — incl. the discriminating check: fitted Age median
   29.0 = train median, not the full-data median 28.0).
2. **Stratified split.** 60/20/20, stratified, fixed seed; survival rates
   0.384 / 0.382 / 0.386.
3. **Baseline first.** Majority baseline + logistic regression before
   stronger models; all five metrics + confusion matrix for every model.
4. **Honest hold-out.** Test set evaluated exactly once, at the end.

## How to reproduce

```bash
# 1. Python env: scikit-learn 1.5.2, pandas 3.0.6 (or newer; notebook was
#    executed with the shared venv ~/workspace/cmpe256-agentic-coworkers/.venv)
# 2. Rebuild + execute the notebook:
cd notebooks
python build_notebook.py
jupyter nbconvert --to notebook --execute titanic_e2e.ipynb \
  --output titanic_e2e.ipynb --allow-errors=False

# 3. Re-run the agents (needs Ollama on 127.0.0.1:11434 with llama3.2,
#    and the ai-data-science-team 0.0.0.9017 env):
python run_titanic_agents.py
```

## Honest limitations

- 891 rows is small: the 179-row test set carries ±3–4 points of metric
  noise; logistic regression beating the trees is a small-data effect.
- The Kaggle test set is unlabeled and was not used for evaluation.
- The local 3B agent model hallucinates: it invented a dataset in one step
  and fabricated a summary table in another (see `agent_run_log.md`). Agent
  outputs were treated as suggestions and re-verified, never as results.
- No hyperparameter tuning: with 534 training rows, tuning on validation
  would overfit the selection.
