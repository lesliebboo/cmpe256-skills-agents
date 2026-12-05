# Video script — Titanic E2E with SKILL.md Skills and a Multi-Agent System
<!-- Target: ~9-10 minutes. Screen: the executed notebook + the skills folder.
     Record with OBS (Display Capture, 1920x1080, 30fps). Speak over the notebook
     as you scroll; show the agent log when you talk about the agents. -->

## 0:00–0:45 — What this assignment is

Hi — this is the walkthrough for my CMPE-256 assignment: write or reuse
SKILL.md skills for data science, run them end-to-end with a multi-agent
system, and prove the skills do not reward-hack.

I did it on the Titanic dataset — 891 labeled passengers, predict who
survived. Two parts: six original SKILL.md skills, each with an explicit
anti-reward-hacking contract, and a multi-agent run with the open-source
ai-data-science-team library, running locally on Ollama with Llama 3.2.

The one sentence that matters: the agents advise and explore, but the
deterministic sklearn code does the modeling — and the notebook verifies
every anti-cheating rule with evidence, not claims.

## 0:45–2:00 — The six skills

[Show skills/ folder.]

The skills are in the `skills/` folder, adapted from ideas in the reference
repos — especially Emily2040's data-science-agent-skills, which has explicit
decision contracts and leakage probes. I wrote my own wording and cited the
sources in each file header.

One: load and profile — provenance, hash, key audit. Two: cleaning —
reversible, logged, no raw file ever touched. Three: EDA — every rate with
its group size. Four: feature engineering — every feature passes a
decision-time test. Five: modeling and validation — baseline first,
multi-metric, test set touched once. Six: leakage audit — the adversarial
skill that can veto a result.

Every skill returns the same eight-section output contract — problem,
inputs, checks, findings, decision, risks, next actions, artifacts — and a
verdict: go, fix-first, or stop.

## 2:00–3:30 — The data and the EDA

[Show notebook sections 1–3.]

Train is 891 rows. Survival rate 38.4 percent. Age is missing for 177
passengers, Cabin for 687 — Cabin gets dropped, Age gets median-imputed
inside the pipeline. Two rows are missing Embarked.

The EDA facts: women survived at 74.2 percent versus 18.9 percent for men.
First class 63 percent, third class 24 percent. Age missingness is the same
in both classes, so it carries no signal and median imputation is safe. And
no single feature is near-perfect — no leakage smell.

## 3:30–5:00 — Features and the split

[Show notebook section 4–5.]

Three engineered features, all row-wise, all safe by construction: Title
from the name — Mister, Missus, Miss, Master, Rare — FamilySize, and
IsAlone. I rejected target encoding: it uses the answer to predict the
answer, and the skill forbids it.

The split is stratified 60-20-20 with a fixed seed: 534 train, 178
validation, 179 test, survival rates 38.4, 38.2, 38.6 percent. Validation
picks the model. The test set is evaluated exactly once, at the end.

## 5:00–6:30 — Baselines and models

[Show notebook section 6.]

Baseline first: the majority-class baseline gets 61.8 percent accuracy and
an F1 of zero — it never predicts survival at all. Simple logistic
regression jumps to 84.3 percent accuracy on validation, F1 0.788,
ROC-AUC 0.883. Random forest and histogram gradient boosting are close
behind but do not beat it. The winner rule was declared before fitting:
highest validation F1, ROC-AUC breaks ties. Logistic regression wins.

## 6:30–7:30 — The honest hold-out and the leakage audit

[Show notebook sections 7–8.]

The winner, evaluated once on the test set: accuracy 0.849, precision
0.862, recall 0.725, F1 0.787, ROC-AUC 0.876. Confusion matrix: 102 true
negatives, 8 false positives, 19 false negatives, 50 true positives.

Then the leakage audit, three executable probes. One: the splits are
disjoint on PassengerId. Two: the fitted imputer's Age median is 29 — the
train median — not 28, the full-data median. That number proves the
preprocessing learned from train only. Three: no feature references the
target. All six leak families probed, no open findings. Verdict: go.

## 7:30–8:45 — What the agents actually did — including the failures

[Show agent_run_log.md and one agent JSON.]

This is the part I want to be honest about. The multi-agent run used five
agent classes: loader, EDA, cleaning, feature engineering, visualization.
The EDA agent's tool output was correct — real Titanic describe statistics.
But the model's own summary table was fabricated: age, score, grade, a
thousand rows that do not exist. And the loader agent invented an entire
dataset — id, name, age, city, salary — because it went looking for a file
path instead of using the data it was given. The planning agent could not
run at all: it has no invoke-agent method, a different interface.

So the design held: agents suggest, deterministic code decides, and every
agent claim is re-checked. If I had trusted the agents' numbers, the report
would contain invented statistics. The log records all of it.

## 8:45–9:30 — Limitations and close

Limitations: 891 rows is small — the 179-row test set means a few points of
metric noise, and logistic regression beating the trees is a small-data
effect, not a general claim. The Kaggle test set is unlabeled and was not
used. No hyperparameter tuning, deliberately: with 534 training rows,
tuning on validation would overfit the selection.

Repo layout: skills, notebooks with the executed notebook and the agent
run log, data with provenance and hashes, plus the report and the
verification file with the evidence for every anti-reward-hacking rule.
Thanks for watching.
