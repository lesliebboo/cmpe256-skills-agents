# Data sources

## Files in this folder

| File | Rows | Columns | SHA-256 | Source |
|---|---|---|---|---|
| `train.csv` | 891 | 12 | `4a437fde05fe5264e1701a7387ac6fb75393772ba38bb2c9c566405af5af4bd7` | Kaggle Titanic train set, via DataScienceDojo mirror: https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv |
| `test.csv` | 418 | 11 | `5c78320a80dc159b35c408363be46a5d93f078183d539db75ee42a796d6a4e95` | Kaggle Titanic test set, via agconti mirror: https://raw.githubusercontent.com/agconti/kaggle-titanic/master/data/test.csv |

Downloaded 2026-12-04. Verified after download: `train.csv` is 891x12 with
columns `PassengerId, Survived, Pclass, Name, Sex, Age, SibSp, Parch, Ticket,
Fare, Cabin, Embarked`; `test.csv` is 418x11 (same columns minus `Survived`);
`PassengerId` is unique in each file and the two files are disjoint on it;
survival rate in train is 0.3838 (342 survived / 549 did not).

## Why the Kaggle test set is NOT used for evaluation

`test.csv` has no `Survived` column — it is unlabeled. It cannot produce an
honest metric, and the Kaggle `gender_submission.csv` is only a sample
submission, not ground truth. The honest hold-out in this project therefore
comes from a stratified 60/20/20 split of the 891 labeled rows
(`random_state=42`): train 534 / validation 178 / test 179, with near-identical
survival rates (0.3839 / 0.3820 / 0.3855). The test split is evaluated exactly
once, at the end of `notebooks/titanic_e2e.ipynb`.

## Missing values (train)

| Column | Missing | Rate |
|---|---|---|
| Age | 177 | 19.9% |
| Cabin | 687 | 77.1% |
| Embarked | 2 | 0.2% |

`Cabin` is dropped (unusable at 77% missing). `Age` is median-imputed and
`Embarked` mode-imputed inside the sklearn `Pipeline`, fitted on train only
(see skill `02-cleaning.md` and the leakage audit in the notebook).
