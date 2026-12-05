# Multi-Agent Run Log — Titanic

**System:** `business-science/ai-data-science-team` v0.0.0.9017
**Model:** local Ollama `llama3.2:3b` (`num_ctx=2048`), `http://127.0.0.1:11434`
**Agent venv:** `~/workspace/cmpe255-eda/part2/.venv` (Python 3.12.3,
ai-data-science-team 0.0.0.9017, langchain 1.5.2, langgraph 1.2.24)
**Scripts:** `run_titanic_agents.py` (steps 01–06),
`run_titanic_agents_followup.py` (steps 01b, 06b)
**Data:** `data/train.csv` — Titanic train, 891 rows × 12 cols.
**Raw records:** `agent_outputs/*.json` (status, elapsed, tool calls, AI
message, artifact summary, error, instructions, notes).

**Standing rule:** agents advise and explore only. Nothing an agent produced
entered the modeling pipeline; all reported results come from the
deterministic notebook (`titanic_e2e.ipynb`). An agent output is quoted as
correct only when a deterministic re-check confirms it.

## Run 1 — 2026-12-04 (original script)

| Step | Agent | Status | Time | What happened |
|---|---|---|---|---|
| 01_loader_describe | DataLoaderToolsAgent | ok | 118.3 s | **Fabricated.** Called `load_file` on invented path `/path/to/mydata.csv`, got "File not found", then invented a 100-row, 5-column dataset (id/name/age/city/salary). Never used the passed DataFrame. Fix: put the absolute path in the instructions (see 01b). |
| 02_eda_describe | EDAToolsAgent | ok | 112.7 s | **Tool output correct, AI message fabricated.** The `describe_df` artifact is real Titanic data (Survived mean 0.3838, "Braund, Mr. Owen Harris"). The model's own summary table invented age/score/grade and 1000 rows. |
| 03_eda_explain | EDAToolsAgent | ok | 174.6 s | **Mostly correct.** 891 rows, correct columns, survival 38.38%, Age mean 29.699, SibSp mean 0.523. One slip: the Pclass row repeats the Age statistics. |
| 04_eda_missing | EDAToolsAgent | ok | 24.7 s | **Hollow.** No artifact saved; the AI message is only a tool-call correction note. |
| 05_eda_funnel | EDAToolsAgent | **error** | 47.0 s | `ValueError: binarize(): columns contain missing values: Age, Embarked`. The funnel frame had unimputed NaNs (my preparation fault) and the agent called the wrong tool first (`visualize_missing`). |
| 06_cleaning_advice | DataCleaningAgent | **killed** | ~839 s | The runtime service restarted and SIGTERM'd the process ~14 min into the step. **No 06 record exists.** Retried as 06b. |

| (pre-run) | WorkflowPlannerAgent | **dropped** | — | It has no `invoke_agent()` method (raw LangGraph runnable with `get_plan()` / `invoke()`). Interface mismatch; recorded, not faked. |

## Run 2 — 2026-12-04 (follow-up, `timeout 700`)

Ollama had died in the same service restart; restarted first
(`~/workspace/goals/cmpe-256-rag/bin/bin/ollama serve`), verified
`curl localhost:11434/api/tags` returns `llama3.2:3b`.

| Step | Agent | Status | Time | What happened |
|---|---|---|---|---|
| 01b_loader_retry | DataLoaderToolsAgent | ok | 140.9 s | **Partial success.** The absolute-path fix worked: it loaded the real file (`file_path: /home/hatch/workspace/cmpe256-skills-agents/data/train.csv`), 891 rows, all 12 columns, correct dtypes. But its data-quality claims are wrong: it says Name, Ticket, Sex have missing values — none of them do. Only Age (177), Cabin (687), Embarked (2) are missing. The agent can read the file but its missingness report is unreliable. |
| 06b_cleaning_advice | DataCleaningAgent | **incomplete** | 700 s cap | Did not finish within the 700-second time-box (`timeout 700` killed the script, exit 124). No record was written — a step only writes its JSON at completion, so there is no artifact to quote. This is the second failed attempt for the cleaning agent (first killed by the service restart). |

## Bottom line

- Steps attempted: 8 (01, 02, 03, 04, 05, 06, 01b, 06b). Completed: 6
  (01, 01b, 02, 03, 04, 05). Errors: 1 (05). Killed/incomplete: 2 (06, 06b).
- The two clean outcomes — 01b loading the correct file, and 03's mostly
  correct EDA — show the system works when the prompt names the exact file
  and the tool matches the question.
- The failure pattern is the same as in the CMPE-255 EDA Part 2 run: this
  3B local model invents numbers when it is unsure (fabricated dataset,
  fabricated summary table, false missingness claims) and is slow
  (~2 min per step on this VM). Nothing it said was trusted without a
  deterministic re-check.
