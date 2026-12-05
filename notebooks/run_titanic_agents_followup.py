"""Follow-up to run_titanic_agents.py (which was killed mid-step-06 by a
service restart after ~14 min).

Two bounded steps only:
  01b — DataLoaderToolsAgent RETRY with the absolute file path in the
         instructions (step 01 failed because the agent invented
         /path/to/mydata.csv instead of using the passed DataFrame).
  06b — DataCleaningAgent (advisory only).
Run under `timeout 700`: whatever does not finish in the window is recorded
as incomplete, not faked.
"""
import os
import sys
import time
from pathlib import Path

for _k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy",
           "ALL_PROXY", "all_proxy", "NO_PROXY", "no_proxy"):
    os.environ.pop(_k, None)
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ["no_proxy"] = "localhost,127.0.0.1"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
import run_titanic_agents as rta

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"


def main():
    rta.log("=== Titanic agent follow-up run started ===")
    from langchain_ollama import ChatOllama
    from ai_data_science_team.agents import DataCleaningAgent, DataLoaderToolsAgent

    df = pd.read_csv(DATA / "train.csv")
    llm = ChatOllama(model="llama3.2", base_url="http://127.0.0.1:11434",
                     temperature=0, num_ctx=2048)
    t0 = time.time()
    try:
        resp = llm.invoke("Reply with exactly this one word and nothing else: OK")
        rta.log(f"LLM smoke test OK in {time.time() - t0:.1f}s, reply={resp.content!r}")
    except Exception as e:
        rta.log(f"SMOKE TEST FAILED: {type(e).__name__}: {e}")
        return 2

    loader = DataLoaderToolsAgent(
        llm, invoke_react_agent_kwargs={"recursion_limit": 10})
    rta.run_step(
        loader, "01b_loader_retry",
        "Load the CSV file at this exact absolute path: "
        "/home/hatch/workspace/cmpe256-skills-agents/data/train.csv . "
        "It is the Titanic train set: 891 rows, 12 columns "
        "(PassengerId, Survived, Pclass, Name, Sex, Age, SibSp, Parch, "
        "Ticket, Fare, Cabin, Embarked). Report row count, columns, dtypes, "
        "and any immediate data-quality issues. Use ONLY this file path — "
        "do not invent a path.", df,
        "Retry of step 01 with the absolute path in the instructions.")

    cleaner = DataCleaningAgent(
        llm, file_name=str(rta.OUT / "06b_data_cleaner.py"),
        log_path=str(rta.OUT / "06b_cleaner.log"))
    rta.run_step(
        cleaner, "06b_cleaning_advice",
        "Inspect this dataset and report what cleaning it needs before "
        "modeling: missing values, duplicates, bad types, outliers. "
        "Do NOT modify any data — report only, with one recommended action "
        "per issue.", df,
        "Advisory only; the deterministic pipeline does the actual cleaning.")

    rta.log("=== Titanic agent follow-up run finished ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
