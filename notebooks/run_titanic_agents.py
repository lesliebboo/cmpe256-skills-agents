"""Titanic multi-agent run — ai-data-science-team (0.0.0.9017) + local Ollama llama3.2.

Agents ADVISE and EXPLORE only. They never touch the modeling pipeline:
all cleaning / features / modeling / evaluation in notebooks/titanic_e2e.ipynb
is deterministic sklearn code, verified independently. Every agent call is
logged verbatim (instructions, tool calls, AI reply, artifacts, errors).

Environment notes (recorded, not assumed):
- Proxy env vars break httpx at import (bracketed IPv6 literals in NO_PROXY):
  strip them BEFORE importing langchain_ollama (same fix as Part 2 of EDA).
- Ollama server: local binary at ~/workspace/goals/cmpe-256-rag/bin/bin/ollama
  (0.35.1); model llama3.2:3b already pulled; num_ctx 2048 (tight VM memory).
- Python: ~/workspace/cmpe255-eda/part2/.venv (has ai-data-science-team).
"""
import base64
import json
import os
import sys
import time
import traceback
from pathlib import Path

for _k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy",
           "ALL_PROXY", "all_proxy", "NO_PROXY", "no_proxy"):
    os.environ.pop(_k, None)
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ["no_proxy"] = "localhost,127.0.0.1"

import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "agent_outputs"
OUT.mkdir(parents=True, exist_ok=True)
LOG_PATH = HERE / "titanic_agent_run.log"


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


ARTIFACT_KEYS = {
    "describe_df", "matrix_plot", "bar_plot", "heatmap_plot",
    "correlation_data", "plot_image", "plotly_figure",
    "report_file", "report_html",
}


def save_artifact_image(b64, path):
    try:
        raw = base64.b64decode(b64)
    except Exception:
        return None
    Path(path).write_bytes(raw)
    return str(path)


def save_one_artifact_dict(prefix, art, step_dir, summary):
    if not isinstance(art, dict):
        summary[prefix] = str(art)[:500]
        return
    for key, val in art.items():
        if key == "describe_df" and isinstance(val, dict):
            try:
                p = step_dir / f"{prefix}_describe.csv"
                pd.DataFrame(val).to_csv(p, index=False)
                summary[f"{prefix}.describe_csv"] = str(p)
            except Exception as e:
                summary[f"{prefix}.describe_csv_error"] = str(e)
        elif key in ("matrix_plot", "bar_plot", "heatmap_plot"):
            p = save_artifact_image(val, step_dir / f"{prefix}_{key}.png")
            summary[f"{prefix}.{key}"] = p
        elif key == "correlation_data" and isinstance(val, dict):
            try:
                p = step_dir / f"{prefix}_correlation_data.csv"
                pd.DataFrame(val).to_csv(p, index=False)
                summary[f"{prefix}.correlation_csv"] = str(p)
            except Exception as e:
                summary[f"{prefix}.correlation_csv_error"] = str(e)
        elif key == "plot_image" and isinstance(val, str):
            p = save_artifact_image(val, step_dir / f"{prefix}_funnel.png")
            summary[f"{prefix}.funnel_png"] = p
        elif key == "plot_image" and isinstance(val, dict):
            summary[f"{prefix}.funnel_png_error"] = val
        elif key == "plotly_figure" and isinstance(val, dict):
            p = step_dir / f"{prefix}_funnel_plotly.json"
            p.write_text(json.dumps(val), encoding="utf-8")
            summary[f"{prefix}.funnel_plotly_json"] = str(p)
        elif key == "report_file" and isinstance(val, str):
            dest = step_dir / Path(val).name
            try:
                import shutil
                shutil.copyfile(val, dest)
                summary[f"{prefix}.report_html"] = str(dest)
            except Exception as e:
                summary[f"{prefix}.report_html_error"] = str(e)
        elif key == "report_html":
            pass
        else:
            summary[f"{prefix}.{key}"] = (
                str(val)[:500] if not isinstance(val, (dict, list)) else type(val).__name__
            )


def save_artifacts(step_name, artifacts):
    summary = {}
    if not artifacts:
        return summary
    step_dir = OUT / step_name
    step_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(artifacts, dict):
        if any(k in ARTIFACT_KEYS for k in artifacts.keys()):
            save_one_artifact_dict(step_name, artifacts, step_dir, summary)
        else:
            for tool_name, art in artifacts.items():
                save_one_artifact_dict(tool_name, art, step_dir, summary)
    else:
        summary["artifact"] = str(artifacts)[:500]
    return summary


def run_step(agent, step_name, instructions, df, extra_note="", **invoke_kwargs):
    log(f"--- STEP {step_name} ---")
    log(f"instructions: {instructions}")
    if df is not None:
        log(f"data: {df.shape[0]} rows x {df.shape[1]} cols")
    if extra_note:
        log(f"note: {extra_note}")
    record = {
        "step": step_name,
        "instructions": instructions,
        "data_shape": list(df.shape) if df is not None else None,
        "data_columns": list(df.columns) if df is not None else None,
        "note": extra_note,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    t0 = time.time()
    df_arg = df.copy() if df is not None else None  # agents must never mutate our frame
    try:
        out = agent.invoke_agent(user_instructions=instructions, data_raw=df_arg,
                                 **invoke_kwargs)
        record["status"] = "ok"
        if out is not None:
            record["return_value"] = str(out)[:1000]
    except TypeError:
        # Code agents (cleaner / feature engineer / visualizer) take data_raw
        # as the FIRST argument; retry positionally.
        try:
            out = agent.invoke_agent(df_arg, instructions, **invoke_kwargs)
            record["status"] = "ok"
            record["call_form"] = "positional(data_raw, user_instructions)"
            if out is not None:
                record["return_value"] = str(out)[:1000]
        except Exception as e:
            record["status"] = "error"
            record["error"] = f"{type(e).__name__}: {e}"
            record["traceback"] = traceback.format_exc()[-3000:]
            log(f"ERROR in {step_name}: {record['error']}")
    except Exception as e:
        record["status"] = "error"
        record["error"] = f"{type(e).__name__}: {e}"
        record["traceback"] = traceback.format_exc()[-3000:]
        log(f"ERROR in {step_name}: {record['error']}")
    record["elapsed_sec"] = round(time.time() - t0, 1)
    for getter in ("get_tool_calls", "get_ai_message", "get_artifacts"):
        try:
            val = getattr(agent, getter)()
            key = {"get_tool_calls": "tool_calls",
                   "get_ai_message": "ai_message",
                   "get_artifacts": "artifact_summary"}[getter]
            if getter == "get_ai_message":
                val = str(val) if val is not None else None
            if getter == "get_artifacts":
                val = save_artifacts(step_name, val)
            record[key] = val
        except Exception as e:
            record[getter + "_error"] = str(e)
    rec_path = OUT / f"{step_name}.json"
    rec_path.write_text(json.dumps(record, indent=2, ensure_ascii=True, default=str),
                        encoding="utf-8")
    log(f"step {step_name}: status={record['status']} elapsed={record['elapsed_sec']}s "
        f"tools={record.get('tool_calls')} record={rec_path}")
    if record.get("ai_message"):
        log(f"AI message ({step_name}):\n{str(record['ai_message'])[:1500]}")
    return record


def main():
    log("=== Titanic agent run started ===")
    log(f"python: {sys.version.split()[0]}  executable: {sys.executable}")

    from langchain_ollama import ChatOllama
    from ai_data_science_team.agents import (
        DataCleaningAgent, DataLoaderToolsAgent, DataVisualizationAgent,
        FeatureEngineeringAgent,
    )
    from ai_data_science_team.ds_agents import EDAToolsAgent
    import ai_data_science_team

    try:
        from importlib.metadata import version as _v
        log(f"ai-data-science-team version: {_v('ai-data-science-team')}")
    except Exception:
        log("ai-data-science-team version: unknown")

    df = pd.read_csv(HERE.parent / "data" / "train.csv")
    log(f"Titanic train: {df.shape[0]} rows x {df.shape[1]} cols")

    llm = ChatOllama(model="llama3.2", base_url="http://127.0.0.1:11434",
                     temperature=0, num_ctx=2048)
    t0 = time.time()
    try:
        resp = llm.invoke("Reply with exactly this one word and nothing else: OK")
        log(f"LLM smoke test OK in {time.time() - t0:.1f}s, reply={resp.content!r}")
    except Exception as e:
        log(f"SMOKE TEST FAILED: {type(e).__name__}: {e}")
        return 2

    kwargs = {"invoke_react_agent_kwargs": {"recursion_limit": 10}}

    # NOTE (honest record): WorkflowPlannerAgent was planned as step 00 but
    # DROPPED — it has no invoke_agent() method (it is a raw LangGraph runnable
    # with get_plan()/invoke(), a different interface), so it does not fit this
    # run's uniform logging harness. The run still covers 5 agent classes.
    # 01 — loader agent
    loader = DataLoaderToolsAgent(llm, **kwargs)
    run_step(loader, "01_loader_describe",
             "Load and describe this dataset. Report row count, columns, dtypes, "
             "and any immediate data-quality issues you see.", df,
             "Titanic train.csv, 891 rows x 12 cols.")

    # 02-05 — EDA agent (proven in CMPE-255 EDA Part 2)
    eda = EDAToolsAgent(llm, **kwargs)
    run_step(eda, "02_eda_describe",
             "Describe the dataset with the describe_dataset tool.", df)
    run_step(eda, "03_eda_explain",
             "Give me a detailed narrative overview of this dataset using the "
             "explain_data tool.", df)
    run_step(eda, "04_eda_missing",
             "Visualize missing data in the dataset using the visualize_missing tool.",
             df, "Expect missing Age (177), Cabin (687), Embarked (2).")
    funnel = df[["Survived", "Pclass", "Sex", "Age", "SibSp", "Parch",
                 "Fare", "Embarked"]].copy()
    run_step(eda, "05_eda_funnel",
             "Use the correlation funnel tool to analyze the dataset. Use Survived "
             "as the target. Use target_bin_index 1 (the survived bin) to compare "
             "against.", funnel,
             "Curated frame: 8 columns, target Survived; text ID columns excluded.")

    # 06 — cleaning agent (advisory only: it must not modify our modeling data)
    cleaner = DataCleaningAgent(
        llm, file_name=str(OUT / "06_data_cleaner.py"),
        log_path=str(OUT / "06_cleaner.log"))
    run_step(cleaner, "06_cleaning_advice",
             "Inspect this dataset and report what cleaning it needs before "
             "modeling: missing values, duplicates, bad types, outliers. "
             "Do NOT modify any data — report only, with one recommended action "
             "per issue.", df,
             "Advisory only; the deterministic pipeline does the actual cleaning.")

    # 07 — feature engineering agent (advisory only)
    fe = FeatureEngineeringAgent(
        llm, file_name=str(OUT / "07_feature_engineer.py"),
        log_path=str(OUT / "07_feature_engineer.log"))
    run_step(fe, "07_feature_advice",
             "Suggest engineered features for predicting Survived from these "
             "columns. For each suggestion say why it should help and whether "
             "it could leak the target. Do NOT modify any data — report only.",
             df, "Advisory only; features in the notebook are row-wise and "
             "leak-free by construction (Title, FamilySize, IsAlone).",
             target_variable="Survived")

    # 08 — visualization agent
    viz = DataVisualizationAgent(
        llm, file_name=str(OUT / "08_data_visualization.py"),
        log_path=str(OUT / "08_visualization.log"))
    run_step(viz, "08_viz_survival",
             "Create a bar plot of survival rate by passenger sex and passenger "
             "class (Pclass). Use the plot tools available to you.", df,
             "Survival by Sex x Pclass — the single most informative slice.")

    log("=== Titanic agent run finished ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
