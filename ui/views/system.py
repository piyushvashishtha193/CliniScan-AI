import pandas as pd
import streamlit as st

import shared
from app.core.logging import read_latencies
from app.services import llm

shared.header("System", "For development: see how long each step takes and whether the AI calls worked.")

shared.sheet_title("Time per stage (seconds)")
latencies = read_latencies()
if latencies:
    df = pd.DataFrame(latencies)
    summary = df.groupby("stage")["seconds"].agg(runs="count", mean="mean", p95=lambda s: s.quantile(0.95), last="last")
    st.dataframe(summary.round(2).sort_values("mean", ascending=False), width="stretch")
else:
    st.caption("No timings yet. Process a consultation first.")

shared.sheet_title("LLM calls, latest first")
trace = llm.read_trace(limit=100)
if trace:
    df = pd.DataFrame(trace)
    cols = [c for c in ("time", "stage", "provider", "model", "seconds", "prompt_chars", "response_chars", "ok", "error")
            if c in df]
    st.dataframe(df[cols], width="stretch", hide_index=True)
    st.caption("Only sizes and timings are logged. Set LLM_TRACE_CONTENT=true in .env to also log the (redacted) text.")
else:
    st.caption("No LLM calls yet.")
