"""Experiment log as a table and charts.   streamlit run viewer_app.py  ->  'Experiments' in the sidebar.

Reads experiments/experiments.csv (run_id, date, env, method, cv_score, lb_score, note, config). Scores are only comparable within one env."""
from pathlib import Path

import pandas as pd
import streamlit as st

CSV = Path(__file__).resolve().parents[1] / "experiments" / "experiments.csv"
st.set_page_config(page_title="GGA experiments", layout="wide")
st.title("Experiments")


@st.cache_data(show_spinner=False)
def load(path, mtime):
    d = pd.read_csv(path, dtype={"run_id": str})
    d["cv_score"] = pd.to_numeric(d["cv_score"], errors="coerce")
    d["lb_score"] = pd.to_numeric(d["lb_score"], errors="coerce")
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    d["auto"] = d["note"].fillna("").str.startswith("AUTO")        # draft rows written by fetch_run.py, note not filled in yet
    return d


df = load(str(CSV), CSV.stat().st_mtime)
envs = st.multiselect("env", sorted(df["env"].unique()), default=["kaggle"])
view = df[df["env"].isin(envs)]
q = st.text_input("search method / note")
if q:
    view = view[view[["method", "note"]].apply(lambda r: q.lower() in " ".join(r.astype(str)).lower(), axis=1)]

c1, c2, c3 = st.columns(3)
c1.metric("runs shown", len(view))
c2.metric("best cv_score", f"{view['cv_score'].max():.3f}" if view["cv_score"].notna().any() else "-")
c3.metric("best lb_score", f"{view['lb_score'].max():.3f}" if view["lb_score"].notna().any() else "-")
if view["auto"].any():
    st.warning(f"{int(view['auto'].sum())} run(s) have an AUTO note from fetch_run.py: fill in what changed / next idea in the csv.")

st.subheader("cv_score and lb_score by run")
chart = view.set_index("run_id")[["cv_score", "lb_score"]]
st.bar_chart(chart[["cv_score"]], height=280)
if view["lb_score"].notna().any():
    st.caption("leaderboard submissions")
    st.dataframe(view.loc[view["lb_score"].notna(), ["run_id", "date", "method", "lb_score", "note"]], hide_index=True, width="stretch")

st.subheader("all runs")
st.dataframe(view[["run_id", "date", "env", "cv_score", "lb_score", "method", "note"]], hide_index=True, width="stretch",
             column_config={"date": st.column_config.DateColumn("date"),
                            "cv_score": st.column_config.NumberColumn("cv", format="%.3f", width="small"),
                            "lb_score": st.column_config.NumberColumn("lb", format="%.3f", width="small"),
                            "method": st.column_config.TextColumn("method", width="large"),
                            "note": st.column_config.TextColumn("note", width="large")})
run = st.selectbox("read one run in full", view["run_id"].tolist()[::-1])
row = view[view["run_id"] == run].iloc[0]
st.markdown(f"**{row['run_id']}** ({row['env']}, {row['date']:%Y-%m-%d}): {row['method']}")
st.write(row["note"])
if isinstance(row.get("config"), str) and row["config"].strip().startswith("{"):
    import json
    with st.expander("config (every GGA_* setting the agent read)"):
        st.json(json.loads(row["config"]))
