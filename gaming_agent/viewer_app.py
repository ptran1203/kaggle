"""Read a Kaggle notebook output as a table.   streamlit run viewer_app.py

Pick an experiment folder (runs/kaggle_*), then a run (<config>__<game>). One row per agent decision: frame (only if the
run saved frames.zip), time, mode/arm, action, what the model SAW, its PLAN, what it READ (screen + score), what it LEARNED.
The sidebar has the scores, the attempt/policy log and a button that downloads the newest notebook output.
"""
import base64, io, json, re, zipfile
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
TAGS = ["SEE", "SCREEN", "SCORE", "LEARNED", "PLAN", "ACT"]
st.set_page_config(page_title="GGA run viewer", layout="wide")


@st.cache_data(show_spinner=False)
def load_steps(path: str):
    text = Path(path).read_text(errors="replace")
    i = text.index("const STEPS=") + len("const STEPS=")
    return json.loads(text[i:text.rindex("]") + 1])


def tag(reply: str, name: str) -> str:
    m = re.search(rf"(?:^|\n){name}:\s*(.*?)(?=\n[A-Z]+:|\Z)", reply or "", re.S)
    return m.group(1).strip() if m else ""


def action_text(s):
    meta = s.get("meta") or {}
    cmd = meta.get("cmd", "")
    return cmd if cmd and not cmd.startswith("CPU ") else cmd or s.get("tool", "")


@st.cache_data(show_spinner=False)
def build_table(path: str):
    rows, first_seen = [], {}      # first_seen: when each planner note first appeared = how old it is on later rows
    for s in load_steps(path):
        meta = s.get("meta")
        if not meta:
            continue
        reply = meta.get("reply", "")
        notes = meta.get("notes", "")
        if notes:
            first_seen.setdefault(notes, s["t"])
        rows.append(dict(
            n=s["n"], t=s["t"], mode=meta.get("mode", ""), arm=meta.get("arm", ""),
            action=action_text(s), see=tag(reply, "SEE"),
            plan=tag(reply, "PLAN") or tag(notes, "PLAN"),
            read=(tag(reply, "SCREEN") or tag(notes, "SCREEN")),
            score_read=tag(reply, "SCORE"), learned=tag(reply, "LEARNED") or tag(notes, "LEARNED"),
            notes_t=first_seen.get(notes) if notes else None,
            score=s.get("score"), frozen=meta.get("frozen", 0), error=s.get("error", ""),
        ))
    return pd.DataFrame(rows)


@st.cache_resource(show_spinner=False)
def frames_zip(path: str):
    return zipfile.ZipFile(path)


def thumb(zf, n, width=200):
    try:
        im = Image.open(io.BytesIO(zf.read(f"{n:05d}.jpg"))).convert("RGB")
    except KeyError:
        return None
    im.thumbnail((width, width))
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=60)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------- sidebar
st.sidebar.title("GGA run viewer")
exps = sorted([d for d in RUNS.glob("kaggle_*") if (d / "runs").is_dir()], key=lambda d: d.stat().st_mtime, reverse=True)
if st.sidebar.button("Download newest notebook output"):
    import fetch_run
    n = 1
    while (RUNS / f"kaggle_{n}").exists():
        n += 1
    dest = RUNS / f"kaggle_{n}"; dest.mkdir(parents=True)
    with st.spinner(f"downloading to {dest.name} ..."):
        fetch_run.download(dest)
    st.rerun()
if not exps:
    st.info("No runs/kaggle_* folder yet. Use the button above or `python fetch_run.py`.")
    st.stop()
exp = st.sidebar.selectbox("experiment", exps, format_func=lambda d: d.name)
runs = sorted(p.parent for p in (exp / "runs").glob("*/steps.js"))
run = st.sidebar.selectbox("run", runs, format_func=lambda d: d.name)

# scores of the whole experiment
res_file = exp / "results.json"
if res_file.exists():
    res = json.loads(res_file.read_text())
    st.sidebar.caption(f"code version {res.get('version')}")
    st.sidebar.dataframe(pd.DataFrame([{"run": f"{r['config']}__{r['game']}", "raw": r.get("raw_best"), "score": round(r.get("score") or 0, 3)}
                                       for r in res["results"]]), hide_index=True)

# ---------------------------------------------------------------- main
df = build_table(str(run / "steps.js"))
zpath = run / "frames.zip"
zf = frames_zip(str(zpath)) if zpath.exists() else None
st.header(run.name)
c1, c2, c3 = st.columns(3)
c1.metric("decisions", len(df))
c2.metric("best score read", df["score"].dropna().max() if df["score"].notna().any() else "-")
c3.metric("frames saved", "yes" if zf else "no (run with frames=True)")

modes = sorted(df["mode"].unique())
default = [m for m in modes if m not in ("code", "idle", "scout")]
sel = st.multiselect("mode", modes, default=default or modes, help="code/idle/scout are one row per 0.2 s tick and drown the rest")
only_text = st.checkbox("only rows with model text (see / plan / read / learned)", value=False)
query = st.text_input("search in any text column")
view = df[df["mode"].isin(sel)]
if only_text:
    view = view[(view[["see", "plan", "read", "learned"]] != "").any(axis=1)]
if query:
    q = query.lower()
    view = view[view[["action", "see", "plan", "read", "score_read", "learned"]].apply(lambda r: q in " ".join(r.astype(str)).lower(), axis=1)]

per = 60
pages = max(1, (len(view) + per - 1) // per)
page = st.number_input(f"page (1-{pages}, {len(view)} rows)", 1, pages, 1)
chunk = view.iloc[(page - 1) * per: page * per].copy()
cols = ["t", "mode", "arm", "action", "see", "plan", "read", "score_read", "learned", "notes_t", "score", "error"]
if zf:
    chunk.insert(0, "frame", [thumb(zf, int(n)) for n in chunk["n"]])
    cols = ["frame"] + cols
cfg = {"frame": st.column_config.ImageColumn("frame", width="medium"),
       "t": st.column_config.NumberColumn("t (s)", format="%.1f", width="small"),
       "action": st.column_config.TextColumn("action", width="medium"),
       "see": st.column_config.TextColumn("observation", width="large"),
       "plan": st.column_config.TextColumn("plan", width="large"),
       "read": st.column_config.TextColumn("screen read", width="large"),
       "learned": st.column_config.TextColumn("learned", width="large"),
       "notes_t": st.column_config.NumberColumn("notes from t", format="%.1f", width="small",
                                                help="plan / screen read / learned come from the planner's last notes, written at this time; the observation column is fresh for this row")}
st.dataframe(chunk[cols], column_config=cfg, hide_index=True, width="stretch",
             row_height=110 if zf else 35, height=min(900, 60 + len(chunk) * (112 if zf else 37)))

# ---------------------------------------------------------------- replay: frame + the prompt the model had at that moment
calls_file = run / "calls.json"
st.subheader("Replay with prompts")
video = exp / "videos" / f"{run.name}.mp4"
if video.exists():
    with st.expander("video (real time, captions: time / score / command / SEE)"):
        vcol, _ = st.columns([2, 3])
        vcol.video(str(video))
if not zf:
    st.caption("no frames.zip in this run")
elif not calls_file.exists():
    st.caption("no calls.json: this run was made before prompts were logged")
else:
    cj = json.loads(calls_file.read_text())
    calls, systems = cj["calls"], cj["systems"]
    steps = [s for s in load_steps(str(run / "steps.js")) if f"{s['n']:05d}.jpg" in frames_zip(str(zpath)).namelist()]
    ts = [s["t"] for s in steps]
    if "rt" not in st.session_state or st.session_state.get("rt_run") != str(run):
        st.session_state.rt, st.session_state.rt_run = 0.0, str(run)
    b1, b2, b3, b4 = st.columns(4)
    starts = sorted(c["t0"] for c in calls if c["mode"] in ("line", "see"))
    if b1.button("<< previous call"):
        st.session_state.rt = max([x for x in starts if x < st.session_state.rt - 0.01] or [0.0])
    if b2.button("next call >>"):
        st.session_state.rt = min([x for x in starts if x > st.session_state.rt + 0.01] or [ts[-1]])
    if b3.button("-1 s"):
        st.session_state.rt = max(0.0, st.session_state.rt - 1)
    if b4.button("+1 s"):
        st.session_state.rt = min(ts[-1], st.session_state.rt + 1)
    t = st.slider("game time (s)", 0.0, float(ts[-1]), key="rt", step=0.2)
    step = min(steps, key=lambda s: abs(s["t"] - t))
    meta = step.get("meta") or {}
    left, right = st.columns([2, 3])
    left.image(Image.open(io.BytesIO(frames_zip(str(zpath)).read(f"{step['n']:05d}.jpg"))), caption=f"frame {step['n']}  t={step['t']}s  best score {step.get('score')}", width=520)
    left.write(f"action played at this tick: **{meta.get('cmd') or step.get('tool')}** (mode {meta.get('mode')})")
    started = [c for c in calls if c["t0"] <= t]
    for who, modes in (("actor call (latest started)", ("line", "see")), ("plan / coach call (latest started)", ("plan",))):
        c = next((c for c in reversed(started) if c["mode"] in modes), None)
        if c is None:
            right.caption(f"{who}: none yet")
            continue
        state = "REPLY NOT BACK YET at this moment" if c["t1"] > t else "reply already back"
        right.markdown(f"**{who}**: {c['mode']} ({c['who']}), started {c['t0']}s, took {c['t1'] - c['t0']:.2f}s, {c['images']} image(s), {state}")
        ci = run / "callimgs.zip"
        if c.get("files") and ci.exists():
            with zipfile.ZipFile(ci) as zi:
                for f_ in c["files"]:
                    right.image(zi.read(f_), caption=f"image the model received ({f_})", width=520)
        right.text_area("user text sent", c["text"], height=260, key=f"txt{modes[0]}{c['t0']}")
        right.text_area("reply", c["reply"], height=110, key=f"rep{modes[0]}{c['t0']}")
        with right.expander("system prompt"):
            st.code(systems.get(c["system"], ""), language=None)

# score over time + logs
if df["score"].notna().any():
    st.subheader("best score over time")
    st.line_chart(df.dropna(subset=["score"]).set_index("t")["score"])
st.subheader("action mix")
st.bar_chart(df["action"].str.slice(0, 40).value_counts().head(15))
for name in ("code_policies.log", "play.log"):
    f = run / name
    if f.exists() and f.stat().st_size:
        with st.expander(name):
            st.code(f.read_text(errors="replace")[-12000:])
