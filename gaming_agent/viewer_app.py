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

from lv.draw_actions import ActionOverlay

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
PIC_W = 520         # width in px of each picture in the call player
SHOW_VIDEO = True    # the run's mp4 under the summary (rendered by fetch_run.py / make_video.py; MAKE_VIDEOS in fetch_run.py)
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
            tool=s.get("tool"), params=s.get("params"),
        ))
    return pd.DataFrame(rows)


@st.cache_resource(show_spinner=False)
def frames_zip(path: str):
    return zipfile.ZipFile(path)


def thumb(zf, n, width=200, step=None):
    """step: the decision's tool and params; its input (click, hover, keys) is drawn on the thumbnail (draw_actions.py)."""
    try:
        im = Image.open(io.BytesIO(zf.read(f"{n:05d}.jpg"))).convert("RGB")
    except KeyError:
        return None
    if step and isinstance(step.get("tool"), str) and isinstance(step.get("params"), dict):
        ov = ActionOverlay()
        ov.feed({"t": 0.0, **step})
        ov.draw(im, 0.1)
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
    bar = st.sidebar.progress(0.0, text=f"downloading to {dest.name} ...")
    fetch_run.download(dest, progress=lambda fr, tx: bar.progress(min(1.0, fr), text=f"downloading {dest.name}: {tx}"))
    fetch_run.make_videos(dest, progress=lambda fr, tx: bar.progress(min(1.0, fr), text=f"rendering videos: {tx}"))
    bar.progress(1.0, text="scoring and logging to experiments.csv ...")
    fetch_run.log_download(dest)
    bar.empty()
    st.rerun()
if not exps:
    st.info("No runs/kaggle_* folder yet. Use the button above or `python fetch_run.py`.")
    st.stop()
exp = st.sidebar.selectbox("experiment", exps, format_func=lambda d: d.name)
runs = sorted(p.parent for p in (exp / "runs").glob("*/steps.js"))
if not runs:
    st.warning(f"{exp.name} has no run with steps.js (an empty or failed download?). Pick another experiment, or delete this folder.")
    st.stop()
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

video = exp / "videos" / f"{run.name}.mp4"
have_video = video.exists() and video.stat().st_size > 10_000          # not the empty stub an interrupted render leaves
calls_file = run / "calls.json"
if SHOW_VIDEO and not have_video and zf and calls_file.exists():
    if st.button("make video (real time mp4, needs ffmpeg, takes a minute or two)"):
        import make_video
        video.parent.mkdir(exist_ok=True)
        vbar = st.progress(0.0, text="rendering ...")
        make_video.video(run, video, progress=lambda fr, tx: vbar.progress(min(1.0, fr), text=f"rendering: {tx}"))
        vbar.empty()
        st.rerun()
if SHOW_VIDEO and have_video:
    st.video(str(video))
elif SHOW_VIDEO and not zf:
    st.caption("no frames.zip in this run (run with frames=True to get a video)")

def pic_box_of(size):
    """Where the game picture sits inside the grid margin of a saved call image (the margin is int(1.5 * font) + 4 on every side, font = shorter picture side // 45, at least 10)."""
    W, H = size
    for m in range(4, min(W, H) // 4):
        w, h = W - 2 * m, H - 2 * m
        if w > 0 and h > 0 and m == int(max(10, min(w, h) // 45) * 1.5) + 4:
            return (m, m, w, h)
    return (0, 0, W, H)


def played_ops(reply):
    try:
        from lv.core import parse_program
        return parse_program(reply or "")
    except Exception:
        return []


cimg_path = run / "callimgs.zip"
calls = json.loads(calls_file.read_text(errors="replace")).get("calls", []) if calls_file.exists() else []
if cimg_path.exists() and calls:
    def call_player(playing):
        czf = frames_zip(str(cimg_path))
        who = st.radio("calls of", ["actor", "coach"], horizontal=True)
        idx = [i for i, c in enumerate(calls) if (c.get("mode") == "see") == (who == "actor") and c.get("files")]
        if not idx:
            st.caption("no calls with pictures")
        else:
            top = len(idx) - 1
            if "call_pos" not in st.session_state:
                st.session_state.call_pos = top
            st.session_state.call_pos = min(st.session_state.call_pos, top)
            if playing:
                st.session_state.call_pos = 0 if st.session_state.call_pos >= top else st.session_state.call_pos + 1
            pos = st.slider("call (by game time)", 0, top, key="call_pos")
            ci = idx[pos]
            c = calls[ci]
            files = c.get("files") or []
            st.caption(f"call {ci} | {c.get('who')} {c.get('mode')} | game time {c.get('t0', 0):.1f}-{c.get('t1', 0):.1f} s | {len(files)} picture(s)")
            cols = st.columns(max(1, len(files)))
            for k, (col, fn) in enumerate(zip(cols, files)):
                try:
                    im = Image.open(io.BytesIO(czf.read(fn))).convert("RGB")
                except KeyError:
                    continue
                last = k == len(files) - 1
                if last and who == "actor":
                    ops = played_ops(c.get("reply"))
                    if ops:
                        from lv.draw_actions import draw_ops
                        im.pic_box = pic_box_of(im.size)
                        draw_ops(im, ops)
                col.image(im, caption=("LAST = NOW, the played command drawn on it" if last and who == "actor" else f"picture {k + 1}"), width=PIC_W)
            st.markdown("**reply**")
            st.code(c.get("reply") or "", language=None)
            with st.expander("prompt text the model got"):
                st.code(c.get("text") or "", language=None)

    with st.expander("What the agent saw (every call: its pictures, the prompt, the reply, and the command drawn on the last picture)", expanded=True):
        p1, p2 = st.columns([1, 3])
        playing = p1.toggle("play", key="call_play")
        secs = p2.select_slider("seconds per call", [0.5, 1, 2, 3, 5], value=2, key="call_secs")
        st.fragment(call_player, run_every=secs if playing else None)(playing)

with st.expander("decision table (one row per decision)", expanded=False):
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
        chunk.insert(0, "frame", [thumb(zf, int(n), step={"tool": tl, "params": pr}) for n, tl, pr in zip(chunk["n"], chunk["tool"], chunk["params"])])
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
