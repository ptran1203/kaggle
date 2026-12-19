"""Streamlit page: the controller's code-writing history and which policy played which part of the game.

    streamlit run viewer_app.py        (from gaming_agent/), then open the page "Code writing" in the left menu

Reads one run folder: steps.js, frames.zip, policies/*.py, policies/policy_writes.jsonl (written by agent_code.py; older runs lack it and show the policy files only).
Tab 1: the score over game time, coloured by who played (which policy / the general agent) and when each policy was written; pick a stretch to see its code and frames.
Tab 2: every write: what the model saw, the prompt, the spec (marks + plan), each reply and why it failed, and how the policy played once applied.
"""
import json
import zipfile
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
st.set_page_config(page_title="Policy writing history", layout="wide")


def find_runs():
    out = []
    for base in (ROOT / "runs", ROOT / "lab" / "out"):
        if base.is_dir():
            out += [p.parent for p in base.glob("**/steps.js") if len(p.relative_to(base).parts) <= 4]
    return sorted(set(out), key=lambda p: p.stat().st_mtime, reverse=True)


def split_policy_file(text):
    """'# header' + code + trailing '# result' lines -> (header, code, results)."""
    lines = text.splitlines()
    header = lines[0][2:] if lines and lines[0].startswith("# ") else ""
    body = lines[1:] if header else lines
    tail = []
    while body and body[-1].startswith("# "):
        tail.insert(0, body.pop()[2:])
    return header, "\n".join(body).strip(), tail


@st.cache_data(show_spinner=False)
def load_run(path):
    run = Path(path)
    txt = (run / "steps.js").read_text(encoding="utf8")
    i = txt.index("const STEPS=") + len("const STEPS=")
    steps, _ = json.JSONDecoder().raw_decode(txt[i:])
    pol = {}
    pdir = run / "policies"
    for f in sorted(pdir.glob("*.py")) if pdir.is_dir() else []:
        header, code, tail = split_policy_file(f.read_text(encoding="utf8"))
        pol[f.name] = dict(header=header, code=code, tail=tail, rejected=f.name.startswith("rejected"))
    by_code = {v["code"]: k for k, v in pol.items() if not v["rejected"]}
    by_prefix = [(v["code"][:300], k) for k, v in pol.items() if not v["rejected"]]
    rows, label = [], "before the first move"
    score = None
    for s in steps:
        m = s.get("meta") or {}
        if m.get("mode") == "code":
            name = m.get("policy") or next((k for pre, k in by_prefix if pre and (m.get("notes") or "").strip().startswith(pre[:200])), None)
            label = name or "policy (file unknown)"
        elif m.get("mode") == "restart":
            label = "restart presses"
        elif m.get("mode") == "idle":
            label = "idle"
        elif m.get("mode"):
            label = "general agent"
        if s.get("score") is not None:
            score = s["score"]
        rows.append(dict(n=s["n"], t=s["t"], score=score, label=label, cmd=m.get("cmd") or "", mode=m.get("mode")))
    df = pd.DataFrame(rows)
    seg = []
    if len(df):
        grp = (df.label != df.label.shift()).cumsum()
        for _, g in df.groupby(grp):
            sc = g.score.dropna()
            seg.append(dict(label=g.label.iloc[0], start=g.t.iloc[0], end=g.t.iloc[-1], steps=len(g), n0=int(g.n.iloc[0]), n1=int(g.n.iloc[-1]),
                            score0=float(sc.iloc[0]) if len(sc) else None, score1=float(sc.iloc[-1]) if len(sc) else None,
                            idle=float((g.cmd.isin(["none", ""])).mean())))
    writes = []
    wf = next((f for f in (run / "policy_writes.jsonl", pdir / "policy_writes.jsonl") if f.is_file()), None)
    if wf:
        writes = [json.loads(l) for l in wf.read_text(encoding="utf8").splitlines() if l.strip()]
    sf = next((f for f in (run / "screens.jsonl", pdir / "screens.jsonl") if f.is_file()), None)
    screens = [json.loads(l) for l in sf.read_text(encoding="utf8").splitlines() if l.strip()] if sf else []
    for w in writes:
        ok = [t for t in w["tries"] if t.get("problem") is None]
        w["policy"] = by_code.get(split_policy_file("# x\n" + ok[-1]["reply"])[1]) if ok else None
    return dict(df=df, seg=pd.DataFrame(seg), pol=pol, writes=writes, screens=screens)


def frame(run, n):
    if not (Path(run) / "frames.zip").is_file():
        return None
    with zipfile.ZipFile(Path(run) / "frames.zip") as z:
        name = f"{int(n):05d}.jpg"
        return Image.open(z.open(name)).copy() if name in z.namelist() else None


def draw_marks(img, f, screen_w):
    img = img.convert("RGB")
    d = ImageDraw.Draw(img)
    k = img.width / float(screen_w or img.width)
    for kind, colour in (("hazards", "red"), ("targets", "yellow"), ("player", "cyan")):
        boxes = [f.get("player")] if kind == "player" else f.get(kind, [])
        for b in boxes:
            if b:
                cx, cy, w, h = [v * k for v in b]
                d.rectangle([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], outline=colour, width=2)
    return img


def stats_line(row):
    gain = (row.score1 - row.score0) if row.score0 is not None and row.score1 is not None else None
    return (f"{row.label}: game time {row.start:.0f}-{row.end:.0f} s ({row.end - row.start:.0f} s, {row.steps} steps), "
            f"pressed nothing in {100 * row.idle:.0f}% of steps, score {row.score0} -> {row.score1}" + (f" (+{gain:g})" if gain is not None else ""))


runs = find_runs()
if not runs:
    st.error("no run folder with steps.js under runs/ or lab/out/")
    st.stop()
choice = st.sidebar.selectbox("Run", runs, format_func=lambda p: str(p.relative_to(ROOT)))
custom = st.sidebar.text_input("or a folder path")
run = Path(custom) if custom else choice
data = load_run(str(run))
df, seg, pol, writes, screens = data["df"], data["seg"], data["pol"], data["writes"], data["screens"]
st.sidebar.write(f"{len(df)} steps, {len(pol)} policy files, {len(writes)} recorded writes, {len(screens)} screen notes")
if not writes:
    st.sidebar.warning("no policy_writes.jsonl: this run was recorded before that log existed. Prompts and replies are not available, only the policy files.")

tab1, tab2, tab3 = st.tabs(["Gameplay: which policy played", "Code writing history", "Screens (menu, death, restart)"])

with tab1:
    labels = list(dict.fromkeys(seg.label)) if len(seg) else []
    bands = alt.Chart(seg).mark_rect(opacity=0.35).encode(x=alt.X("start:Q", title="game time (s)"), x2="end:Q", color=alt.Color("label:N", scale=alt.Scale(domain=labels)),
                                                          tooltip=["label", "start", "end", "steps", "idle"]).properties(height=260)
    line = alt.Chart(df[df.score.notna()]).mark_line(color="black").encode(x="t:Q", y=alt.Y("score:Q", scale=alt.Scale(zero=False)))
    layers = [bands.encode(y=alt.value(0), y2=alt.value(260)), line]
    if writes:
        marks = pd.DataFrame([dict(t=(w["el"] or 0) + (w["t1"] - w["t0"]), text=f"write #{w['id']} {w['outcome']}") for w in writes])
        layers.append(alt.Chart(marks).mark_rule(color="red", strokeDash=[4, 3]).encode(x="t:Q", tooltip=["text"]))
    st.altair_chart(alt.layer(*layers).resolve_scale(color="independent"), width="stretch")
    st.caption("Black line: score. Coloured bands: who played. Red dashed lines: a new policy finished being written (write start + how long it took).")
    st.dataframe(seg.assign(seconds=lambda d: (d.end - d.start).round(1)).drop(columns=["n0", "n1"]), width="stretch", hide_index=True)
    if len(seg):
        i = st.selectbox("Look at a stretch", range(len(seg)), format_func=lambda i: f"{i}: {seg.label[i]}  {seg.start[i]:.0f}-{seg.end[i]:.0f} s")
        row = seg.iloc[i]
        st.write(stats_line(row))
        ns = [int(row.n0 + (row.n1 - row.n0) * k / 5) for k in range(6)]
        cols = st.columns(6)
        for c, n in zip(cols, ns):
            im = frame(run, n)
            if im is not None:
                c.image(im, caption=f"step {n} ({df.t[df.n == n].iloc[0]:.0f} s)", width="stretch")
        if row.label in pol:
            st.code(pol[row.label]["code"], language="python")
            st.caption(pol[row.label]["header"] + " | " + " | ".join(pol[row.label]["tail"]))

with tab2:
    if not writes:
        st.info("Only the policy files exist for this run (no prompts or replies were logged).")
        for name, p in pol.items():
            with st.expander(f"{name}: {p['header'][:140]}"):
                st.code(p["code"], language="python")
                st.caption(" | ".join(p["tail"]))
        for f in sorted((run / "policies").glob("review_*.jpg"))[:12]:
            st.image(str(f), caption=f.name)
    else:
        w = writes[st.selectbox("Write", range(len(writes)), format_func=lambda i: f"#{writes[i]['id']}  game time {writes[i]['el'] or 0:.0f} s  {writes[i].get('kind')}  -> {writes[i]['outcome']}  ({len(writes[i]['tries'])} tries, {writes[i]['t1'] - writes[i]['t0']:.0f} s)")]
        st.subheader(f"Write #{w['id']}: {w['outcome']} after {len(w['tries'])} tries, {w['t1'] - w['t0']:.0f} s" + (f" (spec and plan: {w['spec_secs']} s)" if w.get("spec_secs") else ""))
        if w.get("restart"):
            st.info(f"The writer was also shown a {w['restart']['kind']} screen seen at {w['restart']['t']:.0f} s: {w['restart']['note']}")
            if w["restart"].get("image") and (run / "policies" / w["restart"]["image"]).is_file():
                st.image(str(run / "policies" / w["restart"]["image"]), width=420)
        st.markdown("### 1. What the agent saw")
        c1, c2 = st.columns([1, 1])
        if w.get("image"):
            c1.image(str(run / "policies" / w["image"]), caption="the screen sent with the prompt")
        c2.write("\n\n".join(w["seen"]) or "(no observation)")
        sp = w.get("spec")
        st.markdown("### 2. Test cases and plan (thought out before the code)")
        if sp:
            cols = st.columns(len(sp["images"]))
            for k, (c, name) in enumerate(zip(cols, sp["images"])):
                if name:
                    said = next((l for t in reversed(w["tries"]) for l in (t.get("report") or "").splitlines() if l.startswith(f"picture {k + 1} ")), "")      # what the code decided on this picture
                    c.image(str(run / "policies" / name), caption=f"picture {k + 1}, shown to the writer and used to test the code. Code said: {said or '(not tested)'}")
            with st.expander("what the model answered for each frame"):
                for k, r in enumerate(sp.get("raws") or []):
                    st.text(f"frame {k + 1}:\n{r}")
            with st.expander("plan prompt"):
                st.text(sp.get("plan_prompt") or "")
            st.text(sp["plan"] or "(no plan)")
            for k, pr in enumerate(w.get("probes") or [], 1):
                with st.expander(f"probe round {k}" + (" (answered with the facts)" if not pr.get("code") else "")):
                    if pr.get("code"):
                        st.code(pr["code"], language="python")
                        st.text("it printed:\n" + str(pr.get("output")))
                    else:
                        st.text(pr.get("reply") or "")
        else:
            st.write("no spec for this write (older review path, spec off, or too few frames could be marked)")
        st.markdown("### 3. Prompt, reply, verdict, per try")
        sysf = run / "policies" / "write_system.txt"
        if sysf.is_file():
            with st.expander("system prompt (same for every try)"):
                st.text(sysf.read_text(encoding="utf8"))
        for k, t in enumerate(w["tries"], 1):
            icon = "OK" if t["problem"] is None else "FAILED"
            with st.expander(f"try {k}: {icon} ({t['secs']} s)" + ("" if t["problem"] is None else f": {t['problem'][:160]}"), expanded=(k == len(w["tries"]))):
                st.caption("prompt")
                st.text(t["prompt"])
                st.caption("output (the policy code)")
                st.code(t["reply"], language="python")
                if t["problem"]:
                    st.error(t["problem"])
        st.markdown("### 4. After it was applied")
        if w["policy"]:
            st.write(f"saved as **{w['policy']}**: " + " | ".join(pol[w["policy"]]["tail"]))
            mine = seg[seg.label == w["policy"]]
            if len(mine):
                for _, r in mine.iterrows():
                    st.write(stats_line(r))
            else:
                st.write("this policy never played (a candidate replaced before use, or the run ended)")
        else:
            st.write("no policy was installed from this write")

with tab3:
    if not screens:
        st.info("No screens.jsonl in this run: the screen ledger (GGA_SCREENS, a background call that sorts the screen into playing / menu / death / settings / dialog) was not on.")
    else:
        kinds = sorted({r["kind"] for r in screens})
        pick = st.multiselect("Kinds", kinds, default=[k for k in kinds if k != "playing"] or kinds)
        rows = [r for r in screens if r["kind"] in pick]
        st.dataframe(pd.DataFrame([dict(id=r["id"], t=r["t"], kind=r["kind"], note=r["note"], button=r.get("button")) for r in rows]), width="stretch", hide_index=True)
        cols = st.columns(4)
        for k, r in enumerate(rows[:48]):
            if r.get("image") and (run / "policies" / r["image"]).is_file():
                cols[k % 4].image(str(run / "policies" / r["image"]), caption=f"{r['t']:.0f} s  {r['kind']}: {r['note'][:60]}")
