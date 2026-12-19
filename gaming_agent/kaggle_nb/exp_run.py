"""Experiment driver, loaded from the code dataset so the notebook never changes.

In a competition rerun it only serves the agent (exp_config "submit_agent"). Otherwise plays exp_config.json's games x configs with play.py, then prints what the model said (modes, planner notes, last
replies). Edit exp_config.json / this file locally, `python kaggle_nb/make.py upload-code`, then Save & Run All.
"""
import collections, glob, json, os, shutil, subprocess, sys, time
from pathlib import Path


def find_pool():
    """The test-game dataset (kaggle_nb/make_pool.py), when it is attached to the notebook: its folder, else ''."""
    for pat in ("/kaggle/input/gga-game-pool", "/kaggle/input/datasets/*/gga-game-pool"):
        for hit in glob.glob(pat):
            if os.path.exists(os.path.join(hit, "games.json")):
                return hit
    return ""


def serve(code: Path, agent_file: str):
    """Submission rerun: expose the agent to the competition gateway (what the old submission notebook did)."""
    import importlib
    os.environ["GGA_PROFILE"] = "kaggle"
    sys.path.insert(0, str(code))
    import __main__
    __main__.Agent = importlib.import_module(agent_file[:-3]).Agent          # agent.py below does `from __main__ import Agent`
    Path("/kaggle/working/agent.py").write_text("from __main__ import Agent" + chr(10), encoding="utf-8")
    from kaggle_evaluation.gga.gga_inference_server import GGAInferenceServer
    GGAInferenceServer().run()


def start_flash_planner(code: Path, memfrac=0.62):
    """Qwen3.8-Flash-Next on SGLang as the COACH's server only (the actor stays on the llama-server): lv/kserver.start_flashnext with a smaller GPU memory share
    (mem-fraction-static, default 0.94 = the whole card) so the Inkling llama-server fits next to it. Started FIRST. Returns the URL for GGA_PLANNER_URL."""
    from lv import kserver
    return kserver.start_flashnext(memfrac)


FULL_MINUTES = 10         # game time per game in the competition


def submit_name(cfg):
    """The config the competition rerun serves: cfg["submit"] if named, else the config of this saved run (the only one, or the first), so
    what was run is what is submitted and no GGA_* setting is lost. Names that do not exist fall back the same way."""
    names = list(cfg.get("configs") or {})
    if cfg.get("submit") in names:
        return cfg["submit"]
    if cfg.get("submit"):
        print("submit config", repr(cfg["submit"]), "is not among", names, flush=True)
    if names and len(names) > 1:
        print("several configs in this run and none named in submit=: the rerun serves", repr(names[0]), flush=True)
    return names[0] if names else None


def game_minutes(cfg, rerun):
    """Minutes per game, never above the competition's 10. The rerun (env KAGGLE_IS_COMPETITION_RERUN) uses exactly 10 whatever minutes= says (the harness sets the game time
    there); in our own runs minutes= wins, however long the game list is (a 13-game pool run can be short)."""
    if rerun:
        return FULL_MINUTES
    return min(cfg["minutes"], FULL_MINUTES)


def main(code: Path, show=False, frames=False, **override):
    """override replaces exp_config.json keys, e.g. main(code, games=["off_line"], minutes=2, configs={"general": {}}).
    show=True adds the live picture, the reply table and the replay player to the notebook (heavy: lags the page);
    by default the notebook prints text only. frames=True also saves every frame (frames.zip) and viewer.html (about 1 GB for 4 games;
    turn it on for quick experiments you want to look at in viewer_app.py); steps.js and the logs are always saved."""
    cfg = {**json.loads((code / "exp_config.json").read_text()), **override}
    Path("/kaggle/working/agent.py").write_text("from __main__ import Agent" + chr(10), encoding="utf-8")   # present in every saved version
    rerun = "KAGGLE_IS_COMPETITION_RERUN" in os.environ
    cfg["minutes"] = game_minutes(cfg, rerun)
    submit = submit_name(cfg)
    sub = dict(cfg["configs"].get(submit, {}))              # the rerun plays THAT config (its env vars, agent, planner): submit="<name>", else this run's config
    if rerun:
        agent = sub.pop("_agent", cfg.get("submit_agent", "agent_lv.py"))
        model = sub.pop("_model", "inkling")                    # the rerun serves the submitted config's model (default Inkling)
        planner = sub.pop("_planner", None)
        if planner == "flashnext":                            # Flash-Next first (it claims its GPU share at start), then the actor's llama-server next to it
            sub["GGA_PLANNER_URL"], sub["GGA_PLANNER_MODEL"] = start_flash_planner(code), "flashnext"
            planner = None
        if model == "flashnext":
            sub["GGA_BACKEND"] = "flashnext"
            from lv import kserver
            kserver.start_flashnext()
        elif sub.get("GGA_CONCURRENT", "1") == "1":                  # 2 slots so the actor plays while a plan is written
            from lv import kserver
            kserver.start_server(ctx=int(sub.get("GGA_CTX") or (16384 if sub.get("GGA_COACH_THINK", "0.7") else 8192)), model=model, parallel=2)   # actor and coach
        if planner:
            from lv import kserver
            sub["GGA_PLANNER_URL"] = kserver.start_planner(planner)
        os.environ.update({k: str(v) for k, v in sub.items()})
        print("submission serves", agent, "config", repr(submit), "with", sub, "| game time", cfg["minutes"], "min per game (set by the harness)", flush=True)
        return serve(code, agent)
    version = (code / "VERSION").read_text().strip()
    print("code version:", version, "| config:", json.dumps(cfg), flush=True)
    if not cfg["games"]:                                      # quick save for a submission: play nothing, just write the placeholder
        print("games=[]: no games played; this version only makes the submission (rerun config:", submit, sub, ")", flush=True)
        return serve(code, cfg.get("submit_agent", "agent_lv.py"))
    out_root = Path("/kaggle/working/runs"); out_root.mkdir(exist_ok=True)
    results = []
    stop_all = False
    for name, extra in cfg["configs"].items():
        extra = dict(extra)
        agent = extra.pop("_agent", cfg.get("submit_agent", "agent_lv.py"))        # which agent file plays this config (the rest are env vars)
        model = extra.pop("_model", "inkling")             # which llama-server model serves this config (lv/kserver.py MODELS)
        planner = extra.pop("_planner", None)              # optional second llama-server that only writes the coach's plans (thinking on)
        if str(code) not in sys.path:
            sys.path.insert(0, str(code))
        if planner == "flashnext":                         # Flash-Next as the coach only: started first, smaller GPU share, actor stays on the llama-server below
            extra["GGA_PLANNER_URL"], extra["GGA_PLANNER_MODEL"] = start_flash_planner(code), "flashnext"
            planner = None
        if model == "none":                                # baseline agents (agent_idle.py, agent_random.py): no model server, no GPU
            pass
        elif model == "flashnext":                         # Qwen3.8-Flash-Next on SGLang: started here (lv/kserver.start_flashnext runs flashnext_server.py) unless it already answers
            extra["GGA_BACKEND"] = "flashnext"
            from lv import kserver
            kserver.start_flashnext()
        else:
            from lv import kserver
            judge = any(extra.get(k) == "1" for k in ("GGA_JUDGE", "GGA_INSIGHTS", "GGA_SCRATCHPAD", "GGA_WATCHDOG"))            # GGA_JUDGE: a third request in flight (the background referee), so a third slot and 1.5x the context (the context is shared by the slots)
            ctx = int(extra.get("GGA_CTX") or (16384 if extra.get("GGA_COACH_THINK", "0.7") else 8192))
            kserver.start_server(ctx=ctx * 3 // 2 if judge else ctx, model=model, parallel=(3 if judge else 2) if extra.get("GGA_CONCURRENT", "1") == "1" else 1)   # no-op when that model (and slot count) already runs, else restarts it
        if planner:
            from lv import kserver
            extra["GGA_PLANNER_URL"] = kserver.start_planner(planner)
        for game in cfg["games"]:
            out = out_root / f"{name}__{game}"
            env = dict(os.environ, GGA_PROFILE="kaggle", PYTHONUNBUFFERED="1", GGA_LOGDIR=str(out), **{k: str(v) for k, v in extra.items()})
            if find_pool():
                env["GGA_POOL"] = find_pool()                  # games of the test pool (ids like pool_2048) are played from that dataset
            t0 = time.time()
            proc = subprocess.Popen([sys.executable, str(code / "play.py"), "--game", game, "--agent", str(code / agent),
                                     "--minutes", str(cfg["minutes"]), "--no-open", "--score-frames", "--out", str(out)]
                                    + ([] if frames else ["--no-frames"]),
                                    cwd=code, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            live(proc, out, f"{name} / {game}", cfg["minutes"] * 60 + 600, show)
            so, se = proc.communicate()
            p = type("P", (), {"stdout": so or "", "stderr": se or ""})
            out.mkdir(parents=True, exist_ok=True)
            (out / "play.log").write_text(p.stdout[-6000:] + p.stderr[-6000:])
            # frames/ and viewer.html stay: open viewer.html from the Output tab to replay the run
            res = json.loads((out / "result.json").read_text()) if (out / "result.json").exists() else {"error": p.stderr[-500:]}
            results.append({**res, "config": name, "game": game, "seconds": round(time.time() - t0),
                            "setup": {"env": {k: v for k, v in extra.items() if k.startswith("GGA_") and k != "GGA_PLANNER_URL"}, "model": model, "planner": planner}})   # fetch_run.py logs this to experiments.csv
            print(name, game, {k: res.get(k) for k in ("raw_best", "score", "error")}, flush=True)
            if proc.returncode == 3:                          # play.py: a model reply was slower than GGA_MAX_REPLY_S
                print("STOP: model too slow, the remaining games are not run:", res.get("error"), flush=True)
                stop_all = True
                break
        if stop_all:
            break
    Path("/kaggle/working/results.json").write_text(json.dumps(dict(version=version, results=results), indent=1))
    summary(results)
    report(results, out_root, show)
    pack(results, out_root)
    speed_table(results, out_root)
    serve(code, cfg.get("submit_agent", "agent_lv.py"))      # off a rerun this only writes the placeholder submission.parquet that makes this version submittable


def pack(results, out_root):
    """Zip frames/ and score/ per run: the Kaggle CLI downloads only the first 500 output files, so thousands of
    JPEGs would push steps.js / result.json out of reach."""
    for r in results:
        out = out_root / f"{r['config']}__{r['game']}"
        (out / "viewer.html").unlink(missing_ok=True)          # base64 copy of every frame: huge, and viewer_app.py reads frames.zip instead
        for sub in ("frames", "score"):
            if (out / sub).is_dir():
                shutil.make_archive(str(out / sub), "zip", out / sub)
                shutil.rmtree(out / sub)


def summary(results):
    """Per-game table and the mean of the scores Kaggle could read (off_line only: the other games need OCR, see rescore.py)."""
    print("=" * 100)
    for cfgname in dict.fromkeys(r["config"] for r in results):
        rows = [r for r in results if r["config"] == cfgname]
        for r in rows:
            print(f"{cfgname:10s} {r['game']:22s} raw_best={r.get('raw_best')}  score={r.get('score')}  ({r.get('seconds')}s)")
        vals = [r["score"] for r in rows if r.get("score") is not None and r.get("raw_best") is not None]
        print(f"{cfgname}: mean over {len(vals)} of {len(rows)} games scored on Kaggle = {sum(vals) / len(vals) if vals else None}")
    games = list(dict.fromkeys(r["game"] for r in results))
    cfgs = list(dict.fromkeys(r["config"] for r in results))
    if len(cfgs) > 1:                                              # side by side: same games, same time, same machine
        print("\nCOMPARISON (normalised score per game)")
        print(f"{'game':22s}" + "".join(f"{c:>14s}" for c in cfgs))
        for g in games:
            cells = []
            for c in cfgs:
                v = next((r.get("score") for r in results if r["config"] == c and r["game"] == g), None)
                cells.append(f"{v:14.3f}" if isinstance(v, (int, float)) else f"{'-':>14s}")
            print(f"{g:22s}" + "".join(cells))
        def got(c, g):
            return next((r.get("score") for r in results if r["config"] == c and r["game"] == g), None)
        common = [g for g in games if all(isinstance(got(c, g), (int, float)) for c in cfgs)]   # same games for every config
        means = [f"{sum(got(c, g) for g in common) / len(common):14.3f}" if common else f"{'-':>14s}" for c in cfgs]
        print(f"{'MEAN (' + str(len(common)) + ' common games)':22s}" + "".join(means))
    print("Scores are read on Kaggle by OCR (asteroid money, blarglike status line, cavebots HUD); `python rescore.py <dir>` re-checks them locally.")


def live_stats(out):
    """', 215 decisions (2.4/s; code 180, act 35), best score 190, last 120' from the live.json that play.py rewrites every second ('' until it exists)."""
    try:
        d = json.loads((Path(out) / "live.json").read_text())
        n, t = int(d["decisions"]), max(float(d["t"]), 1e-6)
        modes = ", ".join(f"{k} {v}" for k, v in sorted(d.get("modes", {}).items(), key=lambda kv: -kv[1]))
        best, last = d.get("best"), d.get("last")
        return (f", {n} decisions ({n / t:.1f}/s" + (f"; {modes}" if modes else "") + ")" + (f", best score {best:g}" if isinstance(best, (int, float)) else "")
                + (f", last {last:g}" if isinstance(last, (int, float)) else ""))          # last = the newest reading: it falls to 0 when the agent died and the game restarted
    except (OSError, ValueError, KeyError, TypeError):
        return ""


CONTROLLER_TAGS = ("[controller]", "[write]", "[match]", "[policy", "[new policy", "[wake]", "[restart]")      # the controller's own lines in code_policies.log


def live_controller(out):
    """The newest controller status line and the newest line about writing / matching / errors, from code_policies.log in the run folder; says so when there is no log (the controller did not run)."""
    try:
        lines = [l.strip() for l in (Path(out) / "code_policies.log").read_text(encoding="utf8", errors="replace").splitlines() if l.startswith(CONTROLLER_TAGS)]
    except OSError:
        return ["  controller: no code_policies.log yet (the controller code has not logged anything)"]
    if not lines:
        return ["  controller: log is empty"]
    status = next((l for l in reversed(lines) if l.startswith("[controller] status")), None)
    other = next((l for l in reversed(lines) if not l.startswith("[controller] status")), None)
    return ["  " + l[:260] for l in (status, other) if l]


def live(proc, out, title, timeout_s, show=False):
    """Without show: one text line every 30 s. With show: refresh one picture about once a second (the newest frame)."""
    if not show:
        t0 = time.time()
        while proc.poll() is None and time.time() - t0 < timeout_s:
            time.sleep(1.0)
            if int(time.time() - t0) % 30 == 0:
                n = len(list((out / "frames").glob("*.jpg"))) if (out / "frames").exists() else 0
                print(f"{title}: {time.time() - t0:5.0f}s" + (f", {n} frames" if (out / "frames").exists() else "") + live_stats(out), flush=True)
                for l in live_controller(out):
                    print(l, flush=True)
                time.sleep(1.0)
        if proc.poll() is None:
            proc.kill()
        return
    try:
        import io
        from IPython.display import Image as IPImage, display
        from PIL import Image
    except ImportError:
        proc_wait(proc, timeout_s); return
    handle, t0 = display(IPImage(data=b""), display_id=True), time.time()
    while proc.poll() is None and time.time() - t0 < timeout_s:
        time.sleep(1.0)
        frames = sorted((out / "frames").glob("*.jpg")) if (out / "frames").exists() else []
        if frames:
            try:
                im = Image.open(frames[-1]).convert("RGB"); im.thumbnail((640, 400))
                buf = io.BytesIO(); im.save(buf, "JPEG", quality=70)
                handle.update(IPImage(data=buf.getvalue()))
            except Exception:
                pass
        print(f"{title}: {time.time() - t0:5.0f}s, {len(frames)} frames{live_stats(out)}", end=chr(13), flush=True)
    print()
    if proc.poll() is None:
        proc.kill()


def proc_wait(proc, timeout_s):
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()


def report(results, out_root, show=False):
    """What the model said: mode counts, the planner's notes, and its latest replies, per run."""
    for r in results:
        out = out_root / f"{r['config']}__{r['game']}"
        print("=" * 100); print(r["config"], r["game"], "raw_best", r.get("raw_best"), "score", r.get("score"))
        log = out / "play.log"
        if log.exists():
            errs = [l for l in log.read_text().splitlines() if "error" in l.lower() or "Traceback" in l]
            print("errors in play.log:", errs[:8] if errs else "none")
        sj = out / "steps.js"
        if not sj.exists():
            continue
        txt = sj.read_text()
        steps = json.loads(txt[txt.index("const STEPS=") + 12:].rstrip().rstrip(";"))
        dec = [s for s in steps if s.get("tool")]
        print(len(steps), "frames,", len(dec), "decisions; modes:",
              dict(collections.Counter((s.get("meta") or {}).get("mode") for s in dec)))
        arms = collections.Counter((s.get("meta") or {}).get("arm") for s in dec if (s.get("meta") or {}).get("arm"))
        if arms:
            print("decisions per arm:", dict(arms))
        seen = None
        for s in dec:
            notes = (s.get("meta") or {}).get("notes")
            if (s.get("meta") or {}).get("mode") == "code":          # code policies are printed from code_policies.log below
                continue
            if notes and notes != seen:
                seen = notes
                print(f"--- notes at t={s['t']}s"); print(notes)
        print("--- the model's replies, each shown once when it appears (t | mode of the step | reply | command played)")
        shown, last = [], None
        for s in dec:
            m = s.get("meta") or {}
            if m.get("reply") and m["reply"] != last:
                last = m["reply"]
                shown.append(f"{s['t']:7.1f}s | {m.get('mode')} | {m['reply']} | {m.get('cmd')}")
        print(f"{len(shown)} distinct replies; the last 25:")
        print(chr(10).join(shown[-25:]))
        pl = out / "code_policies.log"
        if pl.exists():                                               # code-policy agent: what the model wrote, and how each attempt went
            txt = pl.read_text(errors="replace")
            print("--- policies the model wrote (and survival time per attempt):"); print(txt[:9000] + ("..." if len(txt) > 9000 else ""))
        if show:
            show_html(out, dec)
            show_player(out, steps)


def show_html(out, dec):
    """Inline table in the notebook: each distinct model reply with the game frame at that moment."""
    import base64, html, io
    try:
        from IPython.display import HTML, display
        from PIL import Image
    except ImportError:
        return
    rows, last = [], None
    for s in dec:
        m = s.get("meta") or {}
        if not m.get("reply") or m["reply"] == last:
            continue
        last = m["reply"]
        img = ""
        f = out / "frames" / f"{s['n']:05d}.jpg"
        if f.exists():
            im = Image.open(f).convert("RGB"); im.thumbnail((280, 175))
            buf = io.BytesIO(); im.save(buf, "JPEG", quality=70)
            img = f'<img src="data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}">'
        rows.append(f"<tr><td style='white-space:nowrap'>{s['t']:.1f}s<br>{html.escape(str(m.get('mode')))}</td><td>{img}</td>"
                    f"<td style='white-space:pre-wrap;text-align:left'>{html.escape(m['reply'])}<br><b>played:</b> {html.escape(str(m.get('cmd')))}</td></tr>")
    display(HTML("<table style='border-collapse:collapse;font:13px sans-serif'><tr><th>t / mode</th><th>screen</th><th>model reply</th></tr>"
                 + "".join(rows[-25:]) + "</table>"))


def show_player(out, steps, every=2, width=480):
    """Replay inside the notebook: the run's frames (every `every`-th) with play/pause, a slider and the model's text."""
    import base64, html, io, json as _json
    try:
        from IPython.display import HTML, display
        from PIL import Image
    except ImportError:
        return
    frames, info, meta, last_n = [], [], {}, -1
    for st in steps:
        if st.get("meta"):
            meta = st["meta"]
        if st["n"] % every:
            continue
        f = out / "frames" / f"{st['n']:05d}.jpg"
        if not f.exists():
            continue
        im = Image.open(f).convert("RGB"); im.thumbnail((width, width * 5 // 8))
        buf = io.BytesIO(); im.save(buf, "JPEG", quality=45)
        frames.append("data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode())
        info.append({"t": st["t"], "mode": meta.get("mode"), "cmd": str(meta.get("cmd"))[:160],
                     "reply": str(meta.get("reply"))[:400], "score": st.get("score")})
    if not frames:
        return
    page = """<div style="font:13px sans-serif;max-width:%dpx">
<img id="pimg" style="width:100%%;background:#000"><br>
<button id="pbtn">pause</button> <input id="pbar" type="range" min="0" max="%d" value="0" style="width:60%%">
<select id="pspd"><option value="100">1x</option><option value="50">2x</option><option value="25">4x</option></select>
<div id="pinfo" style="white-space:pre-wrap;margin-top:6px"></div></div>
<script>
(function(){const F=%s, I=%s; let i=0, on=true, tm=null;
const img=document.getElementById('pimg'), bar=document.getElementById('pbar'), btn=document.getElementById('pbtn'),
      inf=document.getElementById('pinfo'), spd=document.getElementById('pspd');
function show(k){i=k; img.src=F[k]; bar.value=k; const d=I[k];
 inf.textContent='t='+d.t+'s  mode='+d.mode+'  score='+d.score+String.fromCharCode(10)+'played: '+d.cmd+String.fromCharCode(10)+'model: '+d.reply;}
function loop(){clearTimeout(tm); if(on){show((i+1)%%F.length);} tm=setTimeout(loop, +spd.value);}
btn.onclick=()=>{on=!on; btn.textContent=on?'pause':'play'}; bar.oninput=()=>{on=false; btn.textContent='play'; show(+bar.value)};
show(0); loop();})();
</script>""" % (width + 40, len(frames) - 1, _json.dumps(frames), _json.dumps(info))
    (out / "player.html").write_text(page)
    display(HTML(page))


def speed_table(results, out_root):
    """Two tables at the end of the notebook: raw vs normalised score per run, and how long each kind of model call took
    (plan, act, SEE line, policy writing, UI-TARS) plus the time from observation to action per decision."""
    import statistics
    import pandas as pd

    def pct(v, q):
        v = sorted(v)
        return v[min(len(v) - 1, int(q * len(v)))] if v else None

    score_rows, speed_rows = [], []
    for r in results:
        out = out_root / f"{r['config']}__{r['game']}"
        score_rows.append({"config": r["config"], "game": r["game"], "raw_best": round(r["raw_best"], 1) if isinstance(r.get("raw_best"), (int, float)) else None,
                           "normalised": round(r["score"], 3) if isinstance(r.get("score"), (int, float)) else None})
        steps, lat = [], []
        try:
            text = (out / "steps.js").read_text(errors="replace")
            steps = json.loads(text[text.index("const STEPS=") + 12:text.rindex("]") + 1])
            lat = [s["lat"] for s in steps if "lat" in s]
        except Exception:
            pass
        row = {"config": r["config"], "game": r["game"], "decisions": sum(1 for s in steps if s.get("tool")),
               "per_min": round(sum(1 for s in steps if s.get("tool")) / max(r.get("seconds", 300) / 60, 1e-9), 1)}
        try:
            timings = json.loads((out / "timings.json").read_text())
        except Exception:
            timings = {}
        names = {"line": "act", "see": "act+SEE", "plan": "plan", "policy": "policy", "observe": "observe", "uitars": "uitars"}
        for key, label in names.items():
            v = timings.get(key, [])
            if v:
                row[f"{label} n"] = len(v)
                row[f"{label} mean s"] = round(statistics.mean(v), 2)
                row[f"{label} p90 s"] = round(pct(v, 0.9), 2)
        if lat:
            row["obs->action mean s"] = round(statistics.mean(lat), 2)
            row["obs->action p90 s"] = round(pct(lat, 0.9), 2)
        speed_rows.append(row)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print("\n" + "=" * 100 + "\nSCORES: raw (game units: off_line points, asteroid money, blarglike score, cavebots seconds survived) vs normalised 0-1")
    print(pd.DataFrame(score_rows).to_string(index=False))
    print("\nSPEED: decisions per minute, and seconds per model call (n, mean, p90) by kind; obs->action = time from a screenshot to the action that answers it")
    print(pd.DataFrame(speed_rows).fillna("").to_string(index=False))
