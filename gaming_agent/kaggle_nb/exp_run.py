"""Experiment driver, loaded from the code dataset so the notebook never changes.

Plays exp_config.json's games x configs with play.py, then prints what the model said (modes, planner notes, last
replies). Edit exp_config.json / this file locally, `python kaggle_nb/make.py upload-code`, then Save & Run All.
"""
import collections, json, os, shutil, subprocess, sys, time
from pathlib import Path


def main(code: Path):
    cfg = json.loads((code / "exp_config.json").read_text())
    version = (code / "VERSION").read_text().strip()
    print("code version:", version, "| config:", json.dumps(cfg), flush=True)
    out_root = Path("/kaggle/working/runs"); out_root.mkdir(exist_ok=True)
    results = []
    for name, extra in cfg["configs"].items():
        for game in cfg["games"]:
            out = out_root / f"{name}__{game}"
            env = dict(os.environ, GGA_PROFILE="kaggle", PYTHONUNBUFFERED="1", **extra)
            t0 = time.time()
            p = subprocess.run([sys.executable, str(code / "play.py"), "--game", game, "--agent", str(code / "agent_lv.py"),
                                "--minutes", str(cfg["minutes"]), "--no-open", "--score-frames", "--out", str(out)],
                               cwd=code, env=env, capture_output=True, text=True, timeout=cfg["minutes"] * 60 + 600)
            out.mkdir(parents=True, exist_ok=True)
            (out / "play.log").write_text(p.stdout[-6000:] + p.stderr[-6000:])
            shutil.rmtree(out / "frames", ignore_errors=True)           # keep result.json, steps.js, score/ frames
            res = json.loads((out / "result.json").read_text()) if (out / "result.json").exists() else {"error": p.stderr[-500:]}
            results.append({**res, "config": name, "game": game, "seconds": round(time.time() - t0)})
            print(name, game, {k: res.get(k) for k in ("raw_best", "score", "error")}, flush=True)
    Path("/kaggle/working/results.json").write_text(json.dumps(dict(version=version, results=results), indent=1))
    report(results, out_root)


def report(results, out_root):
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
        seen = None
        for s in dec:
            notes = (s.get("meta") or {}).get("notes")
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
