"""Play one written policy in the real game on this PC (CPU only, no model, no llama-server) and print the score.

    python lab/run_lab.py --game asteroid_capitalist --policy path/to/policy.py [--minutes 3] [--view 640|1600] [--start click:799,616|key:Space] [--out DIR]

`--view 640` shows the policy the same shrunk, JPEG-compressed frames it was written on (recorded frames.zip are 640x400); `--view 1600` is the live size.
`--start` is what presses PLAY / restarts after a death (the evaluation harness has no menus handler here; the live agent has the general agent for that).
Baselines: pass lab/baselines/idle.py (presses nothing) to know what doing nothing scores.
Prints: raw_best, score (0..1), attempts (survival seconds), policy errors, hand-offs. Output folder (default lab/out/<game>_<policy>) keeps play.log and fixed.log.
"""
import argparse, json, os, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
START = {"off_line": "key:Space", "asteroid_capitalist": "click:799,616"}      # only for the 4 public practice games; pass --start for any other


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", required=True)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--minutes", type=float, default=3)
    ap.add_argument("--view", type=int, default=640)
    ap.add_argument("--start", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    pol = Path(a.policy).resolve()
    out = Path(a.out) if a.out else HERE / "out" / f"{a.game}_{pol.stem}"
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, GGA_POLICY_FILE=str(pol), GGA_VIEW_W=str(a.view), GGA_START=a.start or START.get(a.game, "key:Space"), GGA_LOGDIR=str(out), GGA_SEEN_LOG="1", PYTHONIOENCODING="utf8")
    r = subprocess.run([sys.executable, "play.py", "--game", a.game, "--agent", str(HERE / "play_policy.py"), "--minutes", str(a.minutes), "--out", str(out), "--no-open"] + (["--no-frames"] if not os.environ.get("GGA_LAB_FRAMES") else []),
                       cwd=str(ROOT), env=env, capture_output=True, text=True)
    res = json.loads((out / "result.json").read_text()) if (out / "result.json").exists() else {}
    lines = (out / "fixed.log").read_text().splitlines() if (out / "fixed.log").exists() else []
    att = [l.split("survived ")[1].split(" s")[0] for l in lines if "survived" in l]
    print(f"{a.game} {pol.name}: raw_best={res.get('raw_best')} score={res.get('score')} attempts(s)={att[:12]} rc={r.returncode}")
    last = [l for l in lines if "survived" in l]
    if last:
        print("  " + last[-1][:160])
    print("  NOTE: a hand-off presses nothing here (the live agent would let the general agent play); a score with many hand-offs understates the policy")
    for l in lines:
        if "error" in l or "handoff #" in l:
            print("  ", l[:160])
    if r.returncode:
        print(r.stderr[-600:])


if __name__ == "__main__":
    main()
