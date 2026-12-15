"""Video of one fixed-policy run (lab/run_lab.py with GGA_LAB_FRAMES=1) with what the policy reported seeing drawn on every frame.

    python lab/policy_video.py lab/out/<game>_<policy> [--start 0] [--n 0] [--fps 5]

Reads frames.zip + steps.js (the game) and seen.jsonl (written by lab/play_policy.py: the boxes the policy put in scene.state['seen'], the keys it pressed, the aim point).
Colours: cyan = player, red = hazards, yellow = targets, white cross = where it aimed the mouse. The bar on top says what the agent did on that tick
(policy keys / start click / wait) and whether the policy reported anything. Writes <run>/policy_view.mp4.
"""
import argparse
import json
import os
import subprocess
import zipfile
from pathlib import Path

import cv2
import numpy as np


def load_steps(run):
    t = (run / "steps.js").read_text(encoding="utf8")
    return json.JSONDecoder().raw_decode(t[t.index("const STEPS=") + len("const STEPS="):])[0]


def box(b, s):
    cx, cy, w, h = b[0] * s, b[1] * s, b[2] * s, b[3] * s
    return int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2)


def item(it):
    try:
        if isinstance(it, dict):
            return float(it.get("cx", it.get("x"))), float(it.get("cy", it.get("y"))), float(it.get("w", 16)), float(it.get("h", 16))
        if len(it) >= 4:
            return float(it[0]), float(it[1]), float(it[2]), float(it[3])
        return float(it[0]), float(it[1]), 16.0, 16.0
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--fps", type=int, default=5)
    a = ap.parse_args()
    run = Path(a.run)
    steps = load_steps(run)
    seen = [json.loads(l) for l in (run / "seen.jsonl").read_text(encoding="utf8").splitlines() if l.strip()] if (run / "seen.jsonl").exists() else []
    st_t = np.array([r["t"] for r in steps])
    by_tick = {}
    for s in seen:                                            # each policy step belongs to the tick whose game time is nearest
        by_tick[int(np.argmin(np.abs(st_t - s["el"])))] = s
    if (run / "frames.zip").exists():
        z = zipfile.ZipFile(run / "frames.zip")
        names = sorted(z.namelist())
        read = z.read
    else:                                                     # a local run keeps its frames as a folder
        names = sorted(p.name for p in (run / "frames").glob("*.jpg"))
        read = lambda nm: (run / "frames" / nm).read_bytes()
    end = len(names) if not a.n else min(len(names), a.start + a.n)
    out = []
    n_seen = n_player = n_pol = 0
    last = None
    for i in range(a.start, end):
        im = cv2.imdecode(np.frombuffer(read(names[i]), np.uint8), cv2.IMREAD_COLOR)
        H, W = im.shape[:2]
        s = by_tick.get(i) or None
        bar = "no policy step (start / wait)"
        if s:
            last = s
            n_pol += 1
            sc = W / s["w"]
            sn = s.get("seen")
            if sn:
                n_seen += 1
                pl = item(sn["player"]) if sn.get("player") else None
                if pl:
                    n_player += 1
                    x0, y0, x1, y1 = box(pl, sc)
                    cv2.rectangle(im, (x0, y0), (x1, y1), (255, 255, 0), 2)
                    cv2.putText(im, "player", (x0, max(10, y0 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1, cv2.LINE_AA)
                for key, col in (("hazards", (0, 0, 255)), ("targets", (0, 255, 255))):
                    for it in list(sn.get(key) or [])[:40]:
                        b = item(it)
                        if b:
                            x0, y0, x1, y1 = box(b, sc)
                            cv2.rectangle(im, (x0, y0), (x1, y1), col, 2)
            if s.get("aim"):
                ax, ay = int(s["aim"][0] * sc), int(s["aim"][1] * sc)
                cv2.drawMarker(im, (ax, ay), (255, 255, 255), cv2.MARKER_CROSS, 14, 1)
            pressed = "+".join(s["keys"] + [b + "-mouse" for b in s["buttons"]]) or "nothing"
            bar = f"policy presses: {pressed}   |   reported: " + ("player " + ("found" if (sn and sn.get('player')) else "NOT found") + f", {len((sn or {}).get('hazards') or [])} hazards, {len((sn or {}).get('targets') or [])} targets" if sn else "nothing (scene.state['seen'] not set)")
        else:
            m = (steps[i].get("meta") or {})
            bar = f"agent: {m.get('mode', '-')} {m.get('cmd', '')}   (no policy step)"
        cv2.rectangle(im, (0, 0), (W, 18), (0, 0, 0), -1)
        cv2.putText(im, f"t={steps[i]['t']:.0f}s  score={steps[i].get('score')}  {bar}"[:110], (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        out.append(im)
    path = run / "policy_view.mp4"
    tmp = str(path) + ".tmp.mp4"
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (out[0].shape[1], out[0].shape[0]))
    for f in out:
        vw.write(f)
    vw.release()
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", str(path)])
    if r.returncode == 0:
        os.remove(tmp)
    else:
        os.replace(tmp, path)
    print(f"{path}: {len(out)} frames, policy steps {n_pol}, steps where the policy reported anything {n_seen}, with a player box {n_player}")


if __name__ == "__main__":
    main()
