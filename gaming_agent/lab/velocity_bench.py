"""Velocity benchmark with ground truth: paste objects that move at known speeds onto real frames, run a scene analyzer, compare.

    python lab/velocity_bench.py --frames <folder with jpg frames of any game> [--scene 1|2 (default 2, what the live agent uses)] [--dt 0.2] [--n 30]

The background is the real frame sequence (so the analyzer sees real clutter); the pasted objects are a slow ship (40 px), a medium
bullet (10 px) and a fast bullet (12 px; objects under about 8 px vanish at the analyzer's half-resolution), a static marker, each with a colour that also occurs in the game. Reported per object kind:
how often a blob is found at the true position, and how often its velocity is within 25% (or 40 px/s) of the truth.
Pure CPU, no model, no game running: this is the number to improve before a policy is written on top of the velocities.
"""
import argparse, glob, importlib, math, sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

OBJECTS = [  # name, size px, start (x, y), velocity px/s at 1600x1000, colour
    ("ship", 40, (200, 800), (160, 0), (240, 240, 60)),
    ("bullet_mid", 10, (800, 900), (0, -500), (255, 80, 80)),
    ("bullet_fast", 12, (1200, 950), (0, -1100), (80, 255, 255)),
    ("static", 24, (1400, 150), (0, 0), (255, 0, 255)),
]


def run(frames, scene, dt, n):
    S = importlib.import_module("lv.scene2" if scene == 2 else "lv.scene")
    stats = {o[0]: {"seen": 0, "vel_ok": 0, "total": 0, "err": []} for o in OBJECTS}
    prev = None
    for i, f in enumerate(frames[:n]):
        img = Image.open(f).convert("RGB").resize((1600, 1000), Image.BILINEAR)
        a = np.asarray(img).copy()
        truth = []
        for name, size, (x0, y0), (vx, vy), col in OBJECTS:
            x, y = x0 + vx * dt * i, y0 + vy * dt * i
            if 20 <= x < 1580 and 20 <= y < 980:
                a[int(y - size / 2):int(y + size / 2), int(x - size / 2):int(x + size / 2)] = col
                truth.append((name, x, y, vx, vy, size))
        sc = S.analyze(Image.fromarray(a), prev, dt if prev else None)
        prev = sc
        if i == 0:
            continue
        for name, x, y, vx, vy, size in truth:
            st = stats[name]
            st["total"] += 1
            near = [b for b in sc["blobs"] if abs(b["cx"] - x) <= max(12, size) and abs(b["cy"] - y) <= max(12, size)]
            if not near:
                continue
            b = min(near, key=lambda b: math.hypot(b["cx"] - x, b["cy"] - y))
            st["seen"] += 1
            err = math.hypot(b["vx"] - vx, b["vy"] - vy)
            st["err"].append(err)
            st["vel_ok"] += err <= max(40, 0.25 * math.hypot(vx, vy))
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--scene", type=int, default=2)
    ap.add_argument("--dt", type=float, default=0.2)
    ap.add_argument("--n", type=int, default=30)
    a = ap.parse_args()
    fr = sorted(glob.glob(str(Path(a.frames) / "*.jpg")))
    st = run(fr, a.scene, a.dt, a.n)
    print(f"scene v{a.scene}, {min(a.n, len(fr))} frames at dt={a.dt}")
    for k, v in st.items():
        med = float(np.median(v["err"])) if v["err"] else float("nan")
        print(f"  {k:12s} found {v['seen']:3d}/{v['total']:3d}  velocity right {v['vel_ok']:3d}/{v['total']:3d}  median error {med:6.0f} px/s")
