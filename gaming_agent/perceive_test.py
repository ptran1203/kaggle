"""Stage test for the pipeline idea: can the local VLM WRITE perceive(frame) from a few screenshots?

    python perceive_test.py off_line raw_010 raw_040     (frames from logs/raw/<name>.png; server is started and stopped here)

The model sees the frames plus measured colour stats, and writes `def perceive(a)` (a: HxWx3 uint8 array) returning
{"player": [x,y] or None, "targets": [[x,y],...], "hazards": [[x,y],...]}. We run it on every frame, report crashes, time and
what it found, and save an overlay (logs/raw/perceive_<game>.png) so you can judge it by eye.
"""
import re, sys, time, traceback
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lv.backend import MANAGER  # noqa: E402
from lv.scene import color_name  # noqa: E402

SYSTEM = """You write Python perception code for a real-time game agent. You see screenshots of a game. Write ONE function
    def perceive(a):
that takes the screenshot as a numpy uint8 array of shape (H, W, 3) (RGB) and returns a dict with
    "player": [x, y] centre of the player-controlled object in pixels, or None if it is not visible,
    "targets": list of [x, y] of things the player should reach or collect (may be empty),
    "hazards": list of [x, y] of things the player should avoid (may be empty).
Use only numpy (imported as np) with colour thresholds on exact RGB values taken from the colour table, np.nonzero and simple
grouping (e.g. scipy.ndimage.label is available as ndi). No game knowledge beyond what you see. It must run in under 50 ms.
Reply with the code only, in one ```python block."""


def colour_table(a, n=14):
    q = (a // 16) * 16
    u, c = np.unique(q.reshape(-1, 3), axis=0, return_counts=True)
    rows = []
    for i in np.argsort(-c)[:n]:
        m = (q == u[i]).all(axis=2)
        ys, xs = np.nonzero(m)
        rows.append(f"RGB~{tuple(int(v) for v in u[i])} ({color_name(tuple(int(v) for v in u[i]))}): {int(c[i])} px, x {xs.min()}-{xs.max()}, y {ys.min()}-{ys.max()}")
    return "\n".join(rows)


def ask(images, arrays, game, feedback=""):
    text = (f"Game: {game}. Screenshot size {arrays[0].shape[1]}x{arrays[0].shape[0]}. Colour table of the first screenshot "
            f"(colours quantised to steps of 16; small objects are rare colours further down, use the exact RGB of what you see):\n"
            + colour_table(arrays[0], 24) + "\nWrite perceive(a)." + (("\nYour previous code failed: " + feedback) if feedback else ""))
    out = MANAGER.generate(SYSTEM, [Image.fromarray(a).resize((800, 500)) for a in arrays[:2]], text, "", 900, "plan")
    print("RAW:", out[:300].replace(chr(10), " | "), flush=True)
    m = re.search(r"```(?:python)?\s*\n(.*?)(?:```|$)", out, re.S)
    return (m.group(1) if m else out).strip()


def run(code, a):
    env = {"np": np}
    import scipy.ndimage as ndi
    env["ndi"] = ndi
    exec(code, env)
    t0 = time.time()
    res = env["perceive"](a)
    return res, time.time() - t0


def main():
    game, names = sys.argv[1], sys.argv[2:]
    arrays = [np.asarray(Image.open(f"logs/raw/{n}.png").convert("RGB")) for n in names]
    MANAGER.start()
    try:
        feedback = ""
        for attempt in range(3):
            code = ask([Image.fromarray(x) for x in arrays], arrays, game, feedback)
            print(f"--- attempt {attempt + 1}\n{code}\n", flush=True)
            try:
                outs = [run(code, a) for a in arrays]
            except Exception:
                feedback = traceback.format_exc()[-400:]
                print("ERROR", feedback, flush=True)
                continue
            for n, (res, dt) in zip(names, outs):
                print(n, f"{dt * 1000:.0f} ms", {k: (v if k == "player" else (len(v) if isinstance(v, list) else v)) for k, v in res.items()}, flush=True)
            im = Image.fromarray(arrays[-1]).convert("RGB")
            d = ImageDraw.Draw(im)
            res = outs[-1][0]
            for role, col in (("targets", (0, 255, 0)), ("hazards", (255, 0, 0))):
                for p in res.get(role) or []:
                    d.ellipse([p[0] - 14, p[1] - 14, p[0] + 14, p[1] + 14], outline=col, width=4)
            if res.get("player"):
                p = res["player"]
                d.rectangle([p[0] - 20, p[1] - 20, p[0] + 20, p[1] + 20], outline=(255, 0, 255), width=4)
            im.resize((1000, 625)).save(f"logs/raw/perceive_{game}.png")
            break
    finally:
        MANAGER.stop()


main()
