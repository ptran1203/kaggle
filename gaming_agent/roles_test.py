"""Step 1 of the hybrid: the model names the ROLES of on-screen colours (player / targets / hazards), we check them against the pixels.

    python roles_test.py off_line raw_020 raw_040        (frames in logs/raw/<name>.png)

The model sees the screenshot and a table of the frame's real colours (RGB, pixel count, where). It answers JSON with the RGB of
the player, of things to collect/reach, and of things to avoid, picked from the table. A colour only counts if it exists in the frame
(within TOL, at least MIN_PX pixels); then the masks give positions with plain numpy, no more model calls.
"""
import json, re, sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lv.backend import MANAGER  # noqa: E402

TOL, MIN_PX = 40, 20
SYSTEM = """You help a game-playing agent understand a screenshot. You get the screenshot, the game brief and a table of the colours really present in the frame.
Answer with ONE JSON object and nothing else:
{"player": [r,g,b] or null, "targets": [[r,g,b], ...], "hazards": [[r,g,b], ...], "path": [r,g,b] or null, "notes": "one short sentence"}
player = the colour of the object you control. targets = colours of things to collect, reach or step on. hazards = colours of things that hurt.
path = the colour of a line or track the brief says to follow, if any. Use exact RGB values from the table (at most 2 shades per role; the biggest ones). Pick small, vivid colours for the player and for items, not the big background colours."""


def table(a, n=14, extra=22):
    """The biggest colours plus the most saturated smaller ones (small objects are what matters and never make a top-by-count list)."""
    q = (a // 8) * 8
    u, c = np.unique(q.reshape(-1, 3), axis=0, return_counts=True)
    sat = (u.max(axis=1) - u.min(axis=1)).astype(float)
    big = list(np.argsort(-c)[:n])
    vivid = [i for i in np.argsort(-(sat * (c >= 15)))[:extra * 3] if i not in big and c[i] >= 15][:extra]
    rows = []
    for i in big + vivid:
        ys, xs = np.nonzero((q == u[i]).all(axis=2))
        rows.append((tuple(int(v) for v in u[i]), int(c[i]), (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))))
    return rows


def mask(a, rgb):
    return np.abs(a.astype(int) - np.array(rgb)).sum(axis=2) < TOL


def ask(game, brief, a):
    rows = table(a)
    text = (f"Game: {game}. Brief: {brief}\nScreenshot {a.shape[1]}x{a.shape[0]}. Colours present (RGB, pixel count, bounding box x0,y0,x1,y1):\n"
            + "\n".join(f"{r} {c} px {b}" for r, c, b in rows) + "\nJSON:")
    out = MANAGER.generate(SYSTEM, [Image.fromarray(a).resize((800, 500))], text, "", 420, "plan")
    m = re.search(r"\{.*\}", out, re.S)
    return json.loads(m.group(0)) if m else {}, out


def check(a, roles):
    """Keep only colours that exist in the frame; returns {role: [(rgb, pixels, (cx, cy))]}."""
    res = {}
    for role in ("player", "targets", "hazards", "path"):
        v = roles.get(role)
        cols = [v] if role in ("player", "path") and v else (v or [])
        found = []
        for rgb in cols:
            try:
                m = mask(a, rgb)
            except Exception:
                continue
            n = int(m.sum())
            if n >= MIN_PX:
                ys, xs = np.nonzero(m)
                found.append((tuple(rgb), n, (int(xs.mean()), int(ys.mean()))))
        res[role] = found
    return res


def main():
    game, names = sys.argv[1], sys.argv[2:]
    games = json.loads((Path(__file__).resolve().parent / "data" / "games.json").read_text())["games"]
    MANAGER.start()
    try:
        for n in names:
            a = np.asarray(Image.open(f"logs/raw/{n}.png").convert("RGB"))
            roles, raw = ask(game, games[game]["description"], a)
            print(f"--- {n}: {raw[:400]!r}", flush=True)
            res = check(a, roles)
            for role, items in res.items():
                print(f"   {role}: {[(r, p) for r, p, _ in items]}", flush=True)
            im = Image.fromarray(a).copy()
            d = ImageDraw.Draw(im)
            for role, col in (("player", (255, 0, 255)), ("targets", (0, 255, 0)), ("hazards", (255, 0, 0)), ("path", (0, 0, 255))):
                for rgb, _, _ in res[role]:
                    ys, xs = np.nonzero(mask(a, rgb))
                    for x, y in list(zip(xs, ys))[::7]:
                        d.point((int(x), int(y)), fill=col)
            im.resize((1000, 625)).save(f"logs/raw/roles_{game}_{n}.png")
    finally:
        MANAGER.stop()


main()
