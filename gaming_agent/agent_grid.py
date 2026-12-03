"""Hybrid prototype #2: blarglike as a grid. Perception by colour into a tile map, then a generic rule (walk to the nearest
target of a named class with BFS) acts on it every tick, with no model call. Roles are hand-set here; in the full idea the VLM names them.

    python play.py --game blarglike --agent agent_grid.py --minutes 2 --no-frames
"""
import io, sys
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gga.protocol import Action  # noqa: E402

COLS, ROWS = 30, 20
S = 1000 / 704                       # the 1024x704 canvas is scaled to the 1000 px height
TILE, OX, OY = 32 * S, (1600 - 1024 * S) / 2 + 32 * S, 32 * S
KEYS = {(0, -1): "ArrowUp", (0, 1): "ArrowDown", (-1, 0): "ArrowLeft", (1, 0): "ArrowRight"}


def classes(a):
    """Per-tile fraction of pixels in each role colour -> dict of (ROWS, COLS) arrays."""
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    masks = {"player": (r > 200) & (g > 200) & (b < 120),
             "battery": (r > 200) & (g > 90) & (g < 160) & (b < 80),
             "flower": (r > 200) & (g < 130) & (b > 90) & (b < 170),
             "stairs": (r > 190) & (g > 200) & (b > 210),
             "wall": (r > 60) & (r < 125) & (b > 140)}
    out = {}
    for name, m in masks.items():
        t = np.zeros((ROWS, COLS))
        for row in range(ROWS):
            y0, y1 = int(OY + row * TILE), int(OY + (row + 1) * TILE)
            for col in range(COLS):
                x0, x1 = int(OX + col * TILE), int(OX + (col + 1) * TILE)
                t[row, col] = m[y0:y1, x0:x1].mean()
        out[name] = t
    return out


def bfs(wall, start, goals):
    """First step (dx, dy) of the shortest path from start to any goal tile, and its length."""
    seen, q = {start: None}, deque([start])
    while q:
        cur = q.popleft()
        if cur in goals and cur != start:
            while seen[cur] is not None and seen[cur][0] != start:
                cur = seen[cur][0]
            return seen[cur][1] if seen[cur] else None
        for d in KEYS:
            n = (cur[0] + d[0], cur[1] + d[1])
            if 0 <= n[0] < COLS and 0 <= n[1] < ROWS and n not in seen and not wall[n[1], n[0]]:
                seen[n] = (cur, d)
                q.append(n)
    return None


class Agent:
    def __init__(self):
        self.prev, self.still, self.n, self.r = None, 0, 0, 0

    def step(self, obs, tools):
        a = np.asarray(Image.open(io.BytesIO(obs.image)).convert("RGB"), dtype=np.int16)
        small = a[::10, ::10]
        self.still = self.still + 1 if self.prev is not None and np.abs(small - self.prev).mean() < 0.2 else 0
        self.prev = small
        self.n += 1
        if self.still >= 6:                                  # nothing moves: run over (press R) or waiting for any key
            self.still, self.r = 0, self.r + 1
            return self._act(("r", "R", "ArrowRight")[self.r % 3], "restart")
        c = classes(a)
        p = np.argwhere(c["player"] > 0.02)
        if len(p) == 0:
            return self._act("ArrowRight", "no player")
        py, px = p.mean(axis=0).round().astype(int)
        wall = c["wall"] > 0.3
        wall[py, px] = False
        for name in ("flower", "battery", "stairs"):         # nearest flower first, then batteries, then the exit
            goals = {(int(x), int(y)) for y, x in np.argwhere(c[name] > 0.03) if not wall[y, x]}
            step = bfs(wall, (int(px), int(py)), goals) if goals else None
            if step:
                return self._act(KEYS[step], f"to {name} {len(goals)}")
        return self._act(list(KEYS.values())[self.n % 4], "explore")

    def _act(self, key, cmd):
        act = Action("sequence", {"steps": [{"keys": [key], "duration_ms": 60}, {"keys": [], "duration_ms": 0}]})
        act.meta = {"mode": "grid", "cmd": f"{cmd} {key}", "notes": "", "reply": "", "frozen": 0}
        return act
