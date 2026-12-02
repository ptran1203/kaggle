# Copied verbatim from a public Kaggle notebook (credit to the authors).
# Off Line controller by Tong Hui Kang (Kaggle 'GGA Public Solver', v6), as used in lightningv08 "0.294 | Qwen3.8-Flash-Next 125B + Background Coach" (https://www.kaggle.com/code/lightningv08/0-294-qwen3-8-flash-next-125b-background-coach)
"""Off Line: stay on the centre line, dodge orange squares, collect blue ones.

The 512x512 canvas sits centred in the viewport at native scale. Every frame (50 ms)
runs 3 game ticks; the player moves 4 px a tick per held arrow, squares fall
speed px a tick with speed = 4 * 1.0001**ticks since the attempt began. Each
decision detects the squares and the player, then plans the next frames by
dynamic programming over a 12 px lattice of player positions, scoring health
lost (squares: 1 a tick, off the line: 0.2 a tick), score lost off the line and
health gained from blue squares.
"""
from __future__ import annotations

import io
from collections import deque

import numpy as np
from PIL import Image

from gga.protocol import Action

W = 512
TICKS = 3                 # game ticks per frame (60 Hz game, 20 fps lockstep)
STEP = 4 * TICKS          # player px per frame per held arrow
LINE_CX = 256.0
GAP = 4                   # frames until a reply takes effect (one grid point)
HORIZON = 24              # planned frames after that
REACH = 16                # lattice half-width in steps
# the controller keeps one axis: the last arrow pressed zeroes the other, so no diagonals
ACTIONS = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]
KEYS = {(-1, 0): ["ArrowLeft"], (1, 0): ["ArrowRight"], (0, -1): ["ArrowUp"], (0, 1): ["ArrowDown"], (0, 0): []}


def components(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Bounding boxes (x0, y0, x1, y1), exclusive ends, of 4-connected blobs."""
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    boxes = []
    for y, x in zip(*np.nonzero(mask)):
        if seen[y, x]:
            continue
        seen[y, x] = True
        q = deque([(y, x)])
        x0 = x1 = x
        y0 = y1 = y
        while q:
            cy, cx = q.popleft()
            x0, x1, y0, y1 = min(x0, cx), max(x1, cx), min(y0, cy), max(y1, cy)
            for ny, nx in ((cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)):
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    q.append((ny, nx))
        boxes.append((x0, y0, x1 + 1, y1 + 1))
    return boxes


class Solver:
    def __init__(self):
        self.start_frame = None      # episode frame the current attempt began
        self.space_frame = -999      # when Space was last sent
        self.plan = {}               # episode frame -> (dx, dy) the running program holds
        self.player = None           # last seen (x, y), canvas coords

    # -- perception ---------------------------------------------------------------
    def perceive(self, obs):
        img = np.asarray(Image.open(io.BytesIO(obs.image)).convert("RGB"), dtype=np.int16)
        ox, oy = (obs.info["width"] - W) // 2, (obs.info["height"] - W) // 2
        c = img[oy:oy + W, ox:ox + W]
        r, g, b = c[..., 0], c[..., 1], c[..., 2]
        col = c[:, 254:259].reshape(-1, 3)
        green = ((col[:, 1] > 170) & (col[:, 0] > 110) & (col[:, 0] < 200) & (col[:, 2] < 110)).mean()
        slate = ((col[:, 2] > 170) & (col[:, 0] < 140) & (col[:, 1] < 120)).mean()
        playing = green + slate > 0.5
        s = c[::2, ::2]
        r2, g2, b2 = s[..., 0], s[..., 1], s[..., 2]
        orange = (r2 > 200) & (g2 > 125) & (g2 < 205) & (b2 < 100)
        blue = (b2 > 190) & (r2 < 110) & (g2 > 100) & (g2 < 190)
        slatep = (b2 > 170) & (r2 > 70) & (r2 < 140) & (g2 > 60) & (g2 < 120)
        black = (r2 < 70) & (g2 < 70) & (b2 < 70)
        obstacles = []
        for x0, y0, x1, y1 in components(orange):
            if (x1 - x0) >= 6 and (y1 - y0) >= 1:      # particles are at most 8 px
                obstacles.append((2 * x0, 2 * y0, 2 * x1, 2 * y1))
        body = blue | slatep | black
        body[:, 126:130] = False                         # the line, which can be slateblue
        body[:32, :100] = False                          # the score text
        boxes = components(body)
        player = None
        big = [bx for bx in boxes if (bx[3] - bx[1]) >= 11]
        # merge the player's halves split by the line columns
        if big:
            merged = []
            for bx in sorted(big):
                if merged and bx[0] - merged[-1][2] <= 6 and bx[1] < merged[-1][3] and bx[3] > merged[-1][1]:
                    m = merged[-1]
                    merged[-1] = (min(m[0], bx[0]), min(m[1], bx[1]), max(m[2], bx[2]), max(m[3], bx[3]))
                else:
                    merged.append(bx)
            cands = [m for m in merged if 12 <= m[2] - m[0] <= 22 and 12 <= m[3] - m[1] <= 22]
            if cands:
                if self.player is not None:
                    px, py = self.player
                    m = min(cands, key=lambda m: abs(m[0] + m[2] - 16 - px) + abs(m[1] + m[3] - 16 - py))
                else:
                    m = max(cands, key=lambda m: m[3])
                cx, cy = (m[0] + m[2]), (m[1] + m[3])          # centre in canvas px (2x)
                player = (cx - 16.0, cy - 16.0)
                inner_rows = (blue | slatep)[m[1]:m[3], m[0]:m[2]].any(axis=1).sum() * 2
                self.health = float(min(32, inner_rows))
        potions = []
        for x0, y0, x1, y1 in components(blue):
            w_, h_ = x1 - x0, y1 - y0
            if 6 <= w_ <= 10 and h_ <= 10 and not (y0 < 30 and x0 < 100):
                bx = (2 * x0, 2 * y0, 2 * x1, 2 * y1)
                if player is None or not (bx[0] >= player[0] - 4 and bx[2] <= player[0] + 36
                                          and bx[1] >= player[1] - 4 and bx[3] <= player[1] + 36):
                    potions.append(bx)
        return playing, player, obstacles, potions

    # -- planning -----------------------------------------------------------------
    def speed_at(self, frame):
        ticks = max(0, frame - (self.start_frame or frame)) * TICKS
        return 4 * 1.0001 ** ticks

    def step(self, obs, tools):
        f = obs.frame if obs.frame is not None else round(obs.elapsed_s * 20)
        playing, player, obstacles, potions = self.perceive(obs)
        if not playing:
            self.start_frame = None
            self.plan = {}
            self.player = None
            if f - self.space_frame >= 8:
                self.space_frame = f
                return Action("press_key", {"key": "Space"})
            return Action("skip", {})
        if self.start_frame is None:
            self.start_frame = max(self.space_frame + GAP, f - 8) if self.space_frame > 0 else f
        if player is None:
            player = self.player if self.player is not None else (240.0, 448.0)
        # the running program moves the player until our reply lands
        px, py = player
        for k in range(f, f + GAP):
            dx, dy = self.plan.get(k, (0, 0))
            px = min(480.0, max(0.0, px + dx * STEP))
            py = min(480.0, max(0.0, py + dy * STEP))
        self.player = player
        health = getattr(self, "health", 32.0)
        moves = self.solve(f + GAP, px, py, obstacles, potions, health)
        self.plan = {f + GAP + i: m for i, m in enumerate(moves)}
        steps, i = [], 0
        while i < len(moves):
            j = i
            while j < len(moves) and moves[j] == moves[i]:
                j += 1
            steps.append({"keys": KEYS[moves[i]], "duration_frames": j - i})
            i = j
        steps.append({"keys": [], "duration_frames": 0})
        return Action("sequence", {"steps": steps})

    def solve(self, f0, px, py, obstacles, potions, health):
        n = 2 * REACH + 1
        offs = (np.arange(n) - REACH) * STEP
        X = np.clip(px + offs[None, :], 0, 480) * np.ones((n, 1))     # [iy, ix]
        Y = np.clip(py + offs[:, None], 0, 480) * np.ones((1, n))
        valid = ((px + offs[None, :] >= -STEP + 1) & (px + offs[None, :] <= 480 + STEP - 1)
                 & (py + offs[:, None] >= -STEP + 1) & (py + offs[:, None] <= 480 + STEP - 1))
        wh = 32.0 / max(health, 3.0)       # health matters more as it runs low
        # frames seen so far: the image is frame f0 - GAP
        costs = []
        fall = 0.0
        speed0 = self.speed_at(f0 - GAP)
        for k in range(GAP):
            fall += speed0 * TICKS
        for t in range(HORIZON):
            sp = self.speed_at(f0 + t)
            fall += sp * TICKS
            cost = np.zeros((n, n))
            pcx, pcy = X + 16, Y + 16
            off = np.abs(pcx - LINE_CX) >= 18.5
            cost += off * (0.2 * TICKS * wh + 1.0)
            for x0, y0, x1, y1 in obstacles:
                hw, hh = (x1 - x0) / 2, max(y1 - y0, 16) / 2
                ocx = (x0 + x1) / 2
                ocy = (y1 - hh) + fall                     # bottom edge is reliable when entering
                hit = (np.abs(pcx - ocx) < 16 + hw + 2) & (np.abs(pcy - ocy) < 16 + hh + 2)
                cost += hit * (1.0 * TICKS * wh * 1.5)
            for x0, y0, x1, y1 in potions:
                ocx, ocy = (x0 + x1) / 2, (y1 - 8) + fall
                got = (np.abs(pcx - ocx) < 24) & (np.abs(pcy - ocy) < 24)
                cost -= got * min(8.0, 32.0 - health) * wh * 0.5 / 3   # spread over ~3 frames of contact
            cost += np.maximum(0, 360 - Y) * 0.01                    # stay low: see what comes
            cost[~valid] = 1e6
            costs.append(cost)
        # backward DP over the lattice; a move shifts the lattice index by (dy, dx)
        V = np.zeros((n, n))
        best = []
        for t in range(HORIZON - 1, -1, -1):
            cands = []
            for dx, dy in ACTIONS:
                sh = np.full((n, n), 1e7)
                ys = slice(max(0, -dy), n - max(0, dy))
                yd = slice(max(0, dy), n - max(0, -dy))
                xs = slice(max(0, -dx), n - max(0, dx))
                xd = slice(max(0, dx), n - max(0, -dx))
                sh[ys, xs] = (costs[t] + V)[yd, xd]
                cands.append(sh + 0.01 * (dx != 0 or dy != 0))
            cands = np.stack(cands)
            best.append(cands.argmin(axis=0))
            V = cands.min(axis=0)
        best.reverse()
        iy = ix = REACH
        moves = []
        for t in range(HORIZON):
            a = ACTIONS[best[t][iy, ix]]
            moves.append(a)
            ix = min(n - 1, max(0, ix + a[0]))
            iy = min(n - 1, max(0, iy + a[1]))
        return moves
