"""Hand-written policies for the 4 public games, to watch what code on measured objects can do (python play.py --agent agent_hand.py --headed).

Demo only, written for these four games on request: NOT part of the general agent. Every policy works on the screenshot resized to 640x400
(`px`: RGB array) and returns a dict: keys [..], buttons [..], xy (x, y in 1600x1000) or None, ms; plus `info`, one line shown in the console.
"""
import heapq

import numpy as np
from scipy import ndimage

S = 2.5                                  # 640x400 analysis coordinates -> 1600x1000 game coordinates


def out(keys=(), buttons=(), xy=None, ms=200, info=""):
    return {"keys": list(keys), "buttons": list(buttons), "xy": xy, "ms": ms, "info": info}


def comps(mask, min_area=1, dilate=0):
    """Connected blobs of a boolean mask: [(cx, cy, area, x0, y0, x1, y1)]."""
    m = ndimage.binary_dilation(mask, iterations=dilate) if dilate else mask
    lab, _ = ndimage.label(m)
    res = []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        a = int(mask[sl].sum())
        if a >= min_area:
            res.append(((sl[1].start + sl[1].stop) / 2, (sl[0].start + sl[0].stop) / 2, a, sl[1].start, sl[0].start, sl[1].stop, sl[0].stop))
    return res


# ---------------------------------------------------------------------------------------------------- off_line
class OffLine:
    """Stay on the vertical line, dodge orange squares, drift to blue squares that are close. The playfield is the square in the centre."""

    def __init__(self):
        self.t_seen = None

    def field(self, px):
        R, G, B = px[..., 0], px[..., 1], px[..., 2]
        peach = (R > 235) & (G > 200) & (G < 240) & (B > 140) & (B < 200)
        xs = np.nonzero(peach.sum(0) > 100)[0]                         # columns and rows that are mostly floor colour: the playfield square
        ys = np.nonzero(peach.sum(1) > 100)[0]
        if len(xs) < 50 or len(ys) < 50:
            return None
        return xs.min(), ys.min(), xs.max(), ys.max()

    def step(self, px, el, st):
        f = self.field(px)
        if f is None:
            return out(["Space"], ms=100, info="no playfield: press Space")
        x0, y0, x1, y1 = f
        sub = px[y0 + 3:y1 - 2, x0 + 3:x1 - 2].astype(int)
        R, G, B = sub[..., 0], sub[..., 1], sub[..., 2]
        dark = (R + G + B) < 220
        player = [c for c in comps(dark, 14, 1) if c[2] < 400]
        if not player:
            st["lost"] = st.get("lost", 0) + 1
            return out(["Space"] if st["lost"] % 5 == 1 else [], ms=100, info="no player: Space (start or restart)")
        st["lost"] = 0
        px_, py_ = max(player, key=lambda c: c[2])[:2]
        peach = (R > 235) & (G > 200) & (G < 240) & (B > 140) & (B < 200)
        orange = (R > 225) & (G > 120) & (G < 190) & (B < 80)
        blue = (B > 200) & (R < 80) & (G > 100) & (G < 190)
        other = ~peach & ~orange & ~dark
        colfrac = other[int(sub.shape[0] * 0.1):].mean(0)               # the line is a long vertical strip
        lx = float(np.argmax(colfrac)) if colfrac.max() > 0.45 else None
        keys, why = [], []
        if lx is not None:
            err = lx - px_
            if err > 3:
                keys.append("ArrowRight")
            elif err < -3:
                keys.append("ArrowLeft")
            why.append(f"line x={lx:.0f} err={err:+.0f}")
        hazards = [c for c in comps(orange, 8) if c[2] < 250]
        near = [h for h in hazards if abs(h[0] - px_) < 16 and abs(h[1] - py_) < 26]
        if near:                                                         # slide along the line away from the closest orange square
            h = min(near, key=lambda c: abs(c[0] - px_) + abs(c[1] - py_))
            keys = [k for k in keys if k in ("ArrowLeft", "ArrowRight")]
            keys.append("ArrowDown" if h[1] < py_ else "ArrowUp")
            why.append("dodge orange")
        else:
            pickups = [c for c in comps(blue, 6) if c[2] < 200 and abs(c[1] - py_) < 60 and abs(c[0] - px_) < 50]
            if pickups:
                b = min(pickups, key=lambda c: abs(c[0] - px_) + abs(c[1] - py_))
                if abs(b[1] - py_) > 4:
                    keys.append("ArrowDown" if b[1] > py_ else "ArrowUp")
                    why.append("to blue")
        return out(keys, info=f"player ({px_:.0f},{py_:.0f}) " + ", ".join(why))


# ---------------------------------------------------------------------------------------------------- asteroid_capitalist
class Asteroid:
    """Click PLAY; fire continuously at the nearest red ship; stay low, slide under the enemy, steer away from grey/brown rocks."""

    def step(self, px, el, st):
        R, G, B = px[..., 0].astype(int), px[..., 1].astype(int), px[..., 2].astype(int)
        white = (R > 200) & (G > 200) & (B > 200)
        if white[60:200, 80:560].sum() > 700:                          # the title page with the story text
            return out(buttons=["left"], xy=(800, 625), ms=120, info="menu: click PLAY")
        green = (G > 190) & (G - R > 25) & (G - B > 35)
        green[:34] = False                                              # the lives row at the top
        me = [c for c in comps(green, 12, 2)]
        red = (R > 170) & (G < 100) & (B < 100)
        enemies = [c for c in comps(red, 6, 1) if c[1] > 30]
        rock = (abs(R - G) < 28) & (abs(G - B) < 40) & (R > 100) & (R < 200) | ((R > 150) & (R < 200) & (G > 95) & (G < 140) & (B > 60) & (B < 110))
        rocks = [c for c in comps(rock, 60, 1) if c[1] > 34]
        if not me:
            return out(buttons=["left"], xy=(800, 700), ms=200, info="no ship visible: fire")
        mx, my = max(me, key=lambda c: c[2])[:2]
        keys = []
        why = []
        target = min(enemies, key=lambda c: (c[0] - mx) ** 2 + (c[1] - my) ** 2) if enemies else None
        danger = [r for r in rocks if (r[0] - mx) ** 2 + (r[1] - my) ** 2 < 55 ** 2]
        if danger:
            r = min(danger, key=lambda c: (c[0] - mx) ** 2 + (c[1] - my) ** 2)
            dx, dy = mx - r[0], my - r[1]
            keys.append(("ArrowRight" if dx > 0 else "ArrowLeft") if abs(dx) >= abs(dy) else ("ArrowDown" if dy > 0 else "ArrowUp"))
            why.append("away from a rock")
        else:
            if target is not None and abs(target[0] - mx) > 18:
                keys.append("ArrowRight" if target[0] > mx else "ArrowLeft")
                why.append("under the nearest enemy")
            if my < 250:
                keys.append("ArrowDown")
            elif my > 340:
                keys.append("ArrowUp")
        xy = (int(target[0] * S), int(target[1] * S)) if target else (int(mx * S), int(max(30, my - 120) * S))
        return out(keys, ["left"], xy, info=f"ship ({mx:.0f},{my:.0f}) enemies {len(enemies)} rocks {len(rocks)} " + ", ".join(why))


# ---------------------------------------------------------------------------------------------------- cavebots
class CaveBots:
    """Survival score: click PLAY (and OK after a battle), then leave the Core alone. Idle play measured 0.478 in this repo (run 029)."""

    def step(self, px, el, st):
        bottom = px[338:378, :].astype(int).sum(2).mean()
        in_battle = bottom > 60                                         # the HUD bar (Energy / Iron / Stone) is a dark grey strip, the menu is black there
        t = st.get("tick", 0)
        st["tick"] = t + 1
        if not in_battle:
            if t % 6 == 0:
                return out(buttons=["left"], xy=(800, 388), ms=120, info="menu: click PLAY")
            return out(info="waiting for the menu")
        if t % 150 == 0:
            st["ok"] = el
        return out(info="in battle: idle (the Core survives on its own)")


# ---------------------------------------------------------------------------------------------------- blarglike
X0, Y0, TILE, COLS, ROWS = 47.0, 19.0, 18.18, 30, 20
DIRS = {"ArrowUp": (-1, 0), "ArrowDown": (1, 0), "ArrowLeft": (0, -1), "ArrowRight": (0, 1)}


def tiles(px):
    """Tile grid of the dungeon from a 640x400 picture: floor / wall plus where the player, the stairs, batteries and bats are."""
    p = px.astype(int)
    R, G, B = p[..., 0], p[..., 1], p[..., 2]
    floor = (R + G + B < 170) & (B > R)
    orange = (R > 190) & (G > 120) & (G < 180) & (B < 150) & (R - B > 55)
    pink = (R > 190) & (G < 150) & (B > 110) & (R - G > 60)
    me = (R > 150) & (G > 185) & (G > B + 8) & (R > B + 5)                 # pale yellow-white; loose enough to survive the 2.5x downscale blur
    stairs = (B > 215) & (G > 190) & (R > 150) & (B - R > 35)
    kinds = {}
    for r in range(ROWS):
        for c in range(COLS):
            y0, y1, x0, x1 = int(Y0 + r * TILE), int(Y0 + (r + 1) * TILE), int(X0 + c * TILE), int(X0 + (c + 1) * TILE)
            cnt = lambda m: int(m[y0:y1, x0:x1].sum())
            if cnt(me) >= 5:
                kinds[(r, c)] = "me"
            elif cnt(stairs) >= 8:
                kinds[(r, c)] = "stairs"
            elif cnt(pink) >= 8:
                kinds[(r, c)] = "bat"
            elif cnt(orange) >= 3:
                kinds[(r, c)] = "battery"
            elif floor[y0:y1, x0:x1].mean() > 0.5:
                kinds[(r, c)] = "floor"
    return kinds


def route(kinds, start, goal_cells, blocked):
    """Cheapest path (Dijkstra): bats are walls and their neighbours cost extra; `blocked` = {(tile, key)} moves that did not work. Returns the list of keys."""
    bats = {k for k, v in kinds.items() if v == "bat"}
    danger = {(r + dr, c + dc) for r, c in bats for dr, dc in DIRS.values()}
    best, prev, heap = {start: 0}, {}, [(0, start)]
    goals = set(goal_cells)
    while heap:
        d, cur = heapq.heappop(heap)
        if cur in goals:
            path = []
            while cur != start:
                cur, key = prev[cur]
                path.append(key)
            return path[::-1]
        if d > best.get(cur, 1e9):
            continue
        for key, (dr, dc) in DIRS.items():
            nxt = (cur[0] + dr, cur[1] + dc)
            if nxt not in kinds or nxt in bats or (cur, key) in blocked:
                continue
            nd = d + 1 + (6 if nxt in danger else 0)
            if nd < best.get(nxt, 1e9):
                best[nxt] = nd
                prev[nxt] = (cur, key)
                heapq.heappush(heap, (nd, nxt))
    return None


class Blarglike:
    """Read the dungeon as a tile grid, walk the cheapest route to the stairs, picking up a battery that costs at most 4 extra steps."""

    def step(self, px, el, st):
        kinds = tiles(px)
        mine = [k for k, v in kinds.items() if v == "me"]
        if not mine:
            n = st.get("noplayer", 0)
            st["noplayer"] = n + 1
            return out(["Space"] if n % 5 == 0 else [], ms=100, info="no player on screen: Space (title screen)")
        st["noplayer"] = 0
        me = mine[0]
        sig = (frozenset(k for k, v in kinds.items() if v == "floor") | frozenset(k for k, v in kinds.items() if v == "stairs"))
        if st.get("sig") is None or len(sig ^ st["sig"]) > 60:        # a new floor: forget the blocked moves
            st["blocked"], st["sig"] = set(), sig
        blocked = st.setdefault("blocked", set())
        last = st.get("last")                                           # (tile, key, repeats)
        if last and last[0] == me:
            st["same"] = st.get("same", 0) + 1
            if st["same"] >= 3 and last[1]:
                blocked.add((me, last[1]))                              # pressed that key three times and did not move: a wall
                st["same"] = 0
        else:
            st["same"] = 0
        stuck = st.get("stuck", 0) + 1 if last and last[0] == me else 0
        st["stuck"] = stuck
        if stuck >= 30:                                                 # nothing moves for 6 s: the run ended (battery 0) -> restart
            st["stuck"] = 0
            blocked.clear()
            st["last"] = (me, None)
            return out(["r"], ms=100, info="run over?: press R")
        stairs = [k for k, v in kinds.items() if v == "stairs"]
        batteries = [k for k, v in kinds.items() if v == "battery"]
        path_s = route(kinds, me, stairs, blocked) if stairs else None
        plan, goal = path_s, "stairs"
        if path_s is not None:
            for b in batteries:
                to_b = route(kinds, me, [b], blocked)
                from_b = route(kinds, b, stairs, blocked) if to_b is not None else None
                if to_b is not None and from_b is not None and len(to_b) + len(from_b) <= len(path_s) + 4 and len(to_b) < (len(plan) if goal == "battery" else 99):
                    plan, goal = to_b, "battery"
        elif batteries:
            plan, goal = route(kinds, me, batteries, blocked), "battery"
        if not plan:
            key = ["ArrowUp", "ArrowRight", "ArrowDown", "ArrowLeft"][int(el * 2) % 4]
            st["last"] = (me, key)
            return out([key], ms=100, info=f"no route: try {key}")
        st["last"] = (me, plan[0])
        return out([plan[0]], ms=100, info=f"me {me} -> {goal}, {len(plan)} steps, next {plan[0]}")


POLICIES = {"off_line": OffLine, "asteroid_capitalist": Asteroid, "cavebots": CaveBots, "blarglike": Blarglike}
