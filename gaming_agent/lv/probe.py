"""Key probing: press each key for one tick and find which object's motion CHANGES, from the frames alone.

The game keeps moving by itself (falling items, enemies), so "what moved" is not enough. We track every blob from frame to
frame; an object's own drift is its median displacement over the ticks without a key press; a key's effect on an object
is its displacement in the key's tick minus that drift. The object with the largest response is the one the player
controls. No game knowledge, no model.

Result text for the prompts, e.g.
    Measured controls (...). Controlled object: purple ~24x20 px, last seen at 910,610:
      ArrowRight: moves it 14 px right per 0.2 s
      Space: no visible effect

Use: p = Probe(); each step: keys = p.tick(PIL image) -> hold these for 200 ms; when p.done, p.text().
"""
import numpy as np

from lv import scene as S

KEYS = ["Space", "ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "a", "d", "w", "s"]   # Space first: many games start with it
MAX_JUMP = 70        # px a blob may move between two frames and still be the same object
MIN_EFFECT = 6       # px a key must change the controlled object's motion by to count
DIRS = {"ArrowLeft": (-1, 0), "ArrowRight": (1, 0), "ArrowUp": (0, -1), "ArrowDown": (0, 1),
        "a": (-1, 0), "d": (1, 0), "w": (0, -1), "s": (0, 1)}


def _link(a, b):
    """Greedy nearest-neighbour matching of blobs between two frames -> {index in a: index in b}."""
    pairs = []
    for i, p in enumerate(a):
        for j, q in enumerate(b):
            d = ((p["cx"] - q["cx"]) ** 2 + (p["cy"] - q["cy"]) ** 2) ** 0.5
            ratio = (q["area"] + 1) / (p["area"] + 1)
            if d <= MAX_JUMP and 0.4 <= ratio <= 2.5 and (p["name"] == q["name"] or d <= 25):
                pairs.append((d, i, j))
    used_a, used_b, out = set(), set(), {}
    for d, i, j in sorted(pairs):
        if i not in used_a and j not in used_b:
            used_a.add(i); used_b.add(j); out[i] = j
    return out


class Probe:
    def __init__(self, keys=KEYS):
        self.sched = [None, None]
        for k in keys:
            self.sched += [k, None, None, None] if k == "Space" else [k, None]    # after Space let a game start
        self.i, self.blobs, self.results, self.player, self.done = 0, [], [], None, False

    def tick(self, img):
        """Call with the newest frame; returns the keys to hold for the next 200 ms."""
        self.blobs.append(S.analyze(img, max_blobs=200)["blobs"])
        if self.i >= len(self.sched):
            if not self.done:
                self._solve()
                self.done = True
            return []
        k = self.sched[self.i]
        self.i += 1
        return [k] if k else []

    def _solve(self):
        n = len(self.blobs) - 1                                   # number of ticks measured
        links = [_link(self.blobs[t], self.blobs[t + 1]) for t in range(n)]
        tracks, at = [], {}                                       # tracks: {tick: blob index}, chained from the links
        for t in range(n):
            for i, j in links[t].items():
                tr = at.pop((t, i), None)
                if tr is None:
                    tr = {t: i}
                    tracks.append(tr)
                tr[t + 1] = j
                at[(t + 1, j)] = tr

        def disp(tr, t):
            if t in tr and t + 1 in tr:
                a, b = self.blobs[t][tr[t]], self.blobs[t + 1][tr[t + 1]]
                return np.array([b["cx"] - a["cx"], b["cy"] - a["cy"]], dtype=float)
            return None
        base_ticks = [t for t in range(n) if self.sched[t] is None]
        key_ticks = [t for t in range(n) if self.sched[t] is not None]
        effects = {}                                              # (track, tick) -> displacement minus the object's own drift
        for ti, tr in enumerate(tracks):
            drift = [d for d in (disp(tr, t) for t in base_ticks) if d is not None]
            if len(drift) < 3:
                continue
            med = np.median(np.array(drift), axis=0)
            for t in key_ticks:
                d = disp(tr, t)
                if d is not None:
                    effects[(ti, t)] = d - med
        score = {}      # a controlled object moves WITH the pressed direction; a constant offset cancels out over opposite keys
        for (ti, t), e in effects.items():
            d = DIRS.get(self.sched[t])
            if d is not None:
                proj = float(e[0] * d[0] + e[1] * d[1])
                agree, hits = score.get(ti, (0.0, 0))
                score[ti] = (agree + proj, hits + (proj >= MIN_EFFECT))
        score = {ti: a for ti, (a, h) in score.items() if h >= 2 and a > 0}
        best = max(score, key=score.get) if score else None
        if best is not None:
            tr = tracks[best]
            b = self.blobs[max(tr)][tr[max(tr)]]
            self.player = dict(colour=b["name"], w=int(b["w"]), h=int(b["h"]), cx=int(b["cx"]), cy=int(b["cy"]))
        for t in key_ticks:
            e = effects.get((best, t)) if best is not None else None
            self.results.append(dict(key=self.sched[t], found=e is not None and float(np.abs(e).max()) >= MIN_EFFECT,
                                     dx=int(e[0]) if e is not None else 0, dy=int(e[1]) if e is not None else 0))

    def moved_keys(self):
        return [r for r in self.results if r["found"]]

    def text(self):
        if not self.results:
            return ""
        lines = []
        for r in self.results:
            if r["found"]:
                d = ", ".join(x for x in ((f"{abs(r['dx'])} px {'right' if r['dx'] > 0 else 'left'}" if abs(r["dx"]) >= 2 else ""),
                                          (f"{abs(r['dy'])} px {'down' if r['dy'] > 0 else 'up'}" if abs(r["dy"]) >= 2 else "")) if x)
                lines.append(f"  {r['key']}: moves it {d} per 0.2 s")
            else:
                lines.append(f"  {r['key']}: no visible effect")
        head = "Measured controls (each key held 0.2 s at the start; screenshot pixels)"
        if self.player and self.moved_keys():
            p = self.player
            head += f". Controlled object: {p['colour']} ~{p['w']}x{p['h']} px, last seen at {p['cx']},{p['cy']}"
        return head + ":\n" + "\n".join(lines)
