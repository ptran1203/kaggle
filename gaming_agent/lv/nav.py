"""Harness scaffolds that work on the picture itself, with no model and no game knowledge:

  find_blobs   objects that stand out by colour (a colour that fills only a small share of the picture), as boxes in the 0-999 units
  draw_marks   small numbers on those objects, so the actor can answer `mark 7` instead of reading coordinates
  snap         move a click that lands a little beside an object onto the object's centre
  PlayerTracker  finds the object that moves when a movement key is pressed, and remembers where each key bumped or moved it
  GridNav      for turn-based grid games: tile grid from the player's step, walkable tiles by colour, breadth-first path to a mark

Everything is off unless its GGA_* flag is set (lv/actor.py, lv/core.py). scipy is used when present; without it the blobs list is empty and the features do nothing."""
import numpy as np
from PIL import Image, ImageDraw

try:
    from scipy import ndimage as _ndi
except Exception:                                   # no scipy: no blobs, so no marks, snaps or navigation
    _ndi = None

MIN_AREA = 0.00015          # smallest blob, as a share of the picture area (after growing it by 2 px)
MAX_AREA = 0.08             # largest blob
DOMINANT = 0.08             # a hue band that holds this share of the coloured pixels is the scene (floor, walls), not an object
DIR = {'ArrowLeft': (-1, 0), 'ArrowRight': (1, 0), 'ArrowUp': (0, -1), 'ArrowDown': (0, 1)}


def find_blobs(img, max_blobs=14, side=720):
    """[{'id', 'x', 'y' (centre, 0-999), 'x0', 'y0', 'x1', 'y1' (box, 0-999), 'px' (pixel box), 'colour' (mean RGB), 'area', 'cls' (colour class)}], most conspicuous first,
    numbered 1.. in reading order (top to bottom, left to right) so the numbers are stable between frames. Empty without scipy."""
    if _ndi is None:
        return []
    im = img.convert('RGB')
    k = min(1.0, side / max(im.size))
    if k < 1.0:
        im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.BILINEAR)
    a = np.asarray(im)
    h, w = a.shape[:2]
    hsv = np.asarray(im.convert('HSV')).astype(np.float32)
    hue, sat, val = hsv[..., 0] * 360 / 255, hsv[..., 1] / 255, hsv[..., 2] / 255
    coloured = (sat > 0.3) & (val > 0.5)
    band = (hue // 15).astype(np.int32) % 24
    count = np.bincount(band[coloured], minlength=24)
    scene = (count / max(1, count.sum())) >= DOMINANT            # the hues that fill the picture are its floor and walls: objects are what is NOT in those hues
    fg = coloured & ~scene[band]
    bright = val > 0.88
    if bright.mean() < 0.03:                                     # near-white things (a stairs icon, a cursor) when little of the picture is that bright
        fg |= bright
    mask = _ndi.binary_dilation(fg, iterations=2)
    lab, n = _ndi.label(mask)
    out = []
    for i, sl in enumerate(_ndi.find_objects(lab), 1):
        if sl is None:
            continue
        reg = lab[sl] == i
        area = int(reg.sum())
        bh, bw = reg.shape
        if area < MIN_AREA * h * w or area > MAX_AREA * h * w or max(bh, bw) > 0.35 * max(h, w):
            continue                                            # too small (noise), too big (a wall) or too stretched
        px = (sl[1].start, sl[0].start, sl[1].stop, sl[0].stop)
        col = a[sl][reg & fg[sl]].reshape(-1, 3).mean(axis=0) if (reg & fg[sl]).any() else a[sl][reg].reshape(-1, 3).mean(axis=0)
        out.append(dict(x=round((px[0] + px[2]) / 2 * 999 / w), y=round((px[1] + px[3]) / 2 * 999 / h), x0=round(px[0] * 999 / w), y0=round(px[1] * 999 / h),
                        x1=round(px[2] * 999 / w), y1=round(px[3] * 999 / h), px=px, colour=tuple(int(c) for c in col), area=area, score=float(area),
                        cls=tuple(int(c) // 64 for c in col)))
    out.sort(key=lambda b: -b['score'])
    out = sorted(out[:max_blobs], key=lambda b: (b['y'] // 60, b['x']))
    for i, b in enumerate(out, 1):
        b['id'] = i
    return out


def draw_marks(gridded, blobs):
    """A copy of the gridded picture with a small number tag beside every blob (the picture sits at gridded.pic_box inside its margin)."""
    out = gridded.copy()
    d = ImageDraw.Draw(out)
    m, _, w, h = getattr(gridded, 'pic_box', (0, 0, gridded.width, gridded.height))
    fs = max(10, min(w, h) // 40)
    from lv.core import _font
    font = _font(fs)
    for b in blobs:
        x, y = m + round(b['x'] * (w - 1) / 999), m + round(b['y'] * (h - 1) / 999)
        text = str(b['id'])
        tw = int(len(text) * fs * 0.62) + 4
        tx, ty = min(max(m, x - tw // 2), m + w - tw), max(m, y - fs - (b['y1'] - b['y0']) * h // 1998 - 3)
        d.rectangle([tx, ty, tx + tw, ty + fs + 2], fill=(200, 0, 90))
        d.text((tx + 2, ty), text, fill=(255, 255, 255), font=font)
    return out


def snap(xy, blobs, radius=40):
    """The centre of the nearest blob when the point is within `radius` units of it (or inside it), else the point itself. Returns (xy, blob or None)."""
    best, bd = None, radius + 1
    for b in blobs:
        dx = 0 if b['x0'] <= xy[0] <= b['x1'] else min(abs(xy[0] - b['x0']), abs(xy[0] - b['x1']))
        dy = 0 if b['y0'] <= xy[1] <= b['y1'] else min(abs(xy[1] - b['y0']), abs(xy[1] - b['y1']))
        d = (dx * dx + dy * dy) ** 0.5
        if d < bd:
            best, bd = b, d
    return ((best['x'], best['y']), best) if best is not None and bd <= radius else (tuple(xy), None)


FLAGS = None


def flags():
    """(marks, snap, track, nav) from GGA_MARKS, GGA_SNAP, GGA_TRACK, GGA_NAV (read when first needed, so tests can set them)."""
    import os
    return tuple(os.environ.get(k, '0') == '1' for k in ('GGA_MARKS', 'GGA_SNAP', 'GGA_TRACK', 'GGA_NAV'))


class StableIds:
    """Keeps a blob's number from one picture to the next: each new blob takes the number of the nearest earlier blob of a similar colour (within 40 units); the rest take free numbers (1-99)."""

    def __init__(self):
        self.prev = []

    def assign(self, blobs):
        pairs = []
        for b in blobs:
            for p in self.prev:
                d = ((b['x'] - p['x']) ** 2 + (b['y'] - p['y']) ** 2) ** 0.5
                c = sum(abs(int(u) - int(v)) for u, v in zip(b['colour'], p['colour']))
                if d <= 40 and c <= 90:
                    pairs.append((d + c / 3.0, id(b), id(p), b, p))
        pairs.sort(key=lambda t: t[0])
        taken_b, taken_p, used = set(), set(), set()
        for _, ib, ip, b, p in pairs:
            if ib in taken_b or ip in taken_p:
                continue
            taken_b.add(ib), taken_p.add(ip)
            b['id'] = p['id']
            used.add(p['id'])
        free = (i for i in range(1, 100) if i not in used)
        for b in blobs:
            if id(b) not in taken_b:
                b['id'] = next(free)
        self.prev = [dict(x=b['x'], y=b['y'], colour=b['colour'], id=b['id']) for b in blobs]
        return blobs


def colour_name(rgb):
    """A plain word for an RGB colour (red, orange, yellow, green, cyan, blue, purple, pink, white, grey, black)."""
    import colorsys
    r, g, b = (float(x) / 255 for x in rgb)
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    if v < 0.25:
        return 'black'
    if s < 0.18:
        return 'white' if v > 0.75 else 'grey'
    h *= 360
    for top, name in ((15, 'red'), (45, 'orange'), (80, 'yellow'), (165, 'green'), (200, 'cyan'), (255, 'blue'), (290, 'purple'), (345, 'pink')):
        if h < top:
            return name
    return 'red'


def markonly():
    """GGA_MARKONLY=1 (with GGA_MARKS): clicks only by number while the picture has numbered objects."""
    import os
    return os.environ.get('GGA_MARKONLY', '0') == '1' and flags()[0]


def _gray(img, side=720):
    im = img.convert('RGB')
    k = min(1.0, side / max(im.size))
    if k < 1.0:
        im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.BILINEAR)
    return np.asarray(im).astype(np.float32)


def _shift(prev, cur, box, radius):
    """Where the patch `box` (x0, y0, x1, y1 pixels) of `prev` went in `cur`: (dx, dy, improvement), the best sum-of-squares match within `radius` pixels and how much better it is than staying put (0..1)."""
    x0, y0, x1, y1 = box
    x0, y0, x1, y1 = max(0, x0 - 2), max(0, y0 - 2), min(prev.shape[1], x1 + 2), min(prev.shape[0], y1 + 2)
    patch = prev[y0:y1, x0:x1]
    ph, pw = patch.shape[:2]
    wx0, wy0, wx1, wy1 = max(0, x0 - radius), max(0, y0 - radius), min(cur.shape[1], x1 + radius), min(cur.shape[0], y1 + radius)
    win = cur[wy0:wy1, wx0:wx1]
    if win.shape[0] < ph or win.shape[1] < pw:
        return 0, 0, 0.0
    view = np.lib.stride_tricks.sliding_window_view(win, (ph, pw, 3))[:, :, 0]
    ssd = ((view - patch[None, None]) ** 2).sum(axis=(2, 3, 4))
    j, i = np.unravel_index(np.argmin(ssd), ssd.shape)
    stay = ssd[y0 - wy0, x0 - wx0] if 0 <= y0 - wy0 < ssd.shape[0] and 0 <= x0 - wx0 < ssd.shape[1] else ssd.max()
    return int(wx0 + i - x0), int(wy0 + j - y0), float(1.0 - ssd[j, i] / stay) if stay > 0 else 0.0


class PlayerTracker:
    """Finds, from what the screen does, the object that moves when a movement key is tapped, and remembers per place and key whether it moved or bumped.
    update() is called once per picture with the key tapped since the previous one (or None). No game knowledge: the player is the colour class whose objects shift
    in the key's direction again and again."""

    def __init__(self):
        self.prev_img, self.prev_blobs = None, []
        self.votes, self.steps = {}, []                          # colour class -> votes; pixel lengths of the steps seen
        self.player_cls, self.pos = None, None                   # the player's colour class, and its centre in pixels in the last picture
        self.cells = {}                                          # (cell, key) -> [moved, bumped]
        self.origin = None                                       # pixel centre of the player when first seen: the tile grid hangs on it
        self.last_key, self.cell = None, None
        self.pend = None                                         # the last tap whose effect is not known yet
        self.odd = {}                                            # class -> times it moved some other way than the key pointed (things that move on their own)
        self.canon = {}                                          # colour class -> mean colour: classes whose colours are close are one object kind (the bins of one sprite flicker between frames)

    @property
    def tile(self):
        """Pixels per step (the commonest step length seen, 2 px bins), or None before 2 steps were seen."""
        if len(self.steps) < 2:
            return None
        bins = {}
        for s in self.steps:
            bins[round(s / 2)] = bins.get(round(s / 2), 0) + 1
        return max(bins, key=bins.get) * 2

    def cell_of(self, pos):
        t = self.tile or 24
        o = self.origin or pos
        return (round((pos[0] - o[0]) / t), round((pos[1] - o[1]) / t))

    def _canon(self, b):
        c = b['colour']
        for k, v in self.canon.items():
            if sum(abs(float(x) - float(y)) for x, y in zip(c, v)) <= 60:
                return k
        self.canon[b['cls']] = c
        return b['cls']

    def identified(self):
        """(x, y in 0-999 units, mean colour) of the player once it is clear which object moves with the arrow keys (several moves, well ahead of any other kind), else None."""
        if self.player_cls is None or self.pos is None or self.canon.get(self.player_cls) is None:
            return None
        v = self.votes.get(self.player_cls, 0)
        rest = max([n for k, n in self.votes.items() if k != self.player_cls and self.odd.get(k, 0) <= 0.35 * n] or [0])
        if v < 5 or v < 1.5 * rest or self.odd.get(self.player_cls, 0) > 0.15 * v:
            return None
        return self.pos, self.canon[self.player_cls]

    def _judge(self, cur, blobs):
        """Look for the pending tap's effect on this picture: 'moved' (the player's class shifted the way the key points), 'bumped' (twice looked, nothing), else None."""
        pd = self.pend
        if pd['img'].shape != cur.shape:
            self.pend = None
            return None
        ux, uy = DIR[pd['key']]
        hit = False
        for b in pd['blobs']:
            dx, dy, gain = _shift(pd['img'], cur, b['pbox'], 40)
            dist = (dx * dx + dy * dy) ** 0.5
            if pd['n'] == 0 and gain >= 0.35 and dist >= 5 and (dx * ux + dy * uy) / dist < 0.8:      # (later looks may hold the next tap's move)
                k = self._canon(b)
                self.odd[k] = self.odd.get(k, 0) + 1
            if gain >= 0.35 and dist >= 5 and (dx * ux + dy * uy) / dist >= 0.8:
                k = self._canon(b)
                self.votes[k] = self.votes.get(k, 0) + 1
                if k == self.player_cls or self.player_cls is None:
                    self.steps.append(dist)
                if k == self.player_cls and pd['pos'] is not None and abs(b['pc'][0] - pd['pos'][0]) < 20 and abs(b['pc'][1] - pd['pos'][1]) < 20:
                    hit = True
        ok = {k: v for k, v in self.votes.items() if v >= 2 and self.odd.get(k, 0) <= 0.35 * v}       # the player only ever moves the way the key points
        best = max(ok, key=ok.get) if ok else None
        self.player_cls = best                                    # re-decided every time: an early guess is dropped once the object also moves on its own
        pd['n'] += 1
        out = 'moved' if hit else 'bumped' if pd['n'] >= 2 and self.player_cls is not None and pd['pos'] is not None else None
        if out and pd['cell'] is not None:
            self.cells.setdefault((pd['cell'], pd['key']), [0, 0])[0 if out == 'moved' else 1] += 1
        if out or pd['n'] >= 3:
            self.pend = None
        return out

    def update(self, img, blobs, key):
        cur = _gray(img)
        h, w = cur.shape[:2]
        sx, sy = w / 999.0, h / 999.0
        for b in blobs:                                          # the blobs are in 0-999 units: keep pixel boxes of this (reduced) picture
            b['pbox'] = (int(b['x0'] * sx), int(b['y0'] * sy), int(b['x1'] * sx), int(b['y1'] * sy))
            b['pc'] = (b['x'] * sx, b['y'] * sy)
        outcome = self._judge(cur, blobs) if self.pend else None
        if key in DIR and self.prev_img is not None:
            self.pend = {'key': key, 'img': self.prev_img, 'blobs': self.prev_blobs, 'pos': self.pos, 'cell': self.cell, 'n': 0}
            outcome = self._judge(cur, blobs) or outcome                     # the effect may already be on this picture
        if self.player_cls is not None:
            mine = [b for b in blobs if self._canon(b) == self.player_cls]
            if mine:
                ref = self.pos or mine[0]['pc']
                near = min(mine, key=lambda b: (b['pc'][0] - ref[0]) ** 2 + (b['pc'][1] - ref[1]) ** 2)
                self.pos = near['pc']
                if self.origin is None:
                    self.origin = self.pos
        self.cell = self.cell_of(self.pos) if self.pos else None
        self.last_key = key
        self.prev_img, self.prev_blobs = cur, blobs
        return outcome

    def blocked(self, key):
        """True when, from the player's present place, this key bumped at least twice and never moved."""
        rec = self.cells.get((self.cell, key))
        return bool(rec and rec[1] >= 2 and rec[0] == 0)

    def alternative(self, key):
        """A key to play instead of a blocked one: an untried direction here first, else one that moved before; None when nothing is known."""
        if not self.blocked(key):
            return None
        keys = list(DIR)
        fresh = [k for k in keys if (self.cell, k) not in self.cells]
        if fresh:
            return fresh[0]
        moved = [k for k in keys if self.cells.get((self.cell, k), [0, 0])[0] > 0]
        return moved[0] if moved else None


class GridNav:
    """Breadth-first path over the tile grid of a turn-based game. Tiles are walkable unless a bump says otherwise or their colour matches a tile that was bumped into
    (walls) more than one that was walked on (floor)."""

    def __init__(self, tracker):
        self.t = tracker

    def _tile_colour(self, cur, cell):
        t, o = self.t.tile or 24, self.t.origin
        cx, cy = o[0] + cell[0] * t, o[1] + cell[1] * t
        x0, y0, x1, y1 = int(cx - t / 2) + 2, int(cy - t / 2) + 2, int(cx + t / 2) - 2, int(cy + t / 2) - 2
        if x0 < 0 or y0 < 0 or x1 > cur.shape[1] or y1 > cur.shape[0] or x1 <= x0 or y1 <= y0:
            return None
        return np.median(cur[y0:y1, x0:x1].reshape(-1, 3), axis=0)

    def next_key(self, img, target_px, max_cells=60):
        """The key of the first step on a shortest path from the player to the tile at `target_px`, 'arrived', or None (no player, no tile size, or no path)."""
        tr = self.t
        if tr.pos is None or tr.tile is None or tr.origin is None:
            return None
        cur = _gray(img)
        start, goal = tr.cell_of(tr.pos), tr.cell_of(target_px)
        if start == goal:
            return 'arrived'
        floor, wall = [], []
        for (cell, key), (moved, bumped) in tr.cells.items():
            dx, dy = DIR[key]
            nxt = (cell[0] + dx, cell[1] + dy)
            col = self._tile_colour(cur, nxt)
            if col is not None:
                (floor if moved and not bumped else wall if bumped and not moved else []).append(col)
        fl = np.median(floor, axis=0) if floor else None
        wl = np.median(wall, axis=0) if wall else None
        blocked_edges = {(c, k) for (c, k), (m, b) in tr.cells.items() if b and not m}

        def walkable(cell):
            if cell == goal:
                return True
            if fl is None and wl is None:
                return True
            col = self._tile_colour(cur, cell)
            if col is None:
                return False
            if wl is not None and (fl is None or np.abs(col - wl).sum() < np.abs(col - fl).sum()) and np.abs(col - wl).sum() < 60:
                return False
            return True
        frontier, seen = [(start, None)], {start}
        parents = {}
        while frontier and len(seen) < 4000:
            nxt = []
            for cell, _ in frontier:
                for key, (dx, dy) in DIR.items():
                    n = (cell[0] + dx, cell[1] + dy)
                    if n in seen or (cell, key) in blocked_edges or abs(n[0] - start[0]) > max_cells or abs(n[1] - start[1]) > max_cells:
                        continue
                    if not walkable(n):
                        continue
                    seen.add(n)
                    parents[n] = (cell, key)
                    if n == goal:
                        while parents[n][0] != start:
                            n = parents[n][0]
                        return parents[n][1]
                    nxt.append((n, key))
            frontier = nxt
        return None
