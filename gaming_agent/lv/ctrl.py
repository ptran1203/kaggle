"""Reflex controller: the model writes a few rules, the CPU runs them every tick (no model call per move).

Generic parts only (nothing about a particular game):
  extract()      objects on the screen = small connected regions that are not background colours, with a colour name, a size class and a position (0-999 grid)
  Controller     tracks objects between ticks (speed), finds which kind of object follows the direction keys (votes), parses the rules, and turns them into inputs
  RULES help     the language the model writes (SYSTEM_RULES) and the object table it reads (Controller.table())

Rule language, one line each, first rule has priority per axis:
  KIND name = [small|medium|large] [colour ...] [moving|static|controlled]
  RULE chase K [x|y] [within R]       steer the player toward the nearest K
  RULE flee K [x|y] [within R]        steer away from the nearest K
  RULE align K x|y                    match the player's x (or y) to the nearest K
  RULE tap KEY [when K [within R] [left|right|above|below]] [every S]
  RULE hold KEY[+KEY] [when K ...]
  RULE click K [within R] [every S]   left click on the nearest K
  RULE clickat X Y [every S]
"""
import colorsys
import re
from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

try:
    import cv2
except Exception:                               # without OpenCV a #N kind falls back to the colour and size of that object
    cv2 = None

GW, GH = 320, 200                       # working size of a frame
MAX_AREA = 0.04                         # a region above this share of the screen is scenery, not an object
MIN_AREA = 5                            # pixels (of 320x200)
BG_SHARE = 0.01                         # a single-colour region of at least this share of the screen is background
MOVING = 25.0                           # units per second above which an object counts as moving
TICK_MS = 200
DIRS = {'ArrowLeft': 'left', 'ArrowRight': 'right', 'ArrowUp': 'up', 'ArrowDown': 'down', 'a': 'left', 'd': 'right', 'w': 'up', 's': 'down'}
COLORS = ['black', 'white', 'grey', 'red', 'orange', 'yellow', 'green', 'cyan', 'blue', 'purple', 'pink', 'brown']
SIZES = ['small', 'medium', 'large']


def color_name(rgb):
    r, g, b = (float(v) / 255 for v in rgb)
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    if v < 0.22:
        return 'black'
    if s < 0.18:
        return 'white' if v > 0.8 else 'grey'
    h *= 360
    if h < 15 or h >= 345:
        return 'red' if v > 0.45 else 'brown'
    if h < 40:
        return 'orange' if v > 0.55 else 'brown'
    if h < 70:
        return 'yellow'
    if h < 165:
        return 'green'
    if h < 200:
        return 'cyan'
    if h < 255:
        return 'blue'
    if h < 295:
        return 'purple'
    return 'pink'


def size_name(w, h):
    m = max(w, h)
    return 'small' if m < 45 else 'medium' if m < 130 else 'large'


class Obj:
    __slots__ = ('id', 'x', 'y', 'w', 'h', 'area', 'color', 'size', 'vx', 'vy', 'age', 'dx', 'dy', 'box')

    def __init__(self, x, y, w, h, area, color, size):
        self.id, self.x, self.y, self.w, self.h, self.area, self.color, self.size = -1, x, y, w, h, area, color, size
        self.vx = self.vy = 0.0
        self.dx = self.dy = 0.0           # displacement since the previous tick (units)
        self.age = 0
        self.box = None                   # (x0, y0, x1, y1) in pixels of the 320x200 working frame

    @property
    def speed(self):
        return (self.vx ** 2 + self.vy ** 2) ** 0.5

    @property
    def moving(self):
        return self.speed >= MOVING

    def sig(self):
        return (self.color, self.size)


def work_frame(img):
    return np.asarray(img.convert('RGB').resize((GW, GH), Image.BOX))


def extract(img, im=None):
    """Objects in a PIL image: connected regions of non-background colour. Background = colours that cover a large share of the screen."""
    if im is None:
        im = work_frame(img)
    q = im >> 5
    code = (q[..., 0].astype(np.int32) * 64 + q[..., 1] * 8 + q[..., 2])
    counts = np.bincount(code.ravel(), minlength=512)
    bg_min = BG_SHARE * code.size
    bg = np.zeros(code.shape, bool)               # background = big single-colour regions (many small sprites of one colour are not background)
    for c in np.nonzero(counts >= bg_min)[0]:
        lab0, n0 = ndimage.label(code == c)
        if n0:
            big = np.nonzero(np.bincount(lab0.ravel())[1:] >= bg_min)[0] + 1
            if len(big):
                bg |= np.isin(lab0, big)
    fg = ~bg
    lab, n = ndimage.label(fg, structure=np.ones((3, 3)))
    if n == 0:
        return []
    idx = np.arange(1, n + 1)
    area = ndimage.sum(fg, lab, idx)
    keep = [i for i in range(n) if MIN_AREA <= area[i] <= MAX_AREA * code.size]
    if len(keep) > 160:                          # texture: too many bits to be objects; keep the largest
        keep = sorted(keep, key=lambda i: -area[i])[:160]
    if not keep:
        return []
    boxes = ndimage.find_objects(lab)
    ids = np.array([i + 1 for i in keep])
    rgb = np.stack([ndimage.mean(im[..., c].astype(np.float32), lab, ids) for c in range(3)], axis=1)
    out = []
    for j, i in enumerate(keep):
        sy, sx = boxes[i]
        w, h = (sx.stop - sx.start) * 999 / GW, (sy.stop - sy.start) * 999 / GH
        cx, cy = (sx.start + sx.stop) / 2 * 999 / GW, (sy.start + sy.stop) / 2 * 999 / GH
        if max(w, h) > 200 and area[i] < 0.12 * (sx.stop - sx.start) * (sy.stop - sy.start):
            continue                                # a long thin line (edge of a region), not an object
        o = Obj(cx, cy, w, h, float(area[i]), color_name(rgb[j]), size_name(w, h))
        o.box = (sx.start, sy.start, sx.stop, sy.stop)
        out.append(o)
    return out


def find_template(im, tpl, thr, limit=12):
    """Places in the RGB frame that look like the template: (x, y) of the top-left corner. Mean squared colour difference under thr."""
    h, w = tpl.shape[:2]
    if cv2 is None or h < 2 or w < 2 or h > im.shape[0] or w > im.shape[1]:
        return []
    res = cv2.matchTemplate(im, tpl, cv2.TM_SQDIFF) / (h * w * 3 * 255.0 ** 2)
    out = []
    for _ in range(limit):
        v = float(res.min())
        if v > thr:
            break
        y, x = np.unravel_index(int(res.argmin()), res.shape)
        out.append((int(x), int(y)))
        res[max(0, y - h // 2 - 1):y + h // 2 + 2, max(0, x - w // 2 - 1):x + w // 2 + 2] = 9.0
    return out


def _label_font(size=13):
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def _dist(a, b):
    return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5


class Rule:
    def __init__(self, text, action, **kw):
        self.text, self.action = text, action
        self.__dict__.update(kw)
        self.fired = 0


class Controller:
    def __init__(self):
        self.reset()

    def reset(self):
        self.objs, self.prev, self.t, self.next_id = [], [], None, 1
        self.votes = defaultdict(float)             # (colour, size) -> evidence that this kind follows the direction keys
        self.dir_tried = defaultdict(int)           # direction -> ticks it was active while the player was known
        self.dir_moved = defaultdict(int)           # direction -> of those, ticks the player moved that way
        self.player_pos = None
        self.rules, self.kinds, self.text = [], {}, ''
        self.since = None                           # game time the current rules came in
        self.last_click = -99.0
        self.last_fire = defaultdict(lambda: -99.0)
        self.notes = []                             # what went wrong while running (for the next rule writing)
        self.deaths = []                            # game times at which the screen was reset / game over while the rules ran
        self.no_player_ticks = 0
        self.pending_click, self._click_rule, self.last_point, self.prev_grey = None, None, None, None
        self.tobj, self.snap, self.snap_objs, self.last_rgb, self.text_view, self.labels = {}, {}, [], None, '', {}   # objects found by template, numbered objects of the last snapshot

    # ---- perception ----------------------------------------------------------------------
    def _click_effect(self, grey, t):
        """Did the last click change the screen near the point? Counts ineffective clicks per rule and suspends a rule that keeps clicking nothing."""
        r, (x, y), t0 = self.pending_click
        self.pending_click = None
        if self.prev_grey is None or r is None:
            return
        cx, cy = int(x * GW / 999), int(y * GH / 999)
        win = (slice(max(0, cy - 14), cy + 14), slice(max(0, cx - 14), cx + 14))
        n = int((np.abs(grey[win] - self.prev_grey[win]) > 0.06).sum())
        if n >= 12:
            r.dead = 0
            return
        r.dead = getattr(r, 'dead', 0) + 1
        if r.dead >= 10:
            r.dead, r.suspended_until = 0, t + 12.0
            self.notes.append(f'clicks at ({x},{y}) changed nothing nearby 10 times in a row, rule "{r.text[:40]}" was paused')

    def update(self, img, t, dirs=()):
        """New frame at game time t; dirs = directions the input was holding during the last tick."""
        grey = np.asarray(img.convert('L').resize((GW, GH), Image.BOX), dtype=np.float32) / 255.0
        if self.pending_click is not None:
            self._click_effect(grey, t)
        self.prev_grey = grey
        im = work_frame(img)
        objs = extract(img, im)
        dt = None if self.t is None else max(0.05, t - self.t)
        if self.objs and dt is not None and dt < 1.5:
            self._match(objs, dt)
        self._new_ids(objs)
        self.last_rgb = im
        self._templates(im, dt)
        self.prev, self.objs, self.t = self.objs, objs, t
        if dirs and dt is not None:
            self._vote(dirs)
        return objs

    def _new_ids(self, objs):
        for o in objs:
            if o.id < 0:
                o.id, self.next_id = self.next_id, self.next_id + 1

    def _templates(self, im, dt):
        """Find the objects of every kind the model gave as #N (pictures cut from an earlier frame)."""
        for name, k in self.kinds.items():
            if not k.get('tpls') or cv2 is None:
                continue
            new = []
            for tp in k['tpls']:
                h, w = tp['tpl'].shape[:2]
                for x, y in find_template(im, tp['tpl'], tp['thr']):
                    cx, cy = (x + w / 2) * 999 / GW, (y + h / 2) * 999 / GH
                    if any(abs(o.x - cx) < 15 and abs(o.y - cy) < 15 for o in new):
                        continue
                    o = Obj(cx, cy, w * 999 / GW, h * 999 / GH, float(w * h), tp['color'], tp['size'])
                    o.box = (x, y, x + w, y + h)
                    new.append(o)
            old = self.tobj.get(name, [])
            if old and new and dt is not None and dt < 1.5:
                self._match(new, dt, old)
            self._new_ids(new)
            self.tobj[name] = new

    def make_snapshot(self, limit=24, per_group=5, dets=None):
        """Number the objects on the screen now (moving ones first, rare kinds before crowds) and keep their pictures: #N in a KIND line refers to these."""
        groups = defaultdict(list)
        for o in self.objs:
            groups[(o.color, o.size, o.moving)].append(o)
        picked = []
        for key, os_ in sorted(groups.items(), key=lambda kv: (not kv[0][2], len(kv[1]))):
            picked += sorted(os_, key=lambda o: -o.area)[:per_group]
        picked = picked[:limit]
        self.snap, self.snap_objs, self.labels = {}, [], {}
        im = self.last_rgb
        if im is None:
            return
        words, extra = {}, []
        for lab, sc, (x0, y0, x1, y1) in sorted(dets or [], key=lambda d: -d[1]):      # words from the picture-recognition model: onto our objects, or as new objects
            area = (x1 - x0) * (y1 - y0)
            if area > 0.25 * 999 * 999 or x1 - x0 < 3 or y1 - y0 < 3:
                continue
            hit = [o for o in picked if x0 <= o.x <= x1 and y0 <= o.y <= y1 and area <= 8 * o.w * o.h + 400]
            if hit:
                for o in hit:
                    words.setdefault(id(o), lab)
            elif len(extra) < 6 and not any(o.box and x0 <= o.x <= x1 and y0 <= o.y <= y1 for o in self.objs):
                bx = (max(0, int(x0 * GW / 999)), max(0, int(y0 * GH / 999)), min(GW, max(int(x0 * GW / 999) + 2, int(x1 * GW / 999))), min(GH, max(int(y0 * GH / 999) + 2, int(y1 * GH / 999))))
                if bx[2] - bx[0] < 2 or bx[3] - bx[1] < 2:
                    continue
                rgb = im[bx[1]:bx[3], bx[0]:bx[2]].reshape(-1, 3).mean(axis=0)
                o = Obj((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0, float((bx[2] - bx[0]) * (bx[3] - bx[1])), color_name(rgb), size_name(x1 - x0, y1 - y0))
                o.box = bx
                self._new_ids([o])
                words[id(o)] = lab
                extra.append(o)
        picked = picked + extra
        for n, o in enumerate(picked, 1):
            x0, y0, x1, y1 = o.box
            tpl = im[y0:y1, x0:x1].copy()
            pad = 3
            ring = im[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad].astype(np.float32)
            mask = np.ones(ring.shape[:2], bool)
            mask[y0 - max(0, y0 - pad):y0 - max(0, y0 - pad) + (y1 - y0), x0 - max(0, x0 - pad):x0 - max(0, x0 - pad) + (x1 - x0)] = False
            bgc = ring[mask].mean(axis=0) if mask.any() else np.zeros(3, np.float32)
            ctx = float(np.mean((tpl.astype(np.float32) - bgc) ** 2)) / 255.0 ** 2       # how different the sprite is from what is around it
            self.snap[n] = dict(tpl=tpl, thr=float(np.clip(0.3 * ctx, 0.002, 0.02)), color=o.color, size=o.size)
            self.snap_objs.append((n, o))
            if id(o) in words:
                self.labels[n] = words[id(o)]

    def marked(self, img):
        """The screenshot with a numbered box on every numbered object."""
        out = img.copy().convert('RGB')
        d = ImageDraw.Draw(out)
        w, h = out.size
        font = _label_font(max(11, min(w, h) // 45))
        for n, o in self.snap_objs:
            x0, y0 = (o.x - o.w / 2) * (w - 1) / 999 - 1, (o.y - o.h / 2) * (h - 1) / 999 - 1
            x1, y1 = (o.x + o.w / 2) * (w - 1) / 999 + 1, (o.y + o.h / 2) * (h - 1) / 999 + 1
            d.rectangle([x0, y0, x1, y1], outline=(255, 0, 255), width=1)
            d.text((x0, max(0, y0 - 14)), str(n), fill=(255, 255, 0), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
        return out

    def _match(self, objs, dt, old=None):
        old = self.objs if old is None else old
        if not old or not objs:
            return
        ox = np.array([[o.x, o.y] for o in old])
        pairs = []
        for j, o in enumerate(objs):
            d = np.hypot(ox[:, 0] - o.x, ox[:, 1] - o.y)
            for i in np.nonzero(d < 70)[0]:
                p = old[i]
                if p.color == o.color:
                    pairs.append((d[i] + (0 if p.size == o.size else 20), i, j))
        used_i, used_j = set(), set()
        for d, i, j in sorted(pairs):
            if i in used_i or j in used_j:
                continue
            used_i.add(i)
            used_j.add(j)
            p, o = old[i], objs[j]
            o.id, o.age = p.id, p.age + 1
            o.dx, o.dy = o.x - p.x, o.y - p.y
            o.vx, o.vy = 0.5 * p.vx + 0.5 * o.dx / dt, 0.5 * p.vy + 0.5 * o.dy / dt

    def _vote(self, dirs):
        for o in self.objs:
            if o.age < 1:
                continue
            for d in dirs:
                along = {'left': -o.dx, 'right': o.dx, 'up': -o.dy, 'down': o.dy}[d]
                perp = abs(o.dy) if d in ('left', 'right') else abs(o.dx)
                if along > 3 and perp < along:
                    self.votes[o.sig()] += 1.0
                elif along < -3:
                    self.votes[o.sig()] -= 0.5
                elif abs(o.dx) < 1 and abs(o.dy) < 1:
                    self.votes[o.sig()] -= 0.02          # sat still while keys were held: a little evidence against
        pl = self.player()
        if pl is not None:
            for d in dirs:
                self.dir_tried[d] += 1
                along = {'left': -pl.dx, 'right': pl.dx, 'up': -pl.dy, 'down': pl.dy}[d]
                if along > 3:
                    self.dir_moved[d] += 1

    def player_kind(self):
        """The (colour, size) that followed the direction keys, or None."""
        if not self.votes:
            return None
        sig, v = max(self.votes.items(), key=lambda kv: kv[1])
        rest = sorted(self.votes.values())[:-1]
        if v >= 4 and (not rest or v >= 2 * rest[-1]):
            return sig
        return None

    def player(self):
        """The player: the kind found by pressing keys; else what the model's KIND player = ... matches; else nothing."""
        sig = self.player_kind()
        cands = [o for o in self.objs if o.sig() == sig] if sig else []
        k = self.kinds.get('player')
        if not cands and k and not k.get('controlled'):
            cands = list(self.tobj.get('player', [])) if k.get('tpls') and cv2 is not None else [o for o in self.objs if self._is(o, k)]
        if not cands:
            return None
        if self.player_pos is not None:
            best = min(cands, key=lambda o: (o.x - self.player_pos[0]) ** 2 + (o.y - self.player_pos[1]) ** 2)
        else:
            best = max(cands, key=lambda o: o.area)
        self.player_pos = (best.x, best.y)
        return best

    @staticmethod
    def _is(o, k):
        if k.get('colors') and o.color not in k['colors']:
            return False
        if k.get('sizes') and o.size not in k['sizes']:
            return False
        if k.get('moving') is True and not o.moving:
            return False
        if k.get('moving') is False and o.moving:
            return False
        return True

    def of(self, name):
        k = self.kinds.get(name)
        if k is None:
            return []
        if name == 'player' or k.get('controlled'):
            pl = self.player()
            return [pl] if pl is not None else []
        pl = self.player()
        src = self.tobj.get(name, []) if k.get('tpls') and cv2 is not None else [o for o in self.objs if self._is(o, k)]
        return [o for o in src if not (pl is not None and o.id == pl.id)]

    # ---- what the model reads ----------------------------------------------------------------
    def table(self, max_groups=10):
        """Object groups on the screen now, in the words the rule language uses, with the numbers drawn on the screenshot."""
        groups, totals = defaultdict(list), defaultdict(int)
        for o in self.objs:
            totals[(o.color, o.size, 'moving' if o.moving else 'static')] += 1
        for n, o in (self.snap_objs or [(None, o) for o in self.objs]):
            groups[(o.color, o.size, 'moving' if o.moving else 'static')].append((n, o))
        for k, v in groups.items():
            totals[k] = max(totals[k], len(v))
        rows = []
        pk = self.player_kind()
        for (c, s, mv), nos in sorted(groups.items(), key=lambda kv: (-(kv[0][2] == 'moving'), totals[kv[0]]))[:max_groups]:
            os_ = [o for _, o in nos]
            pos = ', '.join((f'#{n}' + (f' "{self.labels[n]}"' if n in self.labels else '') + ' ' if n else '') + f'({o.x:.0f},{o.y:.0f})' for n, o in nos[:4]) + (' ...' if totals[(c, s, mv)] > 4 else '')
            line = f'  {s} {c} {mv} x{totals[(c, s, mv)]}: {pos}'
            if mv == 'moving':
                vx = np.mean([o.vx for o in os_])
                vy = np.mean([o.vy for o in os_])
                line += f', typically {abs(vx):.0f} units/s {"right" if vx > 0 else "left"} and {abs(vy):.0f} {"down" if vy > 0 else "up"}'
            if pk == (c, s):
                line += '   <- FOLLOWS YOUR DIRECTION KEYS (the player, found by pressing keys)'
            rows.append(line)
        out = ['Objects on the screen now (coordinates 0-999, x right, y down; speeds in units per second' + ('; words in quotes come from a separate picture-recognition model: hints, often wrong' if self.labels else '') + '):'] + (rows or ['  (none found)'])
        if self.kinds:
            m = []
            for name in self.kinds:
                n = len(self.of(name))
                m.append(f'{name}: {n} object' + ('' if n == 1 else 's') + (' (rules about it cannot fire)' if n == 0 else ''))
            out.append('Your kinds match right now: ' + '; '.join(m) + '.')
        facts = []
        for d in ('left', 'right', 'up', 'down'):
            if self.dir_tried[d] >= 3:
                facts.append(f'{d}: moved {self.dir_moved[d]} of {self.dir_tried[d]} ticks')
        if facts:
            out.append('The player when a direction key was held: ' + '; '.join(facts) + '.')
        return '\n'.join(out)

    def telemetry(self, now):
        """How the current rules did, in facts."""
        if not self.rules:
            return ''
        parts = [f'rules running for {now - (self.since or now):.0f} s']
        parts.append('fired: ' + ', '.join(f'"{r.text[:40]}" {r.fired}x' for r in self.rules))
        if self.deaths:
            parts.append('screen reset / game over at ' + ', '.join(f'{d:.0f} s' for d in self.deaths[-4:]))
        parts += self.notes[-3:]
        return '; '.join(parts) + '.'

    # ---- rules -------------------------------------------------------------------------------
    def set_rules(self, text, now):
        """Parse the model's reply. Returns (n_rules, problems). Keeps the old rules when nothing parses."""
        kinds, rules, problems = {}, [], []
        for raw in text.splitlines():
            line = raw.strip().strip('-*` ')
            m = re.match(r'(?i)KIND\s+(\w+)\s*=\s*(.*)', line)
            if m:
                k = self._parse_ref(m.group(2)) if '#' in m.group(2) else self._parse_kind(m.group(2))
                if k is None:
                    problems.append(f'no such object number or unknown words in "{line[:60]}"')
                else:
                    kinds[m.group(1).lower()] = k
                continue
            m = re.match(r'(?i)RULE\s+(.*)', line)
            if m:
                r = self._parse_rule(m.group(1).strip())
                if isinstance(r, str):
                    problems.append(r)
                else:
                    rules.append(r)
        good = []
        for r in rules:
            kind = getattr(r, 'kind', None)
            if kind and kind not in kinds:
                problems.append(f'rule uses kind "{kind}" that was not defined')
                continue
            good.append(r)
        if not good:
            return 0, problems
        self.kinds, self.rules, self.text, self.since = kinds, good, text.strip(), now
        self.tobj = {}
        def view(m):                                   # numbers belong to the old screenshot: show what they were
            name = re.match(r'\W*KIND\s+(\w+)', m.group(0), re.I).group(1).lower()
            d = kinds.get(name, {}).get('desc')
            return m.group(1) + (f'[the {d} object(s) you pointed at]' if d else m.group(2))
        self.text_view = re.sub(r'(?im)^(\W*KIND\s+\w+\s*=\s*)(.*#\d.*)$', view, self.text)
        self.notes, self.player_pos = [], None
        return len(good), problems

    def _parse_ref(self, s):
        """KIND x = #3 #5: the numbered objects of the last snapshot. With OpenCV they are found by picture; without, by their colour and size."""
        ids = [int(i) for i in re.findall(r'#\s*(\d+)', s)]
        if not ids or any(i not in self.snap for i in ids):
            return None
        sn = [self.snap[i] for i in ids]
        desc = ' / '.join(dict.fromkeys(f"{x['size']} {x['color']}" for x in sn))
        k = {'colors': sorted({x['color'] for x in sn}), 'sizes': sorted({x['size'] for x in sn}), 'desc': desc}
        if cv2 is not None:
            k['tpls'] = sn
        return k

    @staticmethod
    def _parse_kind(s):
        k = {'colors': [], 'sizes': []}
        for w in re.findall(r'[a-z]+', s.lower()):
            if w in COLORS:
                k['colors'].append(w)
            elif w in SIZES:
                k['sizes'].append(w)
            elif w == 'moving':
                k['moving'] = True
            elif w == 'static':
                k['moving'] = False
            elif w == 'controlled':
                k['controlled'] = True
            elif w in ('gray',):
                k['colors'].append('grey')
            elif w in ('and', 'or', 'the', 'a', 'objects', 'object', 'thing', 'things', 'any'):
                continue
            else:
                return None
        return k if (k['colors'] or k['sizes'] or k.get('controlled') or 'moving' in k) else None

    @staticmethod
    def _norm_key(w):
        w = w.strip()
        low = w.lower()
        names = {'mouse': 'Mouse', 'lmb': 'Mouse', 'space': 'Space', 'enter': 'Enter', 'return': 'Enter', 'escape': 'Escape', 'esc': 'Escape', 'shift': 'Shift',
                 'left': 'ArrowLeft', 'right': 'ArrowRight', 'up': 'ArrowUp', 'down': 'ArrowDown', 'tab': 'Tab', 'control': 'Control', 'ctrl': 'Control',
                 'arrowleft': 'ArrowLeft', 'arrowright': 'ArrowRight', 'arrowup': 'ArrowUp', 'arrowdown': 'ArrowDown'}
        if low in names:
            return names[low]
        return low if re.fullmatch(r'[a-z0-9]', low) else None

    def _parse_rule(self, s):
        toks = s.replace(',', ' ').split()
        if not toks:
            return 'empty rule'
        verb = toks[0].lower()
        rest = ' '.join(toks[1:])
        every = None
        m = re.search(r'(?i)\bevery\s+([\d.]+)', rest)
        if m:
            every = float(m.group(1))
            rest = rest[:m.start()] + rest[m.end():]
        axis = None
        m = re.search(r'(?i)\b(x|y)\b(?!\s*\d)', rest)
        if m and verb in ('chase', 'flee', 'align') and not re.search(r'(?i)\bwhen\b', rest[:m.start()]):
            axis = m.group(1).lower()
            rest = rest[:m.start()] + rest[m.end():]
        within = None
        direction = None
        cond_kind = None
        mw = re.search(r'(?i)\bwhen\s+(\w+)(.*)', rest)
        cond_part = None
        if mw:
            cond_kind, cond_part = mw.group(1).lower(), mw.group(2)
            rest = rest[:mw.start()]
        else:
            cond_part = rest
        m = re.search(r'(?i)\bwithin\s+([\d.]+)', cond_part or '')
        if m:
            within = float(m.group(1))
        m = re.search(r'(?i)\b(left|right|above|below|up|down)\b', cond_part or '') if mw or verb in ('chase', 'flee', 'click') else None
        if m and mw:
            direction = {'up': 'above', 'down': 'below'}.get(m.group(1).lower(), m.group(1).lower())
        words = re.findall(r'[A-Za-z0-9+_]+', rest)
        if verb in ('chase', 'flee', 'align', 'click', 'point'):
            if not words:
                return f'"{s[:50]}" needs a kind'
            kind = words[0].lower()
            return Rule(s, verb, kind=kind, axis=axis, within=within, every=every, direction=None, cond_kind=None)
        if verb in ('tap', 'hold'):
            if not words:
                return f'"{s[:50]}" needs a key'
            keys = [self._norm_key(w) for w in words[0].split('+')]
            if not all(keys):
                return f'unknown key in "{s[:50]}"'
            return Rule(s, verb, keys=keys, every=every, cond_kind=cond_kind, within=within, direction=direction, kind=cond_kind)
        if verb == 'clickat':
            nums = [float(x) for x in re.findall(r'\d+(?:\.\d+)?', rest)]
            if len(nums) < 2:
                return f'"{s[:50]}" needs x y'
            return Rule(s, 'clickat', xy=(int(min(999, nums[0])), int(min(999, nums[1]))), every=every, kind=None)
        return f'unknown rule "{s[:50]}"'

    # ---- running the rules ---------------------------------------------------------------------
    def act(self, now):
        """(ops, label) for this tick. ops use the agent's op format; [] = do nothing this tick."""
        pl = self.player()
        self._click_rule = None
        axis_key = {}                                  # 'x' / 'y' -> key, first rule wins
        hold, tap, click, point = [], [], None, None
        fired = []
        for r in self.rules:
            if r.every and now - self.last_fire[id(r)] < r.every:
                continue
            if getattr(r, 'suspended_until', 0) > now:
                continue
            ok = False
            if r.action == 'clickat':
                if click is None:
                    click, ok, self._click_rule = r.xy, True, r
            elif r.action == 'click':
                tg = self._nearest(self.of(r.kind), pl, r.within)
                if tg is not None and click is None:
                    click, ok, self._click_rule = (int(tg.x), int(tg.y)), True, r
            elif r.action == 'point':
                tg = self._nearest(self.of(r.kind), pl, r.within)
                if tg is not None and point is None:
                    point, ok = (int(tg.x), int(tg.y)), True
            elif r.action in ('chase', 'flee', 'align'):
                if pl is None:
                    self.no_player_ticks += 1
                    continue
                tg = self._nearest(self.of(r.kind), pl, r.within)
                if tg is None:
                    continue
                ok = self._steer(r, pl, tg, axis_key)
            elif r.action in ('tap', 'hold'):
                if r.cond_kind:
                    if not self._cond(r, pl if pl is not None else Obj(500, 500, 0, 0, 0, '', '')):
                        continue
                if r.action == 'tap':
                    tap += [k for k in r.keys if k not in tap]
                else:
                    hold += [k for k in r.keys if k not in hold]
                ok = True
            if ok:
                r.fired += 1
                self.last_fire[id(r)] = now
                fired.append(r.action)
        mouse_hold, mouse_tap = 'Mouse' in hold, 'Mouse' in tap
        hold, tap = [k for k in hold if k != 'Mouse'], [k for k in tap if k != 'Mouse']
        if click is None and mouse_tap:
            click = point or self.last_point or (500, 500)
        if click is not None:
            self.pending_click = (self._click_rule, click, now)
            return [{'op': 'click', 'xy': click, 'b': 'left'}], f'click {click[0]} {click[1]}'
        if point is not None:
            self.last_point = point
        held = list(dict.fromkeys(list(axis_key.values()) + hold))
        buttons = ['left'] if mouse_hold else []
        xy = point
        ops = []
        if tap:
            ops.append({'op': 'hold', 'keys': list(dict.fromkeys(held + tap)), 'buttons': buttons, 'xy': xy, 'ms': 90})
            if held or buttons:
                ops.append({'op': 'hold', 'keys': held, 'buttons': buttons, 'xy': None, 'ms': TICK_MS - 90})
        elif held or buttons or xy:
            ops.append({'op': 'hold', 'keys': held, 'buttons': buttons, 'xy': xy, 'ms': TICK_MS})
        label = ' + '.join(held + (['Mouse'] if mouse_hold else []) + [f'tap {k}' for k in tap]) + (f' @({xy[0]},{xy[1]})' if xy else '')
        return ops, label.strip() or 'nothing'

    @staticmethod
    def _nearest(objs, pl, within):
        if not objs:
            return None
        ref = pl if pl is not None else Obj(500, 500, 0, 0, 0, '', '')        # no known player: distances from the middle of the screen
        best = min(objs, key=lambda o: _dist(o, ref))
        return best if (within is None or _dist(best, ref) <= within) else None

    @staticmethod
    def _steer(r, pl, tg, axis_key, dead=22.0):
        dx, dy = tg.x - pl.x, tg.y - pl.y
        if r.action == 'flee':
            dx, dy = -dx, -dy
        used = False
        if r.action == 'align':
            want = {'x': dx} if r.axis == 'x' else {'y': dy} if r.axis == 'y' else {'x': dx}
        else:
            want = {'x': dx, 'y': dy}
            if r.axis:
                want = {r.axis: want[r.axis]}
        for ax, d in want.items():
            if abs(d) < dead or ax in axis_key:
                continue
            axis_key[ax] = ('ArrowRight' if d > 0 else 'ArrowLeft') if ax == 'x' else ('ArrowDown' if d > 0 else 'ArrowUp')
            used = True
        return used

    @staticmethod
    def _cond_has(r, pl, o):
        dx, dy = o.x - pl.x, o.y - pl.y
        R = r.within if r.within is not None else 200.0
        lane = max(70.0, o.h if r.direction in ('left', 'right') else o.w)
        if r.direction == 'right':
            return 0 < dx <= R and abs(dy) <= lane
        if r.direction == 'left':
            return 0 < -dx <= R and abs(dy) <= lane
        if r.direction == 'above':
            return 0 < -dy <= R and abs(dx) <= lane
        if r.direction == 'below':
            return 0 < dy <= R and abs(dx) <= lane
        return (dx * dx + dy * dy) ** 0.5 <= R

    def _cond(self, r, pl):
        return any(self._cond_has(r, pl, o) for o in self.of(r.cond_kind))

    def active(self, now=0.0):
        return any(getattr(r, 'suspended_until', 0) <= now for r in self.rules)


SYSTEM_RULES = '''You control a real-time browser game through a small rule program that runs on the computer about 5 times per second, much faster than you can think. You never press keys yourself: you write the rules. Look at the screenshot, the brief and the object table, work out what the player is, what is dangerous, what earns score, and write rules for it.

Reply in exactly this form:
THINK: two short lines for yourself: which kind is the player (or none), what to avoid, what to collect or hit, which keys matter
then lines of two kinds, nothing else:
KIND name = [small|medium|large] [colour words] [moving|static|controlled]
RULE ...

KIND words are exactly the ones in the object table (sizes: small, medium, large; colours: black white grey red orange yellow green cyan blue purple pink brown; moving or static). "KIND player = controlled" means the object that follows the direction keys (found automatically by pressing keys); use it when the table says one FOLLOWS YOUR DIRECTION KEYS, otherwise name the player by colour and size if you can see it, or leave the player undefined if no object is the player. A kind matches any object with one of its colours and one of its sizes. Name other kinds by what they do (danger, prize, target ...).

Naming things (use the better way when you can):
  KIND name = #N [#M ...]   N are the numbers drawn in boxes on the screenshot (they are listed in the table too). The computer cuts out that picture and finds every look-alike on every tick, so one number is enough for a whole group of identical things. Use this whenever you can see the object; use colour words only for what has no box. The numbers belong to THIS screenshot only: always take them from the screenshot you see now.

Rules, one per line. The player is "player"; distances are on the 0-999 grid. For one key the first rule that wants it wins, so put the most urgent rule first:
  RULE flee K [x|y] [within R]            move the player away from the nearest K (x or y limits it to one axis)
  RULE chase K [x|y] [within R]           move the player toward the nearest K
  RULE align K x|y                        line the player up with the nearest K on that axis
  RULE tap KEY [when K [within R] [left|right|above|below]] [every S]    press KEY once; "when" says the player must have a K that near (left/right/above/below = on that side, roughly in line); S = seconds between taps
  RULE hold KEY[+KEY] [when K ...]        keep KEY down
  RULE point K [within R]                 put the mouse pointer on the nearest K (aiming); stays there until another point rule moves it
  RULE click K [within R] [every S]       left click on the nearest K (the player is not needed)
  RULE clickat X Y [every S]              left click on a fixed spot
Keys: ArrowLeft ArrowRight ArrowUp ArrowDown Space Enter, letters, and Mouse = the left mouse button: "hold Mouse when K within R" keeps it down, "tap Mouse" clicks where the pointer is.

Rules:
- Write 2 to 6 rules. Use only what the screenshot, the brief or the table supports; do not invent kinds that are not in the table.
- Only rules that matter. Doing nothing is allowed: if no rule fires, no input is sent.
- If your earlier rules ran, look at the facts about them: rules that never fired, a player that never moved, a screen reset or game over after them. Change what failed; keep what worked.
- Start screens, menus, "press a key to start" and game over are handled for you: write no rules to start, restart or press Play, Space or Enter for that. Rules are for playing.
- Only define "KIND player = ..." by colour and size when you are sure which object it is; otherwise write "KIND player = controlled" (the object that follows the direction keys) or leave the player out.
- Never write positions of things that move.

Shapes of rules (examples of the format only, not advice for this game):
KIND me = controlled
KIND bad = red small moving
KIND good = yellow
RULE flee bad within 150
RULE chase good

KIND hero = green small
KIND block = grey moving
RULE tap Space when block right within 180 every 0.5

KIND target = #4
RULE click target every 0.3

KIND foe = red moving
RULE point foe
RULE hold Mouse when foe within 500'''
