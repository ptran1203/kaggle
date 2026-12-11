"""GGA_PLAYER=1: the model says once where the player is, a CPU tracker follows it every frame, and the movement keys check that it is the right object.

  1. LOCATE (one small model call after the first coach card): "PLAYER: x y" in the 0-999 grid units. The code refines the point to the connected region of that colour
     (lv/clickinfo.region_at) and keeps a template of it (grey crop) and its size.
  2. TRACK (every step, a few ms, no GPU): cv2.matchTemplate on a window around the predicted position (last position + velocity), widened when the match is poor, then a
     half-size search of the whole picture; the track is marked lost when nothing matches. The template is refreshed only when the match is very good.
  3. VERIFY by input response: after a single arrow key or a hold of one, the tracked object must move that way. Two such moves verify it; 8 keys with no move (while the picture
     changes) mean the model pointed at the wrong object, so the track is dropped and the model is asked again, told where it was wrong.
The models are told the tracked position only once it is verified. Nothing here knows a game."""
import os
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np

try:
    import cv2
except Exception:                                    # no opencv: the flag does nothing
    cv2 = None

from lv import clickinfo
from lv.backend import MANAGER

ON = os.environ.get('GGA_PLAYER', '0') == '1' and cv2 is not None
WORKER = ThreadPoolExecutor(max_workers=1)
DIR = {'ArrowLeft': (-1, 0), 'ArrowRight': (1, 0), 'ArrowUp': (0, -1), 'ArrowDown': (0, 1)}
MAX_ASKS = 3
MIN_SCORE = 0.6                                      # below this match score the player counts as lost

SYSTEM_LOCATE = '''You find the PLAYER in a screenshot of a game: the one object the person playing controls, the thing that moves when an input is pressed. The numbers along the picture's margin are the 0-999 grid: x 0 = left edge, 999 = right edge; y 0 = top, 999 = bottom. Use the numbers on the margin to read positions.
Reply with one line and nothing else:
PLAYER: x y
where x y is the centre of the player in grid units, or: PLAYER: none (when no object is the player yet, for example on a title or menu screen).'''


def parse(reply):
    m = re.search(r'PLAYER:\s*(\d{1,3})\s+(\d{1,3})', reply or '')
    return (min(999, int(m.group(1))), min(999, int(m.group(2)))) if m else None


def _gray(img):
    return np.asarray(img.convert('L'))


class Track:
    def __init__(self, img, xy):
        g = _gray(img)
        H, W = g.shape
        px, py = xy[0] * W / 999.0, xy[1] * H / 999.0
        r = clickinfo.region_at(img, xy)
        if r and r['share'] < 0.05:
            x0, y0, x1, y1 = (r['box'][0] * W / 999.0, r['box'][1] * H / 999.0, r['box'][2] * W / 999.0, r['box'][3] * H / 999.0)
        else:
            half = max(8, 0.03 * max(W, H))
            x0, y0, x1, y1 = px - half, py - half, px + half, py + half
        half_w = min(max((x1 - x0) / 2, 5), 0.08 * W)                   # a sprite is small: never a quarter of the picture
        half_h = min(max((y1 - y0) / 2, 5), 0.08 * H)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        x0, x1, y0, y1 = int(max(0, cx - half_w)), int(min(W, cx + half_w)), int(max(0, cy - half_h)), int(min(H, cy + half_h))
        self.t0 = g[y0:y1, x0:x1].copy()
        self.t1 = self.t0
        rgb = np.asarray(img.convert('RGB'))[y0:y1, x0:x1].reshape(-1, 3).astype(np.float32)
        self.col = np.median(rgb, axis=0)
        self.flat = float(self.t0.std()) < 8.0                          # a flat-colour sprite has no texture to correlate: follow its colour instead
        self.pos = ((x0 + x1) / 2.0, (y0 + y1) / 2.0)                   # pixels of the picture it was made on
        self.vel = (0.0, 0.0)
        self.score, self.lost = 1.0, 0
        self.recent, self.hits, self.misses = [], 0, 0
        self.origin_xy = xy

    @property
    def verified(self):
        return self.hits >= 2 and self.hits * 3 >= self.misses

    @property
    def wrong(self):
        return self.misses >= 8 and self.hits == 0

    def _search(self, g, rgb, cx, cy, win):
        h, w = self.t0.shape
        H, W = g.shape
        x0, y0 = int(max(0, cx - win * w / 2)), int(max(0, cy - win * h / 2))
        x1, y1 = int(min(W, cx + win * w / 2)), int(min(H, cy + win * h / 2))
        if self.flat:                                                    # colour mask in the window: its centre, and its size against the sprite's
            m = np.abs(rgb[y0:y1, x0:x1].astype(np.float32) - self.col).sum(axis=2) <= 60
            n = int(m.sum())
            if n < 0.3 * w * h or n > 2.5 * w * h:                      # too little of the sprite's colour, or so much of it that the colour is the background
                return None, 0.0
            ys, xs = np.nonzero(m)
            return (x0 + float(xs.mean()) + 0.5, y0 + float(ys.mean()) + 0.5), float(min(1.0, n / (w * h)))
        roi = g[y0:y1, x0:x1]
        best = (None, 0.0)
        for t in (self.t0, self.t1):
            if roi.shape[0] < t.shape[0] or roi.shape[1] < t.shape[1]:
                continue
            res = cv2.matchTemplate(roi, t, cv2.TM_CCOEFF_NORMED)
            _, sc, _, loc = cv2.minMaxLoc(res)
            if sc > best[1]:
                best = ((x0 + loc[0] + t.shape[1] / 2.0, y0 + loc[1] + t.shape[0] / 2.0), float(sc))
        return best

    def update(self, img, key=None):
        """Follow the player in this picture; `key` = the arrow key of the previous decision (a single arrow tap or hold), for the check by input response. Returns the pixel position or None when lost."""
        g = _gray(img)
        rgb = np.asarray(img.convert('RGB'))
        px, py = self.pos
        old = (px, py)
        if key in DIR:
            self.recent.append([key, old, 0])
        cx, cy = px + self.vel[0], py + self.vel[1]
        pos, sc = self._search(g, rgb, cx, cy, 3)
        if pos is None or sc < MIN_SCORE:
            pos, sc = self._search(g, rgb, cx, cy, 8)
        if pos is None or sc < MIN_SCORE and not self.flat:                  # last resort: the whole picture at half size
            small = cv2.resize(g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            t = cv2.resize(self.t0, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            if small.shape[0] > t.shape[0] and small.shape[1] > t.shape[1] and min(t.shape) >= 3:
                res = cv2.matchTemplate(small, t, cv2.TM_CCOEFF_NORMED)
                _, s2, _, loc = cv2.minMaxLoc(res)
                if s2 >= 0.75:
                    pos, sc = ((loc[0] + t.shape[1] / 2.0) * 2, (loc[1] + t.shape[0] / 2.0) * 2), float(s2)
        if pos is not None and sc < 0.9 and ((pos[0] - cx) ** 2 + (pos[1] - cy) ** 2) ** 0.5 > 2.5 * max(self.t0.shape):
            pos = None                                                  # a middling match far from where it should be is a look-alike, not the player
        self.score = sc if pos else 0.0
        if pos is None or sc < MIN_SCORE:
            self.lost += 1
            self.vel = (self.vel[0] * 0.5, self.vel[1] * 0.5)
            return None
        self.lost = 0
        self.vel = (0.5 * self.vel[0] + 0.5 * (pos[0] - old[0]), 0.5 * self.vel[1] + 0.5 * (pos[1] - old[1]))
        self.pos = pos
        if sc >= 0.92:                                                  # refresh the second template only on a very good match (no drift)
            h, w = self.t0.shape
            x0, y0 = int(pos[0] - w / 2), int(pos[1] - h / 2)
            crop = g[max(0, y0):y0 + h, max(0, x0):x0 + w]
            if crop.shape == self.t0.shape:
                self.t1 = crop.copy()
        tile = max(4.0, 0.35 * self.t0.shape[1])
        for rec in list(self.recent):                                   # check by input response
            rec[2] += 1
            ux, uy = DIR[rec[0]]
            dx, dy = pos[0] - rec[1][0], pos[1] - rec[1][1]
            dist = (dx * dx + dy * dy) ** 0.5
            if dist >= tile and (dx * ux + dy * uy) / dist >= 0.7:
                self.hits += 1
                self.recent.remove(rec)
            elif rec[2] >= 3:
                self.misses += 1
                self.recent.remove(rec)
        return pos


class PlayerMixin:
    def _player_reset(self):
        self.track, self.pl_future, self.pl_t, self.pl_asks, self.pl_wrong = None, None, None, 0, []
        self.pl_key = None                                              # the arrow key of the previous decision
        self.pl_size = (1, 1)

    def _player_poll(self, el, plain):
        """Called every step with the picture the player gets (no grid)."""
        if not ON:
            return
        self.pl_size = plain.size
        fut = self.pl_future
        if fut is not None and fut.done():
            self.pl_future = None
            try:
                xy = parse(fut.result())
            except Exception as e:
                xy = None
                print(f'player: locate failed: {e}', flush=True)
            if xy:
                self.track = Track(plain, xy)
                print(f'player: located at {xy} at {el:.0f}s', flush=True)
        if self.track is not None:
            was = self.track.verified
            self.track.update(plain, self.pl_key)
            if self.track.verified and not was:
                print(f'player: verified by the arrow keys at {el:.0f}s, position {self._player_units()}', flush=True)
            if self.track.wrong:
                print(f'player: the object at {self.track.origin_xy} never moved with the keys: asking again', flush=True)
                self.pl_wrong.append(self.track.origin_xy)
                self.track = None
        self.pl_key = None
        if self.track is None and self.pl_future is None and self.card_hist and self.pl_asks < MAX_ASKS and (self.pl_t is None or el - self.pl_t >= 25) and self.frames:
            self.pl_t, self.pl_asks = el, self.pl_asks + 1
            gm = self.game_model
            text = '\n'.join(f'{k}: {gm[k]}' for k in ('GAME', 'CONTROLS', 'OBJECTS') if gm.get(k))
            if self.pl_wrong:
                text += '\nNot the player (it did not move when keys were pressed): ' + ', '.join(f'near x={x} y={y}' for x, y in self.pl_wrong[-3:])
            self.pl_future = WORKER.submit(MANAGER.generate, SYSTEM_LOCATE, [self.frames[-1][1]], text, 'PLAYER:', 24, 'tune')

    def _player_units(self):
        x, y = self.track.pos
        return int(x * 999 / self.pl_size[0]), int(y * 999 / self.pl_size[1])

    def _player_mark(self, img):
        """Draw a cyan ring and the word YOU on the tracked player (in place, on the picture the models get); only once the track is verified and not lost."""
        tr = getattr(self, 'track', None)
        if not ON or tr is None or not tr.verified or tr.lost > 2:
            return
        from PIL import ImageDraw
        box = getattr(img, 'pic_box', None) or (0, 0, img.width, img.height)
        x = box[0] + tr.pos[0] * box[2] / self.pl_size[0]
        y = box[1] + tr.pos[1] * box[3] / self.pl_size[1]
        r = max(10.0, 0.75 * max(tr.t0.shape) * box[2] / self.pl_size[0])
        d = ImageDraw.Draw(img)
        d.ellipse([x - r, y - r, x + r, y + r], outline=(0, 255, 255), width=3)
        d.text((x + r + 3, y - r - 2), 'YOU', fill=(0, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))

    def _player_text(self):
        """A sentence for the player and the coach, only once the tracked object moved with the arrow keys."""
        tr = getattr(self, 'track', None)
        if not ON or tr is None or not tr.verified or tr.lost > 2:
            return ''
        x, y = self._player_units()
        vx, vy = tr.vel[0] * 999 / self.pl_size[0], tr.vel[1] * 999 / self.pl_size[1]
        move = ''
        if max(abs(vx), abs(vy)) >= 3:
            move = ', moving ' + ('right' if vx > 0 else 'left') if abs(vx) >= abs(vy) else ', moving ' + ('down' if vy > 0 else 'up')
        return (f'TRACKED BY THE GAME HARNESS (it moved when the arrow keys were pressed, so it is reliable): the player is at x={x} y={y}{move}. '
                'It is circled in cyan and labelled YOU in the picture. That object is YOU; the other objects are not.')
