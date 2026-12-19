"""What a written control policy (agent_code.py) gets: a `scene` with the measured blobs, helper functions over them, and (only if the policy touches it) the raw frame.

    scene.w, scene.h, scene.t, scene.blobs      as before (blob: name, cx, cy, w, h, area, vx, vy in px/s, y grows downward)
    scene.state                                  a dict that lives as long as the policy does (remember things between steps)
    scene.find(name=None, near=None, min_area=0) a LIST of blobs of a colour (maybe empty), nearest to `near` (a blob or (x, y)) first, else the biggest first
    scene.nearest(name=None, near=None, min_area=0) ONE blob (the first of find) or None
    scene.me(name=None, among=None)              the player's blob: of that colour (or out of the list `among`, e.g. from blobs_from), the one nearest to where it was last step (first step: the biggest)
    scene.lead(b, secs)                          (x, y) where blob b will be in `secs` seconds if it keeps its velocity
    scene.coming(b, secs=1.0, margin=0)          True if b's path passes within reach of me in the next `secs` seconds
    scene.dodge_dir(threats)                     'ArrowLeft' or 'ArrowRight': away from the threats, and never into the nearest side wall
    scene.toward(b, axes='x') / scene.away(b, axes='x')   list of arrow keys that move me toward / away from blob b ('x', 'y' or 'xy'; nothing within 2% of the screen)
    scene.rgb                                    the frame as a uint8 numpy array (h, w, 3), read only; same pixel coordinates as the blobs
    scene.color_mask(lo, hi)                     boolean (h, w) mask of pixels with every channel in [lo, hi] (each a 3-tuple)
    scene.centroid(mask, rows=None)              (x, y, count) of the mask (rows=(0.5, 0.9) keeps the screen band 50% to 90% down), None when it is empty
    scene.past_rgb(k=1)                          the frame k steps ago (k = 1..4, 0.2 s apart) as a uint8 array (h, w, 3), or None when there is no such frame yet
    scene.diff(k=1, step=1)                      uint8 array: how much each pixel changed since k steps ago (max over channels), sampled every `step` pixels; None when no past frame
    scene.small(step=4)                          the frame sampled every `step` pixels (rgb[::step, ::step]): 16 times fewer pixels at step 4; multiply coordinates back by step
    scene.blobs_from(mask, min_area=20, max_area=None, name='px', scale=1)  blobs (same dicts as scene.blobs, plus vx, vy from the object matched in the last step; `name` keeps the tracks apart) of a boolean mask:
                                                 find objects by pixel colour, then use lead / coming / toward / me(among=...) on them. `scale`: the mask was sampled every `scale` pixels
    scene.moving_blobs(k=1, thresh=40, min_area=20, max_area=None)         blobs of what changed since k steps ago (things that move: the player when you press keys, hazards); [] at the start
    scene.foreground(thr=35)                     boolean (h, w) mask of what differs from the still background (the median of frames seen over the last ~15 s): finds moving AND still objects when the background does not scroll; None for the first seconds. Blobs of it: scene.blobs_from(scene.foreground(), min_area=30)
    scene.palette(top=8)                         the colours that stay on screen without being background: [(r, g, b, share of the screen)], biggest first (background colours left out). Mask one with scene.color_mask((r-20, g-20, b-20), (r+20, g+20, b+20)). Useless when the whole screen is tiles or texture (dozens of colours)
    scene.objects()                              the things the agent has learned to recognise by their picture, found again in this frame: dicts cx, cy, w, h, vx, vy, id, seen (steps), follows_keys (0..1: how often it moved the way the keys you pressed pointed, None until tried), drifts (it moves when you press nothing). Call it EVERY step: new movers are added to the list as they appear and the list survives policy rewrites
    scene.player()                               the learned object that follows your keys (follows_keys >= 0.6 after 5 tries), or None while unsure: then press different arrow keys for a few steps to let the agent find it
Pure numpy: tests/test_policy_api.py runs it without a model.
"""
import math
import time

import numpy as np

# numpy and cv2 as the policy sees them: only the pixel and array functions, nothing that reads or writes files or loads code
NP_BLOCKED = {"load", "save", "savez", "savez_compressed", "savetxt", "loadtxt", "genfromtxt", "fromfile", "fromregex", "memmap", "lib", "ctypeslib", "testing",
              "f2py", "distutils", "show_config", "DataSource", "fromstring", "frombuffer"}
CV2_ALLOWED = ("inRange", "cvtColor", "threshold", "adaptiveThreshold", "findContours", "contourArea", "boundingRect", "moments", "connectedComponents",
               "connectedComponentsWithStats", "HoughLinesP", "HoughLines", "Canny", "erode", "dilate", "morphologyEx", "GaussianBlur", "blur", "medianBlur",
               "matchTemplate", "minMaxLoc", "resize", "bitwise_and", "bitwise_or", "bitwise_not", "absdiff", "countNonZero", "mean", "split", "merge",
               "getStructuringElement", "distanceTransform", "minAreaRect", "approxPolyDP", "arcLength", "fitLine", "circle", "line", "rectangle")
CV2_CONSTANTS = ("COLOR_RGB2GRAY", "COLOR_RGB2HSV", "COLOR_RGB2BGR", "COLOR_GRAY2RGB", "THRESH_BINARY", "THRESH_BINARY_INV", "THRESH_OTSU", "RETR_EXTERNAL", "RETR_LIST",
                 "CHAIN_APPROX_SIMPLE", "MORPH_OPEN", "MORPH_CLOSE", "MORPH_RECT", "MORPH_ELLIPSE", "TM_CCOEFF_NORMED", "TM_SQDIFF_NORMED", "INTER_AREA", "INTER_NEAREST", "CV_8U")


class _Limited:
    """A module that hands out only some of its names."""

    def __init__(self, module, allowed=None, blocked=()):
        self._m, self._ok, self._no = module, None if allowed is None else set(allowed), set(blocked)

    def __getattr__(self, name):
        if name.startswith("_") or name in self._no or (self._ok is not None and name not in self._ok):
            raise AttributeError(f"{name} is not available to a policy")
        return getattr(self._m, name)


def _warm_numpy():
    """numpy imports some of its own modules the first time an array method runs (min, mean, std ...) and does it with the CALLER's builtins: inside the policy sandbox, which has no __import__, that fails with KeyError. Run each once here, outside the sandbox."""
    a = np.arange(12, dtype=np.float64).reshape(3, 4)
    for u in (a, a.astype(np.uint8), a > 3):
        for f in ("min", "max", "mean", "sum", "std", "var", "any", "all", "argmin", "argmax", "prod", "ptp", "cumsum", "round", "clip", "nonzero", "sort", "argsort", "astype", "flatten", "ravel", "squeeze", "copy", "tolist"):
            try:
                m = getattr(u, f)
                m(0, 255) if f == "clip" else (m("f4") if f == "astype" else m())
            except Exception:
                pass
    np.median(a); np.unique(a); np.where(a > 2); np.abs(a); np.argwhere(a > 2); np.percentile(a, 50); np.linalg.norm(a); np.hypot(a, a); np.diff(a); np.clip(a, 0, 1)
    np.stack([a, a]); np.concatenate([a, a]); np.repeat(a, 2); np.mean(a); np.std(a); np.sum(a, axis=0); np.max(a, axis=1); np.min(a); np.argmax(a); np.isnan(a); np.arctan2(a, a)


_warm_numpy()


def np_for_policy():
    return _Limited(np, blocked=NP_BLOCKED)


def cv2_for_policy():
    """The limited cv2, or None when OpenCV is not installed."""
    try:
        import cv2
    except ImportError:
        return None
    return _Limited(cv2, allowed=CV2_ALLOWED + CV2_CONSTANTS)


class PolicyScene:
    def __init__(self, w, h, blobs, t=0.0, rgb=None, state=None, past=None, lib=None, sink=None):
        self.w, self.h, self.blobs, self.t = w, h, blobs, t
        self._sink = sink                                # sink(text, with_frame, masks): where scene.log goes (the live agent keeps it for later review); None = nowhere
        self._seen = []                                  # (lo, hi, mask) of the first color_mask calls of this step, kept only when there is a sink: they are painted on the saved picture
        self._lib = lib
        self.rgb_s = 0.0                                 # seconds spent building the frame (the self-check does not count it against the policy)
        self._rgb_src, self._rgb = rgb, None            # rgb: an array, or a function that makes it (built only when a policy reads scene.rgb)
        self.state = state if state is not None else {}
        self._past = past                                # past(k) -> uint8 (h, w, 3) or None

    # -- pixels ---------------------------------------------------------------------------------------
    @property
    def rgb(self):
        if self._rgb is None:
            t0 = time.perf_counter()
            src = self._rgb_src() if callable(self._rgb_src) else self._rgb_src
            self._rgb = np.zeros((self.h, self.w, 3), np.uint8) if src is None else np.asarray(src, dtype=np.uint8)
            self._rgb.flags.writeable = False
            self.rgb_s = time.perf_counter() - t0
        return self._rgb

    def seen_masks(self):
        return [(f"color_mask {lo}..{hi}", m) for lo, hi, m in self._seen]

    def log(self, text, frame=False, masks=None):
        """Leave a note for later review (kept in the run folder, sampled so it cannot flood). frame=True also keeps this picture with what every scene.color_mask call
        of this step selected painted on it; masks={'name': mask} paints masks you built yourself too. Never raises."""
        if self._sink is not None:
            try:
                self._sink(str(text)[:300], bool(frame), dict(masks) if masks else None)
            except Exception:
                pass

    def past_rgb(self, k=1):
        if self._past is None or not (1 <= int(k) <= 4):
            return None
        a = self._past(int(k))
        return None if a is None else np.asarray(a, dtype=np.uint8)

    def diff(self, k=1, step=1):
        p = self.past_rgb(k)
        if p is None:
            return None
        step = max(1, int(step))
        a = self.rgb[::step, ::step].astype(np.int16)
        return np.abs(a - p[::step, ::step].astype(np.int16)).max(axis=2).astype(np.uint8)

    def small(self, step=4):
        step = max(1, int(step))
        return self.rgb[::step, ::step]

    def color_at(self, x, y):
        a = self.rgb
        r, c = max(0, min(self.h - 1, int(y))), max(0, min(self.w - 1, int(x)))
        return tuple(int(v) for v in a[r, c])

    def blobs_from(self, mask, min_area=20, max_area=None, name="px", scale=1):
        import cv2
        scale = max(1, int(scale))
        n, _, st, cen = cv2.connectedComponentsWithStats(np.asarray(mask).astype(np.uint8), connectivity=8)
        out = []
        for i in range(1, n):
            x, y, w, h, area = (int(v) for v in st[i])
            area *= scale * scale
            if area < min_area or (max_area is not None and area > max_area):
                continue
            out.append({"name": name, "cx": int(cen[i][0] * scale), "cy": int(cen[i][1] * scale), "w": w * scale, "h": h * scale, "area": area, "vx": 0, "vy": 0})
        out.sort(key=lambda b: -b["area"])
        out = out[:40]
        trk = self.state.get("_trk_" + name)
        if trk and self.t > trk[0]:                       # match each object to the nearest one of the last step (within a few of its own sizes): its velocity
            dt = self.t - trk[0]
            for b in out:
                reach = max(60.0, 2.5 * max(b["w"], b["h"]))
                cand = [p for p in trk[1] if math.hypot(p["cx"] - b["cx"], p["cy"] - b["cy"]) <= reach]
                if cand:
                    p = min(cand, key=lambda p: math.hypot(p["cx"] - b["cx"], p["cy"] - b["cy"]) + 0.5 * abs(p["area"] - b["area"]) ** 0.5)
                    b["vx"], b["vy"] = round((b["cx"] - p["cx"]) / dt), round((b["cy"] - p["cy"]) / dt)
        self.state["_trk_" + name] = (self.t, [dict(b) for b in out])
        return out

    def moving_blobs(self, k=1, thresh=40, min_area=20, max_area=None):
        import cv2
        d = self.diff(k, 2)
        if d is None:
            return []
        m = cv2.dilate((d > thresh).astype(np.uint8), np.ones((3, 3), np.uint8))
        return self.blobs_from(m, min_area, max_area, name="moving", scale=2)

    def learn(self, name, b, pad=2):
        """Remember what blob b looks like (a small picture cut from this frame) under `name`, to find it again with match(). Up to 3 pictures per name (animation frames); pixels that changed since the last step (a health bar, a flash) are left out of the picture."""
        import cv2
        a = self.rgb
        x0, y0 = max(0, int(b["cx"] - b["w"] / 2) - pad), max(0, int(b["cy"] - b["h"] / 2) - pad)
        x1, y1 = min(a.shape[1], int(b["cx"] + b["w"] / 2) + pad + 1), min(a.shape[0], int(b["cy"] + b["h"] / 2) + pad + 1)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return False
        x0, y0 = x0 - x0 % 2, y0 - y0 % 2                 # on the same half-size grid match() looks on, or a picture one pixel off never matches
        patch = a[y0:y1:2, x0:x1:2].copy()
        mask = np.ones(patch.shape[:2], np.uint8)
        d = self.diff(1, 2)
        if d is not None:
            dd = d[y0 // 2:y0 // 2 + patch.shape[0], x0 // 2:x0 // 2 + patch.shape[1]]
            if dd.shape[:2] == mask.shape:
                mask[dd > 40] = 0
                if mask.sum() < 0.5 * mask.size:      # most of it moved: the picture is of a blur, keep it whole
                    mask[:] = 1
        pics = self.state.setdefault("_tpl_" + name, [])
        for q, _ in pics:
            if q.shape == patch.shape and float(np.abs(q.astype(np.int16) - patch).mean()) < 6:
                return True                           # already known
        pics.append((patch, mask))
        del pics[:-3]
        return True

    def match(self, name, thresh=0.8, max_n=10):
        """Blobs (cx, cy, w, h, area, vx, vy) where a picture learn()ed under `name` is found again in this frame, best first; [] if none (or nothing learned). Looks near where it was last time first, then everywhere."""
        import cv2
        pics = self.state.get("_tpl_" + name)
        if not pics:
            return []
        a = self.rgb[::2, ::2]
        last = self.state.get("_tplpos_" + name)
        found = []
        for window in ([last] if last else []) + [None]:
            found = []
            for patch, mask in pics:
                ph, pw = patch.shape[:2]
                x0 = y0 = 0
                img = a
                if window:
                    r = 3 * max(ph, pw) + 60
                    x0, y0 = max(0, int(window[0] / 2) - r), max(0, int(window[1] / 2) - r)
                    img = a[y0:int(window[1] / 2) + r, x0:int(window[0] / 2) + r]
                if img.shape[0] < ph or img.shape[1] < pw:
                    continue
                if mask.all():                              # nothing to leave out: the plain match is several times faster
                    res = cv2.matchTemplate(img, patch, cv2.TM_SQDIFF_NORMED)
                else:
                    res = cv2.matchTemplate(img, patch, cv2.TM_SQDIFF_NORMED, mask=np.repeat(mask[:, :, None], 3, axis=2).astype(np.float32) * 1.0)
                score = 1.0 - np.nan_to_num(res, nan=1.0, posinf=1.0)
                for _ in range(max_n):
                    _, mx, _, loc = cv2.minMaxLoc(score)
                    if mx < thresh:
                        break
                    found.append({"name": name, "cx": int((x0 + loc[0] + pw / 2) * 2), "cy": int((y0 + loc[1] + ph / 2) * 2), "w": pw * 2, "h": ph * 2,
                                  "area": pw * ph * 4, "vx": 0, "vy": 0, "score": round(float(mx), 3)})
                    score[max(0, loc[1] - ph // 2):loc[1] + ph // 2 + 1, max(0, loc[0] - pw // 2):loc[0] + pw // 2 + 1] = 0     # one hit per place
            if found:
                break
        found.sort(key=lambda b: -b["score"])
        out = []
        for b in found:                                # the same place found by two pictures: keep the better
            if all(abs(b["cx"] - o["cx"]) > b["w"] / 2 or abs(b["cy"] - o["cy"]) > b["h"] / 2 for o in out):
                out.append(b)
        out = out[:max_n]
        if out:
            self.state["_tplpos_" + name] = (out[0]["cx"], out[0]["cy"])
        trk = self.state.get("_trk_m_" + name)
        if trk and self.t > trk[0]:
            dt = self.t - trk[0]
            for b in out:
                cand = [p for p in trk[1] if math.hypot(p["cx"] - b["cx"], p["cy"] - b["cy"]) <= max(60.0, 2.5 * max(b["w"], b["h"]))]
                if cand:
                    p = min(cand, key=lambda p: math.hypot(p["cx"] - b["cx"], p["cy"] - b["cy"]))
                    b["vx"], b["vy"] = round((b["cx"] - p["cx"]) / dt), round((b["cy"] - p["cy"]) / dt)
        self.state["_trk_m_" + name] = (self.t, [dict(b) for b in out])
        return out

    def foreground(self, thr=35):
        bg = self._background()
        if bg is None:
            return None
        a = self.rgb[::2, ::2].astype(np.int16)
        d = np.abs(a - bg.astype(np.int16)).max(axis=2) > thr
        import cv2
        d = cv2.morphologyEx(d.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        return np.repeat(np.repeat(d, 2, axis=0), 2, axis=1)[:self.h, :self.w].astype(bool)

    def _background(self):
        """The median of frames kept about a second apart (half size); None until 4 are kept. Built once per scene, the median is redone every 5 s."""
        st = self.state.setdefault("_bgs", {"frames": [], "t": -9.0, "med": None, "med_t": -99.0})
        if self.t - st["t"] >= 1.0 or not st["frames"]:
            st["frames"].append(self.rgb[::2, ::2].copy())
            del st["frames"][:-15]
            st["t"] = self.t
        if len(st["frames"]) < 4:
            return None
        if st["med"] is None or self.t - st["med_t"] >= 5.0:
            st["med"], st["med_t"] = np.median(np.stack(st["frames"]), axis=0).astype(np.uint8), self.t
        return st["med"]

    def palette(self, top=8, bin_=24, bg_share=0.02):
        a = self.rgb[::4, ::4].astype(np.int32)
        q = a // bin_
        key = q[..., 0] * 10000 + q[..., 1] * 100 + q[..., 2]
        vals, cnt = np.unique(key, return_counts=True)
        out = []
        for k, c in sorted(zip(vals.tolist(), cnt.tolist()), key=lambda kv: -kv[1]):
            share = c / key.size
            if share > bg_share:
                continue
            if c < 12:
                break
            out.append((k // 10000 * bin_ + bin_ // 2, (k // 100) % 100 * bin_ + bin_ // 2, k % 100 * bin_ + bin_ // 2, round(share, 3)))
            if len(out) >= top:
                break
        return out

    def _library(self):
        if self._lib is None:
            self._lib = self.state.setdefault("_lib", ObjectLibrary())
        return self._lib

    def objects(self):
        return self._library().update(self)

    def player(self):
        self.objects()
        return self._lib.player_of()

    def color_mask(self, lo, hi):
        a = self.rgb
        m = (a[..., 0] >= lo[0]) & (a[..., 0] <= hi[0])               # channel by channel: about three times faster than comparing the whole array
        m &= (a[..., 1] >= lo[1]) & (a[..., 1] <= hi[1])
        m &= (a[..., 2] >= lo[2]) & (a[..., 2] <= hi[2])
        if self._sink is not None and len(self._seen) < 8:
            self._seen.append((tuple(lo), tuple(hi), m))
        return m

    def centroid(self, mask, rows=None):
        m = mask
        if rows is not None:
            r0, r1 = int(rows[0] * mask.shape[0]), int(rows[1] * mask.shape[0])
            m = np.zeros_like(mask)
            m[r0:r1] = mask[r0:r1]
        ys, xs = np.nonzero(m)
        return (float(xs.mean()), float(ys.mean()), int(xs.size)) if xs.size else None

    # -- blobs ----------------------------------------------------------------------------------------
    @staticmethod
    def _xy(p):
        return (p["cx"], p["cy"]) if isinstance(p, dict) else (p[0], p[1])

    def find(self, name=None, near=None, min_area=0):
        out = [b for b in self.blobs if (name is None or b.get("name") == name) and b.get("area", 0) >= min_area]
        if near is not None:
            x, y = self._xy(near)
            return sorted(out, key=lambda b: (b["cx"] - x) ** 2 + (b["cy"] - y) ** 2)
        return sorted(out, key=lambda b: -b.get("area", 0))

    def nearest(self, name=None, near=None, min_area=0):
        found = self.find(name, near, min_area)
        return found[0] if found else None

    def me(self, name=None, among=None):
        pool = self.find(name) if among is None else sorted(among, key=lambda b: -b.get("area", 0))
        cands = [b for b in pool if b.get("kind", "thing") == "thing"] or pool
        if not cands:
            return None
        last = self.state.get("_me")
        b = min(cands, key=lambda c: (c["cx"] - last[0]) ** 2 + (c["cy"] - last[1]) ** 2) if last else cands[0]
        self.state["_me"] = (b["cx"], b["cy"])
        return b

    def lead(self, b, secs):
        x = b["cx"] + b.get("vx", 0) * secs
        y = b["cy"] + b.get("vy", 0) * secs
        return (max(0, min(self.w - 1, round(x))), max(0, min(self.h - 1, round(y))))

    def coming(self, b, secs=1.0, margin=0):
        me = self.me()
        if me is None or b is me:
            return False
        px, py = b["cx"] - me["cx"], b["cy"] - me["cy"]
        vx, vy = b.get("vx", 0), b.get("vy", 0)
        v2 = vx * vx + vy * vy
        if v2 < 1e-6:
            return False                                  # not moving: it is not coming, it is in the way (use find / away for that)
        t = max(0.0, min(secs, -(px * vx + py * vy) / v2))
        d = math.hypot(px + vx * t, py + vy * t)
        reach = (b["w"] + b["h"]) / 4 + (me["w"] + me["h"]) / 4 + margin
        return d <= reach

    def dodge_dir(self, threats):
        me = self.me()
        if me is None or not threats:
            return "ArrowLeft" if (me and me["cx"] > self.w / 2) else "ArrowRight"
        near = me["cx"] < 0.12 * self.w, me["cx"] > 0.88 * self.w
        if near[0]:
            return "ArrowRight"
        if near[1]:
            return "ArrowLeft"
        mean_x = sum(t["cx"] + t.get("vx", 0) * 0.5 for t in threats) / len(threats)
        return "ArrowLeft" if mean_x >= me["cx"] else "ArrowRight"

    def _dirs(self, b, axes, sign):
        me = self.me()
        if me is None:
            return []
        keys = []
        dx, dy = (b["cx"] - me["cx"]) * sign, (b["cy"] - me["cy"]) * sign
        if "x" in axes and abs(b["cx"] - me["cx"]) > 0.02 * self.w:
            keys.append("ArrowRight" if dx > 0 else "ArrowLeft")
        if "y" in axes and abs(b["cy"] - me["cy"]) > 0.02 * self.h:
            keys.append("ArrowDown" if dy > 0 else "ArrowUp")
        return keys

    def toward(self, b, axes="x"):
        return self._dirs(b, axes, 1)

    def away(self, b, axes="x"):
        return self._dirs(b, axes, -1)


_KEY_DIR = {"ArrowLeft": (-1, 0), "a": (-1, 0), "A": (-1, 0), "ArrowRight": (1, 0), "d": (1, 0), "D": (1, 0),
            "ArrowUp": (0, -1), "w": (0, -1), "W": (0, -1), "ArrowDown": (0, 1), "s": (0, 1), "S": (0, 1)}


class ObjectLibrary:
    """Many things remembered by their picture, kept by the agent (it outlives the policy that is running): every mover that no known picture explains is learned, every known picture is looked for again each step,
    and each one is scored on whether it moved the way the pressed keys pointed (the player does, hazards and bullets do not)."""
    MAX, MISS_DROP, MIN_TRIES, FOLLOW = 6, 25, 5, 0.6

    def __init__(self):
        self.items, self.n, self.keys, self._last = [], 0, [], None

    def update(self, sc):
        if self._last is sc:
            return self.view()
        self._last = sc
        dirs = {_KEY_DIR[k] for k in (self.keys or []) if k in _KEY_DIR}
        taken = []
        for it in self.items:
            f = sc.match(it["name"], thresh=0.88, max_n=1)
            if not f:
                it["miss"] += 1
                continue
            b = f[0]
            dx, dy = b["cx"] - it["cx"], b["cy"] - it["cy"]
            moved = math.hypot(dx, dy) > 3
            if dirs:
                it["tries"] += 1
                it["hits"] += any((sx != 0 and dx * sx > 2) or (sy != 0 and dy * sy > 2) for sx, sy in dirs)
            elif moved:
                it["free"] += 1
            it.update(cx=b["cx"], cy=b["cy"], w=b["w"], h=b["h"], vx=b.get("vx", 0), vy=b.get("vy", 0), miss=0, seen=it["seen"] + 1)
            taken.append(it)
        self.items = [it for it in self.items if it["miss"] <= (3 if it["seen"] < 3 else self.MISS_DROP)]      # a picture that was never found again (cut from a blur or half background) is dropped at once
        if len(self.items) < self.MAX:
            fg = sc.foreground()
            big = int(0.05 * sc.w * sc.h)
            cand = sc.blobs_from(fg, min_area=30, max_area=big, name="fg") if fg is not None else []      # pictures are cut only from the background difference (tight on the object); a frame difference gives two half-blurred lobes that never match again
            for m in cand:
                if any(abs(m["cx"] - t["cx"]) < (m["w"] + t["w"]) / 2 and abs(m["cy"] - t["cy"]) < (m["h"] + t["h"]) / 2 for t in taken):
                    continue                                  # a known picture already explains this mover
                x0, y0 = max(0, int(m["cx"] - m["w"] / 2)), max(0, int(m["cy"] - m["h"] / 2))
                if float(sc.rgb[y0:int(m["cy"] + m["h"] / 2) + 1, x0:int(m["cx"] + m["w"] / 2) + 1].std()) < 20:
                    continue                                  # a picture of flat colour would match everywhere
                self.n += 1
                name = f"_o{self.n}"
                if sc.learn(name, m):
                    it = {"id": self.n, "name": name, "cx": m["cx"], "cy": m["cy"], "w": m["w"], "h": m["h"], "vx": 0, "vy": 0, "seen": 1, "tries": 0, "hits": 0, "free": 0, "miss": 0}
                    self.items.append(it); taken.append(it)
                if len(self.items) >= self.MAX:
                    break
        return self.view()

    def view(self):
        out = []
        for it in self.items:
            if it["miss"]:
                continue
            o = {k: it[k] for k in ("id", "cx", "cy", "w", "h", "vx", "vy", "seen")}
            o["follows_keys"] = round(it["hits"] / it["tries"], 2) if it["tries"] >= self.MIN_TRIES else None
            o["drifts"] = it["free"] > 3 and it["free"] > it["seen"] * 0.3
            out.append(o)
        return out

    def player_of(self):
        c = [o for o in self.view() if o["follows_keys"] is not None and o["follows_keys"] >= self.FOLLOW and not o["drifts"]]
        return max(c, key=lambda o: (o["follows_keys"], o["seen"])) if c else None


class PixelView:
    """The scene as a pixel-only policy sees it: the picture and a few functions over it, nothing that finds or tracks objects (those stay in PolicyScene, hidden)."""
    _OK = frozenset(("w", "h", "t", "state", "rgb", "past_rgb", "diff", "small", "color_at", "color_mask", "centroid", "log"))

    def __init__(self, scene):
        object.__setattr__(self, "_scene", scene)

    def __getattr__(self, name):
        if name in PixelView._OK:
            return getattr(self._scene, name)
        raise AttributeError(f"scene.{name} does not exist: you only have the picture (scene.rgb, small, past_rgb, diff, color_at, color_mask, centroid), numpy and cv2")
