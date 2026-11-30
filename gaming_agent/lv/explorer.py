# Derived from the public Kaggle notebook "0.294 | Qwen3.8-Flash-Next 125B + Background Coach" by lightningv08
# (https://www.kaggle.com/code/lightningv08/0-294-qwen3-8-flash-next-125b-background-coach), itself built on
# nihilisticneuralnet's QwenFN agent. Kept as the v2 baseline; edits are marked "# LOCAL:".
"""Model-free adaptive explorer for unseen games (CPU, ~10 ms per decision).

It reads the game brief for the keys and mouse use it mentions, opens menus
by trying Space / Enter / clicks on button-like blobs, then plays a
non-stationary UCB bandit over input "arms" (held keys, key pairs, clicks,
aim-and-fire). Reward is a proxy: how much the screen changed in response
(the game is reacting) plus a bonus for screens never seen before (progress),
and a penalty for freezing (menu, death screen, stuck).

It is a baseline. It cannot read scores, so it only learns what moves things.
"""
from __future__ import annotations

import io
import math
import random
import re
from collections import deque

import numpy as np
from PIL import Image

from gga.protocol import Action

ARROWS = ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"]
WASD = ["a", "d", "w", "s"]
OPENERS = ["click_center", "Space", "Enter", "click_blobs", "Space+click", "r", "any"]


def _gray(jpeg: bytes, size=(96, 60)) -> np.ndarray:
    im = Image.open(io.BytesIO(jpeg))
    im.draft("L", (size[0] * 4, size[1] * 4))
    return np.asarray(im.convert("L").resize(size, Image.BILINEAR), dtype=np.float32)


def parse_brief(text: str) -> dict:
    """Keys and mouse use named in the controls text."""
    low = text.lower()
    keys: list[str] = []
    if "wasd" in low:
        keys += WASD
    if "arrow" in low:
        keys += ARROWS
    for name, key in (("space", "Space"), ("enter", "Enter"), ("shift", "Shift"),
                      ("escape", "Escape"), ("tab", "Tab")):
        if re.search(rf"\b{name}\b", low):
            keys.append(key)
    # single capital letters / digits as key names: "press R", "Q, W, E or R", "keys 1-4"
    for m in re.finditer(r"(?<![A-Za-z'’])([A-Z0-9])(?![A-Za-z'’])", text):
        ch = m.group(1)
        if ch == "I":
            continue
        if ch == "A" and not re.search(r"(?:press|hold|key|keys|use)\s+A\b|[,/]\s*A\b|\bA\s*[,/]|\bA\s+(?:and|or)\s+[A-Z]\b|\b(?:and|or)\s+A\s+[a-z]*\b(?=.*\bD\b)", text):
            continue
        keys.append(ch.lower())
    for m in re.finditer(r"\b([1-9])\s*[-–]\s*([1-9])\b", text):
        keys += [str(d) for d in range(int(m.group(1)), int(m.group(2)) + 1)]
    keys = list(dict.fromkeys(keys))
    mouse = bool(re.search(r"mouse|click|cursor|drag|aim|pointer|hover|tap", low))
    fire = bool(re.search(r"hold (?:down )?the (?:left )?mouse|hold the left|continuously|fire", low))
    return {"keys": keys, "mouse": mouse, "fire": fire}


def blobs(gray: np.ndarray, rgb_small: np.ndarray | None = None, limit: int = 6):
    """Centres (fractions of the frame) of button-like regions: compact areas that
    differ strongly from their surroundings. Cheap: local contrast on a coarse map."""
    from scipy import ndimage
    g = ndimage.uniform_filter(gray, 3)
    bg = ndimage.uniform_filter(gray, 15)
    mask = np.abs(g - bg) > 28
    mask = ndimage.binary_closing(mask, np.ones((3, 3)))
    lab, n = ndimage.label(mask)
    out = []
    h, w = gray.shape
    for i, box in enumerate(ndimage.find_objects(lab), 1):
        if box is None:
            continue
        ys, xs = box
        bh, bw = ys.stop - ys.start, xs.stop - xs.start
        area = (lab[box] == i).sum()
        if 3 <= bh <= h * 0.35 and 6 <= bw <= w * 0.6 and area >= 0.4 * bh * bw:
            out.append((area, ((xs.start + xs.stop) / 2 / w, (ys.start + ys.stop) / 2 / h)))
    out.sort(reverse=True)
    return [p for _, p in out[:limit]]


class Explorer:
    def __init__(self):
        self.reset_game(None)

    # -- per-game state ---------------------------------------------------
    def reset_game(self, info):
        self.t = 0
        self.last_elapsed = float("inf")
        self.prev = None
        self.seen: set = set()
        self.static_run = 0
        self.opener_i = 0
        self.arm = None
        self.arm_age = 0
        self.stats: dict = {}
        self.restarts = 0
        self.rng = random.Random(7)
        self.brief = parse_brief(((info or {}).get("controls") or "") + " " + ((info or {}).get("description") or ""))
        self.arms = self._build_arms()
        self.recent_diffs = deque(maxlen=12)
        self.last_kind = 'skip'
        self.diff = 0.0

    def _build_arms(self):
        keys = self.brief["keys"] or (ARROWS + ["Space"])
        arms: list[tuple] = [("idle",)]
        for k in keys:
            arms.append(("keys", (k,)))
        move = [k for k in keys if k in ARROWS or k in WASD]
        for a in move:
            for b in move:
                if a < b and not ({a, b} <= {"ArrowLeft", "ArrowRight"}) and not ({a, b} <= {"ArrowUp", "ArrowDown"}) \
                        and not ({a, b} <= {"a", "d"}) and not ({a, b} <= {"w", "s"}):
                    arms.append(("keys", (a, b)))
        if "Space" in keys:
            for k in move[:4]:
                arms.append(("keys", (k, "Space")))
        if self.brief["mouse"]:
            for gx in range(1, 8):
                for gy in range(1, 5):
                    arms.append(("click", (gx / 8, gy / 5)))
            if self.brief["fire"]:
                for gx in (0.2, 0.5, 0.8):
                    for gy in (0.25, 0.5, 0.75):
                        arms.append(("fire", (gx, gy)))
                        for k in move[:4]:
                            arms.append(("firekey", (gx, gy, k)))
        return arms

    # -- helpers ----------------------------------------------------------
    @staticmethod
    def _pt(obs, fx, fy):
        w, h = obs.info.get("width", 1600), obs.info.get("height", 1000)
        return int(min(w - 1, max(0, fx * w))), int(min(h - 1, max(0, fy * h)))

    def _act(self, obs, arm):
        kind = arm[0]
        if kind == "idle":
            return Action("wait", {"duration_ms": 200, "release_inputs": True})
        if kind == "keys":
            return Action("sequence", {"steps": [{"keys": list(arm[1]), "duration_ms": 0}]})
        x, y = self._pt(obs, arm[1][0], arm[1][1])
        if kind == "click":
            return Action("click", {"x": x, "y": y})
        if kind == "fire":
            return Action("sequence", {"steps": [{"keys": [], "buttons": ["left"], "x": x, "y": y, "duration_ms": 0}]})
        if kind == "firekey":
            return Action("sequence", {"steps": [{"keys": [arm[1][2]], "buttons": ["left"], "x": x, "y": y,
                                                  "duration_ms": 0}]})
        return Action("skip")

    def _opener(self, obs, gray):
        name = OPENERS[self.opener_i % len(OPENERS)]
        n = self.opener_i
        self.opener_i += 1
        if name == "click_center":
            x, y = self._pt(obs, 0.5, 0.5)
            return Action("click", {"x": x, "y": y})
        if name == "click_blobs":
            pts = blobs(gray) or [(0.5, 0.6), (0.5, 0.4)]
            fx, fy = pts[(n // len(OPENERS)) % len(pts)]
            x, y = self._pt(obs, fx, fy)
            return Action("click", {"x": x, "y": y})
        if name == "Space+click":
            x, y = self._pt(obs, 0.5, 0.55)
            return Action("sequence", {"steps": [{"keys": ["Space"], "x": x, "y": y, "buttons": ["left"],
                                                  "duration_ms": 120}, {"keys": [], "duration_ms": 0}]})
        if name == "any":
            k = self.rng.choice(self.brief["keys"] or ["Space", "Enter", "ArrowRight"])
            return Action("press_key", {"key": k, "hold_ms": 120})
        return Action("press_key", {"key": name, "hold_ms": 120})

    def _credit(self, reward):
        if self.arm is None:
            return
        s = self.stats.setdefault(self.arm, [0.0, 0.0])
        s[0] = s[0] * 0.92 + reward
        s[1] = s[1] * 0.92 + 1.0

    def _choose(self):
        total = sum(v[1] for v in self.stats.values()) + 1.0
        best, best_u = None, -1e9
        for arm in self.arms:
            m, n = self.stats.get(arm, (0.0, 0.0))
            u = (m / n if n > 0 else 1.0) + 0.9 * math.sqrt(math.log(total + 1) / (n + 0.5))
            u += self.rng.random() * 0.02
            if u > best_u:
                best, best_u = arm, u
        return best

    # -- the decision -----------------------------------------------------
    def step(self, obs, tools):
        if obs.elapsed_s < self.last_elapsed or (obs.elapsed_s == self.last_elapsed and not obs.last_action):
            self.reset_game(obs.info)
        self.last_elapsed = obs.elapsed_s
        dropped = (obs.last_action or {}).get("dropped", [])
        if any(d.get("code") in ("reload", "relaunch") for d in dropped) and self.restarts < 3:
            self.restarts += 1
            self.static_run, self.opener_i = 0, 0
        self.t += 1

        gray = _gray(obs.image)
        diff = 0.0 if self.prev is None else float(np.abs(gray - self.prev).mean())
        self.prev = gray
        self.diff = diff
        self.recent_diffs.append(diff)
        sig = tuple((gray[::10, ::10] // 32).astype(np.uint8).ravel())
        novel = sig not in self.seen
        if len(self.seen) < 4000:
            self.seen.add(sig)

        if self.t <= 2 or diff < 0.15:
            self.static_run += 1
        else:
            self.static_run = 0

        # frozen screen: menu, death screen or stuck: try openers
        if self.t == 1 or self.static_run >= 3:
            self._credit(-0.3 if self.arm and self.static_run >= 3 else 0.0)
            self.arm = None
            if self.static_run >= 3 and self.static_run % 3 == 0 or self.t == 1:
                self.last_kind = 'opener'
                return self._opener(obs, gray)
            self.last_kind = 'skip'
            return Action("skip")

        # credit the previous arm: responsiveness + novelty
        reward = min(diff / 6.0, 1.0) + (0.35 if novel else 0.0)
        self._credit(reward)

        # keep an arm for a few turns (momentum), then re-choose
        self.arm_age += 1
        if self.arm is None or self.arm_age >= 4 or self.rng.random() < 0.08:
            self.arm = self._choose()
            self.arm_age = 0
            self.last_kind = 'arm'
            return self._act(obs, self.arm)
        self.last_kind = 'skip'
        return Action("skip")
