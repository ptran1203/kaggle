"""Baseline agent: random keys and random clicks, no model (no GPU). Seeded by the game id, so a rerun plays the same random inputs.

Every 200 ms one input: 55% a random key held for 80-200 ms (arrows, space, enter, wasd), 35% a click at a random spot, 10% nothing.
"""
import random
import zlib

from gga.protocol import Action

KEYS = ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Space", "Enter", "w", "a", "s", "d"]


class Agent:
    def __init__(self):
        self.game, self.rng, self.last_el = None, random.Random(0), -1.0

    def step(self, obs, tools):
        info = obs.info or {}
        gid = info.get("game_id") or info.get("title") or ""
        if gid != self.game or obs.elapsed_s < self.last_el - 1.0:           # a new game, or the clock restarted: the same random sequence again
            self.game, self.rng = gid, random.Random(zlib.crc32(gid.encode()))
        self.last_el = obs.elapsed_s
        w, h = int(info.get("width") or 1600), int(info.get("height") or 1000)
        r = self.rng.random()
        if r < 0.55:
            ms = self.rng.randint(80, 200)
            step = {"keys": [self.rng.choice(KEYS)], "buttons": [], "duration_ms": ms}
        elif r < 0.90:
            ms = 60
            step = {"keys": [], "buttons": ["left"], "x": self.rng.randint(0, w - 1), "y": self.rng.randint(0, h - 1), "duration_ms": ms}
        else:
            ms = 200
            step = {"keys": [], "buttons": [], "duration_ms": ms}
        steps = [step]
        if ms < 200:
            steps.append({"keys": [], "buttons": [], "duration_ms": 200 - ms})
        return Action("sequence", {"steps": steps})
