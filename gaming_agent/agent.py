"""Baseline agent: press the usual start inputs, then explore with random inputs.
Replace with a real policy; the contract is documented in data/submission/agent.py.
"""
import random

from gga.protocol import Action

KEYS = ["w", "a", "s", "d", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Space"]


class Agent:
    def __init__(self):
        self.turn = 0
        self.last = float("inf")

    def step(self, obs, tools):
        if obs.elapsed_s < self.last:
            self.turn = 0
        self.last = obs.elapsed_s
        self.turn += 1
        w, h = obs.info["width"], obs.info["height"]
        if self.turn == 1:
            return Action("click", {"x": w // 2, "y": h // 2}, {"note": "click centre to start"})
        if self.turn == 2:
            return Action("press_key", {"key": "Space"}, {"note": "Space to start"})
        if self.turn == 3:
            return Action("press_key", {"key": "Enter"}, {"note": "Enter to start"})
        keys = random.sample(KEYS, random.choice([1, 1, 2]))
        step = {"keys": keys, "duration_ms": random.choice([200, 400, 800]),
                "x": random.randrange(w), "y": random.randrange(h)}
        if random.random() < 0.3:
            step["buttons"] = ["left"]
        return Action("sequence", {"steps": [step]}, {"note": "random exploration"})
