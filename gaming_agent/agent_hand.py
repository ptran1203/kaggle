"""Demo agent: hand-written code policies for the 4 public games (hand_policies.py), no model.

    python play.py --game blarglike --agent agent_hand.py --minutes 2 --headed

Every 200 ms: screenshot -> resize to 640x400 -> the game's policy (found by obs.info['game_id']) -> keys / mouse. One info line per second is printed.
"""
import io
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gga.protocol import Action  # noqa: E402
from hand_policies import POLICIES  # noqa: E402


class Agent:
    def __init__(self):
        self.game, self.policy, self.state, self.last_el, self.last_print = None, None, {}, -1.0, -9.0

    def _new_game(self, gid):
        cls = POLICIES.get(gid)
        self.game, self.policy, self.state = gid, (cls() if cls else None), {}
        print(f"[hand] game {gid}: {'policy ' + cls.__name__ if cls else 'NO POLICY, pressing nothing'}", flush=True)

    def step(self, obs, tools):
        gid = (obs.info or {}).get("game_id") or (obs.info or {}).get("title")
        if gid != self.game or obs.elapsed_s < self.last_el - 1.0:
            self._new_game(gid)
        self.last_el = obs.elapsed_s
        if self.policy is None:
            return Action("sequence", {"steps": [{"keys": [], "duration_ms": 200}]})
        px = np.asarray(Image.open(io.BytesIO(obs.image)).convert("RGB").resize((640, 400), Image.BILINEAR))
        res = self.policy.step(px, obs.elapsed_s, self.state)
        if obs.elapsed_s - self.last_print >= 1.0:
            self.last_print = obs.elapsed_s
            print(f"[hand {obs.elapsed_s:6.1f}s] {res['info']}  -> keys={res['keys']} buttons={res['buttons']}", flush=True)
        step = {"keys": res["keys"], "buttons": res["buttons"], "duration_ms": res["ms"]}
        if res["xy"] is not None:
            step["x"], step["y"] = int(res["xy"][0]), int(res["xy"][1])
        steps = [step]
        if res["ms"] < 200:
            steps.append({"keys": [], "buttons": [], "duration_ms": 200 - res["ms"]})
        return Action("sequence", {"steps": steps})
