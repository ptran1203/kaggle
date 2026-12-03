"""Pace probe (no model): get the game going, then measure how much the screen changes by itself and in response to input.

    python play.py --game off_line --agent agent_pace.py --minutes 0.5 --no-frames
    python agent_pace.py runs/<run>/steps.js        -> prints the pace numbers

activity  = % of pixels (downscaled grey) that change per second while we press nothing (the game moving on its own)
response  = % of pixels that change in the second after a key press / click, minus the activity (what our input moves)
Phases by game time: start (Enter, Space, centre click until the screen moves a lot), idle 3 s, then 4 arrow keys, then a click.
"""
import io, json, sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "data"))
from gga.protocol import Action  # noqa: E402

START = [["Enter"], ["Space"], "click", ["Enter"], ["Space"], "click"]
PROBES = [["ArrowLeft"], ["ArrowRight"], ["ArrowUp"], ["ArrowDown"], "click"]


def small(jpg):
    return np.asarray(Image.open(io.BytesIO(jpg)).convert("L").resize((160, 100)), dtype=np.int16)


class Agent:
    def __init__(self):
        self.prev, self.t0 = None, None
        self.phase, self.phase_t, self.i = "start", 0.0, 0
        self.rec = {"idle": [], "probe": [], "start": []}
        self.done = False

    def step(self, obs, tools):
        el = float(obs.elapsed_s or 0.0)
        g = small(obs.image)
        change = 0.0 if self.prev is None else float((np.abs(g - self.prev) > 25).mean() * 100)
        self.prev = g
        act, cmd = None, self.phase
        if self.phase == "start":
            self.rec["start"].append(change)
            if len(self.rec["start"]) > 3 and (max(self.rec["start"][-3:]) > 3 or self.i >= len(START)):
                self.phase, self.phase_t, self.i = "idle", el, 0
            elif len(self.rec["start"]) % 3 == 0:                 # one start input every ~0.6 s
                act = START[self.i % len(START)]
                self.i += 1
        elif self.phase == "idle":
            self.rec["idle"].append(change)
            if el - self.phase_t > 3:
                self.phase, self.phase_t, self.i = "probe", el, 0
        elif self.phase == "probe":
            k = int((el - self.phase_t) / 1.0)                     # one probe per second: the press, then 0.8 s of watching
            if k >= len(PROBES):
                self.phase = "done"
            else:
                if k == self.i:
                    act = PROBES[k]
                    self.i += 1
                self.rec["probe"].append((k, change))
        a = self._act(act) if act else Action("skip", {})
        a.meta = {"mode": "pace", "cmd": f"{cmd} {act}", "change": round(change, 2), "notes": "", "reply": "", "frozen": 0}
        return a

    def _act(self, act):
        if act == "click":
            return Action("sequence", {"steps": [{"keys": [], "buttons": ["left"], "x": 800, "y": 500, "duration_ms": 60}]})
        return Action("sequence", {"steps": [{"keys": act, "duration_ms": 120}, {"keys": [], "duration_ms": 0}]})


def report(path):
    t = Path(path).read_text(encoding="utf-8")
    steps = json.loads(t[t.index("const STEPS=") + 12:t.rindex("]") + 1])
    rows = [(s["t"], (s.get("meta") or {}).get("mode"), (s.get("meta") or {}).get("cmd", ""), (s.get("meta") or {}).get("change")) for s in steps if s.get("meta")]
    idle = [c for _, m, cmd, c in rows if cmd.startswith("idle") and c is not None]
    probe = [c for _, m, cmd, c in rows if cmd.startswith("probe") and c is not None]
    start = [c for _, m, cmd, c in rows if cmd.startswith("start") and c is not None]
    ticks = 5.0                                                   # decisions per second (200 ms ticks)
    act = np.mean(idle) * ticks if idle else float("nan")
    resp = (np.mean(probe) * ticks - act) if probe else float("nan")
    print(f"start ticks {len(start)} (max change {max(start) if start else 0:.1f}%)  activity {act:.1f} %px/s over {len(idle)} ticks  "
          f"response {resp:+.1f} %px/s over {len(probe)} ticks")


if __name__ == "__main__":
    report(sys.argv[1])
