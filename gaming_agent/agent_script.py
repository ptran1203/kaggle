"""Prototype of the hybrid idea, control layer only: read the screen as a structure (player, line, hazards, pickups found by
colour), then a small rule acts on that structure every tick, with no model call. Roles (which colour is what) are hand-set
for off_line here; in the full idea the VLM would name them once.

    python play.py --game off_line --agent agent_script.py --minutes 5 --no-frames
"""
import io, os, sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gga.protocol import Action  # noqa: E402

COLOURS = {"player": (0, 0, 0), "line": (154, 205, 50), "line_off": (106, 90, 205), "hazard": (255, 165, 0), "pickup": (30, 144, 255)}
TOL = 45          # colour distance for a pixel to count as that role
HZ_ROWS = int(os.environ.get('HZ_ROWS', 100))
HZ_HALF = int(os.environ.get('HZ_HALF', 20))
DEAD_PX = 5       # steer only when the player is further than this from the line (screen px)


def find(a, role):
    d = np.abs(a - np.array(COLOURS[role], dtype=np.int16)).sum(axis=2)
    return d < TOL


class Agent:
    def __init__(self):
        self.last_el, self.lost, self.prev, self.still, self.n = 0.0, 0, None, 0, 0

    def step(self, obs, tools):
        el = float(getattr(obs, "elapsed_s", 0.0) or 0.0)
        if el < self.last_el - 0.5:
            self.lost = 0
        self.last_el = el
        im = Image.open(io.BytesIO(obs.image)).convert("RGB")
        if os.environ.get("SAVE_DIR") and self.n % 10 == 0 and self.n < 120:
            im.save(os.environ["SAVE_DIR"] + f"/raw_{self.n:03d}.png")
        self.n += 1
        a = np.asarray(im, dtype=np.int16)
        H, W = a.shape[:2]
        line = find(a, "line") | find(a, "line_off")                  # the line is green on it, slate-blue when the player is off it
        if line.sum(axis=0).max() < 300:                   # no line drawn: title / game-over screen -> Space (a Space while playing would restart)
            self.lost += 1
            return self._act(["Space"] if self.lost % 2 else [], 60, "start", {"lost": self.lost})
        self.lost = 0
        lys, lxs = np.nonzero(line)
        top, bottom = int(lys.min()), int(lys.max())
        lx0 = float(np.median(lxs))
        py = bottom - 0.12 * (bottom - top)    # the player sits near the bottom of the field
        body = (find(a, "player") | find(a, "pickup"))[int(py) - 25:int(py) + 25]      # black block with a blue health strip
        ys, xs = np.nonzero(body)
        if len(xs) < 40:
            return self._act([], 0, "no player", {})
        px = float(np.median(xs))
        hz = find(a, "hazard")[max(0, int(py) - HZ_ROWS):int(py) + 12]          # hazards in the corridor above the player
        hxs = np.nonzero(hz)[1]
        target = lx0
        for off in (0, -34, 34, -68, 68):                 # the free spot closest to the line
            if not (np.abs(hxs - (lx0 + off)) < HZ_HALF).sum() > 12:
                target = lx0 + off
                break
        dx = px - target
        if abs(dx) <= DEAD_PX:
            return self._act([], 0, f"hold dx={dx:.0f}", {"px": px, "line": lx0})
        ms = int(min(200, max(20, abs(dx) * 4.2)))                           # the block moves ~4 px per 60 Hz frame
        return self._act(["ArrowLeft" if dx > 0 else "ArrowRight"], ms, f"{'dodge' if target != lx0 else 'steer'} dx={dx:.0f}", {"px": px, "line": lx0})

    def _act(self, keys, ms, cmd, extra):
        keys = ["Space" if k == " " else k for k in keys]
        a = Action("sequence", {"steps": [{"keys": keys, "duration_ms": ms}, {"keys": [], "duration_ms": 0}]}) if keys else Action("skip", {})
        a.meta = {"mode": "script", "cmd": cmd + " " + "+".join(keys), "notes": "", "reply": "", "frozen": 0, **extra}
        return a
