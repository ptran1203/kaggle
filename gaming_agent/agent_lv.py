"""Agent v2: the public 'explorer + planner/actor' agent (lightningv08 / QwenFN lineage) on a local Inkling-2-Mini.

    python play.py --game off_line --agent agent_lv.py --minutes 2

Same shape as the kernel's dispatcher, minus its scripted practice-game solvers: every game, practice or hidden,
goes through the general agent. A fresh general agent is built when a new game starts.
"""
import os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
# Local-hardware profile (RTX 3060 12GB, ~10x slower prefill than the 96GB eval card); Kaggle keeps the defaults.
if os.environ.get("GGA_PROFILE") != "kaggle":    # kaggle: RTX Pro 6000, keep the kernel's own defaults
    for k, v in {"GGA_IMG_SIDE": "512", "GGA_MAX_PLAN_AGE": "12", "GGA_PLAN_TOKENS": "160", "GGA_NP": "2"}.items():
        os.environ.setdefault(k, v)
from lv.backend import MANAGER  # noqa: E402
from lv.core import Agent as GeneralAgent  # noqa: E402


SOLVERS = os.environ.get("GGA_SOLVERS", "0") == "1"   # default OFF: submissions are the general agent only. 1 = scripted solvers for the 4 public games (reference runs only; they inflate the public LB and do nothing for the private one)


def specialist_for(game_id):
    """Scripted controllers for the 4 public practice games (credit headers in lv/solver_*.py); None for any other game."""
    if not SOLVERS:
        return None
    if game_id == "off_line":
        from lv.solver_off_line import Solver
    elif game_id == "blarglike":
        from lv.solver_blarglike import Solver
    elif game_id == "asteroid_capitalist":
        from lv.solver_arcade import ArcadeTracker as Solver
    elif game_id == "cavebots":
        from lv.solver_cavebots import CaveBuilder as Solver
    else:
        return None
    return Solver()


class Agent:
    def __init__(self):
        MANAGER.start()
        if os.environ.get("GGA_OCR") == "1":
            from lv import ocr
            ocr.load()      # load EasyOCR now so the first frame's text is ready in ~1 s, not ~20 s
        self.general, self.specialist, self.game_key, self.elapsed = None, None, None, -1

    def step(self, obs, tools):
        info = obs.info
        key = info.get("game_id"), info.get("description"), info.get("controls")
        if self.game_key != key or obs.elapsed_s < self.elapsed:
            if self.general is not None and self.general.pending is not None:
                self.general.pending[0].cancel()
            self.game_key = key
            self.specialist = specialist_for(info.get("game_id"))
            self.general = None if self.specialist is not None else GeneralAgent()
        self.elapsed = obs.elapsed_s
        if self.specialist is not None:
            action = self.specialist.step(obs, tools)
            action.meta = {"mode": "solver", "cmd": action.tool, "notes": "", "reply": "", "frozen": 0}
            return action
        action = self.general.step(obs, tools)
        g = self.general
        action.meta = {"mode": g.mode, "cmd": g.last_action, "notes": g.notes,
                       "reply": MANAGER.last_reply, "frozen": g.frozen}
        return action
