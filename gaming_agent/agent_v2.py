"""Agent v2 (clean rebuild): player + analyst + independent reviewer around a workspace of notes. See lv/v2.py.

    python play.py --game blarglike --agent agent_v2.py --minutes 2
"""
import os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
if os.environ.get("GGA_PROFILE") != "kaggle":    # local RTX 3060 profile; Kaggle keeps the defaults
    for k, v in {"GGA_IMG_SIDE": "512", "GGA_NP": "2"}.items():
        os.environ.setdefault(k, v)
os.environ.setdefault("GGA_SEE_FORM", "v2fields")      # the player's SEE line has fixed fields (SCREEN / ME / GOAL / HURT / SO / EXPECT), forced by a grammar (lv/see_forms.py)
from lv.backend import MANAGER  # noqa: E402
from lv.v2 import Agent as _Agent  # noqa: E402


class Agent:
    def __init__(self):
        MANAGER.start()
        self.inner = _Agent()

    def step(self, obs, tools):
        return self.inner.step(obs, tools)
