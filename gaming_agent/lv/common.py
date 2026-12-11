"""Small things both the actor and the coach (and the loop in core.py) use."""
import hashlib
import os

import numpy as np

from lv.backend import MANAGER

COACH = os.environ.get('GGA_COACH', '1') == '1'     # coach mode: the planner keeps a journal of cause -> effect -> why, thinks longer, its notes outlive slow replies


def T(key):
    return MANAGER.timing[key]


def _result(e):
    base = e.get('result') or ('?' if e['change'] is None else f"{100 * e['change']:.1f}% of the screen changed")
    return base + (' | ' + e['click'] if e.get('click') else '')            # GGA_CLICKINFO: what the clicked spot was


def _screen_key(small):
    q = (small[::6, ::6] * 7).astype(np.uint8)   # coarse: robust to small HUD/timer changes
    return hashlib.md5(q.tobytes()).hexdigest()[:12]
