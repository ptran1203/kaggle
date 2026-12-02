"""Prototype: the model WRITES a control policy while it plays (code-as-policy), no per-game code.

    python play.py --game off_line --agent agent_code.py --minutes 3

Loop: while the screen is changing (the game runs), a Python function `policy(scene)` chosen by the model steers on the
CPU every grid step; while it is static (menu, game over), the normal general agent (agent_lv) gets the game going again.
The model writes the first policy from a gameplay screenshot + the brief + measured blobs (lv/scene.py), and rewrites it
after every death with the outcome of the previous attempt (how long it survived).
"""
import io, math, os, re, sys, time, traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from agent_lv import Agent as BaseAgent  # noqa: E402  (general agent: starts games, handles menus)
from gga.protocol import Action  # noqa: E402
from lv import scene as S  # noqa: E402
from lv.backend import MANAGER, action_prefix, server_json  # noqa: E402

LOG = Path(os.environ.get("GGA_LOGDIR") or HERE / "logs") / "code_policies.log"   # Kaggle: the run folder (the dataset is read-only)
MIN_ATTEMPT_S = 2.0       # an attempt shorter than this is ignored
SETTLE_S = 1.5            # write / rewrite only from a frame this far into a running attempt (not a title screen)
SAFE = {k: __builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k)
        for k in ("abs", "min", "max", "sum", "len", "range", "sorted", "enumerate", "zip", "float", "int", "round",
                  "list", "dict", "tuple", "any", "all", "bool", "str", "reversed", "map", "filter")}
KEYS_OK = {"ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Space", "Enter", "Shift", "Control"} | set("abcdefghijklmnopqrstuvwxyz")

SYSTEM = """You write a Python control function for a real-time browser game. The function runs on the CPU every 0.2 seconds, so it must be fast and must never raise.

def policy(scene):
    # scene.w, scene.h: screenshot size in pixels
    # scene.blobs: list of dicts with keys name (colour word), cx, cy (centre, pixels, y grows downward), w, h, area,
    #              vx, vy (velocity in pixels per second, 0 if unknown)
    # scene.t: seconds since this attempt began
    # return: a list of keys to HOLD for the next 0.2 s, e.g. ['ArrowLeft'] or ['ArrowRight', 'ArrowUp'] or [] for none
    # allowed keys: ArrowLeft ArrowRight ArrowUp ArrowDown Space Enter Shift Control and single letters a-z

Rules: pure Python, no imports (math is available), no printing, no file or network access. Work out from the screenshot and the blob list which blob is the player and which are hazards, targets or guides, identify them in code by colour and position/size (blob lists change every frame; do not hard-code positions of moving things), then steer to reach the goal in the brief. Keep it under 60 lines. Output only the code."""


def compile_policy(code):
    ns = {}
    exec(compile(code, "<policy>", "exec"), {"__builtins__": SAFE, "math": math}, ns)
    return ns["policy"]


def ask_model(system, text, image):
    buf = io.BytesIO(); image.save(buf, "JPEG", quality=85)
    import base64
    b64 = base64.b64encode(buf.getvalue()).decode()
    prefix = action_prefix(system, text, MANAGER.marker, 1, lead="```python\ndef policy(scene):\n")
    r = server_json("/completion", dict(prompt=dict(prompt_string=prefix, multimodal_data=[b64]), temperature=0.2,
                                        n_predict=700, cache_prompt=False, stop=["```", "<|end_message|>"]), timeout=240)
    return "def policy(scene):\n" + r["content"].rstrip()


def log(msg):
    try:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with LOG.open("a", encoding="utf8") as f:
            f.write(msg + "\n")
    except OSError:
        pass
    print(msg, flush=True)


class Agent:
    def __init__(self):
        self.base = BaseAgent()
        self.pool = ThreadPoolExecutor(1)
        self.reset_game()

    def reset_game(self):
        self.key = None
        self.policy, self.code, self.pending = None, None, None
        self.history = []                      # (code, survived_seconds)
        self.prev_gray, self.motion = None, []
        self.alive, self.alive_since, self.static_n = False, None, 0
        self.prev_scene, self.prev_t = None, None
        self.errors = 0
        self.last_keys = []

    # -- screen state -----------------------------------------------------------------------------------
    def _alive(self, img, el):
        gray = np.asarray(img.convert("L").resize((80, 50)), dtype=np.float32)
        diff = 0.0 if self.prev_gray is None else float(np.abs(gray - self.prev_gray).mean())
        self.prev_gray = gray
        self.motion = (self.motion + [diff > 0.35])[-4:]
        moving = sum(self.motion) >= 2
        if moving:
            self.static_n = 0
            if not self.alive:
                self.alive, self.alive_since = True, el
        else:
            self.static_n += 1
            if self.alive and self.static_n >= 6:          # ~1.2 s without motion: the attempt ended
                survived = el - self.alive_since - 1.2
                self.alive = False
                if survived >= MIN_ATTEMPT_S:          # shorter blips are screen flicker, not attempts
                    self.on_death(survived)
        return self.alive

    def on_death(self, survived):
        if self.code:
            self.history.append((self.code, round(survived, 1)))
            log(f"[attempt {len(self.history)}] survived {survived:.1f}s")
        self.want_rewrite = True

    # -- policy writing ---------------------------------------------------------------------------------
    def _brief(self, info):
        return f"Game: {info.get('title') or 'unknown'}\nBrief: {info.get('description')}\nControls: {info.get('controls')}"

    def _request(self, info, img, scn):
        text = [self._brief(info), "Blobs measured now (pixel coordinates):", S.describe(scn)]
        if self.history:
            code, secs = max(self.history, key=lambda h: h[1])
            last = self.history[-1][1]
            text.append(f"Your best policy so far ran {secs} s before the attempt ended (the last attempt ran {last} s, "
                        f"{len(self.history)} attempts). The best one was:" + chr(10) + "```python" + chr(10) + code + chr(10) + "```")
            text.append("Write an improved version: fix what likely went wrong (wrong blob chosen as the player, wrong direction, too slow to avoid hazards).")
        else:
            text.append("Write the policy now.")
        small = img.copy(); small.thumbnail((768, 480))
        return self.pool.submit(ask_model, SYSTEM, "\n\n".join(text), small)

    def _poll(self):
        if self.pending is not None and self.pending.done():
            try:
                code = self.pending.result()
                fn = compile_policy(code)
                self.policy, self.code, self.errors = fn, code, 0
                log(f"[new policy #{len(self.history) + 1}]\n{code}\n")
            except Exception as e:
                log(f"[policy rejected] {repr(e)[:200]}")
            self.pending = None

    # -- Agent API --------------------------------------------------------------------------------------
    def step(self, obs, tools):
        info = obs.info
        key = info.get("game_id"), info.get("description")
        if key != self.key:
            self.reset_game(); self.key = key; self.want_rewrite = True
        img = Image.open(io.BytesIO(obs.image)).convert("RGB")
        el = obs.elapsed_s
        alive = self._alive(img, el)
        self._poll()
        dt = None if self.prev_t is None else el - self.prev_t
        scn = S.analyze(img, self.prev_scene, dt) if alive else None
        if alive:
            self.prev_scene, self.prev_t = scn, el
            if self.want_rewrite and self.pending is None and el - self.alive_since >= SETTLE_S:
                self.want_rewrite = False
                self.pending = self._request(info, img, scn)
        else:
            self.prev_scene, self.prev_t = None, None
        if alive and self.policy is not None:
            try:
                keys = self.policy(SimpleNamespace(w=scn["w"], h=scn["h"], blobs=scn["blobs"], t=el - self.alive_since))
                keys = [k for k in (keys or []) if k in KEYS_OK][:3]
                self.last_keys = keys
                a = Action("sequence", {"steps": [{"keys": keys, "duration_ms": 200}]})
                a.meta = {"mode": "code", "cmd": "hold " + "+".join(keys) if keys else "none", "notes": (self.code or "")[:300],
                          "reply": "", "frozen": 0}
                return a
            except Exception as e:
                self.errors += 1
                if self.errors in (1, 20):
                    log(f"[policy error] {repr(e)[:160]}")
        a = self.base.step(obs, tools)
        return a
