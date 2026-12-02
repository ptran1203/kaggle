"""Prototype: the model WRITES a control policy while it plays (code-as-policy), no per-game code.

    python play.py --game off_line --agent agent_code.py --minutes 3

Loop: while the screen is changing (the game runs), a Python function `policy(scene)` chosen by the model steers on the
CPU every grid step; while it is static (menu, game over), the normal general agent (agent_lv) gets the game going again.
The model writes the first policy from a gameplay screenshot + the brief + measured blobs (lv/scene.py), and rewrites it
after every death with the outcome of the previous attempt (how long it survived).
"""
import collections, io, math, os, random, re, sys, time, traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from agent_lv import Agent as BaseAgent  # noqa: E402  (general agent: starts games, handles menus)
from gga.protocol import Action  # noqa: E402
from lv import core as C  # noqa: E402
from lv import scene as S  # noqa: E402
from lv.backend import MANAGER, action_prefix, server_json  # noqa: E402

LOG = Path(os.environ.get("GGA_LOGDIR") or HERE / "logs") / "code_policies.log"   # Kaggle: the run folder (the dataset is read-only)
MIN_ATTEMPT_S = 2.0       # an attempt shorter than this is ignored
SETTLE_S = 1.5            # write / rewrite only from a frame this far into a running attempt (not a title screen)
SAFE = {k: __builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k)
        for k in ("abs", "min", "max", "sum", "len", "range", "sorted", "enumerate", "zip", "float", "int", "round",
                  "list", "dict", "tuple", "any", "all", "bool", "str", "reversed", "map", "filter")}
# Arms: strategies the agent can play in one attempt. GGA_ARMS="plain,see,code" lets it sample among them per game;
# a single name fixes the strategy. Each arm sets knobs on lv.core before the attempt; "code" plays the written policy.
ARM_KNOBS = {"general": {}, "plain": {"SEE": False}, "see": {"SEE": True}, "code": {}}
ARMS = [a for a in os.environ.get("GGA_ARMS", "code").replace(" ", "").split(",") if a in ARM_KNOBS] or ["code"]
ARM_TEMP = 0.5            # softmax temperature on the arms' mean survival (relative to the best arm)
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
                                        n_predict=1400, cache_prompt=False, stop=["```", "<|end_message|>"]), timeout=240)
    return "def policy(scene):\n" + r["content"].rstrip()


def self_check(fn, trace, first_try):
    """Run a compiled policy on recorded scenes. Returns None if fine, else a sentence telling the model what is wrong."""
    outs, t0 = [], time.time()
    for scn in trace:
        try:
            keys = fn(SimpleNamespace(w=scn["w"], h=scn["h"], blobs=scn["blobs"], t=1.0))
        except Exception as e:
            return f"it raised {repr(e)[:120]} on a recorded scene"
        if not isinstance(keys, (list, tuple)) or any(k not in KEYS_OK for k in keys):
            return f"it returned {str(keys)[:80]}, which is not a list of allowed key names"
        outs.append(tuple(keys))
    if time.time() - t0 > 0.5:
        return "it is too slow (must take a few milliseconds per call)"
    if first_try and len(outs) >= 8 and len(set(outs)) == 1:
        return f"it returns the same keys {list(outs[0])} for every recorded scene, so it does not react to the objects"
    return None


def write_policy(text, image, trace, tries=3):
    """Ask the model for a policy; if it does not compile or fails the self-check, show it the error and ask again."""
    msg = text
    for i in range(tries):
        code = ask_model(SYSTEM, msg, image)
        try:
            fn = compile_policy(code)
            problem = self_check(fn, trace, i == 0)
        except Exception as e:
            problem = f"it does not compile: {repr(e)[:160]}"
        if problem is None:
            return code, fn, i
        log(f"[policy try {i + 1} failed] {problem}")
        nl = chr(10)
        msg = (text + nl + nl + "Your previous answer:" + nl + "```python" + nl + code + nl + "```" + nl
               + f"Problem: {problem}." + nl + "Write the complete corrected function, kept short (under 50 lines).")
    raise ValueError(problem)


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
        self.trace = []                        # recent scenes, used to self-check new policies
        self.errors = 0
        self.last_keys = []
        self.stats = {a: [] for a in ARMS}     # survival seconds per attempt, per arm
        self.arm = ARMS[0]
        self.used_policy = False
        self.attempts, self.ops = [], collections.Counter()   # memory: one record per finished attempt
        C.MEMORY = ""
        self.rng = random.Random(0)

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
                self.start_attempt()
        else:
            self.static_n += 1
            if self.alive and self.static_n >= 6:          # ~1.2 s without motion: the attempt ended
                survived = el - self.alive_since - 1.2
                self.alive = False
                if survived >= MIN_ATTEMPT_S:          # shorter blips are screen flicker, not attempts
                    self.on_death(survived)
        return self.alive

    def pick_arm(self):
        """Every arm once, then sample by softmax of mean survival (relative to the best arm): good arms get most
        attempts, the others keep a share. Score is the best single attempt, so trying the others costs little."""
        untried = [a for a in ARMS if not self.stats[a]]
        if untried:
            return untried[0]
        means = {a: sum(v) / len(v) for a, v in self.stats.items()}
        top = max(means.values()) or 1.0
        return self.rng.choices(ARMS, [math.exp(means[a] / top / ARM_TEMP) for a in ARMS])[0]

    def start_attempt(self):
        self.arm = self.pick_arm()
        self.used_policy = False
        self.ops = collections.Counter()
        for k, v in ARM_KNOBS[self.arm].items():
            setattr(C, k, v)

    def note_cmd(self, cmd):
        """Count what this attempt played (verb + key; waits and start taps left out) for the attempt memory."""
        for part in re.split(r"[;|]", re.sub(r"^\[[\w+]+\]\s*", "", cmd or "")):
            w = part.split()
            if not w or w[0] in ("wait", "skip", "continue", "none"):
                continue
            key = " ".join(w[:2]) if w[0] in ("hold", "tap", "press", "key") else w[0]
            if key not in ("tap Space", "tap Enter"):
                self.ops[key] += 1

    def remember(self, arm, survived):
        """Memory shown to the planner and the actor: what each recent attempt did and how long it lasted."""
        top = ", ".join(f"{k} x{n}" for k, n in self.ops.most_common(3)) or "nothing much"
        self.attempts.append(dict(n=len(self.attempts) + 1, arm=arm, secs=round(survived, 1), ops=top))
        best = max(self.attempts, key=lambda a: a["secs"])
        rows = [f"  #{a['n']} ({a['arm']}): survived {a['secs']}s, mostly {a['ops']}" for a in self.attempts[-8:]]
        C.MEMORY = ("Earlier attempts in this game (survival time is the progress measure):" + chr(10) + chr(10).join(rows) + chr(10)
                    + f"Best so far: #{best['n']} ({best['secs']}s). Do more of what the best attempt did and change what the short attempts did.")

    def on_death(self, survived):
        if self.arm == "code" and not self.used_policy:        # no policy was ready: the general agent played, do not credit "code"
            log(f"[attempt] arm=code had no policy yet, survived {survived:.1f}s (not counted)")
            self.remember("general", survived)
            return
        self.remember(self.arm, survived)
        self.stats[self.arm].append(round(survived, 1))
        summary = {a: f"{len(v)}x mean {sum(v) / len(v):.1f}s" for a, v in self.stats.items() if v}
        if self.arm == "code" and self.code:
            self.history.append((self.code, round(survived, 1)))
        log(f"[attempt] arm={self.arm} survived {survived:.1f}s | {summary}")
        if self.arm == "code":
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
        return self.pool.submit(write_policy, "\n\n".join(text), small, list(self.trace))

    def _poll(self):
        if self.pending is not None and self.pending.done():
            try:
                code, fn, tries = self.pending.result()
                self.policy, self.code, self.errors = fn, code, 0
                log(f"[new policy #{len(self.history) + 1}, accepted after {tries + 1} tries]\n{code}\n")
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
            self.trace = (self.trace + [scn])[-60:]
            if self.arm == "code" and self.want_rewrite and self.pending is None and el - self.alive_since >= SETTLE_S:
                self.want_rewrite = False
                self.pending = self._request(info, img, scn)
        else:
            self.prev_scene, self.prev_t = None, None
        if alive and self.arm == "code" and self.policy is not None:
            try:
                keys = self.policy(SimpleNamespace(w=scn["w"], h=scn["h"], blobs=scn["blobs"], t=el - self.alive_since))
                keys = [k for k in (keys or []) if k in KEYS_OK][:3]
                self.last_keys = keys
                self.used_policy = True
                self.note_cmd("hold " + "+".join(keys) if keys else "none")
                a = Action("sequence", {"steps": [{"keys": keys, "duration_ms": 200}]})
                a.meta = {"arm": "code", "mode": "code", "cmd": "hold " + "+".join(keys) if keys else "none", "notes": (self.code or "")[:300],
                          "reply": "", "frozen": 0}
                return a
            except Exception as e:
                self.errors += 1
                if self.errors in (1, 20):
                    log(f"[policy error] {repr(e)[:160]}")
        a = self.base.step(obs, tools)
        m = getattr(a, "meta", None) or {}
        if self.alive:
            self.note_cmd(str(m.get("cmd") or ""))
        m["arm"] = self.arm
        a.meta = m
        return a
