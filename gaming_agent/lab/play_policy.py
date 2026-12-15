"""Offline player (lab/): plays a FIXED written policy file in the real game with no model at all (CPU only), so a policy can be scored. Run it with lab/run_lab.py.

    GGA_POLICY_FILE   the policy .py (def policy(scene): ...)
    GGA_VIEW_W        width the policy was written for: 640 (screen is shrunk to 640x400, aim scaled back) or 1600 (native)
    GGA_START         what starts / restarts the game while the screen is still, "key:Space" or "click:799,616" (evaluation tool: not part of any submission)
    GGA_LOGDIR        folder for fixed.log (attempt lengths, errors)
The policy runs every step while the screen moves; when it has been still for ~1.2 s the attempt is over and the start action is repeated every second.
Same sandbox and same scene builder as agent_code.py."""
import collections, io, math, os, sys, time
from pathlib import Path

import numpy as np
from PIL import Image

BLOBS = os.environ.get("GGA_CODE_BLOBS", "0") == "1"      # same switch as agent_code.py: 0 = the policy gets no blob list
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from gga.protocol import Action  # noqa: E402
from lv import policy_api as PA  # noqa: E402
from lv import scene as S1  # noqa: E402
from lv import scene2 as S2  # noqa: E402
S = S1 if os.environ.get("GGA_SCENE", "2") == "1" else S2          # the blob finder the live agent uses (agent_code.py: GGA_SCENE, default 2)

SAFE = {k: getattr(__builtins__, k) if not isinstance(__builtins__, dict) else __builtins__[k]
        for k in ("abs", "min", "max", "sum", "len", "range", "sorted", "enumerate", "zip", "float", "int", "round", "list", "dict", "tuple",
                  "any", "all", "bool", "str", "reversed", "map", "filter", "isinstance", "set", "divmod", "pow", "Exception", "ValueError", "TypeError", "KeyError", "IndexError", "ZeroDivisionError", "AttributeError")}
KEYS_OK = {"ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Space", "Enter", "Shift", "Control"} | set("abcdefghijklmnopqrstuvwxyz")
MOUSE = {"Mouse": "left", "RightMouse": "right"}
CANON = {k.lower(): k for k in sorted(KEYS_OK) + sorted(MOUSE)}
LOG = Path(os.environ.get("GGA_LOGDIR", ".")) / "fixed.log"


def log(msg):
    try:
        with LOG.open("a", encoding="utf8") as f:
            f.write(msg + "\n")
    except OSError:
        pass


def parse_out(res, w, h):
    aim = None
    if isinstance(res, tuple) and len(res) == 2 and isinstance(res[0], (list, tuple, str)) and res[0] != "handoff":
        res, aim = res
    if res is None:
        res = []
    if isinstance(res, str):
        res = [res]
    res = [CANON.get(k.lower(), k) if isinstance(k, str) else k for k in res]
    if any(k not in KEYS_OK and k not in MOUSE for k in res):
        raise ValueError(f"bad keys {str(res)[:80]}")
    buttons = [MOUSE[k] for k in res if k in MOUSE]
    keys = [k for k in res if k in KEYS_OK][:3]
    if aim is not None:
        aim = (max(0, min(w - 1, int(aim[0]))), max(0, min(h - 1, int(aim[1]))))
    return keys, buttons, aim


class Agent:
    def __init__(self):
        code = Path(os.environ["GGA_POLICY_FILE"]).read_text(encoding="utf-8-sig")
        env, ns = {"__builtins__": SAFE, "math": math, "np": PA.np_for_policy()}, {}
        cv = PA.cv2_for_policy()
        if cv is not None:
            env["cv2"] = cv
        exec(compile(code, "<policy>", "exec"), env)              # one namespace, as in agent_code.py
        self.fn = env["policy"]
        self.view_w = int(os.environ.get("GGA_VIEW_W", "640"))
        kind, _, arg = os.environ.get("GGA_START", "key:Space").partition(":")
        self.start = (kind, arg)
        self.reset()
        log(f"policy {os.environ['GGA_POLICY_FILE']} view {self.view_w} start {self.start}")

    def reset(self):
        self.prev_gray, self.motion, self.static_n = None, [], 0
        self.alive, self.alive_since, self.prev_scene, self.prev_t = False, None, None, None
        self.state, self.errors, self.last_press, self.steps, self.attempts = {}, 0, -1e9, 0, []
        self.frames = collections.deque(maxlen=4)                      # the 4 views before this one: scene.past_rgb / scene.diff

    def _alive(self, img, el):
        gray = np.asarray(img.convert("L").resize((320, 200)), dtype=np.float32)      # sensitive: off_line's playfield is a small part of the screen
        changed = 0 if self.prev_gray is None else int((np.abs(gray - self.prev_gray) > 30).sum())
        self.prev_gray = gray
        self.motion = (self.motion + [changed >= 2])[-4:]
        if sum(self.motion) >= 2:
            self.static_n = 0
            if not self.alive:
                self.alive, self.alive_since, self.state = True, el, {}
                self.prev_scene, self.prev_t = None, None
        else:
            self.static_n += 1
            if self.alive and self.static_n >= 6:
                self.alive = False
                self.attempts.append(round(el - self.alive_since - 1.2, 1))
                log(f"attempt {len(self.attempts)} survived {self.attempts[-1]} s (policy steps so far {self.steps}, hand-offs {getattr(self, 'handoffs', 0)}, errors {self.errors})")
        return self.alive

    def step(self, obs, tools):
        el = obs.elapsed_s
        if self.prev_t is not None and el < self.prev_t - 5:         # a new game episode
            self.reset()
        img = Image.open(io.BytesIO(obs.image)).convert("RGB")
        if self._alive(img, el):
            if self.view_w >= img.size[0]:
                view = img
            else:                                                   # the policy was written on recorded frames: play.py saves them resized (default filter) and re-encoded as JPEG quality 50
                small = img.resize((self.view_w, round(img.size[1] * self.view_w / img.size[0])))
                b = io.BytesIO(); small.save(b, "JPEG", quality=50)
                view = Image.open(io.BytesIO(b.getvalue())).convert("RGB")
            scale = img.size[0] / view.size[0]
            dt = None if self.prev_t is None else el - self.prev_t
            scn = S.analyze(view, self.prev_scene, dt)
            self.prev_scene, self.prev_t = scn, el
            try:
                past = list(self.frames)
                self.frames.append(view)
                sc_ = PA.PolicyScene(scn["w"], scn["h"], scn["blobs"] if BLOBS else [], el - self.alive_since, rgb=lambda v=view: np.asarray(v, dtype=np.uint8), state=self.state,
                                     past=lambda k, fr=past: np.asarray(fr[-k], dtype=np.uint8) if len(fr) >= k else None)
                out = self.fn(PA.PixelView(sc_) if os.environ.get("GGA_CODE_API", "pixels") == "pixels" else sc_)
                if out == "handoff" or (isinstance(out, tuple) and len(out) == 2 and out[0] == "handoff"):
                    self.handoffs = getattr(self, "handoffs", 0) + 1       # the live controller would give the screen to the general agent; here: press nothing
                    if self.handoffs in (1, 100):
                        log(f"handoff #{self.handoffs}: {out}")
                    out = []
                keys, buttons, aim = parse_out(out, scn["w"], scn["h"])
                self.steps += 1
                if os.environ.get("GGA_SEEN_LOG"):                       # what the policy reported seeing (scene.state['seen']) and pressed, one line per step: for the video with boxes
                    import json
                    sn = self.state.get("seen")
                    with (Path(os.environ.get("GGA_LOGDIR", ".")) / "seen.jsonl").open("a", encoding="utf8") as f:
                        f.write(json.dumps({"el": round(el, 2), "w": scn["w"], "h": scn["h"], "seen": sn if isinstance(sn, dict) else None, "keys": keys, "buttons": buttons, "aim": aim}, default=lambda o: float(o) if hasattr(o, "__float__") else str(o)) + "\n")
                if os.environ.get("GGA_TRACE") and self.steps <= 120:                  # what the policy saw and pressed, and the frame it saw (every 6th step)
                    d = Path(os.environ.get("GGA_LOGDIR", ".")) / "trace"; d.mkdir(exist_ok=True)
                    top = sorted(scn["blobs"], key=lambda b: -b["area"])[:6]
                    with (d / "trace.txt").open("a", encoding="utf8") as f:
                        f.write(f"step {self.steps} t={el - self.alive_since:.1f} keys={keys} aim={aim} blobs={len(scn['blobs'])} top=" + "; ".join(f"{b['name']}({b['cx']},{b['cy']}) {b['w']}x{b['h']} v=({b['vx']},{b['vy']})" for b in top) + "\n")
                    if self.steps % 6 == 1:
                        view.save(d / f"step{self.steps:03d}.jpg", quality=85)
                st = {"keys": keys, "buttons": buttons, "duration_ms": 200}
                if aim:
                    st["x"], st["y"] = min(img.size[0] - 1, round(aim[0] * scale)), min(img.size[1] - 1, round(aim[1] * scale))
                a = Action("sequence", {"steps": [st]})
                a.meta = {"mode": "code", "cmd": "hold " + "+".join(keys + [b.title() + "Mouse" for b in buttons]) + (f" @{st['x']},{st['y']}" if aim else ""), "reply": "", "notes": "", "frozen": 0}
                return a
            except Exception as e:
                self.errors += 1
                if self.errors in (1, 50):
                    log(f"policy error {repr(e)[:160]}")
        self.prev_t = el
        if el - self.last_press >= 1.0 and not self.alive:
            self.last_press = el
            kind, arg = self.start
            if kind == "click":
                x, y = [int(v) for v in arg.split(",")]
                a = Action("click", {"x": x, "y": y})
            else:
                a = Action("sequence", {"steps": [{"keys": [arg], "duration_ms": 200}]})
            a.meta = {"mode": "start", "cmd": f"{kind} {arg}", "reply": "", "notes": "", "frozen": 0}
            return a
        a = Action("sequence", {"steps": [{"keys": [], "duration_ms": 200}]})
        a.meta = {"mode": "wait", "cmd": "none", "reply": "", "notes": "", "frozen": 0}
        return a
