"""UI-TARS-1.5-7B as the whole agent: screenshot -> "Thought / Action" -> one game input. No planner, no grammar, no notes.

    python play.py --game off_line --agent agent_uitars.py --minutes 2     (needs a llama-server with UI-TARS on :8891)

The model is a GUI agent: its action space is click / double-click / right-click / drag / hotkey / type / scroll / wait. We map
click-like actions to a click at the (rescaled) point, `hotkey` to a 0.2 s key hold, drag to a drag, everything else to `skip`.
The image is resized to 1120x700 (multiples of 28, the Qwen2.5-VL patch size) so the model's pixel coordinates map back by a fixed factor.
On Kaggle start the server with lv.kserver.start_server(model="uitars"); this agent does not start one.
"""
import base64, io, json, os, re, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from PIL import Image  # noqa: E402
from gga.protocol import Action  # noqa: E402
from lv.backend import TIMINGS, server_json  # noqa: E402

SIZE = (1120, 700)
KEYMAP = {"space": "Space", "enter": "Enter", "return": "Enter", "left": "ArrowLeft", "right": "ArrowRight", "up": "ArrowUp",
          "down": "ArrowDown", "esc": "Escape", "escape": "Escape", "tab": "Tab", "shift": "Shift", "ctrl": "Control",
          "control": "Control", "alt": "Alt"}
SYSTEM = """You are a GUI agent playing a real-time browser game. You are given a task and a screenshot. You need to perform the next action.

## Output Format
Thought: <one short sentence>
Action: <action>

## Action Space
click(start_box='(x,y)')
left_double(start_box='(x,y)')
right_single(start_box='(x,y)')
drag(start_box='(x1,y1)', end_box='(x2,y2)')
hotkey(key='')
type(content='')
scroll(start_box='(x,y)', direction='down or up or right or left')
wait()
finished()

## Note
- (x,y) are pixel coordinates in the screenshot. Keep Thought to one short sentence.
- The game keeps running while you think: act quickly, and prefer actions that make progress (start the game, move, shoot, collect, buy)."""


def parse(reply: str):
    """Model reply -> ('click'|'dbl'|'rclick'|'drag'|'key'|'skip', args)."""
    act = reply.split("Action:")[-1].strip()
    pts = [(int(a), int(b)) for a, b in re.findall(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)", act)]
    if act.startswith("click") and pts:
        return "click", pts[0]
    if act.startswith("left_double") and pts:
        return "dbl", pts[0]
    if act.startswith("right_single") and pts:
        return "rclick", pts[0]
    if act.startswith("drag") and len(pts) >= 2:
        return "drag", pts[:2]
    m = re.match(r"hotkey\(\s*key\s*=\s*['\"]([^'\"]+)['\"]", act)
    if m:
        keys = [KEYMAP.get(k.lower(), k.upper() if len(k) == 1 else k) for k in re.split(r"[ +]+", m.group(1).strip()) if k]
        keys = [k.lower() if len(k) == 1 else k for k in keys]
        return "key", keys[:3]
    return "skip", None


class Agent:
    def __init__(self):
        self.history = []

    def step(self, obs, tools):
        info = obs.info
        W, H = int(info.get("width", 1600)), int(info.get("height", 1000))
        img = Image.open(io.BytesIO(obs.image)).convert("RGB").resize(SIZE, Image.LANCZOS)
        buf = io.BytesIO(); img.save(buf, "JPEG", quality=85)
        url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        task = (f"Play the game '{info.get('title') or 'unknown'}' and get the highest score. {info.get('description') or ''} "
                f"Controls: {info.get('controls')}. Your last actions: {'; '.join(self.history[-3:]) or 'none'}.")
        body = dict(messages=[{"role": "system", "content": SYSTEM},
                              {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                                           {"type": "text", "text": "Task: " + task}]}],
                    temperature=0, max_tokens=120)
        t0 = time.time()
        try:
            reply = server_json("/v1/chat/completions", body, timeout=80)["choices"][0]["message"]["content"]
        except Exception as e:                                           # server hiccup: do nothing this step
            a = Action("skip", {}); a.meta = {"mode": "uitars", "cmd": "error " + repr(e)[:80], "notes": "", "reply": "", "frozen": 0}
            return a
        TIMINGS["uitars"].append(time.time() - t0)
        kind, arg = parse(reply)
        fx, fy = W / SIZE[0], H / SIZE[1]
        if kind in ("click", "dbl", "rclick"):
            x, y = int(arg[0] * fx), int(arg[1] * fy)
            button = "right" if kind == "rclick" else "left"
            steps = [{"keys": [], "buttons": [button], "x": x, "y": y, "duration_ms": 50}] * (2 if kind == "dbl" else 1)
            a = Action("sequence", {"steps": steps}); cmd = f"{kind} {x} {y}"
        elif kind == "drag":
            (x1, y1), (x2, y2) = arg
            a = Action("sequence", {"steps": [{"keys": [], "buttons": ["left"], "x": int(x1 * fx), "y": int(y1 * fy), "duration_ms": 80},
                                              {"keys": [], "buttons": ["left"], "x": int(x2 * fx), "y": int(y2 * fy), "duration_ms": 80}]})
            cmd = f"drag {int(x1 * fx)},{int(y1 * fy)} -> {int(x2 * fx)},{int(y2 * fy)}"
        elif kind == "key":
            a = Action("sequence", {"steps": [{"keys": arg, "duration_ms": 250}]}); cmd = "hold " + "+".join(arg)
        else:
            a = Action("skip", {}); cmd = "skip"
        self.history.append(cmd)
        a.meta = {"mode": "uitars", "cmd": cmd, "notes": "", "reply": reply.strip()[:400], "frozen": 0, "secs": round(time.time() - t0, 2)}
        return a
