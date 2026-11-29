"""Agent v1: fast actor (small VLM) + death-triggered reflection notes.

Each decision: screenshot (0-999 grid overlay) + brief + recent inputs and how much the screen
changed + notes -> ONE line in a tiny command language -> a timed `sequence` program that runs to
its end (we answer `skip` meanwhile). When the screen changes drastically (death, level, menu) a
second short call writes a one-sentence note that later prompts see.

Command language (coordinates on a 0-999 grid):
  click X Y | move X Y | tap KEY [N] | hold KEY[+KEY...][+Mouse X Y] [MS] | wait MS ; chain with ';'
Contract: data/submission/agent.py docstring. Model is swappable via MODEL_ID.
"""
import io
import os
import re
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from gga.protocol import Action, valid_key, normalize_key, validate

MODEL_ID = os.environ.get("GGA_MODEL", "Qwen/Qwen2.5-VL-3B-Instruct")   # e.g. Qwen/Qwen2.5-VL-7B-Instruct (4-bit)
IMG_W, IMG_H = 640, 400
MAX_PROGRAM_MS = 1500          # a program runs to its end up to this long
CHANGE_BIG = 40.0              # % of pixels changed that counts as "something big happened"
REFLECT_GAP_S = 6.0            # min game seconds between reflections
EXPLORE_HIT = 12.0             # % of screen changed by a probe input = it did something real
RETRY_GAP_S = 20.0             # min game seconds between explorer re-runs

RULES = """You play a real-time browser game from screenshots. The game keeps running while you think, so answer fast.
Goal: the highest score described in the brief. Menus/start/game-over screens: start or restart the game first.
Coordinates are on a 0-999 grid drawn faintly over the image (x left->right, y top->bottom).
Reply with ONE line of commands separated by ';' and nothing else:
  click X Y          left click
  move X Y           move the pointer (aim/hover)
  tap KEY [N]        press a key once (or N times); keys: w a s d ArrowUp ArrowDown ArrowLeft ArrowRight Space Enter r q e
  hold KEYS [MS]     hold keys together for MS (default 500), e.g. hold ArrowRight+Space 400
  hold KEYS+Mouse X Y [MS]   same, plus left mouse button down with the pointer at X Y (aim and fire)
  wait MS            do nothing
Look carefully at the screen and choose commands that fit what you see now (use the Controls in the brief). Never repeat a command that changed nothing."""


class Backend:
    def __init__(self, model_id=MODEL_ID):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_id)
        kw = {}
        if "7B" in model_id or os.environ.get("GGA_4BIT"):      # 7B bf16 does not fit 12 GB
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4")
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, device_map="cuda", **kw).eval()

    def generate(self, images, system, user, max_new=28):
        content = [{"type": "image"} for _ in images] + [{"type": "text", "text": user}]
        messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
        text = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=images, return_tensors="pt").to(self.model.device)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new, do_sample=True, temperature=0.6, top_p=0.9)
        return self.processor.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def grid_image(jpeg: bytes, size=(IMG_W, IMG_H), grid=True) -> Image.Image:
    im = Image.open(io.BytesIO(jpeg)).convert("RGB").resize(size)
    if not grid:
        return im
    ov = Image.new("RGBA", size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    for v in range(100, 1000, 100):
        x, y = v * size[0] // 1000, v * size[1] // 1000
        d.line([(x, 0), (x, size[1])], fill=(255, 0, 255, 45))
        d.line([(0, y), (size[0], y)], fill=(255, 0, 255, 45))
        d.text((x + 2, 2), str(v), fill=(255, 0, 255, 140))
        d.text((2, y + 1), str(v), fill=(255, 0, 255, 140))
    return Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB")


def small_gray(jpeg: bytes):
    return np.asarray(Image.open(io.BytesIO(jpeg)).convert("L").resize((96, 60)), dtype=np.int16)


def change_pct(a, b) -> float:
    return float((np.abs(a - b) > 24).mean() * 100)


def ui_blobs(jpeg: bytes, k=4):
    """Generic click candidates (0-999 grid): compact, edge-rich regions that look like buttons or
    widgets. No text or game knowledge needed."""
    g = np.asarray(Image.open(io.BytesIO(jpeg)).convert("L").resize((400, 250)))
    e = cv2.dilate(cv2.Canny(g, 60, 160), np.ones((5, 9), np.uint8))
    cnts, _ = cv2.findContours(e, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    scored = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if 20 <= w <= 200 and 8 <= h <= 60 and 1.3 <= w / h <= 12:
            scored.append((cv2.contourArea(c) / (w * h) * min(w * h, 4000), x + w // 2, y + h // 2))
    scored.sort(reverse=True)
    out = []
    for _, cx, cy in scored:
        pt = (cx * 999 // 399, cy * 999 // 249)
        if all(abs(pt[0] - q[0]) + abs(pt[1] - q[1]) > 80 for q in out):
            out.append(pt)
        if len(out) == k:
            break
    return out


def _xy(x, y, w, h):
    return min(max(int(float(x)), 0), 999) * (w - 1) // 999, min(max(int(float(y)), 0), 999) * (h - 1) // 999


def compile_commands(line: str, w: int, h: int):
    """One reply line -> (sequence steps, total_ms). Raises ValueError on garbage."""
    steps = []
    for cmd in [c.strip() for c in re.split(r"[;|]", line) if c.strip()]:
        p = cmd.replace(",", " ").split()
        op, args = p[0].lower(), p[1:]
        if op in ("click", "move"):
            x, y = _xy(args[0], args[1], w, h)
            steps.append({"keys": [], "x": x, "y": y, "duration_ms": 40})
            if op == "click":
                steps += [{"keys": [], "buttons": ["left"], "x": x, "y": y, "duration_ms": 80},
                          {"keys": [], "x": x, "y": y, "duration_ms": 0}]
        elif op == "tap":
            key = normalize_key(args[0])
            if not valid_key(key):
                raise ValueError(f"bad key {args[0]}")
            for _ in range(min(int(args[1]) if len(args) > 1 else 1, 10)):
                steps += [{"keys": [key], "duration_ms": 80}, {"keys": [], "duration_ms": 80}]
        elif op == "hold":
            parts, mouse = args[0].split("+"), None
            keys = []
            for k in parts:
                if k.lower() == "mouse":
                    continue
                if not valid_key(normalize_key(k)):
                    raise ValueError(f"bad key {k}")
                keys.append(normalize_key(k))
            rest = args[1:]
            step = {"keys": keys[:8]}
            if any(k.lower() == "mouse" for k in parts):
                x, y = _xy(rest[0], rest[1], w, h)
                step.update(buttons=["left"], x=x, y=y)
                rest = rest[2:]
            step["duration_ms"] = min(int(float(rest[0])) if rest else 500, 3000)
            steps.append(step)
        elif op == "wait":
            steps.append({"keys": [], "duration_ms": min(int(float(args[0])), 3000)})
        else:
            raise ValueError(f"unknown command {op}")
    if not steps:
        raise ValueError("empty")
    return steps[:200], sum(s["duration_ms"] for s in steps)


class Agent:
    def __init__(self):
        self.backend = Backend()
        self.reset()

    def reset(self):
        self.turn = 0
        self.last_elapsed = float("inf")
        self.busy_until = 0.0
        self.notes = []            # reflection notes (one sentence each)
        self.recent = []           # (t, command, change % while it ran)
        self.prev_gray = None      # frame at the last model call
        self.prev_jpeg = None
        self.last_cmd = None
        self.last_reflect = -99.0
        self.last_gray = None
        self.queue = None          # explorer probes still to try (command lines)
        self.probing = None        # (command, frame before) of the probe being judged
        self.last_retry = -99.0

    def build_queue(self, jpeg):
        return (["tap Space", "tap Enter", "click 500 500"]
                + [f"click {x} {y}" for x, y in ui_blobs(jpeg)] + ["tap ArrowUp"])

    def run_cmd(self, line, w, h, meta):
        steps, total = compile_commands(line, w, h)
        return Action("sequence", validate("sequence", {"steps": steps}, w, h), meta)

    def step(self, obs, tools):
        if obs.elapsed_s < self.last_elapsed or (obs.elapsed_s == self.last_elapsed and not obs.last_action):
            self.reset()
        self.last_elapsed = obs.elapsed_s
        self.turn += 1
        w, h = obs.info["width"], obs.info["height"]
        t = obs.elapsed_s
        gray = small_gray(obs.image)
        jump = change_pct(self.last_gray, gray) if self.last_gray is not None else 0.0
        self.last_gray = gray

        # explorer: generic probes (no model, no game knowledge); stop when one changes the screen
        if self.queue is None:
            self.queue = self.build_queue(obs.image)
        if self.probing:
            cmd, before = self.probing
            self.probing = None
            ch = change_pct(before, gray)
            if ch >= EXPLORE_HIT:
                self.queue = []
                self.notes = (self.notes + [f"t={t:.0f}s a start probe changed the screen {ch:.0f}%: the game was probably started, now play it"])[-4:]
        if self.queue:
            cmd = self.queue.pop(0)
            self.probing = (cmd, gray)
            try:
                return self.run_cmd(cmd, w, h, {"explore": cmd})
            except Exception:
                self.probing = None

        big = jump >= CHANGE_BIG
        if t < self.busy_until and not big:
            return Action("skip")

        t0 = time.time()
        meta = {}
        # close the books on the previous command: how much did the screen change while it ran?
        if self.last_cmd is not None and self.prev_gray is not None:
            self.recent.append((self.last_cmd_t, self.last_cmd, change_pct(self.prev_gray, gray)))
            self.recent = self.recent[-4:]
        if (len(self.recent) >= 3 and all(r[2] < 0.5 for r in self.recent[-3:])
                and t - self.last_retry >= RETRY_GAP_S):
            self.last_retry = t
            self.queue = self.build_queue(obs.image)
            self.recent = []
            self.busy_until = 0.0
            return Action("skip", {}, {"stuck": "re-running explorer"})
        # death/level/menu: write a one-sentence note
        if big and t - self.last_reflect >= REFLECT_GAP_S and self.prev_jpeg is not None:
            self.last_reflect = t
            note = self.reflect(obs)
            if note:
                self.notes = (self.notes + [f"t={t:.0f}s {note}"])[-4:]
                meta["reflection"] = note

        brief = f"Brief: {obs.info['description']}\nControls: {obs.info['controls']}\n"
        brief += f"Game time: {t:.0f} s played, {obs.info.get('remaining_s', 0):.0f} s left.\n"
        if self.notes:
            brief += "NOTES from earlier in this game:\n- " + "\n- ".join(self.notes) + "\n"
        if self.recent:
            brief += "Recent inputs (oldest first):\n"
            for rt, cmd, ch in self.recent:
                brief += f"- t={rt:.0f}s {cmd} -> screen changed {ch:.0f}%\n"
            if self.recent[-1][2] < 0.5:
                brief += "WARNING: the last input changed nothing. Try something different.\n"
        brief += "Your commands:"
        reply = self.backend.generate([grid_image(obs.image)], RULES, brief).strip().splitlines()
        line = reply[0] if reply else ""
        self.prev_gray, self.prev_jpeg = gray, obs.image
        self.last_cmd, self.last_cmd_t = line[:80], t
        meta.update(cmd=line, think_s=round(time.time() - t0, 2), notes=len(self.notes))
        try:
            steps, total = compile_commands(line, w, h)
            params = validate("sequence", {"steps": steps}, w, h)
        except Exception as e:                       # unparseable: keep running what we have
            meta["error"] = f"{type(e).__name__}: {e}"[:120]
            return Action("skip", {}, meta)
        self.busy_until = t + min(total, MAX_PROGRAM_MS) / 1000
        return Action("sequence", params, meta)

    def reflect(self, obs):
        before, after = grid_image(self.prev_jpeg, (512, 320), False), grid_image(obs.image, (512, 320), False)
        q = (f"Game brief: {obs.info['description']}\nImage 1 is the screen a moment ago, image 2 is the screen now; "
             "it changed a lot (the player may have died, a level ended, or a menu appeared). "
             f"Your last commands: {[c for _, c, _ in self.recent][-3:]}. "
             "In ONE short sentence: what happened, and what should you do differently or next?")
        try:
            return self.backend.generate([before, after], "You analyse a browser game.", q, max_new=40).strip().splitlines()[0][:200]
        except Exception:
            return ""
