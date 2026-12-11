# Derived from the public Kaggle notebook "0.294 | Qwen3.8-Flash-Next 125B + Background Coach" by lightningv08
# (https://www.kaggle.com/code/lightningv08/0-294-qwen3-8-flash-next-125b-background-coach), itself built on
# nihilisticneuralnet's QwenFN agent. Kept as the v2 baseline; edits are marked "# LOCAL:".
import json  # LOCAL: was imported in an earlier notebook cell
from lv.backend import MANAGER, restrict  # LOCAL: backend lives in its own module
from lv import notes as _nt
from lv import nav
from lv.tuner import TunerMixin
from lv.actor import ActorMixin, GRID_FINE, GRID_MODE, GRID_OVERLAY, GRID_STYLE, SEE  # noqa: F401  (prompts and the actor's methods: lv/actor.py)
from lv.coach import CoachMixin, REVIEW, SYSTEM_COACH  # noqa: F401  (prompts and the coach's methods: lv/coach.py)
from lv.common import COACH, T, _screen_key
MEMORY = ''      # what earlier attempts in this game did and how long they lasted; agent_code.py keeps it up to date and the prompts read it through Agent._memory()

def describe_inputs(obs):
    remaining = float(getattr(obs, 'program_left_s', 0) or 0)
    held = getattr(obs, 'held', None) or {}
    keys = list(held.get('keys') or [])
    buttons = list(held.get('buttons') or [])
    parts = []
    if remaining > 0 or keys or buttons:
        controls = ', '.join(keys + [str(b) + ' mouse' for b in buttons]) or 'no key or button at this instant'
        parts.append(f'Current input: {controls}; {remaining:.1f} game seconds remain in its program.')
    previous = getattr(obs, 'last_action', None) or {}
    latency = previous.get('wall_latency_s')
    if isinstance(latency, (float, int)) and latency >= .2:
        parts.append(f'The previous reply took {latency:.1f} real seconds to arrive; allow for moving targets.')
    return ' '.join(parts)

import contextlib, copy, dataclasses, io, os, re, time
from collections import deque

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from gga.protocol import Action

try:
    from gga.protocol import NAMED_KEYS as _NAMED_KEYS
    NAMED_KEYS = {str(k) for k in _NAMED_KEYS}
except Exception:
    NAMED_KEYS = set()
NAMED_LOWER = {k.lower(): k for k in NAMED_KEYS}

# ---- timing / budget knobs ---------------------------------------------------------------------------
# reply timing and token limits live with the backend (MANAGER.timing)
def _concurrent():
    """True when a plan can run while the actor plays: the actor's server batches calls, or the planner has its own server."""
    from lv.backend import PLANNER
    return getattr(MANAGER, 'concurrent', False) or PLANNER is not None


TRAIL_HOLD_MS = 1600     # a final open-ended hold lasts this long (covers the next think time, then releases)
MAX_PROGRAM_MS = 5000
IMG_MULT = 16                                                    # a cropped picture is fed with its sides rounded up to a multiple of this
IMG_SIDE = int(__import__('os').environ.get('GGA_IMG_SIDE', 720))  # LOCAL: env override
# screenshot long side handed to the processor
FROZEN_EPS = 0.004       # mean |diff| (0..1) under which the screen counts as unchanged
BIG_CHANGE = 0.1        # scene change (level / game over / menu) -> re-plan
TURN = os.environ.get('GGA_TURN', '1') == '1'   # turn-based games: when the coach's PACE line says turn-based (judged by the coach from what the screen does, not from the brief's wording) a still screen is never 'frozen', no random-key scout, one tap per reply, no holds


# ---- key normalisation -------------------------------------------------------------------------------
_ALIAS = {
    'space': 'Space', 'spacebar': 'Space', 'enter': 'Enter', 'return': 'Enter', 'esc': 'Escape',
    'escape': 'Escape', 'tab': 'Tab', 'shift': 'Shift', 'shiftleft': 'Shift', 'lshift': 'Shift',
    'ctrl': 'Control', 'control': 'Control', 'controlleft': 'Control', 'alt': 'Alt', 'backspace': 'Backspace',
    'delete': 'Delete', 'del': 'Delete', 'up': 'ArrowUp', 'arrowup': 'ArrowUp', 'uparrow': 'ArrowUp',
    'down': 'ArrowDown', 'arrowdown': 'ArrowDown', 'downarrow': 'ArrowDown', 'left': 'ArrowLeft',
    'arrowleft': 'ArrowLeft', 'leftarrow': 'ArrowLeft', 'right': 'ArrowRight', 'arrowright': 'ArrowRight',
    'rightarrow': 'ArrowRight', 'pageup': 'PageUp', 'pagedown': 'PageDown', 'home': 'Home', 'end': 'End',
    'insert': 'Insert', '↑': 'ArrowUp', '↓': 'ArrowDown', '←': 'ArrowLeft', '→': 'ArrowRight',
}
_LMB = {'mouse', 'lmb', 'mouseleft', 'leftmouse', 'leftclick', 'mouse1', 'leftbutton', 'lclick'}
_RMB = {'rmb', 'mouseright', 'rightmouse', 'rightclick', 'mouse2', 'rightbutton'}
_NUM = re.compile(r'^-?\d+(?:\.\d+)?$')


def norm_key(tok):
    t = tok.strip().strip('"\'`.,:[]{}()')
    if not t:
        return None
    low = t.lower()
    if low in _ALIAS:
        k = _ALIAS[low]
    elif len(t) == 1:
        k = low if t.isalpha() else t
    elif low in NAMED_LOWER:
        k = NAMED_LOWER[low]
    elif re.fullmatch(r'f\d{1,2}', low):
        k = low.upper()
    elif re.fullmatch(r'key[a-z]', low):
        k = low[3]
    elif re.fullmatch(r'digit\d', low):
        k = low[5]
    else:
        return None
    if not (k.isascii() and k.isprintable()):          # the harness rejects keys like an em dash and would skip the step
        return None
    if NAMED_KEYS and len(k) > 1 and k not in NAMED_KEYS:
        return NAMED_LOWER.get(k.lower())
    return k


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


# ---- command language: parse -> ops -----------------------------------------------------------------
_VERBS = {'mark', 'rmark', 'hmark', 'cmark', 'dmark', 'goto', 'crop', 'click', 'lclick', 'rclick', 'rightclick', 'dblclick', 'doubleclick', 'clicks', 'move', 'hover', 'aim',
          'drag', 'swipe', 'tap', 'press', 'key', 'hold', 'keys', 'wait', 'sleep', 'idle', 'type', 'skip', 'noop', 'continue'}


def _land_s():
    """Seconds from the screenshot to the moment the reply's inputs reach the game (the measured model call + the wait for the next 200 ms tick)."""
    from lv.backend import TIMINGS
    return (TIMINGS['see'][-1] if TIMINGS['see'] else 1.2) + 0.2


def _pick_line(text):
    text = text.replace('`', ' ').replace('*', ' ')
    acts = [m.group(1) for m in re.finditer(r'ACT\s*:\s*([^\n]*)', text) if m.group(1).strip()]
    if acts:
        return acts[-1]                      # the LAST one: the actor sometimes writes 'ACT: ...' inside its SEE sentence too (kaggle_41), the real command line comes after it
    for line in text.splitlines():
        words = line.replace(';', ' ').split()
        if words and words[0].lower().rstrip(':') in _VERBS:
            return line
    return text.splitlines()[0] if text.strip() else ''


def parse_program(text):
    ops = []
    for part in re.split(r'[;|]', _pick_line(text)):
        part = part.split('=>', 1)[1] if '=>' in part else part.split('->')[0]      # "why => hold KEY 300" (GGA_WHY): the reason is for the log, not a command; older "command -> why" also works
        toks = re.sub(r'[,()=]', ' ', part).split()
        if not toks:
            continue
        verb = toks[0].lower().rstrip(':')
        args = toks[1:]
        nums = [float(a) for a in args if _NUM.match(a)]
        words = [a for a in args if not _NUM.match(a)]
        xy = lambda i=0: (_clamp(int(nums[i]), 0, 999), _clamp(int(nums[i + 1]), 0, 999))
        try:
            if verb == 'crop' and len(nums) >= 4:                      # GGA_ZOOM: a request to look closer at a box (x y = top-left corner, w h = size, 0-999 units); never played
                ops.append({'op': 'crop', 'box': (_clamp(int(nums[0]), 0, 998), _clamp(int(nums[1]), 0, 998), _clamp(int(nums[2]), 1, 999), _clamp(int(nums[3]), 1, 999))})
            elif verb in ('mark', 'rmark') and nums:                   # GGA_MARKS: click the numbered object (resolved in _step from the blobs of the screenshot)
                ops.append({'op': 'mark', 'id': int(nums[0]), 'b': 'left' if verb == 'mark' else 'right'})
            elif verb == 'hmark' and nums:
                ops.append({'op': 'hmark', 'id': int(nums[0]), 'ms': _clamp(int(nums[1]), 0, 3000) if len(nums) > 1 else 0})
            elif verb == 'cmark' and nums:
                ops.append({'op': 'cmark', 'id': int(nums[0]), 'n': _clamp(int(nums[1]), 1, 40) if len(nums) > 1 else 10})
            elif verb == 'dmark' and len(nums) >= 2:
                ops.append({'op': 'dmark', 'id': int(nums[0]), 'id2': int(nums[1])})
            elif verb == 'goto' and nums:                              # GGA_NAV: walk to the numbered object by a planned path (turn-based)
                ops.append({'op': 'goto', 'id': int(nums[0])})
            elif verb in ('click', 'lclick') and len(nums) >= 2:
                ops.append({'op': 'click', 'xy': xy(), 'b': 'left'})
            elif verb in ('rclick', 'rightclick') and len(nums) >= 2:
                ops.append({'op': 'click', 'xy': xy(), 'b': 'right'})
            elif verb in ('dblclick', 'doubleclick') and len(nums) >= 2:
                ops.append({'op': 'clicks', 'xy': xy(), 'n': 2})
            elif verb == 'clicks' and len(nums) >= 2:
                n = int(nums[2]) if len(nums) >= 3 else 10
                ops.append({'op': 'clicks', 'xy': xy(), 'n': _clamp(n, 1, 40)})
            elif verb in ('move', 'hover', 'aim') and len(nums) >= 2:
                ms = int(nums[2]) if len(nums) >= 3 else 0
                ops.append({'op': 'move', 'xy': xy(), 'ms': _clamp(ms, 0, 3000)})
            elif verb in ('drag', 'swipe') and len(nums) >= 4:
                ops.append({'op': 'drag', 'xy': xy(0), 'xy2': xy(2)})
            elif verb in ('tap', 'press', 'key') and words:
                keys = [norm_key(k) for w in words for k in w.split('+')]
                keys = [k for k in keys if k]
                n = _clamp(int(nums[0]), 1, 20) if nums else 1
                if len(keys) == 1:
                    ops.append({'op': 'tap', 'key': keys[0], 'n': n})
                elif keys:
                    ops.append({'op': 'hold', 'keys': keys, 'buttons': [], 'xy': None, 'ms': 120})
            elif verb in ('hold', 'keys') or (verb not in _VERBS and norm_key(toks[0]) and len(toks[0]) > 1):
                if verb not in ('hold', 'keys'):
                    words = [toks[0]] + words
                keys, buttons = [], []
                for w in words:
                    for k in w.split('+'):
                        lk = k.lower().strip()
                        if lk in _LMB:
                            buttons.append('left')
                        elif lk in _RMB:
                            buttons.append('right')
                        else:
                            nk = norm_key(k)
                            if nk and nk not in keys:
                                keys.append(nk)
                pos, ms = None, None
                if len(nums) >= 3:
                    pos, ms = xy(), int(nums[2])
                elif len(nums) == 2:
                    pos = xy()
                elif len(nums) == 1:
                    ms = int(nums[0])
                if keys or buttons:
                    ops.append({'op': 'hold', 'keys': keys, 'buttons': sorted(set(buttons)), 'xy': pos,
                                'ms': None if ms is None else _clamp(ms, 0, 3000)})
            elif verb in ('wait', 'sleep', 'idle'):
                ops.append({'op': 'wait', 'ms': _clamp(int(nums[0]) if nums else 300, 0, 3000)})
            elif verb == 'type':
                txt = part.split(None, 1)[1].strip().strip('"\'') if len(part.split(None, 1)) > 1 else ''
                if txt:
                    ops.append({'op': 'type', 'text': txt[:30]})
            elif verb in ('skip', 'noop', 'continue'):
                ops.append({'op': 'continue'})
        except (ValueError, IndexError):
            continue
        if len(ops) >= 12:
            break
    while len(ops) > 1 and ops[-1]['op'] == 'wait':       # a wait at the end changes nothing the game sees: the program ends and releases anyway
        ops.pop()
    return ops


def fmt_program(ops):
    out = []
    for o in ops:
        k = o['op']
        if k == 'continue':
            out.append('continue')
        elif k == 'click':
            out.append(f"{'click' if o['b'] == 'left' else 'rclick'} {o['xy'][0]} {o['xy'][1]}")
        elif k == 'mark':
            out.append(f"{'mark' if o['b'] == 'left' else 'rmark'} {o['id']}")
        elif k == 'goto':
            out.append(f"goto {o['id']}")
        elif k == 'hmark':
            out.append(f"hmark {o['id']}" + (f" {o['ms']}" if o['ms'] else ''))
        elif k == 'cmark':
            out.append(f"cmark {o['id']} {o['n']}")
        elif k == 'dmark':
            out.append(f"dmark {o['id']} {o['id2']}")
        elif k == 'clicks':
            out.append(f"clicks {o['xy'][0]} {o['xy'][1]} {o['n']}")
        elif k == 'move':
            out.append(f"hover {o['xy'][0]} {o['xy'][1]}" + (f" {o['ms']}" if o['ms'] else ''))
        elif k == 'drag':
            out.append(f"drag {o['xy'][0]} {o['xy'][1]} {o['xy2'][0]} {o['xy2'][1]}")
        elif k == 'crop':
            out.append('crop ' + ' '.join(str(v) for v in o['box']))
        elif k == 'tap':
            out.append(f"tap {o['key']}" + (f" {o['n']}" if o['n'] > 1 else ''))
        elif k == 'hold':
            ks = '+'.join(o['keys'] + (['Mouse'] if 'left' in o['buttons'] else []))
            s = f"hold {ks}"
            if o['xy']:
                s += f" {o['xy'][0]} {o['xy'][1]}"
            if o['ms'] is not None:
                s += f" {o['ms']}"
            out.append(s)
        elif k == 'wait':
            out.append(f"wait {o['ms']}")
        elif k == 'type':
            out.append(f"type {o['text']}")
    return '; '.join(out)


# ---- tool schemas (read at runtime, so compiled actions respect the harness' bounds) -----------------
def _as_dict(t):
    if isinstance(t, dict):
        return t
    if hasattr(t, 'model_dump'):
        return t.model_dump()
    if dataclasses.is_dataclass(t):
        return dataclasses.asdict(t)
    return dict(getattr(t, '__dict__', {}))


class ToolTable:
    def __init__(self, tools):
        self.schemas = {}
        for t in tools or []:
            d = _as_dict(t)
            name = d.get('name') or getattr(t, 'name', None)
            schema = d.get('parameters') or d.get('input_schema') or d.get('schema') or d.get('params') or {}
            if name:
                self.schemas[str(name)] = schema if isinstance(schema, dict) else {}
        self.has = lambda n: (not self.schemas) or n in self.schemas
        seq = self.schemas.get('sequence', {})
        steps = (seq.get('properties') or {}).get('steps') or {}
        items = steps.get('items') or {}
        self.step_fields = set((items.get('properties') or {}).keys())
        self.max_steps = int(steps.get('maxItems') or 200)
        dur = (items.get('properties') or {}).get('duration_ms') or {}
        self.max_dur = int(dur.get('maximum') or 10000)

    def props(self, name):
        return set(((self.schemas.get(name) or {}).get('properties') or {}).keys())


# ---- compile ops -> Action -----------------------------------------------------------------------------
class Compiler:
    def __init__(self, W, H, table, pointer, box=None):
        self.W, self.H, self.t = W, H, table
        self.box = box or (0.0, 0.0, 1.0, 1.0)      # (x0, y0, x1, y1) fractions of the screen the model's 0-999 grid covers (the crop)
        self.px, self.py = pointer if pointer else (W // 2, H // 2)

    def pix(self, xy):
        x0, y0, x1, y1 = self.box
        return (int(round((x0 + xy[0] / 999 * (x1 - x0)) * (self.W - 1))), int(round((y0 + xy[1] / 999 * (y1 - y0)) * (self.H - 1))))

    def single(self, o):
        """One op as a plain tool, when that is enough (fewer moving parts, never refused for length)."""
        t = self.t
        if o['op'] == 'click' and t.has('click'):
            x, y = self.pix(o['xy'])
            p = {'x': x, 'y': y}
            if o['b'] != 'left':
                if 'button' not in t.props('click'):
                    return None
                p['button'] = o['b']
            self.px, self.py = x, y
            return Action('click', p)
        if o['op'] == 'tap' and o['n'] == 1 and t.has('press_key'):
            return Action('press_key', {'key': o['key']})
        if o['op'] == 'move' and not o['ms'] and t.has('move'):
            x, y = self.pix(o['xy'])
            self.px, self.py = x, y
            return Action('move', {'x': x, 'y': y})
        if o['op'] == 'drag' and t.has('drag'):
            props = t.props('drag')
            (x1, y1), (x2, y2) = self.pix(o['xy']), self.pix(o['xy2'])
            if {'x1', 'y1', 'x2', 'y2'} <= props:
                self.px, self.py = x2, y2
                return Action('drag', {'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2})
        return None

    def sequence(self, ops):
        steps, total = [], 0
        cap = max(4, self.t.max_steps) - 1

        def add(keys, buttons, ms, pos=None):
            nonlocal total
            if len(steps) >= cap:
                return
            if pos is not None:
                self.px, self.py = pos
            ms = int(_clamp(ms, 0, self.t.max_dur))
            steps.append({'keys': list(keys), 'buttons': list(buttons), 'x': self.px, 'y': self.py,
                          'duration_ms': ms})
            total += ms

        for i, o in enumerate(ops):
            if total >= MAX_PROGRAM_MS or len(steps) >= cap:
                break
            last = i == len(ops) - 1
            k = o['op']
            if k == 'click':
                add([], [], 20, self.pix(o['xy'])); add([], [o['b']], 50); add([], [], 40)
            elif k == 'clicks':
                add([], [], 20, self.pix(o['xy']))
                for _ in range(o['n']):
                    add([], ['left'], 30); add([], [], 30)
            elif k == 'move':
                add([], [], max(40, o['ms']), self.pix(o['xy']))
            elif k == 'drag':
                (x1, y1), (x2, y2) = self.pix(o['xy']), self.pix(o['xy2'])
                add([], [], 30, (x1, y1)); add([], ['left'], 60, (x1, y1))
                for j in range(1, 7):
                    add([], ['left'], 30, (x1 + (x2 - x1) * j // 6, y1 + (y2 - y1) * j // 6))
                add([], ['left'], 60, (x2, y2)); add([], [], 30)
            elif k == 'tap':
                for _ in range(o['n']):
                    add([o['key']], [], 70); add([], [], 40)
            elif k == 'hold':
                ms = o['ms'] if o['ms'] is not None else (TRAIL_HOLD_MS if last else 300)
                add(o['keys'], o['buttons'], ms, self.pix(o['xy']) if o['xy'] else None)
            elif k == 'wait':
                add([], [], o['ms'])
            elif k == 'type':
                for ch in o['text']:
                    key = 'Space' if ch == ' ' else (ch.lower() if ch.isalpha() else ch)
                    add([key], [], 50); add([], [], 30)
        steps.append({'keys': [], 'buttons': [], 'x': self.px, 'y': self.py, 'duration_ms': 0})  # release all
        if self.t.step_fields:
            steps = [{k: v for k, v in s.items() if k in self.t.step_fields} for s in steps]
        return Action('sequence', {'steps': steps})

    def fallback(self, o):
        """Without `sequence`: the first op as the closest single tool."""
        a = self.single(o)
        if a is not None:
            return a
        t = self.t
        if o['op'] in ('click', 'clicks') and t.has('click'):
            x, y = self.pix(o['xy'])
            self.px, self.py = x, y
            return Action('click', {'x': x, 'y': y})
        if o['op'] == 'tap' and t.has('press_key'):
            return Action('press_key', {'key': o['key']})
        if o['op'] == 'hold' and o['keys']:
            props = t.props('hold_keys')
            if 'hold_keys' in t.schemas and 'keys' in props:
                p = {'keys': o['keys']}
                for name in ('duration_ms', 'ms', 'duration'):
                    if name in props:
                        p[name] = o['ms'] if o['ms'] is not None else TRAIL_HOLD_MS
                return Action('hold_keys', p)
            if t.has('press_key'):
                return Action('press_key', {'key': o['keys'][0]})
        if o['op'] == 'hold' and o['xy'] and t.has('click'):
            x, y = self.pix(o['xy'])
            return Action('click', {'x': x, 'y': y})
        return Action('skip')

    def compile(self, ops, use_sequence):
        ops = [op for op in ops if op['op'] != 'continue']
        if not ops:
            return Action('skip')
        if len(ops) == 1:
            a = self.single(ops[0])
            if a is not None:
                return a
        if use_sequence and self.t.has('sequence'):
            return self.sequence(ops)
        return self.fallback(ops[0])


# ---- perception scaffolds ------------------------------------------------------------------------------
def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


CROP = os.environ.get('GGA_CROP', '1')     # default on ('0' off; 'keys' crop to the play area in keyboard-only games; '1' in every game (small play area inside a plain margin; the 0-999 grid then covers the cropped area and the Compiler maps it back to the screen))
CROP_MAX_AREA = 0.6                         # only crop when the play area is at most this share of the screen


def play_box(frame):
    """Bounding box (x0, y0, x1, y1 as 0-1 fractions) of what differs from the plain margin colour, or None when the screen has no plain margin."""
    a = np.asarray(frame.resize((320, 200)), dtype=np.int16)
    border = np.concatenate([a[:3].reshape(-1, 3), a[-3:].reshape(-1, 3), a[:, :3].reshape(-1, 3), a[:, -3:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    if (np.abs(border - bg).sum(1) <= 60).mean() < 0.9:         # the border is not one plain colour: no margin to cut
        return None
    m = np.abs(a - bg).sum(2) > 60
    cols, rows = np.where(m.mean(0) > 0.03)[0], np.where(m.mean(1) > 0.03)[0]
    if len(cols) < 8 or len(rows) < 8:
        return None
    return (cols[0] / 320, rows[0] / 200, (cols[-1] + 1) / 320, (rows[-1] + 1) / 200)


def grid_overlay(img):
    """Faint lines every 100 units of the 0-999 action grid with edge labels. The labels sit on the model's own
    normalised scale, so they anchor its coordinates without changing the mapping."""
    im = img.convert('RGBA')
    w, h = im.size
    layer = Image.new('RGBA', im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    fs = max(10, min(w, h) // 45)
    font = _font(fs)
    for v in range(100, 1000, 100):
        x = round(v * (w - 1) / 999)
        y = round(v * (h - 1) / 999)
        d.line([(x, 0), (x, h)], fill=(255, 0, 255, 46), width=1)
        d.line([(0, y), (w, y)], fill=(255, 0, 255, 46), width=1)
        for (tx, ty) in ((x + 2, 1), (1, y + 1)):
            d.rectangle([tx - 1, ty - 1, tx + 3 * fs * 0.62, ty + fs + 1], fill=(0, 0, 0, 120))
            d.text((tx, ty), str(v), fill=(255, 255, 255, 220), font=font)
    return Image.alpha_composite(im, layer).convert('RGB')


def grid_overlay2(img):
    """GGA_GRID=2: lines every 50 units (numbered ones every 100 stronger), light on dark parts of the picture and dark on light parts,
    numbers on all four edges so a coordinate is never far from a label."""
    import PIL.ImageFilter as _F
    im = img.convert('RGB')
    w, h = im.size
    a = np.asarray(im, dtype=np.float32)
    lum = np.asarray(im.convert('L').filter(_F.GaussianBlur(3)), dtype=np.float32) / 255.0
    ink = np.where(lum > 0.5, 0.0, 255.0)                       # per pixel: black on light areas, white on dark ones
    for v in range(50, 1000, 50):
        alpha = 0.6 if v % 100 == 0 else 0.3
        x = round(v * (w - 1) / 999)
        y = round(v * (h - 1) / 999)
        a[:, x, :] = a[:, x, :] * (1 - alpha) + ink[:, x, None] * alpha
        a[y, :, :] = a[y, :, :] * (1 - alpha) + ink[y, :, None] * alpha
    out = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(out, 'RGBA')
    fs = max(10, min(w, h) // 45)
    font = _font(fs)
    tw = int(3 * fs * 0.62)
    for v in range(100, 1000, 100):
        x = round(v * (w - 1) / 999)
        y = round(v * (h - 1) / 999)
        for (tx, ty) in ((x + 2, 1), (x + 2, h - fs - 3), (1, y + 1), (w - tw - 2, y + 1)):
            d.rectangle([tx - 1, ty - 1, tx + tw, ty + fs + 1], fill=(0, 0, 0, 130))
            d.text((tx, ty), str(v), fill=(255, 255, 255, 230), font=font)
    return out


def grid_overlay3(img, box=None):
    """GGA_GRID=3: the picture is NOT covered by numbers. It is placed in a black margin; the 0-999 numbers sit in the margin on all
    four sides and thin grid lines (every 100, light on dark parts and dark on light parts) run across the picture."""
    import PIL.ImageFilter as _F
    im = img.convert('RGB')
    w, h = im.size
    a = np.asarray(im, dtype=np.float32)
    lum = np.asarray(im.convert('L').filter(_F.GaussianBlur(3)), dtype=np.float32) / 255.0
    ink = np.where(lum > 0.5, 0.0, 255.0)
    vals = list(range(50 if GRID_FINE else 100, 1000, 50 if GRID_FINE else 100))        # GGA_GRID_STEP=50: fainter lines halfway between the numbered ones
    pos = [round(v * (w - 1) / 999) for v in vals], [round(v * (h - 1) / 999) for v in vals]
    if box is not None or GRID_STYLE == 'none':                 # GGA_GRID_STYLE=none (default): the picture stays clear, only the margin carries numbers
        pass
    elif GRID_STYLE == 'cross':                                 # GGA_GRID_STYLE=cross: a small + at every crossing, the rest of the picture stays clear
        for x in pos[0]:
            for y in pos[1]:
                for yy in range(max(0, y - 3), min(h, y + 4)):
                    a[yy, x, :] = a[yy, x, :] * 0.35 + ink[yy, x, None] * 0.65
                for xx in range(max(0, x - 3), min(w, x + 4)):
                    a[y, xx, :] = a[y, xx, :] * 0.35 + ink[y, xx, None] * 0.65
    else:
        on_y = (np.arange(h) % 10 < 4) if GRID_STYLE == 'dash' else np.ones(h, bool)       # dashed: 4 pixels on, 6 off
        on_x = (np.arange(w) % 10 < 4) if GRID_STYLE == 'dash' else np.ones(w, bool)
        for v, x, y in zip(vals, pos[0], pos[1]):
            alpha = 0.6 if v % 100 == 0 else 0.3
            a[on_y, x, :] = a[on_y, x, :] * (1 - alpha) + ink[on_y, x, None] * alpha
            a[y, on_x, :] = a[y, on_x, :] * (1 - alpha) + ink[y, on_x, None] * alpha
    fs = max(10, min(w, h) // 45)
    m = int(fs * 1.5) + 4
    out = Image.new('RGB', (w + 2 * m, h + 2 * m), (0, 0, 0))
    out.paste(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)), (m, m))
    out.pic_box = (m, m, w, h)                                  # where the game picture sits inside the margin (the coach's input marks use it)
    d = ImageDraw.Draw(out)
    font = _font(fs)
    tw = int(3 * fs * 0.62)
    if box is not None:                                         # a zoomed part (box = x0 y0 x1 y1 in the full 0-999 units): the margin names the SAME units as the full screenshot
        def ticks(lo, hi, size):
            span = max(1, hi - lo)
            step = 10 if span <= 80 else 20 if span <= 160 else 25 if span <= 200 else 50 if span <= 400 else 100
            return [(v, m + round((v - lo) * (size - 1) / span)) for v in range(-(-lo // step) * step, hi + 1, step)]
        tx, ty = ticks(box[0], box[2], w), ticks(box[1], box[3], h)
        for v, x in tx:
            for cy in (m // 2, h + m + m // 2):
                d.text((x - tw // 2, cy - fs // 2), str(v), fill=(255, 255, 255), font=font)
            d.line([(x, m - 3), (x, m)], fill=(255, 255, 255), width=1)
            d.line([(x, h + m), (x, h + m + 3)], fill=(255, 255, 255), width=1)
        for v, y in ty:
            for cx in (m // 2, w + m + m // 2):
                d.text((cx - tw // 2, y - fs // 2), str(v), fill=(255, 255, 255), font=font)
            d.line([(m - 3, y), (m, y)], fill=(255, 255, 255), width=1)
            d.line([(w + m, y), (w + m + 3, y)], fill=(255, 255, 255), width=1)
        return out
    for v in range(100, 1000, 100):
        x = m + round(v * (w - 1) / 999)
        y = m + round(v * (h - 1) / 999)
        for (cx, cy) in ((x, m // 2), (x, h + m + m // 2), (m // 2, y), (w + m + m // 2, y)):
            d.text((cx - tw // 2, cy - fs // 2), str(v), fill=(255, 255, 255), font=font)
        d.line([(x, m - 3), (x, m)], fill=(255, 255, 255), width=1)
        d.line([(x, h + m), (x, h + m + 3)], fill=(255, 255, 255), width=1)
        d.line([(m - 3, y), (m, y)], fill=(255, 255, 255), width=1)
        d.line([(w + m, y), (w + m + 3, y)], fill=(255, 255, 255), width=1)
    return out


def zoom_image(img, box, side):
    """GGA_ZOOM: the part of the picture `box` = (x, y, w, h in the 0-999 units), enlarged (at most 4x) to a long side of `side`; the margin numbers are the units of the full screenshot, so the player aims with them."""
    W, H = img.size
    x, y, bw, bh = box
    x1, y1 = min(999, x + bw), min(999, y + bh)
    px = lambda u, n: round(u * (n - 1) / 999)
    left, top = px(x, W), px(y, H)
    part = img.crop((left, top, max(left + 16, px(x1, W)), max(top + 16, px(y1, H))))
    k = min(side / max(part.size), 4.0)
    part = part.resize((max(32, round(part.width * k)), max(32, round(part.height * k))), Image.BICUBIC)
    return grid_overlay3(part, box=(x, y, x1, y1))


# ---- pixels ------------------------------------------------------------------------------------------------
def _small(img):
    return np.asarray(img.convert('L').resize((96, 54), Image.BILINEAR), dtype=np.float32) / 255.0


LOCAL_PX = 0.06          # grey difference that counts as a changed pixel (JPEG noise stays well under it)
LOCAL_MIN = 3            # changed pixels (of 192x108) needed to say something on the screen changed; a single sprite step is enough


def _medium(img):
    return np.asarray(img.convert('L').resize((192, 108), Image.BILINEAR), dtype=np.float32) / 255.0


def changed_px(prev, cur, ignore=None):
    """How many pixels of the 192x108 grey frames differ clearly. Local on purpose: a mean over the whole screen hides one small sprite or a HUD number that changed.
    ignore: boolean mask of ambient pixels (things that keep animating by themselves) that do not count."""
    d = np.abs(cur - prev) > LOCAL_PX
    if ignore is not None:
        d &= ~ignore
    return int(d.sum())


AMB_N, AMB_FRAC, AMB_MAX = 24, 0.35, 0.15


def ambient_mask(hist):
    """Pixels that changed in many of the last steps whatever we pressed = ambient animation. None when there is not enough history or when so much of the
    screen changes all the time (scrolling, a moving camera) that a mask would hide real effects."""
    if len(hist) < 8:
        return None
    m = np.mean(np.stack(hist), axis=0) >= AMB_FRAC
    if not m.any() or m.mean() > AMB_MAX:
        return None
    g = m.copy()                                    # one pixel of margin: animated sprites jitter
    g[1:] |= m[:-1]; g[:-1] |= m[1:]; g[:, 1:] |= m[:, :-1]; g[:, :-1] |= m[:, 1:]
    return g


def describe_change(prev, cur, ignore=None):
    """What an input did to the screen, from two 192x108 grey frames: how much changed, where (0-999 grid) and, when the whole view moved, which way and how far.
    Generic: pixels only, no game knowledge."""
    d = np.abs(cur - prev) > LOCAL_PX
    if ignore is not None:
        d &= ~ignore
    n = int(d.sum())
    if n < LOCAL_MIN:
        return 'no visible change'
    h, w = d.shape
    frac = n / d.size
    ys, xs = np.nonzero(d)
    cx, cy = int(xs.mean() * 999 / (w - 1)), int(ys.mean() * 999 / (h - 1))
    if frac < 0.005:
        out = f'a tiny change (only {n} pixels, near ({cx},{cy}))'
    else:
        out = f'{100 * frac:.1f}% of the screen changed'
        if frac < 0.25:
            out += f', mostly around ({cx},{cy})'
    if frac >= 0.04:                       # a big change: was it the whole view sliding (camera / scrolling)? phase correlation of the two frames
        f = np.fft.fft2(cur - cur.mean()) * np.conj(np.fft.fft2(prev - prev.mean()))
        r = np.fft.ifft2(f / (np.abs(f) + 1e-9)).real
        iy, ix = np.unravel_index(int(r.argmax()), r.shape)
        dy, dx = (iy - h if iy > h // 2 else iy), (ix - w if ix > w // 2 else ix)
        if float(r.max()) > 0.25 and (abs(dx) >= 1 or abs(dy) >= 1) and abs(dx) < w // 3 and abs(dy) < h // 3:
            parts = []
            if abs(dx) >= 1:
                parts.append(f"{'right' if dx > 0 else 'left'} {abs(dx) * 999 // w}")
            if abs(dy) >= 1:
                parts.append(f"{'down' if dy > 0 else 'up'} {abs(dy) * 999 // h}")
            out += ', the whole view moved ' + ' and '.join(parts) + ' units'
    return out


def _prog_seconds(ops):
    """Rough game seconds an input program takes; None when a key stays held until the next reply."""
    t = 0.0
    for o in ops:
        k = o['op']
        if k == 'wait' or k == 'move':
            t += (o.get('ms') or 0) / 1000 if k == 'wait' else (o.get('ms') or 100) / 1000
        elif k == 'hold':
            if not o.get('ms'):
                return None
            t += o['ms'] / 1000
        elif k == 'tap':
            t += 0.15 * (o.get('n') or 1)
        elif k == 'clicks':
            t += 0.06 * (o.get('n') or 1)
        elif k == 'drag':
            t += 0.4
        elif k in ('click', 'type'):
            t += 0.1
    return t


def _jpeg_of(item):
    if isinstance(item, (bytes, bytearray)):
        return bytes(item)
    if isinstance(item, (tuple, list)):
        for v in item:
            if isinstance(v, (bytes, bytearray)):
                return bytes(v)
    for name in ('image', 'jpeg', 'data'):
        v = getattr(item, name, None)
        if isinstance(v, (bytes, bytearray)):
            return bytes(v)
    return None


def _refusal(last):
    """Error text if the previous reply was refused, else ''."""
    if last is None:
        return ''
    d = last if isinstance(last, dict) else _as_dict(last)
    if not d:
        s = str(last)
        return s[:160] if re.search(r'refus|invalid|error', s, re.I) else ''
    ok = d.get('ok', True)
    err = d.get('error') or d.get('reason') or ''
    if ok is False or err:
        return str(err or 'refused')[:160]
    return ''


# ---- numbered boxes (LOCAL: set-of-mark; CPU blob detector, no model) --------------------------------------
ARROWS = ['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight']
WASD = ['w', 's', 'a', 'd']                     # same order as ARROWS: up, down, left, right
_BRIEF_WORDS = {'space': 'Space', 'spacebar': 'Space', 'enter': 'Enter', 'return': 'Enter', 'escape': 'Escape',
                'esc': 'Escape', 'shift': 'Shift', 'tab': 'Tab', 'ctrl': 'Control', 'control': 'Control',
                'backspace': 'Backspace'}


CARD = os.environ.get('GGA_CARD', '1') == '1'    # one model call at game start: genre, goal, inputs used; limits the actor's commands
SYSTEM_CARD = (
    'You look at the first screenshot of a browser game you have never seen, with its brief. Fill a short game card. Reply with exactly these lines:' + chr(10) +
    'GENRE: one or two words (platformer, shooter, racing, puzzle, strategy, clicker, ...)' + chr(10) +
    'GOAL: what earns score, one short sentence' + chr(10) +
    'KEYS: the keyboard keys the game uses, comma separated (ArrowLeft, ArrowRight, ArrowUp, ArrowDown, Space, Enter, w, a, s, d, ...), or none' + chr(10) +
    'MOUSE: yes if the game is played with mouse clicks or aiming, else no' + chr(10) +
    'SCORE: where the score or progress is shown on the screen (top-left, bottom bar, ...), or none')
_KEY_OK = re.compile(r'^(Arrow(Left|Right|Up|Down)|Space|Enter|Escape|Shift|Tab|Backspace|Control|Alt|[a-z0-9])$')


def parse_card(text, brief):
    """Reply -> {'lines': 'GENRE: ...', 'keys': [valid key names] or None, 'mouse': bool}. Keys always include Space, Enter, Escape and what the brief names."""
    f = {}
    for line in text.splitlines():
        m = re.match(r'\s*(GENRE|GOAL|KEYS|MOUSE|SCORE)\s*:\s*(.*)', line)
        if m:
            f[m.group(1)] = m.group(2).strip()
    keys = []
    for k in re.split(r'[,; ]+', f.get('KEYS', '')):
        k = {'up': 'ArrowUp', 'down': 'ArrowDown', 'left': 'ArrowLeft', 'right': 'ArrowRight', 'space': 'Space', 'enter': 'Enter',
             'esc': 'Escape', 'escape': 'Escape', 'shift': 'Shift', 'tab': 'Tab', 'ctrl': 'Control', 'control': 'Control'}.get(k.lower(), k)
        if len(k) == 1:
            k = k.lower()
        if _KEY_OK.match(k):
            keys.append(k)
    keys += list(brief['move']) + brief['named'] + brief['letters'] + ['Space', 'Enter', 'Escape']
    keys = [k for k in dict.fromkeys(keys) if _KEY_OK.match(k)]
    if brief['arrows'] and brief['wasd']:                   # the game takes both: the player gets only the arrows (adapt_keys turns w a s d into them), one choice less
        keys = list(dict.fromkeys([k for k in keys if k not in WASD] + ARROWS))
    mouse = f.get('MOUSE', 'yes').lower().startswith('y') or brief['mouse']
    shown = [f'{k.capitalize()}: {f[k][:120]}' for k in ('GENRE', 'GOAL', 'SCORE') if f.get(k)]
    shown.append('Inputs: ' + (' '.join(keys) if keys else 'any') + ('; mouse' if mouse else '; mouse unlikely'))
    return {'lines': ' | '.join(shown), 'keys': keys if f.get('KEYS') else None, 'mouse': mouse}


def read_brief(info):
    """What the brief says about the controls: movement keys, other named keys, mouse use, restart keys."""
    text = f"{info.get('controls') or ''} {info.get('description') or ''}"
    low = text.lower()
    b = {'arrows': 'arrow' in low,
         'wasd': bool(re.search(r'\bwasd\b|\bw\s*[/,]\s*a\s*[/,]\s*s\s*[/,]\s*d\b', low)),
         'mouse': bool(re.search(r'mouse|click|aim|cursor|pointer|drag', low)),
         'hold_fire': bool(re.search(r'hold (down )?(the )?(left )?(mouse )?button|fire continuously|hold to fire', low))}
    named = [k for w, k in _BRIEF_WORDS.items() if re.search(rf'\b{w}\b', low)]
    letters = set(re.findall(r"(?:press|key|keys|hit|tap|then)\s+['\"]?([A-Za-z0-9])\b(?!['\-])", text))
    letters |= set(re.findall(r"['\"]([A-Za-z0-9])['\"]", text))
    caps = set(re.findall(r"\b([A-Z0-9])(?=,\s|\s+or\s|\s+and\s|/)", text))
    caps |= set(re.findall(r"(?:,\s|\sor\s|\sand\s|/)([A-Z0-9])\b", text))
    letters |= {c for c in caps if c not in ('A', 'I')}
    restart = re.findall(r"['\"]?\b([A-Za-z])\b['\"]?\s+to\s+(?:re)?(?:start|play|try|retry)", text)
    move = ARROWS if b['arrows'] else (WASD if b['wasd'] else [])
    b['move'] = move
    b['letters'] = sorted({l.lower() for l in letters} - set(move))
    b['named'] = list(dict.fromkeys(named))
    b['restart_keys'] = list(dict.fromkeys(r.lower() for r in restart))       # the keys the brief itself names for restarting (no defaults)
    b['start_keys'] = list(dict.fromkeys([r.lower() for r in restart] + [k for k in b['named'] if k in ('Space', 'Enter')]
                                         + ['Enter', 'Space']))[:5]
    return b


def brief_hint(b):
    """One line for the prompts."""
    parts = []
    if b['move']:
        parts.append(('arrow keys' if b['move'] is ARROWS else 'WASD') + ' to move')
    other = b['named'] + b['letters']
    if other:
        parts.append('keys ' + ' '.join(other))
    if b['mouse']:
        parts.append('mouse' + (' (hold the left button: hold Mouse X Y)' if b['hold_fire'] else ' (click)'))
    hint = 'KEYS from the brief: ' + ('; '.join(parts) if parts else 'not stated (try arrows, Space, Enter, mouse)')
    return hint


def adapt_keys(ops, b):
    """Translate movement keys to the set this game uses (w -> ArrowUp in an arrows-only game, and back)."""
    if not b['move']:
        return ops
    other = WASD if b['move'] is ARROWS else ARROWS
    table = {o: m for o, m in zip(other, b['move']) if o not in b['letters']}
    for o in ops:
        if o['op'] == 'tap':
            o['key'] = table.get(o['key'], o['key'])
        elif o['op'] == 'hold':
            o['keys'] = list(dict.fromkeys(table.get(k, k) for k in o['keys']))
    return ops


from lv.explorer import Explorer  # LOCAL: package import

# Game state is owned by step(). The worker only receives a frozen prompt and images.
MAX_PLAN_AGE_S = float(__import__('os').environ.get('GGA_MAX_PLAN_AGE', 4.0))  # LOCAL: env override


class Agent(ActorMixin, CoachMixin, TunerMixin):
    def __init__(self):
        self.last_elapsed = float('inf')
        self.table, self._tools_id = ToolTable([]), None
        self._new_game()

    # -- per-game state --------------------------------------------------------------------------------
    def _new_game(self):
        self.scout = Explorer()
        self.scout_step = -2
        self.measured = None                                     # GGA_TRACK: (colour, place) of the object found to be the player
        self.blobs, self.tracker, self.goto, self.nav_last_key, self.ids = [], nav.PlayerTracker(), None, None, nav.StableIds()   # GGA_MARKS / SNAP / TRACK / NAV
        self.zoom_box, self.zoom_log = None, []   # GGA_ZOOM: the box the player looked at this step, and every (time, box)
        self.run_over = (False, 0.0)         # GGA_RESTART: (does the coach's latest card say the run is over, the game time it judged)
        self._tune_reset()                   # GGA_TUNER: the settings the tuning agent chose for this game (none yet)
        self.pending = None
        self.last_plan_reply = ''
        self.dropped_plans = 0
        self.steps = 0
        self.notes = ''
        self.notes_t = 0.0                   # game time of the screenshot the notes were written from
        self.reviews = []                    # GGA_SELFREVIEW: [(game time, the coach's REVIEW line)]
        self.journal = []                    # coach mode: [(t, 'cause -> result -> why')]
        self.strategy = ''
        self.next_try = ''
        self.nt = _nt.Notes()                # decision log, strips, strategy versions, pace class (GGA_NOTES); the pace class is kept in every run
        self.card_fp = None                  # what the coach's lessons / strategy / idea looked like when the current card was asked
        self.extra_lines, self.last_actor_text, self.review_future = [], '', None     # GGA_PROMPT_REVIEW=apply: lines the coach added to the actor prompt
        self.move_fact = ''                  # coach mode: how far one input moves the player (MOVE line)
        self.plan_t = None
        self.log = deque(maxlen=40)         # {'t', 'step', 'cmd', 'change', 'key', 'see', 'mode'}; prompts show the last few, the review the last ~30. change/result are filled in one screenshot after the reply's own next one (see the settle loop in step)
        self.frames = deque(maxlen=48)      # (elapsed, PIL image)
        self.brief_versions, self.brief_v, self.trace = [], None, []      # the coach block the actor reads (a new version whenever it changes), the version in force, and one entry per actor decision (what it saw, did, and what followed)
        self.coach_lat = None                # game seconds the last coach card took from request to reply (None before the first card)
        self.coach_replies = deque(maxlen=2)   # (game time asked, full reply text) of the coach's last answers
        self.score_all, self.card_hist, self.input_stats = [], [], {}    # whole-game memory for the coach: every score reading, (time, thinking, reply) of every card, per kind of input [times, times the screen changed]
        self.hist, self.hist_t = deque(maxlen=40), -9.0   # review: a small frame every 1.5 s (~60 s) for the contact sheet
        self.win, self.test = '', ''        # review: the rules as known (WIN) and the open TEST
        self.prev_small = None
        self.prev_medium, self.step_dt, self.last_prog_s = None, 0.2, None   # local change measure, seconds between steps, length of the last program (None = a key is held until the next reply)
        self.game_model = {}                                                      # the coach's GAME / OBJECTS / PACE / METRICS lines
        self.crop, self.crop_boxes, self.crop_seen = None, [], 0     # GGA_CROP: play-area box, found in the first steps of the game
        self.frozen = 0
        self.scores = deque(maxlen=6)
        self.pointer = None
        self.use_sequence = True
        self.seq_refusals = 0
        self.last_tool = None
        self.amb_hist = []                  # recent step-to-step change masks (ambient animation estimate)
        self.coach_applied = set()
        self.noop = {}                      # screen_key -> set of commands that changed nothing there
        self.last_action = 'none'
        self.mode = ''
        self.brief = None                   # read_brief(info), on the first observation of the game
        self.card = None                    # parse_card(...): the game card made from the first screenshot
        restrict(None)

    # -- public interface ------------------------------------------------------------------------------
    def step(self, obs, tools):
        try:
            action = self._step(obs, tools)
        except Exception as e:
            print('agent error:', repr(e)[:300])
            action = Action('skip')
        return action

    def _mv(self, img):
        """192x108 grey of an image cut to the current play-area box (the view the model sees)."""
        if self.crop is not None:
            w, h = img.size
            img = img.crop((int(self.crop[0] * w), int(self.crop[1] * h), int(round(self.crop[2] * w)), int(round(self.crop[3] * h))))
        return _medium(img)

    def _crop(self, frame):
        """The frame, cut to the play area once that is known (GGA_CROP). The box is the union of the first 8 detections,
        padded a little; with no plain margin (or an area above CROP_MAX_AREA) the game stays uncropped."""
        if CROP == '0' or (CROP == 'keys' and (self.brief or {}).get('mouse')):
            return frame
        if self.crop is None and self.crop_seen < 40:
            self.crop_seen += 1
            box = play_box(frame)
            if box and (box[2] - box[0]) * (box[3] - box[1]) <= CROP_MAX_AREA:
                self.crop_boxes.append(box)
            if len(self.crop_boxes) >= 8:
                b = np.array(self.crop_boxes)
                x0, y0, x1, y1 = b[:, 0].min() - 0.01, b[:, 1].min() - 0.01, b[:, 2].max() + 0.01, b[:, 3].max() + 0.01
                self.crop = (max(0.0, x0), max(0.0, y0), min(1.0, x1), min(1.0, y1))
                self.crop_seen = 99
                print('crop box', [round(float(v), 3) for v in self.crop], flush=True)
        elif self.crop is not None and self.crop_seen == 99 and self.steps % 5 == 0:
            # the box came from the first frames (often a title panel): keep watching. No plain margin any more -> the play area is the whole screen, drop the crop;
            # content outside the box -> grow the box to it (or drop it when it is no longer a small part of the screen).
            box = play_box(frame)
            c = self.crop
            if box is None:
                self.crop, self.crop_seen = None, 100
                print('crop dropped (no plain margin any more)', flush=True)
            elif box[0] < c[0] - 0.005 or box[1] < c[1] - 0.005 or box[2] > c[2] + 0.005 or box[3] > c[3] + 0.005:
                new = (max(0.0, min(c[0], box[0] - 0.01)), max(0.0, min(c[1], box[1] - 0.01)), min(1.0, max(c[2], box[2] + 0.01)), min(1.0, max(c[3], box[3] + 0.01)))
                if (new[2] - new[0]) * (new[3] - new[1]) > CROP_MAX_AREA:
                    self.crop, self.crop_seen = None, 100
                    print('crop dropped (play area grew)', flush=True)
                else:
                    self.crop = new
                    print('crop box grown', [round(float(v), 3) for v in new], flush=True)
        if self.crop is None:
            return frame
        w, h = frame.size
        return frame.crop((int(self.crop[0] * w), int(self.crop[1] * h), int(round(self.crop[2] * w)), int(round(self.crop[3] * h))))

    # -- core --------------------------------------------------------------------------------------------
    def _step(self, obs, tools):
        el = float(getattr(obs, 'elapsed_s', 0.0) or 0.0)
        if el < self.last_elapsed - 0.5:
            self._new_game()
        self.step_dt = el - self.last_elapsed if self.last_elapsed != float('inf') and el >= self.last_elapsed else 0.2
        self.last_elapsed = el
        self.input_feedback = describe_inputs(obs)
        if id(tools) != self._tools_id:
            self.table, self._tools_id = ToolTable(tools), id(tools)

        info = getattr(obs, 'info', None) or {}
        self.game_id = info.get('game_id') or getattr(self, 'game_id', None)
        if self.brief is None:
            self.brief = read_brief(info)
        frame = Image.open(io.BytesIO(obs.image)).convert('RGB')
        if CARD and self.card is None and MANAGER.ready():
            self._make_card(frame, info)
        W = int(info.get('width') or frame.size[0])
        H = int(info.get('height') or frame.size[1])

        # screen-change feedback for the previous input (measured on the same cropped view the model gets, so the (x,y) in the log are on its own 0-999 grid)
        crop_before = self.crop
        view = self._crop(frame)
        if self.crop != crop_before:
            self.prev_medium = None
            self.amb_hist = []
        small = _small(frame)
        medium = _medium(view)
        first = self.prev_medium is None
        delta = 1.0 if self.prev_small is None else float(np.abs(small - self.prev_small).mean())
        amb = ambient_mask(self.amb_hist)
        if not first:
            self.amb_hist.append(np.abs(medium - self.prev_medium) > LOCAL_PX)
            del self.amb_hist[:-AMB_N]
        n_step = LOCAL_MIN if first else changed_px(self.prev_medium, medium, amb)          # pixels that changed since the previous step (ambient animation ignored): local, so one sprite or one HUD number counts
        recent = list(getattr(obs, 'frames', None) or [])
        n_motion = 0
        if len(recent) >= 2:
            a, b = _jpeg_of(recent[0]), _jpeg_of(recent[-1])
            if a and b:
                n_motion = changed_px(self._mv(Image.open(io.BytesIO(a))), self._mv(Image.open(io.BytesIO(b))), amb)
        moved = first or max(n_step, n_motion) >= LOCAL_MIN
        self.nt.tick_moved(moved)
        # The screenshot after a reply is handed out at the moment the reply starts to play (before its inputs apply), so the change between the last two
        # screenshots belongs to the reply made one step earlier; the newest reply stays pending (change None) until the next screenshot.
        for e in self.log:
            if e['change'] is None and e.get('step', 0) < self.steps:
                e['change'] = delta
                if e.get('cmd'):
                    st = self.input_stats.setdefault(re.sub('[0-9]+', 'N', e['cmd'])[:70], [0, 0])
                    st[0] += 1
                    st[1] += 1 if moved else 0
                e['result'] = describe_change(self.prev_medium, medium, amb) if not first else ''
                if not moved and e['key'] and 'mode' in e:
                    self.noop.setdefault(e['key'], set()).add(e['cmd'])
        self.prev_small, self.prev_medium = small, medium
        self.frozen = 0 if moved else self.frozen + 1
        if self._turn_mode():
            self.frozen = 0                              # turn-based: a still screen means 'your move', not 'stuck'
        skey = _screen_key(small)

        refused = _refusal(getattr(obs, 'last_action', None))
        if refused and self.last_tool == 'sequence':
            self.seq_refusals += 1
            if self.seq_refusals >= 3:
                self.use_sequence = False      # harness keeps refusing programs: degrade to single tools
        elif self.last_tool == 'sequence':
            self.seq_refusals = 0

        img = view.copy()
        side = self.tuned.get('side')                            # GGA_TUNER: the long side the tuning agent chose for this game
        img.thumbnail((side or IMG_SIDE,) * 2)                   # untuned: never enlarged
        if self.crop is not None:                                # a cropped play area: fed at its own size, each side rounded up to the next multiple of 16 (415 -> 416); a tuned size is the long side it is scaled to
            k = side / max(img.size) if side else 1.0
            img = img.resize((-(-round(img.width * k) // IMG_MULT) * IMG_MULT, -(-round(img.height * k) // IMG_MULT) * IMG_MULT), Image.BICUBIC)
        aimg = plain = img
        if GRID_OVERLAY:
            gf = grid_overlay3 if GRID_MODE == '3' else grid_overlay2 if GRID_MODE == '2' else grid_overlay
            img = aimg = gf(plain)
        if any(nav.flags()):                                     # numbered objects, click snapping, player tracking, path walking
            self.blobs = self.ids.assign(nav.find_blobs(plain))
            self.tracker.update(plain, self.blobs, self.nav_last_key)
            self._pic_size = plain.size
            if nav.flags()[0] and self.blobs:
                aimg = img = nav.draw_marks(aimg, self.blobs)
        self.nav_last_key = None
        self.frames.append((el, img))
        if _nt.ON:
            self.nt.tick(el, view)
        if REVIEW and el - self.hist_t >= 1.5:
            self.hist.append((el, view.resize((256, 160))))
            self.hist_t = el
        self.steps += 1
        self._frame, self._skey = frame, skey

        self._tune_poll(el)
        if not MANAGER.ready():
            return self._scout_action(obs, tools, el, skey)

        plan_action = None
        if self.pending is not None:
            future, requested, origin = self.pending
            if np.abs(origin - small).mean() >= BIG_CHANGE:
                self.plan_scene_changed = True
            ready = future.done()                                         # concurrent server: the actor keeps playing while the planner thinks
            if ready:
                self.pending = None
                reply = future.result()
                self.coach_lat = el - requested
                if reply and reply.strip():
                    self.coach_replies.append((requested, reply.strip()))
                    from lv.backend import PLANNER, COACH_THINK
                    self.card_hist.append((requested, getattr(PLANNER or MANAGER, 'last_thought', '') if COACH_THINK else '', reply.strip()))
                if 0 <= el - requested <= MAX_PLAN_AGE_S and not self.plan_scene_changed:
                    self.last_plan_reply = reply
                    plan_action = self._read_plan(reply, requested, self.coach_applied)
                elif (COACH or _concurrent()) and el - requested >= 0:
                    self.last_plan_reply = reply
                    self._read_plan(reply, requested, self.coach_applied)            # too old to act on, but what it learned still counts
                    self.dropped_plans += 1
                else:
                    self.dropped_plans += 1
                self._card_finished(el, reply)

        since = None if self.plan_t is None else el - self.plan_t
        need_plan = self.pending is None and (since is None or since >= (_nt.HEARTBEAT_S if self.nt.off else T('PLAN_EVERY_S'))
                     or (self.frozen >= 3 and since >= T('PLAN_MIN_GAP_S'))
                     or (delta > BIG_CHANGE and since >= T('PLAN_MIN_GAP_S'))
                     or (self._looping() and since >= T('PLAN_MIN_GAP_S') and not self.nt.off))

        if need_plan:                                # ask for the coach card in the background; the model acts this step as well
            self.plan_t = el
            self.plan_scene_changed = False
            self.pending = (self._request_plan(info, el, refused), el, small.copy())
        restart = self._restart_key(el)
        step_key = self._goto_key(plain)                         # GGA_NAV: a walk the player asked for goes on without a model call
        if step_key:
            self.mode, text = 'nav', f'tap {step_key}'
        elif restart:                                  # GGA_RESTART: the run is over and the player is stuck: press the key the brief names for restarting
            self.mode, text = 'restart', f'tap {restart}'
            print(f'restart at {el:.0f}s: tap {restart}', flush=True)
        elif plan_action:
            self.mode, text = 'plan', plan_action
        else:
            self.mode = 'act'
            self.last_actor_text = self._lag_prompt(self._act_prompt(info, el, refused, skey))
            measured = self._measured_player()
            if measured and 'Screenshot: NOW' in self.last_actor_text:
                i = self.last_actor_text.rfind('Screenshot: NOW')
                self.last_actor_text = self.last_actor_text[:i] + measured + ' ' + self.last_actor_text[i:]
            older, note = self._multi_images(el)             # GGA_MULTI: earlier screenshots in a slow or turn-based game
            prev, pnote = self._prev_image(el)               # GGA_PREV: the picture of the previous answer with that answer drawn on it
            if prev is not None:
                older, note = [prev] + older, (pnote if not note else pnote + ' ' + note)
            if note and 'Screenshot: NOW' in self.last_actor_text:
                i = self.last_actor_text.rfind('Screenshot: NOW')
                self.last_actor_text = self.last_actor_text[:i] + note + ' ' + self.last_actor_text[i:]
            self._act_images = older + [aimg]
            text = MANAGER.generate(self._actor_system(), self._act_images, self.last_actor_text, '',
                                    T('ACT_MAX_TOKENS'), 'see' if SEE else 'line')
            if _nt.SELFCHECK and self.nt.pace in ('slow', 'turn') and self.frozen < 3:
                text = self._self_check(text, info, el, aimg, skey)
            self.zoom_box = None
            if self._zoom_ok():                                  # GGA_ZOOM: the player asked for a closer look: a second call with the enlarged part
                text = self._zoom_pass(text, aimg, plain, el)

        ops = [o for o in adapt_keys(parse_program(text), self.brief) if o['op'] != 'crop']     # a crop request is answered above, never played
        ops = self._nav_ops(ops, plain)
        if self._turn_mode() and ops:
            ops = [dict(ops[0], n=1) if ops[0]['op'] == 'tap' else ops[0]]                    # one move per reply in a turn-based game
        if not ops:                          # empty / unparseable reply: plays nothing new (the running program goes on)
            ops, self.mode = [{'op': 'continue'}], self.mode + '+empty'
        if len(ops) == 1 and ops[0]['op'] == 'tap' and ops[0]['n'] == 1 and ops[0]['key'] in nav.DIR:
            self.nav_last_key = ops[0]['key']
        comp = Compiler(W, H, self.table, self.pointer, self.crop)
        action = comp.compile(ops, self.use_sequence)
        self.pointer = (comp.px, comp.py)
        self.last_tool = action.tool
        cmd = fmt_program(ops) or 'skip'
        self.last_action = f'[{self.mode}] {cmd}'
        self.last_prog_s = _prog_seconds(ops)
        see = re.search(r'SEE:\s*(.*)', text or '') if self.mode.startswith('act') else None
        said = see.group(1) if see else (re.sub(r'^\s*ACT\s*:\s*', '', (text or '').split('=>')[0]) if '=>' in (text or '') and self.mode.startswith('act') else '')
        entry = {'t': el, 'land': el + _land_s(), 'step': self.steps, 'cmd': cmd, 'change': None, 'key': skey if ops else None, 'see': said[:140], 'mode': self.mode,
                 'ops': copy.deepcopy(ops) if self.mode in ('act', 'plan') else None, 'brief': self.brief_v if self.mode.startswith('act') else None, 'zoom': getattr(self, 'zoom_box', None)}
        self.log.append(entry)
        if entry['brief']:
            self.trace.append(entry)                 # the same dict: the log fills in change / result when the next screenshot arrives
            del self.trace[:-500]
        if _nt.ON and self.mode.startswith('act') and ops:
            self.nt.decision(el, cmd, view)
        return action

    def _scout_action(self, obs, tools, el, skey):
        if self._turn_mode():      # turn-based: random keys only cost moves; wait for the model's reply
            self.mode, self.last_tool, self.last_action = 'wait-turn', 'skip', 'skip (turn-based, model busy)'
            return Action('skip')
        # Credit a screen change to the explorer only after one of its own turns.
        if self.scout_step != self.steps - 1:
            self.scout.arm = None
            self.scout.prev = None
            self.scout.static_run = 0
        self.scout_step = self.steps
        action = self.scout.step(obs, tools)
        for p in action.params.get('steps', [action.params]):
            if 'x' in p and 'y' in p:
                self.pointer = (p['x'], p['y'])
        cmd = 'CPU ' + action.tool + ' (pixel coordinates) ' + json.dumps(action.params, separators=(',', ':'))[:140]
        self.mode, self.last_tool, self.last_action, self.last_prog_s = 'scout', action.tool, cmd, None
        self.log.append({'t': el, 'step': self.steps, 'cmd': cmd, 'change': None, 'key': skey})
        return action

    def _measured_player(self):
        """GGA_TRACK: a sentence the harness measured itself (which object moves when the arrow keys are tapped), or ''. The models name objects by looks and get it wrong (kaggle_56)."""
        if not nav.flags()[2]:
            return ''
        got = self.tracker.identified()
        pic = getattr(self, '_pic_size', None) or self._frame.size
        if got:
            (px, py), col = got
            x, y = int(px * 999 / pic[0]), int(py * 999 / pic[1])
            self.measured = (col, (x, y))                        # kept: the tracker may lose the proof later (the player stands still), the object is still the player
        elif getattr(self, 'measured', None):
            col, (x, y) = self.measured
            same = [b for b in self.blobs if sum(abs(float(u) - float(v)) for u, v in zip(b['colour'], col)) <= 60]
            if not same:
                return ''
            x, y = same[0]['x'], same[0]['y']
        else:
            return ''
        near = min(self.blobs, key=lambda b: (b['x'] - x) ** 2 + (b['y'] - y) ** 2) if self.blobs else None
        tag = f" (number {near['id']})" if near and (near['x'] - x) ** 2 + (near['y'] - y) ** 2 < 60 ** 2 and nav.flags()[0] else ''
        return (f"MEASURED BY THE GAME HARNESS, more reliable than names: the object that moves when you tap the arrow keys is the {nav.colour_name(col)} one near x={x} y={y}{tag}. "
                'That is YOU, the player. Every other object, whatever its name or look, is not you: do not walk to it as if it were a goal and do not call it the player.')

    def _blob(self, i):
        return next((b for b in self.blobs if b['id'] == i), None)

    def _nav_ops(self, ops, plain):
        """mark / goto resolved, clicks snapped onto the nearest object (GGA_SNAP), a tap the tracker knows is blocked here swapped for another direction (GGA_TRACK)."""
        marks, snap_on, track, _ = nav.flags()
        out = []
        for o in ops:
            if o['op'] == 'mark':
                b = self._blob(o['id'])
                if b:
                    out.append({'op': 'click', 'xy': (b['x'], b['y']), 'b': o['b']})
                    print(f"nav: {'mark' if o['b'] == 'left' else 'rmark'} {o['id']} -> click {b['x']} {b['y']} ({b['colour']})", flush=True)
                else:
                    print(f"nav: mark {o['id']} does not exist (marks 1-{len(self.blobs)}): nothing played", flush=True)
                continue
            if o['op'] in ('hmark', 'cmark', 'dmark'):
                b, b2 = self._blob(o['id']), self._blob(o.get('id2', o['id']))
                if b and b2:
                    xy = (b['x'], b['y'])
                    new = {'hmark': {'op': 'move', 'xy': xy, 'ms': o.get('ms', 0)}, 'cmark': {'op': 'clicks', 'xy': xy, 'n': o.get('n', 10)},
                           'dmark': {'op': 'drag', 'xy': xy, 'xy2': (b2['x'], b2['y'])}}[o['op']]
                    out.append(new)
                    print(f"nav: {o['op']} {o['id']}" + (f" {o['id2']}" if 'id2' in o else '') + f" -> {new['op']} {xy[0]} {xy[1]}", flush=True)
                else:
                    print(f"nav: {o['op']} {o['id']} does not exist: nothing played", flush=True)
                continue
            if o['op'] == 'goto':
                b = self._blob(o['id'])
                if b and nav.flags()[3]:
                    w, h = plain.size
                    print(f"nav: goto {o['id']} from {self.tracker.pos}, tile {self.tracker.tile}", flush=True)
                    self.goto = {'target': (b['x'] * w / 999.0, b['y'] * h / 999.0), 'left': 40, 'nav': nav.GridNav(self.tracker)}
                continue
            if snap_on and o['op'] in ('click', 'clicks', 'move') and self.blobs:
                xy, hit = nav.snap(o['xy'], self.blobs, 40)
                if hit:
                    print(f"nav: snap {o['xy']} -> {(int(xy[0]), int(xy[1]))} (mark {hit['id']})", flush=True)
                    o = dict(o, xy=(int(xy[0]), int(xy[1])), snapped=True)
            if track and o['op'] == 'tap' and o['n'] == 1 and len(ops) == 1 and self.tracker.blocked(o['key']):
                alt = self.tracker.alternative(o['key'])
                if alt:
                    print(f"nav: {o['key']} bumped here before -> {alt}", flush=True)
                    o = dict(o, key=alt)
                    self.mode += '+unblock'
            out.append(o)
        return out

    def _goto_key(self, plain):
        g = self.goto
        if not g:
            return None
        g['left'] -= 1
        k = g['nav'].next_key(plain, g['target']) if g['left'] >= 0 else None
        if k not in nav.DIR:
            print(f"nav: goto ends ({'arrived' if k == 'arrived' else 'no path' if g['left'] >= 0 else 'step limit'})", flush=True)
            self.goto = None
            return None
        return k

    def _turn_mode(self):
        """True when the coach has judged (PACE line) that nothing moves until a key is pressed."""
        return TURN and self.game_model.get('PACE', '').lower().startswith('turn')


    def _memory(self):
        return MEMORY

    def _looping(self):
        if len(self.log) < 4:
            return False
        last = list(self.log)[-4:]
        same = len({e['cmd'] for e in last}) == 1
        changes = [e['change'] for e in last if e['change'] is not None]
        return same and bool(changes) and max(changes) < 0.02

    # -- prompts ---------------------------------------------------------------------------------------
    def _make_card(self, frame, info):
        self.card = {'lines': '', 'keys': None, 'mouse': True}      # set first: a failed call must not repeat every step
        try:
            text = MANAGER.generate(SYSTEM_CARD, [frame], self._brief(info), 'GENRE:', 120, 'card')
            self.card = parse_card(text, self.brief)
            if self.card['keys']:
                restrict(self.card['keys'], True)      # keys limited; the mouse stays (menus need clicks)
            print('game card:', self.card['lines'], flush=True)
        except Exception as e:
            print('card error:', repr(e)[:200], flush=True)

    def _brief(self, info):
        parts = []
        for key in ('title', 'genre'):
            if info.get(key):
                parts.append(f'{key.capitalize()}: {info[key]}')
        parts.append(f"Brief: {info.get('description', '')}")
        parts.append(f"Controls: {info.get('controls', '')}")
        if self.brief:
            parts.append(brief_hint(self.brief))
        if self.card and self.card['lines']:
            parts.append('GAME CARD (' + self.card['lines'] + ')')
        return '\n'.join(parts)


    def _time(self, info, el):
        rem = info.get('remaining_s')
        return f'Game time: {el:.0f} s played' + (f', {float(rem):.0f} s left.' if rem is not None else '.') + ('\n' + self.input_feedback if self.input_feedback else '')


