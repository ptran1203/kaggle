# Derived from the public Kaggle notebook "0.294 | Qwen3.8-Flash-Next 125B + Background Coach" by lightningv08
# (https://www.kaggle.com/code/lightningv08/0-294-qwen3-8-flash-next-125b-background-coach), itself built on
# nihilisticneuralnet's QwenFN agent. Kept as the v2 baseline; edits are marked "# LOCAL:".
import json  # LOCAL: was imported in an earlier notebook cell
from lv.backend import MANAGER, restrict  # LOCAL: backend lives in its own module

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

import contextlib, copy, dataclasses, io, os, re, time, hashlib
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
def T(key):
    return MANAGER.timing[key]


TRAIL_HOLD_MS = 1600     # a final open-ended hold lasts this long (covers the next think time, then releases)
MAX_PROGRAM_MS = 5000
IMG_SIDE = int(__import__('os').environ.get('GGA_IMG_SIDE', 1024))  # LOCAL: env override
# screenshot long side handed to the processor
FROZEN_EPS = 0.004       # mean |diff| (0..1) under which the screen counts as unchanged
BIG_CHANGE = 0.22        # scene change (level / game over / menu) -> re-plan
UNSTICK_AFTER = 6        # frozen replies before scripted probes are interleaved
GRID_OVERLAY = True      # faint 0-999 axis grid drawn on the screenshot (axis-grid grounding scaffold)

COMMANDS = '''Commands (coordinates are on a 0-999 grid over the screenshot: x 0=left..999=right, y 0=top..999=bottom; the faint magenta lines and labels mark every 100 units; MS = milliseconds):
  click X Y               left click
  rclick X Y              right click
  clicks X Y N            N fast left clicks on one spot (N up to 40, about 16 per second)
  move X Y [MS]           move the pointer there (hover / aim), then wait MS
  drag X1 Y1 X2 Y2        press at X1 Y1, drag to X2 Y2, release
  tap KEY [N]             press KEY once (or N times)
  hold KEYS [MS]          hold keys together for MS, join keys with + (example: hold ArrowRight+Space 400)
  hold KEYS+Mouse X Y [MS]  also hold the left mouse button with the pointer at X Y (aim and fire)
  continue                keep the current input program running (use alone)
  wait MS                 replace the active input with a neutral wait
  type TEXT               type letters
Keys: single characters (w a s d r 1 2 ...) or ArrowLeft ArrowRight ArrowUp ArrowDown Space Enter Escape Shift Tab Backspace.
Chain commands with ";" to make a short program that runs in order, e.g.
  hold ArrowRight 500; hold ArrowRight+ArrowUp 300; hold ArrowRight
  clicks 480 520 15; click 850 200
  hold w+Mouse 610 340 600; hold d+Mouse 650 330
A hold without MS at the end lasts until your next reply. The game keeps running until your reply arrives. A new input replaces the running program; continue preserves it.'''

OCR = __import__('os').environ.get('GGA_OCR', '0') == '1'  # LOCAL: on-screen text (lv/ocr.py) on/off
MARKS = __import__('os').environ.get('GGA_MARKS', '0') == '1'  # LOCAL: numbered boxes (set-of-mark) on/off
if MARKS:
    COMMANDS += '''
  mark N                  click the centre of numbered box N drawn on the screenshot (exact; use it for buttons, icons and other targets that have a box; the list of boxes is given with each screenshot)'''

SYSTEM_ACT = f'''You are an expert video-game player controlling a real-time browser game from screenshots. The game keeps running while you think, so act decisively and keep inputs going. The score counts in-game progress (points, money, levels, distance, ...); doing nothing scores 0.

{COMMANDS}

How to play well:
- Follow the brief, the controls, and the NOTES from your coach.
- If a title, menu, pause, level-complete or game-over screen shows, get back into play: click its button (Play, Start, Retry, Continue, OK, Next) or press the key it names (often Enter or Space).
- The game starts on the FIRST press and does not wait for you: press the start key ONCE and put the first gameplay inputs, chosen from what you see now, in the SAME line. Never repeat the start key. A line made of waits does nothing.
- Click exactly on the centre of the buttons and targets you see.
- If recent inputs caused no visible change, do something different.
- The magenta grid lines are a coordinate aid, not part of the game.
Reply with ONE line of commands and nothing else.'''

SEE = os.environ.get('GGA_SEE', '1') == '1'          # the actor first writes one line on what it sees (GGA_SEE=0: commands only); agent_code arms flip it per attempt
MEMORY = ''      # what earlier attempts in this game did and how long they lasted; agent_code keeps it up to date
SYSTEM_ACT_SEE = SYSTEM_ACT.replace('Reply with ONE line of commands and nothing else.',
    'Reply with exactly two lines. SEE: one short sentence on where the player is relative to the line, hazards or targets '
    '(left/right/above/below, near/far) and the state of the game. ACT: ONE line of commands that reacts to what you saw.')

AHEAD = os.environ.get('GGA_AHEAD', '0') == '1'      # time-aware actor: two screenshots (before, NOW) + measured reply delay, it predicts where things will be when its inputs land
SYSTEM_ACT_AHEAD = SYSTEM_ACT.replace('Reply with ONE line of commands and nothing else.',
    'Reply with exactly two lines. SEE: ONE short sentence that predicts the situation when your inputs land (what moves where, how fast, '
    'where the player will be, what to reach or avoid then). ACT: ONE line of commands for THAT moment, not for the screenshot as it is now.')

SYSTEM_PLAN = f'''You are an expert video-game player and coach for a real-time browser game you have never seen. You get screenshots from the last seconds (oldest first, the last one is NOW), the brief, your previous notes, and a log of recent inputs with how much the screen changed after each. Work out how this game is played and how to score more, then give the next inputs. The score counts in-game progress (points, money, levels, distance, ...); doing nothing scores 0.

{COMMANDS}

Tactics by kind of game:
- Clicker / idle / tycoon / management: click the main money source fast (clicks), buy upgrades and producers whenever affordable, keep buying.
- Platformer / runner: move toward the goal (usually right), jump over gaps, hazards and enemies, collect items.
- Shooter / arena / space: keep moving, aim at enemies and fire continuously, dodge bullets.
- Puzzle / board / match / line-drawing: understand the rule, make deliberate moves that make progress, never repeat moves that did nothing.
- Racing / driving: hold accelerate, steer to stay on the track.
- Roguelike / adventure / exploration: explore, fight, pick up items, take exits or stairs to progress, avoid dying.
- Sports / physics / rhythm / typing: time inputs to what the screen shows.
- Title / menu / game-over screens: click Play/Start/Retry or press the key shown (Enter, Space). The game starts at once and does not wait: ACT must press the start key ONCE and already include the first gameplay inputs. PLAN must say what to do AFTER the start, never just "press Space".

Reflect like a coach reviewing a replay: if the score stopped rising, a life was lost or the game ended, say in LEARNED what caused it and how to avoid it; keep what worked, drop what did not. Ignore the magenta grid lines, they are not part of the game.

Reply in exactly this format, one short line each:
SCREEN: what is on screen now
SCORE: the score, money or level shown, or ?
LEARNED: what the inputs did and did not do so far
PLAN: the best concrete tactic for the next 30 seconds (where to click, which keys, what to avoid)
ACT: one line of commands to run now'''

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
    if NAMED_KEYS and len(k) > 1 and k not in NAMED_KEYS:
        return NAMED_LOWER.get(k.lower())
    return k


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


# ---- command language: parse -> ops -----------------------------------------------------------------
_VERBS = {'click', 'lclick', 'rclick', 'rightclick', 'dblclick', 'doubleclick', 'clicks', 'move', 'hover', 'aim',
          'drag', 'swipe', 'tap', 'press', 'key', 'hold', 'keys', 'wait', 'sleep', 'idle', 'type', 'skip', 'noop', 'continue'}


def _pick_line(text):
    text = text.replace('`', ' ').replace('*', ' ')
    m = re.search(r'ACT\s*:\s*([^\n]*)', text)
    if m and m.group(1).strip():
        return m.group(1)
    for line in text.splitlines():
        words = line.replace(';', ' ').split()
        if words and words[0].lower().rstrip(':') in _VERBS:
            return line
    return text.splitlines()[0] if text.strip() else ''


def parse_program(text):
    ops = []
    for part in re.split(r'[;|]', _pick_line(text)):
        toks = re.sub(r'[,()=]', ' ', part).split()
        if not toks:
            continue
        verb = toks[0].lower().rstrip(':')
        args = toks[1:]
        nums = [float(a) for a in args if _NUM.match(a)]
        words = [a for a in args if not _NUM.match(a)]
        xy = lambda i=0: (_clamp(int(nums[i]), 0, 999), _clamp(int(nums[i + 1]), 0, 999))
        try:
            if verb in ('click', 'lclick') and len(nums) >= 2:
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
    return ops


START_KEYS = {'Space', 'Enter'}


def sanitize(ops):
    """FIX: actor lines that mash the start key or do nothing. Start-key taps count once per line (the game starts on the
    first press); a line with no real input becomes empty so the normal empty-reply path (repeat / probe) takes over."""
    out, started = [], False
    for o in ops:
        if o['op'] in ('tap', 'hold'):                       # keys the harness rejects (e.g. an em dash) would skip the step
            keys = [k for k in ([o['key']] if o['op'] == 'tap' else o['keys']) if k.isascii() and k.isprintable()]
            if not keys:
                continue
            if o['op'] == 'hold':
                o = dict(o, keys=keys)
        if o['op'] == 'tap' and o['key'] in START_KEYS:
            if started:
                continue
            started, o = True, dict(o, n=1)
        out.append(o)
    real = [o for o in out if o['op'] not in ('wait', 'continue') and not (o['op'] == 'hold' and not o['keys'] and not o['buttons'] and not o['xy'])]
    return out if real or any(o['op'] == 'continue' for o in out) else []


def fmt_program(ops):
    out = []
    for o in ops:
        k = o['op']
        if k == 'continue':
            out.append('continue')
        elif k == 'click':
            out.append(f"{'click' if o['b'] == 'left' else 'rclick'} {o['xy'][0]} {o['xy'][1]}")
        elif k == 'clicks':
            out.append(f"clicks {o['xy'][0]} {o['xy'][1]} {o['n']}")
        elif k == 'move':
            out.append(f"move {o['xy'][0]} {o['xy'][1]}" + (f" {o['ms']}" if o['ms'] else ''))
        elif k == 'drag':
            out.append(f"drag {o['xy'][0]} {o['xy'][1]} {o['xy2'][0]} {o['xy2'][1]}")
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
    def __init__(self, W, H, table, pointer):
        self.W, self.H, self.t = W, H, table
        self.px, self.py = pointer if pointer else (W // 2, H // 2)

    def pix(self, xy):
        return (int(round(xy[0] * (self.W - 1) / 999)), int(round(xy[1] * (self.H - 1) / 999)))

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


# ---- pixels ------------------------------------------------------------------------------------------------
def _small(img):
    return np.asarray(img.convert('L').resize((96, 54), Image.BILINEAR), dtype=np.float32) / 255.0


def _screen_key(small):
    q = (small[::6, ::6] * 7).astype(np.uint8)   # coarse: robust to small HUD/timer changes
    return hashlib.md5(q.tobytes()).hexdigest()[:12]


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
def find_marks(frame, limit=8):
    """Button-like regions as [(n, x, y, (x0, y0, x1, y1))]: centre on the 0-999 grid, box as 0-1 fractions.
    A region is a compact area whose colour/brightness differs from its surroundings (buttons, icons, sprites)."""
    from scipy import ndimage
    small = frame.convert('L').resize((160, 100), Image.BILINEAR)
    g = np.asarray(small, dtype=np.float32)
    mask = np.abs(ndimage.uniform_filter(g, 3) - ndimage.uniform_filter(g, 15)) > 28
    mask = ndimage.binary_closing(mask, np.ones((3, 3)))
    lab, _ = ndimage.label(mask)
    h, w = g.shape
    found = []
    for i, box in enumerate(ndimage.find_objects(lab), 1):
        if box is None:
            continue
        ys, xs = box
        bh, bw = ys.stop - ys.start, xs.stop - xs.start
        area = int((lab[box] == i).sum())
        if 4 <= bh <= h * 0.35 and 8 <= bw <= w * 0.6 and area >= 0.4 * bh * bw:
            found.append((area, (xs.start / w, ys.start / h, xs.stop / w, ys.stop / h)))
    found.sort(reverse=True)
    found = sorted(found[:limit], key=lambda f: (round(f[1][1] * 8), f[1][0]))     # reading order
    out = []
    for n, (_, b) in enumerate(found, 1):
        out.append((n, int((b[0] + b[2]) / 2 * 999), int((b[1] + b[3]) / 2 * 999), b))
    return out


def draw_marks(img, marks):
    im = img.copy()
    d = ImageDraw.Draw(im)
    w, h = im.size
    font = _font(max(12, min(w, h) // 28))
    for n, _, _, (x0, y0, x1, y1) in marks:
        box = (x0 * w, y0 * h, x1 * w, y1 * h)
        d.rectangle(box, outline=(255, 220, 0), width=2)
        d.rectangle([box[0], box[1], box[0] + 16, box[1] + 18], fill=(255, 220, 0))
        d.text((box[0] + 3, box[1] + 1), str(n), fill=(0, 0, 0), font=font)
    return im


# ---- brief reader (new) ---------------------------------------------------------------------------------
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
    if brief['arrows'] and brief['wasd']:
        keys = list(dict.fromkeys(keys + ARROWS + WASD))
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
    b['start_keys'] = list(dict.fromkeys([r.lower() for r in restart] + [k for k in b['named'] if k in ('Space', 'Enter')]
                                         + ['Enter', 'Space']))[:5]
    return b


def brief_hint(b):
    """One line for the prompts."""
    parts = []
    if b['arrows'] and b['wasd']:
        parts.append('arrows or WASD to move')
    elif b['move']:
        parts.append(('arrow keys' if b['move'] is ARROWS else 'WASD') + ' to move')
    other = b['named'] + b['letters']
    if other:
        parts.append('keys ' + ' '.join(other))
    if b['mouse']:
        parts.append('mouse' + (' (hold the left button: hold Mouse X Y)' if b['hold_fire'] else ' (click)'))
    return 'KEYS from the brief: ' + ('; '.join(parts) if parts else 'not stated (try arrows, Space, Enter, mouse)')


def adapt_keys(ops, b):
    """Translate movement keys to the set this game uses (w -> ArrowUp in an arrows-only game, and back)."""
    if not b['move'] or (b['arrows'] and b['wasd']):
        return ops
    other = WASD if b['move'] is ARROWS else ARROWS
    table = {o: m for o, m in zip(other, b['move']) if o not in b['letters']}
    for o in ops:
        if o['op'] == 'tap':
            o['key'] = table.get(o['key'], o['key'])
        elif o['op'] == 'hold':
            o['keys'] = list(dict.fromkeys(table.get(k, k) for k in o['keys']))
    return ops


def find_buttons(frame, limit=5):
    """Click points (0-999 grid) for buttons or text bands on a still screen, top to bottom.

    A band is a run of rows in the middle 70% of the screen with many strong edges (letters, button borders); its
    click point is the middle of its edges. Menus usually put Play/Start first."""
    g = np.asarray(frame.convert('L').resize((200, 125), Image.BILINEAR), dtype=np.float32)
    edges = (np.abs(np.diff(g, axis=0))[:, :-1] + np.abs(np.diff(g, axis=1))[:-1, :]) > 40
    rows, cols = edges.shape
    x0, x1 = int(cols * 0.15), int(cols * 0.85)
    count = edges[:, x0:x1].sum(axis=1)
    out, start = [], None
    for r in range(rows + 1):
        hot = r < rows and count[r] >= 3
        if hot and start is None:
            start = r
        elif not hot and start is not None:
            if r - start >= 2:
                ys, xs = np.nonzero(edges[start:r, x0:x1])
                out.append((int((xs.mean() + x0) * 999 / (cols - 1)), int((start + r) / 2 * 999 / (rows - 1))))
            start = None
    return out[:limit]


# deterministic probes for a screen that ignores the model's inputs (menus, focus, game-over)
UNSTICK = [
    'click 500 500', 'tap Enter', 'tap Space', 'click 500 620', 'click 500 760', 'tap r',
    'click 500 380', 'hold ArrowRight 600; tap ArrowUp', 'click 500 880', 'tap Escape',
]


from concurrent.futures import ThreadPoolExecutor
from lv.explorer import Explorer  # LOCAL: package import
from lv import ocr as _ocr  # LOCAL

# Game state is owned by step(). The worker only receives a frozen prompt and images.
PLAN_WORKER = ThreadPoolExecutor(max_workers=1)
OCR_WORKER = ThreadPoolExecutor(max_workers=1)   # LOCAL
MAX_PLAN_AGE_S = float(__import__('os').environ.get('GGA_MAX_PLAN_AGE', 4.0))  # LOCAL: env override


class Agent:
    def __init__(self):
        self.last_elapsed = float('inf')
        self.table, self._tools_id = ToolTable([]), None
        self._new_game()

    # -- per-game state --------------------------------------------------------------------------------
    def _new_game(self):
        self.scout = Explorer()
        self.scout_step = -2
        self.pending = None
        self.last_plan_reply = ''
        self.dropped_plans = 0
        self.steps = 0
        self.notes = ''
        self.notes_t = 0.0                   # game time of the screenshot the notes were written from
        self.plan_t = None
        self.log = deque(maxlen=8)          # {'t', 'cmd', 'change', 'key'}
        self.frames = deque(maxlen=48)      # (elapsed, PIL image)
        self.prev_small = None
        self.frozen = 0
        self.scores = deque(maxlen=6)
        self.pointer = None
        self.use_sequence = True
        self.seq_refusals = 0
        self.last_tool = None
        self.noop = {}                      # screen_key -> set of commands that changed nothing there
        self.unstick_i = 0
        self.last_action = 'none'
        self.mode = ''
        self.brief = None                   # read_brief(info), on the first observation of the game
        self.card = None                    # parse_card(...): the game card made from the first screenshot
        restrict(None)
        self.buttons = {}                   # screen_key -> click points found on that screen
        self.last_good = None               # the last program after which the screen moved
        self.marks = []
        self.texts, self.ocr_future, self.ocr_t, self.ocr_tried = [], None, -99.0, {}   # LOCAL: OCR state

    # -- public interface ------------------------------------------------------------------------------
    def step(self, obs, tools):
        try:
            action = self._step(obs, tools)
        except Exception as e:
            print('agent error:', repr(e)[:300])
            action = Action('skip')
        return action

    # -- core --------------------------------------------------------------------------------------------
    def _step(self, obs, tools):
        el = float(getattr(obs, 'elapsed_s', 0.0) or 0.0)
        if el < self.last_elapsed - 0.5:
            self._new_game()
        self.last_elapsed = el
        self.input_feedback = describe_inputs(obs)
        if id(tools) != self._tools_id:
            self.table, self._tools_id = ToolTable(tools), id(tools)

        info = getattr(obs, 'info', None) or {}
        if self.brief is None:
            self.brief = read_brief(info)
        frame = Image.open(io.BytesIO(obs.image)).convert('RGB')
        if CARD and self.card is None and MANAGER.ready():
            self._make_card(frame, info)
        W = int(info.get('width') or frame.size[0])
        H = int(info.get('height') or frame.size[1])

        # screen-change feedback for the previous input
        small = _small(frame)
        delta = 1.0 if self.prev_small is None else float(np.abs(small - self.prev_small).mean())
        motion = 0.0
        recent = list(getattr(obs, 'frames', None) or [])
        if len(recent) >= 2:
            a, b = _jpeg_of(recent[0]), _jpeg_of(recent[-1])
            if a and b:
                motion = float(np.abs(_small(Image.open(io.BytesIO(b))) - _small(Image.open(io.BytesIO(a)))).mean())
        active = max(delta, motion) if self.prev_small is not None else 1.0
        if self.log and self.log[-1]['change'] is None:
            self.log[-1]['change'] = delta
            if active >= FROZEN_EPS and self.log[-1].get('ops'):
                self.last_good = self.log[-1]['ops']
            if active < FROZEN_EPS and self.log[-1]['key']:
                self.noop.setdefault(self.log[-1]['key'], set()).add(self.log[-1]['cmd'])
        self.prev_small = small
        self.frozen = self.frozen + 1 if active < FROZEN_EPS else 0
        skey = _screen_key(small)

        refused = _refusal(getattr(obs, 'last_action', None))
        if refused and self.last_tool == 'sequence':
            self.seq_refusals += 1
            if self.seq_refusals >= 3:
                self.use_sequence = False      # harness keeps refusing programs: degrade to single tools
        elif self.last_tool == 'sequence':
            self.seq_refusals = 0

        img = frame.copy()
        img.thumbnail((IMG_SIDE, IMG_SIDE))
        if GRID_OVERLAY:
            img = grid_overlay(img)
        self.marks = []
        if MARKS:                                    # LOCAL: numbered boxes on the current frame
            try:
                self.marks = find_marks(frame)
                img = draw_marks(img, self.marks)
            except Exception as e:
                print('marks error:', repr(e)[:120])
        self.frames.append((el, img))
        self.steps += 1
        self._frame, self._skey = frame, skey
        if OCR:                                      # LOCAL: non-blocking text read, refreshed about every 1.5 s
            if self.ocr_future is not None and self.ocr_future.done():
                try:
                    self.texts = self.ocr_future.result()
                except Exception as e:
                    print('ocr error:', repr(e)[:120])
                self.ocr_future = None
            if self.ocr_future is None and el - self.ocr_t >= 1.5:
                self.ocr_t = el
                self.ocr_future = OCR_WORKER.submit(_ocr.read, frame.copy())

        if not MANAGER.ready():
            return self._scout_action(obs, tools, el, skey)

        plan_action = None
        if self.pending is not None:
            future, requested, origin = self.pending
            if np.abs(origin - small).mean() >= BIG_CHANGE:
                self.plan_scene_changed = True
            if not future.done():
                return self._scout_action(obs, tools, el, skey)
            self.pending = None
            reply = future.result()
            if 0 <= el - requested <= MAX_PLAN_AGE_S and not self.plan_scene_changed:
                self.last_plan_reply = reply
                plan_action = self._read_plan(reply, requested)
            else:
                self.dropped_plans += 1

        since = None if self.plan_t is None else el - self.plan_t
        need_plan = (since is None or since >= T('PLAN_EVERY_S')
                     or (self.frozen >= 3 and since >= T('PLAN_MIN_GAP_S'))
                     or (delta > BIG_CHANGE and since >= T('PLAN_MIN_GAP_S'))
                     or (self._looping() and since >= T('PLAN_MIN_GAP_S')))

        if plan_action:
            self.mode, text = 'plan', plan_action
        elif self.frozen >= UNSTICK_AFTER and self.frozen % 2 == 0 and not need_plan:
            self.mode = 'unstick'
            text = self._unstick_text()
        elif need_plan:
            self.plan_t = el
            self.plan_scene_changed = False
            self.pending = (self._request_plan(info, el, refused), el, small.copy())
            return self._scout_action(obs, tools, el, skey)
        else:
            self.mode = 'act'
            if AHEAD:
                text = MANAGER.generate(SYSTEM_ACT_AHEAD, *self._ahead_inputs(info, el, refused, skey, img), '', T('ACT_MAX_TOKENS'), 'see')
            else:
                text = MANAGER.generate(SYSTEM_ACT_SEE if SEE else SYSTEM_ACT, [img], self._act_prompt(info, el, refused, skey), '',
                                        T('ACT_MAX_TOKENS'), 'see' if SEE else 'line')

        if MARKS and self.marks:                     # LOCAL: mark N -> click at the box centre
            by_n = {n: (x, y) for n, x, y, _ in self.marks}
            text = re.sub(r'mark\s+(\d)', lambda m: 'click %d %d' % by_n[int(m.group(1))] if int(m.group(1)) in by_n else '', text)
        ops = sanitize(adapt_keys(parse_program(text), self.brief))   # FIX: no start-key spam, no all-wait lines
        if not ops:                          # empty / unparseable reply: keep playing instead of skip
            if self.last_good and self.frozen < 2:
                ops, self.mode = copy.deepcopy(self.last_good), self.mode + '+repeat'
            else:
                ops, self.mode = parse_program(self._unstick_text()), self.mode + '+probe'
        comp = Compiler(W, H, self.table, self.pointer)
        action = comp.compile(ops, self.use_sequence)
        self.pointer = (comp.px, comp.py)
        self.last_tool = action.tool
        cmd = fmt_program(ops) or 'skip'
        self.last_action = f'[{self.mode}] {cmd}'
        self.log.append({'t': el, 'cmd': cmd, 'change': None, 'key': skey if ops else None,
                         'ops': copy.deepcopy(ops) if self.mode in ('act', 'plan') else None})
        return action

    def _ahead_inputs(self, info, el, refused, skey, img):
        """(images, prompt) for the time-aware actor: an older screenshot (~0.6 s back) and NOW, plus how long a reply takes to land."""
        from lv.backend import TIMINGS
        recent = TIMINGS['see'][-5:]
        lag = (sum(recent) / len(recent) if recent else 0.6) + 0.2          # model call + wait for the next 200 ms tick
        old = None
        for t, im in reversed(list(self.frames)[:-1]):
            if el - t >= 0.5:
                old = (t, im)
                break
        text = self._act_prompt(info, el, refused, skey).rsplit('The screenshot is NOW. Your commands:', 1)[0]
        if old is None:
            text += f'Your reply takes about {lag:.1f} s to reach the game, so the screenshot is already that old when your inputs land.'
            return [img], text + chr(10) + 'The screenshot is NOW. Your commands:'
        text += (f'Two screenshots: the first is {el - old[0]:.1f} s ago, the second is NOW. Compare them to see what moves and how fast. '
                 f'Your reply takes about {lag:.1f} s to reach the game, so what you see NOW is already {lag:.1f} s old when your inputs land: '
                 'extrapolate the movement and act for that moment.')
        return [old[1], img], text + chr(10) + 'Your commands:'

    def _ocr_action(self, obs, tools, el, skey):
        """A frozen screen that names a way forward (a Play button, 'press Space'): try that exactly, once each."""
        tried = self.ocr_tried.setdefault(skey, set())
        for cand in _ocr.actions(self.texts):
            if cand in tried:
                continue
            tried.add(cand)
            ops = adapt_keys(parse_program(cand), self.brief)
            info = getattr(obs, 'info', None) or {}
            comp = Compiler(int(info.get('width') or 1600), int(info.get('height') or 1000), self.table, self.pointer)
            action = comp.compile(ops, self.use_sequence)
            self.pointer = (comp.px, comp.py)
            self.mode, self.last_tool, self.last_action = 'ocr', action.tool, f'[ocr] {cand}'
            self.log.append({'t': el, 'cmd': cand, 'change': None, 'key': skey})
            return action
        return None

    def _scout_action(self, obs, tools, el, skey):
        if OCR and self.frozen >= 1:                 # LOCAL: exact start targets from OCR before blind probing
            a = self._ocr_action(obs, tools, el, skey)
            if a is not None:
                return a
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
        self.mode, self.last_tool, self.last_action = 'scout', action.tool, cmd
        self.log.append({'t': el, 'cmd': cmd, 'change': None, 'key': skey})
        return action

    def _unstick_text(self):
        """The next scripted probe: buttons found on this screen, the brief's start keys, then the generic list."""
        skey = self._skey
        if skey not in self.buttons:
            try:
                self.buttons[skey] = find_buttons(self._frame)
            except Exception:
                self.buttons[skey] = []
        cands = [f'click {x} {y}' for x, y in self.buttons[skey]]
        cands += [f'tap {k}' for k in (self.brief or {}).get('start_keys', [])]
        cands += [u for u in UNSTICK if u not in cands]
        text = cands[self.unstick_i % len(cands)]
        self.unstick_i += 1
        return text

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

    def _log_text(self, n):
        rows = []
        for e in list(self.log)[-n:]:
            ch = '?' if e['change'] is None else f"{100 * e['change']:.1f}%"
            rows.append(f"  t={e['t']:.0f}s: {e['cmd'][:90]} -> screen change {ch}")
        return '\n'.join(rows) if rows else '  (none yet)'

    def _warnings(self, refused, skey):
        w = []
        if refused:
            w.append(f'The game refused your previous input: {refused}')
        if self.frozen >= 3:
            w.append(f'The screen has not changed for {self.frozen} replies: your inputs are not working. '
                     'Try something different (click a visible button, Enter, Space, other keys).')
        if self._looping():
            w.append('You repeated the same input 4 times with almost no effect. Change it.')
        dead = sorted(self.noop.get(skey, ()))[:5]
        if dead:
            w.append('On this screen these inputs did nothing: ' + ' | '.join(d[:60] for d in dead))
        return '\n'.join(w)

    def _time(self, info, el):
        rem = info.get('remaining_s')
        return f'Game time: {el:.0f} s played' + (f', {float(rem):.0f} s left.' if rem is not None else '.') + ('\n' + self.input_feedback if self.input_feedback else '')

    def _ocr_text(self):
        if not (OCR and self.texts):
            return ''
        return 'Text read from the screen (OCR, may contain typos; x,y on the 0-999 grid): ' + '; '.join(
            f'"{s}"({x},{y})' for s, x, y in self.texts)

    def _marks_text(self):
        if not (MARKS and self.marks):
            return ''
        return ('Numbered boxes on the NOW screenshot (use "mark N"): '
                + '; '.join(f'{n}=({x},{y})' for n, x, y, _ in self.marks))

    def _act_prompt(self, info, el, refused, skey):
        text = [self._brief(info), self._time(info, el)]
        if self.notes:
            text.append(f'NOTES from your coach, written {el - self.notes_t:.0f} s ago from an older screenshot (the game moves on: if they disagree with the NOW screenshot, trust the screenshot):\n' + self.notes)
        if MEMORY:
            text.append(MEMORY)
        text.append('Recent inputs (oldest first):\n' + self._log_text(4))
        w = self._warnings(refused, skey)
        if w:
            text.append('WARNING: ' + w)
        mt = self._marks_text()
        if mt:
            text.append(mt)
        ot = self._ocr_text()
        if ot:
            text.append(ot)
        text.append('The screenshot is NOW. Your commands:')
        return '\n'.join(text)

    def _request_plan(self, info, el, refused):
        imgs = self._plan_images(el)
        text = [self._brief(info), self._time(info, el)]
        if self.notes:
            text.append(f'Your previous notes (written {el - self.notes_t:.0f} s ago):\n' + self.notes)
        if MEMORY:
            text.append(MEMORY)
        if self.scores:
            text.append('Score readings so far: ' + ', '.join(f'{t:.0f}s: {s}' for t, s in self.scores))
        text.append('Recent inputs (oldest first):\n' + self._log_text(8))
        w = self._warnings(refused, _screen_key(self.prev_small))
        if w:
            text.append('WARNING: ' + w)
        ages = ', '.join(f'{el - t:.0f} s ago' for t, _ in imgs[:-1])
        text.append(f'Screenshots: {ages + ", " if ages else ""}and NOW (last).')
        mt = self._marks_text()
        if mt:
            text.append(mt + ' (boxes on older screenshots may differ)')
        ot = self._ocr_text()
        if ot:
            text.append(ot)
        return PLAN_WORKER.submit(MANAGER.generate, SYSTEM_PLAN, [im for _, im in imgs], '\n'.join(text), 'SCREEN:',
                               T('PLAN_MAX_TOKENS'), 'plan')

    def _read_plan(self, out, el):
        fields = {}
        for line in out.splitlines():
            m = re.match(r'\s*(SCREEN|SCORE|LEARNED|PLAN|ACT)\s*:\s*(.*)', line)
            if m:
                fields[m.group(1)] = m.group(2).strip()
        notes = [f'{k}: {fields[k][:220]}' for k in ('SCREEN', 'LEARNED', 'PLAN') if fields.get(k)]
        if notes:
            self.notes = '\n'.join(notes)
            self.notes_t = el
        sc = fields.get('SCORE', '').strip()
        if sc and sc != '?':
            self.scores.append((el, sc[:24]))
        return 'ACT: ' + fields.get('ACT', '')

    def _plan_images(self, el):
        frames = list(self.frames)
        now = frames[-1]
        chosen = []
        for age in (8.0, 3.0):
            older = [f for f in frames[:-1] if f[0] <= el - age + 0.6]
            if older and all(older[-1][0] != c[0] for c in chosen):
                chosen.append(older[-1])
        return chosen + [now]