"""Pilot: the model writes a small Python program, the CPU runs it about 5 times a second, and the score tells the model whether to rewrite it.

Slow loop (all model effort goes into writing code):
  write   the model thinks as long as it needs (GGA_PILOT_TOKENS) and writes `def step(s):`; the old program keeps playing meanwhile
  run     step(s) is called every tick with what the screen shows (objects with colour / size / speed, the player found by pressing keys, the score)
  judge   the score readings during each program's run are kept per version (earned score, game overs, errors, which keys it used)
  fix     the next write sees the best program, the latest one and these facts; a program that does much worse than the best is replaced by the best
Generic parts only: nothing here knows a particular game. The program is checked and run in a small sandbox (no imports, no files, a time budget per tick).
"""
import ast
import math
import os
import random
import re
import sys
import time
from collections import Counter

from lv.ctrl import Controller, DIRS, TICK_MS

EVAL_S = float(os.environ.get('GGA_PILOT_EVAL', 25.0))      # seconds a program runs before the next rewrite is asked for
MIN_JUDGE_S = 12.0                                          # least run time before a program's score rate counts
STEP_LINES, STEP_SECONDS = 30000, 0.05                      # budget of one step() call

_BAD_NAMES = {'exec', 'eval', 'open', 'compile', 'getattr', 'setattr', 'delattr', 'globals', 'locals', 'vars', 'input', 'breakpoint',
              'exit', 'quit', 'type', 'object', 'memoryview', 'super', 'help', 'dir'}
_SAFE = {n: __builtins__[n] if isinstance(__builtins__, dict) else getattr(__builtins__, n)
         for n in ('abs', 'all', 'any', 'bool', 'dict', 'divmod', 'enumerate', 'filter', 'float', 'int', 'isinstance', 'len', 'list', 'map', 'max', 'min',
                   'pow', 'range', 'reversed', 'round', 'set', 'sorted', 'str', 'sum', 'tuple', 'zip', 'Exception', 'ValueError', 'ZeroDivisionError',
                   'KeyError', 'IndexError', 'TypeError', 'True', 'False', 'None')}
_SAFE['print'] = lambda *a, **k: None


def validate(src):
    """Parse and check a program; returns the code object. Raises ValueError with a message the model can act on."""
    try:
        tree = ast.parse(src, '<pilot>')
    except SyntaxError as e:
        raise ValueError(f'syntax error on line {e.lineno}: {e.msg}')
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            raise ValueError('imports are not allowed (math and random are already there)')
        if isinstance(n, ast.Attribute) and n.attr.startswith('_'):
            raise ValueError(f'attribute {n.attr} is not allowed')
        if isinstance(n, ast.Name) and (n.id in _BAD_NAMES or n.id.startswith('__')):
            raise ValueError(f'name {n.id} is not allowed')
    if not any(isinstance(n, ast.FunctionDef) and n.name == 'step' and len(n.args.args) == 1 for n in tree.body):
        raise ValueError('define exactly: def step(s):')
    return compile(tree, '<pilot>', 'exec')


def load(src):
    """The step function of a program, in the sandbox."""
    g = {'__builtins__': _SAFE, 'math': math, 'random': random}
    exec(validate(src), g)
    return g['step']


def run_step(fn, state):
    """Call fn(state) with a line and time budget (an endless loop raises TimeoutError instead of freezing the agent)."""
    t0, n = time.perf_counter(), [0]

    def local(frame, event, arg):
        if event == 'line':
            n[0] += 1
            if n[0] > STEP_LINES or time.perf_counter() - t0 > STEP_SECONDS:
                raise TimeoutError('step() took too long (an endless or very long loop)')
        return local

    def glob(frame, event, arg):
        return local if frame.f_code.co_filename == '<pilot>' else None
    old = sys.gettrace()
    sys.settrace(glob)
    try:
        fn(state)
    finally:
        sys.settrace(old)


class O:
    """One object as the program sees it (coordinates on the 0-999 grid over the game picture, speeds in units per second)."""
    __slots__ = ('id', 'x', 'y', 'w', 'h', 'vx', 'vy', 'color', 'size', 'moving', 'age', 'speed')

    def __init__(self, o):
        self.id, self.x, self.y, self.w, self.h = o.id, o.x, o.y, o.w, o.h
        self.vx, self.vy, self.color, self.size, self.moving, self.age, self.speed = o.vx, o.vy, o.color, o.size, o.moving, o.age, o.speed


class State:
    """What step(s) gets: read the screen from it, act through its methods."""

    def __init__(self, pilot, now, dt, objs, player):
        self.t, self.dt = now, dt
        self.score = pilot.score_now()
        self.player = O(player) if player is not None else None
        self.objs = [O(o) for o in objs if player is None or o.id != player.id]
        self.keys, self.dirs = list(pilot.keys), dict(pilot.dirs)
        self.mem = pilot.cur.mem
        self.W = self.H = 999
        self._axis, self._hold, self._tap, self._click, self._point, self._fire = {}, [], [], None, None, False
        self._pilot = pilot

    # ---- reading ---------------------------------------------------------------------------
    @staticmethod
    def dist(a, b):
        return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5

    def nearest(self, items, to=None):
        """The object in items closest to `to` (default: the player), or None."""
        to = to or self.player
        items = list(items)
        if not items:
            return None
        if to is None:
            return items[0]
        return min(items, key=lambda o: self.dist(o, to))

    @staticmethod
    def predict(o, seconds=0.5):
        """(x, y) where a moving object will be after `seconds` if it keeps its speed."""
        return o.x + o.vx * seconds, o.y + o.vy * seconds

    # ---- acting (all optional; no call = no input this tick) ---------------------------------------
    def _key(self, k):
        for allowed in self.keys:
            if allowed.lower() == str(k).lower():
                return allowed
        self._pilot.note_error(f'key {k!r} is not one of this game keys {self.keys}')
        return None

    def go(self, *directions):
        """Hold the direction key(s): 'left' 'right' 'up' 'down'. Per axis the last call wins, so opposite keys never cancel."""
        for d in directions:
            key = self.dirs.get(d)
            if key is None:
                self._pilot.note_error(f'no key for direction {d!r}')
                continue
            self._axis['x' if d in ('left', 'right') else 'y'] = key

    def steer_to(self, o, dead=25):
        """Hold the direction keys that bring the player toward object o (dead = distance on an axis under which that axis is left alone)."""
        if self.player is None or o is None:
            return
        dx, dy = o.x - self.player.x, o.y - self.player.y
        if abs(dx) > dead:
            self.go('right' if dx > 0 else 'left')
        if abs(dy) > dead:
            self.go('down' if dy > 0 else 'up')

    def steer_away(self, o, dead=25):
        """Hold the direction keys that take the player away from object o."""
        if self.player is None or o is None:
            return
        dx, dy = o.x - self.player.x, o.y - self.player.y
        if abs(dx) >= abs(dy) and abs(dx) < 400:
            self.go('left' if dx > 0 else 'right')
        elif abs(dy) < 400:
            self.go('up' if dy > 0 else 'down')

    def hold(self, *keys):
        """Keep key(s) down this tick (letters, Space, Enter, ...)."""
        for k in keys:
            k = self._key(k)
            if k and k not in self._hold:
                self._hold.append(k)

    def tap(self, *keys):
        """Press key(s) once this tick."""
        for k in keys:
            k = self._key(k)
            if k and k not in self._tap:
                self._tap.append(k)

    def click(self, x, y):
        """Left click at (x, y) this tick."""
        self._click = (int(max(0, min(999, x))), int(max(0, min(999, y))))

    def aim(self, x, y):
        """Put the mouse pointer at (x, y) and keep it there."""
        self._point = (int(max(0, min(999, x))), int(max(0, min(999, y))))

    def fire(self):
        """Hold the left mouse button this tick (with aim(): aim and shoot)."""
        self._fire = True


class Version:
    def __init__(self, n, src, fn, now, note=''):
        self.n, self.src, self.fn, self.t0, self.note = n, src, fn, now, note
        self.mem = {}
        self.run_s = 0.0
        self.earned = 0.0
        self.drops = []                      # (t, from, to): score went down (game over, spending)
        self.reads = []
        self.deaths = 0
        self.errors = []
        self.err_ticks = 0
        self.ticks = 0
        self.noplayer = 0
        self.hist = Counter()

    def rate(self, blind=False):
        if blind:
            return -self.deaths / max(self.run_s, 1.0)
        return self.earned / max(self.run_s, 1.0)


SYSTEM_PILOT = '''You write the program that plays a real-time browser game. The program is Python; the computer runs it about 5 times per second on the live screen, much faster than you can think, and you see how much score it earned. You never press keys yourself. Look at the screenshot, the brief, the object table and the facts about earlier programs, then write a better program.

Reply in exactly this form:
THINK: your reasoning, as long as you need (at most about 250 words): which object is the player, what hurts, what earns score, what the last program did wrong (use the facts), and what you change
CODE:
```python
def step(s):
    ...
```

The program is exactly one function, step(s), called every tick. Nothing else runs between ticks; keep state in the dict s.mem. No imports (math and random are already available), no files, at most about 70 lines. If step() raises an error, takes too long or does nothing, that tick sends no input.

What s gives you (coordinates are on the 0-999 grid over the game picture: x 0 = left, y 0 = top; speeds in units per second):
  s.t                 game time in seconds          s.dt   seconds since the last tick
  s.score             the score the computer last read from the screen (a number) or None
  s.player            the object that follows the direction keys (found by pressing keys) or None
  s.objs              every other object: a list
  each object o has   o.x o.y o.w o.h  o.vx o.vy o.speed  o.color  o.size  o.moving  o.age (ticks seen)
                      colours: black white grey red orange yellow green cyan blue purple pink brown; sizes: small medium large
  s.keys              the keys this game uses          s.dirs   which key moves left / right / up / down (a dict, may be missing a direction)
  s.mem               your dict, kept between ticks     s.dist(a, b)   distance        s.nearest(items, to=None)   closest to the player
  s.predict(o, 0.5)   where a moving object will be after that many seconds
What you can do in a tick (do nothing = no input):
  s.go('left', 'up')            hold direction keys (per axis the last call wins)
  s.steer_to(o)  s.steer_away(o)   hold the direction keys toward / away from object o (dead zone 25)
  s.hold('Space')  s.tap('Enter')  hold a key this tick / press it once
  s.click(x, y)  s.aim(x, y)  s.fire()   left click / put the pointer there and keep it / hold the left mouse button
Menus, start screens and game over are handled for you: write nothing to start or restart the game.

How to write a good program:
- Decide from the screenshot and the table what the player is, what to avoid and what to reach, then write ONE clear behaviour, not many special cases. Identify things by colour, size and moving, never by an id or an exact position.
- Aim ahead of moving things (s.predict) and use dead zones so the player does not jitter.
- If s.player is None, do something that moves or fires so the computer can find the player; do not stand still.
- Use s.score and s.mem to adapt (for example, change behaviour if the score has not risen for a while).
- Look at the facts: a program that earned nothing, did nothing, hit errors, or ended the game often needs a different idea, not a small tweak. A program that earned score is worth keeping: change one or two things and say what.
- Use only keys in s.keys.

Shapes of programs (format examples only, not advice for this game):
def step(s):
    p = s.player
    if p is None:
        s.go('left')
        return
    danger = s.nearest([o for o in s.objs if o.moving and s.dist(o, p) < 220])
    if danger:
        s.steer_away(danger)
    else:
        prize = s.nearest([o for o in s.objs if o.color == 'yellow'])
        if prize:
            s.steer_to(prize)

def step(s):
    t = s.nearest(s.objs, to=s.player) if s.player else None
    if t:
        s.aim(*s.predict(t, 0.3))
        s.fire()'''

SYSTEM_SCORE = ('You read one number from a game screenshot. Reply with exactly one line: SCORE: <the number> or SCORE: ? when no such number is visible. '
                'Digits only, no units or symbols. Read it carefully, digit by digit.')


class Pilot(Controller):
    """Controller (objects, tracking, player discovery) that runs a model-written program instead of rules."""

    def reset(self):
        super().reset()
        self.versions, self.cur, self.best = [], None, None
        self.keys, self.dirs = [], {}
        self.reads, self.raw, self.none_reads, self.num_reads = [], [], 0, 0
        self.disabled, self.problems, self.last_reply = False, [], ''
        self.last_tick = None
        self.n_written = 0
        self.restored = ''

    # ---- setup -----------------------------------------------------------------------------
    def set_keys(self, keys):
        keys = list(keys) if keys else ['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'w', 'a', 's', 'd', 'Space', 'Enter']
        if keys == self.keys:
            return
        self.keys = keys
        self.dirs = {}
        for key, d in DIRS.items():
            if key in keys and d not in self.dirs and (key.startswith('Arrow') or not any(k.startswith('Arrow') for k in keys)):
                self.dirs[d] = key

    @property
    def blind(self):
        return self.num_reads == 0 and self.none_reads >= 4

    # ---- score -----------------------------------------------------------------------------
    def note_score(self, t, v):
        """A reading from the screen (int or None). A single read is not trusted: the value used is the median of the last three."""
        if v is None:
            self.none_reads += 1
            return
        self.num_reads += 1
        self.raw = (self.raw + [(t, v)])[-3:]
        vals = sorted(x for _, x in self.raw)
        val = vals[1] if len(vals) == 3 else vals[0]
        if self.reads:
            d = val - self.reads[-1][1]
            if self.cur is not None:
                if d > 0:
                    self.cur.earned += d
                elif d < 0:
                    self.cur.drops.append((round(t), self.reads[-1][1], val))
        self.reads.append((t, val))
        if self.cur is not None:
            self.cur.reads.append((round(t), val))

    def score_now(self):
        return self.reads[-1][1] if self.reads else None

    def note_death(self, t):
        self.deaths.append(t)
        if self.cur is not None:
            self.cur.deaths += 1

    def note_error(self, msg):
        if self.cur is not None and msg not in self.cur.errors and len(self.cur.errors) < 4:
            self.cur.errors.append(msg)

    # ---- programs --------------------------------------------------------------------------
    def set_program(self, reply, now):
        """Take a reply from the writer. Returns None when a program is running, else the problem (shown to the writer next time)."""
        self.last_reply = reply
        text = reply.split('CODE:', 1)[-1] if 'CODE:' in reply else reply
        m = re.search(r'```(?:python)?\s*\n(.*?)(?:```|\Z)', text, re.S)
        src = (m.group(1) if m else text).strip('\n')
        note = re.search(r'THINK:\s*(.*?)(?:\nCODE:|\Z)', reply, re.S)
        note = (note.group(1).strip()[:300] if note else '')
        fn, err, lines = None, '', src.split('\n')
        for cut in range(0, 9):                                  # a reply cut off by the token limit: drop the unfinished last lines
            try:
                s2 = '\n'.join(lines[:len(lines) - cut])
                fn = load(s2)
                src = s2
                break
            except ValueError as e:
                err = err or str(e)
            except Exception as e:
                err = err or repr(e)[:120]
        if fn is None:
            self.problems.append(err)
            return err
        self.n_written += 1
        v = Version(self.n_written, src, fn, now, note)
        self._pick_best()
        self.versions.append(v)
        self.problems = []
        self.cur = v
        self.last_tick = None
        self.restored = ''
        return None

    def _judge(self, v):
        return v.run_s >= MIN_JUDGE_S

    def _pick_best(self):
        judged = [v for v in self.versions if self._judge(v)]
        self.best = max(judged, key=lambda v: (v.rate(self.blind), v.n)) if judged else None

    def review(self, now):
        """Before a rewrite: pick the best program so far; a latest program much worse than it is replaced by it right away."""
        self._pick_best()
        v, b = self.cur, self.best
        if v is not None and b is not None and v is not b and self._judge(v) and v.rate(self.blind) < 0.5 * b.rate(self.blind) and b.rate(self.blind) > 0:
            self.restored = f'v{v.n} did much worse than v{b.n}, so v{b.n} is running again.'
            self.cur = b
            self.last_tick = None
        if len([x for x in self.versions if self._judge(x)]) >= 3 and not self.blind and all(x.earned <= 0 for x in self.versions if self._judge(x)):
            self.disabled = True

    def window_done(self, now):
        return self.cur is not None and self.cur.run_s >= EVAL_S

    def active(self, now=0.0):
        return self.cur is not None and not self.disabled and self.cur.err_ticks < 12

    # ---- running ---------------------------------------------------------------------------
    def act(self, now):
        v = self.cur
        dt = TICK_MS / 1000.0 if self.last_tick is None else max(0.02, min(1.0, now - self.last_tick))
        self.last_tick = now
        v.run_s += dt
        v.ticks += 1
        pl = self.player()
        if pl is None:
            v.noplayer += 1
        st = State(self, now, dt, self.objs, pl)
        try:
            run_step(v.fn, st)
            v.err_ticks = 0
        except Exception as e:
            v.err_ticks += 1
            line, tb = None, e.__traceback__
            while tb is not None:
                if tb.tb_frame.f_code.co_filename == '<pilot>':
                    line = tb.tb_lineno
                tb = tb.tb_next
            self.note_error(f'{type(e).__name__}: {str(e)[:100]}' + (f' (line {line})' if line else ''))
            return [], 'error'
        held = list(dict.fromkeys(list(st._axis.values()) + st._hold))
        tap = st._tap
        click, point = st._click, st._point
        if click is not None:
            return [{'op': 'click', 'xy': click, 'b': 'left'}], f'click {click[0]} {click[1]}'
        buttons = ['left'] if st._fire else []
        ops = []
        if tap:
            ops.append({'op': 'hold', 'keys': list(dict.fromkeys(held + tap)), 'buttons': buttons, 'xy': point, 'ms': 90})
            if held or buttons:
                ops.append({'op': 'hold', 'keys': held, 'buttons': buttons, 'xy': None, 'ms': TICK_MS - 90})
        elif held or buttons or point:
            ops.append({'op': 'hold', 'keys': held, 'buttons': buttons, 'xy': point, 'ms': TICK_MS})
        label = ' + '.join(held + (['Mouse'] if st._fire else []) + [f'tap {k}' for k in tap]) + (f' @({point[0]},{point[1]})' if point else '')
        v.hist[label.strip() or 'nothing'] += 1
        return ops, label.strip() or 'nothing'

    # ---- what the writer reads -------------------------------------------------------------
    def _facts(self, v, now):
        run = max(v.run_s, 1.0)
        parts = [f'v{v.n} ran {v.run_s:.0f} s']
        if v.reads:
            parts.append(f'score readings {v.reads[0][1]} -> {v.reads[-1][1]}, earned +{v.earned:.0f} ({v.earned / run:.1f} per second)')
        elif self.blind:
            parts.append('the score could not be read from the screen')
        else:
            parts.append('no score reading came in during its run')
        if v.drops:
            parts.append('score fell at ' + ', '.join(f'{t}s ({a}->{b})' for t, a, b in v.drops[-3:]))
        if v.deaths:
            parts.append(f'{v.deaths} game over / screen reset')
        if v.noplayer:
            parts.append(f'player not found in {100 * v.noplayer / max(v.ticks, 1):.0f}% of ticks')
        if v.hist:
            parts.append('inputs sent: ' + ', '.join(f'{k} {100 * n / max(v.ticks, 1):.0f}%' for k, n in v.hist.most_common(4)))
        if v.err_ticks or v.errors:
            parts.append('ERRORS: ' + ' | '.join(v.errors[:3]))
        return '; '.join(parts) + '.'

    def report(self, now):
        """Text for the writer: the history, the best program and the latest one."""
        out = []
        if self.restored:
            out.append(self.restored)
        if self.problems:
            out.append('Your last reply could not be used: ' + self.problems[-1] + '. Reply with the THINK line and one complete code block, at most about 70 lines.')
        if self.score_now() is not None:
            out.append('Score readings so far (time, value): ' + ', '.join(f'{t:.0f}s {v}' for t, v in self.reads[-8:]))
        elif self.blind:
            out.append('The score cannot be read from the screen in this game; judge programs by game overs and by what the screen shows.')
        shown = self.versions[-4:]
        if shown:
            out.append('Programs so far:')
            for v in shown:
                out.append('  ' + self._facts(v, now) + (f' Idea: {v.note[:160]}' if v.note else ''))
        cur, best = self.cur, self.best
        if best is not None and best is not cur:
            out.append(f'The best program so far is v{best.n}:' + '\n```python\n' + best.src + '\n```')
        if cur is not None:
            out.append(f'The program running now is v{cur.n}' + (' (the best one)' if cur is best else '') + ':\n```python\n' + cur.src + '\n```')
        else:
            out.append('There is no program yet: write the first one.')
        return '\n'.join(out)

    def telemetry(self, now):
        return ''
