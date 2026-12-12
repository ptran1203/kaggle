"""Agent v2: a clean rebuild around two roles that never block each other.

    PLAYER  (fast, every step)   screenshot + the coach's brief + its last inputs and what they did -> ONE command.
    COACH   (slow, background)   a loop of turns (lv/coach2.py): reviews its own last cards against what the player did under them (measured by code),
                                 updates a structured knowledge base (facts SEEN / GUESS, tests, layout, a short memo to itself) and writes the brief.

    ENVIRONMENT RECORD  append-only: every input with its result, a picture every step, every score reading. Nothing edits it.
    KNOWLEDGE           knowledge.json / notes.md / cards/Cnn.md in GGA_LOGDIR; reloaded when the same game starts again in this process.

The plumbing (command language, tool compiler, change measurement, model server client) is shared with lv/: lv.core and lv.backend.
Flags (all optional): GGA_COACH_EVERY (s between coach turns, 25), GGA_V2_SIDE (picture long side, 720)."""
import copy
import io
import json
import os
import re
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from gga.protocol import Action
from lv.backend import MANAGER, TIMINGS, restrict
from lv.actor import actor_system
from lv.coach2 import SYSTEM_COACH, Knowledge, period_stats, score_changes, _num
from lv.core import (AMB_N, Compiler, ToolTable, _land_s, _medium, _prog_seconds, _refusal, _small, adapt_keys, ambient_mask, brief_hint, changed_px,
                     describe_change, describe_inputs, fmt_program, grid_overlay3, parse_program, read_brief)

COACH_EVERY = float(os.environ.get('GGA_COACH_EVERY') or os.environ.get('GGA_ANALYST_EVERY') or '25')
SIDE = int(os.environ.get('GGA_V2_SIDE', '720'))
FROZEN_EPS = 0.004
BIG_CHANGE = 0.1
STORE = {}                                           # (game key) -> workspace dict, kept for the life of the process (a game played twice starts with its notes)
WORKER = ThreadPoolExecutor(max_workers=1)           # the coach has one background slot; the player's slot is never taken

PLAYER_TAIL = """How to play well:
1. STATE first. Title, menu, pause, level-complete or game-over screen: get back into play with the button or key it shows (press a start key ONCE, then look again before repeating it). While playing, never press start or restart keys.
2. FIND YOURSELF. The player is the object that moves when you press inputs, not the one the picture makes you expect. If you are not sure which it is, make one small input and see what moved (the list of your last inputs says what each one changed). Describe yourself by look: colour, shape, size.
3. ONE GOAL. Pick the nearest thing that raises the score according to the brief and the notes, and go for it. Do not wander or collect everything on screen.
4. ONE DANGER. Name the nearest thing that hurts you or blocks you, and keep away from it.
5. TIMING. Your input lands 1-2 s after the picture: aim where moving things will be, not where they are. In a real-time game hold a key long enough to cover the distance; in a turn-based game one tap per reply.
6. LEARN FROM YOUR LAST INPUTS. "no visible change" means that input did nothing: do NOT repeat it, change the kind of input (another key, another place, a click instead of a key, or wait for the game). An input that changed something useful: do more of it. The same input three times in a row without progress is a mistake.
7. Obey the notes' AVOID and RULES, but where the notes disagree with the screenshot, the screenshot is right.
Reply with exactly two lines.
SEE: SCREEN <play|menu|over|stuck>; ME <look @x,y | not found>; GOAL <what @x,y, direction and distance from ME, e.g. up-right ~110>; HURT <what @x,y, direction and distance, closing|static | none>; SO <your move toward GOAL or away from HURT>, EXPECT <what should change in the next screenshot, e.g. GOAL distance shrinks>.
Use ~ for a direction or distance you are guessing. If SCREEN is not play, ACT is the input that restarts or advances (the brief or notes name it). If ME is not found, ACT is a probe (one small key or a short wait), not a normal move. One item each in GOAL and HURT. At most 40 words.
ACT: ONE line of commands that does exactly what SO said."""


def player_system(mouse, turn):
    """The old command language (it must match the grammar and parser) with a new set of play rules and reply format."""
    base = actor_system(mouse, turn, None, 'med')
    cut = base.find('How to play well:')
    return (base[:cut] if cut > 0 else base + chr(10)) + PLAYER_TAIL


class Workspace:
    """The coach's knowledge (lv/coach2.py Knowledge) with the saving: what the player reads, what the coach reads next turn, files for people."""

    def __init__(self, path=None):
        self.kb = Knowledge()
        self.path = Path(path) if path else None

    @property
    def f(self):
        return self.kb.f

    @property
    def state(self):
        return self.kb.state

    def apply(self, reply, el, asked):
        return self.kb.apply(reply, el, asked)

    def render(self):
        return '\n'.join(self.kb.player_rows())

    def dump(self):
        if not self.path:
            return
        try:
            self.path.mkdir(parents=True, exist_ok=True)
            (self.path / 'knowledge.json').write_text(json.dumps(self.kb.to_json(), indent=1))
            (self.path / 'notes.md').write_text(self.kb.markdown())
            (self.path / 'cards').mkdir(exist_ok=True)
            for c in self.kb.cards[-1:]:
                (self.path / 'cards' / f"C{c['n']:02d}.md").write_text(f"# Card {c['n']} (in force from {c['t']:.0f} s)\n\n{c['reply']}\n")
        except Exception as e:
            print('notes not saved:', repr(e)[:120], flush=True)

    def load(self, d):
        self.kb.load(d)


class Agent:
    """The per-game agent. step(obs, tools) -> Action; a new instance is built when a new game starts (see agent_v2.py)."""

    def __init__(self):
        self.table, self._tools_id = ToolTable([]), None
        self.last_elapsed = float('inf')
        logdir = os.environ.get('GGA_LOGDIR')
        self.dir = Path(logdir) if logdir else None
        self._new_game()

    # -- per game ------------------------------------------------------------------------------------------
    def _new_game(self):
        self.ws = Workspace(self.dir)
        self.record = deque(maxlen=400)        # the environment record: one dict per decision {t, cmd, change, result, see, mode}
        self.frames = deque(maxlen=60)         # (game time, PIL picture the player got), every step; the analyst takes the ones it needs
        self.scores = []                       # (game time, text) every score reading
        self.brief, self.info, self.game_key = None, {}, None
        self.pointer, self.use_sequence, self.seq_refusals, self.last_tool = None, True, 0, None
        self.prev_small, self.prev_medium, self.amb_hist, self.frozen = None, None, [], 0
        self.steps, self.pending, self.last_coach = 0, None, None
        self.cards = 0
        self.mode, self.last_action, self.last_reply = '', 'none', ''
        self.dropped = 0

    def _key(self, info):
        return info.get('game_id'), info.get('description'), info.get('controls')

    # -- public ----------------------------------------------------------------------------------------------
    def step(self, obs, tools):
        try:
            return self._step(obs, tools)
        except Exception as e:
            import traceback
            print('agent error:', repr(e)[:300], traceback.format_exc()[-600:], flush=True)
            return Action('skip')

    # -- the loop --------------------------------------------------------------------------------------------
    def _step(self, obs, tools):
        el = float(getattr(obs, 'elapsed_s', 0.0) or 0.0)
        if el < self.last_elapsed - 0.5:
            self._new_game()
        self.step_dt = el - self.last_elapsed if self.last_elapsed != float('inf') and el >= self.last_elapsed else 0.2
        self.last_elapsed = el
        if id(tools) != self._tools_id:
            self.table, self._tools_id = ToolTable(tools), id(tools)
        info = getattr(obs, 'info', None) or {}
        if self.brief is None:
            self.brief, self.info = read_brief(info), info
            self.game_key = self._key(info)
            if self.game_key in STORE:                                         # this game was played before in this process: start with its notes
                self.ws.load(STORE[self.game_key])
        frame = Image.open(io.BytesIO(obs.image)).convert('RGB')
        W = int(info.get('width') or frame.size[0])
        H = int(info.get('height') or frame.size[1])

        # --- the environment record: measure what the previous input did, on the picture the player gets ---------------
        small, medium = _small(frame), _medium(frame)
        first = self.prev_medium is None
        delta = 1.0 if self.prev_small is None else float(np.abs(small - self.prev_small).mean())
        amb = ambient_mask(self.amb_hist)
        if not first:
            self.amb_hist.append(np.abs(medium - self.prev_medium) > 0.06)
            del self.amb_hist[:-AMB_N]
        moved = first or changed_px(self.prev_medium, medium, amb) >= 3
        for e in self.record:
            if e['change'] is None and e['step'] < self.steps:                 # the effect of a reply shows one screenshot after the next one
                e['change'] = delta
                e['result'] = describe_change(self.prev_medium, medium, amb) if not first else ''
        self.prev_small, self.prev_medium = small, medium
        self.frozen = 0 if moved else self.frozen + 1
        if self._turn():
            self.frozen = 0                                                    # turn-based: a still screen means "your move"

        refused = _refusal(getattr(obs, 'last_action', None))
        if refused and self.last_tool == 'sequence':
            self.seq_refusals += 1
            self.use_sequence = self.seq_refusals < 3
        elif self.last_tool == 'sequence':
            self.seq_refusals = 0

        img = frame.copy()
        img.thumbnail((SIDE, SIDE))
        shown = grid_overlay3(img)                                             # the picture sits in a black margin that carries the 0-999 numbers
        self.frames.append((el, shown))
        self.steps += 1

        if not MANAGER.ready():
            self.mode, self.last_action = 'wait', 'skip (model not ready)'
            return Action('skip')
        self._background(el, delta)

        text = self._player(shown, el, info, obs)
        ops = [o for o in adapt_keys(parse_program(text), self.brief) if o['op'] != 'crop']
        if self._turn() and ops:
            ops = [dict(ops[0], n=1) if ops[0]['op'] == 'tap' else ops[0]]     # one move per reply in a turn-based game
        if not ops:
            ops, self.mode = [{'op': 'continue'}], 'act+empty'
        comp = Compiler(W, H, self.table, self.pointer, None)
        action = comp.compile(ops, self.use_sequence)
        self.pointer = (comp.px, comp.py)
        self.last_tool = action.tool
        cmd = fmt_program(ops) or 'skip'
        self.last_action = f'[{self.mode}] {cmd}'
        see = re.search(r'SEE:\s*(.*)', text or '')
        self.record.append({'t': el, 'step': self.steps, 'cmd': cmd, 'change': None, 'result': None, 'see': (see.group(1) if see else '')[:140], 'mode': self.mode,
                            'land': el + _land_s(), 'ops': copy.deepcopy(ops)})
        action.meta = {'mode': self.mode, 'cmd': self.last_action, 'notes': self.ws.render()[:600], 'reply': self.last_reply, 'frozen': self.frozen,
                       'pace': (self.ws.f.get('PACE') or '')[:40]}
        return action

    # -- the player ------------------------------------------------------------------------------------------
    def _turn(self):
        return (self.ws.f.get('PACE') or '').lower().startswith('turn')

    def _mouse(self):
        return bool(self.brief and self.brief['mouse']) or self.frozen >= 3

    def _brief_text(self):
        i = self.info
        return '\n'.join(x for x in (f"Title: {i.get('title')}" if i.get('title') else '', f"Controls: {i.get('controls')}" if i.get('controls') else '',
                                     f"About the game: {i.get('description')}" if i.get('description') else '', brief_hint(self.brief)) if x)

    def _recent(self, n=4):
        rows = []
        for e in list(self.record)[-n:][::-1]:
            res = e['result'] if e['change'] is not None else 'just started playing, its effect shows from the next screenshot'
            rows.append(f"  {e['cmd'][:70]} -> {res}")
        return rows

    def _player(self, shown, el, info, obs):
        notes = self.ws.render()
        lag = TIMINGS['see'][-1] if TIMINGS['see'] else 1.2
        left = info.get('remaining_s')
        parts = [notes if notes else self._brief_text()]
        if notes:
            parts.insert(0, 'FROM YOUR NOTES (trust the screenshot where they disagree):')
        parts.append(f'Game time: {el:.0f} s played' + (f', {float(left):.0f} s left.' if isinstance(left, (int, float)) else '.'))
        extra = describe_inputs(obs)
        if extra:
            parts.append(extra)
        rec = self._recent()
        if rec:
            parts.append('Your last inputs (newest first; the newest is still playing):\n' + '\n'.join(rec))
        dead = [e for e in list(self.record)[-8:] if e['change'] is not None and (e['result'] or '').startswith(('no visible', 'a tiny'))]
        if len(dead) >= 4:
            parts.append(f'WARNING: {len(dead)} of your last 8 inputs changed almost nothing. Do not repeat them: read the message near the pointer or choose another kind of input.')
        if self.ws.state[0] and el - self.ws.state[1] < 40 and self.ws.f.get('START'):
            parts.append(f"THE RUN IS OVER. Restart it now: {self.ws.f['START'].rstrip('. ')}. Do nothing else until the screen shows a new run.")
        parts.append(f'Screenshot: NOW, but your inputs land about {lag + 0.2:.1f} s later: aim where moving things will be. Your commands:')
        prompt = '\n'.join(parts)
        self.mode = 'act'
        mouse, turn = self._mouse(), self._turn()
        restrict(None, mouse, turn, 'med')
        text = MANAGER.generate(player_system(mouse, turn), [shown], prompt, '', 56, 'see')
        self.last_reply = text
        return text

    # -- the coach --------------------------------------------------------------------------------------------
    def _background(self, el, delta):
        if self.pending is not None:
            fut, asked, times = self.pending
            if not fut.done():
                return
            self.pending = None
            try:
                reply = fut.result()
            except Exception as e:
                print(f'coach failed: {e!r}'[:200], flush=True)
                return
            self._take_card(reply, el, asked, times)
            return
        due = self.last_coach is None or el - self.last_coach >= COACH_EVERY or (delta > BIG_CHANGE and el - self.last_coach >= 8.0)
        if due:
            self.last_coach = el
            frames = self._images(el)
            self.pending = (WORKER.submit(MANAGER.generate, SYSTEM_COACH, [im for _, im in frames], self._evidence(el), 'REVIEW:', 900, 'plan'), el, [t for t, _ in frames])

    def _take_card(self, reply, el, asked, times):
        kb = self.ws.kb
        reply = reply if reply.lstrip().startswith('REVIEW') else 'REVIEW: ' + reply
        vals = [x.strip() for x in (re.search(r'(?mi)^\s*SCORES\s*:\s*(.*)', reply) or [None, ''])[1].split(',')]
        for t, v in zip(times[-len(vals):], vals[-len(times):]):
            if v and v != '?' and _num(v) is not None:
                self.scores.append((t, v))
        self.ws.apply(reply, el, asked)
        self.cards += 1
        r = kb.reviews[-1] if kb.reviews else {}
        print(f"coach card {self.cards} at {el:.0f}s (asked {asked:.0f}s): review={r.get('verdict', '-')}/{r.get('action', '-')} | PACE={kb.f.get('PACE', '?')[:24]} | STRATEGY={kb.f.get('STRATEGY', '')[:90]}", flush=True)
        self._persist()

    def _images(self, el):
        """(time, picture) for 8 s ago, 3 s ago and now, plus the first picture of the game when the game is older than 30 s (those that exist), with the margin numbers."""
        out = []
        frames = list(self.frames)
        for age in (8.0, 3.0):
            older = [f for f in frames[:-1] if f[0] <= el - age + 0.6]
            if older and all(older[-1][0] != o[0] for o in out):
                out.append(older[-1])
        out.append(frames[-1])
        return out

    def _evidence(self, el):
        kb = self.ws.kb
        text = [self._brief_text(), f'Game time {el:.0f} s.']
        know = kb.coach_text()
        text.append(know if know else 'KNOWLEDGE: none yet (this is your first turn: write REVIEW: too early | none | keep | first card).')
        cards = kb.cards[-3:]
        if cards:
            rows = []
            for i, c in enumerate(cards):
                t1 = cards[i + 1]['t'] if i + 1 < len(cards) else el
                rv = next((r for r in kb.reviews if r['n'] == c['n'] + 1), None)
                rows.append(f"  CARD {c['n']} (in force {c['t']:.0f}-{t1:.0f}s): STRATEGY: {c['strategy'][:260]} | WORKED: {c['worked'][:120]} | FAILED: {c['failed'][:120]}\n"
                            f"    MEASURED: {period_stats(self.record, c['t'], t1, c['strategy'] + ' ' + c['avoid'], self.scores)}"
                            + (f"\n    YOUR REVIEW OF IT: {rv['verdict']} | {rv['cause']} | {rv['action']} | {rv['evidence']}" if rv else ''))
            text.append('YOUR LAST CARDS (oldest first; the newest is still in force; judge it now):\n' + '\n'.join(rows))
        rows = [f"  -{el - e['t']:4.1f}s SEE: {e.get('see', '')[:90]} | played: {e['cmd'][:60]} | result: {e['result'] if e['change'] is not None else 'not known yet'}" for e in list(self.record)[-12:]]
        text.append('THE PLAYER\'S LAST DECISIONS (oldest first):\n' + ('\n'.join(rows) or '  (none yet)'))
        sc = score_changes(self.scores, self.record)
        if sc:
            text.append('SCORE CHANGES with the inputs between the two readings:\n' + '\n'.join(sc))
        elif self.scores:
            text.append('Score readings (no change yet): ' + ', '.join(f'{t:.0f}s: {s}' for t, s in self.scores[-6:]))
        text.append('Pictures: about 8 s ago, 3 s ago and NOW (oldest first; the last one is the latest). Write one SCORES value per picture you are given.')
        return '\n'.join(x for x in text if x)

    def _persist(self):
        if self.game_key is not None:
            STORE[self.game_key] = self.ws.kb.to_json()
        self.ws.dump()
