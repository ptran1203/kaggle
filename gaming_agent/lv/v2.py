"""Agent v2: a clean rebuild around three roles that never block each other.

    PLAYER    (fast, every step)   screenshot + the workspace notes + its last inputs and what they did -> ONE command.
    ANALYST   (slow, background)   reads the evidence (inputs with their measured effect, frames, score readings), writes the WORKSPACE NOTES
                                   (game, controls, objects, pace, start, rules, strategy, avoid).
    REVIEWER  (slow, background)   independent: never plays and never writes the notes. Checks the notes' beliefs against the evidence and the
                                   player's progress against the advice; its findings reach the player and the analyst on their next prompt.

    ENVIRONMENT RECORD  append-only: every input with its result, a frame every second, every score reading. Nothing edits it.
    WORKSPACE           notes.md / workspace.json (and review/Rnn.md) in GGA_LOGDIR; reloaded when the same game starts again in this process or run folder.

The plumbing (command language, tool compiler, change measurement, model server client) is shared with lv/: lv.core and lv.backend.
Flags (all optional): GGA_ANALYST_EVERY (s, 25), GGA_REVIEW_EVERY (s, 50; 0 = no reviewer), GGA_V2_SIDE (picture long side, 720)."""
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
from lv.core import (AMB_N, Compiler, ToolTable, _land_s, _medium, _prog_seconds, _refusal, _small, adapt_keys, ambient_mask, brief_hint, changed_px,
                     describe_change, describe_inputs, fmt_program, grid_overlay3, parse_program, read_brief)

ANALYST_EVERY = float(os.environ.get('GGA_ANALYST_EVERY', '25'))
REVIEW_EVERY = float(os.environ.get('GGA_REVIEW_EVERY', '50'))
SIDE = int(os.environ.get('GGA_V2_SIDE', '720'))
FROZEN_EPS = 0.004
BIG_CHANGE = 0.1
STORE = {}                                           # (game key) -> workspace dict, kept for the life of the process (a game played twice starts with its notes)
WORKER = ThreadPoolExecutor(max_workers=1)           # analyst and reviewer share one background slot: never two at once, the player's slot is never taken

FIELDS = ('GAME', 'CONTROLS', 'OBJECTS', 'PACE', 'START', 'STRATEGY', 'AVOID')
PLAYER_FIELDS = ('GAME', 'CONTROLS', 'OBJECTS', 'STRATEGY', 'AVOID')

SYSTEM_ANALYST = '''You are the ANALYST for a player model that plays a browser game from screenshots and cannot ask questions. The player sees one picture at a time, answers with one command, and its command reaches the game about 1-2 s later while the game keeps running. You write the WORKSPACE NOTES the player reads before every move. You do not play.

Work from evidence only: the pictures, the list of the player's inputs with the measured effect of each on the screen, the measured numbers, and the score readings. The numbers along the picture's margin are a 0-999 grid (x 0 = left edge, 999 = right edge; y 0 = top, 999 = bottom).
Rules of the job:
- Name objects by what they LOOK like (colour, shape, size). To find the PLAYER, use what moved when an input was pressed, not what it is called.
- A belief that the evidence contradicts is wrong, whoever wrote it, you included. If the REVIEWER FINDINGS contradict your notes, believe the evidence, fix the notes and say so in RULES.
- Judge your own last STRATEGY by the measured numbers (score, share of inputs that changed the screen, the most repeated input). Going well: write the next, harder step (more score per minute, a shorter way, fewer wasted inputs). Not helping: ask whether it was too vague to act on (no exact input, no target by its look, no stop condition) and rewrite it concretely with one example from this screen, or, if the player followed it and it still failed, change your model of the game.
- Never write the same advice again in other words. Write unchanged for a line that is still right.

Reply in exactly this format, one line each:
GAME: what this game is, what the player controls, what the score counts, what ends or hurts a run
CONTROLS: the inputs this game uses and what each does (keys, mouse buttons, menu buttons)
OBJECTS: first the PLAYER (how it looks), then up to 4 kinds of target, pickup, enemy, hazard, wall or exit, by look only
PACE: fast (the screen changes all the time), medium, slow, or turn-based (still until a key is pressed): that word first, then the evidence
START: how to start the game from its title screen and how to restart after game over, as one order (the exact key, or the button and where it is on the grid); unknown until seen
RULES: ONE new confirmed lesson: input -> what it does -> why it helps or hurts, as a rule that stays true; or none
STRATEGY: what the player should do from now on, as concrete rules (when X appears do Y; first A, then B), keys and kinds of target, no positions of moving things
AVOID: up to 3 direct orders about things the player can see, or none
STATE: over if the latest picture shows the run has ended (end, game-over or results screen, a restart message, the counters that end a run at 0), else playing; then the evidence in a few words
SCORE: the score, money or level shown now, or ?'''

SYSTEM_REVIEWER = '''You are an independent REVIEWER. You never play and you never write the notes. A player model plays a browser game from screenshots; an analyst wrote the WORKSPACE NOTES it follows. Your only job is to check the notes against the evidence and say, briefly and exactly, where they are wrong or too vague to use.

Evidence you get: the notes, the pictures (the numbers along the margin are a 0-999 grid), the player's inputs with the measured effect of each, and measured numbers. Trust the pictures and the measurements over the notes.
Check: (1) every belief in GAME, CONTROLS, OBJECTS, PACE and RULES against the pictures and the measured effects: is the PLAYER really the object the notes say (what moved when keys were pressed)? is a named target really on the screen? (2) is the STRATEGY specific enough to act on (exact input, target by look, stop condition)? (3) did the player follow it, and did the score or the screen respond?
Reply in exactly this format:
FINDINGS: one line per belief the evidence contradicts or does not support: "BELIEF: <the words from the notes> | EVIDENCE: <what the picture or measurement shows> | FIX: <what the notes should say>"; if there is none write: none
PROGRESS: improving, flat or worse, then one reason from the numbers
ADVICE: specific or too vague, then why
NEXT: keep, raise (it works: set a bigger goal), sharpen (too vague or ignored) or replace (followed and still failing), then the one change that matters most'''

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


def _num(s):
    d = re.sub(r'[^0-9.]', '', s or '')
    return float(d) if d.replace('.', '', 1).isdigit() else None


class Workspace:
    """The analyst's notes: what the player reads. Persisted to notes.md (for people) and workspace.json (for reload)."""

    def __init__(self, path=None):
        self.f = {}                                    # field -> text
        self.rules = []                                # confirmed lessons, newest last
        self.state = ('playing', 0.0)                  # (over / playing, game time judged)
        self.review = ''                               # the reviewer's latest corrections, as the player reads them
        self.review_n = 0
        self.path = Path(path) if path else None

    def apply(self, reply, el):
        """Merge the analyst's reply: a field written as unchanged / none / ? keeps its old value; RULES appends."""
        got = {}
        for m in re.finditer(r'(?m)^\s*(GAME|CONTROLS|OBJECTS|PACE|START|RULES|STRATEGY|AVOID|STATE|SCORE)\s*:\s*(.*)', reply or ''):
            got[m.group(1)] = m.group(2).strip()
        for k in FIELDS:
            v = got.get(k, '')
            low = v.lower().strip('. ')
            if v and low not in ('unchanged', 'none', '?', 'n/a') and not (low.startswith('unknown') and self.f.get(k)):
                self.f[k] = v[:460 if k == 'OBJECTS' else 320]
        r = got.get('RULES', '')
        if r and r.lower().strip('. ') not in ('unchanged', 'none', '?') and r not in self.rules:
            self.rules.append(r[:240])
            del self.rules[:-8]
        if got.get('STATE'):
            self.state = (got['STATE'].lower().lstrip().startswith('over'), el)
        return got

    def render(self, review=True):
        rows = [f'{k}: {self.f[k]}' for k in PLAYER_FIELDS if self.f.get(k)]
        if self.rules:
            rows.append('RULES learned: ' + ' | '.join(self.rules[-4:]))
        if review and self.review:
            rows.append('REVIEWER (independent, checked the notes against the evidence): ' + self.review)
        return '\n'.join(rows)

    def dump(self):
        if not self.path:
            return
        try:
            self.path.mkdir(parents=True, exist_ok=True)
            (self.path / 'workspace.json').write_text(json.dumps({'f': self.f, 'rules': self.rules, 'review': self.review}, indent=1))
            (self.path / 'notes.md').write_text('\n\n'.join(f'## {k}\n{v}' for k, v in self.f.items()) + '\n\n## RULES\n' + '\n'.join(f'- {r}' for r in self.rules)
                                                + '\n\n## LATEST REVIEW\n' + self.review + '\n')
        except Exception as e:
            print('notes not saved:', repr(e)[:120], flush=True)

    def load(self, d):
        self.f, self.rules, self.review = dict(d.get('f', {})), list(d.get('rules', [])), d.get('review', '')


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
        self.steps, self.pending, self.last_bg_t = 0, None, {'analyst': None, 'review': None}
        self.cards, self.reviews = 0, 0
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
        action.meta = {'mode': self.mode, 'cmd': self.last_action, 'notes': self.ws.render(review=False)[:600], 'reply': self.last_reply, 'frozen': self.frozen,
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

    # -- the background roles ---------------------------------------------------------------------------------
    def _background(self, el, delta):
        if self.pending is not None:
            fut, kind, asked = self.pending
            if not fut.done():
                return
            self.pending = None
            try:
                reply = fut.result()
            except Exception as e:
                print(f'{kind} failed: {e!r}'[:200], flush=True)
                return
            if kind == 'analyst':
                self.ws.apply(reply, asked)
                self.cards += 1
                print(f'analyst card {self.cards} at {el:.0f}s: PACE={self.ws.f.get("PACE", "?")[:30]} | STRATEGY={self.ws.f.get("STRATEGY", "")[:100]}', flush=True)
            else:
                self._take_review(reply, asked)
            self._persist()
            return
        due_a = self.last_bg_t['analyst'] is None or el - self.last_bg_t['analyst'] >= ANALYST_EVERY or (delta > BIG_CHANGE and el - self.last_bg_t['analyst'] >= 8.0)
        decisions = sum(1 for e in self.record if e['change'] is not None and e['t'] > (self.last_bg_t['review'] or 0))
        due_r = REVIEW_EVERY > 0 and self.cards >= 1 and decisions >= 6 and (self.last_bg_t['review'] is None or el - self.last_bg_t['review'] >= REVIEW_EVERY)
        if due_r and not (due_a and self.last_bg_t['analyst'] is not None and el - self.last_bg_t['analyst'] >= 2 * ANALYST_EVERY):
            self.last_bg_t['review'] = el
            self.pending = (WORKER.submit(MANAGER.generate, SYSTEM_REVIEWER, self._images(el), self._evidence(el, review=True), 'FINDINGS:', 420, 'plan'), 'review', el)
        elif due_a:
            self.last_bg_t['analyst'] = el
            self.pending = (WORKER.submit(MANAGER.generate, SYSTEM_ANALYST, self._images(el), self._evidence(el), 'GAME:', 760, 'plan'), 'analyst', el)

    def _images(self, el):
        """The pictures 8 s ago, 3 s ago and now (those that exist), with the margin numbers."""
        out = []
        frames = list(self.frames)
        for age in (8.0, 3.0):
            older = [f for f in frames[:-1] if f[0] <= el - age + 0.6]
            if older and all(older[-1][0] != o[0] for o in out):
                out.append(older[-1])
        out.append(frames[-1])
        return [im for _, im in out]

    def _stats(self, el, window=45.0):
        done = [e for e in self.record if e['change'] is not None and el - e['t'] <= window]
        if len(done) < 3:
            return 'MEASURED: too few inputs yet.'
        dead = [e for e in done if (e['result'] or '').startswith(('no visible', 'a tiny'))]
        norm = {}
        for e in done:
            k = re.sub('[0-9]+', 'N', e['cmd'])[:60]
            norm[k] = norm.get(k, 0) + 1
        top, n = max(norm.items(), key=lambda kv: kv[1])
        vals = [(t, _num(s)) for t, s in self.scores if el - t <= window and _num(s) is not None]
        sc = f' Score readings: {vals[0][1]:g} -> {vals[-1][1]:g}.' if len(vals) >= 2 else ''
        return (f'MEASURED over the last {window:.0f} s: {len(done)} inputs, {100 * (len(done) - len(dead)) // len(done)}% changed the picture, {len(norm)} different inputs, '
                f'the most repeated "{top}" {n} times.' + sc)

    def _evidence(self, el, review=False):
        rows = [f"  -{el - e['t']:4.1f}s pressed: {e['cmd'][:70]} | result: {e['result'] if e['change'] is not None else 'not known yet'}" for e in list(self.record)[-30:]]
        text = [self._brief_text(), f'Game time {el:.0f} s.', 'THE NOTES (as the player reads them):\n' + (self.ws.render(review=False) or '(none yet)'),
                self._stats(el), 'INPUTS of the player (oldest first) with the measured effect of each on the screen:\n' + ('\n'.join(rows) or '  (none yet)')]
        if self.ws.rules:
            text.insert(3, 'RULES the analyst has confirmed: ' + ' | '.join(self.ws.rules))
        if self.scores:
            text.append('Score readings: ' + ', '.join(f'{t:.0f}s: {s}' for t, s in self.scores[-12:]))
        if not review and self.ws.review:
            text.append('REVIEWER FINDINGS (independent; believe the evidence over your notes):\n' + self.ws.review)
        text.append('Images: the screenshots from about 8 s ago, 3 s ago and NOW (oldest first; the last one is NOW).')
        return '\n'.join(x for x in text if x)

    def _take_review(self, reply, asked):
        self.reviews += 1
        fixes = re.findall(r'BELIEF:.*', reply or '')
        nxt = re.search(r'(?mi)^\s*NEXT\s*:\s*(.*)', reply or '')
        adv = re.search(r'(?mi)^\s*ADVICE\s*:\s*(.*)', reply or '')
        prog = re.search(r'(?mi)^\s*PROGRESS\s*:\s*(.*)', reply or '')
        bits = [f.strip()[:230] for f in fixes[:3]]
        if adv and adv.group(1).lower().strip().startswith('too vague'):
            bits.append('your STRATEGY is too vague: ' + adv.group(1)[:140])
        if nxt:
            bits.append('NEXT: ' + nxt.group(1)[:160])
        if prog and prog.group(1).lower().strip().startswith(('worse', 'flat')):
            bits.append('PROGRESS: ' + prog.group(1)[:100])
        self.ws.review = ' || '.join(bits)[:700]
        self.ws.review_n = self.reviews
        print(f'reviewer {self.reviews} at {asked:.0f}s: {len(fixes)} finding(s) | {(nxt.group(1) if nxt else "")[:80]}', flush=True)
        if self.dir:
            try:
                (self.dir / 'review').mkdir(parents=True, exist_ok=True)
                (self.dir / 'review' / f'R{self.reviews:02d}.md').write_text(f'# Review {self.reviews} (game time {asked:.0f} s)\n\n{reply}\n')
            except Exception:
                pass

    def _persist(self):
        if self.game_key is not None:
            STORE[self.game_key] = {'f': dict(self.ws.f), 'rules': list(self.ws.rules), 'review': self.ws.review}
        self.ws.dump()
