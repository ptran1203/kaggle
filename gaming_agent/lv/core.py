# Derived from the public Kaggle notebook "0.294 | Qwen3.8-Flash-Next 125B + Background Coach" by lightningv08
# (https://www.kaggle.com/code/lightningv08/0-294-qwen3-8-flash-next-125b-background-coach), itself built on
# nihilisticneuralnet's QwenFN agent. Kept as the v2 baseline; edits are marked "# LOCAL:".
import json  # LOCAL: was imported in an earlier notebook cell
from lv.backend import MANAGER, restrict  # LOCAL: backend lives in its own module
from lv.binds import BINDS
from lv import notes as _nt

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
def _concurrent():
    """True when a plan can run while the actor plays: the actor's server batches calls, or the planner has its own server."""
    from lv.backend import PLANNER
    return getattr(MANAGER, 'concurrent', False) or PLANNER is not None


def T(key):
    return MANAGER.timing[key]


TRAIL_HOLD_MS = 1600     # a final open-ended hold lasts this long (covers the next think time, then releases)
MAX_PROGRAM_MS = 5000
IMG_SIDE = int(__import__('os').environ.get('GGA_IMG_SIDE', 1024))  # LOCAL: env override
# screenshot long side handed to the processor
FROZEN_EPS = 0.004       # mean |diff| (0..1) under which the screen counts as unchanged
COACH_HISTORY = os.environ.get('GGA_COACH_HISTORY', '0') == '1'   # the coach sees its own last two replies word for word
COACH_DIFF = os.environ.get('GGA_COACH_DIFF', '0') == '1'         # the coach gets a change image (what moved since ~2 s ago) and the frame before the last big scene change
BIG_CHANGE = 0.1        # scene change (level / game over / menu) -> re-plan
NOCPU = os.environ.get('GGA_NOCPU', '1') == '1'   # DEFAULT ON (LLM only): the model plays every step: no CPU scout filling in while a plan is written, no scripted unstick probes, no scripted fallback for an empty reply (GGA_NOCPU=0 brings the CPU helpers back) (best with GGA_CONCURRENT=1)
TURN = os.environ.get('GGA_TURN', '1') == '1'   # turn-based games: when the coach's PACE line says turn-based (judged by the coach from what the screen does, not from the brief's wording) a still screen is never 'frozen', no random-key scout, one tap per reply, no holds
UNSTICK_AFTER = 6        # frozen replies before scripted probes are interleaved
MOTION = os.environ.get('GGA_MOTION', '0') == '1'   # the actor's picture is the NOW frame blended with the frame from MOTION_LAG s ago (tinted cyan): moving things show twice
MOTION_LAG, MOTION_W = 0.6, 0.45                          # age of the history frame, weight of the history copy
MOTION_HELP = 'Motion: the screenshot is two moments blended. The solid picture is NOW; the faint cyan-tinted copy shows where things were 0.6 s ago. Anything that appears twice is moving from the cyan copy to the solid one, and the gap is how far it moved. Aim and move for where it is going, not where it was.'
GRID_MODE = os.environ.get('GGA_GRID', '3')       # '1' faint magenta lines every 100 units; '2' finer grid (minor lines every 50, labels on all four edges, line colour contrasts with the picture); '0' none
GRID_OVERLAY = GRID_MODE != '0'      # faint 0-999 axis grid drawn on the screenshot (axis-grid grounding scaffold); GGA_GRID=0 turns grid and its prompt lines off
GRID_BULLET = '- The magenta grid lines are a coordinate aid, not part of the game.' if GRID_OVERLAY else ''
GRID_IGNORE = ' Ignore the magenta grid lines, they are not part of the game.' if GRID_OVERLAY else ''
if GRID_MODE in ('2', '3'):
    GRID_BULLET, GRID_IGNORE = GRID_BULLET.replace('magenta grid', 'grid'), GRID_IGNORE.replace('magenta grid', 'grid')

COMMANDS = '''Commands (coordinates are on a 0-999 grid over the screenshot: x 0=left..999=right, y 0=top..999=bottom; the faint magenta lines and labels mark every 100 units; MS = milliseconds):
  click X Y               left click
  rclick X Y              right click
  clicks X Y N            N fast left clicks on one spot (N up to 40, about 16 per second)
  move X Y [MS]           move the pointer there (hover / aim), then wait MS
  drag X1 Y1 X2 Y2        press at X1 Y1, drag to X2 Y2, release
  tap KEY [N]             press KEY once (or N times)
  hold KEYS [MS]          hold keys together for MS, join keys with + (example: hold KEY1+KEY2 400)
  hold KEYS+Mouse X Y [MS]  also hold the left mouse button with the pointer at X Y (aim and fire)
  continue                keep the current input program running (use alone)
  wait MS                 press nothing for MS (replaces the running input; nothing stays pressed afterwards)
  type TEXT               type letters
In the commands KEY, KEY1, KEY2 stand for real key names: a single character (w a s d r 1 2 ...) or ArrowLeft ArrowRight ArrowUp ArrowDown Space Enter Escape Shift Tab Backspace. Use only keys the controls or the brief name.
One command is usually enough. Chain commands with ";" only for a fixed sequence that really runs in order (a menu, a combo), e.g.
  clicks 480 520 15; click 850 200
  hold w+Mouse 610 340 600; hold d+Mouse 650 330
Opposite keys (left and right, up and down) cancel each other: do not alternate them in one line, and never repeat a command to fill the line.
A hold without MS at the end lasts until your next reply. The game keeps running until your reply arrives. A new input replaces the running program; continue preserves it.'''

GRID_HELP = '''
Reading the grid: the magenta grid is drawn on the screenshot so you can aim and click exactly; it is not part of the game. Numbers on the top edge are x values and numbers on the left edge are y values, one line every 100 units. To get a point: find the two lines on each side of the target, estimate how far it sits between them (a quarter, half, three quarters) and interpolate. Example: a target halfway between the x lines 300 and 400 and a quarter of the way down from the y line 500 to 600 is x=350 y=525. Check x and y separately before you click, move or drag, and aim at the CENTRE of the target. A moving target will have moved by the time your input lands.'''
if not GRID_OVERLAY:
    COMMANDS = COMMANDS.replace('; the faint magenta lines and labels mark every 100 units', '')
if GRID_MODE == '3':
    COMMANDS = COMMANDS.replace('over the screenshot: x 0=left..999=right, y 0=top..999=bottom; the faint magenta lines and labels mark every 100 units',
                                'over the game picture, which sits inside a black margin that only holds the numbers: x 0=left edge of the picture..999=right edge, y 0=top edge..999=bottom edge; thin grid lines mark every 100 units')
    GRID_HELP = GRID_HELP.replace('Numbers on the top edge are x values and numbers on the left edge are y values, one line every 100 units', 'Numbers in the black margin on the top and bottom are x values and numbers in the margin on the left and right are y values, a numbered line every 100 units')
    GRID_HELP = GRID_HELP.replace('the magenta grid is drawn on the screenshot', 'the grid is drawn on the game picture')
if GRID_MODE == '2':
    COMMANDS = COMMANDS.replace('the faint magenta lines and labels mark every 100 units', 'thin grid lines mark every 50 units and the numbered ones every 100')
    GRID_HELP = (GRID_HELP.replace('the magenta grid is drawn', 'the grid is drawn')
                 .replace('one line every 100 units', 'a numbered line every 100 units and a fainter line halfway between (every 50); the numbers repeat on all four edges'))
if GRID_OVERLAY and os.environ.get('GGA_GRID_HELP', '1') == '1':      # 0 = the older prompt without the how-to-read-the-grid paragraph (A/B)
    COMMANDS += GRID_HELP

OCR = __import__('os').environ.get('GGA_OCR', '0') == '1'  # LOCAL: on-screen text (lv/ocr.py) on/off
MARKS = __import__('os').environ.get('GGA_MARKS', '0') == '1'  # LOCAL: numbered boxes (set-of-mark) on/off
if MARKS:
    COMMANDS += '''
  mark N                  click the centre of numbered box N drawn on the screenshot (exact; use it for buttons, icons and other targets that have a box; the list of boxes is given with each screenshot)'''

SYSTEM_ACT = f'''You are an expert video-game player controlling a real-time browser game from screenshots. The game may keep running while you think. Work out from the brief and from what your inputs did whether this game needs a continuous input (hold a key), one input per decision (a step, a click) or an input only when something changes, and give only what it needs. The score is whatever the brief says it is (points, money, levels, distance, survival time, ...): do what raises it and never what the brief says lowers it; doing nothing usually scores 0.

{COMMANDS}

How to play well:
- Follow the brief, the controls, and the NOTES from your coach.
- If a title, menu, pause, level-complete or game-over screen shows, get back into play: click its button (Play, Start, Retry, Continue, OK, Next) or press the key it names (often Enter or Space).
- Start screens: press the start key ONCE. If the next screenshot still shows the same start or game-over screen, the game may need a moment: look again before pressing it a second time. A line made of waits does nothing.
- Click exactly on the centre of the buttons and targets you see.
- If recent inputs caused no visible change, do something different.
{GRID_BULLET}
Reply with ONE line of commands and nothing else.'''

SEE = os.environ.get('GGA_SEE', '1') == '1'          # the actor first writes one line on what it sees (GGA_SEE=0: commands only); agent_code arms flip it per attempt
MEMORY = ''      # what earlier attempts in this game did and how long they lasted; agent_code keeps it up to date
SYSTEM_ACT_SEE = SYSTEM_ACT.replace('Reply with ONE line of commands and nothing else.',
    'Reply with exactly two lines. SEE: one short sentence on where the player is relative to the line, hazards or targets '
    '(left/right/above/below, near/far) and the state of the game. ACT: ONE line of commands that reacts to what you saw.')

if os.environ.get('GGA_REASON', '0') == '1':         # the SEE line carries a decision: what matters now, what to do about it and why
    SYSTEM_ACT_SEE = SYSTEM_ACT.replace('Reply with ONE line of commands and nothing else.',
        'Reply with exactly two lines. SEE: ONE sentence of at most 30 words, the reasoning, in the form "<what my last input did, from the Recent inputs list and the screenshot>, so I should <action>" '
        '(for example: my last input changed only a few pixels and the player is still where it was, so it did not work and I should try a different input). '
        'If the same input was tried two or more times and the screen barely changed, it did not work: choose a different input. '
        'Name at least one object you can really see in the screenshot with its grid position, for example "ship at (700,300)" (if the GAME MODEL has an OBJECTS line, find the player by the look it gives), and what the NOTES, your strategy or the brief ask for. ACT: ONE line of commands that does exactly what you said.')

_SEE_MED = SYSTEM_ACT_SEE[SYSTEM_ACT_SEE.index('Reply with exactly two lines'):]       # the SEE instruction in use (the medium effort level)
_SEE_LOW = 'Reply with exactly two lines. SEE: ONE short sentence of at most 15 words: what the screen shows now and what to do. ACT: ONE line of commands that does exactly that.'
_SEE_HIGH = ('Reply with exactly two lines. SEE: at most 60 words in the form "<Observation: what the NOTES and the GAME MODEL from your coach say matters, the state now on the screenshot '
             '(name what you can really see with its grid position, and numbers you can read), and what my last input did, from the Recent inputs list>. So I should <do X> to <get Y>" '
             'where Y is the reward: the score or metric the coach named, or the lesson the coach wants tested. '
             'If the same input was tried two or more times and the screen barely changed, it did not work: choose a different input. ACT: ONE line of commands that does exactly what you said.')
EFFORT = os.environ.get('GGA_ACTOR_EFFORT', 'med')    # actor effort: low | med | high | auto (turn-based games high, real-time med, low while replies are slow)
EFFORT_BY_GAME = dict(p.split('=', 1) for p in os.environ.get('GGA_EFFORT_BY_GAME', '').replace(' ', '').split(',') if '=' in p)   # EXPERIMENT ONLY, never for a submission: 'off_line=low,cavebots=med' fixes the actor effort per game id (the mapping is in the config, not in the code)
LAG_TEXT = os.environ.get('GGA_LAG_TEXT', '1') == '1'     # the actor prompt says how old the screenshot is when its inputs land (measured reply time) instead of calling it NOW
COACH_STATE = os.environ.get('GGA_COACH_STATE', '0') == '1'   # the coach is given the whole game so far: all score readings, restarts, what every kind of input did, digests of all its earlier cards and its last thinking
AHEAD = os.environ.get('GGA_AHEAD', '0') == '1'     # time-aware actor: ONE screenshot (NOW) + measured reply delay, it predicts where things will be when its inputs land
SYSTEM_ACT_AHEAD = SYSTEM_ACT.replace('Reply with ONE line of commands and nothing else.',
    'Reply with exactly two lines. SEE: ONE short sentence that predicts the situation when your inputs land (what moves where, how fast, '
    'where the player will be, what to reach or avoid then). ACT: ONE line of commands for THAT moment, not for the screenshot as it is now.')

PROMPT2 = os.environ.get('GGA_PROMPT2', '0') == '1'  # redesigned actor prompt: one contract (system), facts only (user), latency stated, SEE = positions, wait = real idle
KEY_COMMANDS = '''Commands (MS = milliseconds):
  tap KEY [N]        press KEY once (or N times)
  hold KEYS [MS]     hold keys together (join with +, example: hold KEY1+KEY2 300); WITHOUT MS the hold lasts until your next reply
  wait MS            press nothing for MS (replaces the running input; nothing stays pressed afterwards)
In the commands KEY, KEY1, KEY2 stand for real key names: a single character (w a s d r 1 2 ...) or ArrowLeft ArrowRight ArrowUp ArrowDown Space Enter Escape Shift Tab Backspace. Use only keys the controls or the brief name.'''


CMDSET = os.environ.get('GGA_CMDSET', '1') == '1'            # the actor's system prompt and grammar list only the commands this game can use
COACH_BRIEF = os.environ.get('GGA_COACH_BRIEF', '1') == '1'  # once the coach has written GAME + CONTROLS the actor gets those (+ the brief's scoring sentences) instead of the raw brief
_SYSTEMS = {}
REWARD = os.environ.get('GGA_REWARD', '1') == '1'       # the actor is told how the coach's score readings moved and what it decided to do in between


def actor_system(mouse, turn, keys, effort='med'):
    """SYSTEM_ACT_SEE cut down to this game: no mouse commands and no click-aiming text for keyboard-only games, taps only when turn-based."""
    key = (bool(mouse), bool(turn), tuple(keys or ()), BINDS.sig(), BINDS.only(turn), effort)
    if key in _SYSTEMS:
        return _SYSTEMS[key]
    head = COMMANDS.split(chr(10))[0] if mouse else 'Commands (MS = milliseconds):'
    rows = []
    if mouse:
        rows += ['  click X Y               left click', '  rclick X Y              right click',
                 '  clicks X Y N            N fast left clicks on one spot (N up to 40, about 16 per second)',
                 '  move X Y [MS]           move the pointer there (hover / aim), then wait MS',
                 '  drag X1 Y1 X2 Y2        press at X1 Y1, drag to X2 Y2, release']
    rows.append('  tap KEY' + ('' if turn else ' [N]') + '             press KEY once' + ('' if turn else ' (or N times)'))
    if not turn:
        rows.append('  hold KEYS [MS]          hold keys together for MS, join keys with + (example: hold KEY1+KEY2 400)')
        if mouse:
            rows.append('  hold KEYS+Mouse X Y [MS]  also hold the left mouse button with the pointer at X Y (aim and fire)')
        rows += ['  continue                keep the current input program running (use alone)',
                 '  wait MS                 press nothing for MS (replaces the running input; nothing stays pressed afterwards)']
    if mouse:
        rows.append('  type TEXT               type letters')
    only = BINDS.only(turn)
    if only:                                  # the actor acts with the coach's named actions; turning them into keys and mouse is the code's job
        rows = [r for r in rows if r.lstrip().startswith(('click X', 'rclick'))] if mouse else []
        rows += ['  wait MS                 do nothing for MS', '  continue                keep the current input going (use alone)']
    if BINDS.items:
        rows.append('Actions of this game (give them like commands, N = a number; each does what is written after the =):' if only else 'Shortcuts for this game (use them like commands, N = a number):')
        rows += BINDS.prompt_rows()
    out = [head] + rows
    if only:
        out.append('Use the actions above for everything in play; click only for menus and buttons. Give one action, or two joined with ";" when they really happen in order.')
    elif keys:
        out.append('Keys this game uses: ' + ' '.join(keys) + '. KEY stands for one of them' + ('; use only these.' if not turn else '.'))
    else:
        out.append('In the commands KEY, KEY1, KEY2 stand for real key names: a single character (w a s d r 1 2 ...) or ArrowLeft ArrowRight ArrowUp ArrowDown Space Enter Escape Shift Tab Backspace. Use only keys the controls or the brief name.')
    if only:
        pass
    elif turn:
        out.append('Give ONE command per reply: the game does not move until you press a key, and each tap is one step.')
    else:
        ex = 'clicks 480 520 15; click 850 200' if mouse else 'tap Enter; hold KEY 300'
        out.append('One command is usually enough. Chain commands with ";" only for a fixed sequence that really runs in order (a menu, a combo), e.g.' + chr(10) + '  ' + ex)
        out.append('Opposite keys (left and right, up and down) cancel each other: do not alternate them in one line, and never repeat a command to fill the line.')
        out.append('A hold without MS at the end lasts until your next reply. The game keeps running until your reply arrives. A new input replaces the running program; continue preserves it.')
    if GRID_OVERLAY:
        if mouse:
            out.append(GRID_HELP.lstrip(chr(10)))
        else:
            out.append('The thin grid lines and the numbers in the black margin mark positions on a 0-999 grid over the game picture (x 0=left edge..999=right edge, y 0=top edge..999=bottom edge). The grid is not part of the game: use it to say where things are.')
    text = SYSTEM_ACT_SEE.replace(COMMANDS, chr(10).join(out))
    if effort != 'med':
        text = text.replace(_SEE_MED, _SEE_LOW if effort == 'low' else _SEE_HIGH)
    if not mouse:
        text = text.replace('- Click exactly on the centre of the buttons and targets you see.' + chr(10), '')
        text = text.replace('click its button (Play, Start, Retry, Continue, OK, Next) or press the key it names', 'press the key it names')
    if turn:
        text = text.replace(' A line made of waits does nothing.', '')
    _SYSTEMS[key] = text
    return text


def act2_system(mouse=True):
    """The actor's whole contract, stated once. Keyboard-only games get no coordinates and no grid."""
    where = ('direction (left/right/above/below) and position on the 0-999 grid' if mouse
             else 'direction (left/right/above/below) and distance in player widths')
    return f'''You play a real-time browser game from screenshots. The game keeps running while you think.

{COMMANDS if mouse else KEY_COMMANDS}

Timing: your reply reaches the game some time AFTER the screenshot was taken (the prompt says how long), and your next reply comes about that long after. Things keep moving: aim where they will be when your input lands.
How to act:
- To move or steer, give ONE hold without MS (example: hold KEY). It runs until your next reply, which can correct it. Size your moves with the MEASURED facts when they are given.
- For a small correction, give one short hold with MS (example: hold KEY 150); after it nothing is pressed until your next reply.
- "wait 200" presses nothing for 200 ms and leaves nothing pressed after it. Use it when the player is already where it should be.
- Chain commands with "; " ONLY for a fixed sequence that really runs in order (a menu, a combo). Never repeat the same command in one line, and do not alternate opposite keys in one line: they cancel each other.
- If a title, menu, pause or game-over screen shows, press the key it names or click its button, and play on in the same line.
Reply with exactly two lines:
SEE: what the screenshot shows that matters for your next input: where the player is and where the nearest target and the nearest hazard are, with {where}. Do not repeat the goal or the brief.
ACT: one line of commands.'''


def act2_text(info, b, lag, measured=(), strategy='', strategy_age=0.0, inputs='', warning='', card=''):
    """The actor's user text: facts only, no instructions that contradict the system prompt."""
    keys = brief_hint(b).replace('KEYS from the brief: ', '')
    rows = [f"Game: {info.get('title', '')} ({info.get('genre', '')})",
            f"Goal: {info.get('description', '')}",
            f"Controls: {info.get('controls', '')} (keys: {keys})"]
    if card:
        rows.append('Game card: ' + card)
    rows.append(f'Timing: your reply lands about {lag:.1f} s after this screenshot, and the next one about {lag:.1f} s after that.')
    if measured:
        rows.append('MEASURED (what inputs really did in this game):' + chr(10) + chr(10).join('  - ' + m for m in measured))
    if strategy:
        rows.append(f'STRATEGY from your coach ({strategy_age:.0f} s old; trust the screenshot where they disagree):' + chr(10) + strategy)
    if inputs:
        rows.append('Your last inputs (oldest first):' + chr(10) + inputs)
    if warning:
        rows.append('WARNING: ' + warning)
    rows.append('Reply with SEE and ACT.')
    return chr(10).join(rows)


SYSTEM_PLAN = f'''You are an expert video-game player and coach for a real-time browser game you have never seen. You get screenshots from the last seconds (oldest first, the last one is NOW), the brief, your previous notes, and a log of recent inputs with how much the screen changed after each. Work out how this game is played and how to score more, then give the next inputs. The score is whatever the brief says it is (points, money, levels, distance, survival time, ...): do what raises it and never what the brief says lowers it; doing nothing usually scores 0.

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

Reflect like a coach reviewing a replay: if the score stopped rising, a life was lost or the game ended, say in LEARNED what caused it and how to avoid it; keep what worked, drop what did not.{GRID_IGNORE}

Reply in exactly this format, one short line each:
SCREEN: what is on screen now
SCORE: the score, money or level shown, or ?
LEARNED: what the inputs did and did not do so far
PLAN: the best concrete tactic for the next 30 seconds (where to click, which keys, what to avoid)
ACT: one line of commands to run now'''

BINDS_ON = os.environ.get('GGA_BINDS', '0') == '1'      # the coach may write shortcut commands (BIND lines); off by default
BIND_LINE = 'BIND: the named actions the player will use, one line per action, written with the normal commands: `name p1 p2 = command` (p1 p2 = numbers the player gives, such as a screen position; `name = command` takes none). Name each action as a verb of this game and cover every input the player needs while playing: each direction of movement, firing or using something at a point, other abilities (example forms: `fire x y = hold Mouse x y 400`, `go_left = hold KEY 300` with the real key from the controls). The player then plays ONLY with these actions plus click, wait and continue, so leave none out; menus and buttons are done with click. Up to 10 lines, only inputs the controls or your tests showed; write the same line again only to change it' + chr(10)
COACH = os.environ.get('GGA_COACH', '0') == '1'     # coach mode: the planner keeps a journal of cause -> effect -> why, thinks longer, its notes outlive slow replies
SYSTEM_COACH = SYSTEM_PLAN.split('Reply in exactly this format')[0].replace(
    'Work out how this game is played and how to score more, then give the next inputs.',
    'You are not the one playing. Your job is to build and keep up to date an understanding of this game that makes the player better every minute: what the game is, how fast it is, what works and what does not, and how to tell good play from bad. You also get your GAME MODEL and JOURNAL from earlier turns; correct them when the evidence says they are wrong, and leave them alone when it does not.') +     'Before you write the STRATEGY, check it against how the brief defines the score: never plan something that would make that score smaller. Think like a player who learns the rules by experiment: compare the screenshots and the log, read every number on the screen (resources, score, health, time, wave), and say what each input CAUSED (judge it with numbers before and after, but write down the lesson, not the numbers). The brief describes screens the game MAY show; only treat a screen as shown when the screenshot itself shows it. The player reads your notes 10-30 s after you write them, and the screen has changed by then, so a note about the present state only confuses it. Write only what stays true: what the rules are, what kinds of objects look like and do, what to avoid, what worked or failed as a LESSON (the input and why), and what to do in the future as a rule (when X is on the screen, do Y). Never write a state of the moment: no positions of anything that moves, no current values or counts (health, energy, score, resources, how many things are built), no words like now, currently, so far or "no buildings yet". Use the numbers you see to judge, then write the lesson without them. A place may be named only if it stays fixed (a HUD readout, a button, a wall) and then say which screen or level. Use the measured PACE numbers and the log, not guesses: a game that changes by itself while nobody presses anything is real-time; a game whose screen stays completely still until a key is pressed, then changes once and stops, is turn-based.' + chr(10) + chr(10) + '''Reply in exactly this format, one line each:
GAME: what this game is, what you control, what the score counts and what ends or hurts a run (one line; write unchanged when your GAME MODEL is still right)
CONTROLS: the inputs this game uses and what each does (keys, mouse buttons, menu buttons), from the brief and what you saw; leave out inputs that do nothing in play; write unchanged when your GAME MODEL is still right
OBJECTS: what each kind of object LOOKS like (colour, shape, size) and what it is or does: first the PLAYER (the thing that moves when an input is pressed: check the log's 'changed near (x,y)' against the screenshots), then up to 4 kinds of target, pickup, enemy, hazard, wall or exit; look only, no positions (they move); write unchanged when your GAME MODEL is still right
PACE: real-time, turn-based or unknown, then the evidence (whether the screen moves when nothing is pressed, what one press does) (write unchanged when still right)
METRICS: up to 4 readings that show good play (names and where to look, never their current values). The FIRST one is what the brief says the score counts (or the closest thing on the screen: a timer, a counter, the score readout), and say if it is not shown. Then at most 3 helpers (a resource that only matters if it limits you, health, a bar). Each one: name, where it is, and better when higher / lower / only a limit. Give (x,y) ONLY for a readout fixed on the screen (HUD text); for a bar or number attached to something that moves write 'on the <thing>' and no coordinates. Read the position from the grid lines, not from memory. Or unchanged
WORKS: one NEW confirmed lesson: input -> what it does -> why it helps, as a rule that stays true (no numbers of the moment, not a repeat of the journal), or none
FAILS: one NEW lesson about what did not work or hurt: the input, where it was tried (only if the place is fixed) and what it caused, as a rule to avoid (no numbers of the moment), or none
MOVE: how far and which way one input moved the player, measured from the screenshots and the log (example: hold KEY 200 -> about 1 player width in the direction of that key), or ?
NEXT: one input or idea you have not tried yet that the journal does not already cover, as a rule for the future (keys, kinds of target; coordinates only for fixed things), or none
STRATEGY: what the player should do from now on, written as rules that stay true (when X appears do Y; always avoid Z; first do A, then B), built only on your GAME MODEL, JOURNAL and the log (what worked, what failed, what you have not tried). Concrete keys and kinds of target, not the current positions of moving things. Never repeat the game description, the controls or your earlier strategy; if you learned nothing new write: unchanged
SCREEN: what is on screen now, for yourself only (the player never sees this line; include the numbers you can read)
SCORE: the score, money or level shown now, for yourself only, or ?
ACT: one line of commands to run now'''

SYSTEM_COACH = SYSTEM_COACH.replace('say in LEARNED what caused it', 'say in WORKS or FAILS what caused it')
if BINDS_ON:
    SYSTEM_COACH = SYSTEM_COACH.replace(chr(10) + 'OBJECTS: what each kind', chr(10) + BIND_LINE + 'OBJECTS: what each kind', 1)

JOURNAL_MAX = 30 if _nt.ON else 14                       # lessons kept in the journal (GGA_NOTES keeps more: the coach checks them against the decision strips)
NOTES_PARA = ('You also get NOTES kept by the harness from the first second of this game (after your own notes): the DECISION LOG (every decision of the player and what the screen did after it), '
              'your STRATEGY VERSIONS with how the score moved while each was in force, your NEXT IDEAS and whether the player tried them, and DECISION STRIPS (the last images: left = the screen when the player decided, '
              'right = a few seconds later). You do not need to copy any of it into your reply. Use it as a reviewer: check each lesson of your JOURNAL against the strips and the log, write a new lesson only when they show '
              'something the JOURNAL does not already say, and when a strip contradicts a lesson write the corrected lesson as WORKS or FAILS. A strategy that did not raise the score must change; an idea the player already tried is not NEXT any more.' + chr(10) + chr(10))
SYSTEM_CHECK = ('You check one command of a player in a browser game before it is played. Reply with exactly one line: OK when the command moves toward the goal of the strategy and is not an input that already changed nothing here; '
                'otherwise FIX: followed by one better command line using the same command words (tap KEY, hold KEY ms, click x y, wait ms). Never explain.')
SYSTEM_PROMPT_REVIEW = ('You are the coach of a player in a browser game. Read the prompt the player gets and the game model you built. Say what is wrong, missing or misleading for THIS game, as at most 3 lines, nothing else: '
                        'ADD: one rule to add, written as an instruction to the player, true for this game (no positions of things that move) or REMOVE: the exact sentence of the user text that is wrong or misleading. If nothing needs a change write NONE.')
if _nt.ON:
    SYSTEM_COACH = SYSTEM_COACH.replace('PACE: real-time, turn-based or unknown, then the evidence', 'PACE: fast (the screen changes all the time and things move every second), medium, slow (the screen changes only now and then) or turn-based (still until a key is pressed): that word first, then the evidence', 1)
    SYSTEM_COACH = SYSTEM_COACH.replace('Reply in exactly this format', NOTES_PARA + 'Reply in exactly this format', 1)

COACH_ACT = os.environ.get('GGA_COACH_ACT', '0') == '1'   # default 0: the coach only writes journal / move / strategy; the actor always makes its own move (no stale ACT line from the plan)
REVIEW = COACH and os.environ.get('GGA_REVIEW', '0') == '1'   # coach reviews ~30 s of play (contact sheet + timeline) and plans for the highest score
SYSTEM_REVIEW = f'''You are a top player coaching a real-time browser game you have never seen. Your job: work out how to get the HIGHEST POSSIBLE SCORE in this game, from what really happened so far, and turn it into a plan the fast player (a weaker model that acts every second) can follow.

You get:
- the brief and the controls;
- a CONTACT SHEET: one image with small frames of the last ~30 s in time order (left to right, top to bottom, each labelled with how many seconds ago);
- the NOW screenshot (full size);
- the TIMELINE: one row per input of the player: time, what it said it saw, what it pressed, how much of the screen changed;
- your JOURNAL of confirmed facts, your last TEST, your last strategy, and the score readings.

{COMMANDS}

Review it like a replay: what does the score count, what made it rise, what made it stop rising, what lost health or a life or ended the run, which inputs worked and which did nothing. Read the numbers on screen (score, money, health, resources, timer, wave). Do not trust the player's SEE notes blindly: check them against the frames. Never call an input useless from one weak signal: design a TEST instead.

Reply in exactly this format, one line each:
SCREEN: what is on screen now (with the numbers you can read)
SCORE: the score, money or level shown, or ?
WIN: how this game gives points and what ends or hurts a run (the rules as far as you know them; say which are confirmed)
EFFECT: the most important fact the last 30 s show: cause -> measurable result -> why it matters (a new fact, not a repeat of the journal), or none
MOVE: how far and which way one input moves the player (example: hold KEY 200 -> about 1 player width in the direction of that key), or ?
TEST: did your last test hold (confirmed / refuted / unclear)? Then one new test: "do X, expect Y" for the most important unknown, or none
STRATEGY: a plan for the next minute that is NEW: built only on what the replay showed (what raised the score, what failed, what is untried), as a short ordered list with concrete keys and places. Never repeat the game description, the controls or your earlier strategy; if you learned nothing new write: unchanged
ACT: one line of commands to run now'''

if COACH and not COACH_ACT:
    SYSTEM_COACH = SYSTEM_COACH.replace(chr(10) + 'ACT: one line of commands to run now', '').replace('then give the next inputs.', 'then write down what you learned.')
    SYSTEM_REVIEW = SYSTEM_REVIEW.replace(chr(10) + 'ACT: one line of commands to run now', '')


def contact_sheet(hist, el, n=20, cols=5, w=256, h=160):
    """The last n history frames tiled in one image, each labelled with its age: a whole stretch of play for the cost of one screenshot."""
    from PIL import ImageDraw
    shots = list(hist)[-n:]
    rows = max(1, (len(shots) + cols - 1) // cols)
    sheet = Image.new('RGB', (cols * w, rows * h), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    for i, (t, im) in enumerate(shots):
        x, y = (i % cols) * w, (i // cols) * h
        sheet.paste(im, (x, y))
        d.rectangle([x, y, x + 74, y + 18], fill=(0, 0, 0))
        d.text((x + 4, y + 3), f'-{el - t:.0f}s', fill=(255, 255, 0))
        d.rectangle([x, y, x + w - 1, y + h - 1], outline=(255, 0, 255))
    return sheet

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


def parse_program(text, binds=True):
    ops = []
    for part in re.split(r'[;|]', _pick_line(text)):
        toks = re.sub(r'[,()=]', ' ', part).split()
        if not toks:
            continue
        verb = toks[0].lower().rstrip(':')
        args = toks[1:]
        if binds and verb in BINDS.items:                      # a binding the coach wrote: run its template
            ops += parse_program(BINDS.expand(verb, args), binds=False)
            if len(ops) >= 12:
                break
            continue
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


def parse_program_plain(text):
    return parse_program(text, binds=False)


START_KEYS = {'Space', 'Enter'}


def sanitize(ops, idle=False):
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
    if idle and out and not real:            # PROMPT2, game running: a line of waits is a deliberate "do nothing", keep it
        return [{'op': 'wait', 'ms': max(o.get('ms') or 0 for o in out if o['op'] == 'wait') if any(o['op'] == 'wait' for o in out) else 200}]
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


def grid_overlay3(img):
    """GGA_GRID=3: the picture is NOT covered by numbers. It is placed in a black margin; the 0-999 numbers sit in the margin on all
    four sides and thin grid lines (every 100, light on dark parts and dark on light parts) run across the picture."""
    import PIL.ImageFilter as _F
    im = img.convert('RGB')
    w, h = im.size
    a = np.asarray(im, dtype=np.float32)
    lum = np.asarray(im.convert('L').filter(_F.GaussianBlur(3)), dtype=np.float32) / 255.0
    ink = np.where(lum > 0.5, 0.0, 255.0)
    for v in range(100, 1000, 100):
        alpha = 0.6
        x = round(v * (w - 1) / 999)
        y = round(v * (h - 1) / 999)
        a[:, x, :] = a[:, x, :] * (1 - alpha) + ink[:, x, None] * alpha
        a[y, :, :] = a[y, :, :] * (1 - alpha) + ink[y, :, None] * alpha
    fs = max(10, min(w, h) // 45)
    m = int(fs * 1.5) + 4
    out = Image.new('RGB', (w + 2 * m, h + 2 * m), (0, 0, 0))
    out.paste(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)), (m, m))
    d = ImageDraw.Draw(out)
    font = _font(fs)
    tw = int(3 * fs * 0.62)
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


def _repeat_of(text, older):
    """True when text says nearly what one of the older journal entries already says (word overlap)."""
    words = lambda t: set(re.findall(r'[a-z0-9]+', t.lower()))
    a = words(text)
    return any(a and len(a & words(o)) / len(a | words(o)) >= 0.5 for o in older)


def _result(e):
    return e.get('result') or ('?' if e['change'] is None else f"{100 * e['change']:.1f}% of the screen changed")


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
    hint = 'KEYS from the brief: ' + ('; '.join(parts) if parts else 'not stated (try arrows, Space, Enter, mouse)')
    return hint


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
from lv.ctrl import Controller as CtrlController, SYSTEM_RULES, DIRS as CTRL_DIRS
from lv.pilot import Pilot, SYSTEM_PILOT, SYSTEM_SCORE
from lv.gdino import DETECTOR

# Game state is owned by step(). The worker only receives a frozen prompt and images.
PLAN_WORKER = ThreadPoolExecutor(max_workers=1)
PILOT = os.environ.get('GGA_PILOT', '0') == '1'   # slow loop: the model writes a Python program (lv/pilot.py), the CPU runs it every tick, score readings tell the model how it did; real-time games only (turn-based ones stay on the actor + coach)
PILOT_TOKENS = int(os.environ.get('GGA_PILOT_TOKENS', 2200))      # what one write may think + code
PILOT_SCORE_EVERY_S = float(os.environ.get('GGA_PILOT_SCORE_EVERY', 4.0))
PILOT_MIN_GAP_S = 6.0
SCORE_WORKER = ThreadPoolExecutor(max_workers=1)
CTRL = PILOT or os.environ.get('GGA_CTRL', '0') == '1'     # rule controller: the model writes a few rules (lv/ctrl.py), the CPU runs them every tick; the actor only plays while there are no rules (menus, game over)
CTRL_WORKER = ThreadPoolExecutor(max_workers=1)
CTRL_EVERY_S = float(os.environ.get('GGA_CTRL_EVERY', 15.0))   # seconds between rule rewrites
CTRL_FIRST_S = 4.0                                 # seconds of live (changing) screen before the first rules are written
CTRL_TOKENS = 380
GDINO = os.environ.get('GGA_GDINO', '')           # Grounding DINO: 'actor' = its detections go into the actor's prompt as a hint line; 'ctrl' = its words go on the numbered objects the rule writer sees (needs GGA_CTRL=1)
GD_WORKER = ThreadPoolExecutor(max_workers=1)
GD_EVERY_S = 0.6                                   # least seconds between two detector runs (actor mode)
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
        self.journal = []                    # coach mode: [(t, 'cause -> result -> why')]
        self.strategy = ''
        self.next_try = ''
        self.nt = _nt.Notes()                # decision log, strips, strategy versions, pace class (GGA_NOTES); the pace class is kept in every run
        self.card_fp = None                  # what the coach's lessons / strategy / idea looked like when the current card was asked
        self.extra_lines, self.last_actor_text, self.review_future = [], '', None     # GGA_PROMPT_REVIEW=apply: lines the coach added to the actor prompt
        self.move_fact = ''                  # coach mode: how far one input moves the player (MOVE line)
        self.plan_t = None
        self.log = deque(maxlen=40)         # {'t', 'cmd', 'change', 'key', 'see', 'mode'}; prompts show the last few, the review the last ~30
        self.frames = deque(maxlen=48)      # (elapsed, PIL image)
        self.coach_replies = deque(maxlen=2)   # (game time asked, full reply text) of the coach's last answers
        self.score_all, self.card_hist, self.input_stats = [], [], {}    # whole-game memory for the coach: every score reading, (time, thinking, reply) of every card, per kind of input [times, times the screen changed]
        self.scene_before, self.scene_t = None, -99.0   # (time, frame) just before the last big scene change (game over, level, menu)
        self.raw_hist = deque(maxlen=12)    # GGA_MOTION: (elapsed, plain frame without the grid)
        self.motion_on = False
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
        self.ctrl = Pilot() if PILOT else CtrlController()        # GGA_CTRL: objects, player discovery and the model's rules (GGA_PILOT: the model's program)
        self.score_future, self.score_t = None, -9.0
        self.ctrl_pending, self.ctrl_t, self.ctrl_reply, self.ctrl_cmd = None, None, '', ''
        self.live_s, self.last_big, self.last_dirs = 0.0, -99.0, ()
        self.coach_applied = set()
        self.gd_future, self.gd_t, self.gd_dets, self.gd_future_t = None, -9.0, (None, []), 0.0      # Grounding DINO: job in flight, time of the last run, (game time of the frame, detections)
        self.noop = {}                      # screen_key -> set of commands that changed nothing there
        self.unstick_i = 0
        self.last_action = 'none'
        self.mode = ''
        self.brief = None                   # read_brief(info), on the first observation of the game
        self.card = None                    # parse_card(...): the game card made from the first screenshot
        BINDS.reset()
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
        if self.log and self.log[-1]['change'] is None:
            self.log[-1]['change'] = delta
            if self.log[-1].get('cmd'):
                st = self.input_stats.setdefault(re.sub('[0-9]+', 'N', self.log[-1]['cmd'])[:70], [0, 0])
                st[0] += 1
                st[1] += 1 if moved else 0
            self.log[-1]['result'] = describe_change(self.prev_medium, medium, amb) if not first else ''
            if moved and self.log[-1].get('ops'):
                self.last_good = self.log[-1]['ops']
            if not moved and self.log[-1]['key'] and 'mode' in self.log[-1]:
                self.noop.setdefault(self.log[-1]['key'], set()).add(self.log[-1]['cmd'])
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
        img.thumbnail((IMG_SIDE, IMG_SIDE))
        self.motion_on = False
        plain, blended = img, None
        if MOTION:
            older = [f for f in self.raw_hist if el - f[0] >= MOTION_LAG - 0.15]
            if older:
                t_old, old_arr = older[-1]
                if el - t_old <= 3 * MOTION_LAG and float(np.abs(_small(Image.fromarray(old_arr)) - small).mean()) < BIG_CHANGE:
                    now_arr = np.asarray(img, dtype=np.float32)
                    if old_arr.shape == now_arr.shape:
                        tint = np.array([0.55, 1.0, 1.0], dtype=np.float32)
                        blended = Image.fromarray(np.clip((1 - MOTION_W) * now_arr + MOTION_W * old_arr.astype(np.float32) * tint, 0, 255).astype(np.uint8))
                        self.motion_on = True
            self.raw_hist.append((el, np.asarray(view.copy().resize(img.size), dtype=np.uint8)))
        if GRID_OVERLAY:
            gf = grid_overlay3 if GRID_MODE == '3' else grid_overlay2 if GRID_MODE == '2' else grid_overlay
            img = gf(plain)
            aimg = gf(blended) if blended is not None else img
        else:
            img, aimg = plain, (blended if blended is not None else plain)
        self.marks = []
        if MARKS:                                    # LOCAL: numbered boxes on the current frame
            try:
                self.marks = find_marks(frame)
                img = draw_marks(img, self.marks)
            except Exception as e:
                print('marks error:', repr(e)[:120])
        if COACH_DIFF and self.frames and delta > BIG_CHANGE and el - self.scene_t > 3.0:
            self.scene_before, self.scene_t = self.frames[-1], el
        self.frames.append((el, img))
        if _nt.ON:
            self.nt.tick(el, view)
        if REVIEW and el - self.hist_t >= 1.5:
            self.hist.append((el, view.resize((256, 160))))
            self.hist_t = el
        self.steps += 1
        self._frame, self._skey = frame, skey
        if CTRL:
            self._ctrl_tick(info, view, plain, el, delta)
        if GDINO == 'actor':
            self._gd_tick(plain, el)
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
            if not future.done() and not _concurrent() and not NOCPU:
                return self._scout_action(obs, tools, el, skey)          # one GPU stream: the planner has the model, the explorer plays
            ready = future.done()                                         # concurrent server: the actor keeps playing while the planner thinks
            if ready:
                self.pending = None
                reply = future.result()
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

        if NOCPU and need_plan:                      # ask for the plan in the background and let the model act this step as well
            self.plan_t = el
            self.plan_scene_changed = False
            self.pending = (self._request_plan(info, el, refused), el, small.copy())
            need_plan = False
        ctrl_ops = None
        if CTRL and not plan_action and self.ctrl.active(el) and not self._turn_mode() and self.frozen < 3:
            ctrl_ops, clabel = self.ctrl.act(el)
        if ctrl_ops is not None:
            self.mode, text = 'ctrl', ''
        elif plan_action:
            self.mode, text = 'plan', plan_action
        elif self.frozen >= UNSTICK_AFTER and self.frozen % 2 == 0 and not need_plan and not NOCPU:
            self.mode = 'unstick'
            text = self._unstick_text()
        elif need_plan:
            self.plan_t = el
            self.plan_scene_changed = False
            self.pending = (self._request_plan(info, el, refused), el, small.copy())
            return self._scout_action(obs, tools, el, skey)
        else:
            self.mode = 'act'
            if PROMPT2:
                mouse = bool(self.brief.get('mouse')) if self.brief else True
                im2 = aimg
                if not mouse:                                  # keyboard-only game: the coordinate grid is only noise
                    im2 = view.copy()
                    im2.thumbnail((IMG_SIDE, IMG_SIDE))
                text = MANAGER.generate(act2_system(mouse), [im2], self._with_motion(self._act2_prompt(info, el, refused, skey)), '', T('ACT_MAX_TOKENS'), 'see')
            elif AHEAD:
                text = MANAGER.generate(SYSTEM_ACT_AHEAD, *self._ahead_inputs(info, el, refused, skey, img), '', T('ACT_MAX_TOKENS'), 'see')
            else:
                self.last_actor_text = self._with_motion(self._act_prompt(info, el, refused, skey))
                text = MANAGER.generate(self._actor_system(), [aimg], self.last_actor_text, '',
                                        T('ACT_MAX_TOKENS'), 'see' if SEE else 'line')
            if _nt.SELFCHECK and self.nt.pace in ('slow', 'turn') and self.frozen < 3:
                text = self._self_check(text, info, el, aimg, skey)

        if MARKS and self.marks:                     # LOCAL: mark N -> click at the box centre
            by_n = {n: (x, y) for n, x, y, _ in self.marks}
            text = re.sub(r'mark\s+(\d)', lambda m: 'click %d %d' % by_n[int(m.group(1))] if int(m.group(1)) in by_n else '', text)
        if ctrl_ops is not None:
            ops = adapt_keys(ctrl_ops, self.brief) if self.brief else ctrl_ops
        else:
            ops = sanitize(adapt_keys(parse_program(text), self.brief), idle=PROMPT2 and self.mode == 'act' and self.frozen < 2)   # FIX: no start-key spam, no all-wait lines (PROMPT2: waits idle while the game runs)
        if self._turn_mode() and ops:
            ops = [dict(ops[0], n=1) if ops[0]['op'] == 'tap' else ops[0]]                    # one move per reply in a turn-based game
        if not ops and self.mode.startswith('ctrl') and PILOT:
            ops = [{'op': 'wait', 'ms': 200}]                # the program chose to do nothing this tick
        if not ops:                          # empty / unparseable reply: keep playing instead of skip
            if NOCPU:                        # LLM only: an empty reply plays nothing new (the running program goes on)
                ops, self.mode = [{'op': 'continue'}], self.mode + '+empty'
            elif self.last_good and self.frozen < 2:
                ops, self.mode = copy.deepcopy(self.last_good), self.mode + '+repeat'
            else:
                ops, self.mode = parse_program(self._unstick_text()), self.mode + '+probe'
        comp = Compiler(W, H, self.table, self.pointer, self.crop)
        action = comp.compile(ops, self.use_sequence)
        self.pointer = (comp.px, comp.py)
        self.last_tool = action.tool
        cmd = fmt_program(ops) or 'skip'
        if BINDS.items and self.mode.startswith('act'):                       # the log shows the actions as the actor named them
            said = _pick_line(text or '').strip()
            if said and any((re.split(r'[\s,()=]+', p.strip()) or [''])[0].lower() in BINDS.items for p in re.split(r'[;|]', said)):
                cmd = said[:140]
        self.last_action = f'[{self.mode}] {cmd}'
        self.last_prog_s = _prog_seconds(ops)
        see = re.search(r'SEE:\s*(.*)', text or '') if self.mode.startswith('act') else None
        self.last_dirs = tuple(sorted({CTRL_DIRS[k] for o in ops for k in ([o['key']] if o['op'] == 'tap' else o.get('keys', [])) if k in CTRL_DIRS})) if CTRL else ()
        if not (self.mode.startswith('ctrl') and cmd == self.ctrl_cmd):          # the controller acts every tick: the log only keeps changes of what it does
            self.log.append({'t': el, 'cmd': cmd, 'change': None, 'key': skey if ops else None, 'see': see.group(1)[:140] if see else '', 'mode': self.mode,
                             'ops': copy.deepcopy(ops) if self.mode in ('act', 'plan') else None})
        if _nt.ON and self.mode.startswith('act') and ops:
            m = re.search(r'so I should (.+)', see.group(1), re.I) if see else None
            self.nt.decision(el, cmd, re.split(r'ACT\s*:', (m.group(1) if m else (see.group(1) if see else '')))[0].strip()[:90], view)
        if self.mode.startswith('ctrl'):
            self.ctrl_cmd = cmd
        return action

    def _ctrl_tick(self, info, view, plain, el, delta):
        """Every step: track objects, take in the rules the model wrote, and ask for new ones now and then."""
        if PILOT:
            return self._pilot_tick(info, view, plain, el, delta)
        c = self.ctrl
        c.update(view, el, self.last_dirs)
        if self.frozen == 0:
            self.live_s += min(self.step_dt, 1.0)
        if delta > BIG_CHANGE and el - self.last_big > 3.0 and c.active():
            c.deaths.append(el)
            self.last_big = el
        if self.ctrl_pending is not None and self.ctrl_pending[0].done():
            fut, _ = self.ctrl_pending
            self.ctrl_pending = None
            try:
                reply = fut.result()
            except Exception as e:
                print('ctrl error:', repr(e)[:200], flush=True)
                reply = ''
            self.ctrl_reply = reply
            n, problems = c.set_rules(reply, el)
            print(f'ctrl t={el:.0f}s: {n} rules', problems[:3] if problems else '', flush=True)
        if (self.ctrl_pending is None and MANAGER.ready() and not self._turn_mode() and self.frozen == 0 and self.live_s >= CTRL_FIRST_S and c.objs
                and (self.ctrl_t is None or el - self.ctrl_t >= CTRL_EVERY_S)):
            self.ctrl_t = el
            from lv.backend import PLANNER
            c.make_snapshot(dets=DETECTOR.detect(plain) if GDINO == 'ctrl' else None)
            self.ctrl_pending = (CTRL_WORKER.submit((PLANNER or MANAGER).generate, SYSTEM_RULES, [c.marked(plain)], self._ctrl_text(info, el), 'THINK:', CTRL_TOKENS, 'ctrl'), el)

    def _pilot_tick(self, info, view, plain, el, delta):
        """GGA_PILOT, every step: track objects, read the score now and then, take in a finished program, and ask for the next one when the running one has had its turn."""
        c = self.ctrl
        c.set_keys((self.card or {}).get('keys'))
        c.update(view, el, self.last_dirs)
        if self.frozen == 0:
            self.live_s += min(self.step_dt, 1.0)
        if delta > BIG_CHANGE and el - self.last_big > 3.0 and c.active():
            c.note_death(el)
            self.last_big = el
        realtime = bool(self.game_model.get('PACE')) and not self._turn_mode()      # the coach has judged the pace: real-time games get the pilot, turn-based ones stay on the actor
        self._pilot_score(info, plain, el, realtime)
        if self.ctrl_pending is not None and self.ctrl_pending[0].done():
            fut, _ = self.ctrl_pending
            self.ctrl_pending = None
            try:
                reply = fut.result()
            except Exception as e:
                print('pilot error:', repr(e)[:200], flush=True)
                reply = ''
            problem = c.set_program(reply, el) if reply else 'no reply from the model'
            print(f'pilot t={el:.0f}s: ' + (f'v{c.cur.n} running' if problem is None else f'unusable: {problem}'), flush=True)
        if (self.ctrl_pending is None and MANAGER.ready() and realtime and self.frozen == 0 and self.live_s >= CTRL_FIRST_S and c.objs and not c.disabled
                and (self.ctrl_t is None or el - self.ctrl_t >= PILOT_MIN_GAP_S) and (c.cur is None or c.window_done(el))):
            self.ctrl_t = el
            c.review(el)
            if c.disabled:
                print(f'pilot t={el:.0f}s: three programs earned nothing, back to the actor', flush=True)
            else:
                from lv.backend import PLANNER
                c.make_snapshot()
                self.ctrl_pending = (CTRL_WORKER.submit((PLANNER or MANAGER).generate, SYSTEM_PILOT, [c.marked(plain)], self._pilot_text(info, el), 'THINK:', PILOT_TOKENS, 'ctrl'), el)

    def _pilot_score(self, info, plain, el, realtime):
        """A small model call every few seconds reads the score number off the screen (the pilot needs it to judge its programs)."""
        f = self.score_future
        if f is not None and f[0].done():
            self.score_future = None
            try:
                reply = f[0].result()
            except Exception as e:
                print('score read error:', repr(e)[:200], flush=True)
                reply = ''
            m = re.search(r'SCORE:\s*([^\n]*)', reply or '')
            d = re.search(r'\d[\d,]*', m.group(1)) if m else None
            self.ctrl.note_score(f[1], int(d.group().replace(',', '')) if d else None)
        if self.score_future is None and realtime and MANAGER.ready() and self.frozen == 0 and self.live_s >= CTRL_FIRST_S and el - self.score_t >= PILOT_SCORE_EVERY_S:
            self.score_t = el
            small = plain.copy()
            small.thumbnail((768, 768))
            sentences = [x for x in re.split(r'(?<=[.!?])\s+', str(info.get('description', ''))) if re.search(r'\bscor|\bpoints?\b', x, re.I)]
            metric = (self.game_model.get('METRICS') or '')[:200]
            q = 'What the brief says about the score: ' + (' '.join(sentences)[:300] or 'not stated') + (chr(10) + 'Your notes on what to read: ' + metric if metric else '') + chr(10) + 'Read the score now.'
            self.score_future = (SCORE_WORKER.submit(MANAGER.generate, SYSTEM_SCORE, [small], q, 'SCORE:', 12, 'score'), el)

    def _pilot_text(self, info, el):
        c = self.ctrl
        text = [self._brief(info)]
        gm = [f'{k}: {self.game_model[k]}' for k in ('GAME', 'CONTROLS', 'OBJECTS', 'PACE', 'METRICS') if self.game_model.get(k)]
        if gm:
            text.append('Notes from your coach (what the game is; no positions):' + chr(10) + chr(10).join(gm))
        text.append(self._time(info, el))
        text.append(c.table())
        text.append('Direction keys: ' + (', '.join(f'{d} = {k}' for d, k in c.dirs.items()) or 'none known') + '. Keys this game uses: ' + ' '.join(c.keys) + '.')
        text.append(c.report(el))
        text.append('The screenshot (next message) is NOW, with a numbered box on each object (the numbers only help you read the picture; in the code identify things by colour, size and moving). Write the THINK line, then the code block.')
        return chr(10).join(text)

    def _gd_tick(self, plain, el):
        """Actor mode: keep one detector job running on the newest frame; the result is shown to the actor with its age."""
        if self.gd_future is not None and self.gd_future.done():
            try:
                self.gd_dets = (self.gd_future_t, self.gd_future.result())
            except Exception as e:
                print('gdino error:', repr(e)[:200], flush=True)
            self.gd_future = None
        if self.gd_future is None and el - self.gd_t >= GD_EVERY_S:
            self.gd_t, self.gd_future_t = el, el
            self.gd_future = GD_WORKER.submit(DETECTOR.detect, plain.copy())

    def _gd_text(self, el):
        t, dets = self.gd_dets
        if t is None or not dets or el - t > 2.5:
            return ''
        items = [f'{lab} ({(b[0] + b[2]) / 2:.0f},{(b[1] + b[3]) / 2:.0f})' for lab, sc, b in sorted(dets, key=lambda d: -d[1]) if (b[2] - b[0]) * (b[3] - b[1]) < 0.25 * 999 * 999][:12]
        return (f'A separate picture-recognition model looked at the screenshot from {el - t:.1f} s ago and named these things (positions on the 0-999 grid; it often misses small things '
                'and mislabels, so trust the screenshot over it): ' + '; '.join(items) + '.')

    def _ctrl_text(self, info, el):
        c = self.ctrl
        text = [self._brief(info)]
        gm = [f'{k}: {self.game_model[k]}' for k in ('GAME', 'OBJECTS', 'PACE') if self.game_model.get(k)]
        if gm:
            text.append("Notes from your coach (what the game is; no positions):" + chr(10) + chr(10).join(gm))
        text.append(self._time(info, el))
        text.append(c.table())
        if c.rules:
            text.append('Your current rules:' + chr(10) + (c.text_view or c.text))
            tel = c.telemetry(el)
            if tel:
                text.append('How they did: ' + tel)
        text.append('The screenshot (next message) is NOW, with a numbered box on each object. Write the THINK line, then the KIND and RULE lines.')
        return chr(10).join(text)

    def _ahead_inputs(self, info, el, refused, skey, img):
        """([one screenshot], prompt) for the time-aware actor: the NOW screenshot and how long a reply takes to land (measured), so it acts for where things will be."""
        from lv.backend import TIMINGS
        recent = TIMINGS['see'][-5:]
        lag = (sum(recent) / len(recent) if recent else 0.6) + 0.2          # model call + wait for the next 200 ms tick
        text = self._act_prompt(info, el, refused, skey).rsplit('The screenshot (the next message) is NOW. Your commands:', 1)[0]
        text += (f'Your reply takes about {lag:.1f} s to reach the game, so what you see NOW is already {lag:.1f} s old when your inputs land: '
                 'predict where the things that move will be by then (the recent inputs and what they did are above) and act for that moment, not for the screenshot as it is.')
        return [img], text + chr(10) + 'The screenshot (the next message) is NOW. Your commands:'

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
            self.mode, self.last_tool, self.last_action, self.last_prog_s = 'ocr', action.tool, f'[ocr] {cand}', None
            self.log.append({'t': el, 'cmd': cand, 'change': None, 'key': skey})
            return action
        return None

    def _scout_action(self, obs, tools, el, skey):
        if self._turn_mode():      # turn-based: random keys only cost moves; wait for the model's reply
            self.mode, self.last_tool, self.last_action = 'wait-turn', 'skip', 'skip (turn-based, model busy)'
            return Action('skip')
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
        self.mode, self.last_tool, self.last_action, self.last_prog_s = 'scout', action.tool, cmd, None
        self.log.append({'t': el, 'cmd': cmd, 'change': None, 'key': skey})
        return action

    def _turn_mode(self):
        """True when the coach has judged (PACE line) that nothing moves until a key is pressed."""
        return TURN and self.game_model.get('PACE', '').lower().startswith('turn')

    def _pace_text(self):
        """The turn-based instruction for the actor, when the coach's PACE line says the game is turn-based."""
        out = ''
        if self._turn_mode():
            out += (chr(10) if out else '') + 'TURN-BASED (judged by your coach from the screen): nothing moves until you press a key, so give exactly ONE command per reply, no ";" and no repeated taps (example: tap ArrowRight), then look at what it did before the next one.'
        return out

    def _with_motion(self, prompt):
        """GGA_MOTION: the picture is a blend, so say so, right before the line that asks for the reply (the NOW wording is changed to match)."""
        if not (MOTION and self.motion_on):
            tail = 'The screenshot (the next message) is NOW. Your commands:'
            if LAG_TEXT and tail in prompt and not self._turn_mode():
                from lv.backend import TIMINGS
                recent = TIMINGS['see'][-5:]
                lag = (sum(recent) / len(recent) if recent else 1.0) + 0.2          # model call + wait for the next 200 ms tick
                prompt = prompt.rsplit(tail, 1)[0] + (f'The screenshot (the next message) was taken when you were asked. Your reply takes about {lag:.1f} s to reach the game (measured), '
                                                      'so the screenshot is already that old when your inputs land: things that move will be further along, aim where they will be. Your commands:')
            return prompt
        for tail in ('The screenshot (the next message) is NOW. Your commands:', 'Reply with SEE and ACT.'):
            if tail in prompt:
                head = prompt.rsplit(tail, 1)[0]
                return head + MOTION_HELP + chr(10) + tail.replace('The screenshot (the next message) is NOW.', 'The screenshot (the next message) is the NOW / 0.6 s ago blend described above.')
        return prompt + chr(10) + MOTION_HELP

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

    def _actor_brief(self, info):
        """The actor's game description: the raw brief until the coach has written GAME and CONTROLS, then the title, the brief's scoring sentences and the coach's model (in _coach_text)."""
        gm = self.game_model
        if not (COACH and COACH_BRIEF and gm.get('GAME') and gm.get('CONTROLS')):
            return self._brief(info)
        score = [x for x in re.split(r'(?<=[.!?])\s+', str(info.get('description', ''))) if re.search(r'\bscor|\bpoints?\b', x, re.I)]
        if not score:
            return self._brief(info)
        parts = [f"Title: {info['title']}"] if info.get('title') else []
        parts.append('Scoring (from the brief): ' + ' '.join(score))
        return '\n'.join(parts)

    def _actor_system(self):
        """The actor's system prompt and grammar for this game right now: mouse commands only when the card says the mouse is used (or the screen is stuck), taps only when turn-based."""
        if not (CMDSET and SEE):
            return SYSTEM_ACT_SEE if SEE else SYSTEM_ACT
        card = self.card or {}
        mouse = True if not card else bool(card.get('mouse')) or self.frozen >= 3
        turn = self._turn_mode()
        keys = card.get('keys')
        eff = self._actor_effort(turn)
        restrict(keys, mouse, turn, eff)
        return actor_system(mouse, turn, keys, eff)

    def _actor_effort(self, turn):
        """low / med / high for the actor's SEE line. auto: turn-based = high (nothing moves while it thinks); real-time = med, low while its replies
        take over 2 s (the coach is running or the picture is heavy) until they are back under 1.5 s."""
        fixed = EFFORT_BY_GAME.get(getattr(self, 'game_id', None) or '')
        if fixed in ('low', 'med', 'high'):
            return fixed
        if EFFORT in ('low', 'med', 'high'):
            return EFFORT
        from lv.backend import TIMINGS
        lat = TIMINGS['see'][-4:]
        avg = sum(lat) / len(lat) if lat else 0.0
        prev = getattr(self, 'effort', 'med')
        if turn:
            eff = 'high'
        elif avg > 2.0 or (prev == 'low' and avg > 1.5):
            eff = 'low'
        else:
            eff = 'med'
        if eff != prev:
            print(f'actor effort {prev} -> {eff} (last replies {avg:.1f} s, turn-based {turn})', flush=True)
        self.effort = eff
        return eff

    def _reward_text(self, el):
        """How the score the coach read moved between its last readings, next to what the actor itself decided in that time (its own 'so I should ...' phrases)."""
        if not (COACH and REWARD):
            return ''
        pts = []
        for t, sc in self.scores:
            m = re.search(r'\d[\d,]*', sc)
            if m:
                pts.append((t, int(m.group().replace(',', ''))))
        rows = []
        for (t0, v0), (t1, v1) in list(zip(pts, pts[1:]))[-2:]:
            seen = {}
            for e in self._own_log():
                if t0 < e['t'] <= t1 and e.get('see'):
                    m = re.search(r'so I should (.+)', e['see'], re.I)
                    ph = re.sub(r'\s*\(\d+,\s*\d+\)', '', m.group(1)).strip(' .')[:70] if m else ''
                    if ph:
                        seen.setdefault(re.sub(r'\d+', '', ph.lower()), [ph, 0])[1] += 1
            if seen:
                top = sorted(seen.values(), key=lambda x: -x[1])[:3]
                rows.append(f'  t={t0:.0f}s {v0} -> t={t1:.0f}s {v1} ({v1 - v0:+d}): you decided to ' + '; '.join(f'{ph} (x{n})' if n > 1 else ph for ph, n in top))
        if not rows:
            return ''
        return 'Score readings (from your coach) and what you decided to do in between (the score can also change because of earlier moves):' + chr(10) + chr(10).join(rows)

    def _own_log(self):
        """Inputs the model chose (grid units). The CPU scout fill-ins and scripted OCR actions have no mode: they say nothing about what the model's own commands did."""
        return [e for e in self.log if 'mode' in e]

    def _log_text(self, n):
        rows = []
        for e in self._own_log()[-n:]:
            rows.append(f"  t={e['t']:.0f}s: {e['cmd'][:90]} -> {_result(e)}")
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
        nothing = []                                  # inputs since the last visible change that changed nothing
        for e in reversed(self._own_log()):
            if e.get('result') is None:
                continue
            if e['result'] != 'no visible change':
                break
            if e['cmd'] not in nothing and not e['mode'].endswith('empty'):
                nothing.append(e['cmd'])
        if nothing and self._own_log() and self._own_log()[-1].get('result') == 'no visible change':
            w.append('Since the last visible change these inputs changed nothing: ' + ' | '.join(c[:50] for c in nothing[:4])
                     + '. Do not repeat them; try another input.')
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
        text = [self._actor_brief(info)]                     # least changing first: the server reuses the cached start of the prompt, only the tail and the image are new each call
        if COACH and (self.strategy or self.journal or self.game_model):
            text.append(self._coach_text(el, 4))
        elif self.notes:
            text.append(f'NOTES from your coach, written {el - self.notes_t:.0f} s ago from an older screenshot (the game moves on: if they disagree with the NOW screenshot, trust the screenshot):\n' + self.notes)
        if MEMORY:
            text.append(MEMORY)
        text.append(self._time(info, el))
        text.append('Recent inputs (oldest first):\n' + self._log_text(4))
        if self.extra_lines:
            text.append('More rules from your coach about how to play this game:' + chr(10) + chr(10).join('  - ' + l for l in self.extra_lines))
        w = self._warnings(refused, skey)
        if w:
            text.append('WARNING: ' + w)
        mt = self._marks_text()
        if mt:
            text.append(mt)
        ot = self._ocr_text()
        if ot:
            text.append(ot)
        gt = self._gd_text(el) if GDINO == 'actor' else ''
        if gt:
            text.append(gt)
        rt = self._reward_text(el)
        if rt:
            text.append(rt)
        if COACH and self.next_try:
            text.append(f"Your coach's idea to try next (written {el - self.notes_t:.0f} s ago): {self.next_try}")
        pt = self._pace_text()
        if pt:
            text.append(pt)
        text.append('The screenshot (the next message) is NOW. Your commands:')
        return '\n'.join(text)

    def _act2_prompt(self, info, el, refused, skey):
        from lv.backend import TIMINGS
        recent = TIMINGS['see'][-5:]
        lag = (sum(recent) / len(recent) if recent else 1.0) + 0.2          # model call + wait for the next 200 ms tick
        measured = ([self.move_fact] if self.move_fact else []) + [e for _, e in self.journal[-3:]]
        rows = []
        for e in self._own_log()[-3:]:
            rows.append(f"  {el - e['t']:.1f} s ago: {e['cmd'][:80]} -> {_result(e)}")
        card = self.card['lines'] if self.card and self.card.get('lines') else ''
        return act2_text(info, self.brief or read_brief(info), lag, measured, self.strategy or self.notes, el - self.notes_t,
                         chr(10).join(rows), self._warnings(refused, skey), card)

    def _review_inputs(self, info, el):
        """(images, text) for the review coach: contact sheet of the last ~30 s + NOW, and the timeline of the actor's inputs and notes."""
        rows = []
        for e in list(self.log)[-30:]:
            rows.append(f"  -{el - e['t']:4.1f}s [{e.get('mode', '')}] saw: {e.get('see') or '-'} | pressed: {e['cmd'][:70]} | result: {_result(e)}")
        text = [self._brief(info), self._time(info, el)]
        if self.win:
            text.append('Rules as you knew them: ' + self.win)
        if self.journal:
            text.append('JOURNAL (confirmed facts, oldest first):' + chr(10) + chr(10).join(f'  t={t:.0f}s: {e}' for t, e in self.journal[-12:]))
        if self.test:
            text.append('Your last TEST: ' + self.test)
        if self.strategy:
            text.append(f'Your last STRATEGY ({el - self.notes_t:.0f} s ago): ' + self.strategy)
        if self.scores:
            text.append('Score readings so far: ' + ', '.join(f'{t:.0f}s: {s}' for t, s in self.scores))
        text.append('TIMELINE of the player (oldest first; saw = its own note, may be wrong):' + chr(10) + (chr(10).join(rows) or '  (none yet)'))
        text.append(f'Images: the CONTACT SHEET of the last {min(20, len(self.hist))} frames (1.5 s apart, labelled with their age), then the NOW screenshot.')
        now = self.frames[-1][1]
        return [contact_sheet(self.hist, el), now], chr(10).join(text)

    def _request_plan(self, info, el, refused):
        from lv.backend import PLANNER
        self.card_fp = self._fingerprint()
        if REVIEW and len(self.hist) >= 3:
            imgs, text = self._review_inputs(info, el)
            return PLAN_WORKER.submit((PLANNER or MANAGER).generate, SYSTEM_REVIEW, imgs, text, 'SCREEN:', T('PLAN_MAX_TOKENS'), 'plan')
        imgs = self._plan_images(el)
        text = [self._brief(info)]
        if COACH:
            if self.strategy or self.journal or self.game_model:
                text.append(self._coach_text(el, 12))
        elif self.notes:
            text.append(f'Your previous notes (written {el - self.notes_t:.0f} s ago):\n' + self.notes)
        if COACH and COACH_STATE and (self.card_hist or self.score_all or self.input_stats):
            text.append(self._state_text(el))
        strips = []
        if COACH and _nt.ON:                           # the harness's notes: decision log, strategy versions, ideas, and before -> after pictures of chosen decisions
            text += self._notes_blocks(el)
            strips = self.nt.pick_strips(self.score_all, el)
            if strips:
                text.append(self.nt.strips_text(strips, self.score_all))
        if COACH and COACH_HISTORY and self.coach_replies:
            text.append('YOUR LAST REPLIES (word for word, oldest first; build on them, correct what the screenshots contradict, do not just copy them):' + chr(10)
                        + chr(10).join(f'--- written at game time {t:.0f} s ---' + chr(10) + r[:1500] for t, r in self.coach_replies))
        if MEMORY:
            text.append(MEMORY)
        if self.scores:
            text.append('Score readings so far: ' + ', '.join(f'{t:.0f}s: {s}' for t, s in self.scores))
        text.append(self._time(info, el))
        pt = self._pace_text()
        if pt:
            text.append(pt)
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
        extra = self._diff_images(el) if (COACH and COACH_DIFF) else []
        for note, _ in extra:
            text.append(note)
        from lv.backend import PLANNER
        applied = set()
        self.coach_applied = applied
        stream = (lambda t, el=el, applied=applied: self._coach_partial(t, el, applied)) if COACH else None      # coach lines are used as they are finished
        return PLAN_WORKER.submit((PLANNER or MANAGER).generate, SYSTEM_COACH if COACH else SYSTEM_PLAN, [im for _, im in imgs] + [im for _, im in extra] + [self.nt.strip_image(r, self.score_all) for r in strips], '\n'.join(text), 'GAME:' if COACH else 'SCREEN:',
                                  T('PLAN_MAX_TOKENS'), 'plan', on_partial=stream)

    def _fingerprint(self):
        """What counts as 'new' in a coach card: the lessons, the strategy and the next idea (not the game model, which the coach rewrites a little every time)."""
        return (tuple(e for _, e in self.journal), self.strategy, self.next_try)

    def _notes_blocks(self, el):
        nt = self.nt
        return [t for t in (nt.pace_text(), nt.log_text(self.score_all, el), nt.strategy_text(self.score_all, el), nt.ideas_text(), nt.stale_text()) if t]

    def _card_finished(self, el, reply):
        """A coach card is in: update the pace class; with GGA_NOTES count whether it added anything, switch the coach off when it is done (GGA_COACH_AUTOOFF) and on again when it learns something."""
        if not (reply and reply.strip()):
            return
        nt = self.nt
        if self.game_model.get('PACE'):
            nt.set_pace(self.game_model['PACE'], el)
        if not _nt.ON:
            return
        new = self._fingerprint() != self.card_fp
        nt.card_done(new)
        if nt.off and new:
            nt.off = False
            nt.off_log.append((round(el, 1), 'on', 'the card added something new'))
            print(f'coach on again at {el:.0f}s (new lesson / strategy / idea)', flush=True)
        elif not nt.off and nt.autooff_wanted(self.game_model, self.strategy):
            nt.off = True
            nt.off_log.append((round(el, 1), 'off', f'{nt.stale} cards in a row added nothing new, pace {nt.pace}'))
            print(f'coach off at {el:.0f}s ({nt.stale} cards added nothing new, pace {nt.pace}); it wakes on a scene change or after {_nt.HEARTBEAT_S:.0f} s', flush=True)
        self._maybe_review(el)

    def _self_check(self, text, info, el, image, skey):
        """GGA_SELFCHECK (slow and turn-based games only): one more look at the actor's command before it is played. Replaced only by a command that parses."""
        line = _pick_line(text or '').strip()
        if not line:
            return text
        tried = sorted(self.noop.get(skey, ()))[:6]
        ask = [self._actor_brief(info)]
        if self.strategy:
            ask.append('STRATEGY from your coach: ' + self.strategy)
        if self.next_try:
            ask.append('Idea to try next: ' + self.next_try)
        ask.append('Recent inputs (oldest first):' + chr(10) + self._log_text(6))
        if tried:
            ask.append('Inputs that changed nothing on this screen: ' + '; '.join(tried))
        ask.append('The screenshot (next message) is NOW. The player is about to play: ' + line)
        reply = MANAGER.generate(SYSTEM_CHECK, [image], chr(10).join(ask), 'CHECK:', 48, 'check') or ''
        m = re.search(r'FIX\s*:\s*([^\n]+)', reply)
        verdict = 'fix' if m else 'ok'
        if m:
            fix = m.group(1).strip().strip('`')
            if sanitize(parse_program(fix)):
                self.nt.checks.append((round(el, 1), line[:60], 'FIX ' + fix[:60]))
                return re.sub(r'ACT\s*:[^\n]*', lambda _m: 'ACT: ' + fix, text, count=1) if re.search(r'ACT\s*:', text) else text.rstrip() + chr(10) + 'ACT: ' + fix
            verdict = 'fix (unusable)'
        self.nt.checks.append((round(el, 1), line[:60], verdict))
        return text

    def _maybe_review(self, el):
        """GGA_PROMPT_REVIEW: once, after the first full card, the coach reads the actor's prompt and says what to add or what is wrong. `log` only saves it, `apply` adds the ADD lines to the actor prompt."""
        nt = self.nt
        if _nt.PROMPT_REVIEW == '0' or nt.review_done:
            return
        f = self.review_future
        if f is None:
            if self.game_model.get('GAME') and self.game_model.get('CONTROLS') and self.last_actor_text:
                from lv.backend import PLANNER
                text = ('GAME MODEL you built:' + chr(10) + chr(10).join(f'  {k}: {v}' for k, v in self.game_model.items()) + chr(10) + chr(10)
                        + "THE PLAYER'S SYSTEM PROMPT:" + chr(10) + self._actor_system() + chr(10) + chr(10)
                        + "THE PLAYER'S USER TEXT in one call (it changes every call):" + chr(10) + self.last_actor_text)
                self.review_future = PLAN_WORKER.submit((PLANNER or MANAGER).generate, SYSTEM_PROMPT_REVIEW, [self.frames[-1][1]], text, '', 220, 'review')
            return
        if not f.done():
            return
        nt.review_done = True
        try:
            reply = f.result() or ''
        except Exception as e:
            print('prompt review error:', repr(e)[:160], flush=True)
            return
        for kind, line in re.findall(r'(?m)^\s*(ADD|REMOVE)\s*:\s*(.+)', reply)[:3]:
            nt.prompt_fixes.append((round(el, 1), kind, line.strip()[:200]))
            if kind == 'ADD' and _nt.PROMPT_REVIEW == 'apply':
                self.extra_lines.append(line.strip()[:200])
        print(f'prompt review at {el:.0f}s: {len(nt.prompt_fixes)} suggestions ({_nt.PROMPT_REVIEW})', flush=True)

    def _coach_partial(self, text, el, applied):
        """Called from the coach thread whenever a line of its reply is finished: apply the finished fields now (the last line may still be growing)."""
        done = text.rsplit(chr(10), 1)[0]
        if done.strip():
            self._read_plan(done, el, applied)

    def _read_plan(self, out, el, applied=None):
        fields = {}
        for line in out.splitlines():
            m = re.match(r'\s*(SCREEN|SCORE|LEARNED|PLAN|ACT)\s*:\s*(.*)', line)
            if m:
                fields[m.group(1)] = m.group(2).strip()
        if COACH:
            for m in re.finditer(r'(?m)^\s*(EFFECT|GAME|CONTROLS|OBJECTS|PACE|METRICS|WORKS|FAILS|MOVE|NEXT|STRATEGY|WIN|TEST)\s*:\s*(.*)', out):
                fields[m.group(1)] = m.group(2).strip()
            if applied is not None:                          # streamed: fields already used from the finished lines are not applied twice
                for k in list(fields):
                    if k in applied:
                        del fields[k]
                applied.update(fields)
            for m in (re.finditer(r'(?m)^\s*BIND\s*:\s*(.*)', out) if BINDS_ON else ()):                 # shortcuts: one line each, repeats change nothing
                BINDS.add(m.group(1).strip(), parse_program_plain, _VERBS)
            if fields.get('WIN'):
                self.win = fields['WIN'][:400]
            if fields.get('TEST'):
                self.test = fields['TEST'][:300]
            for k in ('GAME', 'CONTROLS', 'OBJECTS', 'PACE', 'METRICS'):          # the stable game model: only replaced when the coach writes something new
                v = fields.get(k, '')
                if v and v.lower().strip('. ') not in ('unchanged', 'none', '?', 'n/a') and not (v.lower().startswith('unknown') and self.game_model.get(k)):
                    self.game_model[k] = v[:450 if k == 'OBJECTS' else 300]
            if fields.get('PACE') and self.game_model.get('PACE'):
                self.nt.set_pace(self.game_model['PACE'], el)
            for k in ('WORKS', 'FAILS'):                    # new confirmed facts go to the journal, repeats are dropped
                v = fields.get(k, '')
                if v and v.lower().strip('. ') not in ('none', '?', 'n/a', 'unchanged') and not _repeat_of(v, [e for _, e in self.journal[-6:]]):
                    self.journal.append((el, f'{k}: {v[:240]}'))
                    del self.journal[:-JOURNAL_MAX]
            mv = fields.get('MOVE', '')
            if mv and mv.strip('. ') not in ('?', 'none', 'n/a') and re.search(r'\d', mv):
                self.move_fact = mv[:160]
            eff, strat, nxt = fields.get('EFFECT', ''), fields.get('STRATEGY', ''), fields.get('NEXT', '')
            if eff and eff.lower().strip('. ') not in ('none', '?', 'n/a') and not _repeat_of(eff, [e for _, e in self.journal[-5:]]):
                self.journal.append((el, eff[:260]))
                del self.journal[:-JOURNAL_MAX]
            if strat and strat.lower().strip('. ') not in ('unchanged', 'none', '?', 'n/a'):
                self.strategy, self.notes_t = strat[:600], el
                self.nt.note_strategy(el, self.strategy)
                if PROMPT2 and nxt and nxt.lower().strip('. ') not in ('none', '?', 'n/a'):
                    self.strategy = (self.strategy + ' NEXT TRY: ' + nxt)[:700]
            if nxt and nxt.lower().strip('. ') not in ('none', '?', 'n/a'):
                self.next_try = nxt[:240]
                self.nt.note_idea(el, self.next_try)
            notes = []
        else:
            notes = [f'{k}: {fields[k][:220]}' for k in ('SCREEN', 'LEARNED', 'PLAN') if fields.get(k)]
        if notes:
            self.notes = '\n'.join(notes)
            self.notes_t = el
        sc = fields.get('SCORE', '').strip()
        if sc and sc != '?':
            self.scores.append((el, sc[:24]))
            self.score_all.append((el, sc[:24]))
        if COACH and not COACH_ACT:
            return None                              # the plan never plays a move: it only feeds the journal and strategy
        return 'ACT: ' + fields.get('ACT', '')

    def _coach_text(self, el, n):
        rows = ['JOURNAL: lessons learned so far about what your inputs cause (oldest first):'] + [f'  - {e}' for t, e in self.journal[-n:]] if self.journal else []
        if self.win:
            rows.insert(0, 'RULES (from your coach): ' + self.win)
        if self.game_model:
            rows.insert(0, 'GAME MODEL (from your coach):' + chr(10) + chr(10).join(f'  {k}: {v}' for k, v in self.game_model.items()))
        if self.strategy:
            rows.append(f'YOUR STRATEGY (rules from your coach, written at game time {self.notes_t:.0f} s; follow them, but what is on the NOW screenshot, its positions and numbers, beats anything written here):' + chr(10) + self.strategy)
        return chr(10).join(rows)

    def _state_text(self, el):
        """The whole game so far, kept by the code (no time window): every score reading, restarts, what each kind of input did, digests of all earlier cards, the last thinking."""
        nl = chr(10)
        out = ['WHOLE GAME SO FAR (kept by the code from the start of this game, nothing is cut by age; use it to see what changed over the game and what you already tried):']
        if self.score_all:
            pts = self.score_all if len(self.score_all) <= 30 else self.score_all[:5] + self.score_all[-25:]
            out.append('Score readings: ' + ', '.join(f'{t:.0f}s: {s}' for t, s in pts))
            nums = []
            for t, s in self.score_all:
                d = re.sub('[^0-9.]', '', s)
                nums.append((t, float(d)) if d.replace('.', '', 1).isdigit() else None)
            falls = [f'{b[0]:.0f}s ({a[1]:g} -> {b[1]:g})' for a, b in zip(nums, nums[1:]) if a and b and a[1] >= 10 and b[1] < 0.5 * a[1]]
            if falls:
                out.append('The score fell (a restart or a lost life) at: ' + ', '.join(falls[-8:]))
        if self.input_stats:
            rows = sorted(self.input_stats.items(), key=lambda kv: -kv[1][0])[:10]
            out.append('What each kind of input did over the whole game (N = a number; times used, share of them after which the picture changed):' + nl
                       + nl.join(f'  {k}: {n} times, {100 * m // max(1, n)}% changed' for k, (n, m) in rows))
        hist = self.card_hist if len(self.card_hist) <= 12 else self.card_hist[:2] + self.card_hist[-10:]
        if hist:
            lines = []
            for t, th, rep in hist[:-1]:
                bits = []
                for key in ('STRATEGY', 'WORKS', 'FAILS'):
                    m = re.search(r'(?m)^' + key + r': *(.*)', rep)
                    if m and m.group(1).strip().lower().strip('. ') not in ('none', 'none yet', 'unchanged', '?'):
                        bits.append(f'{key}: {m.group(1).strip()[:150]}')
                if th:
                    bits.append('thinking: ' + th.replace(nl, ' ')[:160])
                lines.append(f'  t={t:.0f}s ' + ' | '.join(bits or ['(nothing new)']))
            if lines:
                out.append('Your earlier cards, one line each:' + nl + nl.join(lines))
            t, th, rep = hist[-1]
            if th:
                out.append(f'YOUR LAST THINKING (before the card written at {t:.0f}s; continue from it, do not start over):' + nl + th[:2500])
        return nl.join(out)

    def _diff_images(self, el):
        """[(note, image)] added after the NOW screenshot: the change image (red = pixels that changed between ~2 s ago and now, the rest dimmed) and
        the frame from just before the last big scene change (the scene that ended: game over, level change)."""
        out = []
        frames = list(self.frames)
        if len(frames) >= 2:
            now = frames[-1]
            older = [f for f in frames[:-1] if f[0] <= el - 2.0 + 0.3]
            old = older[-1] if older else frames[0]
            try:
                a = np.asarray(now[1].convert('RGB'), dtype=np.int16)
                b = np.asarray(old[1].convert('RGB').resize(now[1].size), dtype=np.int16)
                mask = np.abs(a - b).max(axis=2) > 40
                img = (a * 0.35).astype(np.uint8)
                img[mask] = (255, 40, 40)
                out.append((f'EXTRA IMAGE after NOW, the CHANGE IMAGE: red = pixels that changed between the screenshot {el - old[0]:.1f} s ago and NOW, everything else dimmed; {100.0 * mask.mean():.1f}% of the picture changed. Use it to see what moved and what your inputs caused.', Image.fromarray(img)))
            except Exception as e:
                print('change image error:', repr(e)[:120])
        if self.scene_before is not None and 0 < el - self.scene_t < 90:
            out.append((f'EXTRA IMAGE after NOW, SCENE BEFORE (the last image if both are given): the screen as it was just before the last big change, {el - self.scene_before[0]:.0f} s ago (a scene that ended: game over, level change or menu). Compare it with NOW.', self.scene_before[1]))
        return out

    def _plan_images(self, el):
        frames = list(self.frames)
        now = frames[-1]
        chosen = []
        for age in (8.0, 3.0):
            older = [f for f in frames[:-1] if f[0] <= el - age + 0.6]
            if older and all(older[-1][0] != c[0] for c in chosen):
                chosen.append(older[-1])
        return chosen + [now]