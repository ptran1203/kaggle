"""The actor: the fast model that looks at one screenshot and writes `SEE: ... ACT: command`.

Owns its prompts (the command language, the SEE forms per effort level, the system text cut down per game), the per-call user text
(`_act_prompt`) and the optional self-check. What it reads from the coach is built by `CoachMixin._coach_for_actor` (lv/coach.py).
`ActorMixin` is mixed into `Agent` (lv/core.py); it only uses state the Agent sets up."""
import os
import re
import time

from lv import nav, see_forms
from lv import backend as _backend
from lv.backend import MANAGER, SEE_FORM, WHY, restrict
from lv.common import COACH, T, _result
from lv.hack_prompts import hack_block          # HACK experiment only, see lv/hack_prompts.py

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
  hover X Y [MS]          put the pointer there without clicking (hover, or aim), then wait MS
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
Reading the grid: the magenta grid is drawn on the screenshot so you can aim and click exactly; it is not part of the game. Numbers on the top edge are x values and numbers on the left edge are y values, one line every 100 units. To get a point: find the two lines on each side of the target, estimate how far it sits between them (a quarter, half, three quarters) and interpolate. Example: a target halfway between the x lines 300 and 400 and a quarter of the way down from the y line 500 to 600 is x=350 y=525. Check x and y separately before you click, hover or drag, and aim at the CENTRE of the target. A moving target will have moved by the time your input lands.'''
if not GRID_OVERLAY:
    COMMANDS = COMMANDS.replace('; the faint magenta lines and labels mark every 100 units', '')
if GRID_MODE == '3':
    COMMANDS = COMMANDS.replace('over the screenshot: x 0=left..999=right, y 0=top..999=bottom; the faint magenta lines and labels mark every 100 units',
                                'over the game picture, which sits inside a black margin that only holds the numbers: x 0=left edge of the picture..999=right edge, y 0=top edge..999=bottom edge; thin grid lines mark every 100 units')
    GRID_HELP = GRID_HELP.replace('Numbers on the top edge are x values and numbers on the left edge are y values, one line every 100 units', 'Numbers in the black margin on the top and bottom are x values and numbers in the margin on the left and right are y values, a numbered line every 100 units')
    GRID_HELP = GRID_HELP.replace('the magenta grid is drawn on the screenshot', 'the grid is drawn on the game picture')
GRID_STYLE = os.environ.get('GGA_GRID_STYLE', 'none') if GRID_MODE == '3' else 'line'    # none (default: only the numbers in the black margin, the picture is clear) | line | dash (dashed lines) | cross (a small + at every crossing, no lines)
GRID_FINE = GRID_MODE == '3' and GRID_STYLE != 'none' and os.environ.get('GGA_GRID_STEP', '100') == '50'      # GGA_GRID_STEP=50 (with GGA_GRID=3 and lines): a fainter line every 50 units between the numbered ones
if GRID_FINE:
    COMMANDS = COMMANDS.replace('thin grid lines mark every 100 units', 'thin grid lines mark every 50 units and the numbered ones every 100')
    GRID_HELP = GRID_HELP.replace('a numbered line every 100 units', 'a numbered line every 100 units and a fainter line halfway between (every 50)')
if GRID_STYLE == 'none':           # the picture itself is clear: only the numbers in the margin, the prompt must not talk about lines
    COMMANDS = COMMANDS.replace('thin grid lines mark every 100 units', 'the numbers in the margin name every 100 units')
    GRID_BULLET = '- The numbers in the black margin are a coordinate aid, not part of the game.'
    GRID_IGNORE = ' Ignore the margin numbers, they are not part of the game.'
    GRID_HELP = ('\nReading the numbers: the numbers in the black margin (top and bottom for x, left and right for y) name every 100 units of the game picture; they are not part of the game. '
                 'To get a point: look across from the target to the margin on both axes, estimate where it sits between two numbers (a quarter, half, three quarters) and interpolate. '
                 'Example: a target halfway between the x numbers 300 and 400 and a quarter of the way down from the y number 500 to 600 is x=350 y=525. '
                 'Check x and y separately before you click, hover or drag, and aim at the CENTRE of the target. A moving target will have moved by the time your input lands.')
if GRID_STYLE == 'dash':
    COMMANDS = COMMANDS.replace('thin grid lines mark', 'thin dashed grid lines mark')
if GRID_STYLE == 'cross':          # no lines, only + marks: the prompt must not talk about lines
    _step = 50 if GRID_FINE else 100
    _marks = f'small + marks every {_step} units across and down show positions, and the numbers in the margin name every 100'
    COMMANDS = COMMANDS.replace('thin grid lines mark every 50 units and the numbered ones every 100', _marks).replace('thin grid lines mark every 100 units', _marks)
    GRID_BULLET, GRID_IGNORE = GRID_BULLET.replace('grid lines', '+ marks'), GRID_IGNORE.replace('grid lines', '+ marks')
    GRID_HELP = (f'\nReading the grid: small + marks are drawn on the game picture so you can aim and click exactly; they are not part of the game. They sit every {_step} units across and down; '
                 'the numbers in the black margin (top and bottom for x, left and right for y) name every 100 units. To get a point: find the + marks around the target, estimate how far it sits between them '
                 '(a quarter, half, three quarters) and interpolate. Example: a target halfway between the + columns of x=300 and x=400 and a quarter of the way down from the + row of y=500 to y=600 is x=350 y=525. '
                 'Check x and y separately before you click, hover or drag, and aim at the CENTRE of the target. A moving target will have moved by the time your input lands.')
if GRID_MODE == '2':
    COMMANDS = COMMANDS.replace('the faint magenta lines and labels mark every 100 units', 'thin grid lines mark every 50 units and the numbered ones every 100')
    GRID_HELP = (GRID_HELP.replace('the magenta grid is drawn', 'the grid is drawn')
                 .replace('one line every 100 units', 'a numbered line every 100 units and a fainter line halfway between (every 50); the numbers repeat on all four edges'))
if GRID_OVERLAY and os.environ.get('GGA_GRID_HELP', '1') == '1':      # 0 = the older prompt without the how-to-read-the-grid paragraph (A/B)
    COMMANDS += GRID_HELP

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
_SEE_PLAIN = ('Reply with exactly two lines. SEE: at most 20 words, in this order: the ONE thing you go for and where it is (top, bottom, left, right, top-left ...; for what you will aim at, also its position as two numbers from the grid); '
            'the ONE thing in your way or that hurts you, and where; then "so <your move>, because <what it changes>". Name only these two things, never a list of what is on screen. '
            'Use top, bottom, left and right, never north, south, east or west. If an earlier input in your recent inputs changed nothing, or the same input was tried two or more times with little change, say so and choose a different kind of input. '
            'ACT: ONE line of commands that does exactly what you said.')       # the plain SEE instruction (the medium effort level)
_SEE_MED = see_forms.get(SEE_FORM).instruction if SEE_FORM else _SEE_PLAIN                 # the SEE instruction in use (the medium effort level); GGA_SEE_FORM=<name> picks a form from lv/see_forms.py
_WHY_TEXT = ('Reply with ONE line in the form "ACT: <reason> => <command>". The reason comes first, at most 20 words, no numbering: the thing you go for or avoid, '
             'where it is (top, bottom, left, right; for what you click or aim at, also its position as two numbers read from the grid), and what the command will change. Then " => " and ONE command that does what the reason says. '
             'Add a second reason and command only for a fixed sequence that runs in order. Use top, bottom, left and right, never north, south, east or west. '
             'If an earlier input changed nothing, pick a different kind of input. Example of the form: ACT: the object coming from the top will hit me, so I step away to the left => hold KEY1 300')
SYSTEM_ACT_SEE = SYSTEM_ACT.replace('Reply with ONE line of commands and nothing else.', _WHY_TEXT if WHY else _SEE_MED)   # GGA_WHY=1: reasons after the commands instead of a SEE line
SLOW_FORM = os.environ.get('GGA_SLOW_FORM', '')       # slow and turn-based games: this SEE form (lv/see_forms.py) is used instead of the medium one; empty = off
_SEE_SLOW = see_forms.get(SLOW_FORM).instruction if SLOW_FORM else ''
_SEE_LOW = 'Reply with exactly two lines. SEE: at most 15 words: the main thing and where it is (top, bottom, left, right), then what to do. ACT: ONE line of commands that does exactly that.'
_SEE_HIGH = ('Reply with exactly two lines. SEE: at most 45 words in the form "<Plan: the rule of your coach that applies now, in a few words>. '
             '<What matters: the target and the one thing that blocks or hurts, each with where it is (top, bottom, left, right ...), the target also as two numbers from the grid, and what your earlier inputs did>. '
             '<Route: the moves to the target one by one, for example left, left, up>. So I should <the first move> to <get Y>" '
             'where Y is the score or metric the coach named, or the lesson the coach wants tested. Never list everything on screen: name the target and the one thing that blocks or hurts, nothing else. Use top, bottom, left and right, never north, south, east or west. '
             'If the same input was tried two or more times and the screen barely changed, it did not work: choose a different input. ACT: ONE line of commands that does exactly what you said.')
ZOOM = os.environ.get('GGA_ZOOM', '0') == '1'                   # slow and turn-based games: the actor may answer "crop X Y W H" to see that part enlarged, then answers again
PREV = os.environ.get('GGA_PREV', '0') == '1'                   # slow and turn-based games: the actor also gets the screenshot of its previous answer with that answer drawn on it (rings = clicks, key caps = keys)
LOOKS = max(1, int(os.environ.get('GGA_LOOKS', '3')))         # turn-based games: how many looks (crop / back) the actor may ask for before it must act; other slow games get one
MULTI = int(os.environ.get('GGA_MULTI', '0'))                  # slow and turn-based games: the actor also gets this many earlier screenshots (2.5 s apart, oldest first) before the current one
EFFORT = os.environ.get('GGA_ACTOR_EFFORT', 'med')    # actor effort: low | med | high | auto (turn-based and slow games high, real-time med, low while replies are slow)
EFFORT_BY_GAME = dict(p.split('=', 1) for p in os.environ.get('GGA_EFFORT_BY_GAME', '').replace(' ', '').split(',') if '=' in p)   # EXPERIMENT ONLY, never for a submission: 'off_line=low,cavebots=med' fixes the actor effort per game id (the mapping is in the config, not in the code)
LAG_TEXT = os.environ.get('GGA_LAG_TEXT', '1') == '1'     # the actor prompt says how old the screenshot is when its inputs land (measured reply time) instead of calling it NOW
CMDSET = os.environ.get('GGA_CMDSET', '1') == '1'            # the actor's system prompt and grammar list only the commands this game can use
COACH_BRIEF = os.environ.get('GGA_COACH_BRIEF', '1') == '1'  # once the coach has written GAME + CONTROLS the actor gets those (+ the brief's scoring sentences) instead of the raw brief
_SYSTEMS = {}


def actor_system(mouse, turn, keys, effort='med', zoom=False):
    """SYSTEM_ACT_SEE cut down to this game: no mouse commands and no click-aiming text for keyboard-only games, taps only when turn-based."""
    key = (bool(mouse), bool(turn), tuple(keys or ()), effort, bool(zoom), nav.on(), _backend.BACK, _backend.CROP_OK)
    if key in _SYSTEMS:
        return _SYSTEMS[key]
    head = COMMANDS.split(chr(10))[0] if mouse else 'Commands (MS = milliseconds):'
    rows = []
    if mouse:
        rows += ['  click X Y               left click', '  rclick X Y              right click',
                 '  clicks X Y N            N fast left clicks on one spot (N up to 40, about 16 per second)',
                 '  hover X Y [MS]          put the pointer there without clicking (hover, or aim), then wait MS',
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
    if zoom and _backend.BACK:
        rows.append('  back N                  look at the screenshot your N-th previous answer was given on (N 1-4, 1 = your last answer), with that answer drawn on it (ring = click or hover spot, key caps = keys), instead of acting; then answer again. Use it to check what an earlier answer did')
    if zoom and _backend.CROP_OK:
        rows.append('  crop X Y W H            look closer instead of acting: X Y = top-left corner of the part of the screenshot, W H = its size (0-999 units); you get that part enlarged and then answer again. Use it only when you cannot read or tell apart what you need')
    if nav.on() and mouse:
        rows.append('  mark N / rmark N        left / right click the object that carries number N in the screenshot (the small numbers beside things)')
        rows += ['  hmark N [MS]            hover the object numbered N, then wait MS',
                 '  cmark N COUNT           COUNT fast left clicks on the object numbered N',
                 '  dmark N M               drag from the object numbered N to the object numbered M',
                 'An object keeps its number while it stays on screen; new objects get a free number.']
    out = [head] + rows
    if keys:
        out.append('Keys this game uses: ' + ' '.join(keys) + '. KEY stands for one of them' + ('; use only these.' if not turn else '.'))
    else:
        out.append('In the commands KEY, KEY1, KEY2 stand for real key names: a single character (w a s d r 1 2 ...) or ArrowLeft ArrowRight ArrowUp ArrowDown Space Enter Escape Shift Tab Backspace. Use only keys the controls or the brief name.')
    if turn:
        out.append('Give ONE command per reply: the game does not move until you press a key, and each tap is one step.')
    else:
        ex = 'clicks 480 520 15; click 850 200' if mouse else 'tap Enter; hold KEY 300'
        out.append('One command or Chain commands with ";" only for a fixed sequence that really runs in order (a menu, a combo), e.g.' + chr(10) + '  ' + ex)
        out.append('A hold without MS at the end lasts until your next reply. The game keeps running until your reply arrives. A new input replaces the running program; continue preserves it.')
    if GRID_OVERLAY:
        if mouse:
            out.append(GRID_HELP.lstrip(chr(10)))
        else:
            out.append('The thin grid lines and the numbers in the black margin mark positions on a 0-999 grid over the game picture (x 0=left edge..999=right edge, y 0=top edge..999=bottom edge). The grid is not part of the game: use it to say where things are.')
    text = SYSTEM_ACT_SEE.replace(COMMANDS, chr(10).join(out))
    if effort != 'med' and not WHY:
        text = text.replace(_SEE_MED, _SEE_SLOW if effort == 'slow' else _SEE_LOW if effort == 'low' else _SEE_HIGH)
    if not mouse:
        text = text.replace('- Click exactly on the centre of the buttons and targets you see.' + chr(10), '')
        text = text.replace('click its button (Play, Start, Retry, Continue, OK, Next) or press the key it names', 'press the key it names')
    if turn:
        text = text.replace(' A line made of waits does nothing.', '')
    _SYSTEMS[key] = text
    return text


SYSTEM_CHECK = ('You check one command of a player in a browser game before it is played. Reply with exactly one line: OK when the command moves toward the goal of the strategy and is not an input that already changed nothing here; '
                'otherwise FIX: followed by one better command line using the same command words (tap KEY, hold KEY ms, click x y, wait ms). Never explain.')


class ActorMixin:
    """Methods of Agent that build the actor's prompts."""

    def _lag_prompt(self, prompt):
        """The screenshot is already old when the inputs land: say so, with the measured reply time, right before the line that asks for the reply."""
        tail = 'Screenshot: NOW. Your commands:'
        if LAG_TEXT and tail in prompt and not self._turn_mode():
            from lv.backend import TIMINGS
            recent = TIMINGS['see'][-5:]
            lag = (sum(recent) / len(recent) if recent else 1.0) + 0.2          # model call + wait for the next 200 ms tick
            prompt = prompt.rsplit(tail, 1)[0] + f'Screenshot: NOW, but your inputs land about {lag:.1f} s later: aim where moving things will be. Your commands:'
        return prompt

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

    def _multi_images(self, el):
        """GGA_MULTI: (earlier pictures, the sentence that names them), or ([], ''). Only in slow and turn-based games, where a few seconds back is still the same scene and the difference shows what the inputs did."""
        if not (MULTI > 0 and (self._turn_mode() or self.nt.pace == 'slow')):
            return [], ''
        frames, picked = list(self.frames)[:-1], []
        for k in range(MULTI, 0, -1):
            older = [f for f in frames if f[0] <= el - 2.5 * k + 0.6]
            if older and all(older[-1][0] != p[0] for p in picked):
                picked.append(older[-1])
        if not picked:
            return [], ''
        ages = ', '.join(f'{el - t:.0f}' for t, _ in picked)
        return [im for _, im in picked], (f'The first {len(picked)} picture(s) are earlier screenshots ({ages} s ago, oldest first); the LAST picture is NOW. '
                                          'Compare them to see what your inputs changed.')

    def _prev_image(self, el):
        """GGA_PREV: (the picture the previous answer was given on, with that answer drawn on it, the sentence that names it), or (None, ''). Only in slow and turn-based games."""
        if not (PREV and (self._turn_mode() or self.nt.pace == 'slow')):
            return None, ''
        from lv import draw_actions as _draw
        last = next((e for e in reversed(self.log) if e.get('ops') and e.get('t', el) < el - 0.3), None)
        frames = list(self.frames)[:-1]
        if not last or not frames:
            return None, ''
        t, im = min(frames, key=lambda f: abs(f[0] - last['t']))
        c = im.copy()
        c.pic_box = _draw.pic_box(im)
        _draw.draw_ops(c, last['ops'])
        return c, (f"The FIRST picture is the screenshot your previous answer was given on ({el - t:.0f} s ago) with that answer drawn on it (ring = click or hover spot, key caps at the bottom = keys pressed); "
                   'the LAST picture is NOW. Compare them to see what that answer did.')

    def _zoom_ok(self):
        """GGA_ZOOM: only in slow and turn-based games (the extra call costs seconds), never while the screen is frozen."""
        return (ZOOM or _backend.BACK) and CMDSET and SEE and self.frozen < 3 and (self._turn_mode() or self.nt.pace == 'slow')

    def _look_picture(self, req, plain, el, k):
        """One look request ("crop X Y W H" or "back N") -> (the picture, the sentence that names it). k = the number of this look, counted from 1."""
        from lv.core import IMG_SIDE, zoom_image
        n_pic = len(self._act_images) + k                  # the position of this look's picture, counted from the first picture
        if req['op'] == 'crop':
            zimg = zoom_image(plain, req['box'], self.tuned.get('side') or IMG_SIDE)
            self.zoom_box = req['box']
            self.zoom_log.append((round(el, 1), req['box']))
            x, y, bw, bh = req['box']
            return zimg, (f'Look {k}: you asked to look closer at the part from x={x} y={y}, {bw} wide and {bh} high. Picture {n_pic} is that part enlarged; its margin numbers are the same 0-999 units '
                          'as on the full screenshot, so aim with them.')
        from lv import draw_actions as _draw
        n = req['n']
        own = [e for e in self.log if 'mode' in e and e.get('ops') and e.get('t', el) < el - 0.3]
        e = own[-n] if len(own) >= n else None
        frames = list(self.dec_frames)[:-1] or list(self.frames)[:-1]          # (the newest decision frame is the one being answered now)
        if e is None or not frames:
            return None, f'Look {k}: you asked to look back {n} answers, but you have not given that many answers yet: there is nothing to show.'
        t, im = min(frames, key=lambda f: abs(f[0] - e['t']))
        c = im.copy()
        c.pic_box = _draw.pic_box(im)
        _draw.draw_ops(c, e['ops'])
        return c, (f'Look {k}: you asked to look back {n} answer(s). Picture {n_pic} is the screenshot your answer {n} back was given on ({el - t:.0f} s ago) with that answer drawn on it '
                   '(ring = click or hover spot, key caps at the bottom = keys pressed).')

    def _zoom_pass(self, text, aimg, plain, el):
        """The reply was a look request ("crop X Y W H" = that part enlarged, "back N" = the screenshot of the answer N back): show it and ask again. A turn-based game may look up to GGA_LOOKS times
        before it must act (each look is answered with one more picture and a new call); other slow games look once. The last call cannot ask for a look."""
        from lv.core import parse_program
        budget = LOOKS if self._turn_mode() else 1
        base = self.last_actor_text.rsplit('Screenshot: NOW', 1)[0]
        extra, notes = [], []
        for k in range(1, budget + 1):
            req = next((o for o in parse_program(text) if o['op'] in ('crop', 'back')), None)
            if req is None:
                return text
            pic, note = self._look_picture(req, plain, el, k)
            self.look_log.append((round(el, 1), req['op'], req.get('box') or req.get('n')))
            print(f"look {k}/{budget} at {el:.0f}s: {req['op']} {req.get('box') or req.get('n')}", flush=True)
            notes.append(note)
            if pic is not None:
                extra.append(pic)
            last = k == budget
            prompt = base + ' '.join(notes) + (' Now give your commands (you cannot look again). Your commands:' if last
                                                 else f' You may look again ({budget - k} more) or give your commands. Your commands:')
            self.last_actor_text = prompt
            text = MANAGER.generate(self._actor_system(zoom=not last), list(self._act_images) + extra, prompt, '', T('ACT_MAX_TOKENS'), 'see' if SEE else 'line')
        return text

    def _actor_system(self, zoom=None):
        """The actor's system prompt and grammar for this game right now: mouse commands only when the card says the mouse is used (or the screen is stuck), taps only when turn-based."""
        if not (CMDSET and SEE):
            return SYSTEM_ACT_SEE if SEE else SYSTEM_ACT
        card = self.card or {}
        mouse = True if not card else bool(card.get('mouse')) or self.frozen >= 3
        turn = self._turn_mode()
        keys = card.get('keys')
        eff = self._actor_effort(turn)
        zoom = self._zoom_ok() if zoom is None else zoom
        restrict(keys, mouse, turn, eff, zoom)
        return actor_system(mouse, turn, keys, eff, zoom)

    def _actor_effort(self, turn):
        """low / med / high for the actor's SEE line. The automatic choice never goes above med (a long 'high' SEE in slow and turn-based games made it overthink: kaggle_43 cavebots);
        'high' only when GGA_ACTOR_EFFORT=high or GGA_EFFORT_BY_GAME says so. auto: med, low while its replies take over 2 s until they are back under 1.5 s."""
        fixed = EFFORT_BY_GAME.get(getattr(self, 'game_id', None) or '')
        if fixed in ('low', 'med', 'high'):
            return fixed
        if self.tuned.get('effort'):                   # GGA_TUNER: the tuning agent's choice for this game
            self.effort = self.tuned['effort']
            return self.effort
        if EFFORT in ('low', 'high'):
            return EFFORT
        prev = getattr(self, 'effort', 'med')
        if turn or self.nt.pace == 'slow':             # nothing (or little) moves while it thinks, but a long SEE overthinks: stay at med
            eff = 'slow' if SLOW_FORM else 'med'
        else:
            from lv.backend import TIMINGS
            lat = TIMINGS['see'][-4:]
            avg = sum(lat) / len(lat) if lat else 0.0
            slow_replies = EFFORT == 'auto' and (avg > 2.0 or (prev == 'low' and avg > 1.5))      # 'auto' only: a short SEE while replies take over 2 s
            eff = 'low' if slow_replies else 'med'
        if eff != prev or not self._form_shown:                  # also once at the start of every game, so the log says which SEE form is in force
            from lv.backend import SEE_FORM
            form = SLOW_FORM if eff == 'slow' else (SEE_FORM or 'plain') if eff == 'med' else 'plain'
            print(f'actor effort {prev} -> {eff}, SEE form {form} (pace {self.nt.pace}, turn-based {turn})', flush=True)
            self._form_shown = True
        self.effort = eff
        return eff

    def _own_log(self):
        """Inputs the model chose (grid units). The CPU scout fill-ins and scripted OCR actions have no mode: they say nothing about what the model's own commands did."""
        return [e for e in self.log if 'mode' in e]

    def _judge_entry(self, e, before, after, info):
        """GGA_JUDGE: ask the referee, on its own thread, whether the input `e` moved the player toward its goal (BEFORE and AFTER pictures). The verdict is stored on the logged input."""
        from lv import judge
        ask = [self._actor_brief(info)]
        if self.strategy:
            ask.append('STRATEGY from the coach: ' + self.strategy)
        ask.append(f"The agent's input: {e['cmd'][:120]}")
        if e.get('see'):
            ask.append('What the agent wanted (its own words): ' + e['see'][:140])
        ask.append('Screenshot 1 is BEFORE the input, screenshot 2 is AFTER it.')
        text = chr(10).join(ask)
        judge.submit(e, lambda: MANAGER.generate(judge.SYSTEM_JUDGE, [before, after], text, 'JUDGE:', 60, 'judge'))

    def _helpers(self, view, info):
        """GGA_INSIGHTS / GGA_SCRATCHPAD: hand the rules and the notes to the background helper (lv/judge.submit_job). Called once per settled input; it only queues a call, the step never waits."""
        from lv import insights as I, judge
        own = [e for e in self._own_log() if e.get('change') is not None]
        if not own:
            return
        mem, t = self.insights, max(e['t'] for e in own)
        head = [self._actor_brief(info)] + (['STRATEGY from the coach: ' + self.strategy] if self.strategy else [])
        if I.on_rules():
            new = [e for e in own if not e.get('asked')]
            if len(new) >= I.RULES_MIN and t - mem.rules_t >= I.RULES_EVERY_S:
                lines = []
                for e in own[-10:]:
                    v = e.get('verdict')
                    lines.append(f"  {e['cmd'][:60]} -> " + (f"{'no change' if v[0] == 'none' else v[0]}: {v[1]}; " if v else '') + f"screen: {e.get('result') or 'unknown'}")
                ask_rules = chr(10).join(head + ['Rules so far:\n' + (chr(10).join('RULE: ' + r['text'] for r in mem.rules) or '  none yet'),
                                            'Latest inputs (oldest first):\n' + chr(10).join(lines), 'The screenshot is the game now.'])
                if judge.submit_job('insights', lambda: MANAGER.generate(I.SYSTEM_RULES, [view], ask_rules, 'RULE:', 220, 'judge'),
                                    lambda r: mem.update_rules(I.parse_rules(I.tagged(r, 'RULE:')))):
                    mem.rules_t = t
                    for e in new:
                        e['asked'] = True
        if I.on_notes() and t - mem.notes_t >= I.NOTES_EVERY_S:
            ask_notes = chr(10).join(head + ['Notes so far:\n' + (chr(10).join('NOTE: ' + n for n in mem.notes) or '  none yet'), 'The screenshot is the game now.'])
            if judge.submit_job('notes', lambda: MANAGER.generate(I.SYSTEM_NOTES, [view], ask_notes, 'NOTE:', 160, 'judge'),
                                lambda r: mem.update_notes(I.parse_notes(I.tagged(r, 'NOTE:')))):
                mem.notes_t = t

    def _notes_text(self):
        from lv import insights as I
        return self.insights.notes_text() if I.on_notes() else ''

    def _learned_text(self, coach=False):
        """The block of what the actor's own verdicts say worked and failed in this game ('' until it has judged a few inputs). With GGA_INSIGHTS the rules of lv/insights.py take its place."""
        from lv import insights as I
        if I.on_rules():
            return self.insights.rules_text(self.strategy, coach)
        own = self._own_log()
        self.learned.settle(own, self.score_all if getattr(self, 'score_all', None) else list(self.scores), max((e['t'] for e in own), default=0.0))
        return self.learned.text()

    def _log_text(self, n):
        """The last n own inputs, oldest first, with what followed on screen (the coach reads this). The newest one has only just started playing (the screenshot it was
        answered with is the moment it landed), so it says so instead of 'no visible change'."""
        rows = []
        for e in self._own_log()[-n:]:
            res = _result(e) if e['change'] is not None else 'just started playing, its effect shows from the next screenshot'
            rows.append(f"  t={e['t']:.0f}s: {e['cmd'][:90]} -> {res}")
        return '\n'.join(rows) if rows else '  (none yet)'

    def _history_text(self, n=3):
        """What the actor reads about its own last inputs: newest first, at most n lines, no SEE text (the actor copies it: kaggle_42), and a run of the same command
        merged into one line. The newest line is still pending: its effect is not on the screenshot yet."""
        rows = []                                                      # [command, times, times nothing changed, newest result, pending]
        for e in reversed(self._own_log()):
            pending = e['change'] is None
            cmd, res = e['cmd'][:70], ('' if pending else _result(e))
            if rows and not pending and not rows[-1][4] and rows[-1][0] == cmd:
                rows[-1][1] += 1
                rows[-1][2] += res == 'no visible change'
            elif len(rows) == n:
                break
            else:
                rows.append([cmd, 1, int(res == 'no visible change'), res, pending])
        out = []
        for cmd, k, none, res, pending in rows:
            if pending:
                out.append(f"  {cmd} -> just started playing, its effect shows from the next screenshot")
            elif k == 1:
                out.append(f"  {cmd} -> {res}")
            else:
                out.append(f"  {cmd} x{k} -> " + (f"no visible change {none} of {k} times" if none else f"the screen changed every time, the last time: {res}"))
        return '\n'.join(out) if out else '  (none yet)'

    def _click_zone(self, last=24, radius=60, need=6, small=0.06):
        """A spot (x, y, clicks) of the 0-999 grid that the model clicked `need`+ times in its last `last` inputs while the screen changed under `small` each time (only a tooltip
        or an error message). From behaviour only: the grid positions of its own click commands and the measured change."""
        pts = [xy for e in self._own_log()[-last:] if e.get('change') is not None and e['change'] < small
               for op in (e.get('ops') or []) if op.get('op') == 'click' for xy in [op['xy']]]       # single clicks only: rapid `clicks X Y N` is how a clicker game is played
        best = max(((sum(abs(x - p[0]) <= radius and abs(y - p[1]) <= radius for p in pts), x, y) for x, y in pts), default=(0, 0, 0))
        return (best[1], best[2], best[0]) if best[0] >= need else None

    def _warnings(self, refused, skey, actor=False):
        from lv import coach
        own = actor and coach.FIXES                  # the actor's CORRECTIONS replace the lists of inputs that did nothing: two voices on one mistake confuse it
        w = []
        if refused:
            w.append(f'The game refused your previous input: {refused}')
        if self.frozen >= 3:
            w.append(f'The screen has not changed for {self.frozen} replies: your inputs are not working. '
                     'Try something different (click a visible button, Enter, Space, other keys).')
        if self._looping() and not own:
            w.append('You repeated the same input 4 times with almost no effect. Change it.')
        nothing = []                                  # inputs since the last visible change that changed nothing (only those with a result: the newest has none yet)
        settled = [e for e in self._own_log() if e.get('result') is not None]
        for e in reversed(settled):
            if e['result'] != 'no visible change':
                break
            if e['cmd'] not in nothing and not e['mode'].endswith('empty'):
                nothing.append(e['cmd'])
        if nothing and settled[-1].get('result') == 'no visible change' and not own:
            w.append('Since the last visible change these inputs changed nothing: ' + ' | '.join(c[:50] for c in nothing[:4])
                     + '. Do not repeat them; try another input.')
        zone = None if own else self._click_zone()
        if zone:
            w.append(f'You clicked within 60 units of ({zone[0]},{zone[1]}) {zone[2]} times and each time the screen changed only a little (a tooltip or message, not an effect). '
                     'Unless a number or object on screen changed, nothing works there: read the message near the pointer, then choose a spot at least 150 units away or another kind of input.')
        dead = sorted(self.noop.get(skey, ()))[:5]
        if dead and not own:
            w.append('On this screen these inputs did nothing: ' + ' | '.join(d[:60] for d in dead))
        return '\n'.join(w)

    def _act_prompt(self, info, el, refused, skey):
        text = [self._actor_brief(info)]                     # least changing first: the server reuses the cached start of the prompt, only the tail and the image are new each call
        hack = hack_block(info)                              # HACK experiment only (lv/hack_prompts.py): hand-written text per game replaces the coach's block
        if hack:                                             # HACK
            text.append(hack)                                # HACK
            self.brief_v = self._brief_version(hack, el)     # HACK
        elif COACH:
            ct = self._coach_for_actor()
            self.brief_v = self._brief_version(ct, el)
            if ct:
                text.append(ct)
        elif self.notes:
            text.append(f'NOTES from your coach, written {el - self.notes_t:.0f} s ago from an older screenshot (the game moves on: if they disagree with the NOW screenshot, trust the screenshot):\n' + self.notes)
        if self._memory():
            text.append(self._memory())
        text.append(self._time(info, el))
        text.append('Your last inputs (newest first; the newest is still playing):\n' + self._history_text(3))
        learned = self._learned_text()
        if learned:
            text.append(learned)
        if self._notes_text():
            text.append(self._notes_text())
        if self.extra_lines:
            text.append('More rules from your coach about how to play this game:' + chr(10) + chr(10).join('  - ' + l for l in self.extra_lines))
        w = self._warnings(refused, skey, actor=True)
        if w:
            text.append('WARNING: ' + w)
        order = self._over_order()
        if order:
            text.append(order)
        text.append('Screenshot: NOW. Your commands:')
        return '\n'.join(text)

    def _self_check(self, text, info, el, image, skey):
        from lv.core import _pick_line, parse_program     # core imports this module, so the command parser is imported when the check runs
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
            if parse_program(fix):
                self.nt.checks.append((round(el, 1), line[:60], 'FIX ' + fix[:60]))
                return re.sub(r'ACT\s*:[^\n]*', lambda _m: 'ACT: ' + fix, text, count=1) if re.search(r'ACT\s*:', text) else text.rstrip() + chr(10) + 'ACT: ' + fix
            verdict = 'fix (unusable)'
        self.nt.checks.append((round(el, 1), line[:60], verdict))
        return text
