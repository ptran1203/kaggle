"""The coach: the slow background model that watches the game and writes a card (GAME / CONTROLS / OBJECTS / PACE / WORKS / FAILS / MOVE /
NEXT / STRATEGY / START / AVOID / SCORE, plus EFFECTS and MOTION: what each kind of object does to the player and how it moves).

Owns its prompts (`SYSTEM_COACH` and the rarely used ones), what it is shown (`_request_plan`), how its reply is read (`_read_plan`) and the
block the actor gets from it (`_coach_for_actor`). `CoachMixin` is mixed into `Agent` (lv/core.py)."""
import collections
import os
import re
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

from lv import diffimg as _diff
from lv import draw_actions as _draw
from lv import notes as _nt
from lv import playbooks as _playbooks
from lv.actor import COMMANDS, GRID_HELP, GRID_IGNORE, GRID_OVERLAY
from lv.backend import MANAGER
from lv.common import COACH, T, _result, _screen_key

COACH_HISTORY = os.environ.get('GGA_COACH_HISTORY', '0') == '1'   # the coach sees its own last two replies word for word
COACH_STATE = os.environ.get('GGA_COACH_STATE', '0') == '1'   # the coach is given the whole game so far: all score readings, restarts, what every kind of input did, digests of all its earlier cards and its last thinking
PLAN_WORKER = ThreadPoolExecutor(max_workers=1)
EXAMPLES = os.environ.get('GGA_EXAMPLES', '0') == '1'          # the coach also writes a few worked examples (situation => command) that the actor sees as few-shot
EXAMPLES_MAX = 3
COACH_OVERLAY = os.environ.get('GGA_COACH_OVERLAY', '0') == '1'   # the coach's pictures show the player's own inputs drawn on the game (lv/draw_actions.py), like the replay video
RESTART = os.environ.get('GGA_RESTART', '0') == '1'              # the coach says STATE: over/playing; when it says over and the player is stuck, the harness presses the restart key the brief names
STATE_LINE = ('STATE: over when the latest screenshot shows that the run has ended (an end, game-over or results screen, a restart message in the game\'s own words, or the counters that end a run '
              '(lives, health, battery, time) at 0), else playing; then the evidence in a few words\n')
REFLECT = os.environ.get('GGA_REFLECT', '0') == '1'              # the coach is told when its own advice did not help (the player is still stuck) and must change its approach
SELFREVIEW = os.environ.get('GGA_SELFREVIEW', '0') == '1'        # every card after the first: measured numbers on how the player did since the last card; the coach writes REVIEW (good / partly / bad / unclear, then keep / raise / sharpen / replace)
REVIEW_LINE = ('REVIEW: your verdict on your last advice from REVIEW OF YOUR LAST ADVICE: good, partly, bad or unclear, one reason from the numbers, then what you do: keep (it works and the player is still on the way), '
               'raise (it works: set a bigger or faster next goal), sharpen (too vague or ignored: write it again with the exact input, the target by its look and one example from this screen) or replace (followed and still failed: a different approach). Write none on the first card\n')
LAYOUT = os.environ.get('GGA_LAYOUT', '0') == '1'                # the coach also describes the fixed layout of the screen (play area, readouts, buttons, exits, the area the player stays in), with places on the 0-999 grid; the player reads it as 'Screen layout'
LAYOUT_LINE = ('LAYOUT: the parts of the screen that stay where they are, each with its place on the 0-999 grid as an x range and a y range: the play area, the score / lives / time readouts, buttons, walls, exits and doors, and the spot of a start or restart button; '
               'if the player stays in one area or on one line (the bottom row, the left lane, the middle) say which range. Never what moves around (the player\'s own position now, enemies, pickups). Look at several screenshots to see what really stays put; write none when the screen has no fixed parts (write unchanged when still right)\n')
CTL_COACH = os.environ.get('GGA_CODE_KIND', 'hostile') == 'coach'   # GGA_CODE_KIND=coach: the coach also writes MODE (code or agent) and the controller plays only while it says code
MODE_LINE = ('MODE: who plays now, that word first, then the reason in one sentence. code = a fast controller (a small program written from what you know about the game, '
             'reacting five times a second) plays; agent = the general player, who looks at the screen about once a second and decides, plays. Choose code when the game is real-time and the player must '
             'react within a second (dodging, aiming, steering, collecting moving things) and the CONTROLLER results below are not worse than the general player\'s; choose agent for menus, puzzles, '
             'turn-based, strategy, text or slow games, when the controller scored worse or got stuck, or when you cannot yet tell. Switch whenever the evidence says so; keep the mode while it works\n')
FIXES = os.environ.get('GGA_FIXES', '0') == '1'                  # the coach is shown the player's mistakes with what the player said, finds why they went wrong and writes the corrections
FIXES_LINE = ('FIXES: the corrections for the mistakes listed in PLAYER MISTAKES, at most 3, written to the player ("you"), each as: what you did (the exact input and where, in the player\'s words), what it did to the screen, '
              'why it is wrong, then "instead" with the exact input to use and one example of it from this screen (a command in the player\'s language aimed at a named thing you can see). Be concrete so the player knows how to play it right; '
              'write none when no mistake there is left to correct (write unchanged when still right). When the cause is your own wrong model, fix OBJECTS or GAME and say so in the correction\n')
EXAMPLES_LINE = ('EXAMPLES: up to 3 worked examples of a good reply for situations that will come back in this game, separated by " || ", each as "<what the screen shows, by its look> => <the input>". '
                 'The input is written in the player\'s command language and nothing else: click X Y | rclick X Y | hover X Y [MS] | drag X Y X Y | tap KEY | hold KEY MS | wait MS, several joined by ";" (at most 3). '
                 'Use numbers for X Y only for things that stay where they are (a button, a HUD readout); for things that move, give the key and how long to hold. Take the situations from what you saw work in the log, never from an input that changed nothing (write unchanged when still right, or none)\n')

TACTICS = '''- Clicker / idle / tycoon / management: click the main money source fast (clicks), buy upgrades and producers whenever affordable, keep buying.
- Platformer / runner: move toward the goal (usually right), jump over gaps, hazards and enemies, collect items.
- Shooter / arena / space: keep moving, aim at enemies and fire continuously, dodge bullets.
- Puzzle / board / match / line-drawing: understand the rule, make deliberate moves that make progress, never repeat moves that did nothing.
- Racing / driving: hold accelerate, steer to stay on the track.
- Roguelike / adventure / exploration: explore, fight, pick up items, take exits or stairs to progress, avoid dying.
- Sports / physics / rhythm / typing: time inputs to what the screen shows.'''

SYSTEM_PLAN = f'''You are an expert video-game player and coach for a real-time browser game you have never seen. You get screenshots from the last seconds (oldest first), the brief, your previous notes, and a log of recent inputs with how much the screen changed after each. Work out how this game is played and how to score more, then give the next inputs. The score is whatever the brief says it is (points, money, levels, distance, survival time, ...): do what raises it and never what the brief says lowers it; doing nothing usually scores 0.

{COMMANDS}

Tactics by kind of game:
{TACTICS}
- Title / menu / game-over screens: click Play/Start/Retry or press the key shown (Enter, Space). The game starts at once and does not wait: ACT must press the start key ONCE and already include the first gameplay inputs. PLAN must say what to do AFTER the start, never just "press Space".

Reflect like a coach reviewing a replay: if the score stopped rising, a life was lost or the game ended, say in LEARNED what caused it and how to avoid it; keep what worked, drop what did not.{GRID_IGNORE}

Reply in exactly this format, one short line each:
SCREEN: what is on screen now
SCORE: the score, money or level shown, or ?
LEARNED: what the inputs did and did not do so far
PLAN: the best concrete tactic for the next 30 seconds (where to click, which keys, what to avoid)
ACT: one line of commands to run now'''

NOTES_PARA = ('You also get NOTES kept by the harness from the first second of this game (after your own notes): the DECISION LOG (every decision of the player and what the screen did after it), '
              'your STRATEGY VERSIONS with how the score moved while each was in force, your NEXT IDEAS and whether the player tried them, and DECISION STRIPS (the last images: left = the screen when the player decided, '
              'right = a few seconds later). You do not need to copy any of it into your reply. Use it as a reviewer: check each lesson of your JOURNAL against the strips and the log, write a new lesson only when they show '
              'something the JOURNAL does not already say, and when a strip contradicts a lesson write the corrected lesson as WORKS or FAILS. A strategy that did not raise the score must change; an idea the player already tried is not NEXT any more.' + chr(10) + chr(10))
COORDS = 'Coordinates are on a 0-999 grid over the game picture: x 0=left..999=right, y 0=top..999=bottom.' + (GRID_HELP if GRID_OVERLAY else '')
EVIDENCE = os.environ.get('GGA_EVIDENCE', '1') == '1'            # on by default (GGA_EVIDENCE=0 turns it off): every STRATEGY rule must come with a reason (evidence seen, or a labelled guess written as an experiment); the reason is shown back on the next card
EVIDENCE_RULE = ("- Every rule in STRATEGY and AVOID needs a reason you can point to: a score reading, an input and what the screen did after it, a message on the screen, or the brief's own words. "
                 "A rule that comes only from the brief's wording (for example 'go toward the enemies' because the brief says to defeat them) is a GUESS. Before you keep a guess, compare it with the score readings and with "
                 "what the game counts (lives, health, energy): if those fell while the rule was in force, the guess is refuted: say so in FAILS and change the rule. With no evidence yet, write the rule as an experiment "
                 "(try X for about N seconds, expect Y) and say what you will look at to judge it, instead of an order.\n")
EVIDENCE_LINE = ("BECAUSE: your own note, not shown to the player: for each rule of your STRATEGY and AVOID one short reason, as 'rule -> evidence (what you SAW: the number, the input and what the screen did after it, or the words on screen) "
                 "or GUESS (from the brief only, or from a picture) -> how you will check it'; a rule you cannot support is one you write as an experiment\n")
SYSTEM_COACH = f'''You are the coach of a player in a real-time browser game that neither of you has seen. You do not play. The player is a smaller, faster model that sees one screenshot at a time and types inputs. You work in the background and write the notes that make it play better. Your card reaches the player 10-30 s after the latest screenshot you see, so write rules that stay true, not what is on the screen now.

You get: the brief, your GAME MODEL and JOURNAL from earlier cards (correct them when the evidence says they are wrong, leave them alone when it does not), a log of the player's inputs with how much the screen changed after each, the score readings, what the player can do (THE PLAYER CAN ONLY), how the player used your last briefs (HOW YOUR BRIEF WAS USED) and which inputs it used most (MOST USED INPUTS), and screenshots oldest first. The last screenshot is the latest, and it is already old when the player reads your card.

{NOTES_PARA if _nt.ON else ''}How to learn:
- Compare the screenshots with the log and say what each input CAUSED (judge it with numbers before and after, then write the lesson without the numbers).
- Work out the stakes: for every kind of object or input that changes something the game counts (score, lives, health, time, money, energy, moves left, resources, progress), compare the numbers and bars before and after and write how much it costs or gives (dies at once, loses 1 of N lives, gains 100 health, +50 score, costs 20 energy, uses up a move, blocks the way, does nothing). Say which ones you saw happen and which you only guess. In a game of rules (cards, boards, puzzles, building), also work out what is allowed and what each move changes, and use the usual rules of that kind of game when you recognise it.
- Work out the motion: for every kind of object that moves by itself, read from the screenshots where it comes from (which edge or place it appears at), which way it travels, how fast it is (how far it moves between two screenshots and how many seconds apart they are) and whether it aims at the player or follows a pattern. If nothing moves until the player acts, say so.
- Read every number and every message on the screen (score, resources, health, timer, errors, hints, tooltips). A message that appears after an input says why it worked or failed: put its meaning into FAILS or WORKS, and never keep a step that a message says is not allowed.
{EVIDENCE_RULE if EVIDENCE else ''}- Check the STRATEGY against how the brief defines the score: never plan what would make it smaller. The brief lists screens the game MAY show; treat a screen as shown only when a screenshot shows it.
- Check your own rules against HOW YOUR BRIEF WAS USED and MOST USED INPUTS: a rule the player does not follow (the inputs it uses most do not match the rule), or whose inputs changed nothing, is not working. Rewrite it as something the player can do with its commands, or drop it.
- If WORKS has been empty for two cards, the STRATEGY must name one experiment that changes the KIND of target (not only its position) and what to look at to judge it.
- Find the PLAYER from the log: after an input the log says where the screen changed ("mostly around (x,y)"). The player is the object that moves there: look at that spot on the screenshots before you describe the player, and never swap it with a fixed object (stairs, door, exit, pickup). Write "player: unsure" when you cannot tell.
- A run has ended only when the screen shows an end screen (game over, results, a restart prompt) or the counters show it. A one-line message in a corner or log strip is not an end: never tell the player to restart because of it.
- Judge the PACE from the log, not from guesses: a game that changes by itself while nobody presses anything is real-time; a game whose screen stays completely still until a key is pressed, then changes once and stops, is turn-based.

What to write:
- Only what stays true: the rules, how kinds of objects look and behave, what to avoid, lessons (the input and why), and future rules (when X is on the screen, do Y).
- Never the state of the moment: no positions of anything that moves, no current values or counts, no words like now, currently, so far or "nothing built yet". A place may be named only if it stays fixed (a HUD readout, a button, a wall); say which screen it belongs to.
- Every instruction must be actionable: say what to look for (by its look) and what to do about it, using only what THE PLAYER CAN ONLY do. Directions are top, bottom, left, right (and top-left ... ), never north, south, east or west, even when the brief says so: say what you see on the screen.
- Name every thing by how it looks (colour, shape, size) so the player can find it: "click the green gem", "stay clear of the red blocks", never "target 3".
- {COORDS}

Genre hints (use only what fits):
{TACTICS}

Reply in exactly this format, one line each. The player reads ONLY GAME, CONTROLS, MOVE, OBJECTS{', LAYOUT' if LAYOUT else ''}, EFFECTS, MOTION, START, STRATEGY, AVOID{(', EXAMPLES' if EXAMPLES else '') + (', FIXES' if FIXES else '')}, so write those as short direct instructions to the player; the other lines are your own notes.
GAME: what this game is, what you control, what the score counts and what ends or hurts a run (write unchanged when still right)
CONTROLS: the inputs this game uses and what each does (keys, mouse buttons, menu buttons); leave out inputs that do nothing in play (write unchanged when still right)
OBJECTS: what each kind of object LOOKS like (colour, shape, size): first the PLAYER (the thing that moves when an input is pressed), then up to 4 kinds of target, pickup, enemy, hazard, wall or exit; looks only, no positions, nothing about what they do (that is EFFECTS and MOTION) (write unchanged when still right)
{LAYOUT_LINE if LAYOUT else ''}EFFECTS: what each of those objects, and the main actions, do to what the game counts, with the amount, each named by its look or its name on screen: costs or gives lives, health, score, money, energy, moves or time (dies at once, loses 1 of N lives, +50 score, costs 20 energy, uses up a move), blocks the way, allows a move, does nothing; mark guesses with "probably"; 240 characters at most (write unchanged when still right)
MOTION: what moves by itself and how: where it comes from (which side or edge), which way it travels, how fast (slow, medium, fast) and whether it aims at the player or follows a pattern; objects that stay put are fixed; if nothing moves until the player acts write: nothing moves until the player acts; 240 characters at most (write unchanged when still right)
PACE: fast (the screen changes all the time), medium, slow (it changes only now and then) or turn-based (still until a key is pressed): that word first, then the evidence
THREAT: hostile (standing still gets you hurt or killed within seconds: enemies, shots, hazards, falling or approaching objects), benign (the game keeps moving but waiting only wastes time or score) or none (nothing happens until you act): that word first, then the evidence
WORKS: one NEW confirmed lesson: input -> what it does -> why it helps, as a rule that stays true and is not a repeat of the journal, or none
FAILS: one NEW lesson about what did not work or hurt: the input, what it caused and any message the game showed, as a rule to avoid, or none
MOVE: how far and which way one input moved the player, measured from the screenshots and the log (example: hold KEY 200 -> about 1 player width in the direction of that key), or ?
NEXT: one input or idea you have not tried yet that the journal does not already cover, as a rule (keys, kinds of target), or none
{REVIEW_LINE if SELFREVIEW else ''}STRATEGY: what the player should do from now on, as rules built on your GAME MODEL (above all EFFECTS and MOTION), JOURNAL and the log (when X appears do Y; always avoid Z; first A, then B): concrete keys and kinds of target, no positions of moving things. Reason like this: what limits the player (lives, time, energy, resources, moves) and what gains the most; in a game where things come at the player, where it should stand or how it should move so that it sees what hurts it early and has time to react (for example, if the dangerous things always arrive from one side, stay on the far side, or keep moving across their path); in a game of rules or resources, which move or purchase pays back most and in what order, using the usual rules of that kind of game; always take what gives points when it is safe and keep clear of what costs more than it gives. Never repeat the game description, the controls or your earlier strategy, and never mention starting, restarting or menus (that is START). If you learned nothing new write: unchanged
{EVIDENCE_LINE if EVIDENCE else ''}START: how to start the game from its title screen and how to restart it after a death or game over, as one order: the exact click (the button and where it is, from the grid) or key press; only that, no tactics; write unknown until you have seen it (write unchanged when still right)
AVOID: what the player must not do, as direct orders about things it can see (example: do not steer into the grey wall); 3 rules at most (write unchanged when still right, or none)
{EXAMPLES_LINE if EXAMPLES else ''}{FIXES_LINE if FIXES else ''}{MODE_LINE if CTL_COACH else ''}{STATE_LINE if RESTART else ''}SCORE: the score, money or level shown now, for yourself only, or ?'''

JOURNAL_MAX = 30 if _nt.ON else 14                       # lessons kept in the journal (GGA_NOTES keeps more: the coach checks them against the decision strips)
SYSTEM_PROMPT_REVIEW = ('You are the coach of a player in a browser game. Read the prompt the player gets and the game model you built. Say what is wrong, missing or misleading for THIS game, as at most 3 lines, nothing else: '
                        'ADD: one rule to add, written as an instruction to the player, true for this game (no positions of things that move) or REMOVE: the exact sentence of the user text that is wrong or misleading. If nothing needs a change write NONE.')
REVIEW = COACH and os.environ.get('GGA_REVIEW', '0') == '1'   # coach reviews ~30 s of play (contact sheet + timeline) and plans for the highest score
SYSTEM_REVIEW = f'''You are a top player coaching a real-time browser game you have never seen. Your job: work out how to get the HIGHEST POSSIBLE SCORE in this game, from what really happened so far, and turn it into a plan the fast player (a weaker model that acts every second) can follow.

You get:
- the brief and the controls;
- a CONTACT SHEET: one image with small frames of the last ~30 s in time order (left to right, top to bottom, each labelled with how many seconds ago);
- the NOW screenshot (full size);
- the TIMELINE: one row per input of the player: time, what it pressed, how much of the screen changed;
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

if COACH:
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


_NOTHING = re.compile(r"(none|unchanged|n/a|unknown)\b(?!\s+of\b)")


def _nothing(v):
    """True when a coach line says there is nothing to record: 'none', 'none yet', 'none new', 'unchanged', '?', 'n/a', 'unknown ...' (not 'none of the keys move the player')."""
    low = (v or '').lower().strip('. !*`')
    return not low or low == '?' or bool(_NOTHING.match(low))


def _repeat_of(text, older):
    """True when text says nearly what one of the older journal entries already says (word overlap)."""
    words = lambda t: set(re.findall(r'[a-z0-9]+', t.lower()))
    a = words(text)
    return any(a and len(a & words(o)) / len(a | words(o)) >= 0.5 for o in older)


def _examples(text):
    """The coach's EXAMPLES line -> the examples that are kept, joined by ' || '. An example is kept only when its input parses as the player's command language
    (every ';' part is a real command), so a made-up command never reaches the actor. At most EXAMPLES_MAX, each cut to a sensible length."""
    from lv.core import parse_program
    if not text or text.lower().strip('. ') in ('unchanged', 'none', '?', 'n/a'):
        return ''
    kept = []
    for part in text.split('||'):
        if '=>' not in part:
            continue
        what, cmd = (x.strip(' .') for x in part.split('=>', 1))
        cmd = re.sub(r'^ACT\s*:\s*', '', cmd)
        parts = [c for c in cmd.split(';') if c.strip()]
        if not what or not parts or len(parts) > 3 or len(what) > 140 or any(len(parse_program(c)) != 1 for c in parts):
            continue
        kept.append(f"{what} => {'; '.join(c.strip() for c in parts)}")
    return ' || '.join(kept[:EXAMPLES_MAX])


class CoachMixin:
    """Methods of Agent that build what the coach sees and read what it writes."""

    def _review_inputs(self, info, el):
        """(images, text) for the review coach: contact sheet of the last ~30 s + NOW, and the timeline of the actor's inputs and notes."""
        rows = []
        for e in list(self.log)[-30:]:
            rows.append(f"  -{el - e['t']:4.1f}s [{e.get('mode', '')}] pressed: {e['cmd'][:70]} | result: {_result(e)}")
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
        text.append('TIMELINE of the player (oldest first):' + chr(10) + (chr(10).join(rows) or '  (none yet)'))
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
        if COACH:
            text.append(self._player_can_text())
            for use in (self._brief_use_text(), self._input_use_text()):
                if use:
                    text.append(use)
        if COACH and FIXES:
            mistakes = self._mistakes_text(el)
            if mistakes:
                text.append(mistakes)
        if COACH:
            ptext = self._player_text()
            if ptext:
                text.append(ptext)
        if COACH and CTL_COACH and callable(getattr(self, 'ctl_report', None)):
            text.append(self.ctl_report())
        if COACH and SELFREVIEW:
            review = self._review_text(el)
            if review:
                text.append(review)
        if COACH and REFLECT:
            stuck = self._stuck_text(el)
            if stuck:
                text.append(stuck)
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
        if self._memory():
            text.append(self._memory())
        if COACH and EVIDENCE and self.strategy:             # the reasons that went with the strategy now in force, to be judged by what happened since
            text.append(f'WHY YOU WROTE YOUR LAST STRATEGY ({el - self.notes_t:.0f} s ago): ' + (getattr(self, 'because', '') or 'you gave no reason')
                        + ' (judge these reasons by the score readings and the counters: a rule whose reason was a guess, with the score or lives falling while it was in force, is refuted)')
        if self.scores:
            text.append('Score readings so far: ' + ', '.join(f'{t:.0f}s: {s}' for t, s in self.scores))
        text.append(self._time(info, el))
        text.append('Recent inputs (oldest first):\n' + self._log_text(8))
        learned = self._learned_text(coach=True)               # the actor's own verdicts on its inputs (lv/learned.py): real outcomes for the next card
        if learned:
            text.append(learned)
        if self._notes_text():
            text.append(self._notes_text())
        w = self._warnings(refused, _screen_key(self.prev_small))
        if w:
            text.append('WARNING: ' + w)
        ages = ', '.join(f'{el - t:.0f} s ago' for t, _ in imgs[:-1])
        text.append(f'Screenshots: {ages + ", " if ages else ""}and the LATEST (last), taken at game time {el:.0f} s. ' + self._coach_lag_text(el))
        dimgs = []
        if _diff.ON and self.diffs:                        # what the last input that changed something local changed, as two pictures after the screenshots
            (t, before, after, mask, cmd), other = _diff.pick(self.diffs)
            dimgs = _diff.make(before, after, mask, cmd)
            second = ''
            if dimgs and other:
                more = _diff.make(other[1], other[2], other[3], other[4])
                if more:
                    dimgs.append(more[1])
                    second = _diff.SECOND.format(cmd2=(other[4] or 'an input')[:60], when2=f' (at game time {other[0]:.0f} s)')
            if dimgs:
                text.append(_diff.DIFF_LEGEND.format(cmd1=(cmd or 'an input')[:60], when1=f' (at game time {t:.0f} s, {el - t:.0f} s before this card)', second=second))
        if COACH_OVERLAY:
            text.append(_draw.LEGEND)
        from lv.backend import PLANNER
        applied = set()
        self.coach_applied = applied
        game_nt = self.nt                                # a new game makes a new Notes: lines of a call that was asked in an earlier game are dropped
        stream = (lambda t, el=el, applied=applied: self._coach_partial(t, el, applied) if self.nt is game_nt else None) if COACH else None      # coach lines are used as they are finished
        return PLAN_WORKER.submit((PLANNER or MANAGER).generate, (SYSTEM_COACH + (_playbooks.coach_text() if _playbooks.on() else '')) if COACH else SYSTEM_PLAN, [im for _, im in imgs] + [self.nt.strip_image(r, self.score_all) for r in strips] + dimgs, '\n'.join(text), 'GAME:' if COACH else 'SCREEN:',
                                  T('PLAN_MAX_TOKENS'), 'plan', on_partial=stream)

    def _coach_lag_text(self, el):
        """Tell the coach its card lands late: the game keeps running while it writes, and the player reads it only then."""
        lat = self.coach_lat if self.coach_lat is not None else 20.0
        how = 'measured on your last card' if self.coach_lat is not None else 'typical'
        return (f'Writing your card takes about {lat:.0f} s ({how}), so the player reads it at about game time {el + lat:.0f} s, when the game is {lat:.0f} s past this screenshot: '
                'what moves has moved on, a death or a level change may have happened, and the player may be on another screen. Write for that later moment: rules and looks, not this picture.')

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
        elif not nt.off and nt.autooff_wanted(self.game_model, self.strategy, len(self.journal)):
            nt.off = True
            nt.off_log.append((round(el, 1), 'off', f'{nt.stale} cards in a row added nothing new, pace {nt.pace}'))
            print(f'coach off at {el:.0f}s ({nt.stale} cards added nothing new, pace {nt.pace}); it wakes on a scene change or after {_nt.HEARTBEAT_S:.0f} s', flush=True)
        self._maybe_review(el)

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
            for m in re.finditer(r'(?m)^\s*(EFFECTS|EFFECT|GAME|CONTROLS|OBJECTS|LAYOUT|MOTION|PACE|THREAT|MODE|PLAYBOOK|METRICS|WORKS|FAILS|MOVE|NEXT|STRATEGY|BECAUSE|START|AVOID|EXAMPLES|FIXES|STATE|WIN|TEST|REVIEW)\s*:\s*(.*)', out):
                fields[m.group(1)] = m.group(2).strip()
            if applied is not None:                          # streamed: fields already used from the finished lines are not applied twice
                for k in list(fields):
                    if k in applied:
                        del fields[k]
                applied.update(fields)
            if CTL_COACH and fields.get('MODE'):
                word = re.sub(r'^\W+', '', fields['MODE'].lower()).split(' ')[0].strip('.,:;*')
                if word in ('code', 'agent'):
                    if word != getattr(self, 'ctl_mode', None):
                        print(f"[coach] MODE {word} at {el:.0f} s: {fields['MODE'][:160]}", flush=True)
                    self.ctl_mode, self.ctl_why = word, fields['MODE'][:200]
            if fields.get('WIN'):
                self.win = fields['WIN'][:400]
            if fields.get('TEST'):
                self.test = fields['TEST'][:300]
            if SELFREVIEW and fields.get('REVIEW') and not _nothing(fields['REVIEW']):
                self.reviews.append((el, fields['REVIEW'][:300]))
                del self.reviews[:-6]
            for k in ('GAME', 'CONTROLS', 'OBJECTS', 'LAYOUT', 'EFFECTS', 'MOTION', 'PACE', 'THREAT', 'PLAYBOOK', 'METRICS', 'START', 'AVOID'):          # the stable game model: only replaced when the coach writes something new
                v = fields.get(k, '')
                if v and v.lower().strip('. ') not in ('unchanged', 'none', '?', 'n/a') and not (v.lower().startswith('unknown') and self.game_model.get(k)) and not (k in ('START', 'AVOID') and _nothing(v)):
                    self.game_model[k] = v[:450 if k in ('OBJECTS', 'LAYOUT') else 300]
            if RESTART and fields.get('STATE'):
                self.run_over = (fields['STATE'].lower().lstrip().startswith('over'), el)          # (is the run over, game time of the screenshot the coach judged)
            ex = _examples(fields.get('EXAMPLES', '')) if EXAMPLES else ''
            if ex:
                self.game_model['EXAMPLES'] = ex                    # replaces the old ones; an empty or invalid reply keeps them
            fx = fields.get('FIXES', '').strip() if FIXES else ''
            if fx:
                if fx.lower().strip('. ') in ('none', 'n/a', '?'):
                    self.game_model.pop('FIXES', None)                 # nothing left to correct
                elif fx.lower().strip('. ') != 'unchanged':
                    self.game_model['FIXES'] = fx[:700]
            if fields.get('PACE') and self.game_model.get('PACE'):
                self.nt.set_pace(self.game_model['PACE'], el)
            for k in ('WORKS', 'FAILS'):                    # new confirmed facts go to the journal, repeats are dropped
                v = fields.get(k, '')
                if v and not _nothing(v) and not _repeat_of(v, [e for _, e in self.journal[-6:]]):
                    self.journal.append((el, f'{k}: {v[:240]}'))
                    del self.journal[:-JOURNAL_MAX]
            mv = fields.get('MOVE', '')
            if mv and mv.strip('. ') not in ('?', 'none', 'n/a') and re.search(r'\d', mv):
                self.move_fact = mv[:160]
            eff, strat, nxt = fields.get('EFFECT', ''), fields.get('STRATEGY', ''), fields.get('NEXT', '')
            if eff and not _nothing(eff) and not _repeat_of(eff, [e for _, e in self.journal[-5:]]):
                self.journal.append((el, eff[:260]))
                del self.journal[:-JOURNAL_MAX]
            if strat and not _nothing(strat):
                self.strategy, self.notes_t = strat[:600], el
                self.nt.note_strategy(el, self.strategy)
            if EVIDENCE and fields.get('BECAUSE') and not _nothing(fields['BECAUSE']):
                self.because = fields['BECAUSE'][:500]            # the reasons that went with the strategy (its own line: it can finish after the STRATEGY line)
            if nxt and not _nothing(nxt):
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
        if COACH:
            return None                              # the plan never plays a move: it only feeds the journal and strategy
        return 'ACT: ' + fields.get('ACT', '')

    def _coach_for_actor(self):
        """The only coach text the actor reads, in three parts: THE GAME (objective, controls, start, looks, effects, motion), PLAN (strategy, what to avoid) and CORRECTIONS (its own earlier mistakes
        with what to do instead; GGA_FIXES). The coach's own notes (journal, next idea, metrics, score readings) stay with the coach."""
        gm = self.game_model
        move = ('Movement: ' + self.move_fact) if self.move_fact else ''
        def join(*parts):
            return ' '.join(p.strip() if p.strip()[-1] in '.!?' else p.strip() + '.' for p in parts if p and p.strip())
        game = join(gm.get('GAME'), gm.get('CONTROLS'), move, ('Start / restart: ' + gm['START']) if gm.get('START') else '', ('Look at: ' + gm['OBJECTS']) if gm.get('OBJECTS') else '', ('Screen layout (fixed parts, grid units): ' + gm['LAYOUT']) if LAYOUT and gm.get('LAYOUT') else '', gm.get('EFFECTS'), gm.get('MOTION'))
        plan = join(self.strategy, ('Avoid: ' + gm['AVOID']) if gm.get('AVOID') else '')
        rows = [f'{k}: {v}' for k, v in (('THE GAME', game), ('PLAN', plan)) if v]
        if _playbooks.on():                                  # GGA_PLAYBOOK: how to play this KIND of game (strategies/*.md), the coach's pick or the pace default
            name = _playbooks.pick(gm.get('PLAYBOOK'), self.nt.pace)
            if name:
                rows.append(f'HOW TO PLAY THIS KIND OF GAME ({name}): ' + _playbooks.text(name))
        if FIXES and gm.get('FIXES'):
            rows.append('CORRECTIONS (your own mistakes so far: what you did wrong, why, and what to do instead): ' + gm['FIXES'])
        if EXAMPLES and gm.get('EXAMPLES'):
            rows.append('EXAMPLES (a situation of this game, then an input that fits it; use the numbers only for things that stay where they are):' + chr(10) + chr(10).join(f'- {e}' for e in gm['EXAMPLES'].split(' || ')))
        if not rows:
            return ''
        return 'FROM YOUR COACH (trust the screenshot where they disagree):' + chr(10) + chr(10).join(rows)

    def _brief_version(self, text, el):
        """Number of the coach block the actor reads now: a new number whenever its RULE lines change (how to play, start, strategy, avoid). Rewording the
        description lines (objective, look at) does not start a new version, or every card would. The text at the change is kept for the run notes and the review."""
        if not text:
            return None
        rules = [l for l in text.split(chr(10)) if l.startswith(('HOW TO PLAY', 'START', 'STRATEGY', 'AVOID', 'PLAN', 'EXAMPLES', 'CORRECTIONS'))]
        gm = self.game_model
        key = chr(10).join(rules + ([f"{gm.get('CONTROLS', '')} {gm.get('START', '')}"] if any(l.startswith('THE GAME') for l in text.split(chr(10))) else []))
        if not self.brief_versions or self.brief_versions[-1].get('key') != key:
            self.brief_versions.append({'v': len(self.brief_versions) + 1, 't': round(el, 1), 'key': key, 'text': text})
        return self.brief_versions[-1]['v']

    def trace_json(self):
        """The actor's decisions for the run notes: the brief version in force, what it saw, what it did and what followed."""
        return [{'t': round(e['t'], 1), 'brief': e['brief'], 'see': e.get('see', ''), 'cmd': e['cmd'], 'change': e.get('change'), 'result': e.get('result')} for e in self.trace]

    def _player_can_text(self):
        """What the actor can really do, so the coach only writes instructions it can carry out (a tap-only player cannot 'wait')."""
        card = self.card or {}
        mouse = True if not card else bool(card.get('mouse'))
        keys = card.get('keys')
        can = []
        if mouse:
            can.append('click, right-click, drag, and hover the pointer over a point on the screen (x,y from the grid)')
        if self._turn_mode():
            can.append('tap one key per reply' + (f" (keys: {' '.join(keys)})" if keys else '') + '; it cannot hold a key or wait')
        else:
            can.append('tap and hold keys' + (f" (keys: {' '.join(keys)})" if keys else '') + ', for up to 3 s, and wait up to 3 s')
        return 'THE PLAYER CAN ONLY: ' + '; '.join(can) + '. Write instructions it can carry out with these, in words about what it sees (no command syntax).'

    def _input_use_text(self):
        """The kinds of input the player used most in its last decisions, so the coach can see whether the player does what the rules say (for example holds
        that are far longer than the rule allows). A kind = the verb, the key and, for holds, a length class; mouse coordinates are left out."""
        done = [e for e in self.trace if e.get('change') is not None][-60:]
        if len(done) < 10:
            return ''
        def kind(part):
            w = part.split()
            if not w or w[0] in ('wait', 'continue'):
                return None
            if w[0] == 'hold' and len(w) >= 3 and w[-1].isdigit():
                ms = int(w[-1])
                return f"hold {w[1]} " + ('up to 0.3 s' if ms <= 300 else 'up to 1 s' if ms <= 1000 else 'up to 2 s' if ms < 2000 else '2 s or more')
            return ' '.join(w[:2]) if w[0] in ('tap', 'hold') else w[0]
        count, still = {}, {}
        for e in done:
            kinds = {k for k in (kind(p.strip()) for p in re.sub(r'^\[[^\]]*\]\s*', '', e['cmd']).split(';')) if k}
            for k in kinds:
                count[k] = count.get(k, 0) + 1
                still[k] = still.get(k, 0) + (1 if e.get('result') == 'no visible change' else 0)
        top = sorted(count, key=lambda k: -count[k])[:6]
        rows = [f"  {k}: in {100 * count[k] // len(done)}% of decisions, {100 * still[k] // count[k]}% of those changed nothing" for k in top]
        return (f"MOST USED INPUTS (over the player's last {len(done)} decisions; compare with what your rules ask for):" + chr(10) + chr(10).join(rows))

    def _brief_use_text(self):
        """How the player used the coach's last two briefs: per version, how many decisions, how many changed nothing, how many repeated the previous input,
        and a few real examples (what it saw, what it did, what followed). The coach checks its rules against this."""
        done = [e for e in self.trace if e.get('brief') and e.get('change') is not None]
        if len(done) < 6:
            return ''
        out = ['HOW YOUR BRIEF WAS USED (the player reads your brief; per version of it, what the player did and what followed; check each of your rules against this):']
        versions = sorted({e['brief'] for e in done})[-2:]
        for v in versions:
            es = [e for e in done if e['brief'] == v]
            if len(es) < 3:
                continue
            nochange = sum(1 for e in es if e.get('result') == 'no visible change')
            kinds = {}
            for e in es:
                k = re.sub('[0-9]+', 'N', e['cmd'])[:50]
                kinds[k] = kinds.get(k, 0) + 1
            top, top_n = max(kinds.items(), key=lambda kv: kv[1])
            t0, t1 = es[0]['t'], es[-1]['t']
            marks = [(t, str(sc)) for t, sc in (self.score_all or list(self.scores)) if t0 - 20 <= t <= t1 + 5]
            score = f"; score {marks[0][1]} -> {marks[-1][1]} (readings at {marks[0][0]:.0f}s and {marks[-1][0]:.0f}s)" if len(marks) >= 2 else '; no score change read'
            out.append(f"  brief v{v}, in force {t0:.0f}-{t1:.0f}s: {len(es)} decisions, {100 - 100 * nochange // len(es)}% changed the picture, {len(kinds)} different inputs, the most repeated \"{top}\" {top_n} times ({100 * top_n // len(es)}%){score}")
        es = [e for e in done if e['brief'] == versions[-1]]
        samples = [e for e in es if e.get('result') == 'no visible change'][-2:] + sorted(es, key=lambda e: -(e.get('change') or 0))[:1]
        for e in sorted({id(e): e for e in samples}.values(), key=lambda e: e['t']):
            out.append(f"    t={e['t']:.0f}s did: {e['cmd'][:60]} | result: {(e.get('result') or '?')[:70]}")
        return chr(10).join(out)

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

    def _mistakes_text(self, el):
        """The player's recent inputs that changed nothing (the last 3 in the last 45 s, repeated ones first), with what the player SAID it saw and wanted: the coach looks for the misreading
        behind each one (clicked something that is not a target, read a button that is gone, copied the brief or an old input) and writes the correction. Only mistakes show the player's
        words; the rest of the coach's inputs stay free of them."""
        done = [e for e in self.trace if e.get('change') is not None and el - e['t'] <= 45]
        dead = [e for e in done if e.get('result') == 'no visible change' or str(e.get('result') or '').startswith('a tiny change')]
        repeated = [e for a, e in zip(done, done[1:]) if e in dead and a['cmd'] == e['cmd']]
        picked = sorted({id(e): e for e in (repeated[-2:] + dead[-3:])}.values(), key=lambda e: e['t'])[-3:]
        if not picked:
            return ''
        rows = [f"  t={e['t']:.0f}s " + (f"the player said: \"{e['see'][:150]}\" | " if e.get('see') else '') + f"it played: {e['cmd'][:80]} | what followed: {(e.get('result') or '?')[:70]}" for e in picked]
        return ('PLAYER MISTAKES (recent inputs that changed nothing, changed little or repeated one that did nothing; what the player said it saw and wanted, what it played, what followed). '
                'Find the cause in this order, and stop at the first that fits: '
                '(a) YOUR OWN MODEL is wrong: did the screen change where your OBJECTS say the player is, and does the player say it is going to something that is really there? If the change is somewhere else, or the player names the wrong thing, you misidentified the player or a target: correct OBJECTS (and GAME) first, in this card. '
                '(b) A MESSAGE explains it: read every message on the latest screenshot (corners, a log strip, next to the pointer) and quote it; the game states the reason itself. '
                '(c) The aim, timing or the choice of input was wrong. Then write the FIXES.' + chr(10) + chr(10).join(rows))

    def _over_and_stuck(self):
        """The coach's latest card says the run is over and the player's last 3 inputs changed nothing or almost nothing (a player that is still moving is not stuck)."""
        if not (RESTART and self.run_over[0]):
            return False
        recent = [e for e in self.trace[-3:] if e.get('change') is not None]
        return len(recent) == 3 and all(e.get('result') == 'no visible change' or str(e.get('result') or '').startswith('a tiny change') for e in recent)

    def _restart_key(self, el):
        """GGA_RESTART: the key to press now, or None: the run is over, the player is stuck and the brief itself names a restart key. One press per card that says over."""
        keys = (self.brief or {}).get('restart_keys')
        if not (keys and self._over_and_stuck()):
            return None
        self.run_over = (False, self.run_over[1])
        return keys[0]

    def _over_order(self):
        """GGA_RESTART, for a game whose brief names no restart key: the last line of the player's prompt orders the restart, in the coach's own START words (a button, a key). Stays until the coach says playing or the screen moves."""
        if not self._over_and_stuck():
            return ''
        how = self.game_model.get('START') or 'look for the restart, play or continue button or key on the screen'
        return f'THE RUN IS OVER (your coach read an end screen or counters at 0). Restart it now: {how.rstrip(". ")}. Do nothing else until the screen shows a new run.'

    def _review_text(self, el, min_age=10.0):
        """GGA_SELFREVIEW: measured numbers on how the player did since the last card landed (score, how many inputs changed the picture, how repeated they were, how much of the player's
        own description uses the words of the advice), the same for the period before, the coach's last verdicts, and the rule for what to do with each verdict."""
        if not self.card_hist:
            return ''
        t0 = self.card_hist[-1][0]
        start = t0 + 8.0                                            # the card lands a few seconds after it was asked for
        if el - start < min_age:
            return ''
        span = el - start
        def stats(a, b):
            done = [e for e in self.trace if e.get('change') is not None and a <= e['t'] < b]
            if len(done) < 4:
                return None
            dead = [e for e in done if e.get('result') == 'no visible change' or str(e.get('result') or '').startswith('a tiny change')]
            norm = collections.Counter(re.sub('[0-9]+', 'N', e['cmd'])[:60] for e in done)
            top, n = norm.most_common(1)[0]
            return done, len(done), 100 * (len(done) - len(dead)) // len(done), len(norm), top, n
        now, before = stats(start, el), stats(start - span, start)
        if not now:
            return ''
        def score(a, b):
            vals = []
            for t, s in self.score_all:
                d = re.sub('[^0-9.]', '', s)
                if a <= t <= b and d.replace('.', '', 1).isdigit():
                    vals.append(float(d))
            return (vals[0], vals[-1]) if len(vals) >= 2 else None
        sn, sb = score(start, el), score(start - span, start)
        advice = ' '.join(x for x in (self.strategy, self.game_model.get('AVOID', ''), self.game_model.get('FIXES', '')) if x).lower()
        words = {w for w in re.findall(r'[a-z]{5,}', advice)} - {'player', 'screen', 'press', 'avoid', 'check', 'every', 'which', 'their', 'there', 'while', 'where', 'other', 'again', 'after', 'about', 'first'}
        sees = [e.get('see', '').lower() for e in now[0] if e.get('see')]
        used = sum(1 for s in sees if words & set(re.findall(r'[a-z]{5,}', s)))
        follow = f'{100 * used // len(sees)}% of the player\'s own descriptions of what it was doing use words of your advice' if sees and words else 'the player\'s descriptions could not be compared with your advice'
        rows = [f'REVIEW OF YOUR LAST ADVICE (numbers measured by the code over the {span:.0f} s since your card at t={t0:.0f}s landed; the {span:.0f} s before that are in brackets):']
        if sn:
            rows.append(f'  score readings: {sn[0]:g} -> {sn[1]:g}' + (f' (before: {sb[0]:g} -> {sb[1]:g})' if sb else ''))
        rows.append(f'  {now[1]} decisions, {now[2]}% changed the picture' + (f' (before: {before[2]}%)' if before else '') + f'; {now[3]} different inputs; the most repeated: "{now[4]}" {now[5]} times')
        rows.append('  ' + follow)
        if self.reviews:
            rows.append('  your earlier verdicts: ' + ' | '.join(f't={t:.0f}s {v[:110]}' for t, v in self.reviews[-3:]))
        rows.append('Judge it first and write the verdict in REVIEW. '
                    'Going well (score up, most inputs change the picture, not one input repeated)? Do not keep writing the same advice: say what the next, harder step is (more score per minute, a shorter way, fewer wasted inputs) and put it in STRATEGY. '
                    'Going badly? Ask whether your advice was too vague to act on (no exact input, no target by its look, no stop condition), or ignored (few of its words in the player\'s descriptions): then rewrite it concretely with one example from this screen. '
                    'Followed and still failing: your model is wrong, so change OBJECTS or GAME or try another kind of input.')
        return chr(10).join(rows)

    def _stuck_text(self, el, window=60.0, need=10):
        """GGA_REFLECT: the coach's own advice did not help. Over the last `window` s the player made `need`+ decisions and most of them (or one input, again and again) changed
        little or nothing, although the coach wrote cards in that time: the advice is what failed, not only the player. The text says so with the numbers, quotes the advice in force
        and tells the coach to change its approach (more detail, a worked example, another target or input, a doubt about its own model), not to rewrite the same advice."""
        done = [e for e in self.trace if e.get('change') is not None and el - e['t'] <= window]
        if len(done) < need:
            return ''
        dead = [e for e in done if e.get('result') == 'no visible change' or str(e.get('result') or '').startswith('a tiny change')]
        norm = collections.Counter(re.sub('[0-9]+', 'N', e['cmd'])[:70] for e in done)
        top, top_n = norm.most_common(1)[0]
        top_dead = sum(1 for e in dead if re.sub('[0-9]+', 'N', e['cmd'])[:70] == top)
        if len(dead) < 0.6 * len(done) and not (top_n >= 0.6 * len(done) and top_dead >= 0.5 * top_n):
            return ''
        cards = [t for t, _, _ in self.card_hist if el - t <= window + 30]
        gm = self.game_model
        advice = ' | '.join(x for x in (('STRATEGY: ' + self.strategy[:220]) if self.strategy else '', ('CORRECTIONS: ' + gm['FIXES'][:260]) if gm.get('FIXES') else '') if x)
        sc = [s for t, s in self.score_all if el - t <= window]
        score = f' The score readings in that time: {sc[0]} ... {sc[-1]}.' if len(sc) >= 2 else ''
        return ('YOUR ADVICE DID NOT HELP. '
                f'In the last {window:.0f} s the player made {len(done)} decisions: {len(dead)} changed nothing or almost nothing, and the input "{top}" was played {top_n} times ({top_dead} of them did nothing). '
                f'You wrote {len(cards)} card(s) in that time and the player is still stuck.{score}' + chr(10)
                + (f'The advice in force: {advice}' + chr(10) if advice else '')
                + 'Do not write the same advice again in other words. Either the player could not use it or it is wrong. Change your approach: '
                  '(1) doubt your own model first (is the player, the target or the goal what you say it is?); '
                  '(2) if the advice was right but vague, make it concrete: the exact input, where to aim, by what the target looks like, with one worked example from this screen; '
                  '(3) if the player followed it and it still failed, replace it with a different kind of target or input, or a small experiment to find out what works. '
                  'Say in WORKS or FAILS what you changed and why.')

    def _plan_images(self, el):
        frames = list(self.frames)
        now = frames[-1]
        chosen = []
        for age in (8.0, 3.0):
            older = [f for f in frames[:-1] if f[0] <= el - age + 0.6]
            if older and all(older[-1][0] != c[0] for c in chosen):
                chosen.append(older[-1])
        chosen.append(now)
        if COACH_OVERLAY:                                   # a copy of each picture with the player's inputs of the 3 s before it drawn on it
            entries = [(e['land'], e['ops']) for e in self._own_log() if e.get('ops') and e.get('land')]
            marked = []
            for t, im in chosen:
                c = im.copy()
                c.pic_box = _draw.pic_box(im)
                _draw.draw_trail(c, entries, t)
                marked.append((t, c))
            chosen = marked
        return chosen
