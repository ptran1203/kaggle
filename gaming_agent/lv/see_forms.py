"""The forms of the actor's medium SEE line. GGA_SEE_FORM=<name> picks one; empty = the plain two-line form (SEE: free text, ACT: commands) in actor.py.

A form is the instruction paragraph that ends the actor's system prompt, the grammar tail that forces its shape, the extra tokens it may use, and the lead the reply starts with
("SEE: " is already in the prompt when the model starts writing; the why forms start with "ACT: " instead). Low and high effort always use the plain forms.
Pure data: no imports from lv, so backend.py, actor.py and the replay experiment (replay/variants.py) can all read it.

What each form is meant to change (hypotheses to test, from the cavebots / blarglike logs: clicks land 50-80 units off the target and snap to round numbers like 500; the model
repeats inputs that did nothing; it reads a button from the brief that is no longer on screen; reasons written before the command helped most in the replay):
  options      write 2-3 candidates with cost and gain, pick one            (more deliberate, longer)
  why_chain    reason first, then up to 3 commands                          (keeps the reason, restores fixed sequences that why_2's one-step limit removed)
  locate       box of numbers for me and for the goal, then the move        (aim: a range between + marks instead of one guessed round number; navigation: a direction from two boxes)
  screen_first only what is visible; things named by the brief but not on screen are gone  (stops clicking a PLAY button that left the screen)
  plan2        state, then the next two steps, act on the first             (look ahead in multi-step games: dig then build)
  rule_first   name the coach/brief rule that applies, then the target      (the actor barely overlaps with the coach block: makes it read it)
  slow         for slow and turn-based games (GGA_SLOW_FORM=slow): DID <last input> -> good|bad: was <goal before>, now <goal now> (or no change: ...), then GO / BLOCK placed relative to the player ("left of me", optional "about 60 degrees") when there is one, then SO
  decide       ONE goal and ONE blocker by direction word (numbers only as "at X Y" for what it clicks or aims at), then the move   (the plain form let the model list five things with coordinates; a LAST moved/nothing field was dropped: the model said moved 89% of the time)"""
import os
from dataclasses import dataclass

TEXT = "[a-zA-Z0-9 ,.:'()/%+-]"          # free text inside a field: no | ; = > so the fields and the command separators stay unambiguous
GRID = ('Use top, bottom, left and right, never north, south, east or west. If an earlier input changed nothing, or the same input was tried two or more times with little change, '
        'choose a different kind of input or a different place.')


@dataclass(frozen=True)
class Form:
    instruction: str
    tail: str                 # GBNF appended to the command grammar (its root rule is renamed `program`); must define `root`
    tokens: int               # extra tokens on top of the command
    lead: str = 'SEE: '       # how the reply starts (what the prompt already contains)


def _tail(*rules):
    return ''.join(r + '\n' for r in rules)

# decide: the token budget is GGA_SEE_TOKENS (backend.py reads the same setting); the word limits told to the model follow from it, so a bigger budget lets it write more
DECIDE_TOKENS = int(os.environ.get('GGA_SEE_TOKENS') or 80)
DECIDE_THING_WORDS = max(3, DECIDE_TOKENS // 16)      # 80 tokens -> 5 words for GO and for BLOCK
DECIDE_SO_WORDS = max(8, DECIDE_TOKENS // 5)          # 80 tokens -> 16 words for SO

# slow: the form for slow and turn-based games (GGA_SLOW_FORM=slow, used instead of GGA_SEE_FORM there). Its token budget is GGA_SLOW_TOKENS; the word limits follow from it like in decide
SLOW_TOKENS = int(os.environ.get('GGA_SLOW_TOKENS') or 160)
SLOW_DID_WORDS = max(6, SLOW_TOKENS // 9)             # 160 tokens -> 17 words for the whole DID part (the input, then the verdict and its was / now evidence)
SLOW_THING_WORDS = max(3, SLOW_TOKENS // 28)          # -> 5 words for GO and for BLOCK
SLOW_SO_WORDS = max(8, SLOW_TOKENS // 9)              # -> 15 words for SO
_SIDES = '"above-left" | "above-right" | "below-left" | "below-right" | "above" | "below" | "left" | "right"'
_PLACES = '"top-left" | "top-right" | "bottom-left" | "bottom-right" | "top" | "bottom" | "left" | "right" | "centre"'


FORMS = {
    'options': Form(
        'Reply with exactly two lines. Line 1 has three parts: "SEE: <state, few words> | OPTIONS: <2 or 3 candidate targets or actions, each one thing with its cost and its gain, separated by ;> | PICK: <one of them>, because <the reason, tied to the score rule or to a risk>". '
        'For what you will aim at, give its position as two numbers from the grid. ' + GRID.replace('choose a different kind of input or a different place', 'one option must be a different kind of input') + ' '
        'Line 2: "ACT: <ONE line of commands that moves toward the pick>".',
        _tail('root ::= seen "\\n" "ACT: " program', 'seen ::= state " | OPTIONS: " opts " | PICK: " pick',
              "state ::= " + TEXT + "{1,100}", "opts ::= [a-zA-Z0-9 ,.:;'()/%+-]{1,220}", "pick ::= " + TEXT + "{1,160}"), 150),

    'why_chain': Form(
        'Reply with ONE line in the form "ACT: <reason> => <commands>". The reason comes first, at most 20 words: the thing you go for or avoid, where it is (top, bottom, left, right; for what you click or aim at, also its position as two numbers from the grid), '
        'and what the commands will change. Then " => " and the commands: ONE command, or up to 3 joined by ";" only for a fixed sequence that runs in order (a menu, a combo). ' + GRID + ' '
        'Example of the form: ACT: the object coming from the top will hit me, so I step away to the left => hold KEY1 300',
        _tail('root ::= reason " => " program', "reason ::= " + TEXT + "{1,140}"), 60, lead='ACT: '),

    'locate': Form(
        'Reply with exactly two lines. Line 1 starts with SEE: and has three parts in this order: "ME: <where the thing you control is, as a box of grid numbers: x low-high, y low-high; none if you only use the pointer> | '
        'GOAL: <the ONE thing you go for, by its look> at <its box of grid numbers: x low-high, y low-high> | MOVE: <which way and how far from ME to GOAL in grid units, or the point you click>". '
        'Read each box from the + marks around the thing: the low and high numbers are the marks just before and just after its edges. ' + GRID + ' '
        'Line 2: "ACT: <ONE line of commands that does exactly that move>".',
        _tail('root ::= "ME: " me " | GOAL: " goal " | MOVE: " mv "\\n" "ACT: " program', 'me ::= "none" | box', 'goal ::= text " at " box', 'mv ::= text',
              'box ::= "x " num "-" num ", y " num "-" num', "text ::= " + TEXT + "{1,70}", 'num ::= [0-9]{1,3}'), 110),

    'screen_first': Form(
        'Reply with exactly two lines. SEE: only what is visible in the screenshot right now and matters: the ONE thing you go for and where it is (for what you will aim at, two numbers from the grid), then the ONE thing that blocks or hurts you and where. '
        'The brief and your recent inputs may name a button, menu or object that is no longer on the screen: if you cannot see it in this screenshot it is gone, so do not mention it and do not click for it. ' + GRID + ' '
        'ACT: ONE line of commands that does exactly what you said.',
        _tail('root ::= seen "\\n" "ACT: " program', "seen ::= " + TEXT + "{1,220}"), 100),

    'plan2': Form(
        'Reply with exactly two lines. Line 1 has two parts: "SEE: <the state, few words, and where the thing you go for is (two numbers from the grid)> | PLAN: <the next two steps in order: first ..., then ...>". '
        + GRID + ' Line 2: "ACT: <ONE line of commands that does the FIRST step only>"; chain the second step after it with ";" only when the two are a fixed sequence that runs in order.',
        _tail('root ::= seen "\\n" "ACT: " program', 'seen ::= state " | PLAN: " plan', "state ::= " + TEXT + "{1,110}", "plan ::= " + TEXT + "{1,150}"), 120),

    'rule_first': Form(
        'Reply with exactly two lines. Line 1 has two parts: "SEE: RULE: <the rule or fact from the brief or from your coach that matters most right now, in at most 8 words, or none> | '
        'NOW: <the ONE thing on the screen you act on, where it is (for what you will aim at, two numbers from the grid), and the move>". ' + GRID + ' '
        'Line 2: "ACT: <ONE line of commands that does exactly that move>".',
        _tail('root ::= "RULE: " rule " | NOW: " now "\\n" "ACT: " program', "rule ::= " + TEXT + "{1,80}", "now ::= " + TEXT + "{1,150}"), 100),
    'decide': Form(
        'Reply with exactly two lines. Line 1 starts with SEE: and has three parts in this order: "GO <the ONE thing you go for, by its look> <where: top, bottom, left, right, top-left, top-right, bottom-left, bottom-right or centre> | '
        'BLOCK <the ONE thing that blocks or hurts you, by its look, then where, or none> | SO <your move>, because <what it changes>". '
        'Keep it short: the thing in GO and in BLOCK at most %d words each, SO at most %d words. ' % (DECIDE_THING_WORDS, DECIDE_SO_WORDS) +
        'Do not list what is on the screen. Write no numbers, except when you will click or aim at something (or must say where a blocker is to click around it): then add " at X Y" (two numbers from the grid) right after its place. '
        'If your recent inputs say the newest one changed nothing, SO must be a different kind of input. ' + GRID + ' Line 2: "ACT: <ONE line of commands that does exactly that move>".',
        _tail('root ::= "GO " go " | BLOCK " blk " | SO " so "\\n" "ACT: " program', 'go ::= what " " where aim', 'blk ::= "none" | what " " where aim',
              "what ::= [a-zA-Z '-]{1,%d}" % (DECIDE_THING_WORDS * 8), 'where ::= "top-left" | "top-right" | "bottom-left" | "bottom-right" | "top" | "bottom" | "left" | "right" | "centre"',
              'aim ::= (" at " num " " num)?', "so ::= [a-zA-Z ,.'()/%%+-]{1,%d}" % int(DECIDE_SO_WORDS * 6.25), 'num ::= [0-9]{1,3}'), DECIDE_TOKENS),
    'slow': Form(
        'Reply with exactly two lines. Line 1 starts with SEE: and has four parts in this order: "DID <your previous input, in a few words> -> good: was <your goal as it looked in the previous screenshot>, now <your goal as it looks now> | bad: was <...>, now <...> | no change: <what stayed the same>. '
        'GO <the ONE thing you go for, by its look> <where> | BLOCK <the ONE thing that blocks or hurts you, by its look, then where, or none> | SO <your move>, because <what it changes>". '
        'Judge your previous input by comparing this screenshot with your previous one (when you have it) and your goal. good only if the was / now pair shows your goal got closer or you gained something; bad if it took you away from the goal, toward a blocker, or lost something; no change if nothing about your goal differs. Things that happen without any input (a timer counting, energy refilling, animation) are never evidence. Do not write good because you hoped it would work. If you have no previous input yet, write DID none -> no change: start. '
        'Where: if a character you control (the player) is on the screen, say where each thing is relative to it: left of me, right of me, above me, below me, above-left of me, above-right of me, below-left of me or below-right of me; '
        'add " about N degrees" (0 = right of me, 90 = above me, 180 = left of me, 270 = below me) only when you can judge the angle. If no character is on the screen, say where on the screen: top, bottom, left, right, top-left, top-right, bottom-left, bottom-right or centre. '
        'Keep it short: DID at most %d words, the thing in GO and in BLOCK at most %d words each, SO at most %d words. Do not list what is on the screen. Write no numbers, except degrees, and when you will click or aim at something (or must say where a blocker is to click around it): then add " at X Y" (two numbers from the grid) right after its place. '
        'If DID says bad or no change, SO must be a different kind of input. ' % (SLOW_DID_WORDS, SLOW_THING_WORDS, SLOW_SO_WORDS) + GRID + ' Line 2: "ACT: <ONE line of commands that does exactly that move>".',
        _tail('root ::= "DID " did " | GO " go " | BLOCK " blk " | SO " so "\\n" "ACT: " program', 'did ::= itxt " -> " (("good" | "bad") ": was " dtxt ", now " dtxt | "no change: " dtxt)', "itxt ::= [a-zA-Z0-9 ,.'()/%%+-]{1,%d}" % (SLOW_DID_WORDS * 2), "dtxt ::= [a-zA-Z0-9 .'()/%%+-]{1,%d}" % (SLOW_DID_WORDS * 3),
              'go ::= what " " where aim', 'blk ::= "none" | what " " where aim', "what ::= [a-zA-Z '-]{1,%d}" % (SLOW_THING_WORDS * 8),
              'where ::= rel | scr', 'rel ::= side " of me" deg?', 'side ::= ' + _SIDES, 'deg ::= " about " num " degrees"', 'scr ::= ' + _PLACES,
              'aim ::= (" at " num " " num)?', "so ::= [a-zA-Z ,.'()/%%+-]{1,%d}" % int(SLOW_SO_WORDS * 6.25), 'num ::= [0-9]{1,3}'), SLOW_TOKENS),
    'v2fields': Form(
        'Reply with exactly two lines. Line 1 (the reply starts right after "SEE: ", do not write SEE again) has six fields in this order, separated by "; ": '
        'SCREEN <play, menu, over or stuck>; ME <how the player looks and where it is, as x and y from the grid, or not found>; GOAL <the ONE thing you go for, where (x and y), and the direction and distance from ME, for example up-right about 110>; '
        'HURT <the ONE thing that hurts or blocks you, where (x and y), closing or static, or none>; SO <your move>; EXPECT <what should change in the next screenshot, for example GOAL distance shrinks>. '
        'Use ~ for a direction or distance you are guessing. ' + GRID + ' If SCREEN is not play, ACT is the input that restarts or advances. If ME is not found, ACT is a small probe, not a normal move. '
        'Line 2: "ACT: <ONE line of commands that does exactly what SO said>".',
        _tail('root ::= "SCREEN " scr "; ME " ft "; GOAL " ft "; HURT " ft "; SO " ft "; EXPECT " ft "\\n" "ACT: " program', 'scr ::= "play" | "menu" | "over" | "stuck"',
              "ft ::= [a-zA-Z0-9 ,.:'()/%+@~-]{1,70}"), 170),
}


def get(name):
    """The form for GGA_SEE_FORM (None for the plain form). An unknown name is an error: a typo must not silently run the plain form."""
    if not name:
        return None
    if name not in FORMS:
        raise ValueError(f'GGA_SEE_FORM={name!r} is not one of {sorted(FORMS)}')
    return FORMS[name]
