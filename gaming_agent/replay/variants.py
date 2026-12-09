"""The SEE-prompt variants the replay compares. A variant = the instruction paragraph that ends the actor's system prompt + the grammar of line 1 + the token room for it.
Everything else (the game brief, the FIXED coach block, the recent inputs, the screenshot) is taken from the log unchanged, so only this paragraph differs.

Add a variant: append a Variant to VARIANTS. `kind` picks the grammar: plain (free SEE line up to `chars`), why (reason => command, no SEE), act (commands only), form (a named form of
lv/see_forms.py: the SAME instruction and grammar the agent uses for GGA_SEE_FORM=<name>, so what is replayed is what runs). Every form in see_forms.FORMS is a variant automatically."""
import re
from dataclasses import dataclass

from lv import actor as A
from lv import backend as B
from lv import see_forms as F

# new wording to compare against what the agent uses today
CHECK_FIRST = ('Reply with exactly two lines. SEE: at most 25 words, in this order: did your last input change the screen (yes, a little, or no); the ONE thing you go for and where it is '
               '(for what you will aim at, its position as two numbers from the grid); the ONE thing in your way, and where. If the last input changed nothing, your move must be a different kind of input or a different place. '
               'Use top, bottom, left and right, never north, south, east or west. ACT: ONE line of commands that does exactly what you said.')
GOAL_FIRST = ('Reply with exactly two lines. SEE: at most 20 words: what the score rule asks for right now, the ONE thing on the screen that serves it and where it is (for what you will aim at, two numbers from the grid). '
              'Use top, bottom, left and right, never north, south, east or west. ACT: ONE line of commands that does exactly what you said.')


@dataclass(frozen=True)
class Variant:
    name: str
    kind: str                 # plain | why | act | form
    instruction: str
    chars: int = 260          # plain: characters allowed in the SEE line
    tokens: int = 90          # extra tokens the SEE part may use on top of the command
    note: str = ''

    @property
    def lead(self):
        return F.FORMS[self.name].lead if self.kind == 'form' else ('ACT: ' if self.kind in ('why', 'act') else 'SEE: ')


VARIANTS = [
    Variant('base', 'plain', A._SEE_PLAIN, note='what the agent uses now (medium SEE, 20 words, two things)'),
    Variant('short', 'plain', A._SEE_LOW, chars=140, tokens=60, note='low effort: 15 words'),
    Variant('long', 'plain', A._SEE_HIGH, chars=600, tokens=240, note='high effort: plan, what matters, route'),
    Variant('why', 'why', A._WHY_TEXT, tokens=0, note='reason first, then " => command"'),
    Variant('check_first', 'plain', CHECK_FIRST, tokens=100, note='says first whether the last input worked'),
    Variant('goal_first', 'plain', GOAL_FIRST, note='starts from what the score rule asks'),
    Variant('act_only', 'act', 'Reply with ONE line of commands and nothing else.', tokens=0, note='no SEE line at all'),
]
VARIANTS += [Variant(n, 'form', f.instruction, tokens=f.tokens, note='lv/see_forms.py') for n, f in F.FORMS.items()]
BY_NAME = {v.name: v for v in VARIANTS}


def swap_instruction(system, new):
    """The instruction paragraph is the last thing in the actor's system prompt (it starts with 'Reply with'): replace it. Also uses the current name of the pointer command."""
    i = system.rfind('Reply with ')
    if i < 0:
        raise ValueError('no "Reply with" paragraph in this system prompt')
    return system[:i] + new


def modernise(system):
    """Logs from before the hover rename still say `move X Y [MS]`; the grammar only knows `hover`."""
    return re.sub(r'(?m)^(\s+)move X Y \[MS\](\s+)move the pointer', r'\1hover X Y [MS]\2put the pointer', system)


def game_shape(system):
    """keys / mouse / turn of the game, read back from the logged system prompt (the grammar is restricted the same way as in the run)."""
    m = re.search(r'Keys this game uses: (.*?)\. KEY stands', system)
    keys = m.group(1).split() if m else None
    return dict(keys=keys, mouse='click X Y' in system, turn='hold KEYS' not in system)


def grammar_for(v, shape):
    """GBNF for this variant and game."""
    act = B._build_plain(tuple(shape['keys']) if shape['keys'] else None, shape['mouse'], shape['turn'], v.chars)[0]
    if v.kind == 'act':
        return act
    if v.kind == 'why':
        why = B._why(act)
        return why.replace('root ::=', 'program ::=', 1) + 'root ::= program\n'
    tail = F.FORMS[v.name].tail if v.kind == 'form' else B.see_tail(v.chars)
    return act.replace('root ::=', 'program ::=', 1) + tail
