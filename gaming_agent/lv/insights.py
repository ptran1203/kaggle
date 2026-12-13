"""GGA_INSIGHTS=1 and GGA_SCRATCHPAD=1: what the actor keeps in mind about a game, written by a background helper call (lv/judge.submit_job), never by the actor's own step.

INSIGHTS are rules that carry to a new board or a later moment ("when two same tiles sit in a row: dragging one toward the other merges them, because the score rose each time").
Every few settled inputs the helper reads them (with the referee's or the actor's verdicts when there are some, and what changed on screen) and the rules so far, and writes the list again:
a rule it keeps counts one more confirmation, a new one starts as a guess, one it leaves out is gone (it was contradicted or no longer supported). They replace the per-input block of
lv/learned.py. Rules the coach strategy already says are not shown twice, and the block says that where a rule disagrees with the strategy, the rule (checked in play) wins.
NOTES are facts about the CURRENT board that the actor will need again (where things are, what was tried there, counts, what is still unseen): a short scratchpad the helper rewrites as the
screen changes. Neither one gives advice: that stays with the coach.
Pure data (no imports from lv): tests/test_insights.py runs it alone.
"""
import os
import re

RULES_EVERY_S = 20.0         # least game seconds between two rule updates
RULES_MIN = 4                # settled inputs that must be new before the rules are looked at again
NOTES_EVERY_S = 6.0          # least seconds between two note updates
MAX_RULES, MAX_NOTES = 4, 8
SAME = 0.6                   # share of the shorter text's words that another text must repeat to count as saying the same

SYSTEM_RULES = (
    "You keep the notebook of a game-playing agent. You get its latest inputs (with a referee's verdict where there is one, and what changed on screen), the rules written so far, and the current screenshot. "
    "Write at most 4 general rules about how THIS game works that hold for a new board or a later moment, each as: when <situation>: <kind of input> -> <effect>, because <evidence>. "
    "Name KINDS of input (a drag to the right, a key, a click on a button), never exact coordinates or one board's layout. "
    "Keep a rule only while the inputs still support it, reword it if they refine it, leave it out if they contradict it; add a new one only if at least two inputs show it. "
    "An input repeated many times with no effect is a rule too: say which screen it was on and that another place or another kind of input is needed. "
    "Do not copy the coach's strategy. One rule per line, every line starting with RULE:")
SYSTEM_NOTES = (
    "You keep the scratchpad of a game-playing agent: what it has seen on the CURRENT board that it will need again soon (where things are and what they are, what was tried there, counts and resources, what is still unseen). "
    "You get the notes so far and the current screenshot. Reply with the whole updated list, at most 8 lines, newest first, every line starting with NOTE:. "
    "Add what the screenshot shows that is new and useful, correct what changed, drop what is no longer true (on a new board or level, start the list again). "
    "Short and concrete; say where in words of the screen (left, upper right, row 2) or in the grid units you were given. Facts only: no advice, no rules. If nothing changed, reply NOTE: same")


def on_rules():
    return os.environ.get('GGA_INSIGHTS', '0') == '1'


def on_notes():
    return os.environ.get('GGA_SCRATCHPAD', '0') == '1'      # (not GGA_NOTES: that is the coach's harness notes, lv/notes.py)


def words(s):
    return {w for w in re.findall(r'[a-z]+', (s or '').lower()) if len(w) > 2}


def same(a, b):
    wa, wb = words(a), words(b)
    return bool(wa and wb) and len(wa & wb) / min(len(wa), len(wb)) >= SAME


def _lines(reply, tag, limit, cut):
    out = []
    for m in re.finditer(r'^\s*' + tag + r':\s*(.+)$', reply or '', re.M | re.I):
        t = m.group(1).strip()
        if t and t not in out:
            out.append(t[:cut])
    return out[:limit]


def tagged(reply, tag):
    """The reply with the prefilled tag in front (a backend may return only what comes after the prefill)."""
    r = (reply or '').lstrip()
    return r if r.upper().startswith(tag) else tag + ' ' + r


def parse_rules(reply):
    """The rule lines of a helper reply (None when there are none: the rules stay as they are)."""
    return _lines(reply, 'RULE', MAX_RULES, 170) or None


def parse_notes(reply):
    """The note lines of a helper reply, None for 'NOTE: same' or a reply without any."""
    out = _lines(reply, 'NOTE', MAX_NOTES, 120)
    return None if not out or (len(out) == 1 and out[0].lower().startswith('same')) else out


class Memory:
    def __init__(self):
        self.rules = []              # {'text', 'n'}: n = how many updates in a row kept the rule
        self.notes = []              # lines, newest first
        self.rules_t = self.notes_t = -1e9          # game time of the last update asked
        self.seen = 0                # settled inputs already shown to a rule update

    def update_rules(self, lines):
        """The helper wrote the list again: a rule it kept is one more confirmation, a new one starts at 1, one it left out is dropped."""
        if not lines:
            return
        old, new = self.rules, []
        for t in lines:
            hit = next((r for r in old if same(r['text'], t)), None)
            new.append({'text': t, 'n': hit['n'] + 1 if hit else 1})
        self.rules = sorted(new, key=lambda r: -r['n'])[:MAX_RULES]

    def update_notes(self, lines):
        if lines:
            self.notes = list(lines)

    def rules_text(self, strategy='', coach=False):
        """The block for the prompt ('' when there is nothing): rules the coach's strategy already says are left out, and the rest wins over the strategy where they disagree."""
        sent = [s for s in re.split(r'[.;\n]+', strategy or '') if s.strip()]
        show = [r for r in self.rules if not any(same(r['text'], s) for s in sent)]
        if not show:
            return ''
        out = ['What you have learned about this game (checked in play; where one of these disagrees with the coach strategy, trust it):']
        out += [f"  {'confirmed x%d' % r['n'] if r['n'] >= 2 else 'guess'}: {r['text']}" for r in show]
        if coach:
            out.append('If a rule above contradicts a rule in your STRATEGY, rewrite that strategy rule: the rules above were seen in play, the strategy was advice.')
        return '\n'.join(out)

    def notes_text(self):
        if not self.notes:
            return ''
        return 'What you have seen on this board (newest first; facts about now, not advice; trust the screenshot where it differs):\n' + '\n'.join('  - ' + n for n in self.notes)
