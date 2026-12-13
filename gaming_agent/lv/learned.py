"""The actor's memory of its own verdicts (per game, cleared with the rest of the game state).

The slow form makes the model judge its previous input: "DID <input> -> good|bad|no change: <evidence>". The model's own words for the input are not trusted (it often names one
it did not play), so the verdict is attached to the input the harness really played just before that reply. A verdict is then checked against the screen: "good" while the screen
showed no visible change counts as no change. The block built from this lists, for the actor and the coach, which inputs were bad or did nothing and which worked, so an input
that failed three times is not tried again ten minutes later, after it left the short list of last inputs.
The model's own "good" is not trusted by itself: a score reading that fell across the input turns it into bad, and a "good" with no score reading around it counts half, so one unverified claim
never reaches the "worked" list. (Readings come from the coach's SCORE field, about every 30 s: they catch inputs followed by a falling score, not a score that rises on its own, like survival time.)
Pure data, no imports from lv: tests/test_learned.py runs it alone.
"""
import re

WAIT_S = 45     # a verdict waits this long for a score reading after its input before it counts without one

VERDICT = re.compile(r'\bDID\b.*?->\s*(good|bad|no change)\s*:\s*(.*?)(?:\s*\|\s*GO\b|$)', re.I)


def parse_verdict(said):
    """('good'|'bad'|'none', evidence) from a SEE line that has a DID part, else None."""
    m = VERDICT.search(said or '')
    if not m:
        return None
    v = m.group(1).lower()
    return ('none' if v == 'no change' else v), m.group(2).strip()[:90]


def key(cmd):
    """Inputs that differ only a little in position count as one: numbers are rounded to 50."""
    return re.sub(r'\d+', lambda m: str(int(round(int(m.group()) / 50.0)) * 50), cmd or '').strip()


def number(text):
    m = re.search(r'-?\d[\d,]*\.?\d*', str(text or ''))
    try:
        return float(m.group().replace(',', '')) if m else None
    except ValueError:
        return None


def trend(t, scores):
    """'fell' | 'rose' | 'flat' from the last reading at or before t and the first one after it; None without both."""
    nums = [(a, number(b)) for a, b in scores]
    before = [v for a, v in nums if a <= t and v is not None]
    after = [v for a, v in nums if a > t and v is not None]
    if not before or not after:
        return None
    return 'fell' if after[0] < before[-1] else 'rose' if after[0] > before[-1] else 'flat'


class Learned:
    def __init__(self):
        self.rows = {}          # key -> {'good': n, 'bad': n, 'none': n, 'cmd': newest command, 'why': newest evidence}; good counts 1 with a score that did not fall, 0.5 without a reading

    def settle(self, entries, scores=(), now=0.0):
        """Count every log entry that has a verdict and a measured result, once. Without a score reading around it an entry waits WAIT_S for one."""
        for e in entries:
            v = e.get('verdict')
            if not v or e.get('counted') or e.get('change') is None:
                continue
            at = e.get('land', e.get('t', 0.0))
            tr = trend(at, scores)
            if tr is None and now - at < WAIT_S:
                continue
            e['counted'] = True
            kind, why = v
            weight = 1.0
            if kind == 'good':
                if e.get('result') == 'no visible change':
                    kind = 'none'                               # it said good, the screen did not move: do not teach it a lie
                elif tr == 'fell':
                    kind, why = 'bad', 'score fell after it (' + why[:50] + ')'
                elif tr is None:
                    weight = 0.5                                # no reading to check it against
            r = self.rows.setdefault(key(e['cmd']), {'good': 0, 'bad': 0, 'none': 0})
            r[kind] += weight
            r['cmd'], r['why'] = e['cmd'][:60], why

    def text(self, each=3):
        """The block for the prompt: the worst inputs first, then the ones that worked. '' while nothing is known."""
        bad = sorted((r for r in self.rows.values() if r['bad'] + r['none'] > r['good']), key=lambda r: -(r['bad'] + r['none']))[:each]
        good = sorted((r for r in self.rows.values() if r['good'] >= 1 and r['good'] >= r['bad'] + r['none']), key=lambda r: -r['good'])[:each]
        if not (bad or good):
            return ''
        out = ['What you learned in this game (your own verdicts on your inputs, checked against the screen and the score; do not repeat what failed):']
        for r in bad:
            n = r['bad'] + r['none']
            out.append(f"  {r['cmd']}: {'bad' if r['bad'] >= r['none'] else 'no effect'} x{n:g}" + (f" (and good x{r['good']:g})" if r['good'] else '') + f" - {r['why']}")
        for r in good:
            out.append(f"  {r['cmd']}: worked x{r['good']:g} - {r['why']}")
        return '\n'.join(out)
