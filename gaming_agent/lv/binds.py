"""Command bindings: short names the coach defines in-game for the inputs a game needs, e.g.  fire x y = hold Mouse x y 400.

The coach writes `BIND: name p1 p2 = command; command` lines (p = parameter names that appear in the template). The actor then
has `name N N` as one more command (the grammar and the prompt list it) and parse_program expands it into the normal commands.
Nothing here knows any game: the coach builds the bindings from the brief and from what it saw.
"""
import os, re

MAX_BINDS = 10
ONLY = os.environ.get('GGA_BINDS_ONLY', '1') == '1'     # with 2+ bindings the actor plays only with them (+ click, wait, continue)
_NAME = re.compile(r'^[a-z][a-z0-9_]{1,11}$')
_PARAM = re.compile(r'^[a-z][a-z0-9]{0,3}$')


class Binds:
    def __init__(self):
        self.reset()

    def reset(self):
        self.items = {}                 # name -> (params, template)

    def only(self, turn=False):
        """True when the actor's commands are the bindings plus click / wait / continue (needs 2+ bindings; not in turn-based games)."""
        return ONLY and not turn and len(self.items) >= 2

    def sig(self):
        return tuple(sorted((n, tuple(p), t) for n, (p, t) in self.items.items()))

    def as_dict(self):
        return {n: {'params': p, 'template': t} for n, (p, t) in self.items.items()}

    def add(self, spec, parse, verbs):
        """spec = 'name p1 p2 = template'. parse(text) -> ops (the command parser, run on a sample to check the template).
        Returns True when the binding is new or changed."""
        left, eq, template = spec.partition('=')
        toks = re.sub(r'[(),]', ' ', left).split()
        template = template.strip().strip('`"\'')
        if not eq or not toks or not template:
            return False
        name, params = toks[0].lower(), [t.lower() for t in toks[1:]]
        if (not _NAME.match(name) or name in verbs or len(params) > 3 or len(set(params)) != len(params)
                or not all(_PARAM.match(p) for p in params)):
            return False
        if name not in self.items and len(self.items) >= MAX_BINDS:
            return False
        sample = self.expand_text(template, params, ['500'] * len(params))
        first = [w for w in re.split(r'[;|]', template) if w.strip()]
        if not first or any(re.sub(r'[,()=]', ' ', w).split()[0].lower().rstrip(':') not in verbs for w in first):
            return False                # templates are made of the normal commands only (no binding inside a binding)
        if not parse(sample):
            return False
        new = (params, template)
        changed = self.items.get(name) != new
        self.items[name] = new
        return changed

    @staticmethod
    def expand_text(template, params, args):
        if not params:
            return template
        table = dict(zip(params, args))
        return re.sub(r'\b(' + '|'.join(map(re.escape, params)) + r')\b', lambda m: table[m.group(1)], template)

    def expand(self, verb, args):
        """The command text for one use of a binding, or None when verb is not a binding. Missing arguments are 0."""
        if verb not in self.items:
            return None
        params, template = self.items[verb]
        nums = [a for a in args if re.match(r'^-?\d+(\.\d+)?$', a)]
        nums = (nums + ['0'] * len(params))[:len(params)]
        return self.expand_text(template, params, nums)

    def grammar(self):
        """(rule line for `bind`, or None). Each parameter is a number: a coordinate, or a duration when named ms*."""
        if not self.items:
            return None
        alts = []
        for n, (p, _) in sorted(self.items.items()):
            alts.append('"' + n + '"' + ''.join(' " " ' + ('[0-9]{1,4}' if q.startswith('ms') else 'coord') for q in p))
        return 'bind ::= ' + ' | '.join(alts)

    def prompt_rows(self):
        rows = []
        for n, (p, t) in sorted(self.items.items()):
            shown = t
            for q in p:
                shown = re.sub(r'\b' + re.escape(q) + r'\b', q.upper(), shown)
            rows.append('  ' + n + ''.join(' ' + q.upper() for q in p) + '  = ' + shown)
        return rows


BINDS = Binds()
