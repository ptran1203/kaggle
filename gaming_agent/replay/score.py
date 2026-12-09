"""Judge one reply against the expected outcome of its case. Pure functions, no model.

A case may carry an expectation (all optional):
  hit    [[x0, y0, x1, y1], ...]   boxes on the 0-999 grid: the first pointer command must land in one of them
  keys   ["ArrowLeft", ...]        the first keyboard command must use one of these keys
  kinds  ["wait", ...]             the first command may also be of one of these kinds (click, hover, drag, tap, hold, wait ...)
  avoid  [[x0, y0, x1, y1], ...]   boxes the first pointer command must NOT land in (mined from the log: inputs that changed nothing, plus hand-written ones)
  avoid_keys ["Escape"]            keys it must not use
`hit` is the share of replies that satisfy hit / keys / kinds; `dead` is the share that land in `avoid`. A reply with no valid command is neither."""
import re

KINDS = {'move': 'hover', 'clicks': 'click'}


def first_command(ops):
    """The command that decides the reply: the first one that is not a wait (a wait-only reply is judged as a wait)."""
    for op in ops:
        if op['op'] != 'wait':
            return op
    return ops[0] if ops else None


def inside(pt, boxes):
    return bool(pt) and any(b[0] <= pt[0] <= b[2] and b[1] <= pt[1] <= b[3] for b in boxes or [])


def judge(reply, expect=None):
    """-> dict(valid, kind, point, keys, hit, dead, see_chars); hit / dead are None when the case has no expectation of that kind."""
    from lv.core import parse_program
    ops = parse_program(reply or '')
    see = re.search(r'SEE:(.*?)(?:\nACT:|$)', reply or '', re.S)
    out = dict(valid=bool(ops), kind=None, point=None, keys=[], hit=None, dead=None, see_chars=len(see.group(1).strip()) if see else 0)
    cmd = first_command(ops)
    if cmd is None:
        out['hit'] = False if expect and any(expect.get(k) for k in ('hit', 'keys', 'kinds')) else None
        out['dead'] = None if not (expect and (expect.get('avoid') or expect.get('avoid_keys'))) else False
        return out
    out['kind'] = KINDS.get(cmd['op'], cmd['op'])
    out['point'] = cmd.get('xy')
    out['keys'] = list(cmd.get('keys') or ([cmd['key']] if cmd.get('key') else []))
    expect = expect or {}
    if any(expect.get(k) for k in ('hit', 'keys', 'kinds')):
        out['hit'] = bool((out['point'] and inside(out['point'], expect.get('hit')))
                          or (set(out['keys']) & set(expect.get('keys') or []))
                          or out['kind'] in (expect.get('kinds') or []))
    if expect.get('avoid') or expect.get('avoid_keys'):
        out['dead'] = bool(inside(out['point'], expect.get('avoid')) or (set(out['keys']) & set(expect.get('avoid_keys') or [])))
    return out


def summarise(rows):
    """rows: result rows (dicts with variant, judge fields, tokens, latency) -> per variant totals, best first (hit, then fewest dead)."""
    by = {}
    for r in rows:
        by.setdefault(r['variant'], []).append(r)

    def share(xs, key):
        xs = [x[key] for x in xs if x.get(key) is not None]
        return (sum(xs) / len(xs), len(xs)) if xs else (None, 0)
    out = []
    for name, xs in by.items():
        hit, n_hit = share(xs, 'hit')
        dead, n_dead = share(xs, 'dead')
        out.append(dict(variant=name, n=len(xs), valid=sum(x['valid'] for x in xs) / len(xs), hit=hit, n_hit=n_hit, dead=dead, n_dead=n_dead,
                        see_chars=sum(x['see_chars'] for x in xs) / len(xs), tokens=sum(x.get('tokens') or 0 for x in xs) / len(xs),
                        latency=sum(x.get('latency') or 0 for x in xs) / len(xs)))
    out.sort(key=lambda s: (-(s['hit'] if s['hit'] is not None else -1), s['dead'] if s['dead'] is not None else 9))
    return out
