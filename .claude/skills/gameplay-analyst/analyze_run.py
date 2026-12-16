"""Evidence report for ONE saved run of the gaming agent (a folder with steps.js, calls.json, coach_notes.json, ...).

    python analyze_run.py <run_dir>                      # the full report (text, no images)
    python analyze_run.py <run_dir> --frames 26 28 140   # also extract the frame nearest to each game time (s) into <scratch>/frames_<run>/
    python analyze_run.py <run_dir> --call-images 12     # extract the images of actor/coach call #12 (index in calls.json)
Run with `python -I`. Reads only; writes images to the scratch folder (--out, default: a temp folder) and prints their paths.
"""
import argparse, collections, json, re, statistics, sys, tempfile, zipfile
from pathlib import Path

STOP = set('the a an and or to of in on at is it for with that this be as are you your from by not no do does when if then so but all any one two'.split())


def words(text):
    return {w for w in re.findall(r'[a-z]{3,}', (text or '').lower()) if w not in STOP}


def load(run):
    out = {}
    s = (run / 'steps.js').read_text(encoding='utf-8', errors='replace')
    out['steps'] = json.loads(re.search(r'const STEPS=(\[.*?\]);\n', s, re.S).group(1))
    for name in ('calls', 'coach_notes', 'result', 'config', 'timings'):
        f = run / f'{name}.json'
        out[name] = json.loads(f.read_text(encoding='utf-8', errors='replace')) if f.exists() else {}
    out['calls'] = (out['calls'] or {}).get('calls', [])
    return out


def act_line(reply):
    m = re.search(r'ACT:\s*(.*)', reply or '')
    return m.group(1).strip() if m else ''


def norm_cmd(cmd):
    parts = [p.strip() for p in re.sub(r'^\[[^\]]*\]\s*', '', cmd or '').split(';') if p.strip()]
    while len(parts) > 1 and parts[-1].startswith('wait'):
        parts.pop()
    out = '; '.join(parts)
    out = re.sub(r'\b(\d{4,})\b', lambda m: '3000' if int(m.group(1)) > 3000 else m.group(1), out)   # the parser clamps holds and waits to 3000 ms
    return re.sub(r'\b(tap \S+) 1\b', r'\1', out)                                                    # 'tap Space 1' is played and logged as 'tap Space'


def section(title):
    print('\n' + '=' * 8 + ' ' + title)


def header(d, run):
    r, cfg = d['result'], d['config']
    section('RUN')
    print(f"{run.name}: game={r.get('game')} score={r.get('score')} raw_best={r.get('raw_best')} pace_class={r.get('pace_class')} minutes={r.get('minutes')}")
    if cfg:
        print('config:', json.dumps({k: v for k, v in cfg.items() if v not in ('', None)})[:900])
    steps = d['steps']
    modes = collections.Counter((s.get('meta') or {}).get('mode') for s in steps if (s.get('meta') or {}).get('mode'))
    print(f"{len(steps)} ticks, decisions by mode: {dict(modes)}")


def score_timeline(d):
    section('SCORE over game time (raw readings; the last value of each 20 s window)')
    pts = [(s['t'], s['score']) for s in d['steps'] if isinstance(s.get('score'), (int, float))]
    if not pts:
        print('no score readings')
        return
    win = collections.OrderedDict()
    for t, v in pts:
        win[int(t // 20) * 20] = v
    print('  '.join(f'{t}s:{v:g}' for t, v in win.items()))
    drops = [(t, a, b) for (t, a), (_, b) in zip(pts, pts[1:]) if b < a - 1e-9]
    print('score DROPS (a new life / restart / reset?):', [(round(t), a, b) for t, a, b in drops][:10] or 'none')
    flat, start, last = [], pts[0][0], pts[0][1]
    for t, v in pts[1:]:
        if v != last:
            if t - start >= 30:
                flat.append((round(start), round(t)))
            start, last = t, v
    if pts[-1][0] - start >= 30:
        flat.append((round(start), round(pts[-1][0])))
    print('flat stretches >= 30 s (score did not move):', flat or 'none')


def latency(d):
    section('LATENCY (how late are the inputs)')
    for who, mode in (('actor', 'see'), ('actor', 'line'), ('coach', 'plan')):
        x = [c['t1'] - c['t0'] for c in d['calls'] if c.get('mode') == mode]
        if x:
            q = sorted(x)
            print(f"{who} calls ({mode}): n={len(x)} mean={statistics.mean(x):.1f}s median={statistics.median(x):.1f}s p90={q[int(0.9 * (len(q) - 1))]:.1f}s max={max(x):.1f}s")
    st = [s['stale'] for s in d['steps'] if isinstance(s.get('stale'), (int, float))]
    if st:
        big = [round(s['t']) for s in d['steps'] if isinstance(s.get('stale'), (int, float)) and s['stale'] >= 30]
        print(f"'stale' = % of the screen that changed while the agent thought (not seconds): mean={statistics.mean(st):.1f}% max={max(st):.0f}%; ticks with >= 30% (a scene change such as menu <-> battle): {big[:12] or 'none'}")
    plans = [c for c in d['calls'] if c.get('mode') == 'plan']
    if plans:
        print('coach cards (asked -> reply back):', ', '.join(f"{c['t0']:.0f}->{c['t1']:.0f}s" for c in plans))


def coach(d):
    section('COACH cards: what it wrote and when the player could first use it (a line is shown only when it changed from the previous card)')
    plans = [c for c in d['calls'] if c.get('mode') == 'plan']
    prev = {}
    for i, c in enumerate(plans):
        rep = c.get('reply') or ''
        think = ''
        if rep.startswith('THINK:'):
            think, _, rep = rep.partition('\nGAME:')
            rep = 'GAME:' + rep
        lines = {m.group(1): m.group(2).strip() for m in re.finditer(r'^(GAME|CONTROLS|OBJECTS|PACE|MOVE|WORKS|FAILS|STRATEGY|START|AVOID|NEXT):\s*(.*)$', rep, re.M)}
        print(f"--- card {i}: asked at {c['t0']:.0f}s, back at {c['t1']:.0f}s (the screen it saw is {c['t1'] - c['t0']:.0f}s old when it lands)")
        for k in ('GAME', 'START', 'STRATEGY', 'AVOID', 'OBJECTS', 'PACE', 'WORKS', 'FAILS'):
            if k in lines and lines[k] != prev.get(k):           # only what changed since the previous card
                print(f"   {k}: {lines[k][:230]}")
        prev = lines
    n = d['coach_notes'] or {}
    if n.get('strategies'):
        print('strategy versions:', [(round(s.get('t', 0)), (s.get('text') or '')[:70]) for s in n['strategies']][:12])
    if n.get('journal'):
        print('journal (lessons):', [str(j)[:120] for j in n['journal']][:8])


def actor(d):
    section('ACTOR: does the reply follow the coach, and is the played command the reply?')
    plans = [c for c in d['calls'] if c.get('mode') == 'plan']
    final = {}
    for c in plans:                              # the coach lines in force at each moment = the latest card back so far
        for m in re.finditer(r'^(STRATEGY|AVOID|START):\s*(.*)$', c.get('reply') or '', re.M):
            if m.group(2).strip().lower() not in ('unchanged', 'none', '?'):
                final.setdefault(c['t1'], {})[m.group(1)] = m.group(2)
    rows, mism = [], []
    for s in d['steps']:
        m = s.get('meta') or {}
        if not m.get('cmd') or not m.get('mode', '').startswith('act'):
            continue
        reply = m.get('reply') or ''
        see = re.search(r'SEE:\s*(.*?)(?:\nACT:|$)', reply, re.S)
        see = see.group(1) if see else ''
        inforce = {}
        for t1 in sorted(final):
            if t1 <= s['t']:
                inforce.update(final[t1])
        rule_words = words(inforce.get('STRATEGY', '') + ' ' + inforce.get('AVOID', ''))
        ov = len(rule_words & words(see)) / len(rule_words) if rule_words else None
        rows.append((s['t'], ov, see))
        if act_line(reply) and norm_cmd(act_line(reply)) != norm_cmd(m['cmd']):
            mism.append((s['t'], act_line(reply), m['cmd']))
    with_rules = [r for r in rows if r[1] is not None]
    if with_rules:
        mean = statistics.mean(r[1] for r in with_rules)
        print(f"SEE lines sharing words with the coach's STRATEGY/AVOID in force: mean overlap {mean:.0%} over {len(with_rules)} decisions (low = the actor ignores the coach, or the coach writes things the actor cannot match)")
        for t, ov, see in sorted(with_rules, key=lambda r: r[1])[:3]:
            print(f"   lowest overlap {ov:.0%} at {t:.0f}s: {see[:170]}")
    else:
        print('no coach STRATEGY/AVOID in force during any decision (coach too late or never wrote one)')
    first_rule = min(final) if final else None
    print('first coach card back at:', f'{first_rule:.0f}s' if first_rule else 'never', '| decisions before it:', sum(1 for r in rows if first_rule is None or r[0] < first_rule))
    print(f"played command differs from the reply's ACT line in {len(mism)} of {len(rows)} decisions (trailing waits, the 3000 ms clamp and 'tap X 1' are ignored; what is left is prose replies and real differences)")
    for t, a, p in mism[:4]:
        print(f"   {t:.0f}s reply: {a[:80]} | played: {p[:80]}")
    cmds = [norm_cmd((s.get('meta') or {}).get('cmd')) for s in d['steps'] if (s.get('meta') or {}).get('cmd')]
    runs, cur = [], 1
    for a, b in zip(cmds, cmds[1:]):
        cur = cur + 1 if a == b else 1
        if cur == 3:
            runs.append(b[:60])
    print('same command 3+ times in a row:', collections.Counter(runs).most_common(4) or 'none')
    empty = sum(1 for s in d['steps'] if str((s.get('meta') or {}).get('mode', '')).endswith('empty'))
    print('empty / unparseable replies:', empty)


def extract(run, kind, names, out):
    z = run / ('frames.zip' if kind == 'frames' else 'callimgs.zip')
    if not z.exists():
        print('missing', z)
        return
    dest = Path(out or tempfile.gettempdir()) / f'{kind}_{run.name}'
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(z) as zf:
        for n in names:
            if n in zf.namelist():
                zf.extract(n, dest)
                print(dest / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--frames', nargs='*', type=float, help='game times (s) whose nearest frame to extract')
    ap.add_argument('--call-images', type=int, help='index of a call in calls.json')
    ap.add_argument('--out')
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')           # model text has arrows, dashes and the like; a Windows console would crash on them
    run = Path(a.run)
    d = load(run)
    if a.frames is not None and not a.call_images:
        section('FRAMES')
        steps = d['steps']
        extract(run, 'frames', [f"{min(steps, key=lambda s: abs(s['t'] - t))['n']:05d}.jpg" for t in a.frames], a.out)
        return
    if a.call_images is not None:
        section(f'IMAGES OF CALL {a.call_images}')
        c = d['calls'][a.call_images]
        print(c['mode'], c['who'], f"{c['t0']:.1f}-{c['t1']:.1f}s", '\nPROMPT:', c['text'][-1500:], '\nREPLY:', c['reply'][:800])
        extract(run, 'call-images', c.get('files') or [], a.out)
        return
    header(d, run)
    score_timeline(d)
    latency(d)
    coach(d)
    actor(d)


if __name__ == '__main__':
    main()
