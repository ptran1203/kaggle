"""Build the replay bundle from saved runs: a folder with cases.json + img/ that the notebook reads.

    python -m replay build runs/kaggle_45/runs/grid_cross_1__cavebots runs/kaggle_44/runs/why_2__cavebots ...  [--per-game 12] [--out replay/bundle]
    python -m replay sheet [--game cavebots] [--start 0]        contact sheet with the case ids, to write replay/labels.json from

A case is one logged actor decision: the system prompt, the user text (brief + the coach's block + recent inputs: kept EXACTLY as logged = the fixed coach prompt) and the screenshot the
model saw, plus what the log says about it: the reply and the command that was played, and `avoid` / `avoid_keys` mined from it (the played click or key changed nothing). The expected outcome (hit boxes,
keys) is written by hand in replay/labels.json, keyed "<run folder>:<call index>" (see score.py for the fields)."""
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUNDLE = HERE / 'bundle'
LABELS = HERE / 'labels.json'
DEAD_RADIUS = 60                                     # same size as the agent's click-zone warning


def game_of(run_name):
    return run_name.split('__', 1)[-1]


def dead_inputs(cmd, result):
    """(boxes, keys) of a logged command that changed (almost) nothing: boxes around its pointer targets, and the keys of its first keyboard command."""
    from lv.core import parse_program
    if not (result == 'no visible change' or str(result).startswith('a tiny change')):
        return [], []
    ops = parse_program(cmd or '')
    pts = [op['xy'] for op in ops if op.get('xy') and op['op'] in ('click', 'clicks', 'move')]
    keyed = [op for op in ops if op['op'] in ('tap', 'hold') and (op.get('key') or op.get('keys'))]
    keys = list(keyed[0].get('keys') or [keyed[0]['key']]) if keyed else []
    return [[max(0, x - DEAD_RADIUS), max(0, y - DEAD_RADIUS), min(999, x + DEAD_RADIUS), min(999, y + DEAD_RADIUS)] for x, y in pts], keys


def spread(items, n):
    """n items spread evenly over the list."""
    if len(items) <= n:
        return list(items)
    return [items[round(k * (len(items) - 1) / (n - 1))] for k in range(n)] if n > 1 else items[:1]


def pick(items, n, is_dead):
    """About half of the cases are decisions whose logged input changed nothing (so `dead` has something to measure), the rest are spread over the game; the first
    few decisions are title screens and are skipped."""
    items = items[3:] or items
    dead = spread([x for x in items if is_dead(x)], n // 2)
    rest = spread([x for x in items if x not in dead], n - len(dead))
    return sorted(dead + rest, key=lambda x: x[0])


def build(run_dirs, out=BUNDLE, per_game=12):
    out = Path(out)
    shutil.rmtree(out, ignore_errors=True)
    (out / 'img').mkdir(parents=True)
    labels = json.loads(LABELS.read_text(encoding='utf-8')) if LABELS.exists() else {}
    systems, cases = {}, []
    for run in map(Path, run_dirs):
        data = json.loads((run / 'calls.json').read_text(encoding='utf-8'))
        notes = json.loads((run / 'coach_notes.json').read_text(encoding='utf-8')) if (run / 'coach_notes.json').exists() else {}
        trace = notes.get('trace') or []
        zf = zipfile.ZipFile(run / 'callimgs.zip')
        acts = [(i, c) for i, c in enumerate(data['calls']) if c['who'] == 'actor' and c['mode'] in ('see', 'line') and c.get('files')]
        def nearest(c):
            e = min(trace, key=lambda e: abs(e['t'] - c['t1']), default=None)
            return e if e and abs(e['t'] - c['t1']) <= 2.0 else None
        for i, c in pick(acts, per_game, lambda x: bool(nearest(x[1]) and any(dead_inputs(nearest(x[1])['cmd'], nearest(x[1])['result'])))):
            cid = f'{run.name}:{i}'
            imgs = []
            for f in c['files']:
                name = f'{run.name}__{f}'
                (out / 'img' / name).write_bytes(zf.read(f))
                imgs.append(name)
            h = hashlib.sha1(data['systems'][c['system']].encode()).hexdigest()[:8]
            systems[h] = data['systems'][c['system']]
            near = nearest(c)
            case = dict(id=cid, game=game_of(run.name), run=run.name, t=c['t0'], system=h, text=c['text'], images=imgs, logged_reply=c['reply'], logged_s=round(c['t1'] - c['t0'], 2),
                        logged_cmd=near['cmd'] if near else '', logged_result=near['result'] if near else '',
                        avoid=[], avoid_keys=[])
            if near:
                case['avoid'], case['avoid_keys'] = dead_inputs(near['cmd'], near['result'])
            exp = labels.get(cid, {})
            for k in ('hit', 'keys', 'kinds'):
                if exp.get(k):
                    case[k] = exp[k]
            case['avoid'] += exp.get('avoid', [])
            case['avoid_keys'] += exp.get('avoid_keys', [])
            if exp.get('note'):
                case['note'] = exp['note']
            cases.append(case)
    (out / 'cases.json').write_text(json.dumps(dict(systems=systems, cases=cases)), encoding='utf-8')
    print(f'{len(cases)} cases, {sum(1 for c in cases if c.get("hit") or c.get("keys") or c.get("kinds"))} with an expected outcome, {sum(1 for c in cases if c["avoid"] or c["avoid_keys"])} with dead inputs -> {out}')
    return cases


def load(bundle=BUNDLE):
    d = json.loads((Path(bundle) / 'cases.json').read_text(encoding='utf-8'))
    return d['systems'], d['cases']


def sheet(bundle=BUNDLE, game=None, start=0, n=12, out=None):
    """A contact sheet (4 x 3) of cases with their ids and the logged command, to read targets off the grid and fill labels.json."""
    from PIL import Image, ImageDraw
    _, cases = load(bundle)
    cases = [c for c in cases if not game or c['game'] == game][start:start + n]
    tw, th = 640, 440
    img = Image.new('RGB', (tw * 3, th * ((len(cases) + 2) // 3)), (20, 20, 20))
    d = ImageDraw.Draw(img)
    for k, c in enumerate(cases):
        im = Image.open(Path(bundle) / 'img' / c['images'][0]).convert('RGB')
        im.thumbnail((tw, th - 36))
        x, y = (k % 3) * tw, (k // 3) * th
        img.paste(im, (x, y + 36))
        d.text((x + 4, y + 4), c['id'], fill=(255, 230, 80))
        d.text((x + 4, y + 18), 'played: ' + (c['logged_cmd'] or '?')[:70], fill=(140, 220, 255))
    out = Path(out or Path.cwd() / 'sheet.png')
    img.save(out)
    print(out)
    return out
