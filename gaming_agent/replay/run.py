"""Run every SEE variant over the bundle's cases on the model server and score the replies against the expected outcomes.

Notebook (Kaggle; the code dataset is attached and on sys.path, as in the experiment notebook):
    from lv import kserver
    kserver.start_server()                                       # Inkling-2-Mini on llama.cpp
    from replay import run
    run.main(code / 'replay' / 'bundle')                         # all variants; or variants=['base', 'options'], games=['cavebots'], limit=20
Output in /kaggle/working/replay/: results.jsonl (one row per case x variant, resumable) and summary.md.
Locally, no model needed:  python -m replay report <results.jsonl>

Only the SEE paragraph changes between variants (variants.py); brief, coach block, recent inputs and the screenshot are the logged ones."""
import base64
import json
import time
from pathlib import Path

from replay import cases as C
from replay import score as S
from replay import variants as V

MD_COLS = ('variant', 'n', 'valid', 'hit', 'dead', 'see_chars', 'tokens', 'latency')


def _pct(x):
    return '-' if x is None else f'{100 * x:.0f}%'


def table(rows, title):
    """Markdown table: one line per variant, best first. `hit` over the cases with an expected outcome, `dead` over the cases with dead zones."""
    lines = [f'### {title}', '', '| variant | replies | valid | hit | dead | SEE chars | tokens | s/call |', '|---|---|---|---|---|---|---|---|']
    for s in S.summarise(rows):
        lines.append(f"| {s['variant']} | {s['n']} | {_pct(s['valid'])} | {_pct(s['hit'])} ({s['n_hit']}) | {_pct(s['dead'])} ({s['n_dead']}) | {s['see_chars']:.0f} | {s['tokens']:.0f} | {s['latency']:.2f} |")
    return '\n'.join(lines)


def report(path):
    rows = [json.loads(l) for l in Path(path).read_text(encoding='utf-8').splitlines() if l.strip()]
    parts = [table(rows, 'all games')]
    for g in sorted({r['game'] for r in rows}):
        parts.append(table([r for r in rows if r['game'] == g], g))
    text = '\n\n'.join(parts) + '\n'
    (Path(path).parent / 'summary.md').write_text(text, encoding='utf-8')
    print(text)
    return text


def logged_rows(cases):
    """The replies the agent really gave, judged the same way: the baseline that needs no model."""
    return [dict(case=c['id'], game=c['game'], variant='logged', reply=c['logged_reply'], latency=c.get('logged_s'), **S.judge(c['logged_reply'], c)) for c in cases]


def ask(marker, system, case, v, frames):
    """One call exactly like VisualBackend._generate does for the actor, with the variant's instruction and grammar."""
    from lv import backend as B
    prompt = B.action_prefix(V.swap_instruction(V.modernise(system), v.instruction), case['text'], marker, len(frames), lead=v.lead)
    body = dict(prompt=dict(prompt_string=prompt, multimodal_data=frames), grammar=V.grammar_for(v, V.game_shape(system)), temperature=0, top_k=1,
                n_predict=B.VisualBackend.timing['ACT_MAX_TOKENS'] + v.tokens, cache_prompt=True, stop=B.STOPS)
    t0 = time.time()
    res = B.server_json('/completion', body)
    return v.lead + res['content'].strip(), res.get('tokens_predicted'), time.time() - t0


def ensure_harness():
    """lv.core needs the competition's `gga` package: on Kaggle it sits in the artifacts dataset (no browser is needed here)."""
    import sys
    try:
        import gga  # noqa: F401
    except ImportError:
        from lv import kserver
        sys.path.insert(0, str(kserver.harness()))


def main(bundle=C.BUNDLE, variants=None, games=None, limit=None, out='/kaggle/working/replay'):
    ensure_harness()
    from lv import backend as B
    systems, cases = C.load(bundle)
    cases = [c for c in cases if not games or c['game'] in games][:limit]
    chosen = [V.BY_NAME[n] for n in (variants or V.BY_NAME)]
    backend = B.VisualBackend()
    backend.start()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'results.jsonl'
    done = {(r['case'], r['variant']) for r in map(json.loads, path.read_text(encoding='utf-8').splitlines())} if path.exists() else set()
    if not path.exists():
        path.write_text(''.join(json.dumps(r) + '\n' for r in logged_rows(cases)), encoding='utf-8')
    frames = {}
    total, n = len(cases) * len(chosen), 0
    for c in cases:
        frames[c['id']] = [base64.b64encode((Path(bundle) / 'img' / f).read_bytes()).decode('ascii') for f in c['images']]
        for v in chosen:
            n += 1
            if (c['id'], v.name) in done:
                continue
            reply, tokens, dt = ask(backend.marker, systems[c['system']], c, v, frames[c['id']])
            row = dict(case=c['id'], game=c['game'], variant=v.name, reply=reply, tokens=tokens, latency=dt, **S.judge(reply, c))
            with path.open('a', encoding='utf-8') as f:
                f.write(json.dumps(row) + '\n')
            print(f'[{n}/{total}] {c["id"]} {v.name}: {reply[:230].replace(chr(10), " / ")}', flush=True)
        frames.pop(c['id'])
    return report(path)
