"""Wider UI-TARS click test on saved frames (see uitars_test.py for the setup).

    python uitars_eval.py [max_cases_per_game=8]

1. Scan frames of the saved runs (every 15th frame), OCR them, and keep frames that show a start-like button word
   (PLAY, START, RETRY, CONTINUE, OK, AGAIN, NEXT ...). Truth = the word's position (0-999 grid).
   off_line / blarglike only say "press space / any key": for those the right answer is a key press, not a click.
2. Ask UI-TARS "Start playing this game." on each and score: click within 70 grid units of the word (hit), or a key
   press on the key games (right), else miss.
"""
import re, statistics, sys
from pathlib import Path
import uitars_test as U
from PIL import Image
from lv import ocr

HERE = U.HERE
GAMES = {"asteroid": "asteroid_capitalist", "blarglike": "blarglike", "cavebots": "cavebots", "off_line": "off_line"}
KEY_GAMES = {"off_line", "blarglike"}
HIT = 70


def game_of(run: Path):
    name = run.name.lower()
    for k, g in GAMES.items():
        if k in name or k.replace("_", "") in name:
            return g
    return None


def collect(per_game):
    cases, seen = {}, set()
    for run in sorted((HERE / "runs").iterdir()):
        g = game_of(run)
        if not g or not (run / "frames").is_dir() or run.name.startswith("kaggle"):
            continue
        for f in sorted((run / "frames").glob("*.jpg"))[::15]:
            if len(cases.setdefault(g, [])) >= per_game:
                break
            img = Image.open(f).convert("RGB")
            texts = ocr.read(img, min_conf=0.3, max_items=30)
            hit = [(t, x, y) for t, x, y in texts if ocr.START_WORDS.search(t) or ocr.KEY_HINT.search(t)]
            if not hit:
                continue
            key = (g, hit[0][0].lower(), hit[0][1] // 80, hit[0][2] // 80)
            if key in seen:
                continue
            seen.add(key)
            cases[g].append((f, hit[0]))
    return cases


def main(per_game):
    cases = collect(per_game)
    print({g: len(v) for g, v in cases.items()}, flush=True)
    proc = None if U.healthy() else U.start_server()
    rows, times = [], []
    try:
        U.ask(Image.new("RGB", U.SIZE), "warm up")                       # first call is slow
        for g, items in cases.items():
            for f, (word, x, y) in items:
                img = Image.open(f).convert("RGB")
                reply, secs, ntok = U.ask(img.resize(U.SIZE, Image.LANCZOS), "Start playing this game.")
                times.append(secs)
                action = reply.split("Action:")[-1].strip()
                m = re.search(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)", action)
                got = (round(int(m.group(1)) / U.SIZE[0] * 999), round(int(m.group(2)) / U.SIZE[1] * 999)) if m else None
                if g in KEY_GAMES:
                    ok = action.startswith(("hotkey", "press", "key"))
                    detail = f"key case, action={action[:40]!r}"
                else:
                    d = None if not got else round(((got[0] - x) ** 2 + (got[1] - y) ** 2) ** .5)
                    ok = d is not None and d <= HIT
                    detail = f"word={word!r} true=({x},{y}) predicted={got} off_by={d}"
                rows.append((g, ok))
                print(f"{'OK  ' if ok else 'MISS'} {g:20s} {f.parent.parent.name}/{f.name} {detail}  [{secs:.1f}s]", flush=True)
    finally:
        if proc is not None:
            proc.terminate()
    print("\nSUMMARY")
    for g in cases:
        r = [ok for gg, ok in rows if gg == g]
        print(f"  {g:20s} {sum(r)}/{len(r)}")
    print(f"  all: {sum(ok for _, ok in rows)}/{len(rows)} | reply time median {statistics.median(times):.1f}s p90 {sorted(times)[int(len(times) * .9)]:.1f}s")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
