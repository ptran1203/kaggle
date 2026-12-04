"""When does the agent stop improving?   python progress.py runs/kaggle_N      (every run's best-so-far score over game time)

Reads steps.js of each run: prints the best score reached by every STEP_S seconds and when it last improved.
"""
import json, sys
from pathlib import Path

STEP_S = 30


def steps(path):
    t = Path(path).read_text(encoding="utf-8", errors="replace")
    return json.loads(t[t.index("const STEPS=") + 12:t.rindex("]") + 1])


for f in sorted(Path(sys.argv[1]).glob("runs/*/steps.js")):
    pts = [(s["t"], s["score"]) for s in steps(f) if s.get("score") is not None]
    if not pts:
        continue
    end = max(t for t, _ in pts)
    row, last = [], 0.0
    for k in range(STEP_S, int(end) + STEP_S, STEP_S):
        row.append(f"{max([v for t, v in pts if t <= k], default=0):g}")
    best = max(v for _, v in pts)
    last = min(t for t, v in pts if v == best)
    print(f"{f.parent.name:34s} best {best:g} first reached at {last:.0f}s of {end:.0f}s | every {STEP_S}s: {' '.join(row)}")
