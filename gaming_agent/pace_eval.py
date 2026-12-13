"""Rate the agent's pace classifier (fast / medium / slow / turn, lv/notes.py) against the known pace of each game (pace_truth.json, eval only).

    python pace_eval.py runs\\kaggle_pool_2 ...        # one line per run, then the summary that fetch_run.py writes into the experiment note

Per run: the final class, whether it equals the truth (exact) and whether it is on the right side (realtime = fast/medium, waiting = slow/turn: that side decides what the agent may do while
it waits), how many times the class flipped, and the share of the game spent in a wrong class ('unknown' before the first card counts as wrong).
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def truth():
    return json.loads((HERE / "pace_truth.json").read_text(encoding="utf-8"))


def side(cls, t):
    return "realtime" if cls in t["realtime"] else "waiting" if cls in t["waiting"] else "unknown"


def run_pace(run_dir):
    """{'game', 'final', 'log', 'seconds'} of one run folder (<config>__<game>), or None without a result."""
    d = Path(run_dir)
    try:
        res = json.loads((d / "result.json").read_text(encoding="utf-8"))
    except Exception:
        return None
    try:
        log = json.loads((d / "coach_notes.json").read_text(encoding="utf-8")).get("pace_log") or []
    except Exception:
        log = []
    return {"game": d.name.split("__", 1)[-1], "config": d.name.split("__", 1)[0], "final": res.get("pace_class") or (log[-1][1] if log else "unknown"),
            "log": [(float(t), c) for t, c, *_ in log], "seconds": float(res.get("minutes") or 5) * 60}


def judge(run, t):
    g = t["games"].get(run["game"])
    if g is None:
        return None
    want, log, end = g["pace"], run["log"], run["seconds"]
    spans = [(log[i][0], log[i + 1][0] if i + 1 < len(log) else end, log[i][1]) for i in range(len(log))] or [(0.0, end, "unknown")]
    if spans[0][0] > 0:
        spans.insert(0, (0.0, spans[0][0], "unknown"))
    wrong = sum(b - a for a, b, c in spans if c != want) / max(end, 1.0)
    wrong_side = sum(b - a for a, b, c in spans if side(c, t) != side(want, t)) / max(end, 1.0)
    return {"game": run["game"], "want": want, "sure": g.get("sure", True), "final": run["final"], "exact": run["final"] == want,
            "side": side(run["final"], t) == side(want, t), "flips": max(0, len(log) - 1), "wrong": wrong, "wrong_side": wrong_side}


def judge_runs(out, config=None):
    t = truth()
    rows = []
    for d in sorted(Path(out).glob("runs/*__*")):
        r = run_pace(d)
        if r and (config is None or r["config"] == config):
            j = judge(r, t)
            if j:
                rows.append(j)
    return rows


def summary(rows):
    """One line for the experiment note: 'pace final 5/7 exact, 6/7 right side; wrong 12% of the time; flips cavebots 3; miscls cavebots fast!=medium (unsure label)'."""
    if not rows:
        return ""
    n = len(rows)
    bad = [r for r in rows if not r["exact"]]
    s = (f"pace final {sum(r['exact'] for r in rows)}/{n} exact, {sum(r['side'] for r in rows)}/{n} right side (realtime/waiting); "
         f"wrong class {100 * sum(r['wrong'] for r in rows) / n:.0f}% of the time, wrong side {100 * sum(r['wrong_side'] for r in rows) / n:.0f}%")
    flips = [f"{r['game']} {r['flips']}" for r in rows if r["flips"]]
    if flips:
        s += "; flips " + ", ".join(flips)
    if bad:
        s += "; miscls " + ", ".join(f"{r['game']} {r['final']}!={r['want']}" + ("" if r["sure"] else "?") for r in bad)
    return s


def table(rows):
    print(f"{'game':<22}{'truth':<8}{'final':<8}{'exact':<7}{'side':<6}{'flips':<6}{'wrong%':>7}{'wrong side%':>12}")
    for r in rows:
        print(f"{r['game']:<22}{r['want'] + ('' if r['sure'] else '?'):<8}{r['final']:<8}{'yes' if r['exact'] else 'NO':<7}{'yes' if r['side'] else 'NO':<6}{r['flips']:<6}{100 * r['wrong']:>7.0f}{100 * r['wrong_side']:>12.0f}")


if __name__ == "__main__":
    all_rows = []
    for f in sys.argv[1:] or ["."]:
        rows = judge_runs(f)
        all_rows += rows
    table(all_rows)
    print("\n" + summary(all_rows))
