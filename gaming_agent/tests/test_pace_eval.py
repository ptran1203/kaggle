"""The pace classifier rated against the known pace of each game (pace_eval.py, pace_truth.json: eval only)."""
import json, os, sys, tempfile
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pace_eval


def _run(tmp, cfg, game, final, log, minutes=5):
    d = Path(tmp) / "runs" / f"{cfg}__{game}"
    d.mkdir(parents=True)
    (d / "result.json").write_text(json.dumps({"pace_class": final, "minutes": minutes}))
    (d / "coach_notes.json").write_text(json.dumps({"pace_log": [[t, c, "coach"] for t, c in log]}))


def test_exact_side_flips_and_time_in_wrong_class():
    with tempfile.TemporaryDirectory() as tmp:
        _run(tmp, "c", "off_line", "fast", [(0.0, "fast")])                                           # right all game
        _run(tmp, "c", "pool_2048", "slow", [(30.0, "slow")])                                         # waiting, not turn: right side, wrong class; unknown for the first 30 s
        _run(tmp, "c", "pool_snake", "turn", [(0.0, "fast"), (150.0, "turn")])                        # ends on the wrong side
        _run(tmp, "c", "not_a_game", "fast", [(0.0, "fast")])                                         # no known pace: left out
        rows = pace_eval.judge_runs(tmp, "c")
        by = {r["game"]: r for r in rows}
        assert set(by) == {"off_line", "pool_2048", "pool_snake"}
        assert by["off_line"]["exact"] and by["off_line"]["wrong"] == 0 and by["off_line"]["flips"] == 0
        assert not by["pool_2048"]["exact"] and by["pool_2048"]["side"] and abs(by["pool_2048"]["wrong"] - 1.0) < 1e-9 and abs(by["pool_2048"]["wrong_side"] - 0.1) < 1e-9
        assert not by["pool_snake"]["side"] and by["pool_snake"]["flips"] == 1 and abs(by["pool_snake"]["wrong"] - 0.5) < 1e-9
        s = pace_eval.summary(rows)
        assert "pace final 1/3 exact, 2/3 right side" in s and "flips pool_snake 1" in s and "pool_2048 slow!=turn" in s and "pool_snake turn!=fast?" in s, s
        assert pace_eval.judge_runs(tmp, "other") == [] and pace_eval.summary([]) == ""


def test_the_truth_file_covers_every_game_and_class():
    t = pace_eval.truth()
    assert set(t["realtime"]) | set(t["waiting"]) == {"fast", "medium", "slow", "turn"}
    import make_pool_ids
    for gid in make_pool_ids.ids():
        assert gid in t["games"], gid
    for g in ("asteroid_capitalist", "blarglike", "cavebots", "off_line"):
        assert g in t["games"]


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("ok  ", n)
