"""The pool score reader (scorer.py, no browser), the two baseline agents and the report."""
import json, os, sys, tempfile
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: F401
HERE = Path(__file__).resolve().parent.parent


class FakePage:
    """evaluate(js, cands) -> [index, value] like the page would; the values come from a list."""
    def __init__(self, values):
        self.values, self.calls = list(values), []

    def evaluate(self, js, cands=None):
        self.calls.append(cands)
        v = self.values.pop(0) if self.values else None
        return None if v is None else [v[0], v[1]]


def test_pool_reader_keeps_best_ignores_dips_and_names_its_source():
    import scorer
    s = scorer.Scorer("pool_x", {"direction": "maximize", "reference": 1, "js": ["Game.score", "points"]})
    assert s.supported and s.pool and s.normalized() is None
    page = FakePage([(0, 10.0), (0, 40.0), (0, 5.0), None, (0, 60.0)])           # a restart (5), a frame where nothing is readable (None)
    for _ in range(5):
        s.update(page, b"")
    assert s.best == 60.0 and s.last == 60.0 and s.how == "Game.score"
    assert page.calls[0] == ["Game.score", "points"] + scorer.GENERAL_JS, 'the general readers follow the game ones'
    s2 = scorer.Scorer("pool_y", {"direction": "maximize", "reference": 1, "js": []})
    s2.update(FakePage([(0, 7.0)]), b"")
    assert s2.best == 7.0 and s2.how.endswith("[general]")


def test_a_failing_reader_is_reported_once_and_the_run_goes_on():
    import scorer
    class Boom:
        def evaluate(self, *a): raise RuntimeError("syntax error")
    s = scorer.Scorer("pool_x", {"reference": 1, "js": ["x"]})
    for _ in range(3):
        s.update(Boom(), b"")
    assert s.best is None and s.err


def test_baseline_agents_are_valid_seeded_and_need_no_model():
    import types
    import agent_idle, agent_random
    from gga.protocol import validate
    obs = lambda t: types.SimpleNamespace(elapsed_s=t, info={"game_id": "pool_2048", "width": 1600, "height": 1000}, image=b"")
    a = agent_idle.Agent().step(obs(0.0), [])
    assert a.tool == "sequence" and not a.params["steps"][0]["keys"]
    r1, r2 = agent_random.Agent(), agent_random.Agent()
    seq1 = [r1.step(obs(i * 0.2), []).params["steps"] for i in range(60)]
    seq2 = [r2.step(obs(i * 0.2), []).params["steps"] for i in range(60)]
    assert seq1 == seq2, 'seeded by the game id: the same inputs on a rerun'
    kinds = {("click" if s[0].get("buttons") else "key" if s[0].get("keys") else "none") for s in seq1}
    assert kinds == {"click", "key", "none"}, kinds
    for s in seq1:
        assert all(0 <= st.get("x", 0) < 1600 and 0 <= st.get("y", 0) < 1000 for st in s) and sum(st["duration_ms"] for st in s) == 200


def test_report_rates_against_idle_and_random():
    import pool_report
    with tempfile.TemporaryDirectory() as tmp:
        for cfg, game, v in [("idle", "pool_a", 0), ("random", "pool_a", 40), ("qwen4", "pool_a", 100), ("idle", "pool_b", 10), ("random", "pool_b", 10), ("qwen4", "pool_b", 10), ("idle", "pool_c", None), ("qwen4", "pool_c", None)]:
            d = Path(tmp) / "runs" / f"{cfg}__{game}"
            d.mkdir(parents=True)
            (d / "result.json").write_text(json.dumps({"raw_best": v}))
        raw = pool_report.load([tmp])
        r = pool_report.rate(raw, "qwen4")
        assert r == {"pool_a": 1.0, "pool_b": 0.0}, r                       # a is the best seen; b equals idle: 0; c was never read: left out
        r2 = pool_report.rate(raw, "random")
        assert abs(r2["pool_a"] - 0.4) < 1e-9


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("ok  ", n)
