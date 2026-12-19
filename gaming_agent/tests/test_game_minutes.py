"""exp_run.game_minutes: minutes= wins in our own runs, whatever the length of the game list; the competition rerun always plays 10."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kaggle_nb"))
import exp_run


def test_minutes_win_unless_it_is_the_rerun():
    many = {"games": [f"pool_{i}" for i in range(13)], "minutes": 5}
    assert exp_run.game_minutes(many, False) == 5, 'a long list can be short'
    assert exp_run.game_minutes({"games": ["off_line"], "minutes": 2}, False) == 2
    assert exp_run.game_minutes({"games": ["off_line"], "minutes": 30}, False) == 10, 'never above the competition 10'
    assert exp_run.game_minutes(many, True) == 10 and exp_run.game_minutes({"games": [], "minutes": 1}, True) == 10


def test_the_progress_shows_the_controller_status_and_says_when_there_is_no_controller_log():
    import tempfile
    from pathlib import Path
    d = Path(tempfile.mkdtemp())
    assert 'no code_policies.log' in exp_run.live_controller(d)[0]
    (d / "code_policies.log").write_text("noise\n[controller] status at 30 s: policy=no\n[write] asked (first) at 31 s\n[controller] status at 60 s: policy=yes, game running=True\n[match] looks like play\n")
    out = exp_run.live_controller(d)
    assert len(out) == 2 and 'status at 60 s' in out[0] and '[match]' in out[1], out


def test_the_progress_line_shows_decisions_per_second_by_mode():
    import json, tempfile
    from pathlib import Path
    d = Path(tempfile.mkdtemp())
    assert exp_run.live_stats(d) == '', 'nothing yet'
    (d / "live.json").write_text(json.dumps({"t": 90.0, "ticks": 419, "decisions": 215, "modes": {"code": 180, "act": 35}}))
    assert exp_run.live_stats(d) == ", 215 decisions (2.4/s; code 180, act 35)", exp_run.live_stats(d)
    (d / "live.json").write_text(json.dumps({"t": 120.0, "ticks": 575, "decisions": 79, "modes": {"act": 54, "code": 25}, "best": 190.0}))
    assert exp_run.live_stats(d) == ", 79 decisions (0.7/s; act 54, code 25), best score 190", exp_run.live_stats(d)
    (d / "live.json").write_text(json.dumps({"t": 30.0, "ticks": 1, "decisions": 0, "modes": {}, "best": None}))
    assert exp_run.live_stats(d) == ", 0 decisions (0.0/s)", 'no score read yet: nothing printed'
    (d / "live.json").write_text("{broken")
    assert exp_run.live_stats(d) == '', 'a half-written file is ignored'
    (d / "live.json").write_text(json.dumps({"t": 0.0, "decisions": 0, "modes": {}}))
    assert exp_run.live_stats(d) == ", 0 decisions (0.0/s)"


if __name__ == "__main__":
    test_minutes_win_unless_it_is_the_rerun(); print("ok   test_minutes_win_unless_it_is_the_rerun")
    test_the_progress_line_shows_decisions_per_second_by_mode(); print("ok   test_the_progress_line_shows_decisions_per_second_by_mode")
    test_the_progress_shows_the_controller_status_and_says_when_there_is_no_controller_log(); print("ok   test_the_progress_shows_the_controller_status_and_says_when_there_is_no_controller_log")
