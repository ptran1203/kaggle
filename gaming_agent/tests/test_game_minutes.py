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


if __name__ == "__main__":
    test_minutes_win_unless_it_is_the_rerun(); print("ok   test_minutes_win_unless_it_is_the_rerun")
