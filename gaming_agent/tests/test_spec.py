"""Perception test cases (lv/spec.py): a policy's boxes are graded against boxes made by looking at frames."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lv import spec as SP

FRAMES = [dict(player=[100, 100, 20, 20], hazards=[[300, 50, 20, 20], [400, 200, 20, 20]], targets=[[500, 300, 10, 10]]),
          dict(player=[120, 100, 20, 20], hazards=[[320, 50, 20, 20]], targets=[]),
          dict(player=None, hazards=[], targets=[])]


def test_a_right_answer_passes_and_a_wrong_one_says_what_is_wrong():
    good = [((102, 98, 20, 20), [(300, 52, 20, 20), (398, 200, 20, 20)], [(500, 300, 10, 10)]),
            ((118, 100, 20, 20), [(320, 50, 20, 20)], []),
            (None, [], [])]
    nums, problem = SP.grade(FRAMES, good, 640)
    assert problem is None and nums["player"] == (2, 2) and nums["objects"] == (4, 4), (nums, problem)
    bad = [((400, 300, 20, 20), [], []), (None, [(320, 50, 20, 20)], []), ((50, 50, 20, 20), [], [])]
    nums, problem = SP.grade(FRAMES, bad, 640)
    assert "player box is on the real player in only 0 of 2" in problem and "only 1 of 4" in problem and "no player on this screen" in problem, problem
    assert "frame 2: the player is near (120, 100) but the policy boxed nothing" in problem, problem


def test_no_answer_and_a_box_swarm_fail():
    nums, problem = SP.grade(FRAMES, [None, None, None], 640)
    assert problem and nums["player"] == (0, 2)
    swarm = [((100, 100, 20, 20), [(i * 10, 5, 8, 8) for i in range(60)], []), ((120, 100, 20, 20), [(320, 50, 20, 20)], []), (None, [], [])]
    nums, problem = SP.grade(FRAMES, swarm, 640)
    assert nums["junk_frames"] == 1 and "not objects" in problem, (nums, problem)


def test_the_tolerance_grows_with_the_screen_and_the_box():
    f = [dict(player=[100, 100, 10, 10], hazards=[], targets=[])]
    assert SP.grade(f, [((110, 100, 10, 10), [], [])], 640)[1] is None, '10 px off on a 640 px screen is inside 2% of the width'
    assert SP.grade(f, [((150, 100, 10, 10), [], [])], 640)[1] is not None
    assert SP.grade(f, [((130, 100, 10, 10), [], [])], 1600)[1] is None, '30 px off on a 1600 px screen is inside 2%'


if __name__ == "__main__":
    for n, fn in list(globals().items()):
        if n.startswith("test_") and callable(fn):
            fn(); print("ok  ", n)
