"""lv/track.py + lv/scene.py: velocities of blobs, fast small ones included, still look-alikes get none."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from PIL import Image
from lv import scene as S
from lv.track import assign_velocity


def frame(shots, still=((300, 300), (700, 300), (500, 500))):
    a = np.zeros((1000, 1600, 3), np.uint8); a[...] = (20, 20, 40)
    for x, y in still:
        a[y - 12:y + 12, x - 12:x + 12] = (255, 80, 80)               # three identical still blocks
    for x, y in shots:
        a[y - 6:y + 6, x - 6:x + 6] = (255, 80, 80)                    # a shot of the same colour and about the same size as the blocks' sub-parts
    return Image.fromarray(a)


def test_a_fast_shot_gets_its_velocity_and_still_look_alikes_get_none():
    prev = None
    for i in range(4):
        sc = S.analyze(frame([(1000, 900 - 120 * i)]), prev, 0.2 if prev else None)
        prev = sc
    shot = [b for b in sc["blobs"] if abs(b["cx"] - 1000) < 20]
    assert shot and abs(shot[0]["vy"] + 600) <= 40 and abs(shot[0]["vx"]) <= 40, shot
    for b in sc["blobs"]:
        if abs(b["cx"] - 1000) >= 20:
            assert b["vx"] == 0 and b["vy"] == 0, b


def test_assign_velocity_matches_one_to_one_and_leaves_the_rest_unknown():
    old = [dict(name="red", cx=100, cy=100, w=10, h=10, area=100, vx=0, vy=0)]
    new = [dict(name="red", cx=160, cy=100, w=10, h=10, area=100, vx=0.0, vy=0.0), dict(name="red", cx=900, cy=900, w=10, h=10, area=100, vx=0.0, vy=0.0)]
    assign_velocity(new, old, 0.2, 1600)
    assert new[0]["vx"] == 300 and new[0]["vknown"] is True
    assert new[1]["vknown"] is False and new[1]["vx"] == 0.0


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_") and callable(f):
            f(); print("ok  ", n)
