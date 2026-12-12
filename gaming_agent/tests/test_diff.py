"""Offline tests of lv/diffimg.py (GGA_DIFF): the change pictures the coach gets, on a drawn world and through the agent's own step loop.
Run from gaming_agent/:  python tests/test_diff.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_loop  # noqa: F401  (sets up the import paths, the fake harness package and the env)
import numpy as np
from PIL import Image, ImageDraw

from lv import diffimg
from lv.core import LOCAL_PX, _medium

FLOOR, WALL, PLAYER, STAIRS = (10, 33, 64), (76, 106, 137), (235, 225, 60), (90, 130, 230)


def world(px):
    """640x400 picture: walls, a still blue 'stairs' icon and a yellow player at tile px (tiles are 24 px)."""
    im = Image.new('RGB', (640, 400), FLOOR)
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 639, 23), fill=WALL)
    d.rectangle((300, 200, 323, 223), fill=STAIRS)
    d.rectangle((px * 24, 100, px * 24 + 21, 121), fill=PLAYER)
    return im


def mask(a, b):
    return np.abs(_medium(b) - _medium(a)) > LOCAL_PX


def test_boxes_point_at_the_mover_not_the_still_icon():
    a, b = world(5), world(6)
    m = mask(a, b)
    assert diffimg.usable(m)
    found = diffimg.blobs(m)
    assert len(found) == 1, found
    x0, y0, x1, y1, n = found[0]
    sx = 640 / m.shape[1]
    assert 5 * 24 - 12 <= x0 * sx and (x1 + 1) * sx <= 7 * 24 + 12, found      # round the player's old and new spot
    out = diffimg.make(a, b, m, 'tap ArrowRight')
    assert len(out) == 2 and out[0].size == (640, 400)
    arr = np.asarray(out[0])
    assert (arr[:, :, 0] == 255).any() and ((arr[:, :, 1] == 0) & (arr[:, :, 2] == 255)).any()     # a magenta box was drawn
    stairs_box = arr[195:230, 295:330]
    assert not ((stairs_box[:, :, 0] == 255) & (stairs_box[:, :, 1] == 0)).any()                    # not round the icon that stayed


def test_nothing_or_everything_changed_gives_no_picture():
    a = world(5)
    assert not diffimg.usable(mask(a, a)) and diffimg.make(a, a, mask(a, a)) == []
    full = Image.new('RGB', (640, 400), (200, 0, 0))
    assert not diffimg.usable(mask(a, full))                                                      # a scene change: nothing to point at


def test_two_moving_things_two_boxes():
    a, b = world(5), world(6)
    for im, x in ((a, 100), (b, 112)):
        ImageDraw.Draw(im).rectangle((x, 300, x + 20, 320), fill=(235, 60, 120))
    found = diffimg.blobs(mask(a, b))
    assert len(found) == 2, found


def test_the_coach_gets_the_change_pictures_through_the_agents_own_loop():
    """GGA_DIFF on: the step loop keeps the steps that changed something local; the coach call gets A and B1 (and B2 for an earlier, different input) after its screenshots, plus the legend."""
    from lv.backend import MANAGER
    old = diffimg.ON
    diffimg.ON = True
    agent, model = test_loop.make_agent([test_loop.CARD_FAST], plan_every=4.0)
    seen = []
    inner = MANAGER.generate

    def spy(system, images, text, prefill, max_new, mode, **kw):
        if mode == 'plan':
            seen.append((len(images), text))
        return inner(system, images, text, prefill, max_new, mode, **kw)
    MANAGER.generate = spy
    try:
        test_loop.run(agent, 12.0)
        assert agent.diffs, 'no change kept'
        t, before, after, mask, cmd = agent.diffs[-1]
        assert before.size == after.size and mask.shape == (108, 192)
        withpics = [(n, tx) for n, tx in seen if 'THE CHANGE PICTURES' in tx]
        assert withpics, 'the coach never got the legend'
        n, tx = withpics[-1]
        assert n >= 5 and 'Picture A' in tx and 'Picture B1' in tx, (n, tx[-600:])         # 3 screenshots + A + B1 (+ B2)
        diffimg.ON = False
        n_off = len(agent.diffs)
        test_loop.run(agent, 3.0, t0=12.0)
        assert len(agent.diffs) == n_off, 'flag off: nothing is kept'
    finally:
        MANAGER.generate = inner
        diffimg.ON = old
        test_loop.done(agent)


if __name__ == '__main__':
    test_boxes_point_at_the_mover_not_the_still_icon()
    test_nothing_or_everything_changed_gives_no_picture()
    test_two_moving_things_two_boxes()
    test_the_coach_gets_the_change_pictures_through_the_agents_own_loop()
    print('ok')
