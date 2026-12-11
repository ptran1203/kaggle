"""Offline tests of lv/nav.py on a drawn grid world (no model, no game). Run from gaming_agent/:  python tests/test_nav.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_loop  # noqa: F401  (sets up the import paths and the fake harness package)
import numpy as np
from PIL import Image, ImageDraw

from lv import nav

T = 24
FLOOR, WALL, PLAYER, ITEM = (10, 33, 64), (76, 106, 137), (235, 225, 60), (235, 120, 40)


class World:
    """16 x 10 tiles, a wall column with one gap, a player and two items; one tap moves one tile or bumps."""

    def __init__(self):
        self.w, self.h = 16, 10
        self.walls = {(0, y) for y in range(self.h)} | {(self.w - 1, y) for y in range(self.h)} | {(x, 0) for x in range(self.w)} | {(x, self.h - 1) for x in range(self.w)}
        self.walls |= {(8, y) for y in range(1, self.h - 1) if y != 7}                   # a wall with a gap at y = 7
        self.p = (3, 2)
        self.items = [(13, 2), (12, 7)]

    def tap(self, key):
        dx, dy = nav.DIR[key]
        n = (self.p[0] + dx, self.p[1] + dy)
        if n in self.walls:
            return False
        self.p = n
        return True

    def image(self):
        im = Image.new('RGB', (self.w * T + 40, self.h * T + 40), (0, 0, 0))
        d = ImageDraw.Draw(im)
        for x in range(self.w):
            for y in range(self.h):
                c = WALL if (x, y) in self.walls else FLOOR
                d.rectangle([20 + x * T, 20 + y * T, 20 + x * T + T - 1, 20 + y * T + T - 1], fill=c)
        for (x, y) in self.items:
            d.rectangle([20 + x * T + 7, 20 + y * T + 4, 20 + x * T + 16, 20 + y * T + 19], fill=ITEM)
        x, y = self.p
        d.rectangle([20 + x * T + 4, 20 + y * T + 4, 20 + x * T + 19, 20 + y * T + 19], fill=PLAYER)
        return im

    def px(self, cell):
        return (20 + cell[0] * T + T / 2, 20 + cell[1] * T + T / 2)



def test_blobs_are_the_things_that_stand_out_and_marks_are_numbered_in_reading_order():
    w = World()
    bl = nav.find_blobs(w.image())
    assert len(bl) == 3, [(b['x'], b['y'], b['colour']) for b in bl]                      # the player and two items; floor and walls are the scene
    assert [b['id'] for b in bl] == [1, 2, 3] and bl[0]['y'] <= bl[1]['y'] <= bl[2]['y'] + 400
    pl = [b for b in bl if abs(b['colour'][0] - PLAYER[0]) < 30 and abs(b['colour'][1] - PLAYER[1]) < 30][0]
    img = w.image()
    assert abs(pl['x'] - round(w.px(w.p)[0] * 999 / img.width)) < 25 and abs(pl['y'] - round(w.px(w.p)[1] * 999 / img.height)) < 25





def test_mark_parses_prints_and_enters_the_grammar_and_the_system_prompt():
    from lv import core, backend, actor
    ops = core.parse_program('ACT: rmark 3')
    assert ops == [{'op': 'mark', 'id': 3, 'b': 'right'}] and core.fmt_program(ops) == 'rmark 3'
    os.environ['GGA_MARKS'] = '1'
    try:
        act, _ = backend._build_plain(None, True, True)
        assert '"rmark"' in act
        assert 'mark N' in actor.actor_system(True, True, None)
    finally:
        del os.environ['GGA_MARKS']
    assert 'mark N' not in actor.actor_system(True, True, None)


def test_agent_steps_with_marks_on():
    os.environ['GGA_MARKS'] = '1'
    try:
        agent, model = test_loop.make_agent([test_loop.CARD_FAST])
        model.generate_text = None
        orig = test_loop.MANAGER.generate

        def gen(system, images, user, prefill, n, mode, on_partial=None, *a, **k):
            if mode in ('see', 'line'):
                return 'SEE: the white block\nACT: mark 1'
            return orig(system, images, user, prefill, n, mode, on_partial, *a, **k)
        test_loop.MANAGER.generate = gen
        try:
            acts = test_loop.run(agent, 4)
        finally:
            test_loop.done(agent)
        assert all(a is not None for a in acts) and isinstance(agent.blobs, list)      # every step ran with the marks on; "mark 1" with no object 1 plays nothing new
    finally:
        os.environ.pop('GGA_MARKS', None)


def test_prev_gives_the_picture_of_the_previous_answer_with_it_drawn_on():
    from lv import actor
    agent, model = test_loop.make_agent([test_loop.CARD_FAST])
    try:
        test_loop.run(agent, 3)
        agent.log.append({'t': agent.last_elapsed - 1.0, 'ops': [{'op': 'click', 'xy': (500, 500), 'b': 'left'}], 'cmd': 'click 500 500', 'change': None})
        actor.PREV = True
        agent._turn_mode = lambda: True
        im, note = agent._prev_image(agent.last_elapsed)
        assert im is not None and 'FIRST picture' in note
        assert im.tobytes() != agent.frames[-2][1].tobytes(), 'the answer must be drawn on the copy'
    finally:
        actor.PREV = False
        test_loop.done(agent)



def test_numbers_stay_with_the_objects_when_others_appear_or_vanish():
    w = World()
    ids = nav.StableIds()
    first = {(b['x'] // 10, b['y'] // 10): b['id'] for b in ids.assign(nav.find_blobs(w.image()))}
    w.items = w.items[1:]                                                      # the first item is picked up: reading order would renumber the rest
    w.p = (4, 2)                                                               # the player steps (close to where it was)
    second = ids.assign(nav.find_blobs(w.image()))
    assert len(second) == 2 and len({b['id'] for b in second}) == 2
    item = [b for b in second if abs(b['colour'][0] - ITEM[0]) < 40][0]
    ids2 = [i for (k, i) in first.items()]
    assert item['id'] in ids2, (item['id'], first)
    old = nav.find_blobs(World().image())
    again = ids.assign(old)
    assert sorted(b['id'] for b in again) == sorted(set(b['id'] for b in again))


def test_hmark_cmark_dmark_parse_print_and_resolve_to_coordinates():
    from lv import core
    assert core.parse_program('ACT: hmark 4 300') == [{'op': 'hmark', 'id': 4, 'ms': 300}]
    assert core.fmt_program(core.parse_program('ACT: cmark 2 15')) == 'cmark 2 15'
    assert core.parse_program('ACT: dmark 1 6') == [{'op': 'dmark', 'id': 1, 'id2': 6}]
    from lv import backend
    os.environ['GGA_MARKS'] = '1'
    try:
        act, _ = backend._build_plain(None, True, False)
        assert '"hmark "' in act and '"cmark "' in act and '"dmark "' in act
        agent, model = test_loop.make_agent([test_loop.CARD_FAST])
        try:
            agent.blobs = [{'id': 1, 'x': 100, 'y': 200}, {'id': 2, 'x': 700, 'y': 800}]
            from PIL import Image as I
            out = agent._nav_ops([{'op': 'hmark', 'id': 1, 'ms': 0}, {'op': 'cmark', 'id': 2, 'n': 5}, {'op': 'dmark', 'id': 1, 'id2': 2}, {'op': 'hmark', 'id': 9, 'ms': 0}], I.new('RGB', (10, 10)))
        finally:
            test_loop.done(agent)
        assert out == [{'op': 'move', 'xy': (100, 200), 'ms': 0}, {'op': 'clicks', 'xy': (700, 800), 'n': 5}, {'op': 'drag', 'xy': (100, 200), 'xy2': (700, 800)}], out
    finally:
        del os.environ['GGA_MARKS']



def test_clickinfo_tells_a_click_on_the_background_from_a_click_on_a_small_object():
    from lv import clickinfo, common
    im = Image.new('RGB', (400, 250), (40, 50, 90))
    ImageDraw.Draw(im).rectangle([200, 100, 230, 125], fill=(235, 120, 40))
    bg = clickinfo.report(im, (100, 100))
    obj = clickinfo.report(im, (545, 450))
    assert 'background or a large area' in bg and '9' in bg.split('covers')[1][:5], bg
    assert 'orange' in obj and 'small object' in obj, obj
    e = {'result': 'no visible change', 'change': 0.0, 'click': obj}
    assert common._result(e).startswith('no visible change | the spot you aimed at is orange')
    assert common._result({'result': 'x', 'change': 0.0}) == 'x'


def test_player_track_follows_a_moving_sprite_and_is_verified_only_by_the_keys():
    from lv import player
    def frame(px, py, bg=0):
        a = np.random.RandomState(bg).randint(20, 60, (300, 400, 3)).astype(np.uint8)
        a[100:120, 300:320] = (200, 40, 40)                                     # a static object that is not the player
        a[py:py + 20, px:px + 20] = (235, 225, 60)
        return Image.fromarray(a)
    tr = player.Track(frame(50, 50), (int(60 * 999 / 400), int(60 * 999 / 300)))
    x = 50
    for i in range(6):
        x += 24
        pos = tr.update(frame(x, 50, bg=0), 'ArrowRight')
        assert pos is not None and abs(pos[0] - (x + 10)) < 6, (pos, x)
    for i in range(3):
        tr.update(frame(x, 50), None)
    assert tr.verified and not tr.wrong, (tr.hits, tr.misses)
    still = player.Track(frame(50, 50), (int(310 * 999 / 400), int(110 * 999 / 300)))     # pointed at the static object
    for i in range(30):
        still.update(frame(50 + (i % 5), 50), 'ArrowRight' if i % 3 == 0 else None)
    assert not still.verified and still.wrong, (still.hits, still.misses)
    assert player.parse('PLAYER: 412 530') == (412, 530) and player.parse('PLAYER: none') is None


def test_verified_player_is_ringed_and_labelled_in_the_picture_the_models_get():
    from lv import player
    agent, model = test_loop.make_agent([test_loop.CARD_FAST])
    old = player.ON
    player.ON = True
    try:
        base = Image.new('RGB', (300, 200), (30, 40, 70))
        ImageDraw.Draw(base).rectangle([100, 80, 120, 100], fill=(235, 225, 60))
        tr = player.Track(base, (int(110 * 999 / 300), int(90 * 999 / 200)))
        agent.track, agent.pl_size = tr, (300, 200)
        pic = Image.new('RGB', (340, 240), (0, 0, 0))
        pic.pic_box = (20, 20, 300, 200)
        before = pic.tobytes()
        agent._player_mark(pic)
        assert pic.tobytes() == before, 'an unverified track draws nothing'
        tr.hits = 3
        agent._player_mark(pic)
        assert pic.tobytes() != before and (0, 255, 255) in [c for _, c in pic.getcolors(1 << 20)], 'a verified track is ringed in cyan'
        assert 'circled in cyan' in agent._player_text()
    finally:
        player.ON = old
        test_loop.done(agent)


if __name__ == '__main__':
    bad = 0
    for name, fn in list(globals().items()):
        if name.startswith('test_') and callable(fn):
            try:
                fn()
                print('ok  ', name)
            except Exception as e:
                import traceback
                bad += 1
                print('FAIL', name, type(e).__name__, e)
                traceback.print_exc(limit=4)
    sys.exit(1 if bad else 0)
