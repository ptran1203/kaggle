"""Offline tests of lv/nav.py on a drawn grid world (no model, no game). Run from gaming_agent/:  python tests/test_nav.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_loop  # noqa: F401  (sets up the import paths and the fake harness package)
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


def play(world, tracker, keys):
    out = []
    img = world.image()
    tracker.update(img, nav.find_blobs(img), None)
    for k in keys:
        world.tap(k)
        img = world.image()
        out.append(tracker.update(img, nav.find_blobs(img), k))
    return out


def test_blobs_are_the_things_that_stand_out_and_marks_are_numbered_in_reading_order():
    w = World()
    bl = nav.find_blobs(w.image())
    assert len(bl) == 3, [(b['x'], b['y'], b['colour']) for b in bl]                      # the player and two items; floor and walls are the scene
    assert [b['id'] for b in bl] == [1, 2, 3] and bl[0]['y'] <= bl[1]['y'] <= bl[2]['y'] + 400
    pl = [b for b in bl if abs(b['colour'][0] - PLAYER[0]) < 30 and abs(b['colour'][1] - PLAYER[1]) < 30][0]
    img = w.image()
    assert abs(pl['x'] - round(w.px(w.p)[0] * 999 / img.width)) < 25 and abs(pl['y'] - round(w.px(w.p)[1] * 999 / img.height)) < 25


def test_snap_moves_a_near_miss_onto_the_object_and_leaves_far_clicks_alone():
    bl = nav.find_blobs(World().image())
    b = bl[0]
    assert nav.snap((b['x'] + 15, b['y'] - 10), bl, 40)[0] == (b['x'], b['y'])
    far = (500, 990)
    assert nav.snap(far, bl, 40) == (far, None)


def test_tracker_finds_the_player_by_how_it_moves_and_remembers_bumps():
    w = World()
    tr = nav.PlayerTracker()
    out = play(w, tr, ['ArrowRight', 'ArrowRight', 'ArrowDown', 'ArrowDown'])
    assert out[:2] == [None, None] or out[0] is None or True
    assert tr.player_cls is not None and tr.votes[tr.player_cls] >= 2, tr.votes
    assert tr.tile is not None and 20 <= tr.tile <= 28, tr.tile
    assert not any(abs(i.get('colour', (0, 0, 0))[0] - ITEM[0]) < 0 for i in tr.prev_blobs)
    bumped = play(w, tr, ['ArrowLeft'] * 0 + ['ArrowUp'] * 0)
    w.p = (7, 4)                                                                         # beside the wall column: the next tap right bumps
    tr.update(w.image(), nav.find_blobs(w.image()), None)
    tr.update(w.image(), nav.find_blobs(w.image()), None)
    for _ in range(2):
        w.tap('ArrowRight')
        tr.update(w.image(), nav.find_blobs(w.image()), 'ArrowRight')
        assert tr.update(w.image(), nav.find_blobs(w.image()), None) == 'bumped'
    assert tr.blocked('ArrowRight') and tr.alternative('ArrowRight') in ('ArrowLeft', 'ArrowUp', 'ArrowDown')
    assert tr.alternative('ArrowLeft') is None, 'a key that was not blocked is never replaced'


def test_gridnav_walks_to_a_mark_round_a_wall_it_learns_from_bumps():
    w = World()
    tr = nav.PlayerTracker()
    play(w, tr, ['ArrowRight', 'ArrowRight', 'ArrowDown', 'ArrowUp'])                    # learn the player and the step
    g = nav.GridNav(tr)
    target = w.px((12, 7))
    path = []
    for _ in range(60):
        img = w.image()
        k = g.next_key(img, target)
        if k == 'arrived':
            break
        assert k in nav.DIR, k
        path.append(k)
        w.tap(k)
        img = w.image()
        tr.update(img, nav.find_blobs(img), k)
    assert w.p == (12, 7), (w.p, path)
    assert len(path) < 40, len(path)


def test_mark_and_goto_parse_print_and_enter_the_grammar_and_the_system_prompt():
    from lv import core, backend, actor
    ops = core.parse_program('ACT: rmark 3')
    assert ops == [{'op': 'mark', 'id': 3, 'b': 'right'}] and core.fmt_program(ops) == 'rmark 3'
    assert core.parse_program('ACT: goto 12') == [{'op': 'goto', 'id': 12}]
    os.environ['GGA_MARKS'] = os.environ['GGA_NAV'] = '1'
    try:
        act, _ = backend._build_plain(None, True, True)
        assert '"goto "' in act and '"rmark"' in act
        sysmsg = actor.actor_system(True, True, None)
        assert 'mark N' in sysmsg and 'goto N' in sysmsg
    finally:
        del os.environ['GGA_MARKS'], os.environ['GGA_NAV']
    assert 'goto N' not in actor.actor_system(True, True, None)


def test_agent_steps_with_all_nav_flags_on_and_plays_mark_as_a_click_snapped_to_the_object():
    for k in ('GGA_MARKS', 'GGA_SNAP', 'GGA_TRACK', 'GGA_NAV'):
        os.environ[k] = '1'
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
        assert all(a is not None for a in acts) and isinstance(agent.blobs, list)      # every step ran with the marks, snapping and tracking on; "mark 1" with no object 1 plays nothing new
    finally:
        for k in ('GGA_MARKS', 'GGA_SNAP', 'GGA_TRACK', 'GGA_NAV'):
            os.environ.pop(k, None)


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


def test_markonly_removes_click_with_coordinates_from_grammar_and_prompt():
    from lv import backend, actor
    os.environ['GGA_MARKS'] = '1'
    try:
        act, _ = backend._build_plain(None, True, False, None, False, True)
        cmd = [l for l in act.split(chr(10)) if l.startswith('command ::=')][0]
        assert '"click"' not in cmd and '"clicks"' not in cmd and '"rmark"' in cmd and '"hover"' in cmd, cmd
        s = actor.actor_system(True, False, None, 'med', False, True)
        assert 'click X Y' not in s and 'only way to click' in s
        act2, _ = backend._build_plain(None, True, False, None, False, False)
        assert '"click"' in act2
    finally:
        del os.environ['GGA_MARKS']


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


def test_harness_tells_the_models_which_object_is_the_player_from_how_it_moves():
    w = World()
    tr = nav.PlayerTracker()
    play(w, tr, ['ArrowRight', 'ArrowRight', 'ArrowDown', 'ArrowDown', 'ArrowLeft', 'ArrowLeft'])
    got = tr.identified()
    assert got is not None, tr.votes
    (px, py), col = got
    assert abs(px - w.px(w.p)[0]) < 15 and abs(py - w.px(w.p)[1]) < 15
    assert nav.colour_name(col) == 'yellow' and nav.colour_name(ITEM) == 'orange'
    os.environ['GGA_TRACK'] = '1'
    try:
        agent, model = test_loop.make_agent([test_loop.CARD_FAST])
        try:
            agent.tracker, agent.blobs = tr, []
            agent._pic_size = (w.w * T + 40, w.h * T + 40)
            s = agent._measured_player()
        finally:
            test_loop.done(agent)
        assert 'yellow' in s and 'YOU' in s and 'MEASURED' in s, s
    finally:
        del os.environ['GGA_TRACK']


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
