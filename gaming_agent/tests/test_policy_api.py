"""The scene a written policy gets (lv/policy_api.py): helpers over the blobs, the raw frame, and the limited numpy / cv2."""
import os, sys
os.environ.setdefault('GGA_CODE_API', 'full')   # these tests are about the helpers; the pixel-only default is tested at the end
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from lv import policy_api as PA
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_loop  # noqa: F401  (sets up the fake harness package that agent_code imports)


def blob(name, cx, cy, w=20, h=20, vx=0, vy=0, area=400, kind='thing'):
    return dict(name=name, cx=cx, cy=cy, w=w, h=h, area=area, vx=vx, vy=vy, kind=kind)


def scene(blobs, w=1000, h=800, **k):
    return PA.PolicyScene(w, h, blobs, 1.0, **k)


def test_find_me_and_lead():
    s = scene([blob('red', 100, 100, area=50), blob('red', 600, 100, area=900), blob('green', 500, 700, area=600), blob('blue', 0, 0, area=9999, kind='frame')])
    assert [b['cx'] for b in s.find('red')] == [600, 100], 'biggest first'
    assert [b['cx'] for b in s.find('red', near=(90, 90))] == [100, 600], 'nearest first'
    assert s.find('red', min_area=100)[0]['cx'] == 600 and len(s.find('red', min_area=100)) == 1
    assert s.me('green')['cx'] == 500
    assert scene([blob('red', 100, 100, area=50), blob('red', 600, 100, area=900), blob('blue', 0, 0, area=9999, kind='frame')]).me()['cx'] == 600, 'without a colour the biggest thing, never a frame'
    s2 = scene([blob('green', 480, 700, area=600), blob('green', 900, 700, area=900)], state={'_me': (500, 700)})
    assert s2.me('green')['cx'] == 480, 'it keeps following the one nearest to where it was'
    assert s.lead(blob('red', 100, 100, vx=50, vy=-200), 1.0) == (150, 0), 'clamped to the screen'
    assert s.lead(blob('red', 100, 100, vx=50, vy=100), 2.0) == (200, 300)


def test_coming_is_about_the_path_not_the_distance():
    me = blob('green', 500, 700)
    s = scene([me])
    s.me('green')
    assert s.coming(blob('red', 500, 400, vy=300), 1.0), 'straight down at me, arrives in 1 s'
    assert not s.coming(blob('red', 800, 400, vy=300), 1.0), 'falls 300 px to my right'
    assert not s.coming(blob('red', 500, 100, vy=300), 1.0), 'too far to arrive within 1 s'
    assert s.coming(blob('red', 500, 100, vy=300), 3.0)
    assert not s.coming(blob('red', 500, 400, vy=-300), 2.0), 'moving away'
    assert not s.coming(blob('red', 500, 650), 1.0), 'a still blob is not coming'
    assert s.coming(blob('red', 560, 400, vy=300), 1.0, margin=60) and not s.coming(blob('red', 560, 400, vy=300), 1.0)


def test_dodge_and_steering_keys():
    s = scene([blob('green', 500, 700)])
    s.me()
    assert s.dodge_dir([blob('red', 560, 400)]) == 'ArrowLeft', 'threat to my right: go left'
    assert s.dodge_dir([blob('red', 440, 400)]) == 'ArrowRight'
    left = scene([blob('green', 60, 700)]); left.me()
    assert left.dodge_dir([blob('red', 20, 400)]) == 'ArrowRight', 'never into the wall'
    right = scene([blob('green', 950, 700)]); right.me()
    assert right.dodge_dir([blob('red', 990, 400)]) == 'ArrowLeft'
    t = blob('red', 800, 100)
    assert s.toward(t) == ['ArrowRight'] and s.away(t) == ['ArrowLeft']
    assert s.toward(t, 'xy') == ['ArrowRight', 'ArrowUp'] and s.away(t, 'xy') == ['ArrowLeft', 'ArrowDown']
    assert s.toward(blob('red', 505, 700)) == [], 'within 2% of the screen: no key'
    assert scene([]).toward(t) == [] and scene([]).dodge_dir([t]) in ('ArrowLeft', 'ArrowRight')


def line_frame(w=1000, h=800, x=700):
    a = np.zeros((h, w, 3), np.uint8)
    a[:, x - 3:x + 3] = (30, 220, 30)
    return a


def test_the_frame_is_built_when_read_and_a_colour_line_is_found():
    calls = []
    s = scene([], rgb=lambda: calls.append(1) or line_frame())
    assert not calls, 'a policy that only reads the blobs never builds the frame'
    m = s.color_mask((0, 150, 0), (110, 255, 110))
    assert calls == [1] and m.shape == (800, 1000) and m.sum() == 6 * 800
    x, y, n = s.centroid(m, rows=(0.4, 0.9))
    assert abs(x - 699.5) < 1 and 320 <= y <= 720 and n == 6 * 400
    assert s.centroid(s.color_mask((250, 0, 0), (255, 5, 5))) is None
    assert not s.rgb.flags.writeable
    assert scene([]).rgb.shape == (800, 1000, 3), 'no frame given: black, not a crash'


def test_numpy_and_cv2_keep_to_pixels_and_arrays():
    n = PA.np_for_policy()
    assert n.where(np.array([0, 1, 1]))[0].tolist() == [1, 2] and n.zeros((2, 2)).shape == (2, 2) and n.linalg.norm(np.array([3.0, 4.0])) == 5.0
    for bad in ('load', 'save', 'fromfile', 'memmap', 'loadtxt', 'ctypeslib', '__import__', '_core'):
        try:
            getattr(n, bad)
            assert False, bad
        except AttributeError:
            pass
    c = PA.cv2_for_policy()
    if c is None:
        return
    mask = c.inRange(line_frame(), (0, 150, 0), (110, 255, 110))
    assert int((mask > 0).sum()) == 6 * 800
    cnts, _ = c.findContours(mask, c.RETR_EXTERNAL, c.CHAIN_APPROX_SIMPLE)
    assert len(cnts) == 1 and c.boundingRect(cnts[0])[2] == 6
    for bad in ('imread', 'imwrite', 'VideoCapture', 'FileStorage', 'setNumThreads', '__loader__', '_native'):
        try:
            getattr(c, bad)
            assert False, bad
        except AttributeError:
            pass


def test_a_written_policy_can_use_all_of_it():
    from lv import code_check as CK
    code = ("def policy(scene):\n"
            "    line = scene.centroid(scene.color_mask((0, 150, 0), (110, 255, 110)), rows=(0.4, 0.9))\n"
            "    me = scene.me('green')\n"
            "    if line is None or me is None:\n        return ['ArrowUp']\n"
            "    k = np.sign(line[0] - me['cx'])\n"
            "    return ['ArrowRight'] if k > 0 else ['ArrowLeft']\n")
    fn = CK.compile_policy(code)
    s = scene([blob('green', 400, 700)], rgb=line_frame())
    assert fn(s) == ['ArrowRight']
    cv = ("def policy(scene):\n    m = cv2.inRange(scene.rgb, (0, 150, 0), (110, 255, 110))\n    return ['ArrowLeft'] if cv2.countNonZero(m) > 0 else []\n")
    if CK.CV2 is not None:
        assert CK.compile_policy(cv)(scene([], rgb=line_frame())) == ['ArrowLeft']
    bad = CK.compile_policy("def policy(scene):\n    return [str(np.load)]")
    try:
        bad(scene([]))
        assert False
    except AttributeError:
        pass
    try:
        CK.compile_policy("import os\ndef policy(scene):\n    return []")
        assert False, 'imports are still not allowed'
    except ImportError:
        pass


def test_the_prompt_tells_the_model_about_the_helpers():
    from lv import code_check as CK, code_prompts as P
    for word in ('scene.lead', 'scene.coming', 'scene.dodge_dir', 'scene.rgb', 'scene.color_mask', 'scene.centroid', "'handoff'"):
        assert word in P.SYSTEM, word
    assert ('cv2 (OpenCV)' in P.SYSTEM) == (CK.CV2 is not None)


def test_nearest_gives_one_blob_and_color_mask_matches_the_plain_comparison():
    s = scene([blob('red', 100, 100), blob('red', 600, 100), blob('green', 500, 700)])
    assert s.nearest('red', near=(590, 90))['cx'] == 600 and s.nearest('blue') is None
    assert isinstance(s.find('red'), list)
    rng = np.random.default_rng(1)
    a = rng.integers(0, 256, (60, 80, 3), dtype=np.uint8)
    lo, hi = (50, 20, 100), (200, 180, 255)
    want = np.all((a >= np.asarray(lo, np.uint8)) & (a <= np.asarray(hi, np.uint8)), axis=2)
    assert (scene([], w=80, h=60, rgb=a).color_mask(lo, hi) == want).all()
    import time as _t
    big = scene([], w=1600, h=1000, rgb=np.zeros((1000, 1600, 3), np.uint8))
    big.rgb
    t0 = _t.perf_counter(); big.color_mask((0, 150, 0), (100, 255, 100)); big.color_mask((0, 100, 200), (100, 200, 255))
    assert _t.perf_counter() - t0 < 0.15, 'two masks on a full frame stay well inside one step'
    assert big.rgb_s > 0


def test_past_frames_diff_and_small():
    a = np.zeros((40, 60, 3), np.uint8); b = a.copy(); b[10:14, 20:24] = (200, 100, 50)
    s = PA.PolicyScene(60, 40, [], rgb=b, past=lambda k: a if k <= 4 else None)
    d = s.diff(1)
    assert d.shape == (40, 60) and d.dtype == np.uint8 and int(d.max()) == 200 and int((d > 0).sum()) == 16
    assert s.diff(1, 2).shape == (20, 30) and s.small(4).shape == (10, 15, 3)
    assert s.past_rgb(5) is None and s.diff(0) is None
    assert PA.PolicyScene(60, 40, [], rgb=b).diff(1) is None and PA.PolicyScene(60, 40, [], rgb=b).past_rgb(1) is None


def test_blobs_from_pixels_track_velocity_and_work_with_the_helpers():
    state = {}
    def frame(x):
        a = np.zeros((100, 200, 3), np.uint8); a[40:50, x:x + 10] = (250, 10, 10); a[5:8, 150:152] = (250, 10, 10)
        return a
    objs = []
    for t, x in ((1.0, 20), (1.2, 40)):
        s = PA.PolicyScene(200, 100, [], t, rgb=frame(x), state=state)
        objs = s.blobs_from(s.color_mask((200, 0, 0), (255, 60, 60)), min_area=30)
    assert len(objs) == 1, 'the 6 px speck is dropped'
    b = objs[0]
    assert abs(b['cx'] - 45) <= 1 and abs(b['vx'] - 100) <= 6 and b['vy'] == 0 and b['area'] == 100, b
    assert s.me(among=objs) is b and abs(s.lead(b, 1.0)[0] - 145) <= 6 and s.color_at(45, 45) == (250, 10, 10)


def test_moving_blobs_are_what_changed_since_the_last_step():
    a = np.zeros((100, 200, 3), np.uint8); b = a.copy(); b[40:50, 60:70] = 255
    s = PA.PolicyScene(200, 100, [], 1.0, rgb=b, past=lambda k: a)
    mv = s.moving_blobs(min_area=20)
    assert len(mv) == 1 and 55 <= mv[0]['cx'] <= 75 and mv[0]['name'] == 'moving', mv
    assert PA.PolicyScene(200, 100, [], 1.0, rgb=b).moving_blobs() == []


def test_a_learned_picture_is_found_again_with_its_velocity_and_a_changing_health_bar_does_not_break_it():
    rng = np.random.RandomState(1)
    sprite = rng.randint(0, 255, (24, 24, 3)).astype(np.uint8)
    bg = (rng.randint(0, 40, (200, 400, 3))).astype(np.uint8)
    def frame(x, hp):
        a = bg.copy(); a[100:124, x:x + 24] = sprite; a[96:99, x:x + 24] = 0; a[96:99, x:x + int(24 * hp)] = (0, 255, 0); a[20:44, 300:324] = sprite[::-1]
        return a
    state = {}
    prev = frame(60, 1.0)
    s0 = PA.PolicyScene(400, 200, [], 1.0, rgb=frame(64, 1.0), state=state, past=lambda k: prev)
    me = {'cx': 64 + 12, 'cy': 112, 'w': 24, 'h': 24}
    assert s0.learn('ship', me)
    got = []
    for t, x, hp in ((1.2, 70, 0.6), (1.4, 80, 0.3)):
        s = PA.PolicyScene(400, 200, [], t, rgb=frame(x, hp), state=state)
        got = s.match('ship')
    assert got and abs(got[0]['cx'] - (80 + 12)) <= 3 and abs(got[0]['cy'] - 112) <= 3, got
    assert abs(got[0]['vx'] - 50) <= 15, got[0]
    assert PA.PolicyScene(400, 200, [], 2.0, rgb=bg, state=state).match('ship') == [], 'gone: nothing, not a guess'
    assert PA.PolicyScene(400, 200, [], 2.0, rgb=bg, state={}).match('nothing') == []


def test_the_object_library_learns_several_movers_and_finds_the_one_that_follows_the_keys():
    rng = np.random.RandomState(3)
    ship = rng.randint(60, 255, (24, 24, 3)).astype(np.uint8)
    rock = rng.randint(60, 255, (30, 30, 3)).astype(np.uint8)
    bg = rng.randint(0, 30, (300, 500, 3)).astype(np.uint8)
    def frame(px, ry, rx):
        a = bg.copy(); a[250:274, px:px + 24] = ship; a[ry:ry + 30, rx:rx + 30] = rock
        return a
    lib, state = PA.ObjectLibrary(), {}
    prev, px, found = frame(100, 20, 380), 100, []
    for step in range(40):
        key = 'ArrowRight' if (step // 6) % 2 == 0 else 'ArrowLeft'
        lib.keys = [key] if step else []
        px += 10 if key == 'ArrowRight' else -10
        cur = frame(px, 20 + 4 * step, 380 - 3 * step)
        sc = PA.PolicyScene(500, 300, [], 1.0 + 0.2 * step, rgb=cur, state=state, past=lambda k, pr=prev: pr, lib=lib)
        found = sc.objects(); pl = sc.player()
        prev = cur
    assert len(found) >= 2, found
    assert pl is not None and abs(pl['cx'] - (px + 12)) <= 6 and abs(pl['cy'] - 262) <= 6, (pl, px, found)
    rock_obj = [o for o in found if abs(o['cy'] - 262) > 40]
    assert rock_obj and (rock_obj[0]['follows_keys'] or 0) < 0.6, 'the rock drifts on its own: it is not the player'


def test_in_pixel_mode_the_policy_gets_only_the_picture_and_a_short_prompt():
    a = np.zeros((40, 60, 3), np.uint8); a[10:20, 10:20] = (200, 50, 50)
    v = PA.PixelView(PA.PolicyScene(60, 40, [], 1.0, rgb=a, state={}))
    assert v.w == 60 and v.rgb.shape == (40, 60, 3) and v.centroid(v.color_mask((150, 0, 0), (255, 100, 100)))[2] == 100 and v.small(2).shape[0] == 20
    for bad in ("me", "lead", "coming", "blobs_from", "moving_blobs", "match", "learn", "objects", "player", "foreground", "palette", "find", "nearest", "dodge_dir", "toward"):
        try:
            getattr(v, bad)
        except AttributeError as e:
            assert "only have the picture" in str(e)
        else:
            raise AssertionError(bad + " must be hidden")
    import importlib
    from lv import code_check as CK, code_prompts as P
    os.environ['GGA_CODE_API'] = 'pixels'
    try:
        ck = importlib.reload(CK)                     # PIXELS is read when the module loads; the prompts read it from there
        pr = importlib.reload(P)
        assert ck.PIXELS and len(pr.SYSTEM) < 6000 and "scene.rgb" in pr.SYSTEM and "blobs_from" not in pr.SYSTEM and "scene.me" not in pr.SYSTEM, len(pr.SYSTEM)
        fn = ck.compile_policy("def policy(scene):\n    return ['ArrowLeft'] if scene.rgb.min() == 0 else []")
        assert fn(ck._view(PA.PolicyScene(60, 40, [], 1.0, rgb=a, state={}))) == ['ArrowLeft']
    finally:
        os.environ['GGA_CODE_API'] = 'full'
        importlib.reload(CK)
        importlib.reload(P)


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_") and callable(f):
            f(); print("ok  ", n)
