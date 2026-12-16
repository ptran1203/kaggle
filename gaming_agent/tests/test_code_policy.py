"""Offline tests of agent_code.py (the model writes a control policy): the reply budget and the idle-policy rewrite.
Run from gaming_agent/:  python tests/test_code_policy.py"""
import json, os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("GGA_SCREENS", "0")   # the screen ledger calls the model in the background; its own test turns it on with a fake
os.environ.setdefault("GGA_SPEC", "0")   # the review-loop tests below are for the older review; the test cases have their own test
os.environ.setdefault("GGA_FIND_TRIES", "2")   # the finder test hands out two replies
os.environ.setdefault("GGA_CODE_API", "full")   # these tests drive policies that use the helpers; the pixel-only default has its own test
import test_loop  # noqa: F401  (sets up the import paths, the fake harness package and the env)
from PIL import Image

import agent_code as AC
from lv import code_check as CK, code_io as IO, code_prompts as P, code_write as W  # noqa: E402

import tempfile
from pathlib import Path
_tmp = Path(tempfile.mkdtemp())
AC.KIND = 'any'                       # the older tests play the controller in a game whose coach says nothing about THREAT
IO.LOG, IO.POLICY_DIR = _tmp / 'code_policies.log', _tmp / 'policies'          # the tests must not write into logs/


def test_a_reply_cut_by_the_budget_is_asked_again_with_more_room():
    budgets = []

    def fake(path, body, timeout=60):
        budgets.append(body['n_predict'])
        cut = body['n_predict'] < 4800
        return {'content': '    return []' if not cut else '    keys = [', 'stop_type': 'limit' if cut else 'word'}
    old = IO.server_json, IO.action_prefix
    IO.server_json, IO.action_prefix = fake, (lambda *a, **k: 'prompt')
    try:
        code = IO.ask_model('sys', 'text', Image.new('RGB', (64, 64)))
    finally:
        IO.server_json, IO.action_prefix = old
    assert budgets == [2400, 4800], budgets
    assert code.endswith('return []') and CK.compile_policy(code)(types.SimpleNamespace(blobs=[])) == []
    budgets.clear()
    IO.server_json, IO.action_prefix = (lambda p, b, timeout=60: (budgets.append(b['n_predict']), {'content': 'x', 'stop_type': 'limit'})[1]), (lambda *a, **k: 'p')
    try:
        IO.ask_model('sys', 'text', Image.new('RGB', (64, 64)))
    finally:
        IO.server_json, IO.action_prefix = old
    assert budgets == [2400, 4800], 'the budget stops at the maximum'


def test_a_policy_that_presses_nothing_is_rewritten_during_the_attempt_and_replaced_at_once():
    written = []
    good = "def policy(scene):\n    return ['ArrowRight']"

    def fake_write(text, image, trace, tries=3, end_image=None, full=None):
        written.append(text)
        return good, CK.compile_policy(good), 0
    old = W.write_policy
    W.write_policy = fake_write
    agent = AC.Agent.__new__(AC.Agent)                      # not __init__: it starts the model server
    agent.pool = AC.ThreadPoolExecutor(1)
    agent.reset_game()
    agent.base = types.SimpleNamespace(general=None, step=lambda obs, tools: AC.Action('sequence', {'steps': [{'keys': [], 'duration_ms': 200}]}))     # no model: the general agent is a stub
    try:
        info = {'description': 'Dodge.', 'controls': 'Arrows.', 'width': test_loop.W, 'height': test_loop.H, 'game_id': 'fake', 'title': 'fake', 'genre': 'x'}
        idle = "def policy(scene):\n    return []"
        agent.policy, agent.code = CK.compile_policy(idle), idle
        agent.key = (info['game_id'], info['description'])
        agent.want_rewrite = False
        keys_seen, t = [], 0.0
        for i in range(200):
            jpg = test_loop.frame(i, moving=(i % 20) < 6)          # a screen that keeps going still: attempts flicker, the ledger must survive that
            obs = types.SimpleNamespace(image=jpg, elapsed_s=t, info=info, frames=[(t, jpg)], held={}, last_action={'tool': None, 'ok': True, 'error': None}, program_left_s=0.0)
            a = agent.step(obs, [])
            if agent.pending is not None:
                agent.pending.result(10)
            keys_seen.append(a.params['steps'][0]['keys'] if a.tool == 'sequence' and a.params.get('steps') else None)
            t = round(t + 0.2, 3)
        assert written, 'no rewrite was asked'
        assert 'pressed no key in' in written[0] and 'return []' in written[0], written[0][-500:]
        assert agent.policy is not None and agent.code == good, 'the rewritten policy plays at once'
        assert ['ArrowRight'] in keys_seen, 'the new policy pressed keys in the same attempt'
        assert len(written) <= 3, 'rewrites are capped'
    finally:
        W.write_policy = old


def test_every_policy_is_saved_as_a_file_with_its_result_and_rejected_ones_too():
    import shutil
    shutil.rmtree(IO.POLICY_DIR, ignore_errors=True)
    IO.FILES.update(game='fake', n=0)
    broken = 'def policy(scene):\n    keys = ['
    good = "def policy(scene):\n    return ['ArrowLeft']"
    replies = [broken, STRAT_OK]
    old = IO.ask_model, IO.see_line
    IO.ask_model, IO.see_line = (lambda system, text, image: FIND_OK if system is P.FIND_SYSTEM else replies.pop(0)), (lambda image, q: 'a line')
    W.FIND_CACHE.update(game=None, code=None, fn=None)
    try:
        code, fn, tries = W.write_policy('brief', Image.new('RGB', (64, 64)), _recorded(), tries=3)
    finally:
        IO.ask_model, IO.see_line = old
        W.FIND_CACHE.update(game=None, code=None, fn=None)
    assert tries == 1 and code.endswith(STRAT_OK)
    names = sorted(f.name for f in IO.POLICY_DIR.iterdir() if f.suffix == '.py')
    assert names == ['rejected_fake_01.py'], names
    recs = [json.loads(l) for l in (IO.LOG.parent / 'policy_writes.jsonl').read_text().splitlines()]
    ptries = [t for t in recs[-1]['tries'] if t['stage'] == 'policy']
    assert recs[-1]['outcome'] == 'accepted' and len(ptries) == 2 and ptries[0]['file'] == 'rejected_fake_01.py' and ptries[0]['problem'], recs[-1]
    text = (IO.POLICY_DIR / names[0]).read_text()
    assert text.startswith('# REJECTED (try 1): it does not compile') and 'keys = [' in text
    path = IO.save_policy(good, 'accepted after 2 tries')
    IO.note_file(path, 'attempt 1: survived 12.3s score=None idle=0%')
    text = path.read_text()
    assert path.name == 'policy_fake_02.py' and text.splitlines()[0] == '# accepted after 2 tries' and text.splitlines()[-1].startswith('# attempt 1: survived 12.3s')
    compile(text, 'policy_fake_02.py', 'exec')                       # the file is a valid Python file


def test_the_policy_is_rewritten_on_a_timer_with_its_numbers_and_an_idle_rewrite_rolls_back():
    written, pending_codes = [], [
        "def policy(scene):\n    return []",                       # the first rewrite is an idle one
    ]

    def fake_write(text, image, trace, tries=3, end_image=None, full=None):
        written.append(text)
        code = pending_codes.pop(0) if pending_codes else "def policy(scene):\n    return ['ArrowUp']"
        return code, CK.compile_policy(code), 0
    old_w, old_every = W.write_policy, AC.POLICY_EVERY_S
    W.write_policy, AC.POLICY_EVERY_S = fake_write, 6.0
    agent = AC.Agent.__new__(AC.Agent)
    agent.pool = AC.ThreadPoolExecutor(1)
    agent.reset_game()
    agent.base = types.SimpleNamespace(general=types.SimpleNamespace(score_all=[(1.0, '10'), (4.0, '30')]),
                                       step=lambda obs, tools: AC.Action('sequence', {'steps': [{'keys': [], 'duration_ms': 200}]}))
    try:
        info = {'description': 'Dodge.', 'controls': 'Arrows.', 'width': test_loop.W, 'height': test_loop.H, 'game_id': 'fake', 'title': 'f', 'genre': 'x'}
        first = "def policy(scene):\n    return ['ArrowLeft']"
        agent.policy, agent.code, agent.key, agent.want_rewrite = CK.compile_policy(first), first, (info['game_id'], info['description']), False
        agent.written_t = 0.0
        t, played = 0.0, []
        for i in range(260):
            jpg = test_loop.frame(i)
            obs = types.SimpleNamespace(image=jpg, elapsed_s=t, info=info, frames=[(t, jpg)], held={}, last_action={'tool': None, 'ok': True, 'error': None}, program_left_s=0.0)
            a = agent.step(obs, [])
            if agent.pending is not None:
                agent.pending.result(10)
            played.append((a.meta or {}).get('cmd', ''))
            t = round(t + 0.2, 3)
        assert written and 'HOW YOUR RUNNING POLICY DID' in written[0] and 'ArrowLeft x' in written[0] and "return ['ArrowLeft']" in written[0], written[0][-700:]
        assert 'score readings 30 -> 30' in written[0] or 'score readings 10 -> 30' in written[0], 'the score readings of its life are in the numbers'
        assert any('ArrowUp' in c for c in played), 'a later periodic rewrite played'
        log = IO.LOG.read_text()
        assert '[policy idle]' in log and '[policy rollback]' in log, 'the idle replacement was rolled back to the version that pressed keys'
        assert len(agent.versions) >= 1 and agent.versions[0]['steps'] >= AC.IDLE_MIN_STEPS
    finally:
        W.write_policy, AC.POLICY_EVERY_S = old_w, old_every


def _wake_agent(policy_code, rewrite_code=None):
    written = []

    def fake_write(text, image, trace, tries=3, end_image=None, full=None):
        written.append(text)
        code = rewrite_code or policy_code
        return code, CK.compile_policy(code), 0
    agent = AC.Agent.__new__(AC.Agent)
    agent.pool = AC.ThreadPoolExecutor(1)
    agent.reset_game()
    agent.base = types.SimpleNamespace(general=None, step=lambda obs, tools: AC.Action('sequence', {'steps': [{'keys': ['Enter'], 'duration_ms': 200}]}))      # the general agent: Enter
    info = {'description': 'Dodge.', 'controls': 'Arrows.', 'width': test_loop.W, 'height': test_loop.H, 'game_id': 'fake', 'title': 'f', 'genre': 'x'}
    agent.policy, agent.code, agent.key, agent.want_rewrite, agent.written_t = CK.compile_policy(policy_code), policy_code, (info['game_id'], info['description']), False, 0.0
    return agent, info, written, fake_write


def _play(agent, info, frames_at, n=80, white_at=None):
    """Step n frames 0.2 s apart; a white screen at the steps in white_at (a scene change). Returns the keys of every played step."""
    import io
    played, t = [], 0.0
    white = io.BytesIO(); Image.new('RGB', (test_loop.W, test_loop.H), (255, 255, 255)).save(white, 'JPEG'); white = white.getvalue()
    for i in range(n):
        jpg = white if white_at and i in white_at else test_loop.frame(i)
        obs = types.SimpleNamespace(image=jpg, elapsed_s=t, info=info, frames=[(t, jpg)], held={}, last_action={'tool': None, 'ok': True, 'error': None}, program_left_s=0.0)
        a = agent.step(obs, [])
        if agent.pending is not None:
            agent.pending.result(10)
        played.append(a.params['steps'][0]['keys'] if a.tool == 'sequence' and a.params.get('steps') else None)
        t = round(t + 0.2, 3)
    return played


def test_handoff_is_read_from_the_policy_return():
    assert CK.handoff_reason('handoff') == '' and CK.handoff_reason(('handoff', 'a menu I do not know')) == 'a menu I do not know'
    assert CK.handoff_reason(['ArrowLeft']) is None and CK.handoff_reason((['ArrowLeft'], (3, 4))) is None and CK.handoff_reason(None) is None


def test_a_live_policy_gets_the_frame_and_the_helpers_and_its_step_time_is_in_the_numbers():
    agent, info, written, fake = _wake_agent("def policy(scene):\n    h, w, c = scene.rgb.shape\n    me = scene.me()\n    return ['ArrowRight'] if (w, h) == (scene.w, scene.h) and (me is None or scene.lead(me, 1.0)) else ['ArrowLeft']")
    played = _play(agent, info, None, n=40)
    assert ['ArrowRight'] in played and ['ArrowLeft'] not in played, 'scene.rgb has the frame size the blobs use'
    assert agent.cur and agent.cur['ms'] > 0 and 'ms per step' in agent._kpi(agent.cur, 8.0), agent.cur


def test_the_self_check_runs_policies_that_read_pixels_on_recorded_scenes():
    import io
    trace = []
    for i in range(20):
        img = Image.open(io.BytesIO(test_loop.frame(i))).convert('RGB')
        trace.append(AC.S.analyze(img, trace[-1] if trace else None, 0.2))
    pix = CK.compile_policy("def policy(scene):\n    m = scene.color_mask((200, 0, 0), (255, 120, 120))\n    c = scene.centroid(m)\n    return ['ArrowLeft'] if c is None or c[0] < scene.w / 2 else ['ArrowRight']")
    r = CK.self_check(pix, trace, True)
    assert r is None or 'does not react' in r, r                       # it ran on every recorded scene without raising and within the time limit
    assert CK.self_check(CK.compile_policy("def policy(scene):\n    return scene.rgb.nonexistent"), trace, True).startswith('it raised')
    assert CK.self_check(CK.compile_policy("def policy(scene):\n    return 'handoff'"), trace, False) is None, 'a handoff is a valid return'

def test_a_pixel_policy_is_not_rejected_for_the_time_the_frame_takes_and_a_really_slow_one_is():
    import io
    trace = []
    for i in range(20):
        img = Image.open(io.BytesIO(test_loop.frame(i))).convert('RGB')
        trace.append(AC.S.analyze(img, trace[-1] if trace else None, 0.2))
    pix = CK.compile_policy("def policy(scene):\n    a = scene.centroid(scene.color_mask((0, 150, 0), (110, 255, 110)), rows=(0.3, 0.7))\n    b = scene.centroid(scene.color_mask((0, 100, 200), (100, 200, 255)))\n    return ['ArrowLeft'] if a is None else ['ArrowRight']")
    r = CK.self_check(pix, trace, False)
    assert r is None, r
    slow = CK.compile_policy("def policy(scene):\n    t = 0\n    for i in range(8000000):\n        t += i\n    return ['ArrowLeft']")
    r = CK.self_check(slow, trace, False)
    assert r and r.startswith('it is too slow') and 'ms per call' in r, r


def test_key_names_are_forgiven_and_isinstance_is_available():
    assert CK.parse_out(['enter'], 100, 100)[0] == ['Enter'] and CK.parse_out('ArrowLeft', 100, 100)[0] == ['ArrowLeft']
    assert CK.parse_out(('space', (5, 6)), 100, 100) == (['Space'], [], (5, 6))
    assert CK.parse_out(['arrowleft', 'mouse'], 100, 100) == (['ArrowLeft'], ['left'], None)
    try:
        CK.parse_out(['banana'], 100, 100)
        assert False
    except ValueError:
        pass
    assert CK.compile_policy("def policy(scene):\n    return ['ArrowLeft'] if isinstance(scene.t, float) else []")(types.SimpleNamespace(t=1.0)) == ['ArrowLeft']


def test_the_controller_plays_only_hostile_real_time_games():
    def general(threat, pace='fast'):
        return types.SimpleNamespace(game_model={'THREAT': threat} if threat else {}, nt=types.SimpleNamespace(pace=pace))
    old_kind, old_w = AC.KIND, W.write_policy
    AC.KIND = 'hostile'
    try:
        agent, info, written, fake = _wake_agent("def policy(scene):\n    return ['ArrowRight']")
        for threat, pace, want in (('hostile, shots kill me in seconds', 'fast', True), ('Hostile', 'medium', True), ('benign, waiting only wastes time', 'fast', False),
                                   ('none, nothing happens until I act', 'turn', False), ('hostile, but', 'turn', False), ('hostile', 'slow', False), (None, 'fast', False)):
            agent.base.general = general(threat, pace)
            assert agent.eligible() is want, (threat, pace)
        agent.base.general = None
        assert agent.eligible() is False, 'before the coach has spoken the general agent plays'
        AC.KIND = 'any'
        assert agent.eligible() is True
        AC.KIND = 'hostile'
        W.write_policy = fake
        agent.base.general = general('benign, the road just scrolls')
        played = _play(agent, info, None, n=40)
        assert ['ArrowRight'] not in played and ['Enter'] in played and not written, 'a benign game: the general agent plays, no policy is written'
        agent2, info2, written2, fake2 = _wake_agent("def policy(scene):\n    return ['ArrowRight']")
        W.write_policy = fake2
        agent2.base.general = general('hostile, falling blocks')
        played = _play(agent2, info2, None, n=40)
        assert ['ArrowRight'] in played, 'a hostile game: the policy plays'
        assert "[controller] on" in IO.LOG.read_text() and "[controller] off" in IO.LOG.read_text()
    finally:
        AC.KIND, W.write_policy = old_kind, old_w


def _play_moving(agent, info, pattern):
    """One step per entry of `pattern` (True = the screen moves, False = it stays put); returns (mode, keys) of every step."""
    out, t = [], 0.0
    for i, moving in enumerate(pattern):
        jpg = test_loop.frame(i, moving=moving)
        obs = types.SimpleNamespace(image=jpg, elapsed_s=t, info=info, frames=[(t, jpg)], held={}, last_action={'tool': None, 'ok': True, 'error': None}, program_left_s=0.0)
        a = agent.step(obs, [])
        if agent.pending is not None:
            agent.pending.result(10)
        out.append(((a.meta or {}).get('mode'), a.params['steps'][0]['keys'] if a.tool == 'sequence' and a.params.get('steps') else None))
        t = round(t + 0.2, 3)
    return out


def test_the_restart_key_is_read_from_the_start_line():
    assert AC.restart_key('Press Space.') == 'Space' and AC.restart_key('Press the Space bar to start or restart') == 'Space'
    assert AC.restart_key('Tap Enter to play again') == 'Enter' and AC.restart_key('press RETURN') == 'Enter'
    assert AC.restart_key('Press R after game over') == 'r' and AC.restart_key('click the PLAY button') is None
    assert AC.restart_key('press a button to start') is None and AC.restart_key(None) is None and AC.restart_key('') is None


def test_after_a_death_the_controller_presses_the_start_key_itself_and_then_hands_over():
    agent, info, written, fake = _wake_agent("def policy(scene):\n    return ['ArrowRight']")
    old_w = W.write_policy
    W.write_policy = fake
    try:
        return _restart_checks(agent, info)
    finally:
        W.write_policy = old_w


def _restart_checks(agent, info):
    agent.base.general = types.SimpleNamespace(game_model={'START': 'Press Space.'}, nt=types.SimpleNamespace(pace='fast'), score_all=[])
    steps = _play_moving(agent, info, [True] * 20 + [False] * 40)             # it dies and the screen stays dead
    modes = [m for m, _ in steps]
    presses = [i for i, (m, k) in enumerate(steps) if m == 'restart' and k == ['Space'] and i >= 20]      # (step 0: the title screen, before the game ever moved, also gets the start key)
    assert len(presses) == AC.RESTART_TRIES, presses
    assert all(b - a >= 5 for a, b in zip(presses, presses[1:])), 'one press a second, not every step'
    assert 'restart' in modes and ['Enter'] in [k for m, k in steps[presses[-1]:]], 'after the tries the general agent (the stub presses Enter) plays'
    assert steps[:20].count(('code', ['ArrowRight'])) >= 15
    agent2, info2, written2, fake2 = _wake_agent("def policy(scene):\n    return ['ArrowRight']")
    agent2.base.general = types.SimpleNamespace(game_model={'START': 'Press Space.'}, nt=types.SimpleNamespace(pace='fast'), score_all=[])
    steps2 = _play_moving(agent2, info2, [True] * 20 + [False] * 10 + [True] * 20)          # the restart works: the screen moves again
    assert any(m == 'restart' and k == ['Space'] for m, k in steps2) and ['Enter'] not in [k for _, k in steps2], 'no model call was needed'
    assert steps2[-1] == ('code', ['ArrowRight']) and agent2.restart_tries == 0, 'the controller plays again and the count starts over'


def test_no_scripted_restart_for_a_click_start_or_when_it_is_off():
    agent, info, written, fake = _wake_agent("def policy(scene):\n    return ['ArrowRight']")
    agent.base.general = types.SimpleNamespace(game_model={'START': 'Click the PLAY button.'}, nt=types.SimpleNamespace(pace='fast'), score_all=[])
    assert 'restart' not in [m for m, _ in _play_moving(agent, info, [True] * 20 + [False] * 20)]
    agent, info, written, fake = _wake_agent("def policy(scene):\n    return ['ArrowRight']")
    agent.base.general = types.SimpleNamespace(game_model={'START': 'Press Space.'}, nt=types.SimpleNamespace(pace='fast'), score_all=[])
    old = AC.FAST_RESTART
    AC.FAST_RESTART = False
    try:
        assert 'restart' not in [m for m, _ in _play_moving(agent, info, [True] * 20 + [False] * 20)]
    finally:
        AC.FAST_RESTART = old


def _recorded(n=30):
    import io
    trace = []
    for i in range(n):
        img = Image.open(io.BytesIO(test_loop.frame(i))).convert('RGB')
        scn = AC.S.analyze(img, trace[-1] if trace else None, 0.2)
        scn['_small'] = AC.np.asarray(img.resize((scn['w'] // 4, scn['h'] // 4)), dtype=AC.np.uint8)
        trace.append(scn)
    return trace


GOOD_SEEN = "def policy(scene):\n    c = scene.centroid(scene.color_mask((235, 235, 235), (255, 255, 255)))\n    m = {'cx': c[0], 'cy': c[1], 'w': 80, 'h': 80} if c else None\n    scene.state['seen'] = {'player': m, 'hazards': [], 'targets': []}\n    return ['ArrowLeft'] if m and m['cx'] < scene.w / 2 else ['ArrowRight']"
BAND_SEEN = "def policy(scene):\n    c = scene.centroid(scene.color_mask((235, 235, 235), (255, 255, 255)))\n    m = {'cx': c[0]} if c else None\n    scene.state['seen'] = {'player': {'cx': scene.w / 2, 'cy': scene.h - 10, 'w': scene.w, 'h': 60}}\n    return ['ArrowLeft'] if m and m['cx'] < scene.w / 2 else ['ArrowRight']"


def test_the_perception_numbers_catch_a_band_a_missing_record_a_lost_player_and_a_jumping_one():
    trace = _recorded()
    runs = lambda code: CK.perception_run(CK.compile_policy(code), trace)
    assert CK.perception_numbers(runs(GOOD_SEEN)) is None, CK.perception_numbers(runs(GOOD_SEEN))
    assert "did not set scene.state['seen']" in CK.perception_numbers(runs("def policy(scene):\n    return ['ArrowLeft']"))
    assert 'covers more than 5%' in CK.perception_numbers(runs(BAND_SEEN))
    assert 'only 0 of' in CK.perception_numbers(runs("def policy(scene):\n    scene.state['seen'] = {'player': None}\n    return []"))
    jump = "def policy(scene):\n    n = scene.state.get('n', 0) + 1\n    scene.state['n'] = n\n    scene.state['seen'] = {'player': {'cx': 30 if n % 2 else scene.w - 30, 'cy': 50, 'w': 20, 'h': 20}}\n    return []"
    assert 'jumps across the screen' in CK.perception_numbers(runs(jump))
    static = "def policy(scene):\n    scene.state['seen'] = {'player': {'cx': 400, 'cy': 300, 'w': 20, 'h': 20}}\n    return []"
    assert CK.perception_numbers(runs(static)) is None, 'no keys were pressed on the recording: a still player is fine'
    for scn in trace:
        scn['_keys'] = ['ArrowRight']
    assert 'never moved' in CK.perception_numbers(runs(static))
    assert CK.seen_of({'seen': 'junk'}) is None and CK.seen_of({'seen': {'player': (5, 6), 'hazards': [(1, 2, 3, 4)], 'targets': [{'cx': 1, 'cy': 1}]}}) == ((5.0, 6.0, 16.0, 16.0), [(1.0, 2.0, 3.0, 4.0)], [(1.0, 1.0, 16.0, 16.0)])


def test_no_policy_is_written_while_no_test_frame_shows_a_player_until_the_waits_run_out():
    IO.FILES.update(game='fake_menu', n=0, menu_waits=0)
    trace = _recorded()
    asked = []
    old = IO.ask_model, IO.see_line, IO.ask_text, W.SPEC
    try:
        W.SPEC = True
        IO.ask_model, IO.see_line = (lambda system, text, image: asked.append(text) or GOOD_SEEN), (lambda image, q: 'a title screen')
        IO.ask_text = lambda system, q, image, n=200: "PLAYER: NONE\nHAZARDS: NONE\nTARGETS: NONE"
        W.SPEC_CACHE.update(game=None, spec=None)
        try:
            W.write_policy('Game: g\nBrief: b', Image.new('RGB', (64, 64)), trace, tries=1)
            raise AssertionError('a menu screen must not get a policy yet')
        except W.NotPlaying:
            pass
        assert not asked and W.SPEC_CACHE['spec'] is None, 'the model must not be asked for code, and the menu answer is not cached'
        IO.FILES['menu_waits'] = W.MENU_WAITS_MAX                         # waited long enough: write from what there is
        assert W.write_policy('Game: g\nBrief: b', Image.new('RGB', (64, 64)), trace, tries=1)[2] == 0 and asked
    finally:
        IO.ask_model, IO.see_line, IO.ask_text, W.SPEC = old
        W.SPEC_CACHE.update(game=None, spec=None)
        IO.FILES['menu_waits'] = 0


def test_the_screen_ledger_is_one_background_job_at_a_time_and_the_writer_is_shown_the_restart_screen():
    import shutil
    from lv import judge as J
    shutil.rmtree(IO.POLICY_DIR, ignore_errors=True)
    p = IO.parse_screen("KIND: death | NOTE: game over, results | BUTTON: 50 62.5")
    assert p == {'kind': 'death', 'note': 'game over, results', 'button': (50.0, 62.5)}, p
    assert IO.parse_screen("KIND: playing | NOTE: ship and asteroids | BUTTON: none")['button'] is None and IO.parse_screen("nonsense") is None and IO.parse_screen("KIND: sleeping") is None
    calls = []
    old = AC.SCREENS, IO.screen_line
    try:
        AC.SCREENS = True
        IO.screen_line = lambda image: calls.append(1) or "KIND: death | NOTE: game over | BUTTON: 50 60"
        agent, info, written, fake = _wake_agent("def policy(scene):\n    return ['ArrowRight']")
        _play(agent, info, None, n=100)                       # 20 s of steps, 5 per second
        J.wait()
        assert 1 <= len(calls) <= 6, f"{len(calls)} looks in 20 s: one every {AC.SCREEN_EVERY_S:g} s at most"
        rs = agent._restart_screen()
        assert rs is not None and rs['kind'] == 'death' and abs(rs['button_px'][0] - 0.5 * test_loop.W) < 1 and rs['thumb'].size[0] <= 640
        lines = [json.loads(l) for l in (IO.LOG.parent / 'screens.jsonl').read_text().splitlines()]
        assert lines and lines[-1]['kind'] == 'death' and (IO.POLICY_DIR / lines[-1]['image']).is_file()
        texts, images = [], []
        old_ask = IO.ask_model, IO.see_line, W.SPEC
        try:
            W.SPEC = False
            IO.ask_model, IO.see_line = (lambda system, text, image: texts.append(text) or images.append(image) or (FIND_OK if system is P.FIND_SYSTEM else STRAT_OK)), (lambda image, q: 'a line')
            IO.FILES['restart'] = rs
            W.FIND_CACHE.update(game=None, code=None, fn=None)
            W.write_policy('Game: g\nBrief: b', Image.new('RGB', (320, 200)), _recorded(), tries=1)
            assert "Picture 2: a death screen" in texts[-1] and "game over" in texts[-1] and "(320, 240)" in texts[-1], texts[-1][-500:]
            assert isinstance(images[-1], list) and [im.size for im in images[-1]][0] == (320, 200) and images[-1][1].size[0] <= 640, 'two separate pictures, the first one at its own size'
            IO.FILES['restart'] = None
            texts.clear(); images.clear()
            W.write_policy('Game: g\nBrief: b', Image.new('RGB', (320, 200)), _recorded(), tries=1)
            assert not isinstance(images[-1], list), 'without a restart screen the writer gets the one picture as before'
        finally:
            IO.ask_model, IO.see_line, W.SPEC = old_ask
            IO.FILES['restart'] = None
    finally:
        AC.SCREENS, IO.screen_line = old


def test_a_menu_with_a_moving_background_is_not_playing_when_the_screen_record_says_menu():
    from lv import judge as J
    state = {"kind": "menu"}
    old = AC.SCREENS, IO.screen_line
    try:
        AC.SCREENS = True
        IO.screen_line = lambda image: "KIND: %s | NOTE: title screen | BUTTON: 50 60" % state["kind"]
        agent, info, written, fake = _wake_agent("def policy(scene):\n    return ['ArrowRight']")
        agent.screen_t = -1e9
        played, alive, t = [], [], 0.0
        for i in range(120):
            if i == 60:
                state["kind"] = "playing"
            jpg = test_loop.frame(i)                                  # every frame differs: pixels alone say playing
            obs = types.SimpleNamespace(image=jpg, elapsed_s=t, info=info, frames=[(t, jpg)], held={}, last_action={'tool': None, 'ok': True, 'error': None}, program_left_s=0.0)
            a = agent.step(obs, [])
            J.wait()
            alive.append(agent.alive)
            played.append(a.params['steps'][0]['keys'] if a.tool == 'sequence' and a.params.get('steps') else None)
            t = round(t + 0.2, 3)
        assert not any(alive[5:55]) and ['ArrowRight'] not in played[5:55], 'a menu is not played'
        assert all(alive[85:]) and ['ArrowRight'] in played[85:], 'once the record says playing the policy plays'
        assert '[screen] not playing' in IO.LOG.read_text() and '[screen] playing' in IO.LOG.read_text()
    finally:
        AC.SCREENS, IO.screen_line = old


def test_the_trace_keeps_recorded_pixels():
    agent, info, written, fake = _wake_agent("def policy(scene):\n    return ['ArrowRight']")
    _play(agent, info, None, n=12)
    sm = agent.trace[-1]['_small']          # the blob finder's own shrunk frame (scene2: its own scale, int16): same shape as the screen, 3 channels
    assert agent.trace and sm.shape[2] == 3 and abs(sm.shape[1] / sm.shape[0] - agent.trace[-1]['w'] / agent.trace[-1]['h']) < 0.05


def test_helpers_and_constants_a_policy_defines_at_module_level_are_visible_inside_it():
    code = "LIMIT = 5\n\ndef helper(x):\n    return x + 1\n\ndef policy(scene):\n    return ['ArrowLeft'] if helper(1) < LIMIT else []"
    assert CK.compile_policy(code)(None) == ['ArrowLeft']


def test_a_policy_can_look_at_the_frames_before_the_current_one():
    code = ("def policy(scene):\n    d = scene.diff(1, 4)\n    scene.state['n'] = scene.state.get('n', 0) + 1\n"
            "    scene.state.setdefault('none', 0)\n    if d is None:\n        scene.state['none'] += 1\n"
            "    scene.state['p4'] = scene.past_rgb(4) is not None\n    return ['ArrowRight'] if scene.state['n'] % 2 else ['ArrowLeft']")
    agent, info, written, fake = _wake_agent(code)
    played = _play(agent, info, None, n=30)
    assert played[-1] in (['ArrowRight'], ['ArrowLeft']) and not any(k == ['Enter'] for k in played[10:]), played[-5:]
    assert agent.pstate.get('p4') is True and agent.pstate['none'] <= 4, agent.pstate


def test_with_flash_next_every_model_call_of_the_controller_goes_through_the_backend_not_the_llama_server():
    calls = []

    def fake_generate(system, images, text, prefill, max_new, mode, budget=None, on_partial=None):
        calls.append((mode, len(images), max_new))
        return replies.pop(0)

    def no_server(*a, **k):
        raise AssertionError('server_json (the llama-server) must not be called with Flash-Next')
    old = IO.FLASH, IO.MANAGER.generate, IO.server_json
    IO.FLASH, IO.MANAGER.generate, IO.server_json = True, fake_generate, no_server
    img = Image.new('RGB', (64, 64))
    try:
        replies = ["Here it is:\n```python\ndef policy(scene):\n    return ['ArrowLeft']\n```\nDone."]
        code = IO.ask_model('sys', 'text', img)
        assert code == "def policy(scene):\n    return ['ArrowLeft']" and CK.compile_policy(code)(types.SimpleNamespace(blobs=[])) == ['ArrowLeft']
        replies = ["    return ['ArrowUp']"]
        assert IO.ask_model('sys', 'text', img) == "def policy(scene):\n    return ['ArrowUp']"        # a bare body gets the header
        replies = ['SEE: the player is at the bottom']
        assert IO.see_line(img, 'where?') == 'the player is at the bottom'
        assert [c[0] for c in calls] == ['judge'] * 3 and all(c[1] == 1 for c in calls), calls
    finally:
        IO.FLASH, IO.MANAGER.generate, IO.server_json = old


def test_an_attempt_can_start_before_any_policy_exists_when_code_is_the_only_arm():
    agent = AC.Agent.__new__(AC.Agent)
    agent.pool = AC.ThreadPoolExecutor(1)
    agent.reset_game()
    old = AC.ARMS
    AC.ARMS = ['code']
    try:
        assert agent.policy is None and agent.pick_arm() == 'code'          # was an IndexError: every attempt start without a policy lost the step
        agent.start_attempt()
        assert agent.arm == 'code' and agent.want_rewrite
        agent.duds['code'] = 2
        assert agent.pick_arm() == 'code'
    finally:
        AC.ARMS = old


def test_a_retry_is_sampled_hotter_and_told_when_it_repeats_the_earlier_code():
    shutil_ok = IO.POLICY_DIR.mkdir(parents=True, exist_ok=True)
    IO.FILES.update(game='fake_retry', n=0)
    trace = _recorded()
    seen_t, texts = [], []
    def ask(system, text, image):
        seen_t.append(IO.POLICY_TEMP["t"]); texts.append(text)
        return "def find(scene):\n    return ["
    old = IO.ask_model, IO.see_line, W.SPEC, W.LOOK, W.FIND_TRIES
    try:
        IO.ask_model, IO.see_line, W.SPEC, W.LOOK, W.FIND_TRIES = ask, (lambda image, q: 'a line'), False, False, 3
        W.FIND_CACHE.update(game=None, code=None, fn=None)
        try:
            W.write_policy('Game: g\nBrief: b', Image.new('RGB', (64, 64)), trace, tries=3)
        except ValueError:
            pass
    finally:
        IO.ask_model, IO.see_line, W.SPEC, W.LOOK, W.FIND_TRIES = old
    assert seen_t == [0.2, 0.5, 0.8][:len(seen_t)] and len(seen_t) == 3, seen_t
    assert "same code as an earlier try" in texts[2], texts[2][-300:]


def test_a_policy_can_catch_exceptions_with_the_usual_names():
    fn = CK.compile_policy("def policy(scene):\n    try:\n        return [1 / 0]\n    except Exception:\n        return ['ArrowLeft']")
    assert fn(None) == ['ArrowLeft']
    fn = CK.compile_policy("def policy(scene):\n    try:\n        return [{}['x']]\n    except (KeyError, ValueError):\n        return ['ArrowRight']")
    assert fn(None) == ['ArrowRight']


def test_the_writer_sees_a_gridded_frame_picks_regions_and_gets_crops_with_their_measured_colour():
    import numpy as np
    full = np.full((1000, 1600, 3), (30, 34, 40), np.uint8)
    full[480:520, 780:820] = (210, 60, 50)                  # a red thing at (800, 500)
    full = Image.fromarray(full)
    g = W.grid_image(full)
    assert g.size[0] == 960 and g.size[1] == 600
    asked = []
    def ask_t(system, q, image, n=200):
        asked.append((q, image)); return "CROP: 770 470 830 530 - an enemy\nCROP: 10 10 12 12 - too small\nnonsense"
    seen_pics, texts = [], []
    def ask(system, text, image):
        seen_pics.append(image); texts.append(text); return FIND_OK if system is P.FIND_SYSTEM else STRAT_OK
    import shutil
    shutil.rmtree(IO.POLICY_DIR, ignore_errors=True)
    IO.FILES.update(game='fake_look', n=0, restart=None)
    old = IO.ask_model, IO.see_line, IO.ask_text, W.SPEC
    W.FIND_CACHE.update(game=None, code=None, fn=None)
    try:
        IO.ask_model, IO.see_line, IO.ask_text, W.SPEC = ask, (lambda image, q: 'a line'), ask_t, False
        code, fn, tries = W.write_policy('Game: g\nBrief: b', Image.new('RGB', (64, 64)), _recorded(), tries=1, full=full)
    finally:
        IO.ask_model, IO.see_line, IO.ask_text, W.SPEC = old
        W.FIND_CACHE.update(game=None, code=None, fn=None)
    assert "1600x1000" in asked[0][0] and "CROP:" in asked[0][0]
    assert isinstance(seen_pics[0], list) and len(seen_pics[0]) == 2, 'the screen and one crop (the second region was too small)'
    assert "ZOOMED REGIONS" in texts[0] and "picture 2: an enemy" in texts[0] and "main colour (210, 60, 50)" in texts[0], texts[0][-500:]
    rec = [json.loads(l) for l in (IO.LOG.parent / 'policy_writes.jsonl').read_text().splitlines()][-1]
    assert rec['look']['crops'][0]['colour'] == [210, 60, 50] and (IO.POLICY_DIR / f"write_{rec['id']:02d}_grid.jpg").exists()


FIND_OK = "def find(scene):\n    c = scene.centroid(scene.color_mask((235, 235, 235), (255, 255, 255)))\n    return {'player': {'cx': c[0], 'cy': c[1], 'w': 80, 'h': 80} if c else None, 'hazards': [], 'targets': []}"
STRAT_OK = "def policy(scene):\n    # NOTE: the ship is the pale green thing\n    o = find(scene)\n    p = o['player']\n    return ['ArrowLeft'] if p and p['cx'] < scene.w / 2 else ['ArrowRight']"


def test_two_steps_find_then_strategy_the_finder_is_kept_and_a_failing_finder_is_not_installed():
    import shutil
    shutil.rmtree(IO.POLICY_DIR, ignore_errors=True)
    IO.FILES.update(game='fake_two', n=0, restart=None)
    IO.NOTES.update(game=None, lines=[])
    trace = _recorded()
    calls = []
    replies = {"find": [FIND_OK], "policy": [STRAT_OK]}
    def ask(system, text, image):
        kind = "find" if system is P.FIND_SYSTEM else "policy"
        calls.append((kind, text)); return replies[kind].pop(0)
    old = IO.ask_model, IO.see_line, W.SPEC, W.LOOK
    try:
        IO.ask_model, IO.see_line, W.SPEC, W.LOOK = ask, (lambda image, q: 'a line'), False, False
        W.FIND_CACHE.update(game=None, code=None, fn=None)
        code, fn, tries = W.write_policy('Game: g\nBrief: b\n\nWrite the policy now.', Image.new('RGB', (64, 64)), trace, tries=2)
        assert [c[0] for c in calls] == ["find", "policy"] and tries == 0
        assert "def find(scene)" in calls[1][1] and "find() on the frame shown: player" in calls[1][1], calls[1][1][-600:]
        assert "_find_impl" in code and "scene.state['seen'] = r" in code
        st = {}
        out = fn(__import__('lv.policy_api', fromlist=['x']).PolicyScene(trace[-1]["w"], trace[-1]["h"], trace[-1]["blobs"], 1.0, rgb=CK._rgb_of(trace[-1]), state=st))
        assert out in (['ArrowLeft'], ['ArrowRight']) and st['seen']['player'] is not None, 'the strategy ran through find() and the result was recorded for the lost-player gate'
        calls.clear(); replies["policy"] = [STRAT_OK]                                # a second write of the same game: the finder is kept, only the strategy is asked
        W.write_policy('Game: g\nBrief: b\n\nWrite the policy now.', Image.new('RGB', (64, 64)), trace, tries=2)
        assert [c[0] for c in calls] == ["policy"], calls
        assert "NOTES ABOUT THIS GAME" in calls[0][1] and "find() passed its checks" in calls[0][1] and "you noted: the ship is the pale green thing" in calls[0][1], calls[0][1][-700:]
        assert (IO.POLICY_DIR / "notes_fake_two.txt").exists()
        IO.FILES["game"] = "another_game"
        assert IO.notes_text() == "", "notes belong to one game"
        IO.FILES["game"] = "fake_two"
        W.FIND_CACHE.update(game=None, code=None, fn=None)
        calls.clear(); replies["find"] = ["def find(scene):\n    return {'player': None, 'hazards': [], 'targets': []}"] * 2; replies["policy"] = [STRAT_OK] * 2
        try:
            W.write_policy('Game: g\nBrief: b\n\nWrite the policy now.', Image.new('RGB', (64, 64)), trace, tries=2)
        except ValueError:
            pass      # a finder that finds nothing may make the strategy fail its own check: that is the strategy step, not the finder
        assert [c[0] for c in calls][:3] == ["find", "find", "policy"], "a finder that never passes its checks is used anyway: the score judges it"
        assert "What it measured on the recorded frames: player: found in 0 of" in calls[1][1] and "cv2.matchTemplate" in calls[1][1], calls[1][1][-700:]
        calls.clear(); replies["find"] = ["def find(scene:\n   broken"] * 2
        try:
            W.write_policy('Game: g\nBrief: b\n\nWrite the policy now.', Image.new('RGB', (64, 64)), trace, tries=2)
        except ValueError as e:
            assert "did not compile" in str(e)
        else:
            raise AssertionError("code that does not compile cannot be used")
    finally:
        IO.ask_model, IO.see_line, W.SPEC, W.LOOK = old
        W.FIND_CACHE.update(game=None, code=None, fn=None)


def test_the_keys_test_rejects_a_fixed_icon_and_the_report_gives_numbers():
    trace = _recorded()
    runs = lambda code: CK.perception_run(CK.compile_policy(code), trace)
    for scn in trace:
        scn['_keys'] = ['ArrowRight']
    icon = "def policy(scene):\n    scene.state['seen'] = {'player': {'cx': 40, 'cy': 30, 'w': 20, 'h': 20}}\n    return []"
    wobble = "def policy(scene):\n    n = scene.state.get('n', 0) + 1\n    scene.state['n'] = n\n    scene.state['seen'] = {'player': {'cx': 400 - 6 * n, 'cy': 300, 'w': 20, 'h': 20}}\n    return []"
    follows = "def policy(scene):\n    n = scene.state.get('n', 0) + 1\n    scene.state['n'] = n\n    scene.state['seen'] = {'player': {'cx': 100 + 6 * n, 'cy': 300, 'w': 20, 'h': 20}}\n    return []"
    assert 'never moved' in CK.perception_numbers(runs(icon))
    assert 'does not move the way the keys push it' in CK.perception_numbers(runs(wobble))
    assert CK.perception_numbers(runs(follows)) is None, CK.perception_numbers(runs(follows))
    rep = CK.perception_report(runs(follows))
    assert 'player: found in' in rep and 'moved that way' in rep and 'hazards: 0 to 0' in rep, rep


def test_a_player_that_is_really_gone_for_a_while_is_not_a_failed_finder():
    trace = _recorded()
    runs = lambda code: CK.perception_run(CK.compile_policy(code), trace)
    gap = ("def policy(scene):\n    n = scene.state.get('n', 0) + 1\n    scene.state['n'] = n\n"
           "    scene.state['seen'] = {'player': {'cx': 100 + 5 * n if (n // 8) % 2 == 0 else 300, 'cy': 200, 'w': 20, 'h': 20} if (n // 4) % 2 == 0 else None}\n    return []")
    assert CK.perception_numbers(runs(gap)) is None, CK.perception_numbers(runs(gap))
    assert 'only 0 of' in CK.perception_numbers(runs("def policy(scene):\n    scene.state['seen'] = {'player': None}\n    return []"))


if __name__ == '__main__':
    test_two_steps_find_then_strategy_the_finder_is_kept_and_a_failing_finder_is_not_installed()
    test_the_writer_sees_a_gridded_frame_picks_regions_and_gets_crops_with_their_measured_colour()
    test_a_policy_can_catch_exceptions_with_the_usual_names()
    test_a_retry_is_sampled_hotter_and_told_when_it_repeats_the_earlier_code()
    test_a_reply_cut_by_the_budget_is_asked_again_with_more_room()
    test_a_policy_that_presses_nothing_is_rewritten_during_the_attempt_and_replaced_at_once()
    test_every_policy_is_saved_as_a_file_with_its_result_and_rejected_ones_too()
    test_the_policy_is_rewritten_on_a_timer_with_its_numbers_and_an_idle_rewrite_rolls_back()
    test_handoff_is_read_from_the_policy_return()
    test_a_live_policy_gets_the_frame_and_the_helpers_and_its_step_time_is_in_the_numbers()
    test_the_self_check_runs_policies_that_read_pixels_on_recorded_scenes()
    test_a_pixel_policy_is_not_rejected_for_the_time_the_frame_takes_and_a_really_slow_one_is()
    test_key_names_are_forgiven_and_isinstance_is_available()
    test_the_controller_plays_only_hostile_real_time_games()
    test_the_restart_key_is_read_from_the_start_line()
    test_after_a_death_the_controller_presses_the_start_key_itself_and_then_hands_over()
    test_no_scripted_restart_for_a_click_start_or_when_it_is_off()
    test_the_perception_numbers_catch_a_band_a_missing_record_a_lost_player_and_a_jumping_one()
    test_the_keys_test_rejects_a_fixed_icon_and_the_report_gives_numbers()
    test_a_player_that_is_really_gone_for_a_while_is_not_a_failed_finder()
    test_the_trace_keeps_recorded_pixels()
    test_helpers_and_constants_a_policy_defines_at_module_level_are_visible_inside_it()
    test_a_policy_can_look_at_the_frames_before_the_current_one()
    test_with_flash_next_every_model_call_of_the_controller_goes_through_the_backend_not_the_llama_server()
    test_an_attempt_can_start_before_any_policy_exists_when_code_is_the_only_arm()
    test_no_policy_is_written_while_no_test_frame_shows_a_player_until_the_waits_run_out()
    test_the_screen_ledger_is_one_background_job_at_a_time_and_the_writer_is_shown_the_restart_screen()
    print('ok')
