"""Offline tests of agent_code.py (the model writes a control policy): the reply budget and the idle-policy rewrite.
Run from gaming_agent/:  python tests/test_code_policy.py"""
import json, os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("GGA_COMMIT_S", "0")   # the commit window has its own test; the wake tests below play from the first step
os.environ.setdefault("GGA_SCREENS", "0")   # the screen ledger calls the model in the background; its own test turns it on with a fake
os.environ.setdefault("GGA_SPEC", "0")   # the review-loop tests below are for the older review; the test cases have their own test
os.environ.setdefault("GGA_TWO_STAGE", "0")   # the older tests drive the one-step writer; the two-step writer has its own test
os.environ.setdefault("GGA_FIND_TRIES", "2")   # the finder test hands out two replies
os.environ.setdefault("GGA_CODE_API", "full")   # these tests drive policies that use the helpers; the pixel-only default has its own test
os.environ.setdefault("GGA_SPEC_TESTS", "1")   # the tests below grade against test cases; the default (off) has its own test
os.environ.setdefault("GGA_CODE_BLOBS", "1")   # these tests drive blob-based policies; the default (no blob list) has its own test below
import test_loop  # noqa: F401  (sets up the import paths, the fake harness package and the env)
from PIL import Image

import agent_code as AC

import tempfile
from pathlib import Path
_tmp = Path(tempfile.mkdtemp())
AC.KIND = 'any'                       # the older tests play the controller in a game whose coach says nothing about THREAT
AC.LOG, AC.POLICY_DIR = _tmp / 'code_policies.log', _tmp / 'policies'          # the tests must not write into logs/


def test_a_reply_cut_by_the_budget_is_asked_again_with_more_room():
    budgets = []

    def fake(path, body, timeout=60):
        budgets.append(body['n_predict'])
        cut = body['n_predict'] < 4800
        return {'content': '    return []' if not cut else '    keys = [', 'stop_type': 'limit' if cut else 'word'}
    old = AC.server_json, AC.action_prefix
    AC.server_json, AC.action_prefix = fake, (lambda *a, **k: 'prompt')
    try:
        code = AC.ask_model('sys', 'text', Image.new('RGB', (64, 64)))
    finally:
        AC.server_json, AC.action_prefix = old
    assert budgets == [2400, 4800], budgets
    assert code.endswith('return []') and AC.compile_policy(code)(types.SimpleNamespace(blobs=[])) == []
    budgets.clear()
    AC.server_json, AC.action_prefix = (lambda p, b, timeout=60: (budgets.append(b['n_predict']), {'content': 'x', 'stop_type': 'limit'})[1]), (lambda *a, **k: 'p')
    try:
        AC.ask_model('sys', 'text', Image.new('RGB', (64, 64)))
    finally:
        AC.server_json, AC.action_prefix = old
    assert budgets == [2400, 4800], 'the budget stops at the maximum'


def test_a_policy_that_presses_nothing_is_rewritten_during_the_attempt_and_replaced_at_once():
    written = []
    good = "def policy(scene):\n    return ['ArrowRight']"

    def fake_write(text, image, trace, tries=3, end_image=None, full=None):
        written.append(text)
        return good, AC.compile_policy(good), 0
    old = AC.write_policy
    AC.write_policy = fake_write
    agent = AC.Agent.__new__(AC.Agent)                      # not __init__: it starts the model server
    agent.pool = AC.ThreadPoolExecutor(1)
    agent.reset_game()
    agent.base = types.SimpleNamespace(general=None, step=lambda obs, tools: AC.Action('sequence', {'steps': [{'keys': [], 'duration_ms': 200}]}))     # no model: the general agent is a stub
    try:
        info = {'description': 'Dodge.', 'controls': 'Arrows.', 'width': test_loop.W, 'height': test_loop.H, 'game_id': 'fake', 'title': 'fake', 'genre': 'x'}
        idle = "def policy(scene):\n    return []"
        agent.policy, agent.code = AC.compile_policy(idle), idle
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
        AC.write_policy = old


def test_every_policy_is_saved_as_a_file_with_its_result_and_rejected_ones_too():
    import shutil
    shutil.rmtree(AC.POLICY_DIR, ignore_errors=True)
    AC.FILES.update(game='fake', n=0)
    broken = 'def policy(scene):\n    keys = ['
    good = "def policy(scene):\n    return ['ArrowLeft']"
    replies = [broken, good]
    old = AC.ask_model, AC.see_line
    AC.ask_model, AC.see_line = (lambda system, text, image: replies.pop(0)), (lambda image, q: 'a line')
    try:
        code, fn, tries = AC.write_policy('brief', Image.new('RGB', (64, 64)), [], tries=3)
    finally:
        AC.ask_model, AC.see_line = old
    assert tries == 1 and code == good
    names = sorted(f.name for f in AC.POLICY_DIR.iterdir() if f.suffix == '.py')
    assert names == ['rejected_fake_01.py'], names
    recs = [json.loads(l) for l in (AC.LOG.parent / 'policy_writes.jsonl').read_text().splitlines()]
    assert recs[-1]['outcome'] == 'accepted' and len(recs[-1]['tries']) == 2 and recs[-1]['tries'][0]['file'] == 'rejected_fake_01.py' and recs[-1]['tries'][0]['problem'], recs[-1]
    text = (AC.POLICY_DIR / names[0]).read_text()
    assert text.startswith('# REJECTED (try 1): it does not compile') and 'keys = [' in text
    path = AC.save_policy(good, 'accepted after 2 tries')
    AC.note_file(path, 'attempt 1: survived 12.3s score=None idle=0%')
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
        return code, AC.compile_policy(code), 0
    old_w, old_every = AC.write_policy, AC.POLICY_EVERY_S
    AC.write_policy, AC.POLICY_EVERY_S = fake_write, 6.0
    agent = AC.Agent.__new__(AC.Agent)
    agent.pool = AC.ThreadPoolExecutor(1)
    agent.reset_game()
    agent.base = types.SimpleNamespace(general=types.SimpleNamespace(score_all=[(1.0, '10'), (4.0, '30')]),
                                       step=lambda obs, tools: AC.Action('sequence', {'steps': [{'keys': [], 'duration_ms': 200}]}))
    try:
        info = {'description': 'Dodge.', 'controls': 'Arrows.', 'width': test_loop.W, 'height': test_loop.H, 'game_id': 'fake', 'title': 'f', 'genre': 'x'}
        first = "def policy(scene):\n    return ['ArrowLeft']"
        agent.policy, agent.code, agent.key, agent.want_rewrite = AC.compile_policy(first), first, (info['game_id'], info['description']), False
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
        log = AC.LOG.read_text()
        assert '[policy idle]' in log and '[policy rollback]' in log, 'the idle replacement was rolled back to the version that pressed keys'
        assert len(agent.versions) >= 1 and agent.versions[0]['steps'] >= AC.IDLE_MIN_STEPS
    finally:
        AC.write_policy, AC.POLICY_EVERY_S = old_w, old_every


def _wake_agent(policy_code, rewrite_code=None):
    written = []

    def fake_write(text, image, trace, tries=3, end_image=None, full=None):
        written.append(text)
        code = rewrite_code or policy_code
        return code, AC.compile_policy(code), 0
    agent = AC.Agent.__new__(AC.Agent)
    agent.pool = AC.ThreadPoolExecutor(1)
    agent.reset_game()
    agent.base = types.SimpleNamespace(general=None, step=lambda obs, tools: AC.Action('sequence', {'steps': [{'keys': ['Enter'], 'duration_ms': 200}]}))      # the general agent: Enter
    info = {'description': 'Dodge.', 'controls': 'Arrows.', 'width': test_loop.W, 'height': test_loop.H, 'game_id': 'fake', 'title': 'f', 'genre': 'x'}
    agent.policy, agent.code, agent.key, agent.want_rewrite, agent.written_t = AC.compile_policy(policy_code), policy_code, (info['game_id'], info['description']), False, 0.0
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
    assert AC.handoff_reason('handoff') == '' and AC.handoff_reason(('handoff', 'a menu I do not know')) == 'a menu I do not know'
    assert AC.handoff_reason(['ArrowLeft']) is None and AC.handoff_reason((['ArrowLeft'], (3, 4))) is None and AC.handoff_reason(None) is None


def test_a_scene_change_gives_the_screen_to_the_general_agent_for_a_while_and_asks_for_a_rewrite():
    agent, info, written, fake = _wake_agent("def policy(scene):\n    return ['ArrowRight']")
    old = AC.write_policy, AC.WAKE
    AC.write_policy, AC.WAKE = fake, True
    try:
        played = _play(agent, info, None, n=70, white_at={30})
        assert agent.wakes.get('scene change') == 1, dict(agent.wakes)
        assert ['Enter'] in played[31:45], 'the general agent plays right after the scene change'
        assert played[60] == ['ArrowRight'], 'the policy plays again after the hold'
        assert written and 'WHY YOU ARE ASKED NOW: scene change' in written[0], written[:1]
        assert '[wake] scene change' in AC.LOG.read_text()
    finally:
        AC.write_policy, AC.WAKE = old


def test_a_policy_keeps_the_screen_for_the_commit_window_and_loses_it_to_a_scene_change_after_it():
    agent, info, written, fake = _wake_agent("def policy(scene):\n    return ['ArrowRight']")
    old = AC.write_policy, AC.WAKE, AC.COMMIT_S
    AC.write_policy, AC.WAKE, AC.COMMIT_S = fake, True, 30.0
    try:
        played = _play(agent, info, None, n=70, white_at={30})              # a scene change 6 s into the window
        assert not agent.wakes, dict(agent.wakes)
        assert ['Enter'] not in played[31:60] and played[60] == ['ArrowRight'], 'the policy keeps playing through the scene change'
        agent, info, written, fake = _wake_agent("def policy(scene):\n    return ['ArrowRight']")
        AC.write_policy = fake
        played = _play(agent, info, None, n=230, white_at={200})            # 40 s in: the window is over
        assert agent.wakes.get('scene change') == 1, dict(agent.wakes)
    finally:
        AC.write_policy, AC.WAKE, AC.COMMIT_S = old


def test_a_policy_that_returns_handoff_wakes_the_model_with_its_reason():
    agent, info, written, fake = _wake_agent("def policy(scene):\n    return ('handoff', 'two screens I cannot tell apart') if scene.t > 3 else ['ArrowRight']", "def policy(scene):\n    return ['ArrowUp']")
    old = AC.write_policy, AC.WAKE
    AC.write_policy, AC.WAKE = fake, True
    try:
        played = _play(agent, info, None, n=60)
        assert agent.wakes.get('the policy asked for help') == 1, dict(agent.wakes)
        assert ['Enter'] in played, 'the general agent plays while the policy is waiting for a rewrite'
        assert written and 'two screens I cannot tell apart' in written[0], written[:1]
    finally:
        AC.write_policy, AC.WAKE = old


def test_wake_events_are_off_by_default_and_a_scene_change_then_does_nothing():
    assert AC.WAKE is False
    agent, info, written, fake = _wake_agent("def policy(scene):\n    return ['ArrowRight']")
    old = AC.write_policy
    AC.write_policy = fake
    try:
        played = _play(agent, info, None, n=60, white_at={30})
        assert not agent.wakes and ['Enter'] not in played[31:45]
    finally:
        AC.write_policy = old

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
    pix = AC.compile_policy("def policy(scene):\n    m = scene.color_mask((200, 0, 0), (255, 120, 120))\n    c = scene.centroid(m)\n    return ['ArrowLeft'] if c is None or c[0] < scene.w / 2 else ['ArrowRight']")
    r = AC.self_check(pix, trace, True)
    assert r is None or 'does not react' in r, r                       # it ran on every recorded scene without raising and within the time limit
    assert AC.self_check(AC.compile_policy("def policy(scene):\n    return scene.rgb.nonexistent"), trace, True).startswith('it raised')
    assert AC.self_check(AC.compile_policy("def policy(scene):\n    return 'handoff'"), trace, False) is None, 'a handoff is a valid return'

def test_a_pixel_policy_is_not_rejected_for_the_time_the_frame_takes_and_a_really_slow_one_is():
    import io
    trace = []
    for i in range(20):
        img = Image.open(io.BytesIO(test_loop.frame(i))).convert('RGB')
        trace.append(AC.S.analyze(img, trace[-1] if trace else None, 0.2))
    pix = AC.compile_policy("def policy(scene):\n    a = scene.centroid(scene.color_mask((0, 150, 0), (110, 255, 110)), rows=(0.3, 0.7))\n    b = scene.centroid(scene.color_mask((0, 100, 200), (100, 200, 255)))\n    return ['ArrowLeft'] if a is None else ['ArrowRight']")
    r = AC.self_check(pix, trace, False)
    assert r is None, r
    slow = AC.compile_policy("def policy(scene):\n    t = 0\n    for i in range(8000000):\n        t += i\n    return ['ArrowLeft']")
    r = AC.self_check(slow, trace, False)
    assert r and r.startswith('it is too slow') and 'ms per call' in r, r


def test_key_names_are_forgiven_and_isinstance_is_available():
    assert AC.parse_out(['enter'], 100, 100)[0] == ['Enter'] and AC.parse_out('ArrowLeft', 100, 100)[0] == ['ArrowLeft']
    assert AC.parse_out(('space', (5, 6)), 100, 100) == (['Space'], [], (5, 6))
    assert AC.parse_out(['arrowleft', 'mouse'], 100, 100) == (['ArrowLeft'], ['left'], None)
    try:
        AC.parse_out(['banana'], 100, 100)
        assert False
    except ValueError:
        pass
    assert AC.compile_policy("def policy(scene):\n    return ['ArrowLeft'] if isinstance(scene.t, float) else []")(types.SimpleNamespace(t=1.0)) == ['ArrowLeft']


def test_a_policy_that_keeps_asking_for_help_is_asked_again_less_and_less_often():
    agent, info, written, fake = _wake_agent("def policy(scene):\n    return ('handoff', 'cannot find the player')")
    old = AC.write_policy, AC.WAKE
    AC.write_policy, AC.WAKE = fake, True
    try:
        _play(agent, info, None, n=300)                                       # 60 s of a policy that always hands off (the rewrite is the same policy)
        n = agent.wakes['the policy asked for help']
        assert 2 <= n <= 5, n                                                 # 8, 16, 32 ... s apart, not every 8 s (that would be 7)
    finally:
        AC.write_policy, AC.WAKE = old


def test_the_controller_plays_only_hostile_real_time_games():
    def general(threat, pace='fast'):
        return types.SimpleNamespace(game_model={'THREAT': threat} if threat else {}, nt=types.SimpleNamespace(pace=pace))
    old_kind, old_w = AC.KIND, AC.write_policy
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
        AC.write_policy = fake
        agent.base.general = general('benign, the road just scrolls')
        played = _play(agent, info, None, n=40)
        assert ['ArrowRight'] not in played and ['Enter'] in played and not written, 'a benign game: the general agent plays, no policy is written'
        agent2, info2, written2, fake2 = _wake_agent("def policy(scene):\n    return ['ArrowRight']")
        AC.write_policy = fake2
        agent2.base.general = general('hostile, falling blocks')
        played = _play(agent2, info2, None, n=40)
        assert ['ArrowRight'] in played, 'a hostile game: the policy plays'
        assert "[controller] on" in AC.LOG.read_text() and "[controller] off" in AC.LOG.read_text()
    finally:
        AC.KIND, AC.write_policy = old_kind, old_w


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
    old_w = AC.write_policy
    AC.write_policy = fake
    try:
        return _restart_checks(agent, info)
    finally:
        AC.write_policy = old_w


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


def test_the_wake_hold_is_short_and_shorter_when_the_policy_asked():
    assert AC.WAKE_HOLD_S == 2.0 and AC.WAKE_HANDOFF_HOLD_S == 1.0
    agent, info, written, fake = _wake_agent("def policy(scene):\n    return ['ArrowRight']")
    old = AC.write_policy, AC.WAKE
    AC.write_policy, AC.WAKE = fake, True
    try:
        agent.wake('scene change: 60% of the screen changed in one step', 100.0)
        assert agent.wake_until == 102.0
        agent.wake_last = -1e9
        agent.wake('the policy asked for help: no player', 200.0)
        assert agent.wake_until == 201.0
    finally:
        AC.write_policy, AC.WAKE = old


def _recorded(n=30):
    import io
    trace = []
    for i in range(n):
        img = Image.open(io.BytesIO(test_loop.frame(i))).convert('RGB')
        scn = AC.S.analyze(img, trace[-1] if trace else None, 0.2)
        scn['_small'] = AC.np.asarray(img.resize((scn['w'] // 4, scn['h'] // 4)), dtype=AC.np.uint8)
        trace.append(scn)
    return trace


GOOD_SEEN = "def policy(scene):\n    m = scene.me()\n    scene.state['seen'] = {'player': m, 'hazards': [], 'targets': scene.find('white')[:2]}\n    return ['ArrowLeft'] if m and m['cx'] < scene.w / 2 else ['ArrowRight']"
BAND_SEEN = "def policy(scene):\n    m = scene.me()\n    scene.state['seen'] = {'player': {'cx': scene.w / 2, 'cy': scene.h - 10, 'w': scene.w, 'h': 60}}\n    return ['ArrowLeft'] if m and m['cx'] < scene.w / 2 else ['ArrowRight']"


def test_the_perception_numbers_catch_a_band_a_missing_record_a_lost_player_and_a_jumping_one():
    trace = _recorded()
    runs = lambda code: AC.perception_run(AC.compile_policy(code), trace)
    assert AC.perception_numbers(runs(GOOD_SEEN)) is None, AC.perception_numbers(runs(GOOD_SEEN))
    assert "did not set scene.state['seen']" in AC.perception_numbers(runs("def policy(scene):\n    return ['ArrowLeft']"))
    assert 'covers more than 5%' in AC.perception_numbers(runs(BAND_SEEN))
    assert 'only 0 of' in AC.perception_numbers(runs("def policy(scene):\n    scene.state['seen'] = {'player': None}\n    return []"))
    jump = "def policy(scene):\n    n = scene.state.get('n', 0) + 1\n    scene.state['n'] = n\n    scene.state['seen'] = {'player': {'cx': 30 if n % 2 else scene.w - 30, 'cy': 50, 'w': 20, 'h': 20}}\n    return []"
    assert 'jumps across the screen' in AC.perception_numbers(runs(jump))
    static = "def policy(scene):\n    scene.state['seen'] = {'player': {'cx': 400, 'cy': 300, 'w': 20, 'h': 20}}\n    return []"
    assert AC.perception_numbers(runs(static)) is None, 'no keys were pressed on the recording: a still player is fine'
    for scn in trace:
        scn['_keys'] = ['ArrowRight']
    assert 'never moved' in AC.perception_numbers(runs(static))
    assert AC.seen_of({'seen': 'junk'}) is None and AC.seen_of({'seen': {'player': (5, 6), 'hazards': [(1, 2, 3, 4)], 'targets': [{'cx': 1, 'cy': 1}]}}) == ((5.0, 6.0, 16.0, 16.0), [(1.0, 2.0, 3.0, 4.0)], [(1.0, 1.0, 16.0, 16.0)])


def test_the_review_loop_sends_a_wrong_policy_back_and_the_model_looks_at_the_drawn_frames():
    import shutil
    shutil.rmtree(AC.POLICY_DIR, ignore_errors=True)
    AC.FILES.update(game='fake', n=0)
    trace = _recorded()
    systems, texts, sheets = [], [], []
    verdicts = ['OK']

    def ask(system, text, image):
        systems.append(system); texts.append(text)
        return replies.pop(0)

    def review(sheet):
        sheets.append(sheet.size)
        return verdicts.pop(0) if len(verdicts) > 1 else verdicts[0]
    old = AC.ask_model, AC.see_line, AC.review_line, AC.REVIEW
    AC.ask_model, AC.see_line, AC.review_line, AC.REVIEW = ask, (lambda image, q: 'a line'), review, True
    try:
        replies = [BAND_SEEN, GOOD_SEEN]                                   # numbers: the band is not a player -> back to the model, no picture call
        code, fn, tries = AC.write_policy('brief', Image.new('RGB', (64, 64)), trace, tries=3)
        assert tries == 1 and code == GOOD_SEEN and 'covers more than 5%' in texts[1] and len(sheets) == 1, (tries, texts[1][-300:], sheets)
        assert 'scene.state[\'seen\']' in systems[0] and sheets[0] == (960, 600)
        replies, texts[:], sheets[:], verdicts[:] = [GOOD_SEEN, GOOD_SEEN], [], [], ['BAD: the cyan box is on the text', 'OK']      # the picture: the reviewer says BAD once
        code, fn, tries = AC.write_policy('brief', Image.new('RGB', (64, 64)), trace, tries=3)
        assert tries == 1 and 'the cyan box is on the text' in texts[1] and len(sheets) == 2
        replies, texts[:], sheets[:], verdicts[:] = [GOOD_SEEN, GOOD_SEEN], [], [], ['BAD: still wrong']                                # always BAD: used anyway on the last try
        code, fn, tries = AC.write_policy('brief', Image.new('RGB', (64, 64)), trace, tries=2)
        assert tries == 1 and code == GOOD_SEEN and 'unresolved' in AC.LOG.read_text(), tries
        assert any(f.name.startswith('review_fake') and f.suffix == '.jpg' for f in AC.POLICY_DIR.iterdir()), 'the drawn frames are saved next to the policies'
        AC.REVIEW = False
        replies = [BAND_SEEN]
        systems[:] = []
        assert AC.write_policy('brief', Image.new('RGB', (64, 64)), trace, tries=1)[2] == 0 and "scene.state['seen']" not in systems[0], 'off by default: no record asked, no check'
    finally:
        AC.ask_model, AC.see_line, AC.review_line, AC.REVIEW = old


def test_the_test_cases_are_marked_before_the_code_and_a_policy_that_misses_them_is_not_used():
    import shutil
    shutil.rmtree(AC.POLICY_DIR, ignore_errors=True)
    AC.FILES.update(game='fake_spec', n=0)
    trace = _recorded()
    W, H = trace[0]['w'], trace[0]['h']
    truth = AC.perception_run(AC.compile_policy(GOOD_SEEN), trace)
    idx = sorted({round(i * (len(trace) - 1) / (AC.SPEC_FRAMES - 1)) for i in range(AC.SPEC_FRAMES)})

    def pct(b):
        return f"{100 * (b[0] - b[2] / 2) / W:.1f} {100 * (b[1] - b[3] / 2) / H:.1f} {100 * (b[0] + b[2] / 2) / W:.1f} {100 * (b[1] + b[3] / 2) / H:.1f}"

    def marks(shift=0.0):
        calls = []
        for i in idx:
            pl, haz, tar = truth[i][1]
            moved = (pl[0] + shift * W, pl[1], pl[2], pl[3])
            calls.append("PLAYER: " + pct(moved) + "\nHAZARDS: NONE\nTARGETS: " + ("; ".join(pct(t) for t in tar) or "NONE"))
        return calls
    systems, texts = [], []

    def ask(system, text, image):
        systems.append(system); texts.append(text)
        return replies.pop(0)
    old = AC.ask_model, AC.see_line, AC.ask_text, AC.SPEC
    try:
        AC.SPEC = True
        AC.ask_model, AC.see_line = ask, (lambda image, q: 'a line')
        said = marks() + ["GOAL: stay alive. AVOID: red. PRESS: arrows."]
        AC.ask_text = lambda system, q, image, n=200: said.pop(0)
        AC.SPEC_CACHE.update(game=None, spec=None)
        replies = [GOOD_SEEN]
        code, fn, tries = AC.write_policy('Game: g\nBrief: b', Image.new('RGB', (64, 64)), trace, tries=2)
        assert tries == 0 and "TEST CASES" in texts[0] and "PLAN" in texts[0] and "stay alive" in texts[0] and "scene.state['seen']" in systems[0], texts[0][-700:]
        said = marks(0.5) + ["GOAL: x"]                                   # the marks put the player half a screen away from where the policy finds it
        AC.SPEC_CACHE.update(game=None, spec=None)
        replies, texts[:] = [GOOD_SEEN, GOOD_SEEN], []
        code, fn, tries = AC.write_policy('Game: g\nBrief: b', Image.new('RGB', (64, 64)), trace, tries=2)
        assert code == GOOD_SEEN and tries == 1, 'the test cases advise: a policy that runs but misses them is still used when the tries run out'
        assert 'player box is on the real player' in texts[1], 'the second try is told which frames were missed'
        rec = [json.loads(l) for l in (AC.LOG.parent / 'policy_writes.jsonl').read_text().splitlines()][-1]
        assert rec['outcome'] == 'accepted anyway (spec unresolved)', rec['outcome']
        AC.ask_text = lambda system, q, image, n=200: "nonsense"          # the marks cannot be read: no test cases, the older path
        AC.SPEC_CACHE.update(game=None, spec=None)
        replies = [GOOD_SEEN]
        assert AC.write_policy('brief', Image.new('RGB', (64, 64)), trace, tries=1)[2] == 0
    finally:
        AC.ask_model, AC.see_line, AC.ask_text, AC.SPEC = old
        AC.SPEC_CACHE.update(game=None, spec=None)


def test_no_policy_is_written_while_no_test_frame_shows_a_player_until_the_waits_run_out():
    AC.FILES.update(game='fake_menu', n=0, menu_waits=0)
    trace = _recorded()
    asked = []
    old = AC.ask_model, AC.see_line, AC.ask_text, AC.SPEC
    try:
        AC.SPEC = True
        AC.ask_model, AC.see_line = (lambda system, text, image: asked.append(text) or GOOD_SEEN), (lambda image, q: 'a title screen')
        AC.ask_text = lambda system, q, image, n=200: "PLAYER: NONE\nHAZARDS: NONE\nTARGETS: NONE"
        AC.SPEC_CACHE.update(game=None, spec=None)
        try:
            AC.write_policy('Game: g\nBrief: b', Image.new('RGB', (64, 64)), trace, tries=1)
            raise AssertionError('a menu screen must not get a policy yet')
        except AC.NotPlaying:
            pass
        assert not asked and AC.SPEC_CACHE['spec'] is None, 'the model must not be asked for code, and the menu answer is not cached'
        AC.FILES['menu_waits'] = AC.MENU_WAITS_MAX                         # waited long enough: write from what there is
        assert AC.write_policy('Game: g\nBrief: b', Image.new('RGB', (64, 64)), trace, tries=1)[2] == 0 and asked
    finally:
        AC.ask_model, AC.see_line, AC.ask_text, AC.SPEC = old
        AC.SPEC_CACHE.update(game=None, spec=None)
        AC.FILES['menu_waits'] = 0


def test_the_screen_ledger_is_one_background_job_at_a_time_and_the_writer_is_shown_the_restart_screen():
    import shutil
    from lv import judge as J
    shutil.rmtree(AC.POLICY_DIR, ignore_errors=True)
    p = AC.parse_screen("KIND: death | NOTE: game over, results | BUTTON: 50 62.5")
    assert p == {'kind': 'death', 'note': 'game over, results', 'button': (50.0, 62.5)}, p
    assert AC.parse_screen("KIND: playing | NOTE: ship and asteroids | BUTTON: none")['button'] is None and AC.parse_screen("nonsense") is None and AC.parse_screen("KIND: sleeping") is None
    calls = []
    old = AC.SCREENS, AC.screen_line
    try:
        AC.SCREENS = True
        AC.screen_line = lambda image: calls.append(1) or "KIND: death | NOTE: game over | BUTTON: 50 60"
        agent, info, written, fake = _wake_agent("def policy(scene):\n    return ['ArrowRight']")
        _play(agent, info, None, n=100)                       # 20 s of steps, 5 per second
        J.wait()
        assert 1 <= len(calls) <= 6, f"{len(calls)} looks in 20 s: one every {AC.SCREEN_EVERY_S:g} s at most"
        rs = agent._restart_screen()
        assert rs is not None and rs['kind'] == 'death' and abs(rs['button_px'][0] - 0.5 * test_loop.W) < 1 and rs['thumb'].size[0] <= 640
        lines = [json.loads(l) for l in (AC.LOG.parent / 'screens.jsonl').read_text().splitlines()]
        assert lines and lines[-1]['kind'] == 'death' and (AC.POLICY_DIR / lines[-1]['image']).is_file()
        texts, images = [], []
        old_ask = AC.ask_model, AC.see_line, AC.SPEC
        try:
            AC.SPEC = False
            AC.ask_model, AC.see_line = (lambda system, text, image: texts.append(text) or images.append(image) or GOOD_SEEN), (lambda image, q: 'a line')
            AC.FILES['restart'] = rs
            AC.write_policy('Game: g\nBrief: b', Image.new('RGB', (320, 200)), _recorded(), tries=1)
            assert "Picture 2: a death screen" in texts[0] and "game over" in texts[0] and "(320, 240)" in texts[0], texts[0][-500:]
            assert isinstance(images[0], list) and [im.size for im in images[0]][0] == (320, 200) and images[0][1].size[0] <= 640, 'two separate pictures, the first one at its own size'
            AC.FILES['restart'] = None
            texts.clear(); images.clear()
            AC.write_policy('Game: g\nBrief: b', Image.new('RGB', (320, 200)), _recorded(), tries=1)
            assert not isinstance(images[0], list), 'without a restart screen the writer gets the one picture as before'
        finally:
            AC.ask_model, AC.see_line, AC.SPEC = old_ask
            AC.FILES['restart'] = None
    finally:
        AC.SCREENS, AC.screen_line = old


def test_the_trace_keeps_recorded_pixels():
    agent, info, written, fake = _wake_agent("def policy(scene):\n    return ['ArrowRight']")
    _play(agent, info, None, n=12)
    sm = agent.trace[-1]['_small']          # the blob finder's own shrunk frame (scene2: its own scale, int16): same shape as the screen, 3 channels
    assert agent.trace and sm.shape[2] == 3 and abs(sm.shape[1] / sm.shape[0] - agent.trace[-1]['w'] / agent.trace[-1]['h']) < 0.05


def test_helpers_and_constants_a_policy_defines_at_module_level_are_visible_inside_it():
    code = "LIMIT = 5\n\ndef helper(x):\n    return x + 1\n\ndef policy(scene):\n    return ['ArrowLeft'] if helper(1) < LIMIT else []"
    assert AC.compile_policy(code)(None) == ['ArrowLeft']


def test_a_policy_can_look_at_the_frames_before_the_current_one():
    code = ("def policy(scene):\n    d = scene.diff(1, 4)\n    scene.state['n'] = scene.state.get('n', 0) + 1\n"
            "    scene.state.setdefault('none', 0)\n    if d is None:\n        scene.state['none'] += 1\n"
            "    scene.state['p4'] = scene.past_rgb(4) is not None\n    return ['ArrowRight'] if scene.state['n'] % 2 else ['ArrowLeft']")
    agent, info, written, fake = _wake_agent(code)
    played = _play(agent, info, None, n=30)
    assert played[-1] in (['ArrowRight'], ['ArrowLeft']) and not any(k == ['Enter'] for k in played[10:]), played[-5:]
    assert agent.pstate.get('p4') is True and agent.pstate['none'] <= 4, agent.pstate


def test_a_policy_that_sees_no_player_hands_the_screen_to_the_general_agent_until_it_sees_it_again():
    code = ("def policy(scene):\n    if 3 < scene.t < 8:\n        return ['ArrowUp']\n"
            "    scene.state['seen'] = {'player': scene.me(), 'hazards': [], 'targets': []}\n    return ['ArrowRight']")
    old = AC.REVIEW
    try:
        AC.REVIEW = True
        agent, info, written, fake = _wake_agent(code)
        played = _play(agent, info, None, n=80)
        up = sum(1 for k in played if k == ['ArrowUp'])
        general = sum(1 for k in played[15:60] if k == ['Enter'])
        assert 8 <= up <= 12, up                                    # about LOST_STEPS steps of the empty-handed policy, then the general agent
        assert general >= 15, general
        assert played[-1] == ['ArrowRight'] and played[10] == ['ArrowRight'], (played[10], played[-1])      # it plays again once it sees the player
        AC.REVIEW = False
        agent, info, written, fake = _wake_agent(code)
        played = _play(agent, info, None, n=80)
        assert sum(1 for k in played if k == ['ArrowUp']) >= 24 and ['Enter'] not in played[10:], 'without GGA_REVIEW nothing changes'
    finally:
        AC.REVIEW = old


def test_the_watchdog_hands_a_stuck_screen_to_the_general_agent_and_takes_it_back_when_the_game_runs():
    import io
    from lv import judge as J
    calls = []
    answers = {1: 'PLAYING', 2: 'STUCK: the game over screen with a PLAY button, click PLAY', 3: 'STUCK: still the menu'}

    def fake_watch(image, cmds):
        calls.append(list(cmds))
        return answers.get(len(calls), 'PLAYING')
    old = AC.WATCHDOG, AC.WATCH_EVERY_S, AC.WATCH_BACK_S, AC.watch_line
    AC.WATCHDOG, AC.WATCH_EVERY_S, AC.WATCH_BACK_S, AC.watch_line = True, 2.0, 1.0, fake_watch
    try:
        agent, info, written, fake = _wake_agent("def policy(scene):\n    return ['ArrowRight']")
        played, t = [], 0.0
        for i in range(120):
            obs = types.SimpleNamespace(image=test_loop.frame(i), elapsed_s=t, info=info, frames=[(t, test_loop.frame(i))], held={}, last_action={'tool': None, 'ok': True, 'error': None}, program_left_s=0.0)
            a = agent.step(obs, [])
            J.wait()
            played.append(a.params['steps'][0]['keys'] if a.tool == 'sequence' and a.params.get('steps') else None)
            t = round(t + 0.2, 3)
        assert len(calls) >= 4 and any('hold ArrowRight' in c for c in calls[1]), calls[:3]
        assert ['ArrowRight'] in played[:20] and ['ArrowRight'] in played[-10:], 'it plays before the stuck verdict and again after the playing verdict'
        assert sum(1 for k in played if k == ['Enter']) >= 5, 'the general agent held the screen while the watchdog said stuck'
        assert agent.watch_off is False
        AC.WATCHDOG, calls[:] = False, []
        agent, info, written, fake = _wake_agent("def policy(scene):\n    return ['ArrowRight']")
        _play(agent, info, None, n=40); J.wait()
        assert calls == [], 'off by default: no look at the screen'
    finally:
        AC.WATCHDOG, AC.WATCH_EVERY_S, AC.WATCH_BACK_S, AC.watch_line = old


def test_with_flash_next_every_model_call_of_the_controller_goes_through_the_backend_not_the_llama_server():
    calls = []

    def fake_generate(system, images, text, prefill, max_new, mode, budget=None, on_partial=None):
        calls.append((mode, len(images), max_new))
        return replies.pop(0)

    def no_server(*a, **k):
        raise AssertionError('server_json (the llama-server) must not be called with Flash-Next')
    old = AC.FLASH, AC.MANAGER.generate, AC.server_json
    AC.FLASH, AC.MANAGER.generate, AC.server_json = True, fake_generate, no_server
    img = Image.new('RGB', (64, 64))
    try:
        replies = ["Here it is:\n```python\ndef policy(scene):\n    return ['ArrowLeft']\n```\nDone."]
        code = AC.ask_model('sys', 'text', img)
        assert code == "def policy(scene):\n    return ['ArrowLeft']" and AC.compile_policy(code)(types.SimpleNamespace(blobs=[])) == ['ArrowLeft']
        replies = ["    return ['ArrowUp']"]
        assert AC.ask_model('sys', 'text', img) == "def policy(scene):\n    return ['ArrowUp']"        # a bare body gets the header
        replies = ['SEE: the player is at the bottom']
        assert AC.see_line(img, 'where?') == 'the player is at the bottom'
        replies = ['STATE: PLAYING']
        assert AC.watch_line(img, ['hold ArrowLeft']) == 'PLAYING'
        replies = ['VERDICT: OK']
        assert AC.review_line(img) == 'OK'
        assert [c[0] for c in calls] == ['judge'] * 5 and all(c[1] == 1 for c in calls), calls
    finally:
        AC.FLASH, AC.MANAGER.generate, AC.server_json = old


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


def test_by_default_the_writer_gets_no_blob_list_and_the_policy_sees_no_blobs():
    import subprocess
    code = ("import sys; sys.path.insert(0, 'tests'); import test_loop; import agent_code as A;"
            "assert A.BLOBS is False; assert 'scene.find(' not in A.SYSTEM and 'scene.nearest(' not in A.SYSTEM; assert 'EMPTY' in A.SYSTEM;"
            "print('ok')")
    env = {k: v for k, v in os.environ.items() if k != "GGA_CODE_BLOBS"}
    r = subprocess.run([sys.executable, "-c", code], cwd=str(Path(__file__).resolve().parent.parent), env=env, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-600:] + r.stdout[-300:]
    print("ok   test_by_default_the_writer_gets_no_blob_list_and_the_policy_sees_no_blobs")


def test_colours_are_measured_from_the_marked_boxes_and_empty_boxes_are_dropped():
    import numpy as np
    def scn(px):
        a = np.full((100, 160, 3), (40, 44, 52), np.uint8)
        a[40:52, 60:72] = (208, 240, 208)
        return {"w": 640, "h": 400, "_small": a, "blobs": []}
    win = [scn(0) for _ in range(4)]
    good = {"player": (264, 184, 60, 56), "hazards": [], "targets": []}
    empty = {"player": (500, 100, 60, 56), "hazards": [], "targets": []}      # a wrongly marked box on bare background
    spec = {"window": win, "idx": [0, 1, 2, 3], "frames": [good, empty, good, empty]}
    out = AC.measured_colours(spec)
    assert "player: colour about (208, 240, 208)" in out and "seen in 2 frames" in out, out
    spec["frames"] = [good, empty, empty, empty]
    assert AC.measured_colours(spec) == "", "one frame alone is not enough"
    assert "(0, 150, 0)" not in AC.SYSTEM, "the prompt must not carry a colour to copy"


def test_a_retry_is_sampled_hotter_and_told_when_it_repeats_the_earlier_code():
    shutil_ok = AC.POLICY_DIR.mkdir(parents=True, exist_ok=True)
    AC.FILES.update(game='fake_retry', n=0)
    trace = _recorded()
    seen_t, texts = [], []
    def ask(system, text, image):
        seen_t.append(AC.POLICY_TEMP["t"]); texts.append(text)
        return "def policy(scene):\n    return ["
    old = AC.ask_model, AC.see_line, AC.SPEC, AC.REVIEW
    try:
        AC.ask_model, AC.see_line, AC.SPEC, AC.REVIEW = ask, (lambda image, q: 'a line'), False, False
        try:
            AC.write_policy('Game: g\nBrief: b', Image.new('RGB', (64, 64)), trace, tries=3)
        except ValueError:
            pass
    finally:
        AC.ask_model, AC.see_line, AC.SPEC, AC.REVIEW = old
    assert seen_t == [0.2, 0.5, 0.8][:len(seen_t)] and len(seen_t) == 3, seen_t
    assert "same code as an earlier try" in texts[2], texts[2][-300:]


def test_a_policy_can_catch_exceptions_with_the_usual_names():
    fn = AC.compile_policy("def policy(scene):\n    try:\n        return [1 / 0]\n    except Exception:\n        return ['ArrowLeft']")
    assert fn(None) == ['ArrowLeft']
    fn = AC.compile_policy("def policy(scene):\n    try:\n        return [{}['x']]\n    except (KeyError, ValueError):\n        return ['ArrowRight']")
    assert fn(None) == ['ArrowRight']


def test_without_test_cases_the_writer_gets_the_plan_but_no_boxes_to_match_and_nothing_is_graded():
    import shutil
    shutil.rmtree(AC.POLICY_DIR, ignore_errors=True)
    AC.FILES.update(game='fake_notests', n=0)
    trace = _recorded()
    truth = AC.perception_run(AC.compile_policy(GOOD_SEEN), trace)
    W, H = trace[0]['w'], trace[0]['h']
    idx = sorted({round(i * (len(trace) - 1) / (AC.SPEC_FRAMES - 1)) for i in range(AC.SPEC_FRAMES)})
    def pct(b):
        return f"{100 * (b[0] - b[2] / 2) / W:.1f} {100 * (b[1] - b[3] / 2) / H:.1f} {100 * (b[0] + b[2] / 2) / W:.1f} {100 * (b[1] + b[3] / 2) / H:.1f}"
    said = ["PLAYER: " + pct((truth[i][1][0][0] + 0.5 * W,) + tuple(truth[i][1][0][1:])) + "\nHAZARDS: NONE\nTARGETS: NONE" for i in idx] + ["GOAL: stay alive. PRESS: arrows."]
    texts = []
    def ask(system, text, image):
        texts.append(text); return GOOD_SEEN
    old = AC.ask_model, AC.see_line, AC.ask_text, AC.SPEC, AC.SPEC_TESTS
    try:
        AC.SPEC, AC.SPEC_TESTS = True, False
        AC.ask_model, AC.see_line = ask, (lambda image, q: 'a line')
        AC.ask_text = lambda system, q, image, n=200: said.pop(0)
        AC.SPEC_CACHE.update(game=None, spec=None)
        code, fn, tries = AC.write_policy('Game: g\nBrief: b', Image.new('RGB', (64, 64)), trace, tries=2)
        assert tries == 0 and "stay alive" in texts[0] and "TEST CASES" not in texts[0], texts[0][-400:]
    finally:
        AC.ask_model, AC.see_line, AC.ask_text, AC.SPEC, AC.SPEC_TESTS = old
        AC.SPEC_CACHE.update(game=None, spec=None)


def test_the_writer_sees_a_gridded_frame_picks_regions_and_gets_crops_with_their_measured_colour():
    import numpy as np
    full = np.full((1000, 1600, 3), (30, 34, 40), np.uint8)
    full[480:520, 780:820] = (210, 60, 50)                  # a red thing at (800, 500)
    full = Image.fromarray(full)
    g = AC.grid_image(full)
    assert g.size[0] == 960 and g.size[1] == 600
    asked = []
    def ask_t(system, q, image, n=200):
        asked.append((q, image)); return "CROP: 770 470 830 530 - an enemy\nCROP: 10 10 12 12 - too small\nnonsense"
    seen_pics, texts = [], []
    def ask(system, text, image):
        seen_pics.append(image); texts.append(text); return GOOD_SEEN
    import shutil
    shutil.rmtree(AC.POLICY_DIR, ignore_errors=True)
    AC.FILES.update(game='fake_look', n=0, restart=None)
    old = AC.ask_model, AC.see_line, AC.ask_text, AC.SPEC, AC.REVIEW
    try:
        AC.ask_model, AC.see_line, AC.ask_text, AC.SPEC, AC.REVIEW = ask, (lambda image, q: 'a line'), ask_t, False, False
        code, fn, tries = AC.write_policy('Game: g\nBrief: b', Image.new('RGB', (64, 64)), _recorded(), tries=1, full=full)
    finally:
        AC.ask_model, AC.see_line, AC.ask_text, AC.SPEC, AC.REVIEW = old
    assert "1600x1000" in asked[0][0] and "CROP:" in asked[0][0]
    assert isinstance(seen_pics[0], list) and len(seen_pics[0]) == 2, 'the screen and one crop (the second region was too small)'
    assert "ZOOMED REGIONS" in texts[0] and "picture 2: an enemy" in texts[0] and "main colour (210, 60, 50)" in texts[0], texts[0][-500:]
    rec = [json.loads(l) for l in (AC.LOG.parent / 'policy_writes.jsonl').read_text().splitlines()][-1]
    assert rec['look']['crops'][0]['colour'] == [210, 60, 50] and (AC.POLICY_DIR / f"write_{rec['id']:02d}_grid.jpg").exists()


FIND_OK = "def find(scene):\n    m = scene.me()\n    return {'player': m, 'hazards': [], 'targets': scene.find('white')[:2]}"
STRAT_OK = "def policy(scene):\n    # NOTE: the ship is the pale green thing\n    o = find(scene)\n    p = o['player']\n    return ['ArrowLeft'] if p and p['cx'] < scene.w / 2 else ['ArrowRight']"


def test_two_steps_find_then_strategy_the_finder_is_kept_and_a_failing_finder_is_not_installed():
    import shutil
    shutil.rmtree(AC.POLICY_DIR, ignore_errors=True)
    AC.FILES.update(game='fake_two', n=0, restart=None)
    AC.NOTES.update(game=None, lines=[])
    trace = _recorded()
    calls = []
    replies = {"find": [FIND_OK], "policy": [STRAT_OK]}
    def ask(system, text, image):
        kind = "find" if system is AC.FIND_SYSTEM else "policy"
        calls.append((kind, text)); return replies[kind].pop(0)
    old = AC.ask_model, AC.see_line, AC.SPEC, AC.REVIEW, AC.TWO_STAGE, AC.LOOK
    try:
        AC.ask_model, AC.see_line, AC.SPEC, AC.REVIEW, AC.TWO_STAGE, AC.LOOK = ask, (lambda image, q: 'a line'), False, False, True, False
        AC.FIND_CACHE.update(game=None, code=None, fn=None)
        code, fn, tries = AC.write_policy('Game: g\nBrief: b\n\nWrite the policy now.', Image.new('RGB', (64, 64)), trace, tries=2)
        assert [c[0] for c in calls] == ["find", "policy"] and tries == 0
        assert "def find(scene)" in calls[1][1] and "find() on the frame shown: player" in calls[1][1], calls[1][1][-600:]
        assert "_find_impl" in code and "scene.state['seen'] = r" in code
        st = {}
        out = fn(__import__('lv.policy_api', fromlist=['x']).PolicyScene(trace[-1]["w"], trace[-1]["h"], trace[-1]["blobs"], 1.0, rgb=AC._rgb_of(trace[-1]), state=st))
        assert out in (['ArrowLeft'], ['ArrowRight']) and st['seen']['player'] is not None, 'the strategy ran through find() and the result was recorded for the lost-player gate'
        calls.clear(); replies["policy"] = [STRAT_OK]                                # a second write of the same game: the finder is kept, only the strategy is asked
        AC.write_policy('Game: g\nBrief: b\n\nWrite the policy now.', Image.new('RGB', (64, 64)), trace, tries=2)
        assert [c[0] for c in calls] == ["policy"], calls
        assert "NOTES ABOUT THIS GAME" in calls[0][1] and "find() passed its checks" in calls[0][1] and "you noted: the ship is the pale green thing" in calls[0][1], calls[0][1][-700:]
        assert (AC.POLICY_DIR / "notes_fake_two.txt").exists()
        AC.FILES["game"] = "another_game"
        assert AC.notes_text() == "", "notes belong to one game"
        AC.FILES["game"] = "fake_two"
        AC.FIND_CACHE.update(game=None, code=None, fn=None)
        calls.clear(); replies["find"] = ["def find(scene):\n    return {'player': None, 'hazards': [], 'targets': []}"] * 2; replies["policy"] = [STRAT_OK] * 2
        try:
            AC.write_policy('Game: g\nBrief: b\n\nWrite the policy now.', Image.new('RGB', (64, 64)), trace, tries=2)
        except ValueError:
            pass      # a finder that finds nothing may make the strategy fail its own check: that is the strategy step, not the finder
        assert [c[0] for c in calls][:3] == ["find", "find", "policy"], "a finder that never passes its checks is used anyway: the score judges it"
        assert "What it measured on the recorded frames: player: found in 0 of" in calls[1][1] and "cv2.matchTemplate" in calls[1][1], calls[1][1][-700:]
        calls.clear(); replies["find"] = ["def find(scene:\n   broken"] * 2
        try:
            AC.write_policy('Game: g\nBrief: b\n\nWrite the policy now.', Image.new('RGB', (64, 64)), trace, tries=2)
        except ValueError as e:
            assert "did not compile" in str(e)
        else:
            raise AssertionError("code that does not compile cannot be used")
    finally:
        AC.ask_model, AC.see_line, AC.SPEC, AC.REVIEW, AC.TWO_STAGE, AC.LOOK = old
        AC.FIND_CACHE.update(game=None, code=None, fn=None)


def test_the_keys_test_rejects_a_fixed_icon_and_the_report_gives_numbers():
    trace = _recorded()
    runs = lambda code: AC.perception_run(AC.compile_policy(code), trace)
    for scn in trace:
        scn['_keys'] = ['ArrowRight']
    icon = "def policy(scene):\n    scene.state['seen'] = {'player': {'cx': 40, 'cy': 30, 'w': 20, 'h': 20}}\n    return []"
    wobble = "def policy(scene):\n    n = scene.state.get('n', 0) + 1\n    scene.state['n'] = n\n    scene.state['seen'] = {'player': {'cx': 400 - 6 * n, 'cy': 300, 'w': 20, 'h': 20}}\n    return []"
    follows = "def policy(scene):\n    n = scene.state.get('n', 0) + 1\n    scene.state['n'] = n\n    scene.state['seen'] = {'player': {'cx': 100 + 6 * n, 'cy': 300, 'w': 20, 'h': 20}}\n    return []"
    assert 'never moved' in AC.perception_numbers(runs(icon))
    assert 'does not move the way the keys push it' in AC.perception_numbers(runs(wobble))
    assert AC.perception_numbers(runs(follows)) is None, AC.perception_numbers(runs(follows))
    rep = AC.perception_report(runs(follows))
    assert 'player: found in' in rep and 'moved that way' in rep and 'hazards: 0 to 0' in rep, rep


def test_a_player_that_is_really_gone_for_a_while_is_not_a_failed_finder():
    trace = _recorded()
    runs = lambda code: AC.perception_run(AC.compile_policy(code), trace)
    gap = ("def policy(scene):\n    n = scene.state.get('n', 0) + 1\n    scene.state['n'] = n\n"
           "    scene.state['seen'] = {'player': {'cx': 100 + 5 * n if (n // 8) % 2 == 0 else 300, 'cy': 200, 'w': 20, 'h': 20} if (n // 4) % 2 == 0 else None}\n    return []")
    assert AC.perception_numbers(runs(gap)) is None, AC.perception_numbers(runs(gap))
    assert 'only 0 of' in AC.perception_numbers(runs("def policy(scene):\n    scene.state['seen'] = {'player': None}\n    return []"))


if __name__ == '__main__':
    test_two_steps_find_then_strategy_the_finder_is_kept_and_a_failing_finder_is_not_installed()
    test_the_writer_sees_a_gridded_frame_picks_regions_and_gets_crops_with_their_measured_colour()
    test_without_test_cases_the_writer_gets_the_plan_but_no_boxes_to_match_and_nothing_is_graded()
    test_a_policy_can_catch_exceptions_with_the_usual_names()
    test_colours_are_measured_from_the_marked_boxes_and_empty_boxes_are_dropped()
    test_a_retry_is_sampled_hotter_and_told_when_it_repeats_the_earlier_code()
    test_a_reply_cut_by_the_budget_is_asked_again_with_more_room()
    test_a_policy_that_presses_nothing_is_rewritten_during_the_attempt_and_replaced_at_once()
    test_every_policy_is_saved_as_a_file_with_its_result_and_rejected_ones_too()
    test_the_policy_is_rewritten_on_a_timer_with_its_numbers_and_an_idle_rewrite_rolls_back()
    test_handoff_is_read_from_the_policy_return()
    test_a_scene_change_gives_the_screen_to_the_general_agent_for_a_while_and_asks_for_a_rewrite()
    test_a_policy_that_returns_handoff_wakes_the_model_with_its_reason()
    test_wake_events_are_off_by_default_and_a_scene_change_then_does_nothing()
    test_a_live_policy_gets_the_frame_and_the_helpers_and_its_step_time_is_in_the_numbers()
    test_the_self_check_runs_policies_that_read_pixels_on_recorded_scenes()
    test_a_pixel_policy_is_not_rejected_for_the_time_the_frame_takes_and_a_really_slow_one_is()
    test_key_names_are_forgiven_and_isinstance_is_available()
    test_a_policy_that_keeps_asking_for_help_is_asked_again_less_and_less_often()
    test_the_controller_plays_only_hostile_real_time_games()
    test_the_restart_key_is_read_from_the_start_line()
    test_after_a_death_the_controller_presses_the_start_key_itself_and_then_hands_over()
    test_no_scripted_restart_for_a_click_start_or_when_it_is_off()
    test_the_wake_hold_is_short_and_shorter_when_the_policy_asked()
    test_the_perception_numbers_catch_a_band_a_missing_record_a_lost_player_and_a_jumping_one()
    test_the_keys_test_rejects_a_fixed_icon_and_the_report_gives_numbers()
    test_a_player_that_is_really_gone_for_a_while_is_not_a_failed_finder()
    test_the_review_loop_sends_a_wrong_policy_back_and_the_model_looks_at_the_drawn_frames()
    test_the_trace_keeps_recorded_pixels()
    test_helpers_and_constants_a_policy_defines_at_module_level_are_visible_inside_it()
    test_a_policy_can_look_at_the_frames_before_the_current_one()
    test_a_policy_that_sees_no_player_hands_the_screen_to_the_general_agent_until_it_sees_it_again()
    test_the_watchdog_hands_a_stuck_screen_to_the_general_agent_and_takes_it_back_when_the_game_runs()
    test_with_flash_next_every_model_call_of_the_controller_goes_through_the_backend_not_the_llama_server()
    test_an_attempt_can_start_before_any_policy_exists_when_code_is_the_only_arm()
    test_by_default_the_writer_gets_no_blob_list_and_the_policy_sees_no_blobs()
    test_the_test_cases_are_marked_before_the_code_and_a_policy_that_misses_them_is_not_used()
    test_no_policy_is_written_while_no_test_frame_shows_a_player_until_the_waits_run_out()
    test_the_screen_ledger_is_one_background_job_at_a_time_and_the_writer_is_shown_the_restart_screen()
    test_a_policy_keeps_the_screen_for_the_commit_window_and_loses_it_to_a_scene_change_after_it()
    print('ok')
