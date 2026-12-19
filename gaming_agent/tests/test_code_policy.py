"""Offline tests of agent_code.py (the model writes a control policy from the last 30 s of play) and lv/code_write.py.
Run from gaming_agent/:  python tests/test_code_policy.py"""
import io, json, os
import numpy as np
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("GGA_SCREENS", "0")   # the screen ledger calls the model in the background; its own tests turn it on with a fake
import test_loop  # noqa: F401  (sets up the import paths, the fake harness package and the env)
from PIL import Image

import agent_code as AC
from lv import code_check as CK, code_io as IO, code_prompts as P, code_write as W  # noqa: E402

import collections
import tempfile
from pathlib import Path
_tmp = Path(tempfile.mkdtemp())
W.PROBES = 0                          # the probe rounds have their own tests; the others count model calls without them
AC.KIND = 'any'                       # most tests play the controller in a game whose coach says nothing about THREAT
IO.LOG, IO.POLICY_DIR = _tmp / 'code_policies.log', _tmp / 'policies'          # the tests must not write into logs/
RIGHT = "def policy(scene):\n    return ['ArrowRight']"
LEFT = "def policy(scene):\n    return ['ArrowLeft']"
BROKEN = "def policy(scene):\n    return ['banana']"


def _buf(n=40, step=0.2):
    return [(round(i * step, 3), test_loop.frame(i)) for i in range(n)]


# -- the model calls ------------------------------------------------------------------------------------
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
        assert code == LEFT and CK.compile_policy(code)(types.SimpleNamespace(blobs=[])) == ['ArrowLeft']
        replies = ["    return ['ArrowUp']"]
        assert IO.ask_model('sys', 'text', img) == "def policy(scene):\n    return ['ArrowUp']"        # a bare body gets the header
        replies = ['GOAL: survive']
        assert IO.ask_text('sys', 'plan?', [img, img], 100) == 'GOAL: survive'
        assert [c[0] for c in calls] == ['judge'] * 3 and [c[1] for c in calls] == [1, 1, 2], calls
    finally:
        IO.FLASH, IO.MANAGER.generate, IO.server_json = old


# -- the sandbox ----------------------------------------------------------------------------------------
def test_handoff_is_read_from_the_policy_return():
    assert CK.handoff_reason('handoff') == '' and CK.handoff_reason(('handoff', 'a menu I do not know')) == 'a menu I do not know'
    assert CK.handoff_reason(['ArrowLeft']) is None and CK.handoff_reason((['ArrowLeft'], (3, 4))) is None and CK.handoff_reason(None) is None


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


def test_helpers_and_constants_a_policy_defines_at_module_level_are_visible_inside_it():
    code = "LIMIT = 5\n\ndef helper(x):\n    return x + 1\n\ndef policy(scene):\n    return ['ArrowLeft'] if helper(1) < LIMIT else []"
    assert CK.compile_policy(code)(None) == ['ArrowLeft']


def test_slice_next_and_iter_are_available_to_a_policy():
    fn = CK.compile_policy("def policy(scene):\n    a = list(range(10))[slice(2, 5)]\n    return ['ArrowLeft'] if next(iter(a)) == 2 and a == [2, 3, 4] else []")
    assert fn(None) == ['ArrowLeft']


def test_a_policy_can_catch_exceptions_with_the_usual_names():
    fn = CK.compile_policy("def policy(scene):\n    try:\n        return [1 / 0]\n    except Exception:\n        return ['ArrowLeft']")
    assert fn(None) == ['ArrowLeft']
    fn = CK.compile_policy("def policy(scene):\n    try:\n        return [{}['x']]\n    except (KeyError, ValueError):\n        return ['ArrowRight']")
    assert fn(None) == ['ArrowRight']


def test_the_code_is_run_on_the_recorded_pictures_and_the_report_says_what_it_decided():
    shots = W.shots_of(_buf(), W.pick(40))
    assert len(shots) == W.PICTURES and shots[0]['past'](4) is not None and shots[0]['past'](5) is None, 'the first picture keeps four frames before it'
    code = ("def policy(scene):\n    m = scene.color_mask((235, 235, 235), (255, 255, 255))\n    c = scene.centroid(m)\n"
            "    scene.state['debug'] = 'white at %s' % (c and int(c[0]),)\n    return ['ArrowRight'] if c and c[0] > scene.w / 2 else ['ArrowLeft']")
    report, problem = CK.run_on_pictures(CK.compile_policy(code), shots)
    assert problem is None and report.count('picture') == W.PICTURES and "keys ['Arrow" in report and "white at" in report, report
    report, problem = CK.run_on_pictures(CK.compile_policy(BROKEN), shots)
    assert problem and 'picture 1' in problem and 'banana' in problem, problem
    report, problem = CK.run_on_pictures(CK.compile_policy("def policy(scene):\n    sum(range(20000000))\n    return []"), shots)
    assert problem and 'too slow' in problem, problem
    report, problem = CK.run_on_pictures(CK.compile_policy(RIGHT), shots)
    assert problem is None and 'the same on every picture' in report, report
    report, problem = CK.run_on_pictures(CK.compile_policy("def policy(scene):\n    return 'handoff'"), shots)
    assert problem is None and 'hands over' in report, report


def test_the_prompts_name_the_pixel_api_and_the_actions():
    for word in ("scene.rgb", "scene.diff", "scene.past_rgb", "scene.color_mask", "scene.centroid", "ArrowLeft", "Mouse", "'handoff'", "scene.state['debug']"):
        assert word in P.WRITER_SYSTEM, word
    assert "scene.blobs" not in P.WRITER_SYSTEM and "color_at" not in P.WRITER_SYSTEM and "scene.me" not in P.WRITER_SYSTEM
    assert "{brief}" in P.PLAN_Q and P.PLAN_Q.format(n=2, times="1, 2", brief="b") and "KEEP" in P.REVISE_Q


# -- writing --------------------------------------------------------------------------------------------
def test_extract_code_takes_the_block_that_defines_the_policy():
    assert W.extract_code("Fixed:\n```python\nX = 1\ndef policy(scene):\n    return []\n```\nthanks") == "X = 1\ndef policy(scene):\n    return []"
    assert W.extract_code("def policy(scene):\n    return []") == "def policy(scene):\n    return []"
    assert W.extract_code("```python\nprint(1)\n```") is None and W.extract_code("KEEP") is None and W.extract_code(None) is None


def _write(code_replies, text_replies, text='Game: g\nBrief: b\nControls: arrows'):
    """Write a policy with a fake model: ask_model gives the first code, ask_text answers the plan first, then each look at the test report."""
    calls = {'model': [], 'text': []}

    def ask_model(system, text, image):
        calls['model'].append((system, text, image))
        return code_replies.pop(0)

    def ask_text(system, question, image, n=200):
        calls['text'].append((system, question, image, n))
        return text_replies.pop(0)
    old = IO.ask_model, IO.ask_text
    IO.ask_model, IO.ask_text = ask_model, ask_text
    try:
        return calls, W.write_policy(text, _buf())
    finally:
        IO.ask_model, IO.ask_text = old


def _last_record():
    return [json.loads(l) for l in (IO.LOG.parent / 'policy_writes.jsonl').read_text().splitlines()][-1]


def test_a_good_first_code_is_kept_after_one_look_at_what_it_decided():
    calls, (code, fn, used) = _write([RIGHT], ['GOAL: dodge. OBJECTS: white block. ACTIONS: arrows', 'KEEP'])
    assert code == RIGHT and used == 0 and fn(None) == ['ArrowRight']
    assert len(calls['model']) == 1 and len(calls['text']) == 2, 'one code call, the plan, one look at the test report'
    plan_q, revise = calls['text'][0][1], calls['text'][1][1]
    assert 'Controls: arrows' in plan_q and 'ACTIONS' in plan_q and len(calls['text'][0][2]) == W.PICTURES, 'the controls go to the plan and the model sees the pictures'
    assert 'numbered' in plan_q and 'picture 1:' in plan_q and 'real ' in plan_q, 'the plan is given the measured objects of every picture'
    assert 'PLAN' in calls['model'][0][1] and 'dodge' in calls['model'][0][1] and 'picture 1' in revise and 'KEEP' in revise
    rec = _last_record()
    assert rec['outcome'] == 'accepted' and len(rec['tries']) == 1 and rec['tries'][0]['problem'] is None and 'dodge' in rec['spec']['plan']
    assert len(rec['spec']['images']) == W.PICTURES and (IO.POLICY_DIR / rec['spec']['images'][0]).is_file()


def test_code_that_does_not_run_is_shown_its_error_and_corrected_at_most_three_times():
    calls, (code, fn, used) = _write([BROKEN], ['plan', "Here:\n```python\n" + LEFT + "\n```", 'KEEP'])
    assert code == LEFT and used == 1, (code, used)
    assert 'banana' in calls['text'][1][1] and 'Problem' in calls['text'][1][1], 'the model is told what went wrong'
    assert [f for f in IO.POLICY_DIR.iterdir() if f.name.startswith('rejected')], 'the failed version is saved as a file'
    try:
        _write([BROKEN], ['plan'] + ["```python\n" + BROKEN.replace("banana", "banana%d" % k) + "\n```" for k in range(3)])
        assert False, 'no version ran'
    except ValueError as e:
        assert 'banana' in str(e)
    rec = _last_record()
    assert rec['outcome'] == 'not installed' and len(rec['tries']) == 4, 'the first code and three corrections, then it stops'


def test_when_every_correction_breaks_the_code_the_last_version_that_ran_is_used():
    calls, (code, fn, used) = _write([RIGHT], ['plan'] + ["```python\n" + BROKEN.replace("banana", "banana%d" % k) + "\n```" for k in range(3)])
    assert code == RIGHT and used == 0, 'three worse versions, the good first one ships'


def test_a_reply_without_code_ends_the_corrections():
    calls, (code, fn, used) = _write([RIGHT], ['plan', 'I think the output is wrong but cannot say how'])
    assert code == RIGHT and used == 0 and len(calls['text']) == 2


def test_a_correction_that_is_the_same_code_ends_the_corrections():
    calls, (code, fn, used) = _write([RIGHT], ['plan', "```python\n" + RIGHT.replace("    ", "      ") + "\n```", 'never asked'])
    assert code == RIGHT and used == 0 and len(calls['text']) == 2, 'same code (only spaces differ): no more rounds'
    assert 'is the same code as the last try' in IO.LOG.read_text()


def test_every_policy_is_saved_as_a_file():
    path = IO.save_policy(RIGHT, 'first, accepted after 0 correction(s)')
    text = path.read_text()
    assert path.name.startswith('policy_') and text.splitlines()[0] == '# first, accepted after 0 correction(s)'
    compile(text, path.name, 'exec')


# -- the agent over time --------------------------------------------------------------------------------
def _agent(policy_code=None, general=None):
    """An Agent without __init__ (it starts the model server): the general agent is a stub that presses Enter."""
    agent = AC.Agent.__new__(AC.Agent)
    agent.pool = AC.ThreadPoolExecutor(1)
    agent.reset_game()
    agent.base = types.SimpleNamespace(general=general, step=lambda obs, tools: AC.Action('sequence', {'steps': [{'keys': ['Enter'], 'duration_ms': 200}]}))
    info = {'description': 'Dodge.', 'controls': 'Arrows.', 'width': test_loop.W, 'height': test_loop.H, 'game_id': 'fake', 'title': 'f', 'genre': 'x'}
    agent.key = (info['game_id'], info['description'])
    if policy_code:
        agent.policy, agent.code = CK.compile_policy(policy_code), policy_code
        agent.cur = dict(t0=0.0, steps=0, idle=0, outs=collections.Counter())
    return agent, info


def _fake_write(written, code=RIGHT):
    def write(text, buf, endings=()):
        written.append((text, buf, endings))
        return code, CK.compile_policy(code), 0
    return write


def _run(agent, info, first, last, frame=None):
    """Step the frames first..last-1 (0.2 s apart; `frame(i)` gives the jpeg); returns the keys of every step."""
    out = []
    for i in range(first, last):
        a = agent.step(types.SimpleNamespace(image=(frame or test_loop.frame)(i), elapsed_s=round(i * 0.2, 3), info=info, frames=[], held={},
                                             last_action={'tool': None, 'ok': True, 'error': None}, program_left_s=0.0), [])
        if agent.pending is not None:
            agent.pending.exception(10)
        out.append(a.params['steps'][0]['keys'] if a.tool == 'sequence' and a.params.get('steps') else None)
    return out


def _white():
    buf = io.BytesIO()
    Image.new('RGB', (test_loop.W, test_loop.H), (255, 255, 255)).save(buf, 'JPEG')
    return buf.getvalue()


def test_the_general_agent_plays_the_first_30_s_then_the_written_policy_plays_and_is_rewritten_every_30_s():
    written = []
    old_w, old_every = W.write_policy, AC.POLICY_EVERY_S
    W.write_policy, AC.POLICY_EVERY_S = _fake_write(written), 30.0
    try:
        agent, info = _agent(general=types.SimpleNamespace(game_model={'CONTROLS': 'Arrow keys move the ship', 'OBJECTS': 'white block'}, nt=types.SimpleNamespace(pace='fast'), score_all=[]))
        first = _run(agent, info, 0, 140)                                # 28 s
        assert not written and ['ArrowRight'] not in first, 'nothing is written before 30 s of play'
        more = _run(agent, info, 140, 170)
        assert len(written) == 1, 'the first write comes after 30 s of play'
        text, buf, _ends = written[0]
        assert 'Game: f' in text and 'Brief: Dodge.' in text and 'Controls: Arrows.' in text and 'Arrow keys move the ship' in text, text
        assert len(buf) >= 100 and isinstance(buf[0][1], bytes) and buf[-1][0] > buf[0][0], 'the writer gets about 30 s of recorded steps'
        assert ['Enter'] in more[:5] and more[-1] == ['ArrowRight'], 'the general agent plays until the policy is installed, then the policy plays'
        _run(agent, info, 170, 340)
        assert len(written) == 2 and 'ran ' in written[1][0] and 'pressed nothing' in written[1][0] and RIGHT in written[1][0], 'the rewrite sees the running code and how it did'
        assert 'changed a lot' not in written[1][0]
    finally:
        W.write_policy, AC.POLICY_EVERY_S = old_w, old_every


def test_the_controller_plays_only_hostile_real_time_games():
    def general(threat, pace='fast'):
        return types.SimpleNamespace(game_model={'THREAT': threat} if threat else {}, nt=types.SimpleNamespace(pace=pace), score_all=[])
    old_kind, old_w, old_every = AC.KIND, W.write_policy, AC.POLICY_EVERY_S
    AC.KIND = 'hostile'
    try:
        for threat, pace, want in (('hostile, shots kill me in seconds', 'fast', True), ('Hostile', 'medium', False), ('benign, waiting only wastes time', 'fast', False),
                                   ('none, nothing happens until I act', 'turn', False), ('hostile, but', 'turn', False), ('hostile', 'slow', False), (None, 'fast', False)):
            agent, info = _agent(RIGHT)
            agent.base.general = general(threat, pace)
            assert agent.eligible() is want, (threat, pace)
        agent, info = _agent(RIGHT)
        agent.base.general = general('hostile', 'unknown')
        assert agent.eligible() is False and agent.gate_latched is None, 'unknown pace is not an answer yet'
        agent.base.general = general('hostile', 'fast')
        assert agent.eligible() is True
        agent.base.general = general('hostile', 'slow')
        assert agent.eligible() is True, 'a later pace label does not turn the controller off'
        agent, info = _agent(RIGHT)
        agent.base.general = None
        assert agent.eligible() is False, 'before the coach has spoken the general agent plays'
        AC.KIND = 'any'
        assert agent.eligible() is True
        AC.KIND = 'hostile'
        written = []
        W.write_policy, AC.POLICY_EVERY_S = _fake_write(written), 2.0
        agent, info = _agent(None, general('benign, the road just scrolls'))
        played = _run(agent, info, 0, 40)
        assert ['ArrowRight'] not in played and ['Enter'] in played and not written, 'a benign game: the general agent plays, nothing is written'
        agent2, info2 = _agent(None, general('hostile, falling blocks'))
        played = _run(agent2, info2, 0, 40)
        assert written and ['ArrowRight'] in played, 'a hostile game: a policy is written and plays'
        assert "[controller] on" in IO.LOG.read_text() and "[controller] off" in IO.LOG.read_text()
        assert "a write is due but not started: the controller is not allowed in this game" in IO.LOG.read_text(), 'a benign game says why nothing is written'
    finally:
        AC.KIND, W.write_policy, AC.POLICY_EVERY_S = old_kind, old_w, old_every


def test_a_failed_write_leaves_the_general_agent_playing_and_stops_after_three_failures():
    old_w, old_every = W.write_policy, AC.POLICY_EVERY_S
    calls = []

    def failing(text, buf, endings=()):
        calls.append(1)
        raise ValueError('did not compile')
    W.write_policy, AC.POLICY_EVERY_S = failing, 2.0
    try:
        agent, info = _agent()
        played = _run(agent, info, 0, 300)
        assert len(calls) == 3 and agent.fails == 3 and agent.policy is None and all(k == ['Enter'] for k in played), (len(calls), agent.fails)
        log = IO.LOG.read_text()
        assert "[policy rejected, 3 in a row]" in log and "did not compile" in log and "no more writes in this game" in log and "[write] asked (first)" in log
        assert "[controller] status at" in log and "failed writes in a row 3" in log
    finally:
        W.write_policy, AC.POLICY_EVERY_S = old_w, old_every


def test_a_big_scene_change_hands_the_game_to_the_general_agent_and_the_code_is_reviewed_on_the_new_pictures():
    written = []
    old_w, old_every = W.write_policy, AC.POLICY_EVERY_S
    W.write_policy, AC.POLICY_EVERY_S = _fake_write(written, LEFT), 0.0            # no timer: only the scene change writes
    try:
        agent, info = _agent(RIGHT)
        played = _run(agent, info, 0, 120, frame=lambda i: test_loop.frame(i, scene=0 if i < 40 else 1))          # at step 40 the whole background changes (a new level)
        assert played[:40].count(['ArrowRight']) >= 35, 'the policy plays before the change'
        assert ['Enter'] in played[40:60] and ['ArrowRight'] not in played[41:60], 'after the change the general agent plays'
        assert len(written) == 1 and 'changed a lot' in written[0][0] and RIGHT in written[0][0], 'the review is asked with the running code and the reason'
        assert min(t for t, _ in written[0][1]) >= 8.0, 'the pictures are from after the change'
        assert played[-1] == ['ArrowLeft'] and not agent.suspended, 'the reviewed code plays again'
        assert '[wake] scene change' in IO.LOG.read_text()
    finally:
        W.write_policy, AC.POLICY_EVERY_S = old_w, old_every


def test_a_failed_review_gives_the_game_back_to_the_old_policy():
    old_w, old_every = W.write_policy, AC.POLICY_EVERY_S

    def failing(text, buf, endings=()):
        raise ValueError('did not compile')
    W.write_policy, AC.POLICY_EVERY_S = failing, 0.0
    try:
        agent, info = _agent(RIGHT)
        played = _run(agent, info, 0, 120, frame=lambda i: test_loop.frame(i, scene=0 if i < 40 else 1))
        assert played[-1] == ['ArrowRight'] and not agent.suspended and agent.fails == 1
    finally:
        W.write_policy, AC.POLICY_EVERY_S = old_w, old_every


def test_the_scene_change_threshold_comes_from_the_games_own_screens():
    agent, info = _agent(RIGHT)
    assert agent.wake_threshold() == AC.WAKE_MAX, 'no data yet: only a huge jump wakes the policy, never the lowest threshold'
    agent.changes.extend([0.01] * 100)
    assert agent.wake_threshold() == AC.WAKE_MIN, 'a quiet screen'
    agent.changes.clear(); agent.changes.extend([0.1] * 100)
    assert abs(agent.wake_threshold() - 0.25) < 1e-9, 'a busy screen needs a bigger jump'
    agent.stop_changes.extend([0.2, 0.2, 0.9])
    assert abs(agent.wake_threshold() - 0.2) < 1e-9, 'menus and death screens were seen after jumps of 0.2: do not ask for more than that'
    agent.changes.clear(); agent.changes.extend([0.3] * 100)
    assert agent.wake_threshold() == AC.WAKE_MAX, 'never above the cap'


def test_a_fresh_policy_is_not_woken_by_an_ordinary_jump_before_the_games_change_level_is_known():
    agent, info = _agent(RIGHT)
    agent.alive_since = 0.0
    agent.big_change = 0.2                       # above the lowest threshold, below the cap
    agent._wake(10.0)
    assert not agent.suspended, 'only 0 samples of what this game does: a 20% jump is not yet a scene change'
    agent.big_change = 0.6
    agent._wake(10.0)
    assert agent.suspended
    agent2, info = _agent(RIGHT)
    agent2.pstate.clear()
    _run(agent2, info, 0, 40)                    # the changes are learned from every playing step, before and after the first policy
    assert len(agent2.changes) >= 30, len(agent2.changes)


def test_a_scene_change_followed_by_a_death_screen_is_remembered_as_a_labelled_jump():
    from lv import judge as J
    state = {"kind": "playing"}
    old = AC.SCREENS, IO.screen_line
    try:
        AC.SCREENS = True
        IO.screen_line = lambda image: "KIND: %s | NOTE: x | BUTTON: none" % state["kind"]
        agent, info = _agent(RIGHT)
        white = _white()
        for i in range(160):
            if i == 60:
                state["kind"] = "death"
            _run(agent, info, i, i + 1, frame=lambda k: test_loop.frame(k) if k < 60 else white)
            J.wait()
        assert agent.stop_changes and max(agent.stop_changes) > 0.9, list(agent.stop_changes)
    finally:
        AC.SCREENS, IO.screen_line = old


# -- plumbing that stayed -------------------------------------------------------------------------------
def test_a_policy_can_look_at_the_frames_before_the_current_one():
    code = ("def policy(scene):\n    d = scene.diff(1, 4)\n    scene.state['n'] = scene.state.get('n', 0) + 1\n"
            "    scene.state.setdefault('none', 0)\n    if d is None:\n        scene.state['none'] += 1\n"
            "    scene.state['p4'] = scene.past_rgb(4) is not None\n    return ['ArrowRight'] if scene.state['n'] % 2 else ['ArrowLeft']")
    agent, info = _agent(code)
    played = _run(agent, info, 0, 30)
    assert played[-1] in (['ArrowRight'], ['ArrowLeft']) and not any(k == ['Enter'] for k in played[10:]), played[-5:]
    assert agent.pstate.get('p4') is True and agent.pstate['none'] <= 4, agent.pstate


def test_a_policy_that_raises_or_hands_over_leaves_that_step_to_the_general_agent():
    agent, info = _agent("def policy(scene):\n    return 1 / 0")
    assert all(k == ['Enter'] for k in _run(agent, info, 0, 30)) and agent.errors > 0
    agent, info = _agent("def policy(scene):\n    return 'handoff'")
    assert all(k == ['Enter'] for k in _run(agent, info, 0, 30))


def test_a_policy_can_leave_notes_and_pictures_and_errors_are_kept_for_review():
    import shutil
    d = IO.LOG.parent / 'policy_trace'
    shutil.rmtree(d, ignore_errors=True)
    agent, info = _agent("def policy(scene):\n    scene.log('found nothing', frame=True)\n    return ['ArrowRight']")
    _run(agent, info, 0, 40)
    recs = [json.loads(l) for l in (d / 'trace.jsonl').read_text().splitlines()]
    assert any(r['why'] == 'policy' and r['text'] == 'found nothing' and r['frame'] for r in recs), recs[:3]
    assert any(r['why'] == 'sample' for r in recs), 'the first policy step is sampled'
    assert all((d / r['frame']).exists() for r in recs if 'frame' in r)
    agent, info = _agent("def policy(scene):\n    m = scene.color_mask((0, 0, 0), (255, 255, 255))\n    scene.log('all', frame=True, masks={'mine': m})\n    return []")
    shutil.rmtree(d, ignore_errors=True)
    _run(agent, info, 0, 20)
    r = [json.loads(l) for l in (d / 'trace.jsonl').read_text().splitlines()][0]
    assert r['masks'][0].startswith('color_mask (0, 0, 0)') and r['masks'][1].startswith('mine') and r['masks'][0].endswith('px') and not r['masks'][0].endswith(': 0 px'), r
    pic = Image.open(d / r['frame']).convert('RGB')
    assert pic.size[0] == 640 and pic.size[1] > 400 and pic.getpixel((10, 10)) == AC.TRACE_COLOURS[1], 'the picture is painted with the mask'
    shutil.rmtree(d, ignore_errors=True)
    assert agent.trace_frames <= AC.TRACE_FRAMES and agent.trace_n <= AC.TRACE_MAX
    assert all('objects' in r for r in recs if 'frame' in r), 'a kept picture comes with the numbered objects'
    shutil.rmtree(d, ignore_errors=True)
    agent, info = _agent("def policy(scene):\n    return 1 / 0")
    _run(agent, info, 0, 30)
    recs = [json.loads(l) for l in (d / 'trace.jsonl').read_text().splitlines()]
    assert [r['why'] for r in recs] == ['error'] * AC.TRACE_SPECIAL and 'division by zero' in recs[0]['text'] and recs[0]['frame']
    from lv import policy_api as PA
    scene = PA.PolicyScene(4, 4, [], rgb=None)
    PA.PixelView(scene).log('no sink is fine')                      # a note with nowhere to go does nothing and does not raise


def test_objects_are_numbered_with_size_colour_and_whether_they_moved():
    from lv import objects as OBJ
    def frame(blue_x, orange_y):
        a = np.full((400, 640, 3), (250, 230, 200), np.uint8)
        a[300:312, blue_x:blue_x + 12] = (20, 140, 250)               # a big blue square
        a[120:125, 100:105] = (20, 140, 250)                           # a small blue one
        a[orange_y:orange_y + 8, 200:208] = (250, 160, 10)
        return a
    first, second = OBJ.find(frame(300, 100)), OBJ.find(frame(300, 140))
    assert len(first) == 3, first
    OBJ.link(second, first, 640)
    by = {(o['w'], o['colour'][2]): o for o in second}
    assert by[(12, 250)]['move'] == 'stays' and by[(5, 250)]['move'] == 'stays' and by[(8, 10)]['move'] == 'moved +0,+40', [OBJ.line(o) for o in second]
    big = [o for o in second if o['w'] == 12][0]
    assert big['colour'] == (20, 140, 250) and (big['cx'], big['cy']) == (305, 305) and 'stays' in OBJ.line(big)
    assert OBJ.draw(Image.fromarray(frame(300, 100)), first, 1).size == (640, 400)
    assert 'picture 2:' in OBJ.table([first, second])


def test_the_screen_ledger_is_one_background_job_at_a_time():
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
        IO.screen_line = lambda image: calls.append(1) or "KIND: playing | NOTE: ship | BUTTON: none"
        agent, info = _agent(RIGHT)
        _run(agent, info, 0, 100)                       # 20 s of steps, 5 per second
        J.wait()
        assert 1 <= len(calls) <= 6, f"{len(calls)} looks in 20 s: one every {AC.SCREEN_EVERY_S:g} s at most"
        lines = [json.loads(l) for l in (IO.LOG.parent / 'screens.jsonl').read_text().splitlines()]
        assert lines and lines[-1]['kind'] == 'playing' and (IO.POLICY_DIR / lines[-1]['image']).is_file()
    finally:
        AC.SCREENS, IO.screen_line = old


def test_a_menu_with_a_moving_background_is_not_playing_when_the_screen_record_says_menu():
    from lv import judge as J
    state = {"kind": "menu"}
    old = AC.SCREENS, IO.screen_line
    try:
        AC.SCREENS = True
        IO.screen_line = lambda image: "KIND: %s | NOTE: title screen | BUTTON: 50 60" % state["kind"]
        agent, info = _agent(RIGHT)
        agent.screen_t = -1e9
        played, alive = [], []
        for i in range(120):
            if i == 60:
                state["kind"] = "playing"
            played += _run(agent, info, i, i + 1)                    # every frame differs: pixels alone say playing
            J.wait()
            alive.append(agent.alive)
        assert not any(alive[5:55]) and ['ArrowRight'] not in played[5:55], 'a menu is not played'
        assert all(alive[85:]) and ['ArrowRight'] in played[85:], 'once the record says playing the policy plays'
        assert '[screen] not playing' in IO.LOG.read_text() and '[screen] playing' in IO.LOG.read_text()
    finally:
        AC.SCREENS, IO.screen_line = old


# -- probes: the writer tests its beliefs on the pixels --------------------------------------------------
def test_a_probe_prints_counts_paints_masks_and_reports_its_own_mistakes():
    from lv import code_probe as CP
    shots = W.shots_of(_buf(), W.pick(40))
    text, marked = CP.run_probe("m = scenes[0].color_mask((235, 235, 235), (255, 255, 255))\nmark(1, m, 'white block')\nshow('real colour', scenes[0].rgb[190, 10].tolist())", shots)
    assert 'mask white block on picture 1 is painted magenta' in text and 'pixels, centre' in text and 'real colour' in text, text
    assert len(marked) == 1 and marked[0][0] == 1 and marked[0][1].shape == shots[0]['rgb'].shape
    white = shots[0]['rgb'][..., 0] > 235
    assert (marked[0][1][white] == (255, 0, 255)).all(), 'the selected pixels are painted magenta'
    text, marked = CP.run_probe("mark(1, scenes[0].color_mask((1, 2, 3), (1, 2, 3)), 'nothing')", shots)
    assert 'selected nothing' in text, text
    text, marked = CP.run_probe("mark(1, scenes[0].small(4)[..., 0] > 5, 'small')", shots)
    assert 'is smaller' in text and 'ERROR' in text and not marked, text
    text, marked = CP.run_probe("import os", shots)
    assert 'ERROR' in text, text
    text, marked = CP.run_probe("x = 1", shots)
    assert 'printed nothing' in text and marked == []


def test_the_writer_probes_its_plan_then_writes_with_the_checked_facts():
    W.PROBES = 2
    try:
        probe = "```python\nm = scenes[0].color_mask((235, 235, 235), (255, 255, 255))\nmark(1, m, 'block')\nshow(int(m.sum()))\n```"
        calls, (code, fn, used) = _write([RIGHT], ['PLAN: the player is a dark square', 'First check:\n' + probe, 'FACTS: player | white block, 80x80 px | checked: mask selected 6400 px\nREFUTED: dark square', 'KEEP'])
    finally:
        W.PROBES = 0
    assert code == RIGHT and len(calls['text']) == 4, 'plan, two probe rounds, one look at the test report'
    first, second = calls['text'][1], calls['text'][2]
    assert 'Check it on the real pixels' in first[1] and 'the player is a dark square' in first[1] and 'mark(i, mask, name)' in first[1]
    assert 'Probe 1:' in second[1] and 'pixels, centre' in second[1] and 'Write ONE probe now' in second[1], 'the result of the probe goes into the next round'
    assert len(second[2]) == 1 and len(calls['text'][0][2]) == W.PICTURES, 'the next round sees the one picture with the mask painted on it'
    assert 'FACTS CHECKED ON THE REAL PIXELS' in calls['model'][0][1] and 'REFUTED: dark square' in calls['model'][0][1], 'the facts go to the code writer'
    rec = _last_record()
    assert len(rec['probes']) == 2 and rec['probes'][0]['code'] and 'pixels' in rec['probes'][0]['output'] and rec['probes'][1]['code'] is None


def test_the_writer_goes_on_without_facts_when_a_probe_round_fails():
    W.PROBES = 2
    seen = []

    def ask_text(system, question, image, n=200):
        seen.append(question)
        if 'Check it on the real pixels' in question:
            raise RuntimeError('model down')
        return 'plan' if len(seen) == 1 else 'KEEP'
    old = IO.ask_model, IO.ask_text
    IO.ask_model, IO.ask_text = (lambda system, text, image: RIGHT), ask_text
    try:
        code, fn, used = W.write_policy('Game: g\nBrief: b', _buf())
    finally:
        IO.ask_model, IO.ask_text = old
        W.PROBES = 0
    assert code == RIGHT and '[probe failed]' in IO.LOG.read_text()


def test_a_run_that_ends_keeps_the_moments_before_the_end_for_the_next_write():
    agent, info = _agent(RIGHT)
    agent.buf.extend(_buf(20))
    agent.used_policy = True
    agent.cmds.extend(['hold ArrowRight', 'hold ArrowRight'])
    agent.pstate['debug'] = 'player not found'
    agent.alive_since = 0.0
    agent.on_death(7.6)
    assert len(agent.endings) == 1 and 2 <= len(agent.endings[0]['jpegs']) <= 4
    note = agent.endings[0]['note']
    assert 'lived 8 s' in note
    assert 'hold ArrowRight' in note and 'player not found' in note, note
    agent.on_death(7.6); agent.on_death(7.6); agent.on_death(7.6)
    assert len(agent.endings) == 3, 'only the newest three are kept'
    text = agent._text(info)
    assert 'How long the last runs lived' in text and '7.6 s, 7.6 s' in text and 'one specific thing kills the player' in text, text


def test_the_plan_sees_the_pictures_of_the_end_and_is_asked_why_it_ended():
    ends = [{'note': 'Run 1 lived 8 s; the code\'s last keys were: none.', 'jpegs': [test_loop.frame(i) for i in range(3)]}]
    old = IO.ask_model, IO.ask_text
    seen = []
    IO.ask_model = lambda system, text, image: RIGHT
    IO.ask_text = lambda system, q, image, n=200: (seen.append((q, image)), 'WHY: it hit the wall' if len(seen) == 1 else 'KEEP')[1]
    try:
        W.write_policy('Game: g\nBrief: b', _buf(), ends)
    finally:
        IO.ask_model, IO.ask_text = old
    q, images = seen[0]
    assert len(images) == W.PICTURES + 3 and 'Pictures %d to %d are NOT from the current play' % (W.PICTURES + 1, W.PICTURES + 3) in q and 'WHY:' in q and 'Run 1 lived 8 s' in q
    assert 'WHY: it hit the wall' in _last_record()['spec']['plan']


def _fill_banks(agent, play_scene, stop_scene):
    """The ledger's pictures: a few small grey frames of the playing screen and of the not-playing screen."""
    for kind, scene in (('play', play_scene), ('stop', stop_scene)):
        for i in range(4):
            agent.bank[kind].append(AC.small_grey(Image.open(io.BytesIO(test_loop.frame(i, scene=scene))).convert('RGB')))


def test_a_quiet_play_screen_that_matches_the_playing_pictures_is_alive_even_without_motion():
    agent, info = _agent(RIGHT)
    _fill_banks(agent, play_scene=0, stop_scene=1)
    out = _play_moving(agent, info, [False] * 30)                              # the same still picture for 6 s: no pixel motion at all
    assert agent.alive and agent.look == 'play', (agent.alive, agent.look)
    assert ('code', ['ArrowRight']) in out[5:], 'the policy plays on a still screen that looks like play'


def test_a_moving_screen_that_matches_the_not_playing_pictures_is_not_alive():
    agent, info = _agent(RIGHT)
    _fill_banks(agent, play_scene=0, stop_scene=1)
    out = []
    for i in range(40):                                                         # the block jumps every tick (motion says alive) on the stop-screen background
        a = agent.step(types.SimpleNamespace(image=test_loop.frame(i, scene=1), elapsed_s=round(i * 0.2, 3), info=info, frames=[], held={},
                                             last_action={'tool': None, 'ok': True, 'error': None}, program_left_s=0.0), [])
        out.append((a.meta or {}).get('mode'))
    assert agent.look == 'stop' and not agent.alive and 'code' not in out, (agent.look, agent.alive, set(out))
    assert '[match]' in IO.LOG.read_text()


def test_matching_stays_unsure_until_each_bank_has_pictures():
    agent, info = _agent(RIGHT)
    agent.bank['play'].append(AC.small_grey(Image.open(io.BytesIO(test_loop.frame(0))).convert('RGB')))
    assert agent._match(Image.open(io.BytesIO(test_loop.frame(1, scene=1))).convert('RGB'), 1.0) is None


def _play_moving(agent, info, pattern):
    """One step per entry of `pattern` (True = the screen moves, False = it stays put); returns (mode, keys) of every step."""
    out = []
    for i, moving in enumerate(pattern):
        a = agent.step(types.SimpleNamespace(image=test_loop.frame(i, moving=moving), elapsed_s=round(i * 0.2, 3), info=info, frames=[], held={},
                                             last_action={'tool': None, 'ok': True, 'error': None}, program_left_s=0.0), [])
        out.append(((a.meta or {}).get('mode'), a.params['steps'][0]['keys'] if a.tool == 'sequence' and a.params.get('steps') else None))
    return out


def test_the_restart_key_is_read_from_the_start_line():
    assert AC.restart_key('Press Space.') == 'Space' and AC.restart_key('Press the Space bar to start or restart') == 'Space'
    assert AC.restart_key('Tap Enter to play again') == 'Enter' and AC.restart_key('press RETURN') == 'Enter'
    assert AC.restart_key('Press R after game over') == 'r' and AC.restart_key('click the PLAY button') is None
    assert AC.restart_key('press a button to start') is None and AC.restart_key(None) is None and AC.restart_key('') is None


def _start_general(start):
    return types.SimpleNamespace(game_model={'START': start}, nt=types.SimpleNamespace(pace='fast'), score_all=[])


def test_after_a_death_the_controller_presses_the_start_key_itself_and_then_hands_over():
    agent, info = _agent(RIGHT, _start_general('Press Space.'))
    steps = _play_moving(agent, info, [True] * 20 + [False] * 40)             # it dies and the screen stays dead
    presses = [i for i, (m, k) in enumerate(steps) if m == 'restart' and k == ['Space'] and i >= 20]
    assert len(presses) == AC.RESTART_TRIES, presses
    assert all(b - a >= 5 for a, b in zip(presses, presses[1:])), 'one press a second, not every step'
    assert ['Enter'] in [k for m, k in steps[presses[-1]:]], 'after the tries the general agent (the stub presses Enter) plays'
    assert steps[:20].count(('code', ['ArrowRight'])) >= 15
    agent2, info2 = _agent(RIGHT, _start_general('Press Space.'))
    steps2 = _play_moving(agent2, info2, [True] * 20 + [False] * 10 + [True] * 20)          # the restart works: the screen moves again
    assert any(m == 'restart' and k == ['Space'] for m, k in steps2) and ['Enter'] not in [k for _, k in steps2], 'no model call was needed'
    assert steps2[-1] == ('code', ['ArrowRight']) and agent2.restart_tries == 0, 'the controller plays again and the count starts over'


def test_no_scripted_restart_for_a_click_start_or_when_it_is_off():
    agent, info = _agent(RIGHT, _start_general('Click the PLAY button.'))
    assert 'restart' not in [m for m, _ in _play_moving(agent, info, [True] * 20 + [False] * 20)]
    agent, info = _agent(RIGHT, _start_general('Press Space.'))
    old = AC.FAST_RESTART
    AC.FAST_RESTART = False
    try:
        assert 'restart' not in [m for m, _ in _play_moving(agent, info, [True] * 20 + [False] * 20)]
    finally:
        AC.FAST_RESTART = old


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_") and callable(f):
            f(); print("ok  ", n)
    print("ok")
