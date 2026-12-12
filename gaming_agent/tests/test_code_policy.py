"""Offline tests of agent_code.py (the model writes a control policy): the reply budget and the idle-policy rewrite.
Run from gaming_agent/:  python tests/test_code_policy.py"""
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_loop  # noqa: F401  (sets up the import paths, the fake harness package and the env)
from PIL import Image

import agent_code as AC

import tempfile
from pathlib import Path
_tmp = Path(tempfile.mkdtemp())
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

    def fake_write(text, image, trace, tries=3, end_image=None):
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
    names = sorted(f.name for f in AC.POLICY_DIR.iterdir())
    assert names == ['rejected_fake_01.py'], names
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

    def fake_write(text, image, trace, tries=3, end_image=None):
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


if __name__ == '__main__':
    test_a_reply_cut_by_the_budget_is_asked_again_with_more_room()
    test_a_policy_that_presses_nothing_is_rewritten_during_the_attempt_and_replaced_at_once()
    test_every_policy_is_saved_as_a_file_with_its_result_and_rejected_ones_too()
    test_the_policy_is_rewritten_on_a_timer_with_its_numbers_and_an_idle_rewrite_rolls_back()
    print('ok')
