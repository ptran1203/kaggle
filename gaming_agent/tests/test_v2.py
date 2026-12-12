"""Offline test of agent v2 (lv/v2.py): fake model and frames, no GPU. Run from gaming_agent/: python tests/test_v2.py"""
import os, sys, tempfile, threading, types
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: F401
os.environ['GGA_COACH_EVERY'] = '3'
os.environ['GGA_LOGDIR'] = tempfile.mkdtemp()
from lv import v2
from lv.backend import MANAGER
from test_loop import frame, W, H, DT

CARD = ('REVIEW: stuck | vague | sharpen | score 12 -> 12, 3 different inputs\nGAME: dodge the blocks\nCONTROLS: arrows move\nOBJECTS: player is a white square; blocks are red\nLAYOUT: score top-left x 20-200 y 20-60\n'
        'PACE: fast, things move every tick\nSTART: press Space\nFACT: left_moves | SEEN | left key moves the square left | tap ArrowLeft at 4 s moved it\nFACT: red_hurts | GUESS | red blocks hurt | none yet\n'
        'TEST: red_hurts | do red blocks hurt | touch one when 3 lives are left\nWORKED: tap ArrowLeft -> square moves left\nFAILED: tap ArrowUp -> nothing\n'
        'STRATEGY: stay left of the red blocks\nAVOID: do not touch red blocks\nMEMO: always name the key and the target\'s look\nSTATE: playing\nSCORES: 12, 12, 12')


class Fake:
    def __init__(self):
        self.calls = []
    def generate(self, system, images, text, prefill, max_new, mode, budget=None, on_partial=None):
        self.calls.append((mode, system[:20], text, len(images)))
        if mode == 'plan':
            return CARD
        return 'SEE: block left\nACT: tap ArrowRight'


def test_pipeline():
    m = Fake()
    saved = {k: getattr(MANAGER, k, None) for k in ('generate', 'ready')}
    MANAGER.generate, MANAGER.ready = m.generate, (lambda: True)
    try:
        v2.STORE.clear()
        ag, t, acts = v2.Agent(), 0.0, []
        for i in range(160):
            info = {'description': 'Dodge blocks.', 'controls': 'Arrows.', 'width': W, 'height': H, 'game_id': 'fake', 'title': 'fake'}
            obs = types.SimpleNamespace(image=frame(i), elapsed_s=t, info=info, frames=[], held={}, last_action={'tool': None, 'ok': True, 'error': None}, program_left_s=0.0)
            acts.append(ag.step(obs, []))
            if ag.pending is not None:
                ag.pending[0].result(10)
            t = round(t + DT, 3)
        assert all(a.tool != 'skip' for a in acts), [a.tool for a in acts][:10]
        kb = ag.ws.kb
        assert kb.f['GAME'] == 'dodge the blocks' and ag.cards >= 3, ag.cards
        assert kb.facts['left_moves']['confirmed'] >= 2 and kb.facts['red_hurts']['tag'] == 'GUESS'
        assert kb.reviews and kb.reviews[-1]['verdict'] == 'stuck' and kb.memo == ["always name the key and the target's look"]
        see = [c for c in m.calls if c[0] == 'see']
        assert 'FROM YOUR NOTES' in see[-1][2] and 'stay left of the red blocks' in see[-1][2] and 'KNOWN (confirmed)' in see[-1][2] and 'TRY WHEN IT IS SAFE' in see[-1][2], see[-1][2]
        assert 'FROM YOUR NOTES' not in see[0][2]
        coach = [c for c in m.calls if c[0] == 'plan']
        last = coach[-1][2]
        assert 'YOUR LAST CARDS' in last and 'MEASURED:' in last and 'FOLLOWED' in last and 'YOUR REVIEW OF IT' in last and 'YOUR FACTS' in last and 'YOUR MEMO' in last, last
        assert 'SCORE CHANGES' not in last   # the fake never changes the score
        d = os.environ['GGA_LOGDIR']
        assert os.path.exists(os.path.join(d, 'notes.md')) and os.path.exists(os.path.join(d, 'knowledge.json')) and os.path.exists(os.path.join(d, 'cards', 'C01.md'))
        # restart keeps the notes through STORE
        ag2 = v2.Agent()
        obs = types.SimpleNamespace(image=frame(0), elapsed_s=0.0, info=info, frames=[], held={}, last_action=None, program_left_s=0.0)
        ag2.step(obs, [])
        assert ag2.ws.f.get('GAME') == 'dodge the blocks' and ag2.ws.kb.facts
        print('ok')
    finally:
        for k, v in saved.items():
            if v is None: MANAGER.__dict__.pop(k, None)
            else: setattr(MANAGER, k, v)


def test_knowledge_merge_memo_revert_and_score_attribution():
    from lv.coach2 import Knowledge, score_changes, period_stats
    kb = Knowledge()
    kb.apply('REVIEW: too early | none | keep | first\nFACT: a | GUESS | the coin gives points | none\nMEMO: be brief', 10, 10)
    kb.apply('REVIEW: progress | none | raise | score up\nFACT: a | SEEN | the coin gives points | +10 at 14 s\nMEMO: name the key', 40, 40)
    assert kb.facts['a']['confirmed'] == 2 and kb.facts['a']['tag'] == 'SEEN' and kb.memo == ['name the key'] and kb.memo_prev == ['be brief']
    kb.apply('REVIEW: worse | vague | sharpen | score fell', 70, 70)
    kb.apply('REVIEW: worse | ignored | replace | score fell again\nREFUTE: a | the coin did not pay', 100, 100)
    assert kb.memo == ['be brief'], 'two worse cards in a row put the memo back'
    assert kb.facts['a']['status'] == 'refuted' and 'KNOWN' not in ' '.join(kb.player_rows())
    rec = [dict(t=t, cmd=f'hold Mouse {t} 5', change=1, result='the picture changed', see='aim at the coin') for t in range(0, 10)]
    sc = score_changes([(2, '100'), (6, '120'), (9, '120')], rec)
    assert len(sc) == 1 and '+20' in sc[0] and 'hold Mouse N N' in sc[0], sc
    assert 'FOLLOWED 100%' in period_stats(rec, 0, 10, 'aim at the coin first', [(2, '100'), (9, '120')])
    print('knowledge ok')


if __name__ == '__main__':
    test_pipeline()
    test_knowledge_merge_memo_revert_and_score_attribution()


def test_slow_reply_and_gpu():
    import time
    from lv import backend as B
    B.ABORT.clear()
    B.MAX_REPLY_S = 0.05
    try:
        B._slow('see', 0.01)
        assert not B.ABORT
        try:
            B._slow("see", 0.2)
            assert False
        except B.ModelTooSlow:
            pass
        assert B.ABORT and 'ModelTooSlow' in B.ABORT[0]
        B._slow('plan', 0.1)                                 # plans get 4x the limit
    finally:
        B.ABORT.clear(); B.MAX_REPLY_S = 30.0
    B.gpu_check('load_tensors: offloaded 41/41 layers to GPU', min_used_mib=0)
    try:
        B.gpu_check('load_tensors: offloaded 10/41 layers to GPU', min_used_mib=0)
        assert False
    except RuntimeError as e:
        assert '10/41' in str(e)
    print('slow/gpu ok')


def test_calls_are_logged_except_in_the_submission_rerun():
    import os
    from PIL import Image
    from lv import backend as B
    n0, k0 = len(B.CALLS), len(B.CALL_IMGS)
    B.log_call(0.0, 'see', 'sys', [Image.new('RGB', (32, 32))], 'text', 'reply')
    assert len(B.CALLS) == n0 + 1 and len(B.CALL_IMGS) == k0 + 1
    os.environ['KAGGLE_IS_COMPETITION_RERUN'] = '1'
    try:
        B.log_call(0.0, 'see', 'sys', [Image.new('RGB', (32, 32))], 'text', 'reply')
    finally:
        del os.environ['KAGGLE_IS_COMPETITION_RERUN']
    assert len(B.CALLS) == n0 + 1 and len(B.CALL_IMGS) == k0 + 1, 'a rerun keeps no call log and encodes no images'
    print('call log ok')


if __name__ == '__main__':
    test_slow_reply_and_gpu()
    test_calls_are_logged_except_in_the_submission_rerun()
