"""Offline test of agent v2 (lv/v2.py): fake model and frames, no GPU. Run from gaming_agent/: python tests/test_v2.py"""
import os, sys, tempfile, threading, types
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: F401
os.environ['GGA_ANALYST_EVERY'] = '3'
os.environ['GGA_REVIEW_EVERY'] = '4'
os.environ['GGA_LOGDIR'] = tempfile.mkdtemp()
from lv import v2
from lv.backend import MANAGER
from test_loop import frame, W, H, DT

CARD = ('GAME: dodge the blocks\nCONTROLS: arrows move\nOBJECTS: player is a white square; blocks are red\nPACE: fast, things move every tick\n'
        'START: press Space\nRULES: left key moves the square left -> dodge\nSTRATEGY: stay left of the red blocks\nAVOID: do not touch red blocks\nSTATE: playing\nSCORE: 12')
REVIEW = 'FINDINGS: BELIEF: player is a white square | EVIDENCE: the square never moved | FIX: find the mover\nPROGRESS: flat, score 12 -> 12\nADVICE: too vague, no exact key\nNEXT: sharpen, name one key'


class Fake:
    def __init__(self):
        self.calls = []
    def generate(self, system, images, text, prefill, max_new, mode, budget=None, on_partial=None):
        self.calls.append((mode, system[:20], text, len(images)))
        if mode == 'plan':
            return REVIEW if 'REVIEWER' in system[:40] else CARD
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
        assert ag.ws.f['GAME'] == 'dodge the blocks' and ag.cards >= 2 and ag.reviews >= 1, (ag.cards, ag.reviews)
        see = [c for c in m.calls if c[0] == 'see']
        assert 'FROM YOUR NOTES' in see[-1][2] and 'stay left of the red blocks' in see[-1][2] and 'REVIEWER' in see[-1][2], see[-1][2]
        assert 'FROM YOUR NOTES' not in see[0][2]
        assert 'EVIDENCE' in v2.Workspace.render(ag.ws) or 'find the mover' in ag.ws.review
        assert os.path.exists(os.path.join(os.environ['GGA_LOGDIR'], 'notes.md')) and os.path.exists(os.path.join(os.environ['GGA_LOGDIR'], 'review', 'R01.md'))
        an = [c for c in m.calls if c[0] == 'plan' and c[1].startswith('You are the ANALYST')]
        assert an and an[-1][3] == 3 or an[-1][3] >= 1
        # restart keeps the notes through STORE
        ag2 = v2.Agent()
        obs = types.SimpleNamespace(image=frame(0), elapsed_s=0.0, info=info, frames=[], held={}, last_action=None, program_left_s=0.0)
        ag2.step(obs, [])
        assert ag2.ws.f.get('GAME') == 'dodge the blocks'
        print('ok')
    finally:
        for k, v in saved.items():
            if v is None: MANAGER.__dict__.pop(k, None)
            else: setattr(MANAGER, k, v)


if __name__ == '__main__':
    test_pipeline()


def test_slow_reply_and_gpu():
    import time
    from lv import backend as B
    B.ABORT.clear()
    B.MAX_REPLY_S = 0.05
    try:
        B._slow('see', 0.01)
        assert not B.ABORT
        try:
            B._slow('see', 0.2)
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


if __name__ == '__main__':
    test_slow_reply_and_gpu()
