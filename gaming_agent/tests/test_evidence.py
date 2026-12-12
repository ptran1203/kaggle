"""Offline test of GGA_EVIDENCE: the coach prompt asks for a reason behind every rule, the BECAUSE line is kept and shown back on the next card.
Run from gaming_agent/:  python tests/test_evidence.py"""
import os
import sys

os.environ["GGA_EVIDENCE"] = "1"                       # read when lv.coach is imported
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_loop

CARD = test_loop.CARD_FAST.replace('STRATEGY: stay left of the blocks\n', 'STRATEGY: stay left of the blocks\nBECAUSE: stay left -> SEEN: lives fell 3 times when I stood right -> check: lives stay up for 20 s\n')


def test_prompt_and_loop():
    from lv import coach
    from lv.backend import MANAGER
    assert 'GUESS' in coach.SYSTEM_COACH and 'BECAUSE:' in coach.SYSTEM_COACH and 'brief\'s own words' in coach.SYSTEM_COACH
    agent, model = test_loop.make_agent([CARD, CARD], plan_every=4.0)
    texts, inner = [], MANAGER.generate

    def spy(system, images, text, prefill, max_new, mode, **kw):
        if mode == 'plan':
            texts.append(text)
        return inner(system, images, text, prefill, max_new, mode, **kw)
    MANAGER.generate = spy
    try:
        test_loop.run(agent, 14.0)
        assert getattr(agent, 'because', '').startswith('stay left -> SEEN'), getattr(agent, 'because', None)
        assert any('WHY YOU WROTE YOUR LAST STRATEGY' in t and 'stay left -> SEEN' in t for t in texts), 'the next card did not get its own reasons back'
        assert agent.strategy == 'stay left of the blocks'
    finally:
        MANAGER.generate = inner
        test_loop.done(agent)


if __name__ == '__main__':
    test_prompt_and_loop()
    print('ok')
