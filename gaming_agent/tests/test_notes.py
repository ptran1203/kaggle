"""Offline tests for lv/notes.py (no model, no GPU, no game). Run from gaming_agent/:  python -m pytest tests -q   or   python tests/test_notes.py"""
import os, sys, random

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: F401  (flags first, then lv)
from lv import notes as N


def fed(share, ticks=60):
    """A Notes whose last `ticks` ticks changed the screen on about `share` of them."""
    n = N.Notes()
    for i in range(ticks):
        n.tick_moved(i < round(share * ticks))
    return n


def test_coach_word_wins_without_measurement():
    n = N.Notes()
    n.set_pace('fast: things move every tick', 10)
    assert n.pace == 'fast'
    n = N.Notes()
    n.set_pace('turn-based, nothing moves', 10)
    assert n.pace == 'turn'


def test_no_word_no_ticks_stays_unknown():
    n = N.Notes()
    n.set_pace('real-time', 10)
    assert n.pace == 'unknown' and n.pace_log == []


def test_no_word_uses_measured_share():
    for share, want in ((1.0, 'fast'), (0.6, 'medium'), (0.1, 'slow')):
        n = fed(share)
        n.set_pace('real-time', 10)
        assert n.pace == want, (share, n.pace)


def test_measurement_overrides_wrong_coach():
    n = fed(1.0)
    n.set_pace('slow, takes a while', 10)
    assert n.pace == 'fast'
    n = fed(0.1)
    n.set_pace('fast', 10)
    assert n.pace == 'slow'


def test_log_only_on_change():
    n = fed(1.0)
    n.set_pace('fast', 10)
    n.set_pace('fast', 20)
    assert len(n.pace_log) == 1


def test_negation_in_pace_line():
    """'not slow' must not count as slow (fixed 2026-12-06)."""
    for line, want in (('real-time, not slow', 'unknown'), ("isn't fast, it is slow", 'slow'), ('never slow, fast', 'fast')):
        n = N.Notes()
        n.set_pace(line, 10)
        assert n.pace == want, (line, n.pace)


def test_autooff_needs_stale_cards_complete_and_fast():
    gm, strat = {'GAME': 'g', 'CONTROLS': 'c', 'PACE': 'fast'}, 'go'
    n = fed(1.0)
    n.set_pace('fast', 1)
    for _ in range(2):
        n.card_done(False)
    assert not n.autooff_wanted(gm, strat, 2)             # only 2 stale
    n.card_done(False)
    assert n.autooff_wanted(gm, strat, 2)                 # 3 stale
    assert not n.autooff_wanted({'GAME': 'g'}, strat, 2)  # card incomplete
    assert not n.autooff_wanted(gm, '', 2)                # no strategy yet
    assert not n.autooff_wanted(gm, strat, 0), 'a coach that learned nothing must not stop'
    n.card_done(True)
    assert n.stale == 0 and not n.autooff_wanted(gm, strat, 2)


def test_autooff_never_in_slow_turn_unknown():
    gm = {'GAME': 'g', 'CONTROLS': 'c', 'PACE': 'x'}
    for word, share in (('slow', 0.1), ('turn-based', 0.5)):
        n = fed(share)
        n.set_pace(word, 1)
        for _ in range(5):
            n.card_done(False)
        assert not n.autooff_wanted(gm, 's', 2), word
    n = N.Notes()
    for _ in range(5):
        n.card_done(False)
    assert not n.autooff_wanted(gm, 's', 2)               # unknown pace


def test_strategy_and_idea_dedupe():
    n = N.Notes()
    n.note_strategy(1, 'a'); n.note_strategy(2, 'a'); n.note_strategy(3, 'b')
    assert [s['text'] for s in n.strategies] == ['a', 'b']
    n.note_idea(1, 'press space'); n.note_idea(2, 'press space')
    assert len(n.ideas) == 1


def test_texts_never_crash_on_random_input():
    rnd = random.Random(0)
    n = N.Notes()
    for i in range(300):
        n.all.append({'id': i, 't': i * 1.0, 'cmd': rnd.choice(['press space', 'click 10 20', 'hold left 500']), 
                      'kind': 'k', 'change': rnd.choice([None, 0.0, 0.3, 1.0]), 'before': None, 'after': None, 'pins': set()})
        if i % 20 == 0:
            n.note_strategy(i, f'strategy {i % 3}'); n.note_idea(i, f'try idea {i % 5}')
    score = [(t, rnd.choice(['10', 'x', '1,250', '', None])) for t in range(0, 300, 7)]
    for fn in (lambda: n.log_text(score, 300.0), lambda: n.strategy_text(score, 300.0), n.ideas_text, n.stale_text, n.pace_text):
        assert isinstance(fn(), str)


if __name__ == '__main__':
    bad = 0
    for name, fn in list(globals().items()):
        if name.startswith('test_') and callable(fn):
            try:
                r = fn()
                print('ok  ', name, '' if r is None else f'-> {r!r}')
            except Exception as e:
                bad += 1
                print('FAIL', name, type(e).__name__, e)
    sys.exit(1 if bad else 0)
