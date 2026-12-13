"""The actor's memory of its own verdicts (lv/learned.py) and how the loop feeds it."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lv import learned as L


def test_parse_verdict():
    p = L.parse_verdict
    assert p('DID click PLAY -> good: the timer started | GO the core centre | BLOCK none | SO wait') == ('good', 'the timer started')
    assert p('DID right-click on grass -> no change: the same tooltip | GO a b top | BLOCK none | SO x') == ('none', 'the same tooltip')
    assert p('DID tap ArrowUp -> bad: moved away from the stairs') == ('bad', 'moved away from the stairs')
    assert p('GO the blue stairs right | BLOCK none | SO tap ArrowRight, because x') is None      # the decide form has no DID part
    assert p('') is None and p(None) is None


def test_key_rounds_positions():
    assert L.key('rclick 700 500') == L.key('rclick 690 510') == 'rclick 700 500'
    assert L.key('click 350 530') != L.key('click 700 500')


def entry(cmd, verdict, result='3.0% of the screen changed', change=0.03):
    return {'cmd': cmd, 'verdict': verdict, 'result': result, 'change': change}


def test_memory_counts_checks_and_reports():
    m = L.Learned()
    es = [entry('rclick 700 500', ('bad', 'the core moved away')), entry('rclick 710 500', ('bad', 'the core moved away again')),
          entry('click 350 530', ('good', 'nothing happened'), result='no visible change', change=0.0),       # said good, the screen did not move: counts as no effect
          entry('tap ArrowUp', ('good', 'closer to the stairs')), entry('tap ArrowUp', ('good', 'closer again')),
          {'cmd': 'tap Space', 'verdict': ('good', 'x'), 'change': None}]                                       # not settled yet: not counted
    m.settle(es); m.settle(es)                                                                                  # twice: still counted once
    assert m.rows[L.key('rclick 700 500')] == {'good': 0, 'bad': 2, 'none': 0, 'cmd': 'rclick 710 500', 'why': 'the core moved away again'}
    assert m.rows[L.key('click 350 530')]['none'] == 1 and m.rows[L.key('click 350 530')]['good'] == 0
    assert L.key('tap Space') not in m.rows
    t = m.text()
    assert 'rclick 710 500: bad x2' in t and 'tap ArrowUp: worked x2' in t and 'click 350 530: no effect x1' in t, t
    assert t.index('rclick 710 500') < t.index('tap ArrowUp'), 'failures first'
    assert L.Learned().text() == ''


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("ok  ", n)
