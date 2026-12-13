"""The actor's memory of its own verdicts (lv/learned.py) and how the loop feeds it."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lv import learned as L


def test_parse_verdict():
    p = L.parse_verdict
    assert p('DID click PLAY -> good: was the menu, now the game | GO the core centre | BLOCK none | SO wait') == ('good', 'was the menu, now the game')
    assert p('DID right-click on grass -> no change: the same tooltip | GO a b top | BLOCK none | SO x') == ('none', 'the same tooltip')
    assert p('DID tap ArrowUp -> bad: moved away from the stairs') == ('bad', 'moved away from the stairs')
    assert p('GO the blue stairs right | BLOCK none | SO tap ArrowRight, because x') is None      # the decide form has no DID part
    assert p('') is None and p(None) is None


def test_key_rounds_positions():
    assert L.key('rclick 700 500') == L.key('rclick 690 510') == 'rclick 700 500'
    assert L.key('click 350 530') != L.key('click 700 500')


def entry(cmd, verdict, result='3.0% of the screen changed', change=0.03, t=10.0):
    return {'cmd': cmd, 'verdict': verdict, 'result': result, 'change': change, 't': t, 'land': t}


def test_memory_counts_checks_and_reports():
    m = L.Learned()
    scores = [(5.0, '100'), (40.0, '120')]                                       # a rising score around t=10: it does not contradict "good"
    es = [entry('rclick 700 500', ('bad', 'was 300 from the wall, now 100')), entry('rclick 710 500', ('bad', 'was 100 from the wall, now 50')),
          entry('click 350 530', ('good', 'was x, now y'), result='no visible change', change=0.0),     # said good, the screen did not move: counts as no effect
          entry('tap ArrowUp', ('good', 'was far, now near')), entry('tap ArrowUp', ('good', 'was near, now at it')),
          {'cmd': 'tap Space', 'verdict': ('good', 'x'), 'change': None, 't': 10.0}]                    # the result is not measured yet: not counted
    m.settle(es, scores, 100.0); m.settle(es, scores, 100.0)                                             # twice: still counted once
    assert m.rows[L.key('rclick 700 500')]['bad'] == 2 and m.rows[L.key('rclick 700 500')]['why'] == 'was 100 from the wall, now 50'
    assert m.rows[L.key('click 350 530')]['none'] == 1 and m.rows[L.key('click 350 530')]['good'] == 0
    assert L.key('tap Space') not in m.rows
    t = m.text()
    assert 'rclick 710 500: bad x2' in t and 'tap ArrowUp: worked x2' in t and 'click 350 530: no effect x1' in t, t
    assert t.index('rclick 710 500') < t.index('tap ArrowUp'), 'failures first'
    assert L.Learned().text() == ''


def test_a_falling_score_overrules_good_and_an_unchecked_good_counts_half():
    m = L.Learned()
    es = [entry('rclick 700 500', ('good', 'was far, now near'), t=50.0)]
    m.settle(es, [(40.0, '12'), (70.0, '8')], 100.0)                                                    # the score fell across the input
    r = m.rows[L.key('rclick 700 500')]
    assert r['bad'] == 1 and r['good'] == 0 and 'score fell' in r['why'], r
    m2 = L.Learned()
    one = [entry('tap Up', ('good', 'was far, now near'))]
    m2.settle(one, [], 100.0)                                                                           # no reading at all: half
    assert m2.rows[L.key('tap Up')]['good'] == 0.5 and m2.text() == '', 'one unchecked good is not "worked"'
    two = [entry('tap Up', ('good', 'was near, now at it'), t=20.0)]
    m2.settle(two, [], 100.0)
    assert 'tap Up: worked x1' in m2.text()
    m3 = L.Learned()
    m3.settle([entry('tap Up', ('good', 'a'))], [], 12.0)                                               # only 2 s after the input: it still waits for a reading
    assert m3.rows == {}
    m3.settle([entry('tap Up', ('good', 'a'))], [(5.0, '1'), (30.0, '2')], 12.0)                        # a reading on each side: counted at once
    assert m3.rows[L.key('tap Up')]['good'] == 1


def test_the_score_number_is_read_from_text():
    assert L.number('$1,250') == 1250.0 and L.number('score 12') == 12.0 and L.number('?') is None
    assert L.trend(10, [(5, '3'), (20, '1')]) == 'fell' and L.trend(10, [(5, '3')]) is None and L.trend(10, [(5, '3'), (20, '3')]) == 'flat'


def test_judge_reply_parses():
    from lv import judge
    assert judge.parse('JUDGE: bad: was the wall 300 away, now 100 away') == ('bad', 'was the wall 300 away, now 100 away')
    assert judge.parse('JUDGE: no change: was the same, now the same') == ('none', 'was the same, now the same')
    assert judge.parse('JUDGE: good') == ('good', '') and judge.parse('the input was fine') is None and judge.parse(None) is None


def test_a_busy_judge_skips_and_a_failing_call_is_dropped():
    from lv import judge
    e1, e2, e3 = {}, {}, {}
    gate = __import__('threading').Event()
    assert judge.submit(e1, lambda: (gate.wait(5), 'JUDGE: good: was far, now near')[1])
    assert not judge.submit(e2, lambda: 'JUDGE: bad: x'), 'one judge call at a time'
    gate.set(); judge.wait()
    assert e1['verdict'] == ('good', 'was far, now near') and e1['judged'] and 'verdict' not in e2
    def boom():
        raise TimeoutError('slow')
    assert judge.submit(e3, boom); judge.wait()
    assert 'verdict' not in e3, 'a failing call leaves no verdict and does not raise'


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("ok  ", n)
