"""Rules and notes of the background helper (lv/insights.py, GGA_INSIGHTS / GGA_SCRATCHPAD)."""
import os, sys, threading
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lv import insights as I


def test_replies_parse_and_a_missing_prefill_is_added():
    r = I.parse_rules(I.tagged('when two same tiles sit in a row: drag one toward the other -> they merge, because the score rose\nRULE: when the board is full: nothing moves', 'RULE:'))
    assert len(r) == 2 and r[0].startswith('when two same tiles')
    assert I.parse_rules('nothing useful') is None and I.parse_rules(None) is None
    assert I.parse_notes('NOTE: cat at upper left\nNOTE: key at upper right') == ['cat at upper left', 'key at upper right']
    assert I.parse_notes('NOTE: same') is None and I.parse_notes('') is None
    assert len(I.parse_rules('\n'.join(f'RULE: rule number {i} about something {i}' for i in range(9)))) == I.MAX_RULES


def test_a_kept_rule_gains_a_confirmation_a_left_out_rule_is_gone():
    m = I.Memory()
    m.update_rules(['when two same tiles sit in a row: drag one toward the other, they merge', 'when on the game over screen: clicking the label does nothing'])
    assert [r['n'] for r in m.rules] == [1, 1]
    m.update_rules(['when two equal tiles sit in a row: dragging one toward the other makes them merge, score rises'])
    assert len(m.rules) == 1 and m.rules[0]['n'] == 2, m.rules                 # reworded, still the same rule; the other one was dropped
    assert 'confirmed x2' in m.rules_text() and 'guess' not in m.rules_text()
    m.update_rules(None)
    assert len(m.rules) == 1, 'a reply without rules changes nothing'


def test_the_block_leaves_out_what_the_strategy_says_and_the_coach_is_told_to_fix_clashes():
    m = I.Memory()
    m.update_rules(['when the Core moves with a right click: the energy falls, so it costs more than it gains', 'when a block next to the tunnel is clicked: it is dug and energy rises'])
    t = m.rules_text('Left-click a block next to the tunnel to dig it and gain energy. Right-click green areas to move the Core.')
    assert 'dug and energy rises' not in t, 'the strategy already says it'
    assert 'energy falls' in t and 'trust it' in t and 'guess' in t
    assert 'rewrite that strategy rule' not in t
    assert 'rewrite that strategy rule' in m.rules_text('', coach=True)
    assert I.Memory().rules_text('x') == '' and I.Memory().notes_text() == ''


def test_notes_block():
    m = I.Memory()
    m.update_notes(['cat at upper left, flipped back', 'key at upper right'])
    t = m.notes_text()
    assert t.startswith('What you have seen on this board') and '  - cat at upper left' in t
    m.update_notes(None)
    assert len(m.notes) == 2


def test_helper_jobs_run_one_per_name_and_a_stale_or_failing_one_is_dropped():
    from lv import judge
    got, gate = [], threading.Event()
    assert judge.submit_job('t1', lambda: (gate.wait(5), 'RULE: a b c')[1], got.append)
    assert not judge.submit_job('t1', lambda: 'RULE: x', got.append), 'one t1 job at a time'
    gate.set(); judge.wait()
    assert got == ['RULE: a b c']
    def boom():
        raise TimeoutError('slow')
    assert judge.submit_job('t1', boom, got.append); judge.wait()
    assert got == ['RULE: a b c'], 'a failing call is dropped'
    blocker = threading.Event()
    judge.submit_job('hold', lambda: blocker.wait(5), lambda r: None)
    assert judge.submit_job('late', lambda: 'RULE: z y x', got.append, max_age=0.05)
    __import__('time').sleep(0.2); blocker.set(); judge.wait()
    assert got == ['RULE: a b c'], 'a job that waited too long is dropped'


def test_both_are_off_by_default():
    for k in ('GGA_INSIGHTS', 'GGA_SCRATCHPAD'):
        os.environ.pop(k, None)
    assert not I.on_rules() and not I.on_notes()


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("ok  ", n)
