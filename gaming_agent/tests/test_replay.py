"""Offline tests for the prompt replay (replay/): prompt swap, grammars, judging, summary, and a whole run against a fake server.
Run from gaming_agent/:  python tests/test_replay.py"""
import json, os, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: F401
from replay import cases as C, run as R, score as S, variants as V

SYSTEM = ('You are a player.\nCommands:\n  click X Y               left click\n  move X Y [MS]           move the pointer there (hover / aim), then wait MS\n'
          '  hold KEYS [MS]          hold keys\nKeys this game uses: ArrowLeft ArrowRight Space. KEY stands for one of them; use only these.\n'
          'Reply with exactly two lines. SEE: old words. ACT: ONE line of commands.')


def test_swap_instruction_replaces_only_the_last_paragraph_and_modernise_renames_move():
    out = V.swap_instruction(SYSTEM, 'NEW TEXT')
    assert out.endswith('NEW TEXT') and 'old words' not in out and out.startswith('You are a player.')
    assert 'hover X Y [MS]' in V.modernise(SYSTEM) and 'move X Y [MS]' not in V.modernise(SYSTEM)
    try:
        V.swap_instruction('no paragraph here', 'x')
        raise AssertionError('should raise')
    except ValueError:
        pass


def test_game_shape_reads_the_keys_and_every_variant_has_a_grammar_that_fits_its_form():
    shape = V.game_shape(SYSTEM)
    assert shape == dict(keys=['ArrowLeft', 'ArrowRight', 'Space'], mouse=True, turn=False)
    for v in V.VARIANTS:
        g = V.grammar_for(v, shape)
        assert 'ArrowLeft' in g and 'ArrowUp' not in g.split('key ::=')[1].split('\n')[0], v.name       # restricted like in the run
        assert ('OPTIONS: ' in g) == (v.name == 'options'), v.name
        assert ('step ::= reason' in g) == (v.kind == 'why'), v.name
        assert g.count('root ::=') == 1, v.name
    assert V.BY_NAME['why'].lead == 'ACT: ' and V.BY_NAME['base'].lead == 'SEE: '


def test_judge_hit_dead_valid_and_see_length():
    exp = dict(hit=[[200, 490, 300, 540]], avoid=[[450, 450, 550, 550]], avoid_keys=['Escape'])
    good = S.judge('SEE: the block at the left\nACT: click 250 515', exp)
    assert good['valid'] and good['hit'] is True and good['dead'] is False and good['kind'] == 'click' and good['see_chars'] == len('the block at the left')
    bad = S.judge('ACT: click 500 500', exp)
    assert bad['hit'] is False and bad['dead'] is True
    key = S.judge('ACT: hold Escape 300', exp)
    assert key['dead'] is True and key['kind'] == 'hold'
    assert S.judge('ACT: wait 400; click 250 515', exp)['hit'] is True              # a leading wait does not decide
    assert S.judge('ACT: tap ArrowLeft', dict(keys=['ArrowLeft']))['hit'] is True
    assert S.judge('ACT: wait 300', dict(kinds=['wait']))['hit'] is True
    none = S.judge('I do not know', exp)
    assert none['valid'] is False and none['hit'] is False
    assert S.judge('ACT: click 1 1', {})['hit'] is None and S.judge('ACT: click 1 1', {})['dead'] is None     # no expectation, no verdict


def test_summarise_ranks_by_hit_then_fewer_dead():
    rows = [dict(variant='a', valid=True, hit=True, dead=False, see_chars=10, tokens=5, latency=1.0),
            dict(variant='a', valid=True, hit=False, dead=True, see_chars=20, tokens=7, latency=2.0),
            dict(variant='b', valid=True, hit=True, dead=False, see_chars=0, tokens=3, latency=0.5),
            dict(variant='b', valid=True, hit=True, dead=True, see_chars=0, tokens=3, latency=0.5),
            dict(variant='c', valid=False, hit=None, dead=None, see_chars=0, tokens=0, latency=0)]
    s = S.summarise(rows)
    assert [x['variant'] for x in s] == ['b', 'a', 'c'] and s[1]['hit'] == 0.5 and s[1]['see_chars'] == 15 and s[2]['n_hit'] == 0
    assert '| b |' in R.table(rows, 't')


def test_dead_inputs_mined_from_the_log_result():
    boxes, keys = C.dead_inputs('click 500 388; wait 300; click 500 388', 'no visible change')
    assert boxes == [[440, 328, 560, 448]] * 2 and keys == []
    assert C.dead_inputs('hold ArrowLeft 300', 'a tiny change (only 95 pixels, near (211,268))') == ([], ['ArrowLeft'])
    assert C.dead_inputs('click 500 388', '0.7% of the screen changed, mostly around (745,563)') == ([], [])


def test_whole_run_against_a_fake_server_writes_results_resumes_and_reports():
    if not (C.BUNDLE / 'cases.json').exists():
        return
    from lv import backend as B
    asked = []

    def fake(path, body=None, timeout=60):
        if path == '/props':
            return dict(media_marker='<m>', chat_template='')
        asked.append(body)
        return dict(content='click 250 515' if 'OPTIONS' not in body['grammar'] else 'x | OPTIONS: a | PICK: b\nACT: wait 300', tokens_predicted=7)
    old = B.server_json, B.VisualBackend.start
    B.server_json = fake
    B.VisualBackend.start = lambda self, timeout_s=600: setattr(self, 'marker', '<m>')
    try:
        with tempfile.TemporaryDirectory() as d:
            R.main(C.BUNDLE, variants=['base', 'options', 'why'], limit=2, out=d)
            rows = [json.loads(l) for l in open(os.path.join(d, 'results.jsonl'), encoding='utf-8')]
            assert len(rows) == 2 + 2 * 3 and {r['variant'] for r in rows} == {'logged', 'base', 'options', 'why'}
            n = len(asked)
            assert all(b['grammar'] and b['prompt']['multimodal_data'] for b in asked)
            assert any('Reply with exactly two lines. Line 1 has three parts' in b['prompt']['prompt_string'] for b in asked)       # the options paragraph was swapped in
            R.main(C.BUNDLE, variants=['base', 'options', 'why'], limit=2, out=d)
            assert len(asked) == n                                                                                            # resumable: nothing asked twice
            assert os.path.exists(os.path.join(d, 'summary.md'))
    finally:
        B.server_json, B.VisualBackend.start = old


if __name__ == '__main__':
    bad = 0
    for name, fn in list(globals().items()):
        if name.startswith('test_') and callable(fn):
            try:
                fn()
                print('ok  ', name)
            except Exception as e:
                bad += 1
                print('FAIL', name, type(e).__name__, e)
    sys.exit(1 if bad else 0)
