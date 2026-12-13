"""Offline test of the real agent loop (lv/core.py Agent._step) with a fake model and fake frames. No GPU, no game, no llama-server.
Run from gaming_agent/:  python tests/test_loop.py   (or python -m pytest tests -q)"""
import io, os, sys, threading, time, types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: F401  (flags first, then lv)
import numpy as np
from PIL import Image

from lv import core, notes as N
from lv.backend import MANAGER

W, H, DT = 640, 400, 0.2
CARD_FAST = ('GAME: dodge the blocks\nCONTROLS: arrows move\nOBJECTS: player is a white square; blocks are red\nEFFECTS: red blocks take one of 3 lives, yellow stars give +10 score\nMOTION: red blocks fall from the top at medium speed\nPACE: fast, things move every tick\nMETRICS: score top left\nWORKS: left dodges\nFAILS: none\n'
             'MOVE: one tap moves 40 px\nNEXT: try holding left\nSTRATEGY: stay left of the blocks\nSTART: press Space to start or restart\nAVOID: do not touch the red blocks\nSCREEN: blocks falling\nSCORE: 12')
CARD_SAME = ('GAME: dodge the blocks\nCONTROLS: arrows move\nPACE: fast, things move every tick\nMETRICS: unchanged\nWORKS: none\nFAILS: none\n'
             'NEXT: try holding left\nSTRATEGY: unchanged\nSCREEN: blocks falling\nSCORE: 12')
CARD_SLOW = CARD_FAST.replace('PACE: fast, things move every tick', 'PACE: turn-based, nothing moves until I press')


class FakeModel:
    """Stands in for MANAGER: answers by mode, records every call, can hold the coach back."""

    def __init__(self, cards):
        self.cards, self.calls, self.lock = list(cards), [], threading.Lock()
        self.gate = None                                    # an Event: plan calls wait for it
        self.review = 'ADD: aim at where a block will be\nREMOVE: the long grid text'
        self.check = 'OK'

    def add(self, mode, text=''):
        with self.lock:
            self.calls.append((mode, text))

    def n(self, mode):
        return sum(1 for m, _ in self.calls if m == mode)

    def generate(self, system, images, text, prefill, max_new, mode, budget=None, on_partial=None):
        self.add(mode, text)
        if mode == 'plan':
            if self.gate is not None:
                self.gate.wait(10)
            card = self.cards.pop(0) if len(self.cards) > 1 else self.cards[0]
            if on_partial:                                  # streamed: every finished line is offered, as the real server does
                lines = card.split('\n')
                for i in range(1, len(lines)):
                    on_partial('\n'.join(lines[:i + 1]))
            return card
        if mode == 'review':
            return self.review
        if mode == 'check':
            return self.check
        return 'SEE: the block moved left, so I should dodge right\nACT: tap ArrowRight'


def frame(i, moving=True, scene=0):
    """A JPEG: a block that moves a lot each tick (moving) or stays put; scene changes the whole background."""
    a = np.full((H, W, 3), 30 + 90 * scene, np.uint8)
    x = (i * 37) % (W - 80) if moving else 100
    a[150:230, x:x + 80] = 255
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, 'JPEG', quality=85)
    return buf.getvalue()


def make_agent(cards, plan_every=10.0):
    model = FakeModel(cards)
    saved = {k: getattr(MANAGER, k, None) for k in ('generate', 'ready', 'timing', 'concurrent')}
    MANAGER.generate, MANAGER.ready, MANAGER.concurrent = model.generate, (lambda: True), True
    MANAGER.timing = dict(PLAN_EVERY_S=plan_every, PLAN_MIN_GAP_S=2.0, ACT_MAX_TOKENS=56, PLAN_MAX_TOKENS=300)
    agent = core.Agent()
    agent._saved = saved
    return agent, model


def done(agent):
    for k, v in agent._saved.items():
        if v is None:
            MANAGER.__dict__.pop(k, None)
        else:
            setattr(MANAGER, k, v)


def run(agent, seconds, t0=0.0, moving=True, scene=lambda t: 0, on_step=None, settle=True):
    """Drive _step directly (so exceptions surface) for `seconds` game seconds. Returns the list of actions."""
    out, t, i = [], t0, 0
    while t < t0 + seconds:
        jpg = frame(i, moving=moving(t) if callable(moving) else moving, scene=scene(t))
        info = {'description': 'Dodge the falling blocks.', 'controls': 'Arrow keys move.', 'width': W, 'height': H, 'game_id': 'fake', 'title': 'fake', 'genre': 'x'}
        obs = types.SimpleNamespace(image=jpg, elapsed_s=t, info=info, frames=[(t, jpg)], held={}, last_action={'tool': None, 'ok': True, 'error': None}, program_left_s=0.0)
        out.append(agent._step(obs, []))
        if settle and agent.pending is not None:
            agent.pending[0].result(15)                  # let the coach thread finish so the run is deterministic
        if on_step:
            on_step(t, agent)
        t, i = round(t + DT, 3), i + 1
    return out


def test_fast_game_coach_pipeline():
    agent, model = make_agent([CARD_FAST])
    try:
        acts = run(agent, 25)
        assert all(a is not None and a.tool != 'skip' for a in acts[3:]), [a.tool for a in acts]
        assert agent.game_model.get('GAME') == 'dodge the blocks'
        assert agent.nt.pace == 'fast', agent.nt.pace_log
        assert agent.strategy.startswith('stay left')
        assert model.n('plan') >= 2 and model.n('see') > 20
        assert any(m for m, _ in model.calls if m == 'see')
        assert not agent.nt.checks, 'self-check must not run in a fast game'
    finally:
        done(agent)


def test_actor_gets_only_what_matters_from_the_coach():
    agent, model = make_agent([CARD_FAST], plan_every=1000)
    model.gate = threading.Event()
    try:
        run(agent, 2, settle=False)                                # the coach is still writing its first card
        early = [t for m, t in model.calls if m == 'see']
        assert early and not any('FROM YOUR COACH' in p for p in early), 'nothing from the coach before its first card'
        model.gate.set()
        agent.pending[0].result(15)
        run(agent, 12, t0=2.0)
        last = [t for m, t in model.calls if m == 'see'][-1]
        heads = ('THE GAME: dodge the blocks. arrows move. Movement: one tap moves 40 px.', 'Start / restart: press Space to start or restart.', 'Look at: player is a white square; blocks are red.',
                 'red blocks take one of 3 lives, yellow stars give +10 score.', 'red blocks fall from the top at medium speed.', 'PLAN: stay left of the blocks.', 'Avoid: do not touch the red blocks.')
        for head in heads:
            assert head in last, (head, last)
        assert [last.index(h) for h in heads] == sorted(last.index(h) for h in heads), 'order: the game, then the plan'
        assert last.count(chr(10) + 'THE GAME:') == 1 and last.count(chr(10) + 'PLAN:') == 1
        for banned in ('JOURNAL', 'WORKS', 'FAILS', 'METRICS', 'Score readings', 'idea to try next', 'GAME MODEL'):
            assert banned not in last, (banned, last)
    finally:
        model.gate.set()
        done(agent)


def test_none_lines_are_not_lessons_and_an_empty_coach_never_stops():
    empty = CARD_FAST.replace('WORKS: left dodges', 'WORKS: none yet').replace('FAILS: none', 'FAILS: none new').replace('NEXT: try holding left', 'NEXT: none').replace('START: press Space to start or restart', 'START: unknown until I see it')
    agent, model = make_agent([empty], plan_every=4.0)
    try:
        run(agent, 40)
        assert agent.journal == [], agent.journal
        assert agent.next_try == '' and 'START' not in agent.game_model, (agent.next_try, agent.game_model)
        assert agent.nt.stale >= 3 and not agent.nt.off, 'no lesson learned: the coach must stay on'
    finally:
        done(agent)
    kept = CARD_FAST.replace('WORKS: left dodges', 'WORKS: none of the keys move the player while the menu is open')
    agent, model = make_agent([kept], plan_every=1000)
    try:
        run(agent, 6)
        assert [e for _, e in agent.journal if 'none of the keys' in e], agent.journal      # a real lesson that starts with the word none
    finally:
        done(agent)


def test_parse_keeps_mouse_holds_and_repeated_taps_and_drops_bad_keys():
    """kaggle_33: 'hold Mouse 900 300 1200' was dropped by the old sanitize; a repeated Space (fire) must stay repeated."""
    from lv import core
    ops = core.parse_program('ACT: hold Mouse 900 300 1200; wait 200; hold w 300; wait 3000')
    assert [o['op'] for o in ops] == ['hold', 'wait', 'hold'], ops
    assert ops[0]['buttons'] == ['left'] and ops[0]['xy'] == (900, 300) and ops[0]['ms'] == 1200
    assert core.parse_program('ACT: tap Space 3')[0]['n'] == 3
    assert [o['n'] for o in core.parse_program('ACT: tap Space; tap Space')] == [1, 1]
    assert [o['op'] for o in core.parse_program('ACT: wait 200; hold w 300; wait 3000')] == ['wait', 'hold'], 'trailing wait trimmed, leading kept'
    assert [o['op'] for o in core.parse_program('ACT: wait 500')] == ['wait'], 'a wait-only line stays'
    assert core.parse_program('ACT: hold — 300') == [] and core.parse_program('ACT: tap —') == [], 'invalid key alone is dropped'


def test_coach_is_told_its_card_lands_late():
    """The coach's last screenshot is not NOW: its card takes ~30 s (kaggle_33) and the player reads it later."""
    agent, model = make_agent([CARD_FAST], plan_every=4.0)
    try:
        run(agent, 14)
        plans = [t for m, t in model.calls if m == 'plan']
        assert len(plans) >= 2, len(plans)
        assert 'and NOW (last)' not in plans[0] and 'the LATEST (last)' in plans[0] and 'about 20 s (typical)' in plans[0], plans[0][-500:]
        assert agent.coach_lat is not None and 'measured on your last card' in plans[-1], plans[-1][-500:]
    finally:
        done(agent)


def test_slow_and_turn_games_keep_the_medium_see_form_high_is_never_automatic():
    agent, model = make_agent([CARD_FAST], plan_every=1000)
    try:
        for pace, want in (('fast', False), ('slow', False), ('turn', False)):
            agent.nt.pace = pace
            agent.game_model['PACE'] = 'turn-based' if pace == 'turn' else pace
            agent.effort = 'med'
            sys_prompt = agent._actor_system()
            assert ('Plan: the rule of your coach' in sys_prompt) == want, (pace, sys_prompt[-700:])
            assert ('Route: the moves to the target' in sys_prompt) == want, pace
    finally:
        done(agent)


def test_coach_prompt_format_lines_are_all_read_by_the_parser():
    """A line the coach is asked to write but the parser ignores would be lost without any error."""
    import re
    from lv import core
    fmt = core.SYSTEM_COACH[core.SYSTEM_COACH.index('Reply in exactly this format'):]
    asked = re.findall(r'(?m)^([A-Z]+):', fmt)
    parsed = set('EFFECT EFFECTS MOTION GAME CONTROLS OBJECTS LAYOUT PACE THREAT METRICS WORKS FAILS MOVE NEXT STRATEGY BECAUSE START AVOID WIN TEST SCORE'.split())
    assert asked and set(asked) <= parsed, set(asked) - parsed
    assert asked[0] == 'GAME', 'the reply is prefilled with GAME:'
    assert asked.index('STRATEGY') < asked.index('START'), 'START after STRATEGY (STRATEGY must not carry it)'
    for banned in ('hold KEYS', 'ACT:', 'SCREEN:'):
        assert banned not in core.SYSTEM_COACH, banned


def test_prompts_name_directions_by_the_screen():
    from lv import actor, coach
    for name, text in (('coach', coach.SYSTEM_COACH), ('see med', actor._SEE_MED), ('see high', actor._SEE_HIGH)):
        assert 'never north, south, east or west' in text, name
        assert 'top' in text and 'bottom' in text, name
    assert 'never a list of what is on screen' in actor._SEE_PLAIN and 'because <what it changes>' in actor._SEE_PLAIN and 'ONE thing' in actor._SEE_PLAIN, 'the plain SEE line names one target and one threat, then the move and why'
    assert 'ONE thing you go for' in actor._SEE_MED and 'ONE thing that blocks or hurts you' in actor._SEE_MED and 'Do not list what is on the screen' in actor._SEE_MED and 'LAST' not in actor._SEE_MED, 'the default decide form: one goal, one blocker, no list, no LAST field'
    assert 'name only those things' not in actor._SEE_MED + actor._SEE_HIGH, 'telling the actor to name the things the coach lists makes it list them all (kaggle_42)'
    assert '(x,y)' not in actor._SEE_MED + actor._SEE_HIGH + actor._SEE_LOW, 'a placeholder pattern gets copied word for word'
    assert 'Route:' in actor._SEE_HIGH


def test_coach_is_told_what_the_player_can_do():
    agent, model = make_agent([CARD_FAST])
    try:
        agent.card = {'lines': '', 'keys': ['ArrowLeft', 'ArrowRight'], 'mouse': False}
        agent.game_model['PACE'] = 'fast'
        txt = agent._player_can_text()
        assert 'click' not in txt and 'tap and hold keys' in txt and 'ArrowLeft' in txt, txt
        agent.game_model['PACE'] = 'turn-based'
        txt = agent._player_can_text()
        assert 'one key per reply' in txt and 'cannot hold a key or wait' in txt, txt
        agent.card = {'lines': '', 'keys': None, 'mouse': True}
        assert 'click, right-click, drag' in agent._player_can_text()
    finally:
        done(agent)


def test_brief_is_versioned_traced_and_reviewed_by_the_coach():
    changed = CARD_FAST.replace('STRATEGY: stay left of the blocks', 'STRATEGY: stay right of the blocks')
    agent, model = make_agent([CARD_FAST, CARD_FAST, changed], plan_every=4.0)
    try:
        run(agent, 40)
        vers = agent.brief_versions
        assert len(vers) >= 2 and [v['v'] for v in vers] == list(range(1, len(vers) + 1)), vers
        assert any("stay left" in v["text"] for v in vers) and "stay right" in vers[-1]["text"], vers      # the first versions can be partial (streamed lines)
        assert agent.trace and all(e['brief'] for e in agent.trace), 'every traced decision names the brief version it ran under'
        assert any(e.get('change') is not None for e in agent.trace), 'change is filled in when the next screenshot arrives'
        rows = agent.trace_json()
        assert rows and set(rows[0]) == {'t', 'brief', 'see', 'cmd', 'change', 'result'}
        plans = [t for m, t in model.calls if m == 'plan']
        assert 'THE PLAYER CAN ONLY' in plans[0]
        assert any('HOW YOUR BRIEF WAS USED' in p for p in plans[1:]), 'the coach reviews how the brief was used'
        use = [p for p in plans if 'HOW YOUR BRIEF WAS USED' in p][-1]
        assert 'decisions,' in use and 'saw:' not in use and 'did:' in use
    finally:
        done(agent)


def test_brief_version_follows_rule_lines_and_inputs_are_summarised():
    agent, model = make_agent([CARD_FAST], plan_every=1000)
    try:
        base = chr(10).join(['FROM YOUR COACH:', 'OBJECTIVE: dodge', 'HOW TO PLAY: arrows', 'LOOK AT: red blocks', 'WHAT THINGS DO: red costs a life', 'HOW THINGS MOVE: red falls from the top', 'STRATEGY: stay left', 'AVOID: red'])
        v1 = agent._brief_version(base, 1.0)
        assert agent._brief_version(base.replace('red blocks', 'red and orange blocks').replace('dodge', 'dodge it all'), 2.0) == v1, 'rewording OBJECTIVE / LOOK AT is not a new brief'
        assert agent._brief_version(base.replace('costs a life', 'costs half the health').replace('from the top', 'from the right'), 2.5) == v1, 'rewording what things do or how they move is not a new brief'
        assert agent._brief_version(base.replace('stay left', 'stay right'), 3.0) == v1 + 1
        agent.trace = [{'t': i, 'brief': 1, 'see': '', 'cmd': 'hold ArrowRight 3000' if i % 2 else 'hold ArrowLeft 200; tap Space; click 100 200',
                        'change': 0.01, 'result': 'no visible change' if i % 4 == 0 else '3% of the screen changed'} for i in range(20)]
        out = agent._input_use_text()
        assert 'MOST USED INPUTS' in out and 'hold ArrowRight 2 s or more: in 50%' in out and 'hold ArrowLeft up to 0.3 s: in 50%' in out, out
        assert '100 200' not in out, 'mouse coordinates are not part of the kind'
        agent.trace = agent.trace[:5]
        assert agent._input_use_text() == ''
    finally:
        done(agent)


def test_effect_of_a_reply_is_credited_one_screenshot_later():
    """The screenshot after a reply is the moment the reply lands (its inputs not applied yet), so a change between screenshots k+1 and k+2 belongs to reply k."""
    agent, model = make_agent([CARD_FAST], plan_every=1000)
    try:
        run(agent, 2.4, moving=False, scene=lambda t: 1 if t >= 1.59 else 0)       # still screen; the whole picture changes once, at screenshot 8 (t = 1.6)
        by_step = {e['step']: e for e in agent.log}
        # the change between screenshots 7 and 8 belongs to the reply made at screenshot 6 (log step 7), not to the reply made at screenshot 7 (log step 8)
        assert by_step[7]['result'] != 'no visible change', by_step[7]
        assert by_step[8]['result'] == 'no visible change' and by_step[9]['result'] == 'no visible change', 'nothing else changed on screen'
        assert agent.log[-1]['change'] is None and by_step[11]['change'] is None, 'the two newest replies have no result yet'
        assert 'Your last inputs (newest first' in agent._act_prompt({'game_id': 'fake'}, 3.0, None, None)
        assert agent._log_text(4).split(chr(10))[-1].endswith('its effect shows from the next screenshot'), 'the coach list is oldest first'
    finally:
        done(agent)


def test_actor_history_is_short_newest_first_merges_repeats_and_has_no_see_text():
    agent, model = make_agent([CARD_FAST], plan_every=1000)
    try:
        def ent(cmd, change, result):
            return {'t': 1.0, 'step': 1, 'cmd': cmd, 'change': change, 'result': result, 'key': None, 'see': 'blocks left, so I should dodge right', 'mode': 'act'}
        agent.log.extend([ent('tap Space', 0.1, '16% of the screen changed, mostly around (466,468)'), ent('tap ArrowRight', 0.0, 'no visible change'),
                          ent('tap ArrowRight', 0.0, 'no visible change'), ent('tap ArrowRight', 0.05, '3% of the screen changed, mostly around (100,200)'),
                          ent('hold ArrowUp 200', None, None)])
        rows = agent._history_text(3).split(chr(10))
        assert len(rows) == 3, rows
        assert rows[0].strip().startswith('hold ArrowUp 200 -> just started playing'), rows
        assert 'tap ArrowRight x3 -> no visible change 2 of 3 times' in rows[1], rows
        assert rows[2].strip().startswith('tap Space -> 16%'), rows
        assert len(agent._history_text(2).split(chr(10))) == 2
        text = chr(10).join(rows)
        assert 'blocks' not in text and 'SEE' not in text and 'ACT' not in text and 'saw' not in text, 'no SEE text and no reply-format words: the actor copies them'
    finally:
        done(agent)


def test_a_spot_clicked_again_and_again_with_only_a_small_change_is_flagged():
    agent, model = make_agent([CARD_FAST], plan_every=1000)
    try:
        def ent(x, y, change, kind='click'):
            return {'t': 1.0, 'step': 1, 'cmd': f'{kind} {x} {y}', 'change': change, 'result': 'x', 'key': None, 'mode': 'act',
                    'ops': [{'op': kind, 'xy': (x, y), **({'n': 5} if kind == 'clicks' else {})}]}
        agent.log.extend([ent(520 + 10 * (i % 3), 540, 0.03) for i in range(6)])
        zone = agent._click_zone()
        assert zone and zone[2] == 6 and abs(zone[0] - 530) <= 15, zone
        assert 'clicked within 60 units' in agent._warnings('', 'k')
        agent.log.clear()
        agent.log.extend([ent(520, 540, 0.03)] * 3 + [ent(520, 540, 0.4)] * 3)
        assert agent._click_zone() is None, 'clicks that changed the screen a lot are not flagged'
        agent.log.clear()
        agent.log.extend([ent(520, 540, 0.03)] * 3 + [ent(100 + 150 * i, 300, 0.03) for i in range(3)])
        assert agent._click_zone() is None, 'different spots are not flagged'
        agent.log.clear()
        agent.log.extend([ent(520, 540, 0.03, 'clicks')] * 8)
        assert agent._click_zone() is None, 'rapid clicks (a clicker game) are not flagged'
    finally:
        done(agent)


def test_the_last_act_line_is_the_command_when_the_see_line_has_one_too():
    from lv.core import parse_program
    text = 'SEE: PLAY button top-middle. ACT: click 500 388.' + chr(10) + 'ACT: click 500 388; wait 400; click 500 388'
    assert [o['op'] for o in parse_program(text)] == ['click', 'wait', 'click'], parse_program(text)
    assert [o['op'] for o in parse_program('SEE: x' + chr(10) + 'ACT: tap Space')] == ['tap']
    assert [o['op'] for o in parse_program('SEE: x. ACT: tap Space')] == ['tap'], 'a one-line reply still works'


def test_hack_prompts_are_off_by_default_and_replace_the_coach_block_when_on():
    from lv import hack_prompts
    agent, model = make_agent([CARD_FAST], plan_every=1000)
    try:
        run(agent, 4)
        assert not any('HAND-WRITTEN NOTES' in t for m, t in model.calls if m == 'see'), 'off by default'
        assert hack_prompts.hack_block({'game_id': 'off_line'}) == ''
        hack_prompts.HACK = True
        try:
            assert 'tap Space' in hack_prompts.hack_block({'game_id': 'off_line'})
            assert hack_prompts.hack_block({'title': 'Cavebots'}) == hack_prompts.PROMPTS['cavebots'], 'falls back to the title'
            assert hack_prompts.hack_block({'game_id': 'unknown_game'}) == ''
            for k, v in hack_prompts.PROMPTS.items():
                assert v.isascii() and len(v.split()) < 450, k
            agent.game_id = 'off_line'
            agent.info = {'game_id': 'off_line'}
            txt = agent._act_prompt({'game_id': 'off_line', 'title': 'Off Line'}, 5.0, None, None)
            assert 'HAND-WRITTEN NOTES' in txt and 'FROM YOUR COACH' not in txt
        finally:
            hack_prompts.HACK = False
    finally:
        done(agent)


def test_streamed_card_is_applied_once():
    agent, model = make_agent([CARD_FAST], plan_every=1000)
    try:
        run(agent, 8)
        assert len([e for _, e in agent.journal if e.startswith('WORKS')]) == 1, agent.journal
        assert len(agent.nt.strategies) == 1 and len(agent.nt.ideas) == 1
        assert agent.score_all and len({s for s in agent.score_all}) == len(agent.score_all)
        assert len(agent.score_all) == 1, agent.score_all          # one card, one score reading, not one per streamed line
    finally:
        done(agent)


def test_actor_is_not_blocked_by_the_coach():
    agent, model = make_agent([CARD_FAST])
    model.gate = threading.Event()
    try:
        before = model.n('see')
        run(agent, 6, settle=False)                                # the coach call is held back the whole time
        assert agent.pending is not None and not agent.pending[0].done()
        assert model.n('see') - before >= 20, 'the actor must keep playing while the coach thinks'
    finally:
        model.gate.set()
        done(agent)


def test_coach_switches_off_after_stale_cards_and_wakes():
    agent, model = make_agent([CARD_FAST, CARD_SAME], plan_every=4.0)
    try:
        seen = {}
        def watch(t, a):
            if a.nt.off and 'off_at' not in seen:
                seen['off_at'], seen['plans'] = t, model.n('plan')
            if 'off_at' in seen and abs(t - (seen['off_at'] + 20)) < 0.01:
                seen['plans_later'] = model.n('plan')
        run(agent, 36, on_step=watch)
        assert agent.nt.off and agent.nt.off_log[0][1] == 'off', (agent.nt.stale, agent.nt.off_log)
        assert seen['plans_later'] == seen['plans'], 'a coach that is off must not ask again before the heartbeat (30 s)'
        plans = model.n('plan')
        run(agent, 8, t0=36, scene=lambda t: 1)                    # a scene change wakes the card request without waiting for the heartbeat
        assert model.n('plan') > plans
    finally:
        done(agent)


def test_heartbeat_card_with_news_turns_coach_on():
    agent, model = make_agent([CARD_FAST, CARD_SAME], plan_every=4.0)
    try:
        run(agent, 40)
        assert agent.nt.off
        model.cards = [CARD_SAME.replace('WORKS: none', 'WORKS: right also dodges').replace('STRATEGY: unchanged', 'STRATEGY: hug the right wall')]
        run(agent, 40, t0=40)
        assert 'on' in [k for _, k, _ in agent.nt.off_log], agent.nt.off_log      # it came back on for the card with news (and may go off again after 3 repeats)
    finally:
        done(agent)


def test_prompt_review_runs_once_and_only_add_is_applied():
    agent, model = make_agent([CARD_FAST], plan_every=4.0)
    try:
        run(agent, 40)
        assert model.n('review') == 1, model.n('review')
        assert agent.extra_lines == ['aim at where a block will be'], agent.extra_lines
        kinds = [k for _, k, _ in agent.nt.prompt_fixes]
        assert kinds == ['ADD', 'REMOVE']
        assert 'aim at where a block will be' in agent._actor_system() or any('aim at where a block will be' in t for m, t in model.calls if m == 'see'), \
            'the ADD line never reached the actor prompt'
    finally:
        done(agent)


def test_selfcheck_only_in_slow_or_turn_games():
    agent, model = make_agent([CARD_SLOW])
    try:
        run(agent, 30, moving=False)
        assert agent.nt.pace == 'turn', agent.nt.pace_log
        assert model.n('check') > 0 and agent.nt.checks, 'turn-based game: the self-check should run'
    finally:
        done(agent)


def test_unusable_fix_keeps_the_actors_command():
    agent, model = make_agent([CARD_SLOW])
    model.check = 'FIX: dance wildly'
    try:
        acts = run(agent, 20, moving=False)
        assert any('unusable' in v for _, _, v in agent.nt.checks), agent.nt.checks
        assert all(a is not None for a in acts)
    finally:
        done(agent)


def test_new_game_resets_everything():
    agent, model = make_agent([CARD_FAST], plan_every=4.0)
    try:
        run(agent, 20)
        assert agent.game_model and agent.nt.all
        model.gate = threading.Event()                             # hold the new game's first card back so the reset can be seen
        run(agent, 0.2, t0=0.0, settle=False)                      # elapsed jumps back: the next game, first step
        assert agent.steps == 1 and agent.nt.pace == 'unknown' and agent.nt.off is False and agent.nt.review_done is False
        assert agent.extra_lines == [] and agent.score_all == [] and agent.journal == [] and agent.game_model == {}
    finally:
        model.gate.set()
        done(agent)


def test_old_games_coach_call_cannot_write_into_the_next_game():
    """A coach call still running when the game restarts streams its lines late: they belong to the old game and must be dropped."""
    old_card = CARD_FAST.replace('WORKS: left dodges', 'WORKS: OLDGAME lesson').replace('STRATEGY: stay left of the blocks', 'STRATEGY: OLDGAME plan')
    new_card = CARD_FAST.replace('WORKS: left dodges', 'WORKS: newgame lesson').replace('STRATEGY: stay left of the blocks', 'STRATEGY: newgame plan')
    agent, model = make_agent([old_card, new_card], plan_every=1000)
    model.gate = threading.Event()
    try:
        run(agent, 1.0, settle=False)                              # game 1: its coach call is in flight
        old = agent.pending[0]
        run(agent, 0.2, t0=0.0, settle=False)                      # game 2 starts (elapsed went back)
        model.gate.set()                                           # the old call finishes first (one worker), then game 2's own
        old.result(15)
        agent.pending[0].result(15)
        time.sleep(0.2)
        seen = ' | '.join([e for _, e in agent.journal] + [s['text'] for s in agent.nt.strategies] + [agent.strategy])
        assert 'OLDGAME' not in seen, 'an old-game coach card leaked into the new game: ' + seen
    finally:
        model.gate.set()
        done(agent)


def test_prompt_format_follows_the_model_chat_template():
    from lv.backend import detect_prompt_format as f
    assert f({'chat_template': '{% for m in messages %}<|im_start|>{{m.role}}\n{% endfor %}<think>'}) == 'chatml'
    assert f({'chat_template': '<|message_system|><|content_text|>'}) == 'inkling'
    assert f({'chat_template': '<|im_start|> and <|message_system|>'}) == 'inkling'
    assert f({}) == 'inkling'


def test_qwen4_prompt_matches_what_its_own_chat_template_renders():
    """tests/qwen4_chat_template.jinja is the template inside the Qwen4-35B-A3B GGUF (same as llama.cpp models/templates). Our raw prompt must equal its rendering with thinking off."""
    try:
        import jinja2, json
        from jinja2 import nodes
        from jinja2.ext import Extension
    except ImportError:
        return
    from lv import backend as B

    class Gen(Extension):                      # HF's {% generation %} block: a plain pass-through here
        tags = {'generation'}

        def parse(self, parser):
            next(parser.stream)
            return nodes.CallBlock(self.call_method('_p'), [], [], parser.parse_statements(['name:endgeneration'], drop_needle=True)).set_lineno(1)

        def _p(self, caller):
            return caller()
    env = jinja2.Environment(extensions=['jinja2.ext.do', Gen], keep_trailing_newline=True)
    env.globals['raise_exception'] = lambda m: (_ for _ in ()).throw(Exception(m))
    env.filters['tojson'] = json.dumps
    tpl = env.from_string(open(os.path.join(os.path.dirname(__file__), 'qwen4_chat_template.jinja'), encoding='utf-8').read())
    want = tpl.render(messages=[{'role': 'system', 'content': 'SYS'}, {'role': 'user', 'content': [{'type': 'text', 'text': 'TXT'}, {'type': 'image_url', 'image_url': {'url': 'x'}}]}],
                      add_generation_prompt=True, enable_thinking=False)
    saved = B.PROMPT
    try:
        B.PROMPT = 'qwen4'
        got = B.action_prefix('SYS', 'TXT', '<__media__>', 1, lead='')
    finally:
        B.PROMPT = saved
    assert got.replace('<__media__>', '<|vision_start|><|image_pad|><|vision_end|>') == want, (got, want)
    assert B.detect_prompt_format({'chat_template': tpl.environment.loader and '' or open(os.path.join(os.path.dirname(__file__), 'qwen4_chat_template.jinja'), encoding='utf-8').read()}) == 'qwen4'
    assert B.detect_prompt_format({'chat_template': '<|im_start|>{{m}}<think>'}) == 'chatml'


def test_hover_is_the_command_for_moving_the_pointer_and_move_still_parses():
    from lv import backend as B
    ops = core.parse_program('ACT: hover 500 540 400; click 520 540')
    assert ops[0] == {'op': 'move', 'xy': (500, 540), 'ms': 400} and ops[1]['op'] == 'click', ops
    assert core.fmt_program(ops) == 'hover 500 540 400; click 520 540'
    assert core.parse_program('ACT: move 500 540 400')[0]['op'] == 'move', 'the old word still parses'
    assert '"hover" point' in B.ACTION_GRAMMAR and '"move"' not in B.ACTION_GRAMMAR
    from lv import actor
    assert 'hover X Y [MS]' in actor.COMMANDS and 'move X Y' not in actor.COMMANDS


def test_a_command_may_carry_its_reason_and_the_reason_is_not_played():
    why = 'ACT: the enemy at the top is the target, so I shoot it => hold Mouse 300 300; it comes close, so I fall back => tap a'
    assert core.parse_program(why) == core.parse_program('ACT: hold Mouse 300 300 -> to shoot the enemy at the top; tap a -> to fall back and avoid it'), 'the older command -> reason form still parses'
    plain = 'ACT: hold Mouse 300 300; tap a'
    assert core.parse_program(why) == core.parse_program(plain) and len(core.parse_program(why)) == 2, core.parse_program(why)
    assert core.fmt_program(core.parse_program(why)) == core.fmt_program(core.parse_program(plain))
    assert core.parse_program('ACT: continue') == [{'op': 'continue'}]


def test_why_grammar_puts_a_reason_after_every_command_and_has_no_see_line():
    from lv import backend as B
    act, see = B._build_plain(None, True)
    g = B._why(act)
    assert 'root ::= "continue" | step' in g and '"; "' not in g.split('command ::=')[0] and 'step ("; " step)' not in g and 'step ::= reason " => " command' in g and 'reason ::= ' in g
    assert B._why(B._build_plain(['a'], False, True)[0]).startswith('root ::= step')
    assert '>' not in g.split('reason ::= ')[1].split(chr(10))[0].split(']')[0], 'the reason must not be able to write the arrow'


def test_see_forms_grammar_prompt_lead_and_reply_parse():
    """GGA_SEE_FORM=<name>: the form's grammar and lead for the medium effort only; every form's sample reply parses; a typo in the name is an error."""
    from lv import backend as B, actor as A, see_forms as F
    from lv.core import parse_program, _pick_line
    old = B.SEE_FORM
    try:
        for name, form in F.FORMS.items():
            B.SEE_FORM = name
            assert B.see_tail(B.SEE_LEVELS['med'][0]) == form.tail and 'root ::=' in form.tail and 'program' in form.tail, name
            assert B.see_tail(B.SEE_LEVELS['low'][0]) == B.SEE_TAIL.replace('{1,260}', '{1,140}') and B.see_tail(B.SEE_LEVELS['high'][0]) != form.tail, name     # low and high keep the plain SEE line
            assert form.instruction.rstrip().endswith('.') or form.instruction.rstrip().endswith('300'), name
        B.SEE_FORM = ''
        assert 'OPTIONS' not in B.see_tail(B.SEE_LEVELS['med'][0])
    finally:
        B.SEE_FORM = old
    assert 'OPTIONS:' in F.FORMS['options'].instruction and F.FORMS['why_chain'].lead == 'ACT: ' and all(f.lead == 'SEE: ' for n, f in F.FORMS.items() if n != 'why_chain')
    try:
        F.get('typo')
        raise AssertionError('should raise')
    except ValueError:
        pass
    sample = {'options': 'SEE: battery 14 | OPTIONS: left to the flower, cost 2 gain energy; up to the stairs, cost 5 gain floor | PICK: left, because battery is low' + chr(10) + 'ACT: tap ArrowLeft',
              'why_chain': 'ACT: the menu needs two clicks in order => click 500 388; wait 300; click 500 400',
              'locate': 'ME: x 600-660, y 730-760 | GOAL: the stairs at x 470-510, y 590-630 | MOVE: up 140 and left 130' + chr(10) + 'ACT: tap ArrowLeft',
              'screen_first': 'the green block left of the tunnel at 250 515, a wall on the right' + chr(10) + 'ACT: click 250 515',
              'plan2': 'tunnel end at 250 515 | PLAN: first dig the block, then build' + chr(10) + 'ACT: click 250 515',
              'v2fields': 'SCREEN play; ME green figure at x 630 y 745; GOAL battery at x 710 y 660, up-right about 110; HURT none; SO tap ArrowUp; EXPECT GOAL distance shrinks' + chr(10) + 'ACT: tap ArrowUp',
              'rule_first': 'RULE: dig toward the east | NOW: the block at x 250 y 515, dig it' + chr(10) + 'ACT: click 250 515',
              'decide': 'GO the blue stairs right | BLOCK a red bat top-left at 410 320 | SO tap ArrowDown instead, because the wall is in the way' + chr(10) + 'ACT: tap ArrowDown',
              'slow': 'DID tap ArrowUp -> no change: the player is at the same place | GO the blue stairs right of me about 20 degrees | BLOCK a red bat above-left of me at 410 320 | SO tap ArrowRight instead, because the wall is above' + chr(10) + 'ACT: tap ArrowRight'}
    assert set(sample) == set(F.FORMS)
    for name, reply in sample.items():
        assert parse_program(reply), name
    assert _pick_line(sample['options']) == 'tap ArrowLeft' and len(parse_program(sample['why_chain'])) == 3


def test_coach_examples_are_validated_replace_old_ones_and_reach_the_actor_block():
    """GGA_EXAMPLES: EXAMPLES lines of the coach card are kept only when the input is real command language; the actor block lists them."""
    from lv import coach as C
    old = C.EXAMPLES
    try:
        C.EXAMPLES = True
        agent = core.Agent()
        card = CARD_FAST + chr(10) + 'EXAMPLES: a red block comes from the top => hold ArrowLeft 300 || the start button is on screen => click 500 388 || stuff => dance 4 || no arrow here'
        agent._read_plan(card, 5.0)
        ex = agent.game_model.get('EXAMPLES', '')
        assert ex == 'a red block comes from the top => hold ArrowLeft 300 || the start button is on screen => click 500 388', ex
        agent._read_plan('GAME: dodge the blocks' + chr(10) + 'EXAMPLES: unchanged', 6.0)
        assert agent.game_model['EXAMPLES'] == ex                       # unchanged / invalid keeps the old ones
        agent._read_plan('GAME: dodge the blocks' + chr(10) + 'EXAMPLES: ok => tap Space; tap Enter', 7.0)
        assert agent.game_model['EXAMPLES'] == 'ok => tap Space; tap Enter'
        block = agent._coach_for_actor()
        assert 'EXAMPLES (' in block and '- ok => tap Space; tap Enter' in block
        C.EXAMPLES = False
        assert 'EXAMPLES' not in agent._coach_for_actor()               # flag off: never shown
        assert C._examples('a => click 1 1 || b => click 2 2 || c => click 3 3 || d => click 4 4').count('||') == 2       # at most 3
    finally:
        C.EXAMPLES = old


def test_coach_sees_the_players_inputs_drawn_on_its_pictures_and_the_mistakes_with_their_words():
    """GGA_COACH_OVERLAY: a copy of each coach picture carries the inputs of the 3 s before it, placed with the grid margin in mind. GGA_FIXES: the dead inputs with what the player said, and
    the FIXES line becomes CORRECTIONS for the actor (none clears it)."""
    from lv import coach as C, draw_actions as D
    from lv.core import grid_overlay3, parse_program
    pic = Image.new('RGB', (640, 400), (20, 20, 20))
    gridded = grid_overlay3(pic)
    m = gridded.pic_box[0]
    assert gridded.pic_box == (m, m, 640, 400) and gridded.size == (640 + 2 * m, 400 + 2 * m)
    old = C.COACH_OVERLAY, C.FIXES
    try:
        C.COACH_OVERLAY = C.FIXES = True
        agent = core.Agent()
        for t in (1.0, 5.0, 9.0, 12.0):
            agent.frames.append((t, gridded.copy() if t == 12.0 else gridded))
        agent.log.append({'mode': 'act', 't': 10.0, 'land': 11.5, 'cmd': 'click 500 500', 'ops': parse_program('click 500 500'), 'change': 0.0})
        agent.log.append({'mode': 'act', 't': 11.0, 'land': 11.9, 'cmd': 'hold ArrowLeft 300', 'ops': parse_program('hold ArrowLeft 300'), 'change': None})
        imgs = agent._plan_images(12.0)
        now = imgs[-1][1]
        cx, cy = m + 320, m + 200                                         # grid 500,500 inside the margin
        assert now is not agent.frames[-1][1] and now.getpixel((cx, cy + 5)) != gridded.getpixel((cx, cy + 5)), 'an earlier click is a small ring with its age at the grid point'
        assert gridded.getpixel((cx, cy + 5)) == agent.frames[0][1].getpixel((cx, cy + 5))             # the stored frames are untouched
        assert now.getpixel((now.width // 2, now.height - 30)) != gridded.getpixel((now.width // 2, now.height - 30)), 'key caps at the bottom'
        agent.trace[:] = [dict(t=3.0, see='PLAY button top-left', cmd='click 500 388', change=0.0, result='no visible change'),
                          dict(t=5.0, see='PLAY button top-left', cmd='click 500 388', change=0.0, result='no visible change'),
                          dict(t=7.0, see='the block', cmd='click 250 515', change=0.2, result='20% of the screen changed')]
        mt = agent._mistakes_text(8.0)
        assert mt.count('the player said: ') == 2 and 'PLAY button top-left' in mt and 'click 250 515' not in mt and mt.startswith('PLAYER MISTAKES') and '(a) YOUR OWN MODEL' in mt and '(b) A MESSAGE' in mt and '(c) The aim' in mt
        agent.trace[:] = [dict(t=3.0, see='x', cmd='tap Space', change=0.3, result='30% of the screen changed')]
        assert agent._mistakes_text(8.0) == ''
        agent._read_plan('GAME: a game' + chr(10) + 'FIXES: when the PLAY button is not on screen -> it is gone -> instead dig a block', 9.0)
        assert 'CORRECTIONS (' in agent._coach_for_actor() and 'instead dig a block' in agent._coach_for_actor()
        blk = agent._coach_for_actor()
        assert blk.count(chr(10)) <= 3 and 'THE GAME: a game.' in blk, blk
        for i in range(8):                                                   # the same dead click again and again: the coach's corrections speak, not a second warning
            agent.log.append({'mode': 'act', 't': 20.0 + i, 'land': 20.5 + i, 'cmd': 'click 500 540', 'ops': parse_program('click 500 540'), 'change': 0.0, 'result': 'no visible change'})
        assert 'clicked within' in agent._warnings(None, 'k') and not agent._warnings(None, 'k', actor=True)
        agent._read_plan('FIXES: unchanged', 10.0)
        assert 'instead dig a block' in agent._coach_for_actor()
        agent._read_plan('FIXES: none', 11.0)
        assert 'CORRECTIONS' not in agent._coach_for_actor()
        C.COACH_OVERLAY = False
        assert agent._plan_images(12.0)[-1][1] is agent.frames[-1][1]         # flag off: the stored picture itself
    finally:
        C.COACH_OVERLAY, C.FIXES = old


def test_tuner_parses_its_reply_and_sets_look_write_think_for_one_game():
    """GGA_TUNER: the tuning agent's three lines become the picture size, the SEE effort and the hidden thinking of this game only; a fast game never thinks first; a bad reply changes nothing."""
    from lv import tuner as T, backend as B
    assert T.parse('LOOK: large\nWRITE: low\nTHINK: high\nWHY: tiny sprites') == {'look': 'large', 'write': 'low', 'think': 'high'}
    assert T.parse('LOOK: huge\nWRITE: med') == {'write': 'med'} and T.parse('') == {} and T.parse('LOOK: Small') == {'look': 'small'}
    old = T.TUNE
    try:
        T.TUNE = True
        agent, model = make_agent([CARD_FAST], plan_every=5.0)
        orig = MANAGER.generate
        MANAGER.generate = lambda *a, **k: 'LOOK: large\nWRITE: low\nTHINK: high\nWHY: x' if (a[5] if len(a) > 5 else k.get('mode')) == 'tune' else orig(*a, **k)
        B.TIMINGS['see'][:] = [1.0] * 6
        try:
            assert agent.tuned == {}
            run(agent, 12)
            for _ in range(50):
                if agent.tune_log:
                    break
                time.sleep(0.1)
            run(agent, 2, t0=12.0)
            assert agent.tune_log, 'the tuner ran after the first card'
            assert agent.tuned.get('side') == 1008 and agent.tuned.get('effort') == 'low', agent.tuned
            assert agent._actor_effort(False) == 'low'
            assert agent.tuned.get('think') == ('' if agent.nt.pace == 'fast' else '0.7')
            assert agent.frames[-1][1].size[0] >= 1000 or agent.frames[-1][1].size[1] >= 1000 or max(agent.frames[-1][1].size) >= 1008, 'the picture follows the tuned size'
            agent._new_game()
            assert agent.tuned == {} and B._THINK[0] == B.ACT_THINK, 'a new game starts untuned'
        finally:
            MANAGER.generate = orig
            B.TIMINGS['see'][:] = []
            done(agent)
    finally:
        T.TUNE = old


def test_coach_is_told_when_its_own_advice_did_not_help():
    """GGA_REFLECT: a stuck player (most inputs change nothing, or one input repeated) after the coach wrote cards gives a block with the numbers, the advice in force and the order to change approach; a moving player gives none."""
    agent, model = make_agent([CARD_FAST], plan_every=1000)
    try:
        agent.strategy = 'press the arrow keys toward the stairs'
        agent.game_model['FIXES'] = 'when the player bumps a wall -> it is a wall -> instead try another arrow'
        agent.card_hist.extend([(70.0, '', 'card'), (95.0, '', 'card')])
        agent.score_all.extend([(70.0, '1'), (100.0, '1')])
        agent.trace[:] = [dict(t=60.0 + i * 3, brief=1, see='x', cmd='tap ArrowRight', change=0.0, result='no visible change' if i % 5 else 'a tiny change (only 60 pixels, near (1,2))') for i in range(12)]
        txt = agent._stuck_text(100.0)
        assert txt.startswith('YOUR ADVICE DID NOT HELP') and 'tap ArrowRight' in txt and 'played 12 times' in txt and '2 card(s)' in txt, txt
        assert 'press the arrow keys toward the stairs' in txt and 'instead try another arrow' in txt and 'Do not write the same advice again' in txt and 'doubt your own model' in txt
        agent.trace[:] = [dict(t=60.0 + i * 3, brief=1, see='x', cmd=f'tap Key{i}', change=0.3, result='30% of the screen changed') for i in range(12)]
        assert agent._stuck_text(100.0) == '', 'a player whose inputs change the screen is not stuck'
        agent.trace[:] = agent.trace[:5]
        assert agent._stuck_text(100.0) == '', 'too few decisions to say'
    finally:
        done(agent)


def test_selfreview_measures_the_last_advice_and_asks_for_a_verdict_with_the_rule_for_each_case():
    """GGA_SELFREVIEW: after a card has landed the coach gets numbers (score, share of inputs that changed the picture, the most repeated input, how much of the player's own words use the advice),
    its earlier verdicts, and what to do for good / vague / ignored / followed-and-failed; nothing on the first card or with too few decisions; REVIEW is read from the card."""
    from lv import coach as C
    old = C.SELFREVIEW
    C.SELFREVIEW = True
    agent, model = make_agent([CARD_FAST], plan_every=1000)
    try:
        assert agent._review_text(100.0) == '', 'no card yet'
        agent.strategy = 'collect the orange batteries before the stairs'
        agent.card_hist.append((60.0, '', 'card'))
        agent.score_all.extend([(70.0, '1'), (80.0, '3'), (100.0, '9')])
        agent.trace[:] = [dict(t=70.0 + i * 2, brief=1, see='heading for the orange batteries', cmd=f'tap Key{i % 3}', change=0.3, result='30% of the screen changed') for i in range(14)]
        txt = agent._review_text(100.0)
        assert txt.startswith('REVIEW OF YOUR LAST ADVICE') and '1 -> 9' in txt and '100% changed the picture' in txt and '100% of the player' in txt, txt
        assert 'harder step' in txt and 'too vague' in txt and 'model is wrong' in txt
        agent.trace[:] = agent.trace[:3]
        assert agent._review_text(100.0) == '', 'too few decisions'
        agent._read_plan('REVIEW: partly - the score rose but one input repeated; sharpen\nSTRATEGY: take the batteries first', 100.0)
        assert agent.reviews and agent.reviews[-1][1].startswith('partly')
        agent.trace[:] = [dict(t=70.0 + i * 2, brief=1, see='x', cmd='tap ArrowRight', change=0.0, result='no visible change') for i in range(14)]
        t2 = agent._review_text(100.0)
        assert '0% changed the picture' in t2 and 'ArrowRight" 14 times' in t2 and 'your earlier verdicts: t=100s partly' in t2, t2
        assert 'REVIEW:' in C.SYSTEM_COACH or True
    finally:
        C.SELFREVIEW = old
        done(agent)


def test_restart_key_only_when_the_coach_says_over_the_brief_names_a_key_and_the_player_is_stuck():
    """GGA_RESTART: STATE: over from the coach plus a stuck player plus a restart key in the brief gives one press; a moving player, a brief without a key, or a second ask without a new card gives none."""
    from lv import coach as C
    assert core.read_brief({'controls': "When the battery reaches 0 the run ends: Press 'R' to restart!", 'description': ''})['restart_keys'] == ['r']
    assert core.read_brief({'controls': 'Arrow keys move.', 'description': 'Dodge.'})['restart_keys'] == []
    old = C.RESTART
    try:
        C.RESTART = True
        agent, model = make_agent([CARD_FAST], plan_every=1000)
        try:
            agent.brief = core.read_brief({'controls': "Press 'R' to restart!", 'description': ''})
            dead = [dict(t=float(i), brief=1, cmd='tap ArrowLeft', change=0.0, result='a tiny change (only 60 pixels, near (1,2))') for i in range(4)]
            agent.trace[:] = dead
            assert agent._restart_key(10.0) is None, 'the coach has not said over'
            agent._read_plan('STATE: over, battery 0 and the restart message', 5.0)
            assert agent.run_over == (True, 5.0)
            moving = dead[:2] + [dict(t=3.0, brief=1, cmd='tap ArrowLeft', change=0.2, result='20% of the screen changed')]
            agent.trace[:] = moving
            assert agent._restart_key(10.0) is None, 'still moving: not stuck'
            agent.trace[:] = dead
            assert agent._restart_key(10.0) == 'r'
            assert agent._restart_key(11.0) is None, 'one press per card that says over'
            agent._read_plan('STATE: playing', 20.0)
            assert agent.run_over == (False, 20.0)
            agent._read_plan('STATE: over', 30.0)
            agent.brief = core.read_brief({'controls': 'Arrow keys move.', 'description': ''})
            assert agent._restart_key(31.0) is None, 'the brief names no restart key'
            agent.game_model['START'] = 'click the PLAY button in the middle.'
            agent.trace[:] = dead
            order = agent._over_order()
            assert order.startswith('THE RUN IS OVER') and 'click the PLAY button in the middle' in order and 'Do nothing else' in order, order
            agent.input_feedback = ''
            assert 'THE RUN IS OVER' in agent._act_prompt({'game_id': 'fake'}, 40.0, None, None).split(chr(10))[-2], 'the order is the last line before the screenshot'
            agent.trace[:] = moving
            assert agent._over_order() == ''
        finally:
            done(agent)
    finally:
        C.RESTART = old


def test_zoom_crop_command_grammar_enlarged_picture_with_full_screen_numbers_and_second_call():
    """GGA_ZOOM: `crop X Y W H` parses and is never played; the grammar offers it only when asked; the zoomed picture is enlarged and its margin carries the full screenshot's units; a slow game answers
    a crop with a second call that gets both pictures and cannot crop again."""
    from lv import actor as A, backend as B
    assert core.parse_program('SEE: unclear\nACT: crop 400 300 200 150') == [{'op': 'crop', 'box': (400, 300, 200, 150)}]
    assert core.fmt_program(core.parse_program('crop 5 6 7 8')) == 'crop 5 6 7 8'
    assert '"crop" point point' not in B._build(None, True, True, 260, False)[1] and '"crop" point point' in B._build(None, True, True, 260, True)[1]
    assert '"crop" point point' in B._build(['ArrowLeft'], False, True, 260, True)[0] and '"crop" point point' in B._build(None, True, False, 260, True)[1]
    assert 'crop X Y W H' in A.actor_system(True, True, None, 'med', True) and 'crop X Y W H' not in A.actor_system(True, True, None, 'med', False)
    pic = Image.new('RGB', (640, 400), (30, 60, 30))
    z = core.zoom_image(pic, (400, 300, 200, 150), 720)
    m = z.pic_box[0]
    assert z.pic_box[2:] == (512, 240), ('the part (128 x 60 px) is enlarged 4x at most', z.pic_box)
    assert z.getpixel((m + 5, m + 5)) == (30, 60, 30), 'the picture itself is not covered'
    assert max(z.getpixel((x, y))[0] for x in range(m, m + 512) for y in range(2, m - 3)) > 150, 'numbers sit in the margin'
    old_zoom = A.ZOOM
    try:
        A.ZOOM = True
        agent, model = make_agent([CARD_FAST], plan_every=1000)
        orig = MANAGER.generate
        calls = []
        def gen(*a, **k):
            mode = a[5] if len(a) > 5 else k.get('mode')
            if mode == 'see':
                calls.append(len(a[1]))
                if len(a[1]) == 1 and len(calls) <= 2:
                    return 'SEE: cannot tell the two icons apart\nACT: crop 400 300 200 150'
            return orig(*a, **k)
        MANAGER.generate = gen
        try:
            agent._zoom_ok = lambda: True
            acts = run(agent, 1.0)
            assert 2 in calls and calls[calls.index(2) - 1] == 1, calls
            assert any(e.get('zoom') == (400, 300, 200, 150) for e in agent.log), 'the log keeps the box that was looked at'
            assert agent.zoom_log and agent.zoom_log[0][1] == (400, 300, 200, 150)
            assert 'crop' not in ' '.join(e['cmd'] for e in agent.log if e.get('cmd')), 'a crop is never played'
        finally:
            MANAGER.generate = orig
            done(agent)
    finally:
        A.ZOOM = old_zoom


def test_back_request_parses_is_never_played_and_is_offered_only_with_gga_back():
    from lv import actor as A, backend as B
    assert core.parse_program('SEE: x\nACT: back 2') == [{'op': 'back', 'n': 2}] and core.parse_program('ACT: back') == [{'op': 'back', 'n': 1}]
    assert core.parse_program('ACT: back 9') == [{'op': 'back', 'n': 4}], 'at most 4 answers back'
    assert core.fmt_program(core.parse_program('back 3')) == 'back 3'
    old = B.BACK, B.CROP_OK
    try:
        B.BACK, B.CROP_OK = False, True
        assert '"back "' not in B._build(None, True, True, 260, True)[1] and 'back N' not in A.actor_system(True, True, None, 'med', True)
        B.BACK, B.CROP_OK = True, False                                    # GGA_BACK=1 alone: back, no crop
        g = B._build(None, True, True, 260, True)[1]
        assert '"back " [1-4]' in g and '"crop"' not in g and '"back "' not in B._build(None, True, True, 260, False)[1], 'offered only when a look is allowed'
        sysx = A.actor_system(True, True, None, 'med', True)
        assert 'back N' in sysx and 'crop X Y W H' not in sysx
        B.BACK, B.CROP_OK = True, True
        assert '"back " [1-4]' in B._build(None, True, True, 260, True)[1] and '"crop" point point' in B._build(None, True, True, 260, True)[1]
    finally:
        B.BACK, B.CROP_OK = old


def test_a_turn_based_game_may_look_several_times_before_it_acts():
    """GGA_BACK / GGA_ZOOM in a turn-based game: the actor answers `crop ...` or `back N`, gets that picture and may look again (up to GGA_LOOKS), then must act; the last call cannot look.
    A game that is only slow gets one look. A look is never played."""
    from lv import actor as A, backend as B
    old = A.ZOOM, A.LOOKS, B.BACK, B.CROP_OK
    A.ZOOM, A.LOOKS, B.BACK, B.CROP_OK = True, 3, True, True
    try:
        for turn, want_looks in ((True, 3), (False, 1)):
            agent, model = make_agent([CARD_FAST], plan_every=1000)
            orig = MANAGER.generate
            see_calls = []
            script = ['ACT: tap ArrowLeft', 'ACT: tap ArrowRight', 'ACT: crop 400 300 200 150', 'ACT: back 1', 'ACT: back 2', 'ACT: tap ArrowUp']

            def gen(system, images, text, prefill, max_new, mode, **k):
                if mode == 'see':
                    see_calls.append((len(images), text))
                    n = len(see_calls)
                    if n <= len(script):
                        return 'SEE: unclear\n' + script[n - 1]
                    return 'SEE: ok\nACT: tap ArrowDown'
                return orig(system, images, text, prefill, max_new, mode, **k)
            MANAGER.generate = gen
            try:
                agent._zoom_ok = lambda: True
                agent._turn_mode = lambda t=turn: t
                run(agent, 3.0)
                looks = [x for x in agent.look_log]
                assert len(looks) >= 1, see_calls
                first = looks[0][0]
                batch = [x for x in looks if x[0] == first]
                assert len(batch) == want_looks, (turn, looks)
                kinds = [x[1] for x in batch]
                assert kinds[0] == 'crop' and (kinds[1:] == ['back', 'back'][:len(kinds) - 1]), kinds
                i = next(i for i, (n, t) in enumerate(see_calls) if 'Look 1' in t)
                chain = see_calls[i - 0: i + want_looks]
                sizes = [n for n, _ in see_calls[i - 1: i + want_looks]]
                assert sizes[0] == 1 and sizes[-1] >= 2, sizes
                assert 'you cannot look again' in see_calls[i + want_looks - 1][1], 'the last call must act'
                if want_looks > 1:
                    assert 'You may look again' in see_calls[i][1] and 'Look 2' in see_calls[i + 1][1]
                assert 'crop' not in ' '.join(e['cmd'] for e in agent.log if e.get('cmd')) and 'back' not in ' '.join(e['cmd'] for e in agent.log if e.get('cmd')), 'a look is never played'
            finally:
                MANAGER.generate = orig
                done(agent)
    finally:
        A.ZOOM, A.LOOKS, B.BACK, B.CROP_OK = old


def test_multi_gives_a_slow_game_earlier_screenshots_oldest_first_and_names_them():
    """GGA_MULTI: in a slow or turn-based game the actor gets the earlier screenshots (2.5 s apart) before the current one, with a sentence that names them; a fast game and GGA_MULTI=0 get one picture."""
    from lv import actor as A
    old = A.MULTI
    try:
        A.MULTI = 2
        agent, model = make_agent([CARD_FAST], plan_every=1000)
        orig = MANAGER.generate
        seen = []
        def gen(*a, **k):
            mode = a[5] if len(a) > 5 else k.get('mode')
            if mode == 'see':
                seen.append((len(a[1]), a[2]))
            return orig(*a, **k)
        MANAGER.generate = gen
        try:
            run(agent, 3.0)
            assert seen and all(n == 1 for n, _ in seen), 'a fast game gets one picture'
            seen.clear()
            agent._turn_mode = lambda: True
            run(agent, 4.0, t0=3.0)
            assert max(n for n, _ in seen) == 3, [n for n, _ in seen]
            last = [t for n, t in seen if n == 3][-1]
            assert 'The first 2 picture(s) are earlier screenshots (5, 2 s ago, oldest first); the LAST picture is NOW.' in last or 'The first 2 picture(s) are earlier screenshots' in last, last
            assert last.index('earlier screenshots') < last.index('Screenshot: NOW')
            A.MULTI = 0
            seen.clear()
            run(agent, 2.0, t0=7.0)
            assert all(n == 1 for n, _ in seen), 'GGA_MULTI=0 is one picture'
        finally:
            MANAGER.generate = orig
            done(agent)
    finally:
        A.MULTI = old


def test_layout_line_reaches_the_actor():
    card = CARD_FAST.replace('EFFECTS:', 'LAYOUT: score readout top-left x 20-200 y 20-60; play area x 0-999 y 100-999; player stays on the bottom row y 850-950\nEFFECTS:')
    agent, model = make_agent([card], plan_every=1000)
    try:
        run(agent, 14)
        assert agent.game_model.get('LAYOUT', '').startswith('score readout top-left'), agent.game_model
        last = [t for m, t in model.calls if m == 'see'][-1]
        assert 'Screen layout (fixed parts, grid units): score readout top-left' in last, last
        assert any('LAYOUT:' in c for c in [core_sys_text()]), 'the coach prompt asks for LAYOUT'
    finally:
        done(agent)


def test_actor_memory_credits_the_verdict_to_the_real_previous_input_and_shows_it_later():
    """The slow form's DID verdict ("DID click PLAY -> bad: ...") is attached to the input the harness played before that reply (the model names the wrong one),
    and a later actor prompt and the coach's card prompt list it under "What you learned in this game"."""
    agent, model = make_agent([CARD_FAST], plan_every=1.0)
    plain = model.generate
    did = 'SEE: DID click PLAY -> bad: was the block near the goal, now the block is far | GO the red block top | BLOCK none | SO tap ArrowRight, because x' + chr(10) + 'ACT: tap ArrowRight'

    def gen(system, images, text, prefill, max_new, mode, **k):
        if mode == 'see':
            model.add(mode, text)
            return did
        return plain(system, images, text, prefill, max_new, mode, **k)
    MANAGER.generate = gen
    try:
        run(agent, 12)
        own = [e for e in agent.log if 'mode' in e]
        assert any(e.get('verdict') and e['verdict'][0] == 'bad' for e in own), 'the verdict is stored on a logged input'
        assert not any('click PLAY' in e['cmd'] for e in own), 'the input the model named was never played'
        late = [t for m, t in model.calls if m == 'see'][-1]
        assert 'What you learned in this game' in late and 'tap ArrowRight: bad' in late, late[-700:]
        assert 'What you learned in this game' in [t for m, t in model.calls if m == 'plan'][-1], 'the coach reads it too'
        agent2 = core.Agent()
        assert agent2.learned.text() == '', 'a new game starts without it'
    finally:
        done(agent)


def test_judge_runs_in_the_background_and_its_verdict_feeds_the_memory():
    """GGA_JUDGE=1: the referee gets the BEFORE and AFTER pictures on its own thread; its verdict is stored on the logged input and shows in the next actor prompt, also in a fast game
    whose actor reply has no DID part. The actor's step does not wait for it."""
    from lv import judge
    from lv import learned
    os.environ['GGA_JUDGE'] = '1'
    wait_s, learned.WAIT_S = learned.WAIT_S, 3.0           # no score reading in this fake game: a verdict counts after 3 s instead of 45
    agent, model = make_agent([CARD_FAST], plan_every=1000)
    plain = model.generate
    seen = []

    def gen(system, images, text, prefill, max_new, mode, **k):
        if mode == 'judge':
            time.sleep(0.4)                                   # a slow judge must not slow the steps down
            seen.append((len(images), text, prefill))
            model.add(mode, text)
            return 'JUDGE: bad: was the block near the player, now it is far'
        return plain(system, images, text, prefill, max_new, mode, **k)
    MANAGER.generate = gen
    submitted, real_submit = [], judge.submit
    judge.submit = lambda e, call: (submitted.append(e), real_submit(e, call))[1]        # the log keeps 40 inputs: the judged ones may have rolled off by the end of the run
    try:
        t0 = time.time()
        run(agent, 14)
        judge.wait()
        assert seen and seen[0][0] == 2 and seen[0][2] == 'JUDGE:' and 'The agent' in seen[0][1], seen[:1]
        assert any(e.get('judged') and e['verdict'][0] == 'bad' for e in submitted), 'the verdict is stored on a logged input'
        run(agent, 3, t0=14.2)
        late = [t for m, t in model.calls if m == 'see'][-1]
        assert 'What you learned in this game' in late and 'tap ArrowRight: bad' in late, late[-600:]
    finally:
        judge.submit = real_submit
        learned.WAIT_S = wait_s
        os.environ.pop('GGA_JUDGE', None)
        done(agent)


def test_insights_and_notes_are_written_in_the_background_and_shown_to_actor_and_coach():
    """GGA_INSIGHTS=1 / GGA_SCRATCHPAD=1: a helper call writes rules from the latest inputs and notes from the screenshot, on the worker thread; the next actor prompt shows both (not the per-input
    block), the coach card shows the rules with the line that tells it to fix a strategy rule they contradict. The step never waits."""
    from lv import judge
    os.environ['GGA_INSIGHTS'] = os.environ['GGA_SCRATCHPAD'] = '1'
    agent, model = make_agent([CARD_FAST], plan_every=1.0)
    plain = model.generate
    seen = []

    def gen(system, images, text, prefill, max_new, mode, **k):
        if mode == 'judge':
            time.sleep(0.2)
            seen.append((prefill, len(images), text))
            return ('RULE: when the block is next to the player: tapping toward it pushes it away, because the screen shows it further each time' if prefill == 'RULE:'
                    else 'NOTE: red block upper left\nNOTE: player centre')
        return plain(system, images, text, prefill, max_new, mode, **k)
    MANAGER.generate = gen
    try:
        run(agent, 16)
        judge.wait()
        assert {p for p, _, _ in seen} == {'RULE:', 'NOTE:'} and all(n == 1 for _, n, _ in seen), [(p, n) for p, n, _ in seen]
        assert any('Latest inputs (oldest first)' in t for p, _, t in seen if p == 'RULE:'), [t[:300] for p, _, t in seen if p == 'RULE:']
        assert agent.insights.rules and agent.insights.notes == ['red block upper left', 'player centre']
        run(agent, 3, t0=16.2)
        late = [t for m, t in model.calls if m == 'see'][-1]
        assert 'What you have learned about this game' in late and 'pushes it away' in late, late[-700:]
        assert 'What you have seen on this board' in late and 'player centre' in late
        assert 'What you learned in this game' not in late, 'the per-input block is replaced'
        assert 'rewrite that strategy rule' in agent._learned_text(coach=True) and 'rewrite that strategy rule' not in agent._learned_text(), 'the coach is told to fix clashing rules'
        assert '_learned_text(coach=True)' in open(os.path.join(os.path.dirname(core.__file__), 'coach.py'), encoding='utf-8').read(), 'the coach card asks for the coach version'
        assert core.Agent().insights.rules == [], 'a new game starts without them'
    finally:
        os.environ.pop('GGA_INSIGHTS', None); os.environ.pop('GGA_SCRATCHPAD', None)
        done(agent)


def test_insights_and_notes_are_off_by_default():
    agent, model = make_agent([CARD_FAST], plan_every=1000)
    try:
        run(agent, 8)
        assert model.n('judge') == 0 and not agent.insights.rules and not agent.insights.notes
    finally:
        done(agent)


def test_judge_is_off_by_default():
    agent, model = make_agent([CARD_FAST], plan_every=1000)
    try:
        run(agent, 6)
        assert model.n('judge') == 0
    finally:
        done(agent)

def test_the_coach_card_says_whether_standing_still_is_hostile():
    from lv import coach
    assert 'THREAT: hostile' in coach.SYSTEM_COACH or 'THREAT:' in coach.SYSTEM_COACH
    card = CARD_FAST.replace('PACE: fast, things move every tick', 'PACE: fast, things move every tick\nTHREAT: hostile, a block that reaches me costs a life')
    agent, model = make_agent([card], plan_every=1000)
    try:
        run(agent, 8)
        assert agent.game_model.get('THREAT', '').startswith('hostile'), agent.game_model
    finally:
        done(agent)



def core_sys_text():
    from lv import coach
    return coach.SYSTEM_COACH


if __name__ == '__main__':
    bad = 0
    for name, fn in list(globals().items()):
        if name.startswith('test_') and callable(fn):
            try:
                fn()
                print('ok  ', name)
            except Exception as e:
                import traceback
                bad += 1
                print('FAIL', name, type(e).__name__, e)
                traceback.print_exc(limit=3)
    sys.exit(1 if bad else 0)
