"""Playbooks per kind of game (lv/playbooks.py, strategies/*.md): the menu, the pick, the pace default, and what the coach and the actor get with GGA_PLAYBOOK=1."""
import os, subprocess, sys, textwrap
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from lv import playbooks as P


def test_every_playbook_has_a_when_line_a_body_and_is_short():
    books = P.load()
    assert {"shooter", "action", "racing", "puzzle", "turn_based", "clicker", "exploration"} <= set(books)
    for n, (when, body) in books.items():
        assert when and len(when) < 220 and 200 < len(body) < 1300, n
        assert "\n" in body and "-" in body, n
    for n in ("shooter", "action", "racing"):
        assert "lands about a second after this screenshot" in books[n][1], n         # the lead rule: act for where things will be when the input lands
    assert "Lead your aim" in books["shooter"][1] and "WILL BE" in books["shooter"][1]


def test_pick_follows_the_coach_then_the_pace_and_ignores_unknown_names():
    assert P.pick("racing, the car follows a road", "slow") == "racing"
    assert P.pick("none", "fast") == "action" and P.pick("", "turn") == "turn_based"
    assert P.pick("chess", "medium") is None and P.pick(None, None) is None
    assert "racing" in P.coach_text() and "PLAYBOOK:" in P.coach_text()


def test_the_coach_prompt_and_the_actor_block_use_it_only_when_on():
    code = '''
        import _env
        from lv import core, coach, playbooks
        from lv.backend import MANAGER
        import test_loop as T
        assert playbooks.on() == (os.environ.get("GGA_PLAYBOOK") == "1")
        agent, model = T.make_agent([T.CARD_FAST], plan_every=1000)
        try:
            agent.game_model = {"GAME": "dodge", "PLAYBOOK": "shooter, it fires at things"}
            block = agent._coach_for_actor()
            if playbooks.on():
                assert "HOW TO PLAY THIS KIND OF GAME (shooter)" in block and "Keep firing" in block, block
                agent.game_model = {"GAME": "dodge"}
                agent.nt.pace = "turn"
                assert "(turn_based)" in agent._coach_for_actor()
                seen = []
                plain = MANAGER.generate
                def spy(system, images, text, prefill, max_new, mode, **k):
                    if mode == "plan":
                        seen.append(system)
                    return plain(system, images, text, prefill, max_new, mode, **k)
                MANAGER.generate = spy
                T.run(agent, 6)
                assert seen and all("PLAYBOOKS:" in x and "PLAYBOOK: the ONE name" in x for x in seen), "the coach is offered the menu"
            else:
                assert "HOW TO PLAY" not in block
                seen = []
                plain = MANAGER.generate
                def spy(system, images, text, prefill, max_new, mode, **k):
                    if mode == "plan":
                        seen.append(system)
                    return plain(system, images, text, prefill, max_new, mode, **k)
                MANAGER.generate = spy
                T.run(agent, 6)
                assert seen and not any("PLAYBOOKS:" in x for x in seen), "off: the coach prompt is unchanged"
            print("ok")
        finally:
            T.done(agent)'''
    code = "import os, sys\nsys.path.insert(0, %r)\n" % os.path.join(HERE, "tests") + textwrap.dedent(code)
    for flag in ("0", "1"):
        env = dict(os.environ, GGA_PLAYBOOK=flag)
        r = subprocess.run([sys.executable, "-c", code], cwd=HERE, env=env, capture_output=True, text=True)
        assert r.returncode == 0 and "ok" in r.stdout, (flag, r.stderr[-1500:])


def test_the_coach_reply_line_is_read():
    code = '''
        import os, sys
        sys.path.insert(0, %r)
        import _env
        import test_loop as T
        agent, model = T.make_agent([T.CARD_FAST], plan_every=1000)
        try:
            agent._read_plan("GAME: a shooter\\nPLAYBOOK: shooter, it fires at enemies\\nPACE: fast", 5.0)
            assert agent.game_model.get("PLAYBOOK", "").startswith("shooter"), agent.game_model
            agent._read_plan("PLAYBOOK: none", 9.0)
            assert agent.game_model["PLAYBOOK"].startswith("shooter"), "none keeps the last pick"
            print("ok")
        finally:
            T.done(agent)''' % os.path.join(HERE, "tests")
    r = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], cwd=HERE, capture_output=True, text=True)
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr[-1500:]


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("ok  ", n)
