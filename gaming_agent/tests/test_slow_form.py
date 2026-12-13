"""GGA_SLOW_FORM=slow: slow and turn-based games get the DID / GO / BLOCK / SO form (places relative to the player), other games keep the medium form.
The settings are read at import, so each case runs in its own python."""
import os, subprocess, sys, textwrap
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(code, **env):
    e = dict(os.environ, **env)
    e.pop("GGA_SLOW_FORM", None) if "GGA_SLOW_FORM" not in env else None
    r = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], cwd=HERE, env=e, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-1500:]
    return r.stdout


def test_off_by_default():
    out = run("""
        from lv import backend, actor
        assert 'slow' not in backend.SEE_LEVELS and actor._SEE_SLOW == ''
        assert 'DID ' not in actor.actor_system(True, False, None, 'med')
        print('ok')""")
    assert "ok" in out


def test_slow_effort_uses_the_slow_form():
    out = run("""
        from lv import backend, actor
        backend.restrict(None, True, False, 'slow')
        act, see = backend._GRAMMARS
        assert 'root ::= "DID " did' in see and ' of me' in see and 'degrees' in see and ': was ' in see and 'no change: ' in see and ', now ' in see, see
        assert backend._LEAD[0] == 'SEE: ' and backend._SEE_EXTRA[0] == 160
        assert 'DID <your previous input' in actor.actor_system(True, False, None, 'slow')
        backend.restrict(None, True, False, 'med')              # back to the medium form: the cache must not keep the slow grammar
        act, see = backend._GRAMMARS
        assert '"GO " go' in see and 'DID' not in see and backend._SEE_EXTRA[0] == 80
        assert 'DID <your previous input' not in actor.actor_system(True, False, None, 'med')
        print('ok')""", GGA_SLOW_FORM="slow")
    assert "ok" in out


def test_tokens_set_the_words():
    out = run("""
        from lv import see_forms as F
        i = F.get('slow').instruction
        assert 'DID at most 33 words' in i and 'at most 10 words each' in i, i[-900:]
        assert F.get('slow').tokens == 300
        print('ok')""", GGA_SLOW_FORM="slow", GGA_SLOW_TOKENS="300")
    assert "ok" in out


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("ok  ", n)
