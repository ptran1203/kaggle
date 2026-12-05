"""Records every GGA_* setting the agent reads, with the value it actually got (the default when the variable is not set), so a run's full
configuration is saved next to its results (play.py writes config.json; fetch_run.py puts it in experiments.csv).
install() must run before the agent modules are imported."""
import os

SEEN = {}
_SKIP = ('GGA_PLANNER_URL', 'GGA_LOGDIR', 'GGA_ROOT', 'GGA_GDINO_PATH')


def install():
    env = os.environ
    if getattr(env, '_gga_logged', False):
        return
    orig = env.get

    def get(key, default=None):
        v = orig(key, default)
        if isinstance(key, str) and key.startswith('GGA_') and v is not None and key not in _SKIP:
            SEEN[key] = v if isinstance(v, str) else str(v)
        return v
    env.get = get
    env._gga_logged = True


def snapshot():
    return {k: SEEN[k] for k in sorted(SEEN)}
