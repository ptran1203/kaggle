"""GGA_JUDGE=1: a background referee for the actor's inputs.

Once the screenshot after an input has arrived, one extra model call looks at the picture before and the picture after, the input and what the actor wanted, and says whether
the input moved the player toward its goal (good / bad / no change, with a "was ..., now ..." pair as evidence). The verdict goes on the logged input, where lv/learned.py counts
it (checked against the screen and the score) and shows it to the actor and the coach. It runs on one worker thread beside the actor, never blocks a step, handles one input at a
time (a busy judge skips the next one), and a slow or failing judge call is dropped: it can never stop the run.
It works in every game, fast ones included, because the actor does not have to write a verdict itself (the slow form's DID part is the other source of verdicts; the judge wins).
"""
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

SYSTEM_JUDGE = (
    'You are a strict referee of a game-playing agent. You get two screenshots, BEFORE and AFTER the agent\'s last input, the input, and what the agent wanted. '
    'Say whether the input moved the agent toward its goal. Judge only what the input caused: a timer counting, energy refilling, animation and a score that rises by itself are not evidence. '
    'good only if you can point at a gain or a clearly smaller distance to the goal; bad if the goal got further, a blocker or hazard got closer, or something was lost; no change if nothing about the goal differs. '
    'Reply with exactly one line: JUDGE: good|bad|no change: was <the goal in BEFORE>, now <the goal in AFTER> (at most 25 words).')
VERDICT = re.compile(r'JUDGE:\s*(good|bad|no change)\b\s*:?\s*(.*)', re.I)
_POOL = ThreadPoolExecutor(1, thread_name_prefix='judge')
_BUSY = threading.Event()
_JOBS = set()                   # names of the helper jobs queued or running (lv/insights.py: one per name)
_LOCK = threading.Lock()


def on():
    return os.environ.get('GGA_JUDGE', '0') == '1'


def parse(reply):
    """('good'|'bad'|'none', evidence) from the judge's reply, else None."""
    m = VERDICT.search(reply or '')
    if not m:
        return None
    v = m.group(1).lower()
    return ('none' if v == 'no change' else v), m.group(2).strip().split('\n')[0][:90]


def submit(entry, call):
    """Run call() -> reply on the judge thread unless one is already running; the verdict is stored on the entry. Returns whether it was started."""
    if _BUSY.is_set():
        return False
    _BUSY.set()

    def work():
        try:
            vd = parse(call())
            if vd:
                entry['verdict'], entry['judged'] = vd, True
        except Exception as e:                  # a failed or slow judge call is dropped, never fatal
            print(f'judge: dropped ({type(e).__name__})', flush=True)
        finally:
            _BUSY.clear()
    _POOL.submit(work)
    return True


def submit_job(name, call, done, max_age=30.0):
    """A helper job on the same worker thread (the notes and insights of lv/insights.py): call() -> reply, then done(reply). One job per name at a time (a second one is skipped);
    a job that waited longer than max_age seconds behind the referee is dropped as stale; a failing or slow call is dropped. Returns whether it was queued."""
    with _LOCK:
        if name in _JOBS:
            return False
        _JOBS.add(name)
    t0 = time.time()

    def work():
        try:
            if time.time() - t0 <= max_age:
                done(call())
        except Exception as e:
            print(f'{name}: dropped ({type(e).__name__})', flush=True)
        finally:
            with _LOCK:
                _JOBS.discard(name)
    _POOL.submit(work)
    return True


def wait():
    """Tests: block until the judge thread is idle."""
    _POOL.submit(lambda: None).result(30)
