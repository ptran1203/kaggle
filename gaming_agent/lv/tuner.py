"""TuningAgent (GGA_TUNER=1): a small separate model call that sets the speed / detail trade-off for ONE game, so the coach stays on its own job.

It reads the coach's card, the pace and the measured reply times, looks at the picture the player gets, and picks three settings:
  LOOK  how large the picture is (small 480 | normal 720 | large 1008 pixels on the long side; a cropped play area is scaled to it)
  WRITE how much the player writes before its command (low | med | high: the length of the SEE line)
  THINK whether the player thinks first, hidden (off | low | high)
It runs once the first coach card is in, then again every GGA_TUNE_EVERY_S seconds. Off by default."""
import os
import re
from concurrent.futures import ThreadPoolExecutor

from lv.backend import MANAGER, TIMINGS, set_think, ACT_THINK

TUNE = os.environ.get('GGA_TUNER', '0') == '1'
TUNE_EVERY = float(os.environ.get('GGA_TUNE_EVERY_S', '120'))
SIDES = {'small': 480, 'normal': 720, 'large': 1008}
THINKS = {'off': '', 'low': '0.2', 'high': '0.7'}
WORKER = ThreadPoolExecutor(max_workers=1)

SYSTEM_TUNE = '''You tune the settings of a player model that plays a browser game from screenshots, for this one game. You do not play. The player sees one picture at a time and types inputs; its reply reaches the game about 1-2 s after the picture was taken, and the game keeps running meanwhile. Every setting trades speed for detail.

LOOK: the picture size (long side).
- small (480): fastest. Only for games whose objects are large and simple.
- normal (720): the default.
- large (1008): about twice the picture tokens of normal, so replies come later. Only when the things that decide the game are small (tiny sprites, small text or numbers you cannot tell apart) and the game is slow or turn-based.
WRITE: how much the player writes before its command.
- low: a very short look line. For fast games, where a late reply costs more than a careless one.
- med: the default.
- high: a longer look line. Only for slow or turn-based games where the player has to work something out.
THINK: a hidden thinking pass before every reply.
- off: the default and the right choice for any game that moves by itself.
- low / high: adds about 1-3 s to every reply. Only for turn-based or very slow games where a wrong move is costly and nothing moves while the player thinks.

Decide from the game card, the pace, the measured reply times and the picture. Fast and real-time games need speed (small or normal, low or med, off). Turn-based and slow games can afford detail. Prefer the current settings unless the evidence says to change them.

Reply in exactly this format, one line each, nothing else:
LOOK: small | normal | large
WRITE: low | med | high
THINK: off | low | high
WHY: one short sentence naming the evidence'''


def parse(reply):
    """{'look','write','think'} from the tuner's reply; a missing or unknown value is left out (the setting stays as it was)."""
    out = {}
    for key, allowed in (('LOOK', SIDES), ('WRITE', ('low', 'med', 'high')), ('THINK', THINKS)):
        m = re.search(r'(?mi)^\s*' + key + r'\s*:\s*([a-z]+)', reply or '')
        if m and m.group(1).lower() in allowed:
            out[key.lower()] = m.group(1).lower()
    return out


class TunerMixin:
    def _tune_reset(self):
        self.tuned = {}                      # settings in force for this game: 'side' (px), 'effort', 'think'
        self.tune_future, self.tune_t, self.tune_log = None, None, []
        set_think(ACT_THINK)

    def _tune_text(self, el):
        lat = TIMINGS['see'][-8:]
        cur = self.tuned
        look = next((k for k, v in SIDES.items() if v == cur.get('side')), 'normal')
        w, h = self.frames[-1][1].size if self.frames else (0, 0)
        crop = f'cropped to the play area ({self.crop[2] - self.crop[0]:.0%} x {self.crop[3] - self.crop[1]:.0%} of the screen)' if self.crop else 'not cropped'
        return '\n'.join([
            'THE GAME, from the coach:', self._coach_for_actor() or '(no card yet)',
            f'Pace: {self.nt.pace or "unknown"}. Reply times of the player (s): ' + (', '.join(f'{x:.1f}' for x in lat) if lat else 'none yet') + '.',
            f'The picture the player gets now is {w}x{h} pixels, {crop}, shown below.',
            f'Current settings: LOOK {look}, WRITE {cur.get("effort", "med")}, THINK {next((k for k, v in THINKS.items() if v == cur.get("think", ACT_THINK)), "off")}.'])

    def _tune_poll(self, el):
        """Called every step. Applies a finished tuning, and asks for the next one when it is time."""
        if not TUNE:
            return
        fut = self.tune_future
        if fut is not None and fut.done():
            self.tune_future = None
            try:
                self._tune_apply(parse(fut.result()), el, fut.result())
            except Exception as e:                                          # a failed tuning leaves the settings as they were
                print(f'tuner failed: {e}', flush=True)
        if fut is None and self.card_hist and self.frames and len(TIMINGS['see']) >= 5 and (self.tune_t is None or el - self.tune_t >= TUNE_EVERY):
            self.tune_t = el
            self.tune_future = WORKER.submit(MANAGER.generate, SYSTEM_TUNE, [self.frames[-1][1]], self._tune_text(el), 'LOOK:', 160, 'tune')

    def _tune_apply(self, got, el, reply=''):
        if self.nt.pace == 'fast':                                          # a fast game never waits for a thinking pass
            got['think'] = 'off'
        if 'look' in got:
            self.tuned['side'] = SIDES[got['look']]
        if 'write' in got:
            self.tuned['effort'] = got['write']
        if 'think' in got:
            self.tuned['think'] = THINKS[got['think']]
            set_think(self.tuned['think'])
        self.tune_log.append((round(el, 1), dict(got), (reply or '')[-200:]))
        print(f'tuner at {el:.0f}s: {got} -> {self.tuned}', flush=True)
