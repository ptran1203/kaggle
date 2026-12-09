"""Coach notes kept by the harness, not by the coach (GGA_NOTES=1).

From the first second of a game the harness records every decision of the actor (the command only; the reasons come from the coach), takes a small
picture when it is made and another AFTER_S seconds later, and measures what changed. Each coach card then gets:
  * the decision log in text (the last DETAIL decisions one by one, older ones summarised) with the score readings next to them,
  * DECISION STRIPS: a few before -> after pictures chosen by what happened (the score fell / rose, the first use of an input, the biggest
    change, an input that did nothing), so the coach can check its own lessons against what the screen really did,
  * the versions of its STRATEGY with how the score moved while each was in force, and its NEXT ideas with whether the actor tried them,
  * a hint when its last cards added nothing new.
It also keeps the pace class (fast / medium / slow / turn) and decides when the coach is done (stale cards) so the GPU can go back to the actor.
Nothing here knows any game: it works on commands, pictures and the coach's own lines.
"""
import collections, io, json, os, re

import numpy as np
from PIL import Image, ImageDraw

ON = os.environ.get('GGA_NOTES', '0') == '1'
STRIPS = int(os.environ.get('GGA_NOTES_STRIPS', '4'))             # before -> after pictures per coach card
AFTER_S = float(os.environ.get('GGA_NOTES_AFTER_S', '3.0'))        # seconds after a decision when the 'after' picture is taken
AUTOOFF = os.environ.get('GGA_COACH_AUTOOFF', '0')                 # 0 | fast (coach stops when done in fast games) | all (any game except slow / turn-based)
AUTOOFF_STALE = int(os.environ.get('GGA_COACH_AUTOOFF_STALE', '3'))   # cards in a row with nothing new before the coach is done
HEARTBEAT_S = float(os.environ.get('GGA_COACH_HEARTBEAT_S', '90'))    # a coach that is off still writes a card this often
SELFCHECK = os.environ.get('GGA_SELFCHECK', '0') == '1'            # slow / turn-based games: one check of the actor's command before it is played
PROMPT_REVIEW = os.environ.get('GGA_PROMPT_REVIEW', '0')           # 0 | log (the coach's suggested prompt lines are only saved) | apply (added lines go into the actor prompt)
DETAIL = 15
THUMB = (224, 140)
OVERLAY = os.environ.get('GGA_COACH_OVERLAY', '0') == '1'      # strips: draw the decision's input on the 'before' picture
KEEP = 150                  # decisions that keep their pictures (older ones keep the text only, unless pinned)
PIN_MAX = 40
CLASSES = ('fast', 'medium', 'slow', 'turn')
_STOP = set('the a an and or to of in on at it is be as for with that this you your then when if not do does did press pressed key keys use using try tried again more'.split())


def _num(s):
    d = re.sub(r'[^0-9.]', '', s or '')
    return float(d) if d.replace('.', '', 1).isdigit() else None


def _kind(cmd):
    return re.sub(r'\d+', 'N', (cmd or '').split(';')[0].strip())[:30]


def _words(text):
    return {w for w in re.findall(r'[a-z][a-z0-9]{2,}', (text or '').lower()) if w not in _STOP}


class Notes:
    def __init__(self):
        self.reset()

    def reset(self):
        self.all = []                                   # light record of every decision: id, t, cmd, why, kind, change (None until measured)
        self.pending = collections.deque()              # decisions waiting for their 'after' picture
        self.recent = collections.deque()               # decisions that still hold pictures
        self.pinned = {}                                # id -> rec kept with pictures
        self.kinds = set()
        self.shown = set()                              # ids already shown to the coach as strips
        self.strategies = []                            # {'t', 'text', 'n0': decisions so far, 'v0': score reading at that time}
        self.ideas = []                                 # {'t', 'text', 'words'}
        self.vocab = set()                              # words that appear in commands
        self.stale = 0                                  # coach cards in a row that added nothing new
        self.cards = 0
        self.off = False
        self.off_log = []                               # (time, 'off' | 'on', why)
        self.pace = 'unknown'
        self.pace_log = []                              # (time, class, why)
        self.moved = collections.deque(maxlen=60)       # 1 when the screen changed on a tick, over the last 60 ticks
        self.prompt_fixes = []                          # (time, text) lines the coach suggested for the actor prompt
        self.checks = []                                # (time, command, verdict) of the self-check
        self.review_done = False

    # -- pace class ---------------------------------------------------------------------------------------
    def tick_moved(self, moved):
        self.moved.append(1 if moved else 0)

    def moved_share(self):
        return sum(self.moved) / len(self.moved) if len(self.moved) >= 40 else None

    def set_pace(self, text, t):
        """The coach's PACE line -> class. A speed word the coach wrote wins, except when the measured share of changing ticks says the opposite."""
        low = (text or '').lower().strip()
        share = self.moved_share()
        if low.startswith('turn'):
            cls, why = 'turn', 'coach'
        else:
            m = re.search(r"\b(?<!not )(?<!isn't )(?<!never )(?<!no )(fast|medium|slow)\b", low)     # "not slow" is not slow
            cls, why = (m.group(1), 'coach') if m else ('', '')
            if not cls and (low.startswith('real') or low):
                if share is None:
                    print(f'pace @{t:.0f}s: coach said "{low[:90]}", no speed word and too few ticks measured yet -> stays {self.pace}', flush=True)
                    return
                cls, why = ('fast' if share >= 0.8 else 'medium' if share >= 0.4 else 'slow'), f'measured {share:.0%} of ticks changed'
            if share is not None and cls == 'slow' and share >= 0.9:
                cls, why = 'fast', f'coach said slow, but {share:.0%} of ticks changed'
            elif share is not None and cls == 'fast' and share <= 0.25:
                cls, why = 'slow', f'coach said fast, but only {share:.0%} of ticks changed'
        meas = f'{share:.0%} of last {len(self.moved)} ticks changed' if share is not None else 'not enough ticks measured yet'
        print(f'pace @{t:.0f}s: coach said "{low[:90]}" | {meas} -> {cls or "?"} ({why or "no class"})'
              + (f' [CHANGED from {self.pace}]' if cls and cls != self.pace else ' [same]'), flush=True)
        if cls and cls != self.pace:
            self.pace = cls
            self.pace_log.append((round(t, 1), cls, why))

    # -- decisions ----------------------------------------------------------------------------------------
    @staticmethod
    def _thumb(img):
        return img.convert('RGB').resize(THUMB)

    @staticmethod
    def _jpg(img):
        b = io.BytesIO()
        img.save(b, 'JPEG', quality=70)
        return b.getvalue()

    def decision(self, t, cmd, view):
        th = self._thumb(view)
        rec = {'id': len(self.all) + 1, 't': round(t, 2), 'cmd': (cmd or '')[:90], 'kind': _kind(cmd), 'change': None,
               'before': self._jpg(th), 'after': None, 'g0': np.asarray(th.convert('L').resize((56, 35)), dtype=np.int16), 'pins': set()}
        self.all.append(rec)
        self.pending.append(rec)
        self.vocab |= _words(cmd)
        if rec['kind'] and rec['kind'] not in self.kinds and len(self.kinds) < 12:
            self.kinds.add(rec['kind'])
            self._pin(rec, 'first')

    def tick(self, t, view):
        """Finish the decisions that are AFTER_S old: take the after picture and measure the change."""
        th = None
        while self.pending and t - self.pending[0]['t'] >= AFTER_S:
            rec = self.pending.popleft()
            if th is None:
                th = self._thumb(view)
                g1 = np.asarray(th.convert('L').resize((56, 35)), dtype=np.int16)
                jp = self._jpg(th)
            rec['after'] = jp
            rec['change'] = round(float((np.abs(g1 - rec['g0']) > 25).mean()), 4)
            rec['g0'], rec['live'] = None, True
            self.recent.append(rec)
            if len(self.recent) > KEEP:
                old = self.recent.popleft()
                old['live'] = False
                if not old['pins']:
                    old['before'] = old['after'] = None

    def _pin(self, rec, why):
        rec['pins'].add(why)
        self.pinned[rec['id']] = rec

    def _trim_pins(self, protect=()):
        """Keep at most PIN_MAX recorded pictures: the oldest pins go first, the first use of each input and `protect` stay."""
        while len(self.pinned) > PIN_MAX:
            drop = next((r for r in self.pinned.values() if 'first' not in r['pins'] and r['id'] not in protect), None)
            if drop is None:
                break
            del self.pinned[drop['id']]
            drop['pins'].clear()
            if not drop.get('live'):
                drop['before'] = drop['after'] = None

    # -- the coach's lines --------------------------------------------------------------------------------
    def note_strategy(self, t, text):
        if text and (not self.strategies or self.strategies[-1]['text'] != text):
            self.strategies.append({'t': round(t, 1), 'text': text[:200], 'n0': len(self.all)})

    def note_idea(self, t, text):
        if text and (not self.ideas or self.ideas[-1]['text'] != text):
            self.ideas.append({'t': round(t, 1), 'text': text[:160], 'words': _words(text)})

    def card_done(self, new_content):
        """A coach card finished: did it add a lesson, a changed strategy or a new idea?"""
        self.cards += 1
        self.stale = 0 if new_content else self.stale + 1

    def complete(self, game_model, strategy):
        return bool(game_model.get('GAME') and game_model.get('CONTROLS') and game_model.get('PACE') and strategy)

    def autooff_wanted(self, game_model, strategy, lessons):
        """The coach may stop only when it has learned something (at least one lesson in its journal): an empty coach that stops never gets better."""
        if AUTOOFF == '0' or self.pace in ('slow', 'turn', 'unknown'):
            return False
        if AUTOOFF == 'fast' and self.pace != 'fast':
            return False
        return lessons >= 1 and self.stale >= AUTOOFF_STALE and self.complete(game_model, strategy)

    # -- text for the coach -------------------------------------------------------------------------------
    @staticmethod
    def _score_pts(score_all):
        return [(t, v) for t, s in score_all for v in [_num(s)] if v is not None]

    @staticmethod
    def _score_before(pts, t):
        v = None
        for ts, s in pts:
            if ts <= t:
                v = s
            else:
                break
        return v

    @staticmethod
    def _score_after(pts, t):
        for ts, s in pts:
            if ts >= t:
                return ts, s
        return None

    def _delta(self, pts, rec):
        a = self._score_before(pts, rec['t'])
        b = self._score_after(pts, rec['t'] + AFTER_S)
        if a is None or b is None or b[0] - rec['t'] > 45:
            return None
        return a, b[1]

    def _line(self, rec, pts):
        d = self._delta(pts, rec)
        ch = '?' if rec['change'] is None else f"{100 * rec['change']:.0f}% of the screen changed"
        return (f"  #{rec['id']} t={rec['t']:.0f}s: {rec['cmd']}" + f' -> {ch}'
                + (f' | score {d[0]:g} -> {d[1]:g}' if d and d[0] != d[1] else ''))

    def log_text(self, score_all, el):
        pts = self._score_pts(score_all)
        done = [r for r in self.all if r['change'] is not None]
        if not done:
            return ''
        nl = chr(10)
        older, last = done[:-DETAIL], done[-DETAIL:]
        out = [f'DECISION LOG kept by the harness from t=0 (the player makes a decision about every second; "changed" = share of the screen that differs {AFTER_S:g} s after it; '
               'neighbouring decisions overlap, so one result can belong to the one before):']
        size = max(10, -(-len(older) // 12))                 # at most 12 summary lines, however long the game has run
        for i in range(0, len(older), size):
            grp = older[i:i + size]
            kinds = collections.Counter(r['kind'] for r in grp).most_common(3)
            mean = sum(r['change'] for r in grp) / len(grp)
            a, b = self._score_before(pts, grp[0]['t']), self._score_before(pts, grp[-1]['t'])
            out.append(f"  t={grp[0]['t']:.0f}-{grp[-1]['t']:.0f}s: {len(grp)} decisions, mostly " + ', '.join(f'{k} x{n}' for k, n in kinds)
                       + f', screen changed {100 * mean:.0f}% on average' + (f', score {a:g} -> {b:g}' if a is not None and b is not None and a != b else ''))
        out += [self._line(r, pts) for r in last]
        return nl.join(out)

    def strategy_text(self, score_all, el):
        if not self.strategies:
            return ''
        pts = self._score_pts(score_all)
        rows = []
        for i, s in enumerate(self.strategies[-3:]):
            nxt = self.strategies[self.strategies.index(s) + 1]['t'] if s is not self.strategies[-1] else el
            a, b = self._score_before(pts, s['t']), self._score_before(pts, nxt)
            rows.append(f"  v{self.strategies.index(s) + 1} (t={s['t']:.0f}-{nxt:.0f}s" + (f', score {a:g} -> {b:g}' if a is not None and b is not None else ', score not read in this time')
                        + f"): {s['text']}")
        return 'YOUR STRATEGY VERSIONS and how the score moved while each one was in force (a strategy that did not raise the score must change):' + chr(10) + chr(10).join(rows)

    def ideas_text(self):
        if not self.ideas:
            return ''
        rows = []
        for idea in self.ideas[-4:]:
            common = idea['words'] & self.vocab
            used = [r for r in self.all if r['t'] >= idea['t'] and common and len(common & _words(r['cmd'])) * 2 >= len(common)] if common else []
            state = (f"the player used a matching input {len(used)} times since" + (f", the screen changed {100 * sum(r['change'] or 0 for r in used) / len(used):.0f}% on average" if used else '')
                     if common else 'cannot tell from the commands')
            rows.append(f"  t={idea['t']:.0f}s: {idea['text']} -> {state}")
        return 'YOUR NEXT IDEAS and whether the player has tried them (do not write an idea again that was tried; judge what happened):' + chr(10) + chr(10).join(rows)

    def stale_text(self):
        if self.stale >= 2:
            return (f'Your last {self.stale} cards added no new lesson, strategy or idea. Do not repeat them: read the DECISION LOG and the strips for a decision whose result '
                    'you have not explained yet (an input that did nothing, a score drop, a surprise) and write what it teaches; if there is truly nothing left, write unchanged / none.')
        return ''

    def pace_text(self):
        share = self.moved_share()
        return ('PACE CLASS (kept by the code): ' + self.pace + (f'; the screen changed on {100 * share:.0f}% of the last {len(self.moved)} ticks' if share is not None else '')
                + '. Start your PACE line with one of: fast, medium, slow, turn-based (then the evidence).')

    # -- strips -------------------------------------------------------------------------------------------
    def pick_strips(self, score_all, el, n=None):
        """Up to n decisions whose before -> after pictures the coach should see now, most informative first, unseen ones preferred."""
        n = STRIPS if n is None else n
        pts = self._score_pts(score_all)
        have = [r for r in self.all if r['after'] is not None and r['before'] is not None]
        if not have or n <= 0:
            return []
        drops, rises = [], []
        for (t0, v0), (t1, v1) in zip(pts, pts[1:]):
            if v0 == v1:
                continue
            inside = [r for r in have if t0 <= r['t'] <= t1 - AFTER_S + 1.0]
            if inside:
                best = max(inside, key=lambda r: r['change'] or 0)
                (drops if v1 < v0 else rises).append(best)
        classes = [drops[::-1], rises[::-1],
                   [r for r in have if 'first' in r['pins']],
                   sorted(have, key=lambda r: -(r['change'] or 0))[:6],
                   [r for r in reversed(have) if (r['change'] or 0) < 0.01][:3]]
        chosen = []
        for rnd in (0, 1):
            for cls in classes:
                taken = {c['id'] for c in chosen}
                pool = [r for r in cls if r['id'] not in taken and (rnd == 1 or r['id'] not in self.shown)]
                if pool and len(chosen) < n:
                    chosen.append(pool[0])
        for r in chosen:
            self.shown.add(r['id'])
            self._pin(r, 'shown')
        self._trim_pins({r['id'] for r in chosen})
        return sorted(chosen, key=lambda r: r['t'])

    def strip_image(self, rec, score_all):
        a, b = Image.open(io.BytesIO(rec['before'])).convert('RGB'), Image.open(io.BytesIO(rec['after'])).convert('RGB')
        if OVERLAY:                                                   # the input of this decision drawn on the LEFT picture, where it lands on the game (lv/draw_actions.py)
            from lv.core import parse_program
            from lv.draw_actions import draw_ops
            draw_ops(a, parse_program(rec['cmd']), box=(0, 0, a.width, a.height))
        w, h = THUMB
        img = Image.new('RGB', (2 * w + 8, h + 14), (20, 20, 26))
        img.paste(a, (0, 14))
        img.paste(b, (w + 8, 14))
        d = ImageDraw.Draw(img)
        d.text((2, 1), f"#{rec['id']} {rec['cmd'][:34]}  ->  {100 * (rec['change'] or 0):.0f}% changed", fill=(255, 230, 80))
        return img

    def strips_text(self, recs, score_all):
        pts = self._score_pts(score_all)
        rows = []
        for i, r in enumerate(recs):
            d = self._delta(pts, r)
            rows.append(f"  strip {i + 1} = decision #{r['id']} at t={r['t']:.0f}s: {r['cmd']}" + ''
                        + f" -> {100 * (r['change'] or 0):.0f}% of the screen changed" + (f' | score {d[0]:g} -> {d[1]:g}' if d and d[0] != d[1] else ''))
        return ('DECISION STRIPS (the last images, after the NOW screenshot; each is two pictures side by side: LEFT = the screen when the player decided, RIGHT = the screen '
                f'{AFTER_S:g} s later). Use them to check your lessons: did the input cause what your JOURNAL says? Chosen by what happened: score falls and rises, the first use of an input, '
                'the biggest change, an input that did nothing:' + chr(10) + chr(10).join(rows))

    # -- saving -------------------------------------------------------------------------------------------
    def dump(self, path, extra=None):
        light = [{k: v for k, v in r.items() if k not in ('before', 'after', 'g0', 'pins')} for r in self.all]
        data = {'pace': self.pace, 'pace_log': self.pace_log, 'cards': self.cards, 'stale_cards': self.stale, 'coach_off_log': self.off_log,
                'strategies': self.strategies, 'ideas': [{'t': i['t'], 'text': i['text']} for i in self.ideas], 'prompt_fixes': self.prompt_fixes,
                'selfchecks': self.checks, 'decisions': light}
        data.update(extra or {})
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=1)
