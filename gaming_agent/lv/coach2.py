"""The v2 coach: a loop of turns. Each turn it reviews its own last cards against what the player did under them (measured by code), updates a structured
knowledge base (facts tagged SEEN / GUESS, tests, layout, a short memo to itself) and writes the brief the player reads.

This module holds the prompt, the knowledge base (merge, render, save) and the measuring of a period; lv/v2.py calls it."""
import json
import re

SYSTEM_COACH = '''You are the COACH of a player model that plays a browser game from screenshots and cannot ask questions. The player sees one picture at a time, answers with one command, and the command reaches the game about 1-2 s later while the game keeps running. You do not play. Every turn you (1) judge your own last card by what happened under it, (2) update what you know, (3) write the brief the player reads. Your card reaches the player 10-30 s after the pictures you see, so write what stays true, not what is on the screen now.

What you get: the brief of the game, your KNOWLEDGE so far (facts with status, tests, layout, your memo to yourself), your LAST CARDS (oldest first) each with MEASURED numbers for the time it was in force, the player's recent decisions (what it said it saw, what it played, what the screen did), the SCORE CHANGES with the inputs around them, and the pictures (the numbers along the margin are a 0-999 grid: x 0 left .. 999 right, y 0 top .. 999 bottom; the last picture is the latest).

How to work:
- JUDGE YOUR LAST CARD from the numbers, not from how it reads: the score under it, the share of inputs that changed the picture, how many different inputs were used, the most repeated input, whether the player used its words (FOLLOWED). Progress = the score rose or the player reached something new. Stuck = the score is flat and the player repeats or changes nothing. Worse = the score fell, it died more, or more inputs did nothing than before. Too early = under 8 decisions.
- FIND THE CAUSE when stuck or worse: the advice was too vague (no exact input, no target by its look, no stop condition); the player ignored it (low FOLLOWED); your model of the game is wrong (the player did what you said and it did not help); the input did not reach the game; the game changed. Then act on it: keep (it works), raise (it works: set a bigger goal, a faster way), sharpen (rewrite it with the exact input, the target by its look, one example from this screen) or replace (followed and still failing: change your model, not the wording). Never write the same advice again in other words.
- FACTS: every claim is SEEN (you can point at the picture, the log or the score) or GUESS. Give each fact a short key. Re-send a key when you see it again (it counts as confirmed); REFUTE a key the evidence contradicts, and say why. Compare the same object across the pictures before you say it is fixed or moving: if its place changed, it moves. Do not list the positions of everything; reason about what changed and why.
- Name objects by LOOK (colour, shape, size). The PLAYER is the object that moves when an input is pressed, not the one that sounds like the player. Write "player: unsure" when you cannot tell.
- TESTS: when something that matters is not known (what a kind of object does, what a button does), write the cheapest safe test the player can run, and later its result as TESTED. A test is not a fact.
- LAYOUT: only parts of the screen that stay where they are (play area, score and lives readouts, buttons, walls, exits), each with its place on the grid as x and y ranges; if the player stays in one area, say which. Never what moves.
- Every game can be won with the objects and actions it gives you. If you conclude it cannot, one of your assumptions is wrong: find it.
- MEMO is your own standing advice to yourself, up to 5 lines, rewritten only when your review shows how you could work better (for example: "my last two cards were too vague: always name the key and the target's look"). It cannot change this reply format.

Reply in exactly this format, one item per line (FACT, REFUTE, TEST, TESTED and MEMO may repeat; write unchanged or none where nothing changed):
REVIEW: <progress|stuck|worse|too early> | <cause: vague|ignored|wrong model|no effect|game changed|none> | <action: keep|raise|sharpen|replace> | <the numbers it rests on>
GAME: what this game is, what the player controls, what the score counts, what ends or hurts a run
CONTROLS: the inputs this game uses and what each does (keys, mouse buttons, menu buttons)
OBJECTS: first the PLAYER (look), then up to 4 kinds of target, pickup, enemy, hazard, wall or exit, by look and role
LAYOUT: fixed parts of the screen with their grid ranges, or none
PACE: fast (the screen changes all the time), medium, slow, or turn-based (still until a key is pressed): that word first, then the evidence
START: how to start the game from its title screen and how to restart after game over, as one order (the exact key, or the button and where it is on the grid); unknown until seen
FACT: <key> | <SEEN|GUESS> | <claim> | <evidence: time and input, or what in the picture>
REFUTE: <key> | <why>
TEST: <key> | <what is not known> | <cheapest safe test>
TESTED: <key> | <result>
WORKED: what raised the score or moved the player forward, as input -> effect, or none
FAILED: what did nothing or hurt, as input -> effect, or none
STRATEGY: what the player does from now on, as 2-4 concrete rules (when X appears do Y; first A, then B): keys and kinds of target by look, no positions of moving things
AVOID: up to 3 direct orders about things the player can see, or none
MEMO: one line of your standing advice to yourself (up to 5 lines), or unchanged
STATE: over if the latest picture shows the run has ended (end, game-over or results screen, a restart message, the counters that end a run at 0), else playing; then the evidence in a few words
SCORES: the score, money or level shown in each picture, oldest first, separated by commas (? when not shown)'''

LINE = re.compile(r'(?m)^\s*(REVIEW|GAME|CONTROLS|OBJECTS|LAYOUT|PACE|START|FACT|REFUTE|TESTED|TEST|WORKED|FAILED|STRATEGY|AVOID|MEMO|STATE|SCORES)\s*:\s*(.*)')
EMPTY = ('unchanged', 'none', '?', 'n/a', 'none yet')
FIELDS = ('GAME', 'CONTROLS', 'OBJECTS', 'LAYOUT', 'PACE', 'START', 'STRATEGY', 'AVOID', 'WORKED', 'FAILED')
VERDICTS = ('progress', 'stuck', 'worse', 'too early')


def _key(s):
    return re.sub(r'[^a-z0-9_]+', '_', (s or '').lower()).strip('_')[:40] or 'fact'


def _empty(v):
    return not v or v.lower().strip('. ') in EMPTY


def _num(s):
    m = re.search(r'-?\d[\d,]*\.?\d*', (s or '').replace('$', ''))
    try:
        return float(m.group(0).replace(',', '')) if m else None
    except ValueError:
        return None


def words(text):
    return {w for w in re.findall(r'[a-z]{4,}', (text or '').lower())}


class Knowledge:
    """What the coach knows, kept as structure and merged turn by turn. Saved as knowledge.json and rendered into notes.md."""

    def __init__(self):
        self.f = {}                 # GAME / CONTROLS / OBJECTS / LAYOUT / PACE / START / STRATEGY / AVOID / WORKED / FAILED
        self.facts = {}             # key -> {tag, claim, evidence, t, confirmed, status: open|refuted}
        self.tests = {}             # key -> {what, how, result}
        self.memo, self.memo_prev = [], []
        self.reviews = []           # [{n, t, verdict, cause, action, evidence}]
        self.cards = []             # [{n, t, strategy, worked, failed, avoid, reply}] t = game time the card took effect
        self.worse_streak = 0
        self.state = (False, 0.0)   # (run is over, game time judged)

    # -- merge ----------------------------------------------------------------------------------------------
    def apply(self, reply, el, asked):
        got, multi = {}, {'FACT': [], 'REFUTE': [], 'TEST': [], 'TESTED': [], 'MEMO': []}
        for m in LINE.finditer(reply or ''):
            k, v = m.group(1), m.group(2).strip()
            if k in multi:
                multi[k].append(v)
            else:
                got[k] = v
        for k in FIELDS:
            v = got.get(k, '')
            if _empty(v) or (v.lower().startswith('unknown') and self.f.get(k)):
                continue
            self.f[k] = v[:460 if k in ('OBJECTS', 'LAYOUT') else 320]
        if got.get('STATE'):
            self.state = (got['STATE'].lower().lstrip().startswith('over'), el)
        for v in multi['FACT']:
            p = [x.strip() for x in v.split('|')]
            if len(p) < 3 or _empty(p[2]):
                continue
            key, tag = _key(p[0]), ('SEEN' if p[1].upper().startswith('SEEN') else 'GUESS')
            old = self.facts.get(key)
            confirmed = (old['confirmed'] + 1) if old and old['status'] == 'open' else 1
            self.facts[key] = dict(tag=tag, claim=p[2][:200], evidence=(p[3] if len(p) > 3 else '')[:120], t=asked, confirmed=confirmed, status='open')
        for v in multi['REFUTE']:
            p = [x.strip() for x in v.split('|')]
            key = _key(p[0])
            if key in self.facts:
                self.facts[key].update(status='refuted', why=(p[1] if len(p) > 1 else '')[:120])
        for v in multi['TEST']:
            p = [x.strip() for x in v.split('|')]
            if len(p) >= 3 and not _empty(p[2]):
                key = _key(p[0])
                self.tests.setdefault(key, dict(what=p[1][:140], how=p[2][:160], result=''))
        for v in multi['TESTED']:
            p = [x.strip() for x in v.split('|')]
            if len(p) >= 2 and _key(p[0]) in self.tests:
                self.tests[_key(p[0])]['result'] = p[1][:160]
        review = self._review(got.get('REVIEW', ''), asked)
        memo = [v for v in multi['MEMO'] if not _empty(v)]
        if memo and self.memo != memo[:5]:
            self.memo_prev, self.memo = self.memo, [m[:200] for m in memo[:5]]
        if review and review['verdict'] == 'worse':
            self.worse_streak += 1
        elif review:
            self.worse_streak = 0
        if self.worse_streak >= 2 and self.memo != self.memo_prev:        # two worse cards in a row after a memo change: the memo goes back
            self.memo, self.worse_streak = list(self.memo_prev), 0
        self.cards.append(dict(n=len(self.cards) + 1, t=el, strategy=self.f.get('STRATEGY', ''), worked=self.f.get('WORKED', ''), failed=self.f.get('FAILED', ''),
                               avoid=self.f.get('AVOID', ''), reply=reply or ''))
        del self.cards[:-6]
        return got

    def _review(self, text, asked):
        p = [x.strip() for x in (text or '').split('|')]
        if not p or _empty(p[0]):
            return None
        verdict = next((v for v in VERDICTS if p[0].lower().startswith(v)), 'too early')
        r = dict(n=(self.reviews[-1]['n'] + 1) if self.reviews else 1, t=asked, verdict=verdict, cause=(p[1] if len(p) > 1 else '')[:40], action=(p[2] if len(p) > 2 else '')[:40],
                 evidence=(p[3] if len(p) > 3 else '')[:200])
        self.reviews.append(r)
        return r

    # -- what the player reads ---------------------------------------------------------------------------------
    def player_rows(self):
        f = self.f
        rows = [f'{k}: {f[k]}' for k in ('GAME', 'CONTROLS', 'OBJECTS', 'LAYOUT', 'STRATEGY', 'AVOID') if f.get(k)]
        known = [x for x in self.facts.values() if x['status'] == 'open' and x['tag'] == 'SEEN' and x['confirmed'] >= 2][-3:]
        if known:
            rows.append('KNOWN (confirmed): ' + ' | '.join(x['claim'] for x in known))
        if f.get('WORKED'):
            rows.append('WORKED: ' + f['WORKED'])
        if f.get('FAILED'):
            rows.append('FAILED (do not repeat): ' + f['FAILED'])
        todo = [(k, t) for k, t in self.tests.items() if not t['result']][:1]
        if todo:
            rows.append(f"TRY WHEN IT IS SAFE: {todo[0][1]['how']} (to find out: {todo[0][1]['what']})")
        return rows

    # -- what the coach reads next turn --------------------------------------------------------------------------
    def coach_text(self):
        out = []
        if self.f:
            out.append('YOUR NOTES: ' + ' || '.join(f'{k}: {v}' for k, v in self.f.items() if k not in ('WORKED', 'FAILED', 'STRATEGY', 'AVOID')))
        facts = [f"  [{k}] {x['tag']}, confirmed {x['confirmed']}x, {x['status']}: {x['claim']}" + (f" (evidence: {x['evidence']})" if x['evidence'] else '') + (f" -> refuted: {x.get('why', '')}" if x['status'] == 'refuted' else '')
                 for k, x in list(self.facts.items())[-14:]]
        if facts:
            out.append('YOUR FACTS:\n' + '\n'.join(facts))
        tests = [f"  [{k}] {t['what']} -> {t['how']}" + (f" => RESULT: {t['result']}" if t['result'] else ' => not run yet') for k, t in list(self.tests.items())[-6:]]
        if tests:
            out.append('YOUR TESTS:\n' + '\n'.join(tests))
        if self.memo:
            out.append('YOUR MEMO TO YOURSELF:\n' + '\n'.join('  - ' + m for m in self.memo))
        return '\n'.join(out)

    # -- save / load -------------------------------------------------------------------------------------------
    def to_json(self):
        return dict(f=self.f, facts=self.facts, tests=self.tests, memo=self.memo, memo_prev=self.memo_prev, reviews=self.reviews[-20:], cards=[{k: v for k, v in c.items() if k != 'reply'} for c in self.cards])

    def load(self, d):
        self.f, self.facts, self.tests = dict(d.get('f', {})), dict(d.get('facts', {})), dict(d.get('tests', {}))
        self.memo, self.memo_prev, self.reviews = list(d.get('memo', [])), list(d.get('memo_prev', [])), list(d.get('reviews', []))

    def markdown(self):
        md = ['# Coach notes', *[f'## {k}\n{v}' for k, v in self.f.items()]]
        md.append('## FACTS\n' + '\n'.join(f"- [{k}] {x['tag']} x{x['confirmed']} {x['status']}: {x['claim']}" for k, x in self.facts.items()))
        md.append('## TESTS\n' + '\n'.join(f"- [{k}] {t['what']} -> {t['how']} => {t['result'] or 'not run'}" for k, t in self.tests.items()))
        md.append('## MEMO\n' + '\n'.join('- ' + m for m in self.memo))
        md.append('## REVIEWS\n' + '\n'.join(f"- card {r['n']} at {r['t']:.0f}s: {r['verdict']} | {r['cause']} | {r['action']} | {r['evidence']}" for r in self.reviews))
        return '\n\n'.join(md) + '\n'


def period_stats(record, t0, t1, strategy='', scores=()):
    """Measured numbers for the decisions made in game time [t0, t1): what the coach judges a card by."""
    es = [e for e in record if e['change'] is not None and t0 <= e['t'] < t1]
    if len(es) < 3:
        return f'{len(es)} decisions: too early to judge.'
    dead = [e for e in es if (e.get('result') or '').startswith(('no visible', 'a tiny'))]
    kinds = {}
    for e in es:
        k = re.sub('[0-9]+', 'N', e['cmd'])[:50]
        kinds[k] = kinds.get(k, 0) + 1
    top, n = max(kinds.items(), key=lambda kv: kv[1])
    w = words(strategy)
    used = sum(1 for e in es if w & words(e.get('see', ''))) if w else 0
    marks = [(t, s) for t, s in scores if t0 - 15 <= t <= t1 + 5]
    sc = f"score {marks[0][1]} -> {marks[-1][1]}" if len(marks) >= 2 else 'no score read'
    return (f"{len(es)} decisions, {100 - 100 * len(dead) // len(es)}% changed the picture, {len(kinds)} different inputs, most repeated \"{top}\" {n}x ({100 * n // len(es)}%), "
            f"FOLLOWED {100 * used // len(es)}% (the player's SEE used words of the card), {sc}")


def score_changes(scores, record, last=4):
    """Each change between two score readings with the inputs played in between."""
    rows = []
    pts = [(t, s) for t, s in scores if _num(s) is not None]
    for (t1, a), (t2, b) in zip(pts, pts[1:]):
        if _num(a) == _num(b):
            continue
        cmds = {}
        for e in record:
            if t1 - 1 <= e['t'] <= t2:
                k = re.sub('[0-9]+', 'N', e['cmd'])[:50]
                cmds[k] = cmds.get(k, 0) + 1
        top = ', '.join(f'{k} x{n}' for k, n in sorted(cmds.items(), key=lambda kv: -kv[1])[:3]) or 'none recorded'
        rows.append(f"  {a} at {t1:.0f}s -> {b} at {t2:.0f}s ({_num(b) - _num(a):+g}); inputs in between: {top}")
    return rows[-last:]
