"""Prototype: the model WRITES a control policy while it plays (code-as-policy), no per-game code.

    python play.py --game off_line --agent agent_code.py --minutes 3

Loop: while the screen is changing (the game runs), a Python function `policy(scene)` chosen by the model steers on the
CPU every grid step; while it is static (menu, game over), the normal general agent (agent_lv) gets the game going again.
The model writes the first policy from a gameplay screenshot + the brief + measured blobs (lv/scene.py), and rewrites it
after every death with the outcome of the previous attempt (how long it survived).
"""
import collections, io, json, math, os, random, re, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from agent_lv import Agent as BaseAgent  # noqa: E402  (general agent: starts games, handles menus)
from gga.protocol import Action  # noqa: E402
from lv import code_io as IO  # noqa: E402   (model calls and the run folder; tests patch them there)
from lv import code_write as W  # noqa: E402  (the policy writer)
from lv import core as C  # noqa: E402
from lv import judge as J  # noqa: E402   (the background helper thread: the screen ledger runs on it)
from lv import policy_api as PA  # noqa: E402
from lv import scene as S1  # noqa: E402
from lv import scene2 as S2  # noqa: E402
from lv.code_check import _view, handoff_reason, parse_out  # noqa: E402
from lv.code_io import FILES, NEEDS_RESTART, log, note, note_file, parse_screen, save_policy  # noqa: E402
S = S1 if os.environ.get("GGA_SCENE", "2") == "1" else S2        # GGA_SCENE=2: the blob finder that merges sprites, drops tile patterns and marks what moved

ATTEMPT_MAX_S = float(os.environ.get("GGA_ATTEMPT_MAX_S", 60))   # a game without death (asteroid) is cut into attempts of this length so arms still rotate
MIN_ATTEMPT_S = 2.0       # an attempt shorter than this is ignored
IDLE_MAX = 0.8            # a policy that presses nothing in this share of its steps (after IDLE_MIN_STEPS) is rewritten during the attempt
IDLE_MIN_STEPS = 25
POLICY_EVERY_S = float(os.environ.get("GGA_POLICY_EVERY", 30))     # the policy is rewritten this often (game seconds) from the current screen and how the running one did; 0 = only after an attempt ends or when idle
KIND = os.environ.get("GGA_CODE_KIND", "hostile")   # where the written controller may play: 'hostile' = only games the coach calls hostile real-time (standing still gets you hurt) ; 'any' = every game
SCREENS = os.environ.get("GGA_SCREENS", "1") == "1"   # a background call sorts the screen (playing / menu / death / settings / dialog) into screens.jsonl; the policy writer is shown the newest screen that needs a restart
SCREEN_EVERY_S = float(os.environ.get("GGA_SCREEN_EVERY", 4))   # seconds between two looks (sooner when the screen changes a lot); one job at a time, a busy helper skips it
WAKE_SHARE = float(os.environ.get("GGA_WAKE_SHARE", 0.35))   # share of the (80x50) screen whose brightness jumped between two steps that counts as a scene change (a menu, a death screen, a shop): the screen ledger looks sooner
FAST_RESTART = os.environ.get("GGA_FAST_RESTART", "1") == "1"      # after a death the controller presses the coach's START key itself (no model call) a few times before the general agent takes over
RESTART_TRIES = 3         # scripted restart presses before the general agent is asked
RESTART_GAP_S = 1.0       # seconds between two of them
SETTLE_S = 1.5            # write / rewrite only from a frame this far into a running attempt (not a title screen)
SCREEN_FRESH_S = 8.0      # the newest screen record counts for this long (game seconds, from the moment the look was asked): a menu with a moving background is not "playing" just because its pixels change
# Arms: strategies the agent can play in one attempt. GGA_ARMS="plain,see,code" lets it sample among them per game;
# a single name fixes the strategy. Each arm sets knobs on lv.core before the attempt; "code" plays the written policy.
ARM_KNOBS = {"general": {}, "plain": {"SEE": False}, "see": {"SEE": True}, "code": {}, "idle": {}}   # idle: press nothing (baseline)
ARMS = [a for a in os.environ.get("GGA_ARMS", "code").replace(" ", "").split(",") if a in ARM_KNOBS] or ["code"]
ARM_TEMP = 0.5            # softmax temperature on the arms' mean survival (relative to the best arm)


def restart_key(start):
    """The key the coach's START line says to press (Space, Enter or a capital letter like R), else None (a click or anything else: the general agent does it)."""
    s = str(start or "")
    m = re.search(r"\b(?:press|tap|hit|push)\s+(?:the\s+)?(space(?:bar)?|enter|return)\b", s, re.I)
    if m:
        return "Space" if m.group(1).lower().startswith("space") else "Enter"
    m = re.search(r"\b(?i:press|tap|hit|push)\s+(?i:the\s+)?([A-Z])\b(?!\w)", s)       # the letter itself must be a capital
    return m.group(1).lower() if m else None


class Handoff(Exception):
    """The policy asked for help (returned 'handoff')."""


class Agent:
    def __init__(self):
        self.base = BaseAgent()
        self.pool = ThreadPoolExecutor(1)
        self.reset_game()

    def reset_game(self):
        self.key = None
        self.policy, self.code, self.pending = None, None, None
        self.history = []                      # (code, survived_seconds)
        self.prev_gray, self.motion = None, []
        self.alive, self.alive_since, self.static_n = False, None, 0
        self.prev_scene, self.prev_t = None, None
        self.last_img = None                   # newest frame of the running attempt
        self.trace = []                        # recent scenes, used to self-check new policies
        self.errors = 0
        self.retry_at = -1e9
        self.screens, self.screen_t, self.screen_id, self.screen_kind = [], -1e9, 0, None     # the screen ledger (kept in memory: kind, note, button; thumbnails of the newest screens that need a restart)
        self.last_keys = []
        self.stats = {a: [] for a in ARMS}     # per arm: (survival seconds, planner score reading or None) per attempt
        self.duds = collections.Counter()      # attempts of an arm that could not be credited to it
        self.candidate, self.fails = None, 0   # newest policy rewrite (trial), failed writes
        self.arm = ARMS[0]
        self.used_policy = False
        self.idle_rewrites, self.files = 0, {}                 # files: policy code -> the .py file it was saved to
        self.pol_recent, self.ledger_of, self.idle_asked, self.last_share = collections.deque(maxlen=40), None, False, None   # ledger: 1 per recent policy step that pressed nothing; kept across attempts (a still screen makes attempts flicker)
        self.periodic, self.last_el = False, 0.0
        self.pstate = {}                       # scene.state of the running policy
        self.lib = PA.ObjectLibrary()          # pictures of the movers seen in this game: outlives the policies, so a rewrite starts with what the last one learned
        self.frames, self.prev_frames = collections.deque(maxlen=4), []
        self.restart_tries, self.restart_t, self.restarts = 0, -1e9, 0     # scripted restarts: presses since the screen last moved, time of the last one, total
        self.cmds = collections.deque(maxlen=8)      # the last inputs played
        self.gate_seen = None                  # the last answer of eligible() that was logged
        self.big_change = 0.0
        self.screen_stop = False               # the screen ledger says the game is not running (menu, death, settings, dialog)
        self.ask_kind, self.written_t = "after_death", None   # why the running request was made (first / idle / periodic / after_death) and the game time of the last request
        self.cur, self.versions = None, []                    # stats of the running policy, and of the ones it replaced: {code, t0, steps, idle, outs}
        self.attempts, self.ops = [], collections.Counter()   # memory: one record per finished attempt
        C.MEMORY = ""
        self.rng = random.Random(0)

    def eligible(self):
        """May the controller play this game? With GGA_CODE_KIND=hostile only when the coach's THREAT line says hostile and the game is real-time (not turn-based or slow); until the coach has spoken the general agent plays."""
        if KIND == "any":
            return True
        g = self.base.general
        gm = getattr(g, "game_model", None) or {}
        pace = getattr(getattr(g, "nt", None), "pace", "unknown")
        ok = str(gm.get("THREAT", "")).lower().startswith("hostile") and pace not in ("turn", "slow")
        if ok != self.gate_seen and gm.get("THREAT"):
            self.gate_seen = ok
            log(f"[controller] {'on' if ok else 'off'}: coach says THREAT {str(gm.get('THREAT'))[:60]!r}, pace {pace}")
        return ok

    # -- screen state -----------------------------------------------------------------------------------
    def _screen_stops(self, el):
        """True while the newest, fresh screen record says the game is not running. Pixels alone cannot tell a menu with a moving background from play."""
        r = self.screens[-1] if self.screens else None
        stop = r is not None and r["kind"] in NEEDS_RESTART and el - r["t"] <= SCREEN_FRESH_S
        if stop != self.screen_stop:
            self.screen_stop = stop
            log(f"[screen] {'not playing' if stop else 'playing'} at {el:.0f} s by the screen record ({r['kind'] if r else 'none'}: {r['note'][:60] if r else ''}), whatever the pixels do")
        return stop

    def _alive(self, img, el):
        gray = np.asarray(img.convert("L").resize((80, 50)), dtype=np.float32)
        diff = 0.0 if self.prev_gray is None else float(np.abs(gray - self.prev_gray).mean())
        self.big_change = 0.0 if self.prev_gray is None else float((np.abs(gray - self.prev_gray) > 40).mean())      # share of the screen that jumped: a scene change, not sprites moving
        self.prev_gray = gray
        self.prev_frames = list(self.frames)               # the 4 frames before this one, for scene.past_rgb / scene.diff
        self.frames.append(img)
        self.motion = (self.motion + [diff > 0.35])[-4:]
        moving = sum(self.motion) >= 2 and not self._screen_stops(el)
        if moving:
            self.static_n = 0
            if self.alive and el - self.alive_since >= ATTEMPT_MAX_S:     # time limit: close this attempt, open the next
                self.on_death(el - self.alive_since)
                self.alive_since = el
                self.start_attempt()
            if not self.alive:
                self.alive, self.alive_since = True, el
                self.restart_tries = 0
                self.start_attempt()
        else:
            self.static_n += 1
            if self.alive and self.static_n >= 6:          # ~1.2 s without motion: the attempt ended
                survived = el - self.alive_since - 1.2
                self.alive = False
                if survived >= MIN_ATTEMPT_S:          # shorter blips are screen flicker, not attempts
                    self.on_death(survived)
        return self.alive

    def _rewards(self):
        """Per-arm reward lists. Survival time is the default; the planner's SCORE readings replace it only when every
        attempt so far (all arms) has one, so the two scales are never mixed."""
        entries = [e for v in self.stats.values() for e in v]
        use_score = bool(entries) and all(e[1] is not None for e in entries)
        return {a: [e[1] if use_score else e[0] for e in v] for a, v in self.stats.items()}, use_score

    def pick_arm(self):
        """Every arm once, then sample by softmax of mean reward (relative to the best arm): good arms get most attempts,
        the others keep a share. Score is the best single attempt, so trying the others costs little. "code" waits for a policy."""
        cands = [a for a in ARMS if a != "code" or self.policy is not None] or [ARMS[0]]      # no policy yet and "code" the only arm: still "code" (the general agent plays until one is written)
        untried = [a for a in cands if not self.stats[a] and self.duds[a] < 2]
        if untried:
            return untried[0]
        rewards, _ = self._rewards()
        means = {a: sum(v) / len(v) for a, v in rewards.items() if v and a in cands}
        if not means:
            return cands[0]
        top = max(means.values()) or 1.0
        arms = list(means)
        return self.rng.choices(arms, [math.exp(means[a] / top / ARM_TEMP) for a in arms])[0]

    def _note_screen(self, img, el):
        """Queue one look at the screen on the helper thread; the answer goes to screens.jsonl and, when the screen needs a restart, is kept with its picture for the policy writer. Returns whether a job was queued."""
        thumb = img.copy(); thumb.thumbnail((640, 400))
        w, h = img.size

        def done(say):
            rec = parse_screen(say)
            if rec is None:
                return
            self.screen_id += 1
            rec.update(id=self.screen_id, t=round(el, 1), w=w, h=h, image=None)
            if rec["button"]:
                rec["button_px"] = (rec["button"][0] * w / 100, rec["button"][1] * h / 100)
            try:
                IO.POLICY_DIR.mkdir(parents=True, exist_ok=True)
                rec["image"] = f"screen_{rec['id']:03d}.jpg"
                thumb.save(IO.POLICY_DIR / rec["image"], quality=70)
                with (IO.LOG.parent / "screens.jsonl").open("a", encoding="utf8") as f:
                    f.write(json.dumps(rec, default=str) + chr(10))
            except OSError:
                rec["image"] = None
            if rec["kind"] in NEEDS_RESTART:
                rec["thumb"] = thumb
                for old in [r for r in self.screens if "thumb" in r][:-2]:
                    old.pop("thumb")                                   # only the newest few pictures stay in memory
            self.screens = (self.screens + [rec])[-40:]
            if rec["kind"] != self.screen_kind:
                self.screen_kind = rec["kind"]
                log(f"[screen] {rec['kind']} at {el:.0f} s: {rec['note']}" + (f" | button ~({rec['button'][0]:.0f}%, {rec['button'][1]:.0f}%)" if rec["button"] else ""))
        return J.submit_job("screens", lambda: IO.screen_line(thumb), done, max_age=10.0)

    def _restart_screen(self):
        """The newest recorded screen that needs a restart (with its picture), or None."""
        return next((r for r in reversed(self.screens) if "thumb" in r), None)

    def start_attempt(self):
        self.arm = self.pick_arm()
        self.used_policy = False
        self.ops = collections.Counter()
        if self.policy is None and "code" in ARMS and self.fails < 3:
            self.want_rewrite = True                           # (re)try writing the first policy during this attempt
        if self.arm == "code":
            if self.candidate is not None:                     # trial of the newest rewrite for one attempt
                (self.code, self.policy), self.candidate = self.candidate, None
            elif self.history:                                 # otherwise play the best policy seen so far
                best = max(self.history, key=lambda h: h[1])
                self.code, self.policy = best[0], best[2]
        for k, v in ARM_KNOBS[self.arm].items():
            setattr(C, k, v)

    def attempt_score(self):
        """Largest number the planner read as the score during this attempt (None if it read none)."""
        g = self.base.general
        vals = [float(m.group(0).replace(",", "")) for t, text in (list(g.score_all) if g is not None else []) if t >= (self.alive_since or 0)
                for m in [re.search(r"\d[\d,]*\.?\d*", text)] if m]
        return max(vals) if vals else None

    def note_cmd(self, cmd):
        """Count what this attempt played (verb + key; waits and start taps left out) for the attempt memory."""
        for part in re.split(r"[;|]", re.sub(r"^\[[\w+]+\]\s*", "", cmd or "")):
            w = part.split()
            if not w or w[0] in ("wait", "skip", "continue", "none"):
                continue
            key = " ".join(w[:2]) if w[0] in ("hold", "tap", "press", "key") else w[0]
            if key not in ("tap Space", "tap Enter"):
                self.ops[key] += 1

    def remember(self, arm, survived, score=None):
        """Memory shown to the planner and the actor: what each recent attempt did and how long it lasted."""
        top = ", ".join(f"{k} x{n}" for k, n in self.ops.most_common(3)) or "nothing much"
        self.attempts.append(dict(n=len(self.attempts) + 1, arm=arm, secs=round(survived, 1), ops=top, score=score))
        best = max(self.attempts, key=lambda a: a["secs"])
        rows = [f"  #{a['n']} ({a['arm']}): survived {a['secs']}s" + (f", score {a['score']:g}" if a['score'] is not None else "")
                + f", mostly {a['ops']}" for a in self.attempts[-8:]]
        C.MEMORY = ("Earlier attempts in this game (survival time is the progress measure):" + chr(10) + chr(10).join(rows) + chr(10)
                    + f"Best so far: #{best['n']} ({best['secs']}s). Do more of what the best attempt did and change what the short attempts did.")

    def on_death(self, survived):
        score = self.attempt_score()
        if self.arm == "code" and not self.used_policy:        # no policy ran: the general agent played, do not credit "code"
            self.duds["code"] += 1
            log(f"[attempt] arm=code had no working policy, survived {survived:.1f}s (not counted)")
            self.remember("general", survived, score)
            return
        self.remember(self.arm, survived, score)
        self.stats[self.arm].append((round(survived, 1), score))
        rewards, use_score = self._rewards()
        summary = {a: f"{len(v)}x mean {sum(v) / len(v):.1f}" for a, v in rewards.items() if v}
        if self.arm == "code" and self.code:
            self.history.append((self.code, round(survived, 1), self.policy))
            note(f"a policy played an attempt: survived {survived:.1f} s, score {score}")
            note_file(self.files.get(self.code), f"attempt {len(self.attempts)}: survived {survived:.1f}s score={score}"
                      + (f" idle={100 * sum(self.pol_recent) / len(self.pol_recent):.0f}%" if self.pol_recent else ""))
        self.last_share = sum(self.pol_recent) / len(self.pol_recent) if self.pol_recent else None
        idle = f" idle={100 * self.last_share:.0f}%" if self.last_share is not None else ""
        log(f"[attempt] arm={self.arm} survived {survived:.1f}s score={score}{idle} | reward={'score' if use_score else 'survival'} {summary}")
        if self.arm == "code" and self.candidate is None and self.fails < 3:
            self.want_rewrite = True

    # -- policy versions --------------------------------------------------------------------------------
    def _span(self, t0):
        """First and last number the planner read as the score from game time t0 on (None, None when it read none). score_all is the list of every reading."""
        g = self.base.general
        vals = []
        for t, text in (list(g.score_all) if g is not None else []):
            m = re.search(r"\d[\d,]*\.?\d*", text) if t >= t0 else None
            if m:
                try:
                    vals.append(float(m.group(0).replace(",", "")))
                except ValueError:
                    pass
        return (vals[0], vals[-1]) if vals else (None, None)

    def _kpi(self, v, now):
        """One line on how a policy version did: steps, share of steps that pressed nothing, its most used outputs, the score readings during its life."""
        a, b = self._span(v["t0"])
        top = ", ".join(f"{'+'.join(k) or 'nothing'} x{n}" for k, n in v["outs"].most_common(3))
        ms = f", {v.get('ms', 0.0) / max(1, v['steps']):.0f} ms per step" if v.get("ms") else ""
        return (f"ran {v['steps']} steps over {now - v['t0']:.0f} s{ms}, pressed nothing in {100 * v['idle'] / max(1, v['steps']):.0f}% of them, most used: {top or 'n/a'}; "
                + (f"score readings {a:g} -> {b:g}" if a is not None else "no score readings"))

    def _install(self, code, fn, el):
        """Play this policy now; the one it replaces goes to the version list with its numbers."""
        if self.cur is not None:
            old = self.cur
            old["end"] = el
            self.versions = (self.versions + [old])[-6:]
            note_file(self.files.get(old["code"]), "retired: " + self._kpi(old, el))
        self.policy, self.code = fn, code
        self.cur = dict(code=code, fn=fn, t0=el, steps=0, idle=0, outs=collections.Counter())
        self.pol_recent.clear(); self.ledger_of = fn

    def _rollback(self, el):
        """The new policy presses nothing: bring back the earlier version that did best (most steps with keys pressed, then the highest last score reading)."""
        good = [v for v in self.versions if v["steps"] >= IDLE_MIN_STEPS and v["idle"] < 0.5 * v["steps"]]
        if not good:
            return False
        best = max(good, key=lambda v: (self._span(v["t0"])[1] or 0, v["steps"]))
        log(f"[policy rollback] back to the version written at {best['t0']:.0f} s: " + self._kpi(best, best.get("end", el)))
        self._install(best["code"], best["fn"], el)
        return True

    # -- policy writing ---------------------------------------------------------------------------------
    def _brief(self, info):
        return f"Game: {info.get('title') or 'unknown'}\nBrief: {info.get('description')}\nControls: {info.get('controls')}"

    def _request(self, info, img, scn):
        text = [self._brief(info)]
        if self.history and self.ask_kind not in ("periodic", "idle"):
            code, secs, _ = max(self.history, key=lambda h: h[1])
            last = self.history[-1][1]
            text.append(f"Your best policy so far ran {secs} s before the attempt ended (the last attempt ran {last} s, "
                        f"{len(self.history)} attempts). The best one was:" + chr(10) + "```python" + chr(10) + code + chr(10) + "```")
            text.append("Write an improved version: fix what likely went wrong (wrong blob chosen as the player, wrong direction, too slow to avoid hazards).")
        elif self.ask_kind in ("periodic", "idle") and self.code:        # a rewrite of the running policy (found idle, or on the timer)
            text.append("The policy running now is:" + chr(10) + "```python" + chr(10) + self.code + chr(10) + "```")
        else:
            text.append("Write the policy now.")
        if self.cur is not None and self.ask_kind in ("periodic", "idle"):
            now = self.last_el
            text.append("HOW YOUR RUNNING POLICY DID: " + self._kpi(self.cur, now))
            if self.versions:
                text.append("EARLIER VERSIONS (oldest first):" + chr(10) + chr(10).join(f"  v{i + 1}: " + self._kpi(v, v.get("end", now)) for i, v in enumerate(self.versions[-4:])))
            text.append("Rewrite the policy. If the score rose while it played, keep its logic and fix only what is wrong; if it pressed nothing or the score did not move, change how it finds the player and the targets.")
        share = sum(self.pol_recent) / len(self.pol_recent) if self.idle_asked and self.pol_recent else self.last_share
        if share is not None and share >= IDLE_MAX:
            text.append(f"The policy pressed no key in {100 * share:.0f}% of its steps: it did not find the player or a target. "
                        "Pick the player by what it does (it moves when keys are pressed) or by size and position, and always return some key.")
        small = img.copy(); small.thumbnail((768, 480))
        end = None
        if self.history and self.last_img is not None:
            end = self.last_img.copy(); end.thumbnail((768, 480))
        FILES["el"], FILES["kind"] = self.last_el, self.ask_kind
        FILES["restart"] = self._restart_screen()
        return self.pool.submit(W.write_policy, (chr(10) * 2).join(text), small, list(self.trace), 3, end, full=img.copy())

    def _poll(self):
        if self.pending is not None and self.pending.done():
            try:
                code, fn, tries = self.pending.result()
                self.files[code] = save_policy(code, f"{self.ask_kind}, accepted after {tries + 1} tries, game time {self.last_el:.0f} s")
                if self.policy is None or self.ask_kind in ("idle", "periodic"):      # first, idle replacement or periodic rewrite: play it now
                    self._install(code, fn, self.last_el)
                    self.idle_asked = False
                else:
                    self.candidate = (code, fn)                 # played for one attempt as a trial, then the best is kept
                self.errors, self.fails = 0, 0
                log(f"[new policy #{len(self.history) + 1}, accepted after {tries + 1} tries -> {getattr(self.files[code], 'name', 'not saved')}]\n{code}\n")
            except W.NotPlaying:
                FILES["menu_waits"] = FILES.get("menu_waits", 0) + 1
                self.want_rewrite, self.retry_at = True, self.last_el + W.MENU_RETRY_S
                log(f"[policy put off {FILES['menu_waits']}/{W.MENU_WAITS_MAX}] no player on the test frames: the game has not started, the general agent plays on")
            except Exception as e:
                self.fails += 1
                log(f"[policy rejected, {self.fails} in a row] {repr(e)[:200]}")
            self.pending = None

    # -- Agent API --------------------------------------------------------------------------------------
    def step(self, obs, tools):
        info = obs.info
        key = info.get("game_id"), info.get("description")
        if key != self.key:
            self.reset_game(); self.key = key; self.want_rewrite = True
            FILES["game"] = re.sub(r"[^A-Za-z0-9]+", "_", str(info.get("game_id") or "game"))[:30]; FILES["n"] = 0; FILES["menu_waits"] = 0
        img = Image.open(io.BytesIO(obs.image)).convert("RGB")
        el = obs.elapsed_s
        self.last_el = el
        alive = self._alive(img, el)
        if SCREENS and (el - self.screen_t >= SCREEN_EVERY_S or (self.big_change >= WAKE_SHARE and el - self.screen_t >= 1.0)):
            if self._note_screen(img, el):
                self.screen_t = el
        self._poll()
        dt = None if self.prev_t is None else el - self.prev_t
        scn = S.analyze(img, self.prev_scene, dt) if alive else None
        if alive:
            self.prev_scene, self.prev_t = scn, el
            self.last_img = img
            scn["_keys"] = list(self.last_keys)                       # what was held on the step before this scene: the perception check wants to know if keys were pressed
            if "_small" not in scn:                                   # recorded pixels for the self-check and the perception review (scene2 sets its own)
                scn["_small"] = np.asarray(img.resize((max(1, scn["w"] // 4), max(1, scn["h"] // 4))), dtype=np.uint8)
            self.trace = (self.trace + [{k: v for k, v in scn.items() if k not in ("_cand", "_g")}])[-60:]        # the tracker's candidates and grey picture stay with prev_scene only
            wants = "code" in ARMS and (self.arm == "code" or self.policy is None) and self.eligible()
            if (POLICY_EVERY_S > 0 and self.policy is not None and self.arm == "code" and not self.want_rewrite and self.pending is None
                    and self.written_t is not None and el - self.written_t >= POLICY_EVERY_S and self.fails < 3):
                self.want_rewrite = True                          # the periodic rewrite: from the current screen and the numbers of the running policy
                self.periodic = True
            if wants and self.want_rewrite and self.pending is None and self.candidate is None and el - self.alive_since >= SETTLE_S and el >= self.retry_at:
                self.want_rewrite = False
                self.ask_kind = "first" if self.policy is None else "idle" if self.idle_asked else "periodic" if self.periodic else "after_death"
                self.periodic, self.written_t = False, el
                self.pending = self._request(info, img, scn)
        else:
            self.prev_scene, self.prev_t = None, None
        if (not alive and FAST_RESTART and self.arm == "code" and self.policy is not None and self.restart_tries < RESTART_TRIES and self.eligible()
                and restart_key(getattr(self.base.general, "game_model", {}).get("START"))):
            key = restart_key(self.base.general.game_model.get("START"))
            press = el - self.restart_t >= RESTART_GAP_S
            if press:
                self.restart_t, self.restart_tries, self.restarts = el, self.restart_tries + 1, self.restarts + 1
                if self.restarts == 1:
                    log(f"[restart] the controller presses {key} itself after a death (the coach's START line), {RESTART_TRIES} tries, then the general agent")
            a = Action("sequence", {"steps": [{"keys": [key] if press else [], "duration_ms": 200}]})
            a.meta = {"arm": "code", "mode": "restart", "cmd": f"tap {key}" if press else "wait", "notes": "", "reply": "", "frozen": 0}
            return a
        if alive and self.arm == "idle":                      # baseline: press nothing while the game runs
            a = Action("sequence", {"steps": [{"keys": [], "duration_ms": 200}]})
            a.meta = {"arm": "idle", "mode": "idle", "cmd": "none", "notes": "", "reply": "", "frozen": 0}
            return a
        if alive and self.arm == "code" and self.policy is not None and self.eligible():
            try:
                t_pol = time.perf_counter()
                self.pstate.pop("seen", None)
                out = self.policy(_view(PA.PolicyScene(scn["w"], scn["h"], [], el - self.alive_since, rgb=lambda: np.asarray(img, dtype=np.uint8), state=self.pstate, lib=self.lib,
                                                        past=lambda k, fr=self.prev_frames: np.asarray(fr[-k], dtype=np.uint8) if len(fr) >= k else None)))
                t_pol = time.perf_counter() - t_pol
                ho = handoff_reason(out)
                if ho is not None:
                    raise Handoff(ho)
                keys, buttons, aim = parse_out(out, scn["w"], scn["h"])
                self.last_keys = keys
                self.lib.keys = list(keys)
                self.used_policy = True
                if self.ledger_of is not self.policy:                       # a different policy: its own ledger
                    self.pol_recent.clear(); self.ledger_of = self.policy
                    self.pstate.clear()
                    if self.cur is None or self.cur["fn"] is not self.policy:      # a policy that did not come through _install (the best one of an attempt start)
                        self._install(self.code, self.policy, el)
                none = 0 if (keys or buttons or aim) else 1
                self.pol_recent.append(none)
                self.cur["steps"] += 1; self.cur["ms"] = self.cur.get("ms", 0.0) + 1000 * t_pol; self.cur["idle"] += none; self.cur["outs"][tuple(keys + [b.title() + "Mouse" for b in buttons])] += 1
                if (len(self.pol_recent) >= IDLE_MIN_STEPS and sum(self.pol_recent) >= IDLE_MAX * len(self.pol_recent) and not self.idle_asked
                        and self.pending is None and self.candidate is None and self.fails < 3 and self.idle_rewrites < 3):
                    log(f"[policy idle] it pressed nothing in {sum(self.pol_recent)} of its last {len(self.pol_recent)} steps")
                    if not self._rollback(el):
                        self.idle_rewrites += 1
                        self.idle_asked, self.want_rewrite = True, True       # rewrite now, from this frame, not after the attempt ends
                cmd = "hold " + "+".join(keys + [b.title() + "Mouse" for b in buttons]) + (f" @{aim[0]},{aim[1]}" if aim else "") if (keys or buttons or aim) else "none"
                self.note_cmd(cmd)
                self.cmds.append(cmd)
                step = {"keys": keys, "buttons": buttons, "duration_ms": 200}
                if aim:
                    step["x"], step["y"] = aim
                a = Action("sequence", {"steps": [step]})
                a.meta = {"arm": "code", "mode": "code", "cmd": cmd, "notes": (self.code or "")[:300], "reply": "", "frozen": 0, "policy": getattr(self.files.get(self.code), "name", None)}
                return a
            except Handoff:
                pass                                            # this step goes to the general agent
            except Exception as e:
                self.errors += 1
                if self.errors in (1, 20):
                    log(f"[policy error] {repr(e)[:160]}")
        a = self.base.step(obs, tools)
        m = getattr(a, "meta", None) or {}
        if self.alive:
            self.note_cmd(str(m.get("cmd") or ""))
        m["arm"] = self.arm
        a.meta = m
        return a
