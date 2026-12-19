"""The controller: the model WRITES a control function policy(scene) from the last 30 seconds of play, and it steers on the CPU every 0.2 s.

    python play.py --game off_line --agent agent_code.py --minutes 3

Loop (lv/code_write.py writes the code, this file plays it):
  * the general agent (agent_lv: starts games, handles menus, plays when there is no policy) plays the first 30 s of game play;
  * then the model looks at pictures from the last 30 s, makes a plan, writes policy(scene) with numpy / cv2, tests it on those pictures and corrects it (at most 3 times);
  * the policy plays; every 30 s of play it is rewritten from the newest pictures and how the running one did;
  * a big scene change (a new level, a menu, a death: the threshold is learned from the game's own screens) hands the controls back to the general agent;
    after a few seconds of new pictures the model reviews the code against them and writes it again.
"""
import collections, io, json, os, re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from agent_lv import Agent as BaseAgent  # noqa: E402  (general agent: starts games, handles menus)
from gga.protocol import Action  # noqa: E402
from lv import code_io as IO  # noqa: E402   (model calls and the run folder; tests patch them there)
from lv import code_write as W  # noqa: E402  (the policy writer)
from lv import core as C  # noqa: E402
from lv import objects as OBJ  # noqa: E402
from lv import judge as J  # noqa: E402   (the background helper thread: the screen ledger runs on it)
from lv import policy_api as PA  # noqa: E402
from lv.code_check import handoff_reason, parse_out  # noqa: E402
from lv.code_io import FILES, NEEDS_RESTART, log, parse_screen, save_policy  # noqa: E402

MIN_ATTEMPT_S = 2.0       # an attempt shorter than this is ignored
POLICY_EVERY_S = float(os.environ.get("GGA_POLICY_EVERY", 30))     # seconds of play before the first write and between two writes; 0 = never write
FRAMES_MIN = 15           # a write needs at least this many recorded steps
BUFFER_STEPS = 160        # about 30 s of steps (0.2 s each) are kept as jpeg bytes for the writer
KIND = os.environ.get("GGA_CODE_KIND", "hostile")   # where the written controller may play: 'hostile' = only games the coach calls hostile real-time (standing still gets you hurt) ; 'any' = every game
SCREENS = os.environ.get("GGA_SCREENS", "1") == "1"   # a background call sorts the screen (playing / menu / death / settings / dialog) into screens.jsonl: it also stops the alive check on a menu with a moving background
TRACE_MAX, TRACE_FRAMES = 400, 80          # notes / pictures kept per game in policy_trace/ (what the policy did, for review after the run)
TRACE_SAMPLE_EVERY, TRACE_SPECIAL, TRACE_NOTES_FIRST = 50, 5, 20    # one sample every N policy steps; first N errors / hand-offs kept; first N scene.log notes kept, later ones only on sample steps
MATCH_BANK = 40          # ledger pictures kept per class (playing / not playing)
MATCH_MIN_BANK = 3       # pictures needed in each class before matching decides
MATCH_RATIO = 0.8        # a class must be this much closer (distance ratio) than the other to decide
SCREEN_EVERY_S = float(os.environ.get("GGA_SCREEN_EVERY", 4))   # seconds between two looks (sooner when the screen changes a lot); one job at a time, a busy helper skips it
SCREEN_FRESH_S = 8.0      # the newest screen record counts for this long
WAKE_MAX = float(os.environ.get("GGA_WAKE_SHARE", 0.35))   # a scene change = the share of the (80x50) screen whose brightness jumped between two steps. The threshold is learned in WAKE_MIN .. WAKE_MAX
WAKE_MIN = 0.12
WAKE_COOLDOWN_S = 15.0    # no second wake this soon after one
WAKE_SETTLE_S = 4.0       # seconds of play on the new scene before the review is written
FAST_RESTART = os.environ.get("GGA_FAST_RESTART", "1") == "1"      # after a death the controller presses the coach's START key itself (no model call) a few times before the general agent takes over
RESTART_TRIES = 3         # scripted restart presses before the general agent is asked
RESTART_GAP_S = 1.0       # seconds between two of them
SETTLE_S = 1.5            # a write only starts this far into a running attempt (not on a title screen)
STATUS_EVERY_S = 30.0     # one [controller] status line this often (game seconds): why the policy does or does not play


def small_grey(img):
    return np.asarray(img.convert("L").resize((64, 40), Image.BOX), dtype=np.float32)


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


TRACE_COLOURS = [(255, 0, 255), (0, 255, 255), (80, 255, 0), (255, 60, 60), (255, 200, 0), (120, 120, 255)]


def painted(img, items, objs=None):
    """The picture (640x400) with each (label, mask) painted in its own colour and a legend with the pixel counts below it, and the numbered objects (lv/objects.py) boxed.
    Small masks are thickened so they stay visible."""
    base = np.array(img.convert("RGB").resize((640, 400)))
    lines = []
    for i, (label, m) in enumerate(items[:6]):
        m = np.asarray(m, dtype=bool)
        n = int(m.sum())
        lines.append((f"{label[:70]}: {n} px" + ("  EMPTY" if not n else ""), TRACE_COLOURS[i]))
        if n:
            small = np.array(Image.fromarray(m.astype(np.uint8) * 255).resize((640, 400), Image.NEAREST)) > 0
            if small.sum() < 0.02 * small.size:
                small = np.array(Image.fromarray(small.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(7))) > 0
            base[small] = TRACE_COLOURS[i]
    out = Image.new("RGB", (640, 400 + 14 * len(lines)), (25, 25, 25))
    out.paste(OBJ.draw(Image.fromarray(base), objs, 1) if objs else Image.fromarray(base), (0, 0))
    d = ImageDraw.Draw(out)
    for i, (t, c) in enumerate(lines):
        d.text((4, 402 + 14 * i), t, fill=c)
    return out


class Agent:
    def __init__(self):
        self.base = BaseAgent()
        self.pool = ThreadPoolExecutor(1)
        self.reset_game()

    def reset_game(self):
        self.key = None
        self.policy, self.code, self.cur = None, None, None      # cur: how the running policy did {t0, steps, idle, outs}
        self.pending, self.fails, self.errors = None, 0, 0       # the write in flight (a future), writes that failed in a row, errors of the running policy
        self.kind, self.files = "first", {}                      # why the running write was asked (first / periodic / wake); files: policy code -> the .py it was saved to
        self.buf = collections.deque(maxlen=BUFFER_STEPS)        # (game seconds, jpeg bytes) of recent steps that were playing
        self.played_s, self.written_at = 0.0, 0.0                # seconds of play so far; played_s when the last write was asked
        self.last_el = 0.0
        self.suspended, self.review_after, self.wake_t = False, 0.0, -1e9    # the general agent plays until the review of the code is written
        self.changes = collections.deque(maxlen=300)             # scene change per playing step
        self.recent = collections.deque(maxlen=60)               # (game seconds, scene change) of the last ~12 s
        self.stop_changes = collections.deque(maxlen=20)         # the biggest change just before the ledger saw a menu / death / settings screen
        self.prev_gray, self.motion = None, []
        self.alive, self.alive_since, self.static_n = False, None, 0
        self.big_change = 0.0
        self.frames, self.prev_frames = collections.deque(maxlen=4), []
        self.screens, self.screen_t, self.screen_id, self.screen_kind = [], -1e9, 0, None     # the screen ledger (kept in memory: kind, note, button)
        self.bank = {"play": collections.deque(maxlen=MATCH_BANK), "stop": collections.deque(maxlen=MATCH_BANK)}     # small grey pictures the ledger labelled: playing / not playing
        self.look = None                       # what the newest frame looks like by matching the banks: "play", "stop" or None (unsure)
        self.screen_stop = False               # the ledger says the game is not running (menu, death, settings, dialog)
        self.restart_tries, self.restart_t, self.restarts = 0, -1e9, 0     # scripted restarts: presses since the screen last moved, time of the last one, total
        self.pstate = {}                       # scene.state of the running policy
        self.trace_n, self.trace_frames, self.trace_notes, self.handoffs = 0, 0, 0, 0      # records / pictures / explicit scene.log notes kept in policy_trace/ so far
        self.cmds = collections.deque(maxlen=8)      # the last inputs played
        self.gate_latched = None               # eligible()'s first real answer, kept for the whole game
        self.gate_seen = None                  # the last answer of eligible() that was logged
        self.blocked_why, self.asked_t, self.status_t, self.policy_steps = None, 0.0, -1e9, 0     # last reason a due write did not start (logged on change), when the running write was asked, last status line, steps the policy played
        self.used_policy = False
        self.endings = []                      # how the last runs the controller played ended: pictures from just before the end + the code's last keys and debug note (shown to the next write once)
        self.attempts, self.ops = [], collections.Counter()   # memory for the general agent: one record per finished attempt
        C.MEMORY = ""

    def eligible(self):
        """May the controller play this game? With GGA_CODE_KIND=hostile only when the coach's THREAT line says hostile and the pace is "fast"; until the coach has spoken the general agent plays.
        The first answer once THREAT and a known pace exist is kept for the whole game, because the pace label flips between cards."""
        if KIND == "any":
            return True
        if self.gate_latched is not None:
            return self.gate_latched
        g = self.base.general
        gm = getattr(g, "game_model", None) or {}
        pace = getattr(getattr(g, "nt", None), "pace", "unknown")
        ok = str(gm.get("THREAT", "")).lower().startswith("hostile") and pace == "fast"
        if gm.get("THREAT") and pace != "unknown":
            self.gate_latched = ok
        if ok != self.gate_seen and gm.get("THREAT"):
            self.gate_seen = ok
            log(f"[controller] {'on' if ok else 'off'}: coach says THREAT {str(gm.get('THREAT'))[:60]!r}, pace {pace}")
        return ok

    def _objects_of(self, img):
        """Numbered objects of the (640x400) picture, with whether each stays or moved since the previous step's frame."""
        objs = OBJ.find(np.array(img.convert("RGB").resize((640, 400))))
        if self.prev_frames:
            prev = OBJ.find(np.array(Image.fromarray(np.asarray(self.prev_frames[-1], dtype=np.uint8)).resize((640, 400))))
            OBJ.link(objs, prev, 640)
        return objs

    def _note_policy(self, el, img, why, text, frame, scene=None, masks=None):
        """Keep a note (and the picture) of what the running policy did, in policy_trace/ next to the logs, so a run can be reviewed later: why is "sample" (every Nth step),
        "error", "handoff" or "policy" (scene.log from the policy's own code, thinned out). A kept picture has the masks of this step painted on it (every scene.color_mask call, plus the masks=
        the policy passed to scene.log) with the pixel counts written under it. Never raises."""
        try:
            if self.trace_n >= TRACE_MAX:
                return
            if why == "policy":
                self.trace_notes += 1
                if self.trace_notes > TRACE_NOTES_FIRST and self.policy_steps % TRACE_SAMPLE_EVERY:
                    return
            d = IO.LOG.parent / "policy_trace"
            d.mkdir(exist_ok=True)
            rec = {"t": round(el, 1), "step": self.policy_steps, "why": why, "policy": getattr(self.files.get(self.code), "name", None), "text": text, "last_cmd": self.cmds[-1] if self.cmds else None}
            if frame and self.trace_frames < TRACE_FRAMES:
                name = f"{self.trace_n:04d}.jpg"
                items = (scene.seen_masks() if scene is not None else []) + list((masks or {}).items())
                objs = self._objects_of(img)
                painted(img, items, objs).save(d / name, quality=80)
                rec["objects"] = [OBJ.line(o) for o in objs]      # positions and sizes in pixels of the 640x400 picture
                rec["masks"] = [f"{label}: {int(np.asarray(m).sum())} px" for label, m in items[:12]]
                rec["frame"] = name
                self.trace_frames += 1
            self.trace_n += 1
            with (d / "trace.jsonl").open("a", encoding="utf8") as f:
                f.write(json.dumps(rec) + "\n")
        except Exception:
            pass

    # -- is the game running? ---------------------------------------------------------------------------
    def _screen_stops(self, el):
        """True while the newest, fresh screen record says the game is not running. Pixels alone cannot tell a menu with a moving background from play."""
        r = self.screens[-1] if self.screens else None
        stop = r is not None and r["kind"] in NEEDS_RESTART and el - r["t"] <= SCREEN_FRESH_S
        if stop != self.screen_stop:
            self.screen_stop = stop
            log(f"[screen] {'not playing' if stop else 'playing'} at {el:.0f} s by the screen record ({r['kind'] if r else 'none'}), whatever the pixels do")
        return stop

    def _match(self, img, el):
        """Compare the frame with the ledger's pictures (one against many): "stop" when it is clearly closer to the not-playing ones (menu, death, settings, dialog), "play" when clearly
        closer to the playing ones, None when a bank is too small or neither is clearly closer. Motion alone cannot tell a quiet play screen from a menu."""
        look = None
        if min(len(b) for b in self.bank.values()) >= MATCH_MIN_BANK:
            g = small_grey(img)
            d = {k: min(float(np.abs(g - r).mean()) for r in b) for k, b in self.bank.items()}
            if d["stop"] < MATCH_RATIO * d["play"]:
                look = "stop"
            elif d["play"] < MATCH_RATIO * d["stop"]:
                look = "play"
        if look != self.look:
            self.look = look
            log(f"[match] the frame at {el:.0f} s looks like {'a not-playing screen' if look == 'stop' else 'play' if look == 'play' else 'neither (unsure)'}")
        return look

    def _alive(self, img, el):
        gray = np.asarray(img.convert("L").resize((80, 50)), dtype=np.float32)
        diff = 0.0 if self.prev_gray is None else float(np.abs(gray - self.prev_gray).mean())
        self.big_change = 0.0 if self.prev_gray is None else float((np.abs(gray - self.prev_gray) > 40).mean())      # share of the screen that jumped: a scene change, not sprites moving
        self.prev_gray = gray
        self.prev_frames = list(self.frames)               # the 4 frames before this one, for scene.past_rgb / scene.diff
        self.frames.append(img)
        self.recent.append((el, self.big_change))
        self.motion = (self.motion + [diff > 0.35])[-4:]
        stops, look = self._screen_stops(el), self._match(img, el)
        moving = (look == "play") or (look is None and sum(self.motion) >= 2 and not stops)      # a clear match decides; else motion and the ledger
        if moving:
            self.static_n = 0
            if not self.alive:
                self.alive, self.alive_since = True, el
                self.restart_tries, self.ops, self.used_policy = 0, collections.Counter(), False
        else:
            self.static_n += 1
            if self.alive and self.static_n >= 6:          # ~1.2 s without motion: the attempt ended
                survived = el - self.alive_since - 1.2
                self.alive = False
                if survived >= MIN_ATTEMPT_S:          # shorter blips are screen flicker, not attempts
                    self.on_death(survived)
        return self.alive

    # -- the screen ledger ------------------------------------------------------------------------------
    def _note_screen(self, img, el):
        """Queue one look at the screen on the helper thread; the answer goes to screens.jsonl. Returns whether a job was queued."""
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
            if rec["kind"] in NEEDS_RESTART and self.screen_kind == "playing":      # a labelled scene change: how big was the jump that led here?
                peak = max([c for t, c in self.recent if el - 8 <= t <= el] or [0.0])
                if peak >= WAKE_MIN:
                    self.stop_changes.append(peak)
            self.bank["play" if rec["kind"] == "playing" else "stop"].append(small_grey(thumb))
            self.screens = (self.screens + [rec])[-40:]
            if rec["kind"] != self.screen_kind:
                self.screen_kind = rec["kind"]
                log(f"[screen] {rec['kind']} at {el:.0f} s: {rec['note']}" + (f" | button ~({rec['button'][0]:.0f}%, {rec['button'][1]:.0f}%)" if rec["button"] else ""))
        return J.submit_job("screens", lambda: IO.screen_line(thumb), done, max_age=10.0)

    def wake_threshold(self):
        """What counts as a scene change in this game: above what the playing screen does (2.5 times its 95th percentile of change) and, once the ledger has seen
        menu / death / settings screens, not above 0.7 of the usual jump that led to them. Always between WAKE_MIN and WAKE_MAX."""
        h = sorted(self.changes)
        p95 = h[int(0.95 * (len(h) - 1))] if len(h) >= 30 else 0.0
        thr = min(WAKE_MAX, max(WAKE_MIN, 2.5 * p95)) if len(h) >= 30 else WAKE_MAX      # until the game's own level is known only a huge jump wakes the policy
        if self.stop_changes:
            s = sorted(self.stop_changes)
            thr = min(thr, max(WAKE_MIN, 2 * p95, 0.7 * s[len(s) // 2]))
        return thr

    # -- memory for the general agent -------------------------------------------------------------------
    def _span(self, t0):
        """(first, last, largest) number the planner read as the score from game time t0 on (None x3 when it read none)."""
        g = self.base.general
        vals = []
        for t, text in (list(g.score_all) if g is not None else []):
            m = re.search(r"\d[\d,]*\.?\d*", text) if t >= t0 else None
            if m:
                try:
                    vals.append(float(m.group(0).replace(",", "")))
                except ValueError:
                    pass
        return (vals[0], vals[-1], max(vals)) if vals else (None, None, None)

    def note_cmd(self, cmd):
        """Count what this attempt played (verb + key; waits and start taps left out) for the attempt memory."""
        for part in re.split(r"[;|]", re.sub(r"^\[[\w+]+\]\s*", "", cmd or "")):
            w = part.split()
            if not w or w[0] in ("wait", "skip", "continue", "none"):
                continue
            key = " ".join(w[:2]) if w[0] in ("hold", "tap", "press", "key") else w[0]
            if key not in ("tap Space", "tap Enter"):
                self.ops[key] += 1

    def on_death(self, survived):
        """An attempt ended: add it to the memory shown to the planner and the actor."""
        score, who = self._span(self.alive_since or 0)[2], ("controller" if self.used_policy else "general")
        top = ", ".join(f"{k} x{n}" for k, n in self.ops.most_common(3)) or "nothing much"
        self.attempts.append(dict(n=len(self.attempts) + 1, arm=who, secs=round(survived, 1), ops=top, score=score))
        best = max(self.attempts, key=lambda a: a["secs"])
        rows = [f"  #{a['n']} ({a['arm']}): survived {a['secs']}s" + (f", score {a['score']:g}" if a['score'] is not None else "") + f", mostly {a['ops']}" for a in self.attempts[-8:]]
        C.MEMORY = ("Earlier attempts in this game (survival time is the progress measure):" + chr(10) + chr(10).join(rows) + chr(10)
                    + f"Best so far: #{best['n']} ({best['secs']}s). Do more of what the best attempt did and change what the short attempts did.")
        log(f"[attempt] {who} survived {survived:.1f}s score={score}")
        if self.used_policy and len(self.buf) >= 8:      # keep the moments before this end for the next write: it has to find out what killed the player
            tail = list(self.buf)[-16:]
            at = sorted({0, len(tail) // 3, 2 * len(tail) // 3, len(tail) - 1})
            dbg = str(self.pstate.get("debug", "none"))[:160]
            self.endings = (self.endings + [dict(secs=round(survived, 1), jpegs=[tail[i][1] for i in at],
                                                 note=f"Run {len(self.attempts)} lived {survived:.0f} s; the code's last keys were: {'; '.join(list(self.cmds)[-5:]) or 'none'}; its debug note at the end: {dbg}.")])[-3:]

    # -- writing ----------------------------------------------------------------------------------------
    def _kpi(self):
        """One line on how the running policy did: steps, share of steps that pressed nothing, its most used outputs, the score readings during its life."""
        v = self.cur
        a, b, _ = self._span(v["t0"])
        top = ", ".join(f"{'+'.join(k) or 'nothing'} x{n}" for k, n in v["outs"].most_common(3))
        return (f"ran {v['steps']} steps over {self.last_el - v['t0']:.0f} s, pressed nothing in {100 * v['idle'] / max(1, v['steps']):.0f}% of them, most used: {top or 'n/a'}; "
                + (f"score readings {a:g} -> {b:g}" if a is not None else "no score readings"))

    def _text(self, info):
        """What the writer is told: the game, its controls (the action space), what the coach found out, and how the running code did."""
        gm = getattr(self.base.general, "game_model", None) or {}
        text = [f"Game: {info.get('title') or 'unknown'}\nBrief: {info.get('description')}\nControls: {info.get('controls')}"]
        coach = [f"{k.title()}: {gm[k]}" for k in ("GAME", "CONTROLS", "OBJECTS", "EFFECTS", "MOTION", "AVOID") if gm.get(k)]
        if coach:
            text.append("What the coach found out about this game:" + chr(10) + chr(10).join(coach))
        if self.code and self.cur is not None:
            text.append("The policy running now is:" + chr(10) + "```python" + chr(10) + self.code + chr(10) + "```")
            text.append("HOW IT DID: " + self._kpi() + (chr(10) + "Its last decisions: " + "; ".join(self.cmds) if self.cmds else ""))
        if self.endings:
            lived = ", ".join(f"{a['secs']:g} s" for a in self.attempts[-6:])
            text.append(f"How long the last runs lived: {lived}. When several end at about the same second, one specific thing kills the player at that point: find out what it is from the pictures of the end, and make the code handle it.")
        if self.kind == "wake":
            text.append(f"The screen changed a lot at game time {self.wake_t:.0f} s (a new level, a menu, a death or another view); the general agent has played since. "
                        "The pictures below are from after the change. Check the code against them: does it still fit what is on the screen? Rewrite it if not.")
        elif self.code:
            text.append("Rewrite the policy. If the score rose while it played, keep its logic and fix only what is wrong; if it pressed nothing or the score did not move, change how it finds the player and the targets.")
        else:
            text.append("Write the policy now.")
        return (chr(10) * 2).join(text)

    def _status(self, el, alive):
        """One line every STATUS_EVERY_S: why the policy does or does not play. Read it first when a run shows no `code` steps."""
        if el - self.status_t < STATUS_EVERY_S:
            return
        self.status_t = el
        g = self.base.general
        gm = getattr(g, "game_model", None) or {}
        log(f"[controller] status at {el:.0f} s: policy={'yes' if self.policy else 'no'} (played {self.policy_steps} steps{', suspended after a scene change' if self.suspended else ''}), "
            f"game running={alive}, allowed={self.eligible()} (kind={KIND}, THREAT {str(gm.get('THREAT', 'not said yet'))[:40]!r}, pace {getattr(getattr(g, 'nt', None), 'pace', 'unknown')}), "
            f"seconds of play {self.played_s:.0f}, recorded steps {len(self.buf)}, write {'running for %.0f s' % (el - self.asked_t) if self.pending is not None else 'idle'}, failed writes in a row {self.fails}, policy errors {self.errors}")

    def _blocked(self, why):
        """Say once (until the reason changes) why a write that is due does not start."""
        if why != self.blocked_why:
            self.blocked_why = why
            if why:
                log(f"[controller] a write is due but not started: {why}")

    def _maybe_write(self, info, el):
        """Ask for a write when it is time: 30 s of play since the last one, or the review after a scene change."""
        if self.pending is not None:
            return
        if self.suspended:
            if self.played_s < self.review_after:
                return
            kind = "wake"
        elif POLICY_EVERY_S > 0 and self.played_s - self.written_at >= POLICY_EVERY_S:
            kind = "first" if self.policy is None else "periodic"
        else:
            return
        if self.fails >= 3:
            return self._blocked("it failed 3 times in a row, no more writes in this game")
        if not self.eligible():
            return self._blocked(f"the controller is not allowed in this game (GGA_CODE_KIND={KIND}: the coach has to say THREAT hostile and the pace must be real-time)")
        if len(self.buf) < FRAMES_MIN:
            return self._blocked(f"only {len(self.buf)} recorded steps of play (need {FRAMES_MIN})")
        if el - self.alive_since < SETTLE_S:
            return
        self._blocked(None)
        self.kind, self.written_at, self.asked_t = kind, self.played_s, el
        FILES["el"], FILES["kind"] = el, self.kind
        log(f"[write] asked ({self.kind}) at {el:.0f} s with {len(self.buf)} recorded steps")
        text, ends, self.endings = self._text(info), self.endings[-2:], []
        self.pending = self.pool.submit(W.write_policy, text, list(self.buf), ends)

    def _poll(self):
        if self.pending is None or not self.pending.done():
            return
        try:
            code, fn, used = self.pending.result()
            log(f"[write] finished after {self.last_el - self.asked_t:.0f} s of game time")
            self.files[code] = save_policy(code, f"{self.kind}, accepted after {used} correction(s), game time {self.last_el:.0f} s")
            self.policy, self.code = fn, code
            self.cur = dict(t0=self.last_el, steps=0, idle=0, outs=collections.Counter())
            self.pstate.clear()
            self.errors, self.fails = 0, 0
            log(f"[new policy, {self.kind}, {used} correction(s) -> {getattr(self.files[code], 'name', 'not saved')}]\n{code}\n")
        except Exception as e:
            self.fails += 1
            log(f"[policy rejected, {self.fails} in a row] after {self.last_el - self.asked_t:.0f} s: {repr(e)[:300]}" + (" (the old policy plays on)" if self.policy else " (the general agent keeps playing)"))
        self.pending, self.suspended = None, False          # the running policy (if any) plays again

    def _wake(self, el):
        """A big scene change while a policy plays: the general agent takes over, the code is reviewed on the new pictures."""
        thr = self.wake_threshold()
        if self.policy is None or self.suspended or el - self.wake_t < WAKE_COOLDOWN_S or self.big_change < thr:
            return
        self.wake_t, self.suspended = el, True
        self.review_after = self.played_s + WAKE_SETTLE_S
        self.buf.clear()
        log(f"[wake] scene change {self.big_change:.2f} (threshold {thr:.2f}) at {el:.0f} s: the general agent plays, the code is reviewed on the new pictures")

    # -- Agent API --------------------------------------------------------------------------------------
    def step(self, obs, tools):
        info = obs.info
        key = info.get("game_id"), info.get("description")
        if key != self.key:
            self.reset_game(); self.key = key
            FILES["game"] = re.sub(r"[^A-Za-z0-9]+", "_", str(info.get("game_id") or "game"))[:30]; FILES["n"] = 0
        img = Image.open(io.BytesIO(obs.image)).convert("RGB")
        el = obs.elapsed_s
        dt, self.last_el = min(1.0, max(0.0, el - self.last_el)), el
        alive = self._alive(img, el)
        if SCREENS and (el - self.screen_t >= SCREEN_EVERY_S or (self.big_change >= WAKE_MIN and el - self.screen_t >= 1.0)):
            if self._note_screen(img, el):
                self.screen_t = el
        self._poll()
        self._status(el, alive)
        if alive:
            self.changes.append(self.big_change)            # learned from every playing step (the first 30 s too), whoever plays
            self._wake(el)
            self.buf.append((el, obs.image))
            self.played_s += dt
            self._maybe_write(info, el)
        if (not alive and FAST_RESTART and self.policy is not None and self.restart_tries < RESTART_TRIES and self.eligible()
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
        if alive and self.policy is not None and not self.suspended and self.eligible():
            try:
                self.pstate.pop("debug", None)
                w, h = img.size
                scene = PA.PolicyScene(w, h, [], el - self.alive_since, rgb=lambda: np.asarray(img, dtype=np.uint8), state=self.pstate,
                                       past=lambda k, fr=self.prev_frames: np.asarray(fr[-k], dtype=np.uint8) if len(fr) >= k else None,
                                       sink=lambda text, fr, masks, el=el, img=img: self._note_policy(el, img, "policy", text, fr, scene, masks))
                out = self.policy(PA.PixelView(scene))
                ho = handoff_reason(out)
                if ho is not None:
                    raise Handoff(ho)
                keys, buttons, aim = parse_out(out, w, h)
                self.used_policy = True
                self.policy_steps += 1
                if self.policy_steps % TRACE_SAMPLE_EVERY == 1:
                    self._note_policy(el, img, "sample", f"keys {keys + buttons}" + (f" aim {aim}" if aim else "") + f"; debug {str(self.pstate.get('debug', 'none'))[:150]}", True, scene)
                pressed = keys + [b.title() + "Mouse" for b in buttons]
                self.cur["steps"] += 1; self.cur["idle"] += 0 if (keys or buttons or aim) else 1; self.cur["outs"][tuple(pressed)] += 1
                cmd = "hold " + "+".join(pressed) + (f" @{aim[0]},{aim[1]}" if aim else "") if (keys or buttons or aim) else "none"
                self.note_cmd(cmd)
                self.cmds.append(cmd)
                step = {"keys": keys, "buttons": buttons, "duration_ms": 200}
                if aim:
                    step["x"], step["y"] = aim
                a = Action("sequence", {"steps": [step]})
                a.meta = {"arm": "code", "mode": "code", "cmd": cmd, "notes": (self.code or "")[:300], "reply": "", "frozen": 0, "policy": getattr(self.files.get(self.code), "name", None)}
                return a
            except Handoff as e:
                self.handoffs += 1
                if self.handoffs <= TRACE_SPECIAL:
                    self._note_policy(el, img, "handoff", str(e), True, scene)         # this step goes to the general agent
            except Exception as e:
                self.errors += 1
                if self.errors <= TRACE_SPECIAL:
                    self._note_policy(el, img, "error", repr(e)[:250], True, scene)
                if self.errors <= 5 or self.errors % 50 == 0:
                    log(f"[policy error #{self.errors}] the policy raised on a live frame, that step went to the general agent: {repr(e)[:200]}")
        a = self.base.step(obs, tools)
        m = getattr(a, "meta", None) or {}
        if self.alive:
            self.note_cmd(str(m.get("cmd") or ""))
        m["arm"] = "code"
        a.meta = m
        return a
