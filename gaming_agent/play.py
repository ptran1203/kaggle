"""Minimal Windows-friendly runner (the official gga.runner needs Linux).

    python play.py --game off_line --agent agent.py --minutes 1

Plays one game in headless Chromium at 1600x1000: every 200 ms it screenshots the page,
hands an Observation to Agent.step (in a worker thread; the game never waits), and plays the
returned Action with the real keyboard/mouse. Writes runs/<stamp>_<game>/ with frames, steps.js
and viewer.html (open it in a browser to watch the replay). Not scored, not lockstep: close to,
but not identical with, the real evaluation timing.
"""
import argparse, functools, os, http.server, importlib.util, io, json, shutil, sys, threading, time, traceback, webbrowser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("GGA_ROOT") or HERE / "data")   # Kaggle: the competition input folder
sys.path.insert(0, str(DATA))
sys.path.insert(0, str(HERE))
from lv import envlog  # noqa: E402
envlog.install()          # records every GGA_* setting the agent reads (written to config.json at the end)
from gga.protocol import Action, Observation, tools as make_tools, validate, normalize_key  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scorer import Scorer  # noqa: E402
from playwright.sync_api import sync_playwright  # noqa: E402

W, H, FPS, TICK = 1600, 1000, 20, 0.2


def _gray(jpg):
    return np.asarray(Image.open(io.BytesIO(jpg)).convert("L").resize((160, 100)), dtype=np.int16)


def load_agent(path):
    spec = importlib.util.spec_from_file_location("user_agent", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Agent()


def serve(root):
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a, **k): pass
    handler = functools.partial(Quiet, directory=str(root))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def to_program(action, held_keys):
    """Action -> list of (keys, buttons, xy|None, duration_s). Single tools keep held_keys."""
    p, base = action.params, list(held_keys)
    t = action.tool
    if t == "sequence":
        return [(list(s.get("keys") or []), list(s.get("buttons") or []),
                 (s["x"], s["y"]) if s.get("x") is not None else None,
                 (s.get("duration_ms") / 1000 if s.get("duration_ms") is not None
                  else s.get("duration_frames", 0) / FPS)) for s in p["steps"]]
    xy = (p["x"], p["y"]) if "x" in p and t != "drag" else None
    if t == "click":
        return [(base, [], xy, 0.03), (base, [p.get("button") or "left"], xy, 0.08), (base, [], xy, 0)]
    if t == "move":
        return [(base, [], xy, 0)]
    if t == "drag":
        a, b = (p["x"], p["y"]), (p["x2"], p["y2"])
        n = 6
        mid = [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(1, n + 1)]
        btn = [p.get("button") or "left"]
        return ([(base, [], a, 0.03), (base, btn, a, p.get("hold_ms", 100) / 1000)]
                + [(base, btn, m, 0.05) for m in mid] + [(base, [], b, 0)])
    if t == "press_key":
        return [(base + [p["key"]], [], None, p.get("hold_ms", 100) / 1000), (base, [], None, 0)]
    if t == "hold_keys":
        return [(base + p["keys"], [], None, p["duration_ms"] / 1000), (base, [], None, 0)]
    if t == "key_down":
        return [(base + [p["key"]], [], None, 0)]
    if t == "key_up":
        return [([k for k in base if k != p["key"]], [], None, 0)]
    if t == "wait":
        return [([] if p.get("release_inputs") else base, [], None, p["duration_ms"] / 1000), (base, [], None, 0)]
    return None  # skip, scroll handled elsewhere


class Player:
    def __init__(self, page):
        self.page, self.keys, self.buttons, self.xy = page, set(), set(), None
        self.events = []            # [(due_wall, keys, buttons, xy)]

    def set_state(self, keys, buttons, xy):
        kb, ms = self.page.keyboard, self.page.mouse
        keys = {normalize_key(k) for k in keys}
        for k in self.keys - keys: kb.up(k)
        for k in keys - self.keys: kb.down(k)
        self.keys = keys
        if xy is not None:
            ms.move(xy[0], xy[1]); self.xy = xy
        for b in self.buttons - set(buttons): ms.up(button=b)
        for b in set(buttons) - self.buttons: ms.down(button=b)
        self.buttons = set(buttons)

    def start(self, program, now):
        if program and sum(d for *_, d in program) < 0.2:      # shorter than one tick: run it in place so short taps keep their length
            for keys, buttons, xy, dur in program:
                self.set_state(keys, buttons, xy)
                if dur > 0:
                    self.page.wait_for_timeout(dur * 1000)
            return
        self.events, t = [], now
        for keys, buttons, xy, dur in program:
            self.events.append((t, keys, buttons, xy)); t += dur

    def pump(self, now):
        while self.events and self.events[0][0] <= now:
            _, k, b, xy = self.events.pop(0)
            self.set_state(k, b, xy)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", required=True)
    ap.add_argument("--agent", default="agent.py")
    ap.add_argument("--minutes", type=float, default=1.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--headed", action="store_true", help="show the browser window (watch live)")
    ap.add_argument("--no-open", action="store_true", help="don't open viewer.html when finished")
    ap.add_argument("--start", default=None, help="local testing only: click or press once before the agent starts, e.g. click:799,616 or key:Space (the evaluation gives no such help)")
    ap.add_argument("--video", action="store_true", help="also record gameplay.webm (800x500)")
    ap.add_argument("--no-frames", action="store_true",
                    help="do not save frames/ and viewer.html (steps.js, result.json and score frames are still written)")
    ap.add_argument("--score-frames", action="store_true",
                    help="keep every scoring-tick screenshot (full size) in score/, to re-score by OCR later (rescore.py)")
    a = ap.parse_args()

    from lv.pool import find_game       # the competition games, then the test pool (GGA_POOL)
    g, assets = find_game(DATA, a.game, os.environ.get("GGA_POOL"))
    run = Path(a.out) if a.out else HERE / "runs" / f"{time.strftime('%Y%m%d_%H%M%S')}_{a.game}"
    run.mkdir(parents=True, exist_ok=True)
    if not a.no_frames:
        (run / "frames").mkdir(exist_ok=True)
    os.environ.setdefault("GGA_LOGDIR", str(run))     # the controller's logs, policies and screen ledger go into the run folder (as on Kaggle)
    agent = load_agent(a.agent)
    tool_specs = make_tools(W, H)
    srv = serve(assets)
    url = f"http://127.0.0.1:{srv.server_address[1]}/{g['entry']}"
    steps, last_action, pool, fut = [], {}, ThreadPoolExecutor(1), None
    aborted = None
    pending_obs_i = None

    with sync_playwright() as pw:
        cargs = ["--autoplay-policy=no-user-gesture-required"]
        if sys.platform.startswith("linux"):         # Kaggle: the official harness's Chromium flags
            from gga.browser import chromium_args
            cargs += chromium_args(not a.headed)
        br = pw.chromium.launch(headless=not a.headed, args=cargs)
        vid = {"record_video_dir": str(run / "video"), "record_video_size": {"width": 800, "height": 500}} if a.video else {}
        ctx = br.new_context(viewport={"width": W, "height": H}, **vid)
        if g.get("split") == "pool":
            from scorer import CANVAS_TEXT_HOOK
            ctx.add_init_script(CANVAS_TEXT_HOOK)         # test-pool games: records canvas texts so a score drawn on a canvas can be read
        page = ctx.new_page()
        page.goto(url)
        page.wait_for_timeout(1500)
        if a.start:
            kind, _, arg = a.start.partition(":")
            if kind == "click":
                page.mouse.click(*[int(v) for v in arg.split(",")])
            else:
                page.keyboard.press(arg)
            page.wait_for_timeout(1000)
        pl = Player(page)
        sc = Scorer(a.game, g.get("scoring"))
        t0 = time.time(); n = 0
        ndec, dec_modes = 0, {}                              # decisions so far, and by mode: written to live.json every second for the progress line of exp_run
        total = a.minutes * 60
        while True:
            now = time.time() - t0
            if now >= total:
                break
            _bk = sys.modules.get("lv.backend")
            if _bk is not None and _bk.ABORT:              # a model reply took longer than GGA_MAX_REPLY_S: stop, keep what was recorded
                aborted = _bk.ABORT[0]
                print("ABORT:", aborted, flush=True)
                break
            pl.pump(now)
            if n * TICK > now:                       # between ticks: keep pumping the program
                time.sleep(0.01); continue
            jpg = page.screenshot(type="jpeg", quality=70)
            elapsed = now
            if not a.no_frames:
                (run / "frames" / f"{n:05d}.jpg").write_bytes(
                    (lambda im: (lambda b: (im.save(b, "JPEG", quality=50), b.getvalue())[1])(io.BytesIO()))(
                        Image.open(io.BytesIO(jpg)).convert("RGB").resize((640, 400))))
            if n % 5 == 0:
                try:
                    (run / "live.json").write_text(json.dumps({"t": round(now, 1), "ticks": n, "decisions": ndec, "modes": dec_modes, "best": sc.best, "last": sc.last}))
                except OSError:
                    pass
                sc.update(page, jpg, now)
                if a.score_frames and a.game != "off_line":
                    (run / "score").mkdir(exist_ok=True)
                    (run / "score" / f"{n:05d}_{now:.2f}.jpg").write_bytes(jpg)
            rec = {"n": n, "t": round(elapsed, 2), "tool": None, "score": sc.best}
            if fut is not None and fut.done():
                try:
                    act = fut.result()
                    params = validate(act.tool, act.params, W, H)
                    steps[pending_obs_i].update(tool=act.tool, params=params, meta=act.meta or {})
                    steps[pending_obs_i]["lat"] = round(now - steps[pending_obs_i]["t"], 3)      # seconds from observation to action
                    ndec += 1
                    mode_name = (act.meta or {}).get("mode") or "?"
                    dec_modes[mode_name] = dec_modes.get(mode_name, 0) + 1
                    steps[pending_obs_i]["stale"] = round(float((np.abs(_gray(jpg) - handed) > 25).mean() * 100), 2)   # % of pixels that changed while the agent thought
                    prog = to_program(Action(act.tool, params), pl.keys) if act.tool != "scroll" else None
                    if act.tool == "scroll":
                        page.mouse.move(params["x"], params["y"]); page.mouse.wheel(params.get("dx", 0), params["dy"])
                    elif prog is not None:
                        pl.start(prog, now)
                    last_action = {"tool": act.tool, "ok": True, "error": None}
                except Exception as e:
                    last_action = {"tool": None, "ok": False, "error": str(e)[:200]}
                    steps[pending_obs_i]["error"] = str(e)[:200]
                    traceback.print_exc()
                fut = None
            if fut is None:
                info = {"description": g["description"], "controls": g["controls"],
                        "remaining_s": total - elapsed, "width": W, "height": H, "fps": FPS,
                        "grid_frames": 4, "watchdog_frames": 200, "max_keys": 8, "max_steps": 200,
                        "game_id": a.game, "title": g["title"], "genre": g["genre"]}
                obs = Observation(image=jpg, elapsed_s=elapsed, info=info, frames=[(elapsed, jpg)],
                                  held={"keys": sorted(pl.keys), "buttons": sorted(pl.buttons),
                                        "pointer": list(pl.xy) if pl.xy else None},
                                  last_action=last_action, frame=int(elapsed * FPS))
                fut = pool.submit(agent.step, obs, tool_specs)
                pending_obs_i = len(steps)
                handed = _gray(jpg)
                rec["handout"] = True
            steps.append(rec)
            n += 1
        pl.set_state([], [], None)
        sc.update(page, page.screenshot(type="jpeg", quality=70), time.time() - t0)
        ctx.close()                                  # finalises the video file
        if a.video:
            vids = list((run / "video").glob("*.webm"))
            if vids:
                vids[0].replace(run / "gameplay.webm")
            shutil.rmtree(run / "video", ignore_errors=True)
        br.close()
    srv.shutdown()
    pool.shutdown(wait=False, cancel_futures=True)

    decided = [s for s in steps if s.get("tool")]
    (run / "steps.js").write_text("const GAME=" + json.dumps({"id": a.game, "title": g["title"], "tick": TICK})
                                  + ";\nconst STEPS=" + json.dumps(steps) + ";\n")
    if not a.no_frames:
        shutil.copy(HERE / "viewer.html", run / "viewer.html")
    result = {"game": a.game, "agent": a.agent, "minutes": a.minutes, "raw_best": sc.best,
              "score": sc.normalized(), "scored": sc.supported, "score_source": sc.how, "note": "approximate local score (OCR / JS read)"}
    if aborted:
        result["error"] = aborted
    (run / "result.json").write_text(json.dumps(result, indent=1))
    (run / "config.json").write_text(json.dumps(envlog.snapshot(), indent=1))        # every GGA_* setting the agent read, defaults included
    gen = getattr(agent, "general", None)                  # the general agent of the last game: pace class, decision log, strategy versions, coach on/off, self-checks
    if gen is not None and getattr(gen, "nt", None) is not None and (gen.nt.all or gen.nt.pace_log):
        gen.nt.dump(run / "coach_notes.json", {"game_model": gen.game_model, "journal": [e for _, e in gen.journal], "strategy": gen.strategy, "next_try": gen.next_try,
                                                       "brief_versions": gen.brief_versions, "trace": gen.trace_json()})
        result["pace_class"] = gen.nt.pace
        (run / "result.json").write_text(json.dumps(result, indent=1))
    tm = sys.modules.get("lv.backend")
    if tm is not None:
        (run / "timings.json").write_text(json.dumps({k: [round(x, 3) for x in v] for k, v in tm.TIMINGS.items()}))
        import zipfile
        with zipfile.ZipFile(run / "callimgs.zip", "w", zipfile.ZIP_STORED) as zf_:           # the images each model call actually received
            for name_, data_ in tm.CALL_IMGS.items():
                zf_.writestr(name_, data_)
        (run / "calls.json").write_text(json.dumps(       # every model call with its full prompt text; t0/t1 in game seconds
            {"systems": tm.SYSTEMS, "calls": [dict(c, t0=round(c["t0"] - t0, 2), t1=round(c["t1"] - t0, 2)) for c in tm.CALLS]}))
    print(f"{len(steps)} frames, {len(decided)} decisions -> {run / 'viewer.html'}")
    print(f"raw_best={sc.best} normalized={sc.normalized()}" + ("" if sc.supported else " (game not scored locally)"))
    if not a.no_open and not a.no_frames:
        webbrowser.open((run / "viewer.html").resolve().as_uri())
    if aborted:
        sys.exit(3)


if __name__ == "__main__":
    main()
