"""Turn a Kaggle run's saved frames into a split-view video: the game on the left, the agent's reasoning on the right.

    python make_video.py runs/kaggle_6            -> runs/kaggle_6/videos/<config>__<game>.mp4 (real time, 5 fps)
    python make_video.py runs/kaggle_6 --speed 2  -> twice as fast

1920x1080 layout:
  left   the frame with the played input drawn on it (draw_actions.py: click / hover / key caps), the tick's time / best score / action played (with its mode), the ACTOR REPLY of the latest model call (THINK, SEE, ACT)
  right  top: the COACH / PLAN reply (latest finished plan, how old it is, whether a newer one is in flight)
         bottom: the full user text of the actor call (game brief, journal, strategy, inputs, measured facts ...)
The prompts come from calls.json (every model call, written by play.py); runs made before that fall back to the replies saved in steps.js.
Needs frames.zip in the run folders (notebook frames=True) and ffmpeg on PATH.
"""
import bisect, io, json, subprocess, sys, textwrap, zipfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from lv.draw_actions import ActionOverlay

W, H = 1920, 1080
LEFT_W, GAP = 760, 20
FRAME_H = 475
RIGHT_X = LEFT_W + 2 * GAP
RIGHT_W = W - RIGHT_X - 10
PLAN_H = 330                       # height of the coach panel on the right


def font(size):
    for name in ("consola.ttf", "DejaVuSansMono.ttf", "cour.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def steps_of(run):
    t = (run / "steps.js").read_text(encoding="utf-8", errors="replace")
    return json.loads(t[t.index("const STEPS=") + 12:t.rindex("]") + 1])


def fmt(v):
    return f"{v:.1f}" if isinstance(v, float) else str(v)


def wrap(text, chars):
    lines = []
    for raw in (text or "").splitlines() or [""]:
        lines += textwrap.wrap(raw, chars, replace_whitespace=False, drop_whitespace=False) or [""]
    return lines


def panel(width, height, title, body, f_title, f_body, colour=(220, 220, 220), title_colour=(255, 230, 80)):
    """A box with a title and the wrapped body; the end is cut with a note when it does not fit."""
    img = Image.new("RGB", (width, height), (28, 28, 34))
    d = ImageDraw.Draw(img)
    d.text((8, 4), title, fill=title_colour, font=f_title)
    cw = max(1, int(f_body.getlength("M")))
    lh = int(f_body.size * 1.2)
    lines = wrap(body, max(10, (width - 16) // cw))
    room = (height - 30) // lh
    if len(lines) > room:
        cut = len(lines) - room + 1
        lines = lines[:room - 1] + [f"... [{cut} more lines cut]"]
    for i, line in enumerate(lines):
        d.text((8, 26 + i * lh), line, fill=colour, font=f_body)
    return img


def video(run, out, speed=1.0, progress=None):
    """progress(fraction 0-1, text) is called about every 20 frames."""
    z = zipfile.ZipFile(run / "frames.zip")
    names = set(z.namelist())
    f_title, f_body, f_status = font(15), font(13), font(16)
    cj = run / "calls.json"
    calls = json.loads(cj.read_text(encoding="utf-8"))["calls"] if cj.exists() else []
    calls.sort(key=lambda c: c["t0"])
    actor = [c for c in calls if c["mode"] in ("line", "see")]
    plans = [c for c in calls if c["mode"] == "plan"]
    a_t0 = [c["t0"] for c in actor]
    p_t0 = [c["t0"] for c in plans]
    p_t1 = sorted((c["t1"], i) for i, c in enumerate(plans))
    a_t1 = sorted((c["t1"], i) for i, c in enumerate(actor))

    proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                             "-r", str(5 * speed), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26", str(out)],
                            stdin=subprocess.PIPE)
    cache = {}                                   # panels change about once per second: render each only once
    cmd, mode, reply, notes, n_out = "", "", "", "", 0
    policy_name = ""                             # the file of the written policy that played last (meta["policy"]): which version of the code is on screen

    def cached(key, make):
        if key not in cache:
            cache[key] = make()
            if len(cache) > 400:
                cache.pop(next(iter(cache)))
        return cache[key]

    all_steps = steps_of(run)
    overlay = ActionOverlay()                    # draws the played input (click, hover, keys) on the frame
    for si, s in enumerate(all_steps):
        overlay.feed(s)
        if progress is not None and si % 20 == 0:
            progress(si / max(1, len(all_steps)), f"{run.name}: frame {si}/{len(all_steps)}")
        m = s.get("meta") or {}
        if m.get("cmd"):
            cmd, mode = m["cmd"], m.get("mode", "")
            if m.get("policy"):
                policy_name = m["policy"]
            if m.get("reply"):
                reply = m["reply"]
            notes = m.get("notes") or notes
        name = f"{s['n']:05d}.jpg"
        if name not in names:
            continue
        t = s["t"]
        ai = bisect.bisect_right(a_t0, t) - 1                     # latest actor call that has started
        pi_started = bisect.bisect_right(p_t0, t) - 1
        done = [i for t1, i in p_t1 if t1 <= t]                   # latest plan whose reply is back
        pi = max(done) if done else -1
        inflight = pi_started > pi

        if ai >= 0:
            c = actor[ai]
            back = c["t1"] <= t
            ri = max([i for t1, i in a_t1 if t1 <= t], default=-1)       # latest reply that is back (the newest call may still be in flight)
            r = actor[ri] if ri >= 0 else None
            a_title = (f"ACTOR REPLY  (call at {r['t0']:.1f}s, took {r['t1'] - r['t0']:.1f}s)" if r else "ACTOR REPLY")
            if not back:
                a_title += f"  - new call from {c['t0']:.1f}s is WAITING for its reply"
            if mode in ("code", "restart"):                       # the controller plays now: this is the last reply the actor wrote, not what is being played
                a_title += "  - NOT PLAYING NOW (the controller does)"
            a_body = r["reply"] if r else ""
            back = (ri, back)
            prompt_title = f"PROMPT SENT TO ACTOR  (user text, {len(c['text'])} chars)"
            prompt_body = c["text"]
        else:
            back = True
            a_title, a_body = "ACTOR REPLY  (last reply saved in steps.js)", reply
            prompt_title, prompt_body = "PROMPT SENT TO ACTOR", "(no calls.json in this run: prompts were not logged)"
        if pi >= 0:
            c = plans[pi]
            p_title = f"COACH / PLAN  (made at {c['t0']:.1f}s, {t - c['t1']:.0f}s old" + (", a newer plan is being written" if inflight else "") + ")"
            p_body = c["reply"]
        else:
            p_title = "COACH / PLAN" + ("  (first plan is being written)" if inflight else "  (none yet)")
            p_body = "" if calls else notes

        frame = Image.open(io.BytesIO(z.read(name))).convert("RGB").resize((LEFT_W, FRAME_H))
        overlay.draw(frame, t)
        canvas = Image.new("RGB", (W, H), (14, 14, 18))
        canvas.paste(frame, (10, 10))
        d = ImageDraw.Draw(canvas)
        d.text((12, FRAME_H + 16), f"t={t:6.1f}s   best score {fmt(s.get('score'))}   mode: {mode}", fill=(255, 230, 80), font=f_status)
        if mode == "code":                                        # who plays this step: the written controller (which policy file) / its scripted restart / the general agent (actor)
            badge, colour = "CONTROLLER PLAY  " + (policy_name.replace(".py", "") or "policy"), (20, 140, 60)
        elif mode == "restart":
            badge, colour = "CONTROLLER RESTART  (presses the start key)", (150, 110, 20)
        else:
            badge, colour = "GENERAL AGENT  (actor model)", (40, 80, 170)
        d.rectangle((10, 10, 26 + int(d.textlength(badge, font=f_status)), 38), fill=colour)
        d.text((18, 16), badge, fill=(255, 255, 255), font=f_status)
        d.text((12, FRAME_H + 38), "played: " + cmd[:96], fill=(140, 220, 255), font=f_status)
        left_y = FRAME_H + 66
        canvas.paste(cached(("a", ai, back, mode in ("code", "restart")), lambda: panel(LEFT_W, H - left_y - 10, a_title, a_body, f_title, f_body)), (10, left_y))
        canvas.paste(cached(("p", pi, inflight), lambda: panel(RIGHT_W, PLAN_H, p_title, p_body, f_title, f_body, (200, 230, 200))), (RIGHT_X, 10))
        canvas.paste(cached(("u", ai), lambda: panel(RIGHT_W, H - PLAN_H - 30, prompt_title, prompt_body, f_title, f_body, (210, 210, 235))),
                     (RIGHT_X, PLAN_H + 20))
        proc.stdin.write(canvas.tobytes())
        n_out += 1
    proc.stdin.close()
    proc.wait()
    if progress is not None:
        progress(1.0, f"{run.name}: done")
    return n_out


def bar(desc):
    """A progress callback that draws a tqdm bar in the terminal."""
    from tqdm import tqdm
    t = tqdm(total=1000, desc=desc[:34], bar_format="{desc} {percentage:3.0f}%|{bar:30}| {postfix} [{elapsed}<{remaining}]")

    def update(frac, text=""):
        t.n = int(min(1.0, frac) * 1000)
        t.set_postfix_str(text[-40:], refresh=False)
        t.refresh()
        if frac >= 1.0:
            t.close()
    return update


def one():
    """`python make_video.py --one <run> <out.mp4>`: one video in its own process; prints 'PROGRESS <0-1> <text>' lines (make_videos runs several of these at once)."""
    run, out = Path(sys.argv[2]), Path(sys.argv[3])
    n = video(run, out, progress=lambda fr, tx: print(f"PROGRESS {fr:.4f} {tx}", flush=True))
    print(f"FRAMES {n}", flush=True)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--one":
        return one()
    root = Path(sys.argv[1])
    if not root.exists() and (Path(__file__).parent / "runs" / root).exists():      # `kaggle_qwen4` means runs/kaggle_qwen4
        root = Path(__file__).parent / "runs" / root
    if not root.exists():
        sys.exit(f"no run folder {root}")
    speed = float(sys.argv[sys.argv.index("--speed") + 1]) if "--speed" in sys.argv else 1.0
    if "--speed" not in sys.argv:                                  # the usual case: several videos at a time, one process each (--workers N, default 4)
        import fetch_run
        fetch_run.MAKE_VIDEOS = True
        fetch_run.make_videos(root, workers=int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 4)
        return
    (root / "videos").mkdir(exist_ok=True)
    for run in sorted(p.parent for p in root.glob("runs/*/frames.zip")):
        out = root / "videos" / f"{run.name}.mp4"
        n = video(run, out, speed, progress=bar(run.name))
        print(f"{out}  {n} frames, {n / (5 * speed):.0f} s", flush=True)


if __name__ == "__main__":
    main()
