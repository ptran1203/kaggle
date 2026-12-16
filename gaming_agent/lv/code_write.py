"""Writing the controller: observe the screen, mark test cases (spec), zoom in (look), write the finder find(scene), then the strategy policy(scene).

write_policy() is the entry point (agent_code.Agent runs it on a helper thread). Every try is recorded for pages/2_Code_writing.py."""
import json, os, re, time

import numpy as np
from PIL import Image, ImageDraw

from lv import code_io as IO
from lv import spec as SP
from lv.code_check import (compile_find, compile_policy, _as_policy, perception_numbers, perception_report, perception_run, self_check)
from lv.code_io import FILES, POLICY_TEMP, log, model_notes, note, notes_text, save_policy
from lv.code_prompts import FIND_SYSTEM, LOOK_Q, METHODS, PLAN_Q, SPEC_Q, STRAT_SYSTEM

SPEC = os.environ.get("GGA_SPEC", "1") == "1"   # perception test cases: the model marks the player, hazards and targets on a few recorded frames and writes a plan BEFORE the code; a new policy must find them there (lv/spec.py) or it is not used
FIND_TRIES = int(os.environ.get("GGA_FIND_TRIES", "4"))   # experiments the finder writer may run: each one is checked on the recorded frames and the numbers come back before the next
LOOK = os.environ.get("GGA_LOOK", "1") == "1"   # before writing, the writer is shown the frame with a labelled pixel grid and picks up to 4 regions to zoom in on; it gets those crops as pictures with the real colour measured in them by code
SPEC_FRAMES = 5           # how many recorded frames are marked
SPEC_KEEP_S = 90          # the test cases are reused by the periodic rewrites for this long (seconds), then made again from the current screens
MENU_WAITS_MAX = 4        # writes put off because no test frame shows a player; after this many the policy is written anyway (a game whose player the model cannot mark must not wait forever)
MENU_RETRY_S = 8.0        # wait this long before asking again


class NotPlaying(Exception):
    """The test frames show no player anywhere (menu, title screen): no policy is written yet, the general agent keeps going and the write is tried again later."""


SPEC_CACHE = {"game": None, "t": -1e9, "spec": None}


def _image_of(scn, width=640):
    a = scn["_small"].astype("uint8")
    im = Image.fromarray(a)
    return im.resize((width, max(1, round(width * a.shape[0] / a.shape[1]))))


def make_spec(trace, brief):
    """Test cases from recorded scenes: the model marks the player, hazards and targets on SPEC_FRAMES of the last 40 scenes and says how to play. None when too few frames could be marked.
    Returns {'window': scenes, 'idx': their positions in it, 'frames': boxes in pixels, 'plan': text}."""
    window = [c for c in trace[-40:] if c.get("_small") is not None]
    if len(window) < 3:                                   # the first write of a game has few recorded scenes: mark what there is
        return None
    idx = sorted({round(i * (len(window) - 1) / (SPEC_FRAMES - 1)) for i in range(SPEC_FRAMES)})
    sysm = "You look at game screenshots and answer exactly in the format you are asked for."
    frames, keep, raws = [], [], []
    for i in idx:
        scn = window[i]
        try:
            raw = IO.ask_text(sysm, SPEC_Q.format(brief=brief), _image_of(scn), 160)
            f = SP.parse_annotation(raw, scn["w"], scn["h"])
        except Exception as e:
            log(f"[spec frame failed] {repr(e)[:100]}")
            continue
        if f is not None:
            frames.append(f); keep.append(i); raws.append(raw)
    if len(frames) >= 3 and not any(f["player"] for f in frames):
        log(f"[spec] no player on any of the {len(frames)} marked frames: the game has not started (menu or title screen)")
        return {"menu": True}
    if len(frames) < 3:
        log(f"[spec] only {len(frames)} frames could be marked, no test cases")
        return None
    plan = ""
    pick = sorted({keep[0], keep[len(keep) // 2], keep[-1]})
    try:
        plan = IO.ask_text(sysm, PLAN_Q.format(brief=brief, n=len(pick)), [_image_of(window[i]) for i in pick], 260)
    except Exception as e:
        log(f"[spec plan failed] {repr(e)[:100]}")
    spec = {"window": window, "idx": keep, "frames": frames, "plan": plan, "raws": raws, "plan_prompt": PLAN_Q.format(brief=brief, n=len(pick))}
    return spec


def _box_colour(rgb, b):
    """The colour of the thing inside a marked box (cx, cy, w, h in pixels): the median of the pixels that differ from the ring around the box. None when the box is mostly background."""
    H, W = rgb.shape[:2]
    cx, cy, bw, bh = b
    x0, x1, y0, y1 = max(0, int(cx - bw / 2)), min(W, int(cx + bw / 2) + 1), max(0, int(cy - bh / 2)), min(H, int(cy + bh / 2) + 1)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    px = rgb[y0:y1, x0:x1].reshape(-1, 3).astype(int)
    m = max(4, int(max(bw, bh) / 2))
    X0, X1, Y0, Y1 = max(0, x0 - m), min(W, x1 + m), max(0, y0 - m), min(H, y1 + m)
    big = rgb[Y0:Y1, X0:X1].astype(int).copy()
    ring = np.ones(big.shape[:2], bool)
    ring[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = False
    rp = big[ring]
    if len(rp) < 8:
        return None
    bg = np.median(rp, axis=0)
    fg = px[np.abs(px - bg).max(axis=1) > 40]
    if len(fg) < 12 or len(fg) < 0.08 * len(px):
        return None
    far = np.abs(fg - bg).max(axis=1)
    fg = fg[far >= np.median(far)]                         # the frame is stored at a quarter size: edge pixels are blended with the background, so keep the half that differs most
    return tuple(int(v) for v in np.median(fg, axis=0))


LOOK_GRID = 100          # a grid line every this many screen pixels


def grid_image(full, width=960):
    """The frame shrunk to `width` with a line every LOOK_GRID screen pixels and the pixel numbers on the top and left edges (the numbers are screen pixels, not picture pixels)."""
    W, H = full.size
    k = width / W
    im = full.convert("RGB").resize((width, max(1, round(H * k))))
    d = ImageDraw.Draw(im)
    for x in range(0, W, LOOK_GRID):
        X = round(x * k)
        d.line([(X, 0), (X, im.height)], fill=(255, 0, 255) if x % 500 == 0 else (150, 60, 150), width=1)
        if x % 200 == 0:
            d.text((X + 2, 1), str(x), fill=(255, 255, 0))
    for y in range(0, H, LOOK_GRID):
        Y = round(y * k)
        d.line([(0, Y), (im.width, Y)], fill=(255, 0, 255) if y % 500 == 0 else (150, 60, 150), width=1)
        if y % 200 == 0:
            d.text((2, Y + 1), str(y), fill=(255, 255, 0))
    return im


def look(full, brief):
    """Show the writer the gridded frame, let it pick regions, and cut them from the full-size frame: [{'box', 'label', 'image', 'colour'}] (colour measured in the real pixels), plus the grid picture and the raw answer."""
    W, H = full.size
    grid = grid_image(full)
    raw = IO.ask_text("You look at game screenshots and answer exactly in the format you are asked for.", LOOK_Q.format(W=W, H=H, brief=brief), grid, 160)
    arr = np.asarray(full.convert("RGB"))
    crops = []
    for m in re.finditer(r"CROP:\s*(\d+)\D+?(\d+)\D+?(\d+)\D+?(\d+)\s*[-:]?\s*(.*)", raw):
        x0, y0, x1, y1 = (int(v) for v in m.groups()[:4])
        x0, x1 = sorted((max(0, min(W - 1, x0)), max(0, min(W, x1))))
        y0, y1 = sorted((max(0, min(H - 1, y0)), max(0, min(H, y1))))
        if x1 - x0 < 16 or y1 - y0 < 16:
            continue
        pic = full.convert("RGB").crop((x0, y0, x1, y1))
        z = 320 / max(pic.size)
        pic = pic.resize((max(1, round(pic.size[0] * z)), max(1, round(pic.size[1] * z))), Image.NEAREST if z > 1 else Image.BILINEAR)
        crops.append({"box": (x0, y0, x1, y1), "label": m.group(5).strip()[:60], "image": pic, "colour": _box_colour(arr, ((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0))})
        if len(crops) >= 4:
            break
    return {"grid": grid, "raw": raw, "crops": crops}


def look_text(crops, first):
    lines = []
    for k, c in enumerate(crops):
        x0, y0, x1, y1 = c["box"]
        col = c["colour"]
        lines.append(f"  picture {first + k}: {c['label'] or 'region'} at ({x0}, {y0})-({x1}, {y1}): " + (f"main colour {col}, scene.color_mask({tuple(max(0, v - 35) for v in col)}, {tuple(min(255, v + 35) for v in col)})" if col else "no single object colour (mostly background)"))
    return ("ZOOMED REGIONS you asked to see are the pictures after the screen picture(s), in this order; the colours were measured by a program in the real pixels, not by eye:" + chr(10) + chr(10).join(lines))


FIND_CACHE = {"game": None, "code": None, "fn": None}


def join_find(find_code, policy_code):
    """One file for the controller: the finder (renamed, wrapped so every call records scene.state['seen']) and the strategy that calls find(scene)."""
    impl = re.sub(r"\bdef find\(", "def _find_impl(", find_code, count=1)
    wrap = "def find(scene):\n    r = _find_impl(scene)\n    scene.state['seen'] = r\n    return r\n"
    return impl.rstrip() + chr(10) * 2 + wrap + chr(10) + policy_code


def describe_found(seen):
    if not seen:
        return "find() found nothing on this frame"
    pl, hz, tg = seen
    one = lambda b: f"({b[0]:.0f}, {b[1]:.0f}) {b[2]:.0f}x{b[3]:.0f}"
    return ("find() on the frame shown: player " + (one(pl) if pl else "none") + "; hazards " + ("; ".join(one(b) for b in hz[:12]) or "none") + "; targets " + ("; ".join(one(b) for b in tg[:12]) or "none"))


def write_two_stage(rec, text, seen_lines, image, pics, looked, trace, tries):
    """Step 1: find(scene) (kept per game while it still passes the checks on the recorded frames). Step 2: policy(scene) that calls it. Returns (code, fn, tries_used)."""
    game = FILES["game"]
    head = text.split(chr(10) * 2)[0]
    found = None
    if FIND_CACHE["game"] == game and FIND_CACHE["fn"] is not None:
        runs = perception_run(_as_policy(FIND_CACHE["fn"]), trace)
        if perception_numbers(runs) is None:
            found = (FIND_CACHE["code"], FIND_CACHE["fn"])
            log("[find] the finder of this game still passes on the recorded frames: kept")
        else:
            log("[find] the kept finder fails on the recent frames: written again")
    if found is None:
        msg0 = head + chr(10) * 2 + chr(10).join(seen_lines) + (chr(10) * 2 + look_text(looked, 2) if looked else "") + (chr(10) * 2 + notes_text() if notes_text() else "") + chr(10) * 2 + "Write find(scene) now."
        msg, last = msg0, None
        for i in range(FIND_TRIES):
            t_try = time.time()
            POLICY_TEMP["t"] = min(0.8, 0.2 + 0.3 * i)
            reply = IO.ask_model(FIND_SYSTEM, msg, [image] + [c["image"] for c in looked] if looked else image)
            reply = reply if "def find" in reply else reply.replace("def policy(scene):", "def find(scene):", 1)
            tr = {"stage": "find", "prompt": msg, "reply": reply, "secs": round(time.time() - t_try, 1), "problem": None, "file": None}
            rec["tries"].append(tr)
            runs = []
            try:
                fn = compile_find(reply)
                last = (reply, fn)
                runs = perception_run(_as_policy(fn), trace)
                problem = perception_numbers(runs)
            except Exception as e:
                problem = f"it does not compile or run: {repr(e)[:160]}"
            if problem is not None and any(reply.strip() == t["reply"].strip() for t in rec["tries"][:-1]):
                problem += ". This is the same code as an earlier try: do something different (another way to find the player and the objects)"
            tr["problem"] = problem
            if problem is None:
                found = (reply, fn)
                FIND_CACHE.update(game=game, code=reply, fn=fn)
                n_pl = sum(1 for _, sn in runs if sn and sn[0])
                note(f"find() passed its checks: player found in {n_pl} of {len(runs)} recorded frames" + (f", typical size {int(np.median([sn[0][2] for _, sn in runs if sn and sn[0]]))}x{int(np.median([sn[0][3] for _, sn in runs if sn and sn[0]]))} px" if n_pl else ""))
                model_notes(reply)
                break
            log(f"[find try {i + 1} failed] {problem}")
            note(f"find() try {i + 1} failed: {problem[:150]}")
            model_notes(reply)
            report = perception_report(runs) if runs else ""
            msg = (msg0 + chr(10) * 2 + "Your previous answer:" + chr(10) + "```python" + chr(10) + reply + chr(10) + "```" + chr(10) + f"Problem: {problem}." + chr(10) + f"What it measured on the recorded frames: {report}." + chr(10)
                   + "If the same method keeps failing, change method. Some ways to find things: " + " | ".join(METHODS) + chr(10) + "Write the complete corrected function, kept short.")
        if found is None and last is not None:      # no threshold decides: the last finder that compiles is used anyway and the score of the attempts tells whether it was good
            found = last
            log(f"[find] no try passed its checks ({problem}): the last one is used anyway")
            note(f"find() never passed its checks, used anyway: {str(problem)[:120]}")
        if found is None:
            end_record(rec, "not installed: find() did not compile")
            raise ValueError("find() did not compile: " + str(problem))
    find_code, find_fn = found
    last_runs = perception_run(_as_policy(find_fn), trace[-3:], n=3)
    msg0 = (text + (chr(10) * 2 + notes_text() if notes_text() else "") + chr(10) * 2 + "The finder, already written and checked; call find(scene) in your policy:" + chr(10) + "```python" + chr(10) + find_code + chr(10) + "```" + chr(10)
            + describe_found(last_runs[-1][1] if last_runs else None) + chr(10) + "Write policy(scene) now.")
    msg = msg0
    for i in range(tries):
        t_try = time.time()
        POLICY_TEMP["t"] = min(0.8, 0.2 + 0.3 * i)
        reply = IO.ask_model(STRAT_SYSTEM, msg, pics if len(pics) > 1 else image)
        tr = {"stage": "policy", "prompt": msg, "reply": reply, "secs": round(time.time() - t_try, 1), "problem": None, "file": None}
        rec["tries"].append(tr)
        try:
            code = join_find(find_code, reply)
            fn = compile_policy(code)
            problem = self_check(fn, trace, i == 0)
        except Exception as e:
            problem = f"it does not compile: {repr(e)[:160]}"
        tr["problem"] = problem
        if problem is None:
            model_notes(reply)
            end_record(rec, "accepted")
            return code, fn, i
        log(f"[policy try {i + 1} failed] {problem}")
        note(f"policy try failed: {problem[:150]}")
        tr["file"] = getattr(save_policy(reply, f"REJECTED (try {i + 1}): {problem}", "rejected"), "name", None)
        msg = msg0 + chr(10) * 2 + "Your previous answer:" + chr(10) + "```python" + chr(10) + reply + chr(10) + "```" + chr(10) + f"Problem: {problem}." + chr(10) + "Write the complete corrected function, kept short (under 50 lines)."
    end_record(rec, "not installed")
    raise ValueError(problem)


def write_policy(text, image, trace, tries=3, end_image=None, full=None):
    """Ask the model for a policy; if it does not compile or fails the self-check, show it the error and ask again.
    The model first states what it sees now (and what ended the last attempt); that line is added to the prompt."""
    rec = begin_record(image)
    seen = []
    try:
        seen = ["What the screen shows now: " + IO.see_line(image, "In one line: where is the player, and what are the hazards, targets or buttons?")]
        if end_image is not None:
            seen.append("The last frame before the previous attempt ended: " + IO.see_line(end_image, "This is the last frame before the player lost or the run ended. In one line: what most likely ended it?"))
        text += chr(10) * 2 + chr(10).join(seen)
        log("[observation] " + " | ".join(seen))
    except Exception as e:
        log(f"[observation failed] {repr(e)[:120]}")
    spec, menu = None, False
    if SPEC:
        try:
            game = FILES["game"]
            if SPEC_CACHE["game"] == game and SPEC_CACHE["spec"] is not None and time.time() - SPEC_CACHE["t"] < SPEC_KEEP_S:
                spec = SPEC_CACHE["spec"]
            else:
                t_spec = time.time()
                spec = make_spec(trace, text.split(chr(10) * 2)[0])
                rec["spec_secs"] = round(time.time() - t_spec, 1)
                if spec is not None and spec.get("menu"):
                    menu, spec = True, None                       # not cached: the next write looks again
                else:
                    SPEC_CACHE.update(game=game, t=time.time(), spec=spec)
            if spec is not None:
                text += (chr(10) * 2 + "PLAN (thought out before the code; follow it):" + chr(10) + spec["plan"] if spec["plan"] else "")
                log("[spec] " + SP.describe(spec["frames"]).replace(chr(10), " | ")[:600])
        except Exception as e:
            spec = None
            log(f"[spec failed] {repr(e)[:160]}")
    if menu and FILES.get("menu_waits", 0) < MENU_WAITS_MAX:
        rec["seen"] = seen
        end_record(rec, "not started: no player on any test frame")
        raise NotPlaying("no player on any test frame")
    looked = []
    if LOOK and full is not None:
        try:
            t_look = time.time()
            lk = look(full, text.split(chr(10) * 2)[0])
            looked = lk["crops"]
            rec["look"] = {"raw": lk["raw"], "secs": round(time.time() - t_look, 1), "crops": [{"box": c["box"], "label": c["label"], "colour": c["colour"]} for c in looked]}
            try:
                IO.POLICY_DIR.mkdir(parents=True, exist_ok=True)
                lk["grid"].save(IO.POLICY_DIR / f"write_{rec['id']:02d}_grid.jpg", quality=80)
                for k, c in enumerate(looked):
                    c["image"].save(IO.POLICY_DIR / f"write_{rec['id']:02d}_crop{k + 1}.jpg", quality=90)
            except OSError:
                pass
            log("[look] " + " | ".join(f"{c['label']} {c['box']} colour {c['colour']}" for c in looked))
        except Exception as e:
            log(f"[look failed] {repr(e)[:120]}")
    rs = FILES.get("restart")
    pics = [image]
    if rs:
        pics.append(rs["thumb"])                                      # a second picture, sent as its own image
        pos = f" The button is near ({rs['button_px'][0]:.0f}, {rs['button_px'][1]:.0f}) of a {rs['w']}x{rs['h']} screen (a rough guess)." if rs.get("button_px") else ""
        text += (chr(10) * 2 + f"There are two pictures. Picture 1: the screen now. Picture 2: a {rs['kind']} screen seen at {rs['t']:.0f} s ({rs['note']}), where the game is not being played.{pos} "
                 "When the policy sees a screen like picture 2 it must click the button that continues or restarts the game: return ['Mouse'], (x, y) with x, y found in the pixels "
                 "(a template cut from the button, or its colour), not a guessed position. On screens like picture 1 it plays as before.")
        rec["restart"] = {k: rs[k] for k in ("kind", "t", "note", "image") if k in rs}
    text_nolook, pics_nolook = text, list(pics)
    if looked:
        text += chr(10) * 2 + look_text(looked, len(pics) + 1)
        pics += [c["image"] for c in looked]
    rec["seen"] = seen
    spec_record(rec, spec)
    return write_two_stage(rec, text_nolook, seen, image, pics_nolook, looked, trace, tries)


WRITES = {"n": 0, "system": False}


def begin_record(image):
    """One record per policy write (policy_writes.jsonl next to the log): what the model saw, the prompts, every reply and why it failed. For pages/2_Code_writing.py (streamlit run viewer_app.py)."""
    WRITES["n"] += 1
    rec = {"id": WRITES["n"], "game": FILES["game"], "el": FILES.get("el"), "kind": FILES.get("kind"), "t0": time.time(), "image": None, "seen": [], "spec": None, "tries": []}
    try:
        IO.POLICY_DIR.mkdir(parents=True, exist_ok=True)
        rec["image"] = f"write_{rec['id']:02d}_screen.jpg"
        image.save(IO.POLICY_DIR / rec["image"], quality=80)
    except Exception:
        rec["image"] = None
    return rec


def spec_record(rec, spec):
    if spec is None:
        return
    files = []
    for k, i in enumerate(spec["idx"]):
        try:
            name = f"write_{rec['id']:02d}_spec{k + 1}.jpg"
            _image_of(spec["window"][i]).save(IO.POLICY_DIR / name, quality=80)
            files.append(name)
        except Exception:
            files.append(None)
    rec["spec"] = {"plan": spec["plan"], "plan_prompt": spec.get("plan_prompt"), "frames": spec["frames"], "raws": spec.get("raws"), "images": files,
                   "screen": [spec["window"][0].get("w"), spec["window"][0].get("h")]}


def end_record(rec, outcome):
    rec["t1"], rec["outcome"] = time.time(), outcome
    try:
        IO.POLICY_DIR.mkdir(parents=True, exist_ok=True)
        if not WRITES["system"]:
            (IO.POLICY_DIR / "write_system.txt").write_text(FIND_SYSTEM + chr(10) * 2 + "-----" + chr(10) * 2 + STRAT_SYSTEM, encoding="utf8")
            WRITES["system"] = True
        with (IO.LOG.parent / "policy_writes.jsonl").open("a", encoding="utf8") as f:
            f.write(json.dumps(rec, default=str) + chr(10))
    except Exception:
        pass
