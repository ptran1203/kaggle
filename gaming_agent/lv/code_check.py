"""Checks on written code: compile it in the sandbox, run it on recorded scenes, and measure what it found (plain numbers, no model).

Used by lv/code_write.py (the writer) and agent_code.py (the controller)."""
import math, os, time

import numpy as np
from PIL import Image, ImageDraw

from lv import policy_api as PA
from lv.spec import seen_of

PIXELS = os.environ.get("GGA_CODE_API", "pixels") == "pixels"   # pixels (default): the policy gets only the picture (scene.rgb, small, past_rgb, diff, color_at, color_mask, centroid) and numpy / cv2: no blobs, tracking, lead, coming, templates, background or palette helpers (they stay in lv/policy_api.py, hidden); full: all of them
SELF_CHECK_S_PER_CALL = 0.12   # a written policy must answer in this many seconds on average on the recorded scenes (the step is 0.2 s; the frame build is not counted)
SAFE = {k: __builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k)
        for k in ("abs", "min", "max", "sum", "len", "range", "sorted", "enumerate", "zip", "float", "int", "round",
                  "list", "dict", "tuple", "any", "all", "bool", "str", "reversed", "map", "filter", "isinstance", "set", "divmod", "pow", "Exception", "ValueError", "TypeError", "KeyError", "IndexError", "ZeroDivisionError", "AttributeError")}
MOUSE = {"Mouse": "left", "RightMouse": "right"}
KEYS_OK = {"ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Space", "Enter", "Shift", "Control"} | set("abcdefghijklmnopqrstuvwxyz")

CV2 = PA.cv2_for_policy()      # the limited OpenCV a policy may use (None when it is not installed)


def _view(sc):
    """What the policy is handed: the whole scene, or only its picture functions in pixel mode."""
    return PA.PixelView(sc) if PIXELS else sc


def handoff_reason(res):
    """None, or the reason (maybe '') when a policy's return value is 'handoff' or ('handoff', 'why')."""
    if res == "handoff":
        return ""
    if isinstance(res, tuple) and len(res) == 2 and res[0] == "handoff":
        return str(res[1])[:80]
    return None


def compile_policy(code):
    env = {"__builtins__": SAFE, "math": math, "np": PA.np_for_policy()}
    if CV2 is not None:
        env["cv2"] = CV2
    exec(compile(code, "<policy>", "exec"), env)                # one namespace: the helper functions and constants a policy defines at module level are visible inside policy()
    return env["policy"]


CANON = {k.lower(): k for k in sorted(KEYS_OK) + sorted(MOUSE)}


def parse_out(res, w, h):
    """Policy output -> (keys, buttons, aim). `res` is keys or (keys, (x, y)); 'Mouse'/'RightMouse' in keys hold that button."""
    aim = None
    if isinstance(res, tuple) and len(res) == 2 and isinstance(res[0], (list, tuple, str)) and res[0] != 'handoff':
        res, aim = res
    if res is None:
        res = []
    if isinstance(res, str):                                    # one key as a plain string
        res = [res]
    if isinstance(res, (list, tuple)):                          # 'enter', 'arrowleft', 'space' are the keys they say
        res = [CANON.get(k.lower(), k) if isinstance(k, str) else k for k in res]
    if not isinstance(res, (list, tuple)) or any(k not in KEYS_OK and k not in MOUSE for k in res):
        raise ValueError(f"returned {str(res)[:80]}, which is not a list of allowed key names")
    buttons = [MOUSE[k] for k in res if k in MOUSE]
    keys = [k for k in res if k in KEYS_OK][:3]
    if aim is not None:
        aim = (max(0, min(w - 1, int(aim[0]))), max(0, min(h - 1, int(aim[1]))))
    return keys, buttons, aim


def _rgb_of(scn):
    """The recorded frame of a trace scene as a function that builds it at full size (None when the scene kept no pixels)."""
    small = scn.get("_small")
    if small is None:
        return None
    return lambda s=small, w=scn["w"], h=scn["h"]: np.asarray(Image.fromarray(s.astype("uint8")).resize((w, h), Image.NEAREST))


def _past_of(seq, i):
    """past(k) for the scene at seq[i]: the frame k scenes earlier, from the recorded trace."""
    def past(k):
        f = _rgb_of(seq[i - k]) if i - k >= 0 else None
        return None if f is None else f()
    return past


def self_check(fn, trace, first_try):
    """Run a compiled policy on recorded scenes. Returns None if fine, else a sentence telling the model what is wrong."""
    outs, t0, state, scenes = [], time.time(), {}, []
    base = max(0, len(trace) - 15)
    for i, scn in enumerate(trace[base:], base):         # the last scenes: a policy that reads pixels must stay fast, and 15 are enough to see that it reacts
        try:
            scenes.append(PA.PolicyScene(scn["w"], scn["h"], [], 1.0, rgb=_rgb_of(scn), state=state, past=_past_of(trace, i)))
            res = fn(_view(scenes[-1]))
            if handoff_reason(res) is not None:
                outs.append((("handoff",), (), None))
                continue
            keys, buttons, aim = parse_out(res, scn["w"], scn["h"])
        except Exception as e:
            return f"it raised or returned something invalid ({repr(e)[:120]}) on a recorded scene"
        outs.append((tuple(keys), tuple(buttons), aim))
    spent = time.time() - t0 - sum(s.rgb_s for s in scenes)          # the policy's own time: building the frame is not its fault
    if spent > SELF_CHECK_S_PER_CALL * max(1, len(outs)):
        return f"it is too slow ({1000 * spent / max(1, len(outs)):.0f} ms per call; it must stay under {1000 * SELF_CHECK_S_PER_CALL:.0f}): use fewer pixel operations, or work on the blobs"
    if first_try and len(outs) >= 8 and len(set(outs)) == 1:
        return f"it returns the same output {list(outs[0][0])} for every recorded scene, so it does not react to the objects"
    return None


def perception_run(fn, trace, n=40):
    """Run the policy over the last n recorded scenes with one shared state, as it runs live; returns [(scene dict, seen or None)]."""
    state, out = {}, []
    base = max(0, len(trace) - n)
    for i, scn in enumerate(trace[base:], base):
        state.pop("seen", None)
        try:
            fn(_view(PA.PolicyScene(scn["w"], scn["h"], [], 1.0, rgb=_rgb_of(scn), state=state, past=_past_of(trace, i))))
        except Exception:
            pass
        out.append((scn, seen_of(state)))
    return out


def perception_numbers(runs):
    """A sentence about what is wrong with the recorded boxes (plain numbers, no model), or None."""
    n = len(runs)
    if n < 4:
        return None
    if sum(1 for _, s in runs if s is None) > 0.5 * n:
        return "it did not set scene.state['seen'] = {'player': ..., 'hazards': [...], 'targets': [...]} on the recorded scenes (set it on every step, before any return)"
    found = [(scn, s[0]) for scn, s in runs if s and s[0]]
    if len(found) < 0.4 * n:      # the player may really be missing for a while (dead and about to respawn, a menu, a cut scene), so only a finder that rarely finds it is wrong
        return f"it found a player in only {len(found)} of {n} recorded scenes: the player is on screen most of the time, find it whenever it is (by what it looks like and does, not one colour name)"
    if sum(1 for scn, p in found if p[2] * p[3] > 0.05 * scn["w"] * scn["h"]) > 0.3 * len(found):
        return "the 'player' box covers more than 5% of the screen in many scenes: that is a background band or panel, not the player"
    pairs = [(s1, a[0], b[0]) for (s1, a), (_, b) in zip(runs, runs[1:]) if a and a[0] and b and b[0]]      # two steps in a row with a player: a respawn after a gap may land anywhere
    jumps = sum(1 for s1, a, b in pairs if math.hypot(a[0] - b[0], a[1] - b[1]) > 0.2 * s1["w"])
    if jumps > 0.25 * max(1, len(pairs)):
        return f"the player box jumps across the screen in {jumps} of {len(pairs)} steps: it does not follow one object"
    moved = [k for scn, _ in found for k in scn.get("_keys", []) if k.startswith("Arrow") or k in "wasd"]
    xs, ys = [p[0] for _, p in found], [p[1] for _, p in found]
    if len(moved) >= 0.5 * len(found) and max(xs) - min(xs) < 0.02 * found[0][0]["w"] and max(ys) - min(ys) < 0.02 * found[0][0]["h"]:
        return "the player box never moved on the recorded scenes although movement keys were being pressed: it is a static marker or panel, not what the keys move (look for what moves: scene.moving_blobs())"
    steered, agree = key_agreement(runs)
    if steered >= 8 and agree < 0.4 * steered:      # a box that moves at random agrees about a third of the time
        return f"the player box does not move the way the keys push it: in {steered} steps with a direction key it moved that way only {agree} times (it is probably a fixed icon, a bullet or an enemy, not what the keys move; look for what follows the keys)"
    return None


KEY_DIRS = {"ArrowLeft": (-1, 0), "a": (-1, 0), "ArrowRight": (1, 0), "d": (1, 0), "ArrowUp": (0, -1), "w": (0, -1), "ArrowDown": (0, 1), "s": (0, 1)}


def key_agreement(runs):
    """(steps with a direction key, how many of them moved the player box that way into this scene): the program's own test of 'the box is what the keys move'."""
    steered = agree = 0
    for (scn, s), (nxt, t) in zip(runs, runs[1:]):
        dirs = [KEY_DIRS[k] for k in nxt.get("_keys", []) if k in KEY_DIRS]      # _keys of a scene = what was held on the step before it, so it explains the move from the scene before
        if not dirs or not s or not s[0] or not t or not t[0]:
            continue
        steered += 1
        dx, dy = t[0][0] - s[0][0], t[0][1] - s[0][1]
        step = 0.005 * scn["w"]
        if any((ax and dx * ax >= step) or (ay and dy * ay >= step) for ax, ay in dirs):
            agree += 1
    return steered, agree


def perception_report(runs):
    """What the recorded frames say about a finder, in plain numbers (shown to the model after every try, passed or failed)."""
    n = len(runs)
    rows = [s for _, s in runs if s]
    found = [(scn, s[0]) for scn, s in runs if s and s[0]]
    lines = []
    if found:
        path = sum(math.hypot(a[0] - b[0], a[1] - b[1]) for (_, a), (_, b) in zip(found, found[1:]))
        lines.append(f"player: found in {len(found)} of {n} frames, typical size {int(np.median([p[2] for _, p in found]))}x{int(np.median([p[3] for _, p in found]))}, moved {int(path)} px in total")
    else:
        lines.append(f"player: found in 0 of {n} frames")
    steered, agree = key_agreement(runs)
    if steered:
        lines.append(f"keys: in {steered} steps with a direction key the player box moved that way {agree} times")
    for name, k in (("hazards", 1), ("targets", 2)):
        c = [len(s[k]) for s in rows] or [0]
        lines.append(f"{name}: {min(c)} to {max(c)} boxes per frame (median {int(np.median(c))})")
    return "; ".join(lines)


def review_sheet(runs, k=4):
    """Four recorded frames side by side with the policy's boxes (cyan player, red hazards, yellow targets); None without recorded pixels."""
    if not runs or runs[0][0].get("_small") is None:
        return None
    pick = [runs[round(i * (len(runs) - 1) / (k - 1))] for i in range(k)]
    W, H = 480, 300
    sheet = Image.new("RGB", (W * 2, H * 2))
    for i, (scn, s) in enumerate(pick):
        im = Image.fromarray(scn["_small"].astype("uint8")).resize((W, H))
        d, sx, sy = ImageDraw.Draw(im), W / scn["w"], H / scn["h"]
        if s:
            pl, haz, tar = s
            for items, col, wd in ((haz, (255, 60, 60), 2), (tar, (255, 220, 0), 2), ([pl] if pl else [], (0, 255, 255), 3)):
                for x, y, w, h in items:
                    d.rectangle([(x - w / 2) * sx, (y - h / 2) * sy, (x + w / 2) * sx, (y + h / 2) * sy], outline=col, width=wd)
        d.text((4, 3), str(i + 1), fill=(255, 255, 0))
        sheet.paste(im, ((i % 2) * W, (i // 2) * H))
    return sheet


def _as_policy(find_fn):
    """find() as a policy that records what it found, so the perception checks and the review sheet work on it unchanged."""
    def fn(scene):
        scene.state["seen"] = find_fn(scene)
        return []
    return fn


def compile_find(code):
    env = {"__builtins__": SAFE, "math": math, "np": PA.np_for_policy()}
    if CV2 is not None:
        env["cv2"] = CV2
    exec(compile(code, "<find>", "exec"), env)
    return env["find"]
