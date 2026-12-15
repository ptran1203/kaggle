"""Test cases for perception: what a few recorded frames really show (boxes), and a grade for what a policy says it sees there.

A spec is a list of frames: {"i": index of the recorded scene (or any key the caller uses), "player": [cx, cy, w, h] or None (None = no player on that screen: a menu, a game-over),
"hazards": [[cx, cy, w, h], ...], "targets": [...]}. A policy's answer for a frame is what agent_code.seen_of() returns: (player or None, hazards, targets).
grade() needs no model: plain numbers. A box matches when its centre is within max(2% of the screen width, 0.75 of the box's longer side) of the expected one."""
import math


def _item(it, default=16.0):
    """One recorded thing -> (cx, cy, w, h), or None."""
    try:
        if isinstance(it, dict):
            return float(it["cx"]), float(it["cy"]), float(it.get("w", default)), float(it.get("h", default))
        if len(it) >= 4:
            return float(it[0]), float(it[1]), float(it[2]), float(it[3])
        return float(it[0]), float(it[1]), default, default
    except Exception:
        return None


def seen_of(state):
    """(player or None, hazards, targets) from scene.state['seen'], or None when the policy did not set it."""
    try:
        s = state.get("seen")
        if not isinstance(s, dict):
            return None
        pl = _item(s["player"]) if s.get("player") else None
        return pl, [b for b in (_item(i) for i in list(s.get("hazards") or [])[:40]) if b], [b for b in (_item(i) for i in list(s.get("targets") or [])[:40]) if b]
    except Exception:
        return None


PLAYER_MIN = 0.75      # share of the frames with a player in which the policy must put its player box on the real player
OBJECT_MIN = 0.5       # share of the expected hazards and targets (pooled over frames) the policy must have a box on
JUNK_MAX = 3           # a frame with more than JUNK_MAX x expected + 3 boxes is mostly junk (text, background, a grid of specks)


def _near(a, b, screen_w):
    tol = max(0.02 * screen_w, 0.75 * max(b[2], b[3]))
    return math.hypot(a[0] - b[0], a[1] - b[1]) <= tol


def _hit(expected, boxes, screen_w):
    return any(_near(b, expected, screen_w) for b in boxes)


def grade(frames, seens, screen_w, strict_none=True):
    """frames: the spec frames; seens: for each one, the policy's (player, hazards, targets) or None. Returns (numbers dict, problem sentence or None)."""
    pl_n = pl_ok = ob_n = ob_ok = 0
    junk, wrong_none, notes = 0, 0, []
    for k, (f, s) in enumerate(zip(frames, seens), 1):
        pl, haz, tar = s if s else (None, [], [])
        exp_pl = f.get("player")
        if exp_pl is None:
            if pl is not None and strict_none:
                wrong_none += 1
                notes.append(f"frame {k}: there is no player on this screen but the policy boxed one at ({pl[0]:.0f}, {pl[1]:.0f})")
        else:
            pl_n += 1
            if pl is not None and _near(pl, exp_pl, screen_w):
                pl_ok += 1
            else:
                notes.append(f"frame {k}: the player is near ({exp_pl[0]:.0f}, {exp_pl[1]:.0f}) but the policy " + ("boxed nothing" if pl is None else f"boxed ({pl[0]:.0f}, {pl[1]:.0f})"))
        exp_obj = list(f.get("hazards") or []) + [t for t in (f.get("targets") or []) if t not in (f.get("hazards") or [])]
        got = list(haz) + list(tar)
        miss = []
        for e in exp_obj:
            ob_n += 1
            if _hit(e, got, screen_w):
                ob_ok += 1
            else:
                miss.append(e)
        if miss:
            notes.append(f"frame {k}: no box on {len(miss)} of {len(exp_obj)} hazards/targets, e.g. near ({miss[0][0]:.0f}, {miss[0][1]:.0f})")
        if len(got) > JUNK_MAX * max(1, len(exp_obj)) + 3:
            junk += 1
            notes.append(f"frame {k}: {len(got)} boxes for about {len(exp_obj)} real objects: most are not objects (text, background, noise)")
    nums = dict(player=(pl_ok, pl_n), objects=(ob_ok, ob_n), junk_frames=junk, wrong_none=wrong_none)
    bad = []
    if pl_n and pl_ok < PLAYER_MIN * pl_n:
        bad.append(f"the player box is on the real player in only {pl_ok} of {pl_n} test frames")
    if ob_n and ob_ok < OBJECT_MIN * ob_n:
        bad.append(f"only {ob_ok} of {ob_n} real hazards/targets have a box")
    if junk:
        bad.append(f"{junk} frames are full of boxes that are not objects")
    if wrong_none:
        bad.append(f"it boxed a player on {wrong_none} screens that have none")
    if not bad:
        return nums, None
    return nums, "; ".join(bad) + ". " + " | ".join(notes[:4])


import re

_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def _boxes(text, w, h):
    """'10 20 30 40; 50 60 70 80' (percent x_min y_min x_max y_max of the picture) -> [[cx, cy, bw, bh]] in pixels. Anything that is not a sane box is dropped."""
    nums = [float(v) for v in _NUM.findall(text or "")]
    out = []
    for i in range(0, len(nums) - 3, 4):
        x0, y0, x1, y1 = nums[i:i + 4]
        if 0 <= x0 < x1 <= 100 and 0 <= y0 < y1 <= 100:
            out.append([(x0 + x1) / 2 * w / 100, (y0 + y1) / 2 * h / 100, (x1 - x0) * w / 100, (y1 - y0) * h / 100])
    return out


def parse_annotation(reply, w, h):
    """The model's answer 'PLAYER: x0 y0 x1 y1 | NONE / HAZARDS: ...; ... / TARGETS: ...' -> a spec frame {'player', 'hazards', 'targets'} in pixels, or None when there is no PLAYER line."""
    lines = {}
    for ln in (reply or "").splitlines():
        m = re.match(r"\s*\**\s*(PLAYER|HAZARDS?|TARGETS?)\s*\**\s*:\s*(.*)", ln, re.I)
        if m:
            lines[m.group(1).upper()[:3]] = m.group(2)
    if "PLA" not in lines:
        return None
    pl = _boxes(lines["PLA"], w, h)
    if not pl and not re.search(r"none|no player|not visible|n/a", lines["PLA"], re.I):
        return None                                   # a PLAYER line with neither a box nor NONE: not understood
    return {"player": pl[0] if pl else None, "hazards": _boxes(lines.get("HAZ", ""), w, h)[:30], "targets": _boxes(lines.get("TAR", ""), w, h)[:30]}


def describe(frames, limit=8):
    """The spec as text for the policy writer: what each test frame shows, in pixels."""
    out = []
    for k, f in enumerate(frames, 1):
        def one(b):
            return f"({b[0]:.0f}, {b[1]:.0f}) {b[2]:.0f}x{b[3]:.0f}"
        pl = f.get("player")
        out.append(f"  frame {k}: player " + (one(pl) if pl else "none on this screen")
                   + "; hazards " + ("; ".join(one(b) for b in f.get("hazards", [])[:limit]) or "none")
                   + "; targets " + ("; ".join(one(b) for b in f.get("targets", [])[:limit]) or "none"))
    return "\n".join(out)
