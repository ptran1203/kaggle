"""Offline check of a written control policy: replay of recorded gameplay, CPU only (lab/).

Build the environment first: python lab/build_env.py ...  (see lab/README.md)

    python lab/check_policy.py check <game> <policy.py> [--clips dev1,dev2,live] [--sheet]
    python lab/check_policy.py blobs <game> <clip> <tick>        # the blob list the real pipeline would give for that frame

`check` does what the real pipeline does with a freshly written policy:
  1. compile it in the same sandbox (limited builtins, math, np, cv2)
  2. SELF-CHECK on the last 15 scenes of the first clip: must not raise, must answer in <120 ms per call on average
     (building scene.rgb is not counted), and must not return the same output for all of them
  3. run it on every scene of the chosen clips (default: all dev clips), the way the live agent does:
     one call every 0.2 s, scene.t = seconds into the clip, scene.state kept between calls
and prints errors, ms per call, the share of steps that pressed nothing, the key histogram.
--sheet writes out/<game>_<clip>.jpg: 12 frames of the clip with the keys the policy returned, the aim point (red cross)
and the blob scene.me() followed (cyan box). The per-step trace goes to out/<game>_<clip>.txt.
Frames are the recorded screenshots (640x400); blob coordinates are in those pixels.
"""
import argparse, collections, json, math, os, sys, time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

BLOBS = os.environ.get("GGA_CODE_BLOBS", "0") == "1"      # same switch as agent_code.py: 0 = the policy gets no blob list
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from lv import policy_api as PA  # noqa: E402
from lv import scene as S1  # noqa: E402
from lv import scene2 as S2  # noqa: E402
S = S1 if os.environ.get("GGA_SCENE", "2") == "1" else S2          # the blob finder the live agent uses (agent_code.py: GGA_SCENE, default 2)

ROOT = Path(os.environ.get("LAB_ENV", HERE / "env"))                # lab/env/games/<game>/... made by lab/build_env.py (LAB_ENV overrides)
_w = np.zeros((2, 2), np.float32)          # numpy imports its method helpers lazily; do it here, outside the sandbox (the live agent has done it long before a policy runs)
for _f in ("sum", "mean", "max", "min", "any", "all", "argmax", "argmin", "std", "var", "prod", "cumsum", "nonzero", "clip", "round"):
    try:
        getattr(_w, _f)()
    except Exception:
        pass
SAFE = {k: getattr(__builtins__, k) if not isinstance(__builtins__, dict) else __builtins__[k]
        for k in ("abs", "min", "max", "sum", "len", "range", "sorted", "enumerate", "zip", "float", "int", "round", "list", "dict", "tuple",
                  "any", "all", "bool", "str", "reversed", "map", "filter", "isinstance", "set", "divmod", "pow")}
KEYS_OK = {"ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Space", "Enter", "Shift", "Control"} | set("abcdefghijklmnopqrstuvwxyz")
MOUSE = {"Mouse": "left", "RightMouse": "right"}
CANON = {k.lower(): k for k in sorted(KEYS_OK) + sorted(MOUSE)}
SELF_CHECK_S_PER_CALL = 0.12


def compile_policy(code, name="policy"):
    env = {"__builtins__": SAFE, "math": math, "np": PA.np_for_policy()}
    cv = PA.cv2_for_policy()
    if cv is not None:
        env["cv2"] = cv
    exec(compile(code, "<policy>", "exec"), env)                # one namespace, as in agent_code.py: module-level helpers are visible inside the function
    return env[name]


def handoff_reason(res):
    if res == "handoff":
        return ""
    if isinstance(res, tuple) and len(res) == 2 and res[0] == "handoff":
        return str(res[1])[:80]
    return None


def parse_out(res, w, h):
    aim = None
    if isinstance(res, tuple) and len(res) == 2 and isinstance(res[0], (list, tuple, str)) and res[0] != "handoff":
        res, aim = res
    if res is None:
        res = []
    if isinstance(res, str):
        res = [res]
    if isinstance(res, (list, tuple)):
        res = [CANON.get(k.lower(), k) if isinstance(k, str) else k for k in res]
    if not isinstance(res, (list, tuple)) or any(k not in KEYS_OK and k not in MOUSE for k in res):
        raise ValueError(f"returned {str(res)[:80]}, which is not a list of allowed key names")
    buttons = [MOUSE[k] for k in res if k in MOUSE]
    keys = [k for k in res if k in KEYS_OK][:3]
    if aim is not None:
        aim = (max(0, min(w - 1, int(aim[0]))), max(0, min(h - 1, int(aim[1]))))
    return keys, buttons, aim


def load_live(game, root):
    """games/<game>/live/*.jpg: frames from the real game (saved by run_lab.py with GGA_TRACE=1, every 6th step). No velocities (the frames are 1.2 s apart)."""
    files = sorted((root / "games" / game / "live").glob("*.jpg"))
    return [dict(tick=int(f.stem.lstrip("step") or 0), t=round(1.2 * i, 2), img=Image.open(f).convert("RGB"), scn=S.analyze(Image.open(f).convert("RGB"))) for i, f in enumerate(files)]


def load_clip(game, clip, root=ROOT):
    if clip == "live":
        return load_live(game, root)
    meta = json.load(open(root / "games" / game / "clips.json"))[clip]
    scenes, prev = [], None
    for i, m in enumerate(meta):
        img = Image.open(root / "games" / game / "clips" / clip / f"{m['tick']:05d}.jpg").convert("RGB")
        scn = S.analyze(img, prev, None if prev is None else m["t"] - meta[i - 1]["t"])
        prev = scn
        scenes.append(dict(tick=m["tick"], t=m["t"], img=img, scn=scn))
    return scenes[2:] if len(scenes) > 3 else scenes          # the first two frames only warm up the velocities


def _past(scenes, i):
    """past(k) for scene i: the frame k steps earlier of the clip (the live agent keeps the 4 frames before the current one)."""
    return lambda k: np.asarray(scenes[i - k]["img"], dtype=np.uint8) if 1 <= k <= 4 and i - k >= 0 else None


def self_check(fn, scenes):
    outs, t0, state, built = [], time.time(), {}, []
    for s in scenes[-15:]:
        try:
            img = s["img"]
            sc = PA.PolicyScene(s["scn"]["w"], s["scn"]["h"], (s["scn"]["blobs"] if BLOBS else []), 1.0, rgb=lambda i=img: np.asarray(i, dtype=np.uint8), state=state, past=_past(scenes, scenes.index(s)))
            built.append(sc)
            res = fn(sc)
            if handoff_reason(res) is not None:
                outs.append((("handoff",), (), None))
                continue
            keys, buttons, aim = parse_out(res, s["scn"]["w"], s["scn"]["h"])
        except Exception as e:
            return f"it raised or returned something invalid ({repr(e)[:120]}) on a recorded scene"
        outs.append((tuple(keys), tuple(buttons), aim))
    spent = time.time() - t0 - sum(b.rgb_s for b in built)
    if spent > SELF_CHECK_S_PER_CALL * max(1, len(outs)):
        return f"it is too slow ({1000 * spent / max(1, len(outs)):.0f} ms per call; it must stay under {1000 * SELF_CHECK_S_PER_CALL:.0f}): use fewer pixel operations, or work on the blobs"
    if len(outs) >= 8 and len(set(outs)) == 1:
        return f"it returns the same output {list(outs[0][0])} for every recorded scene, so it does not react to the objects"
    return None


def run_clip(fn, scenes):
    """Live-agent style replay of one clip. Returns a list of per-step dicts."""
    state, rows, t0 = {}, [], scenes[0]["t"]
    for k, s in enumerate(scenes):
        sc = PA.PolicyScene(s["scn"]["w"], s["scn"]["h"], (s["scn"]["blobs"] if BLOBS else []), s["t"] - t0, rgb=lambda i=s["img"]: np.asarray(i, dtype=np.uint8), state=state, past=_past(scenes, k))
        t = time.perf_counter()
        row = dict(tick=s["tick"], t=round(s["t"] - t0, 2), err=None, handoff=None, keys=[], buttons=[], aim=None, me=None)
        try:
            res = fn(sc)
            ho = handoff_reason(res)
            if ho is not None:
                row["handoff"] = ho
            else:
                row["keys"], row["buttons"], row["aim"] = parse_out(res, sc.w, sc.h)
        except Exception as e:
            row["err"] = repr(e)[:160]
        row["ms"] = 1000 * (time.perf_counter() - t) - 1000 * sc.rgb_s
        row["me"] = state.get("_me")
        rows.append(row)
    return rows


def draw_sheet(scenes, rows, path, n=12):
    idx = [round(i * (len(scenes) - 1) / max(1, n - 1)) for i in range(n)] if len(scenes) > n else list(range(len(scenes)))
    cols = 4
    W, H = scenes[0]["img"].size
    sw, sh = W // 2, H // 2
    sheet = Image.new("RGB", (sw * cols, sh * ((len(idx) + cols - 1) // cols)), (40, 40, 40))
    for k, i in enumerate(idx):
        im = scenes[i]["img"].resize((sw, sh))
        d, r = ImageDraw.Draw(im), rows[i]
        if r["me"]:
            x, y = r["me"][0] / 2, r["me"][1] / 2
            d.rectangle([x - 9, y - 9, x + 9, y + 9], outline=(0, 255, 255), width=2)
        if r["aim"]:
            x, y = r["aim"][0] / 2, r["aim"][1] / 2
            d.line([x - 7, y, x + 7, y], fill=(255, 0, 0), width=2); d.line([x, y - 7, x, y + 7], fill=(255, 0, 0), width=2)
        label = f"t{r['t']} " + ("ERR" if r["err"] else "HANDOFF" if r["handoff"] is not None else "+".join(r["keys"] + [b.title() + "Mouse" for b in r["buttons"]]) or "none")
        d.rectangle([0, 0, sw, 12], fill=(0, 0, 0)); d.text((3, 1), label, fill=(255, 255, 0))
        sheet.paste(im, ((k % cols) * sw, (k // cols) * sh))
    sheet.save(path, quality=85)


def _box(it, default=16):
    """One perceived thing: a dict with cx, cy (and optionally w, h, label) or an (x, y) pair."""
    if isinstance(it, dict):
        return float(it["cx"]), float(it["cy"]), float(it.get("w", default)), float(it.get("h", default)), str(it.get("label", it.get("name", "")))
    return float(it[0]), float(it[1]), default, default, ""


def perceive(a, root, out, n_frames=8):
    """python lab/check_policy.py perceive <game> <file.py> [--clips dev1,dev3]
    The file must define perceive(scene) -> {'player': dict|(x,y)|None, 'hazards': [...], 'targets': [...]}  (items: {'cx','cy','w','h','label'} or (x, y)).
    Writes out/<game>_perceive.jpg: frames spread over the clips with the player (cyan), hazards (red) and targets (yellow) drawn, and prints the coordinates
    plus plain-number sanity checks: how often a player is found, how far it jumps between steps, how big it is, whether it ever moves."""
    fn = compile_policy(Path(a.arg).read_text(encoding="utf8"), "perceive")
    clips = a.clips.split(",") if a.clips else sorted(json.load(open(root / "games" / a.game / "clips.json")), key=lambda c: int(c.lstrip("devtst"))) + (["live"] if (root / "games" / a.game / "live").is_dir() else [])
    picked, stats = [], dict(frames=0, found=0, jumps=0, big=0, errs=0)
    for c in clips:
        scenes = load_clip(a.game, c, root)
        state, prev = {}, None
        for i, s in enumerate(scenes):
            sc = PA.PolicyScene(s["scn"]["w"], s["scn"]["h"], (s["scn"]["blobs"] if BLOBS else []), 0.0, rgb=lambda im=s["img"]: np.asarray(im, dtype=np.uint8), state=state)
            stats["frames"] += 1
            try:
                res = fn(sc) or {}
            except Exception as e:
                stats["errs"] += 1; res = {}
                if stats["errs"] == 1:
                    print("perceive raised:", repr(e)[:160])
            pl = res.get("player")
            if pl is not None:
                x, y, w, h, _ = _box(pl)
                stats["found"] += 1
                stats["big"] += (w * h > 0.05 * sc.w * sc.h)
                if prev is not None and math.hypot(x - prev[0], y - prev[1]) > 120:
                    stats["jumps"] += 1
                prev = (x, y)
            picked.append((c, s, res))
    step = max(1, len(picked) // n_frames)
    show = picked[::step][:n_frames]
    cols = 4
    W, H = show[0][1]["img"].size
    sw, sh = W // 2, H // 2
    sheet = Image.new("RGB", (sw * cols, sh * ((len(show) + cols - 1) // cols)), (40, 40, 40))
    for k, (c, s, res) in enumerate(show):
        im = s["img"].resize((sw, sh)); d = ImageDraw.Draw(im)
        for key, colour, wd in (("hazards", (255, 60, 60), 1), ("targets", (255, 220, 0), 1), ("player", (0, 255, 255), 2)):
            items = res.get(key) or []
            if key == "player":
                items = [items] if items else []
            for it in items:
                x, y, w, h, lab = _box(it)
                d.rectangle([(x - w / 2) / 2, (y - h / 2) / 2, (x + w / 2) / 2, (y + h / 2) / 2], outline=colour, width=wd + 1 if key == "player" else wd)
                if lab:
                    d.text(((x - w / 2) / 2, max(0, (y - h / 2) / 2 - 10)), lab[:12], fill=colour)
        d.rectangle([0, 0, sw, 12], fill=(0, 0, 0)); d.text((3, 1), f"{c} tick {s['tick']}  cyan=player red=hazard yellow=target", fill=(255, 255, 0))
        sheet.paste(im, ((k % cols) * sw, (k // cols) * sh))
        pl = res.get("player")
        print(f"{c} tick {s['tick']}: player={None if pl is None else tuple(round(v) for v in _box(pl)[:4])} hazards={len(res.get('hazards') or [])} targets={len(res.get('targets') or [])}")
    sheet.save(out / f"{a.game}_perceive.jpg", quality=85)
    f = stats
    print(f"SANITY: player found in {f['found']}/{f['frames']} steps; {f['jumps']} jumps over 120 px between steps (should be rare: the player does not teleport); "
          f"{f['big']} steps where the 'player' covers over 5% of the screen (a background band, not the player); {f['errs']} errors. Image: {out / (a.game + '_perceive.jpg')}")


def spec_check(a, root):
    """python lab/check_policy.py spec <game> <policy.py> [--spec file.json]
    Perception test cases (lab/specs/<game>.json: boxes made by looking at recorded frames, see lv/spec.py): the policy runs through each clip like the live agent
    (shared state, past frames) and the boxes in scene.state['seen'] on the test frames are graded: player found, hazards/targets found, junk."""
    from lv import spec as SP
    spec = json.load(open(a.spec or HERE / "specs" / f"{a.game}.json"))["frames"]
    fn = compile_policy(Path(a.arg).read_text(encoding="utf8"), "perceive" if "def perceive" in Path(a.arg).read_text(encoding="utf8") else "policy")
    seens, shown = [], {}
    for clip in sorted({f["clip"] for f in spec}):
        scenes = load_clip(a.game, clip, root)
        state = {}
        for i, s in enumerate(scenes):
            state.pop("seen", None)
            sc = PA.PolicyScene(s["scn"]["w"], s["scn"]["h"], (s["scn"]["blobs"] if BLOBS else []), s["t"] - scenes[0]["t"], rgb=lambda im=s["img"]: np.asarray(im, dtype=np.uint8), state=state, past=_past(scenes, i))
            try:
                res = fn(sc)
                if isinstance(res, dict) and "player" in res:          # a perceive(scene) file instead of a policy
                    state["seen"] = res
            except Exception:
                pass
            shown[(clip, s["tick"])] = SP.seen_of(state)
    seens = [shown.get((f["clip"], f["tick"])) for f in spec]
    W = load_clip(a.game, spec[0]["clip"], root)[0]["scn"]["w"]
    nums, problem = SP.grade(spec, seens, W)
    print(f"SPEC: player {nums['player'][0]}/{nums['player'][1]}, hazards+targets {nums['objects'][0]}/{nums['objects'][1]}, junk frames {nums['junk_frames']}, boxes on empty screens {nums['wrong_none']}")
    print("PASSED" if problem is None else "FAILED: " + problem)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "blobs", "perceive", "spec"])
    ap.add_argument("game")
    ap.add_argument("arg")
    ap.add_argument("tick", nargs="?")
    ap.add_argument("--clips", default=None)
    ap.add_argument("--sheet", action="store_true")
    ap.add_argument("--spec", default=None)
    ap.add_argument("--root", default=str(ROOT))
    a = ap.parse_args()
    root = Path(a.root)
    out = root / "out"
    out.mkdir(exist_ok=True)
    if a.cmd == "perceive":
        perceive(a, root, out)
        return
    if a.cmd == "spec":
        spec_check(a, root)
        return
    if a.cmd == "blobs":
        for s in load_clip(a.game, a.arg, root):
            if s["tick"] == int(a.tick):
                print(S.describe(s["scn"], 40)); s["img"].save(out / "frame.jpg"); print("frame saved to", out / "frame.jpg")
        return
    clips = a.clips.split(",") if a.clips else sorted(json.load(open(root / "games" / a.game / "clips.json")), key=lambda c: (c.rstrip("0123456789"), int(c.lstrip("devtst"))))
    try:
        fn = compile_policy(Path(a.arg).read_text(encoding="utf8"))
    except Exception as e:
        print("COMPILE FAILED:", repr(e)); sys.exit(2)
    loaded = {c: load_clip(a.game, c, root) for c in clips}
    problem = self_check(fn, loaded[clips[0]])
    print("SELF-CHECK:", problem or "passed")
    total = collections.Counter(); ms = []; errs = 0; hand = 0; n = 0
    for c in clips:
        rows = run_clip(fn, loaded[c])
        errs += sum(1 for r in rows if r["err"]); hand += sum(1 for r in rows if r["handoff"] is not None); n += len(rows)
        ms += [r["ms"] for r in rows]
        for r in rows:
            total["+".join(r["keys"] + [b.title() + "Mouse" for b in r["buttons"]]) or "none"] += 1
        with open(out / f"{a.game}_{c}.txt", "w") as f:
            for r in rows:
                f.write(f"{r['tick']:5d} t={r['t']:6.2f} keys={'+'.join(r['keys'] + [b.title() + 'Mouse' for b in r['buttons']]) or 'none':28s} aim={r['aim']} me={r['me']} ms={r['ms']:.1f}"
                        + (f" ERR {r['err']}" if r["err"] else "") + (f" HANDOFF {r['handoff']}" if r["handoff"] is not None else "") + "\n")
        if a.sheet:
            draw_sheet(loaded[c], rows, out / f"{a.game}_{c}.jpg")
    idle = total.get("none", 0)
    print(f"{n} steps in {len(clips)} clips: {errs} errors, {hand} handoffs, mean {np.mean(ms):.1f} ms / call (max {max(ms):.1f}), pressed nothing in {100 * idle / n:.0f}%")
    print("most used outputs:", ", ".join(f"{k} x{v}" for k, v in total.most_common(6)))
    if a.sheet:
        print("sheets and traces in", out)


if __name__ == "__main__":
    main()
