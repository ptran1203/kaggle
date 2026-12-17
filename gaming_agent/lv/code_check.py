"""Checks on written code: compile it in the sandbox and run it on recorded pictures.

Used by lv/code_write.py (the writer) and agent_code.py (the controller)."""
import math, time

from lv import policy_api as PA

SELF_CHECK_S_PER_CALL = 0.12   # a written policy must answer in this many seconds on average on the recorded pictures (the step is 0.2 s; building the frame is not counted)
SAFE = {k: __builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k)
        for k in ("abs", "min", "max", "sum", "len", "range", "sorted", "enumerate", "zip", "float", "int", "round",
                  "list", "dict", "tuple", "any", "all", "bool", "str", "reversed", "map", "filter", "isinstance", "set", "divmod", "pow", "slice", "next", "iter", "Exception", "ValueError", "TypeError", "KeyError", "IndexError", "ZeroDivisionError", "AttributeError")}
MOUSE = {"Mouse": "left", "RightMouse": "right"}
KEYS_OK = {"ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Space", "Enter", "Shift", "Control"} | set("abcdefghijklmnopqrstuvwxyz")
CANON = {k.lower(): k for k in sorted(KEYS_OK) + sorted(MOUSE)}
CV2 = PA.cv2_for_policy()      # the limited OpenCV a policy may use (None when it is not installed)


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


def run_on_pictures(fn, shots):
    """Run a compiled policy on recorded pictures in time order with one shared state, as it runs live.
    shots: [{'t', 'w', 'h', 'rgb': array, 'past': function k -> array or None}]. Returns (text for the model, problem or None)."""
    state, lines, outs, spent = {}, [], [], 0.0
    for i, s in enumerate(shots, 1):
        state.pop("debug", None)
        scene = PA.PolicyScene(s["w"], s["h"], [], s["t"], rgb=s["rgb"], state=state, past=s["past"])
        t0 = time.perf_counter()
        try:
            res = fn(PA.PixelView(scene))
            ms = 1000 * (time.perf_counter() - t0 - scene.rgb_s)
            why = handoff_reason(res)
            if why is not None:
                outs.append(("handoff",))
                said = f"hands over to the general agent ({why or 'no reason'})"
            else:
                keys, buttons, aim = parse_out(res, s["w"], s["h"])
                outs.append((tuple(keys), tuple(buttons), aim))
                said = f"keys {keys + [b.title() + 'Mouse' for b in buttons]}" + (f", aim {aim}" if aim else "")
        except Exception as e:
            return f"picture {i}: it raised or returned something invalid ({repr(e)[:160]})", f"it raised or returned something invalid on picture {i} ({repr(e)[:120]})"
        spent += ms
        dbg = state.get("debug")
        lines.append(f"picture {i} (taken at {s['t']:.0f} s): {said}, {ms:.0f} ms" + (f"; scene.state['debug'] = {str(dbg)[:200]}" if dbg is not None else ""))
    avg = spent / max(1, len(shots))
    if avg > 1000 * SELF_CHECK_S_PER_CALL:
        return chr(10).join(lines), f"it is too slow ({avg:.0f} ms per call; it must stay under {1000 * SELF_CHECK_S_PER_CALL:.0f}): use fewer pixel operations (scene.small(step) for whole-screen work)"
    if len(shots) >= 3 and len(set(outs)) == 1:
        lines.append("note: the output is the same on every picture, so check that it reacts to what is on the screen")
    return chr(10).join(lines), None
