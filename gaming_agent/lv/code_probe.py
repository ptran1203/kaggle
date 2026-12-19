"""Probes: the writer tests its beliefs about the game on the real pixels before it writes any code.

The model writes a short snippet (numpy / cv2 on the recorded pictures), sees the numbers it printed and the pictures with what its masks selected painted on them,
and so finds out whether "the player is dark" or "hazards are orange" is true. Same sandbox as the policy (no imports, no files)."""
import math

import cv2 as REAL_CV2
import numpy as np

from lv import policy_api as PA
from lv.code_check import CV2, SAFE

MAX_TEXT = 1500                 # characters of output shown back to the model
MAX_MARKED = 3                  # marked pictures sent back
COLOURS = [("magenta", (255, 0, 255)), ("cyan", (0, 255, 255)), ("lime", (80, 255, 0)), ("red", (255, 0, 0))]


def run_probe(code, shots):
    """Run a probe on the test pictures. shots as in code_check.run_on_pictures. Returns (text for the model, [(picture number, marked uint8 array)])."""
    out, marks = [], {}
    n_masks = [0]

    def show(*a):
        out.append(" ".join(str(x) for x in a))

    def mark(i, mask, name=""):
        """Paint a boolean (h, w) mask on picture i (1 = the first) so you can see what it selected; the pixel count is printed for you."""
        s = shots[int(i) - 1]
        m = np.asarray(mask)
        if m.shape != (s["h"], s["w"]):
            raise ValueError(f"the mask is {m.shape[1]}x{m.shape[0]} but picture {int(i)} is {s['w']}x{s['h']}: a mask from scene.small(step) or scene.diff(k, step) is smaller; build masks on scene.rgb")
        m = m.astype(bool)
        label, colour = COLOURS[n_masks[0] % len(COLOURS)]
        n_masks[0] += 1
        marks.setdefault(int(i), []).append((m, colour))
        out.append(f"mask {name or n_masks[0]} on picture {int(i)} is painted {label}: {int(m.sum())} pixels" + (f", centre ({int(np.nonzero(m)[1].mean())}, {int(np.nonzero(m)[0].mean())})" if m.any() else " (it selected nothing)"))

    scenes = [PA.PixelView(PA.PolicyScene(s["w"], s["h"], [], s["t"], rgb=s["rgb"], state={}, past=s["past"])) for s in shots]
    env = {"__builtins__": SAFE, "math": math, "np": PA.np_for_policy(), "scenes": scenes, "show": show, "mark": mark}
    if CV2 is not None:
        env["cv2"] = CV2
    try:
        exec(compile(code, "<probe>", "exec"), env)
    except Exception as e:
        out.append(f"ERROR: {type(e).__name__}: {str(e)[:300]}")
    text = chr(10).join(out)
    if len(text) > MAX_TEXT:
        text = text[:MAX_TEXT] + " ...(cut)"
    marked = []
    for i in sorted(marks)[:MAX_MARKED]:
        a = np.array(shots[i - 1]["rgb"], dtype=np.uint8)
        for m, colour in marks[i]:
            big = REAL_CV2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) if m.sum() < 0.02 * m.size else m        # small things stay visible after the picture is shrunk
            a[big] = colour
        marked.append((i, a))
    return text or "(the probe printed nothing and marked nothing)", marked
