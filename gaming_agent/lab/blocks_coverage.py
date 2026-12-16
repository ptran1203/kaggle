"""Is the player always among the candidate blocks? Ground truth = the player box of a finder that was checked by eye (lab/out/haiku_flow/find_final.py, asteroid only)
on every frame of a run where it finds the player and the box moves. Covered = a candidate block whose centre is within 12 px of the box centre (640 px wide frames) and of a similar size.
    python lab/blocks_coverage.py <run name under lab/out> [first last]"""
import sys, glob
import numpy as np
from PIL import Image
sys.path.insert(0, "lab"); sys.path.insert(0, ".")
import blocks as B
import haiku_flow as HF
AC = HF.AC

run = sys.argv[1]
fs = sorted(glob.glob(f"lab/out/{run}/frames/*.jpg"))
lo, hi = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (15, len(fs) - 2)
find = AC.compile_find(open("lab/out/haiku_flow/find_final.py", encoding="utf8").read())
state, truth = {}, {}
for k in range(lo, hi):
    im = np.asarray(Image.open(fs[k]).convert("RGB").resize((1600, 1000), Image.NEAREST))
    try:
        r = find(AC._view(AC.PA.PolicyScene(1600, 1000, [], 1.0, rgb=im, state=state)))
    except Exception:
        r = None
    if r and r.get("player"):
        p = r["player"]; truth[k] = (p["cx"] / 2.5, p["cy"] / 2.5, p["w"] / 2.5, p["h"] / 2.5)
still = {k for k in truth if all(j in truth and abs(truth[j][0] - truth[k][0]) < 1 and abs(truth[j][1] - truth[k][1]) < 1 for j in (k - 1, k + 1))}
truth = {k: v for k, v in truth.items() if k not in still}
from collections import Counter
rep = Counter((round(v[0] / 4), round(v[1] / 4)) for v in truth.values())
n_all = len(truth)
truth = {k: v for k, v in truth.items() if rep[(round(v[0] / 4), round(v[1] / 4))] < 4}      # the same spot again and again is a fixed thing on the screen (the finder's mistake), not the player
print(f"{n_all - len(truth)} of {n_all} finder boxes dropped: the same spot in 4 or more frames")
frames = {}
def fr(i):
    if i not in frames: frames[i] = B.small(np.asarray(Image.open(fs[i]).convert("RGB")))
    return frames[i]
hit, miss, n_bl = 0, [], []
for k, (x, y, w, h) in sorted(truth.items()):
    stack = [fr(j) for j in range(k - 14, k + 1)]
    bl = B.blocks(stack, 14)
    n_bl.append(len(bl))
    ok = [b for b in bl if abs(b["cx"] - x) <= 12 and abs(b["cy"] - y) <= 12 and 0.3 < b["area"] / max(1, w * h) < 4]
    if ok: hit += 1
    else: miss.append(k)
print(f"{run}: finder's player on {len(truth)} moving frames (of {hi - lo}); covered by a candidate block in {hit} ({100 * hit / max(1, len(truth)):.0f}%); candidates per frame median {int(np.median(n_bl)) if n_bl else 0}")
print("missed frames:", miss[:40])
