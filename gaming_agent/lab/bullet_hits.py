"""For every hit a recorded run took (lives icon fell, lab/hits.py): was an enemy (blue) bullet next to the ship in the frames before, and how early did the bullet finder see it?
    python lab/bullet_hits.py <run name under lab/out>"""
import sys, glob, math
import numpy as np
from PIL import Image
sys.path.insert(0, "lab"); sys.path.insert(0, ".")
import bullets as B, hits as H
import haiku_flow as HF            # the finder compiler and its harness (needs lab/out/haiku_flow/find_final.py)
AC = HF.AC

run = sys.argv[1]
fs, med, hit_frames = H.hits(f"lab/out/{run}/frames")
find = AC.compile_find(open("lab/out/haiku_flow/find_final.py", encoding="utf8").read())
rows = []
for t in hit_frames:
    lo = max(0, t - 12)
    win = [np.asarray(Image.open(f).convert("RGB")) for f in fs[max(0, t - 30):t + 1]]
    st = B.static_mask(win)
    state, tr = {}, {}
    for k in range(max(0, t - 16), t + 1):
        im = np.asarray(Image.open(fs[k]).convert("RGB").resize((1600, 1000), Image.NEAREST))
        try:
            r = find(AC._view(AC.PA.PolicyScene(1600, 1000, [], 1.0, rgb=im, state=state)))
        except Exception:
            r = None
        if r and r.get("player"):
            tr[k] = (r["player"]["cx"] / 2.5, r["player"]["cy"] / 2.5, r)
    still = {k for k in tr if sum(1 for j in (k - 1, k + 1) if j in tr and abs(tr[j][0] - tr[k][0]) < 1 and abs(tr[j][1] - tr[k][1]) < 1) >= 1}      # a box that does not move at all is an icon, not the ship
    ok = sorted(k for k in tr if k not in still)
    ship, last = None, None
    if ok:
        k0 = ok[-1]
        ship, last = (tr[k0][0], tr[k0][1], k0), tr[k0][2]
    near = {}
    if ship:
        for k in range(max(0, ship[2] - 3), min(len(fs) - 1, ship[2] + 2) + 1):
            bs = [b for b in B.detect(np.asarray(Image.open(fs[k]).convert("RGB")), st) if 170 <= b["hue"] <= 250]
            if bs:
                near[ship[2] - k] = min(math.hypot(b["cx"] - ship[0], b["cy"] - ship[1]) for b in bs)
    def dist(kind):
        return min((math.hypot(b['cx'] / 2.5 - ship[0], b['cy'] / 2.5 - ship[1]) for b in (last or {}).get(kind, [])), default=None) if ship else None
    dh, dt = dist('hazards'), dist('targets')
    rows.append((t, ship is not None, near, dh, dt))
    print(f"hit at frame {t} ({t / 5:.0f} s): ship {'seen at frame %d' % ship[2] if ship else 'NOT found'}; nearest blue bullet to the ship's last position by frames relative to the last frame it was seen (+ = before): " + ", ".join(f"-{d}: {v:.0f}" for d, v in sorted(near.items())))
close = sum(1 for _, s, n, *_ in rows if s and any(v < 45 for d, v in n.items()))
near_h = sum(1 for r in rows if r[3] is not None and r[3] < 40); near_t = sum(1 for r in rows if r[4] is not None and r[4] < 40)
print(f"{run}: of {len(rows)} hits, an asteroid within 40 px of the ship at the hit: {near_h}; a rival ship within 40 px: {near_t}")
print(f"\n{run}: {len(rows)} hits, {close} with a blue bullet within 45 px of the ship's last seen position (from 3 frames before to 2 frames after)")
