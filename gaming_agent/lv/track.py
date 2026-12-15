"""Velocity of blobs from one frame to the next: match each blob to the same object of the previous frame and divide the shift by dt.

The old rule (nearest blob of the same colour within 90 px) gave a velocity to almost every blob, wrongly when several blobs share a colour, and none to anything that moves more
than 90 px in a step: shots and fast objects, which are what a policy has to dodge or lead. Here:
  * a small object may move far (its search radius is up to `FAST` of the screen width), a big one only a little;
  * the search starts where the previous velocity says the object should now be (a shot keeps its speed), else where it was;
  * a match needs a similar size (area within a factor of 1.7) and prefers the same colour name; objects are matched one to one, cheapest first;
  * a blob without a match keeps velocity 0 and `vknown` False.
"""
import math

import numpy as np

FAST = 0.30          # search radius of the smallest objects, as a share of the screen width
SAME_PLACE = 40.0    # old blobs this close to each other count as pieces of one object
NEAR = 90.0          # a match this close is taken even when there are look-alikes
SLOW = 0.075         # ... and of the biggest ones


def changed_share(diff, b, scale):
    """Share of the pixels of the blob's box that changed between the two frames (diff: bool array at 1/scale of the screen)."""
    x0, x1 = max(0, int((b["cx"] - b["w"] / 2) / scale)), max(1, int((b["cx"] + b["w"] / 2) / scale) + 1)
    y0, y1 = max(0, int((b["cy"] - b["h"] / 2) / scale)), max(1, int((b["cy"] + b["h"] / 2) / scale) + 1)
    box = diff[y0:y1, x0:x1]
    return float(box.mean()) if box.size else 0.0


def assign_velocity(blobs, prev_blobs, dt, width, size_ratio=1.7, color_penalty=0.35, moved=None, prev_gone=None):
    """moved[i]: blob i sits on pixels that changed since the last frame; prev_gone[j]: the old blob j's box changed. When given, only those two take part in the match:
    a still blob is not a candidate for anything, so look-alikes do not make a still thing look fast."""
    for b in blobs:
        b["vknown"] = False
    if not blobs or not prev_blobs or not dt or dt <= 0:
        return blobs
    bx = np.array([[b["cx"], b["cy"], b["area"]] for b in blobs], float)
    pv = np.array([[p["cx"], p["cy"], p["area"], p.get("vx", 0), p.get("vy", 0)] for p in prev_blobs], float)
    side = np.sqrt(np.maximum(1, bx[:, 2]))
    reach = width * (SLOW + (FAST - SLOW) / (1 + side / 30.0))                       # side 6 px -> ~0.26 of the width, side 100 px -> ~0.12
    ratio = (pv[None, :, 2] + 1) / (bx[:, None, 2] + 1)
    d_pred = np.hypot(bx[:, None, 0] - (pv[None, :, 0] + pv[None, :, 3] * dt), bx[:, None, 1] - (pv[None, :, 1] + pv[None, :, 4] * dt))      # where it should be if it kept its velocity
    d_old = 1.15 * np.hypot(bx[:, None, 0] - pv[None, :, 0], bx[:, None, 1] - pv[None, :, 1])
    d = np.minimum(d_pred, d_old)
    same = np.array([[p.get("name") == b.get("name") for p in prev_blobs] for b in blobs]) if len(blobs) * len(prev_blobs) < 200000 else np.ones((len(blobs), len(prev_blobs)), bool)
    cost = d / reach[:, None] + np.where(same, 0.0, color_penalty) + 0.15 * np.abs(np.log(ratio))
    ok = (ratio >= 1 / size_ratio) & (ratio <= size_ratio) & (d <= reach[:, None]) & (cost <= 1.0)
    if moved is not None and prev_gone is not None:
        ok &= np.asarray(moved, bool)[:, None] & np.asarray(prev_gone, bool)[None, :]
    for i in np.nonzero(ok.any(axis=1))[0]:                                            # a far match counts only when the look-alikes of the old frame are all at one place:
        cols = np.nonzero(ok[i])[0]                                                    # (pieces of one sprite sit together; two separate look-alikes make a long jump a guess)
        best = cols[np.argmin(cost[i, cols])]
        if d[i, best] > NEAR and np.hypot(pv[cols, 0] - pv[best, 0], pv[cols, 1] - pv[best, 1]).max() > SAME_PLACE:
            ok[i] = False
    bi, pi = np.nonzero(ok)
    order = np.argsort(cost[bi, pi], kind="stable")
    used_b, used_p = set(), set()
    for k in order:
        i, j = int(bi[k]), int(pi[k])
        if i in used_b or j in used_p:
            continue
        used_b.add(i); used_p.add(j)
        b, p = blobs[i], prev_blobs[j]
        b["vx"], b["vy"], b["vknown"] = round((b["cx"] - p["cx"]) / dt), round((b["cy"] - p["cy"]) / dt), True
    return blobs
