"""Bullet finder (lab): small, elongated, colourful blobs that are not part of a big object and not fixed HUD, found per frame with no colour hard-coded; the hue only labels the kind.
Works on any frame size: sizes are relative to the width. Use detect(rgb, static) -> [{'cx','cy','w','h','hue','rgb'}]."""
import numpy as np
import cv2


def colourful(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return (hsv[..., 1] > 90) & (hsv[..., 2] > 110), hsv[..., 0]


def static_mask(frames):
    """Pixels that are colourful in most of the frames (HUD, lives icons, score): never bullets."""
    ms = [colourful(f)[0] for f in frames]
    return np.mean(ms, 0) > 0.6


def detect(rgb, static=None):
    h, w = rgb.shape[:2]
    s = w / 640.0
    m, hue = colourful(rgb)
    if static is not None:
        m &= ~cv2.dilate(static.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    n, lab, st, ce = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    r = int(max(3, 6 * s))
    bright = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 2] > 110
    out = []
    for i in range(1, n):
        x, y, bw, bh, area = st[i]
        pts = np.argwhere(lab[y:y + bh, x:x + bw] == i)[:, ::-1].astype(np.float32)
        (_, _), (rw, rh), _ = cv2.minAreaRect(pts) if len(pts) >= 3 else ((0, 0), (bw, bh), 0)      # the rotated box: a diagonal streak is long and thin even when its upright box is square
        long_, short = max(rw, rh), max(1.0, min(rw, rh))
        if area < 3 * s * s or area > 160 * s * s or short > 5 * s or long_ < 3 * s:
            continue
        if long_ / short < 1.6 and long_ > 5 * s:      # a round speck bigger than a few pixels is not a streak
            continue
        y0, y1, x0, x1 = max(0, y - r), min(h, y + bh + r), max(0, x - r), min(w, x + bw + r)
        own = (lab[y0:y1, x0:x1] == i).astype(np.uint8)
        ring = (cv2.dilate(own, np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0) & (cv2.dilate(own, np.ones((5, 5), np.uint8)) == 0)
        if (bright[y0:y1, x0:x1] & ring).sum() > 2:
            continue                                        # something bright sits next to it (a ship's white outline, a rock): a piece of a bigger thing, not a bullet in open space
        px = rgb[st[i][1]:st[i][1] + bh, x:x + bw][m[st[i][1]:st[i][1] + bh, x:x + bw]]
        out.append({"cx": float(ce[i][0]), "cy": float(ce[i][1]), "w": float(bw), "h": float(bh), "hue": float(np.median(hue[st[i][1]:st[i][1] + bh, x:x + bw][m[st[i][1]:st[i][1] + bh, x:x + bw]])) * 2, "rgb": tuple(int(v) for v in np.median(px, 0))})
    return out
