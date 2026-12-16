"""Count hits a recorded run took: the lives icons (small green ships in the top-left row) fall by one. Median over 5 frames so JPEG noise and the player's own ship passing over the row do not count.
    python lab/hits.py lab/out/<run>/frames   (frames at 640x400, 5 per second)"""
import sys, glob
import numpy as np, cv2
from PIL import Image


def lives(f):
    a = np.asarray(Image.open(f).convert("RGB")).astype(int)
    h, w = a.shape[:2]
    top = a[:int(h * 0.05), :int(w * 0.25)]
    m = ((top[..., 1] - np.maximum(top[..., 0], top[..., 2])) > 25) & (top[..., 1] > 120)
    n, _, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    return sum(1 for i in range(1, n) if st[i][4] >= 6)


def hits(folder):
    fs = sorted(glob.glob(folder + "/*.jpg"))
    L = np.array([lives(f) for f in fs])
    med = np.array([np.median(L[max(0, i - 2):i + 3]) for i in range(len(L))])
    out, cur = [], None
    for i, v in enumerate(med):
        if v == 0:
            continue                       # title or game over screen: no icons
        if cur is not None and v < cur:
            out += [i] * int(cur - v)
        cur = v if cur is None or v < cur or v > cur + 0 else cur
        cur = v
    return fs, med, out


if __name__ == "__main__":
    fs, med, out = hits(sys.argv[1])
    print(f"{len(fs)} frames ({len(fs) / 5:.0f} s), lives icons at start {med[med > 0][:1]}, hits at frames {out}")
