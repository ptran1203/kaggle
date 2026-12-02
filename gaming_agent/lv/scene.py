"""Generic scene analyzer (no game knowledge): a frame -> coloured blobs with position, size and velocity.

The point is to give a language model MEASURED numbers (where things are, how fast they move) instead of asking it to
estimate pixels from an image. analyze() quantises colours, drops the background colours, and labels connected blobs.
Coordinates are in screenshot pixels (the 1600x1000 viewport), velocities in pixels / second.
"""
import numpy as np
from PIL import Image
from scipy import ndimage

PALETTE = {"black": (0, 0, 0), "white": (255, 255, 255), "gray": (128, 128, 128), "red": (220, 30, 30),
           "orange": (255, 150, 0), "yellow": (240, 220, 40), "green": (40, 190, 60), "cyan": (40, 210, 220),
           "blue": (40, 110, 240), "purple": (140, 60, 200), "pink": (240, 130, 190), "brown": (140, 90, 50),
           "peach": (255, 222, 173)}


def color_name(rgb):
    return min(PALETTE, key=lambda n: sum((a - b) ** 2 for a, b in zip(PALETTE[n], rgb)))


def analyze(img: Image.Image, prev=None, dt=None, scale=2, min_area=6, max_blobs=40):
    """Returns {'w','h','blobs':[{name,cx,cy,w,h,area,vx,vy}]}; `prev` is the previous result (for velocities)."""
    W, H = img.size
    a = np.asarray(img.convert("RGB").resize((W // scale, H // scale), Image.BILINEAR), dtype=np.int16)
    q = a // 40
    key = q[..., 0] * 64 + q[..., 1] * 8 + q[..., 2]
    ids, counts = np.unique(key, return_counts=True)
    order = np.argsort(-counts)
    total = key.size
    background = {ids[i] for i in order[:2] if counts[i] > 0.15 * total}      # the two biggest colours, if they are large
    blobs = []
    for k, c in zip(ids, counts):
        if k in background or c < min_area or c > 0.12 * total:
            continue
        labels, n = ndimage.label(key == k)
        for i, box in enumerate(ndimage.find_objects(labels), 1):
            ys, xs = box
            area = int((labels[box] == i).sum())
            if area < min_area:
                continue
            rgb = a[box][labels[box] == i].mean(axis=0)
            blobs.append(dict(name=color_name(rgb), cx=round((xs.start + xs.stop) / 2 * scale), cy=round((ys.start + ys.stop) / 2 * scale),
                              w=round((xs.stop - xs.start) * scale), h=round((ys.stop - ys.start) * scale), area=area * scale * scale,
                              vx=0.0, vy=0.0))
    blobs.sort(key=lambda b: -b["area"])
    blobs = blobs[:max_blobs]
    if prev and dt and dt > 0:
        for b in blobs:                                   # nearest same-colour blob before = the same object
            cand = [p for p in prev["blobs"] if p["name"] == b["name"] and abs(p["cx"] - b["cx"]) < 90 and abs(p["cy"] - b["cy"]) < 90]
            if cand:
                p = min(cand, key=lambda p: (p["cx"] - b["cx"]) ** 2 + (p["cy"] - b["cy"]) ** 2)
                b["vx"], b["vy"] = round((b["cx"] - p["cx"]) / dt), round((b["cy"] - p["cy"]) / dt)
    return {"w": W, "h": H, "blobs": blobs}


def describe(scene, limit=30):
    """Compact text for a prompt: one line per blob, grouped by colour."""
    lines = [f"screen {scene['w']}x{scene['h']} px; blobs (colour, centre x,y, size w x h, velocity vx,vy px/s):"]
    for b in sorted(scene["blobs"], key=lambda b: (b["name"], b["cy"], b["cx"]))[:limit]:
        lines.append(f"- {b['name']:7s} ({b['cx']},{b['cy']}) {b['w']}x{b['h']} v=({b['vx']},{b['vy']})")
    return "\n".join(lines)
