"""Numbered objects in a game frame: size, place, colour and whether each one moved since the previous picture.

A mask says where a colour is; it does not say which of the blue things is the player. This finds every compact patch of one colour class (no model, no game knowledge),
gives each a number, and tells the model (and the review trace) what it measured, so "the player" can be named by number, size and movement instead of guessed from a colour."""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

MIN_AREA = 8                # pixels (of the real frame) below which a patch is noise
MAX_OBJECTS = 20            # the biggest ones are kept (small targets are only 15 to 25 px: the cap must be above the number of fragments of big sprites)
BACKGROUND_SHARE = 0.04     # a colour class covering this much of the frame is background, not an object
MIN_FILL = 0.4              # area / bounding box: JPEG fringes around a sprite are thin rings, a sprite is not
CONTRAST = 90               # colour distance (sum of channel differences) from every background colour for a pixel to count as foreground: gradients and JPEG fringes are close, sprites are not
MERGE = 70                  # colour distance below which two foreground colours are the same one
SAME_PLACE = 3              # pixels: an object this close to a look-alike in the previous picture "stays"
LOOK_ALIKE = 60             # colour distance (sum of channel differences) for two patches to be the same object
MAX_MOVE = 0.25             # a look-alike further away than this share of the frame width is a different object ("new")


def _centres(a, key, mask, min_count):
    """Mean colours of the colour classes (3 bits per channel) that have at least min_count pixels among the masked pixels: (colours float array k x 3, class ids)."""
    k = key[mask]
    count = np.bincount(k, minlength=512)
    ids = np.nonzero(count >= min_count)[0]
    if len(ids) == 0:
        return np.zeros((0, 3)), ids
    ids = ids[np.argsort(-count[ids])]                           # biggest class first
    px = a[mask].astype(np.float64)
    cols = np.stack([np.bincount(k, weights=px[:, c], minlength=512)[ids] / count[ids] for c in range(3)], axis=1)
    return cols, ids


def find(rgb):
    """Objects of a frame (uint8 h x w x 3): list of dicts id (1 = first in reading order), x, y, w, h (bounding box), cx, cy, area, colour (mean rgb).
    1. background = the colours that cover BACKGROUND_SHARE of the frame; everything further than CONTRAST from all of them is foreground.
    2. each foreground pixel joins the nearest of the dominant foreground colours (a blurred or JPEG-smeared sprite stays one colour).
    3. connected patches of one colour are the objects."""
    a = np.asarray(rgb, dtype=np.uint8)
    h, w = a.shape[:2]
    q = (a >> 5).astype(np.int32)
    key = q[..., 0] * 64 + q[..., 1] * 8 + q[..., 2]
    bg, _ = _centres(a, key, np.ones((h, w), bool), int(BACKGROUND_SHARE * h * w))
    if len(bg) == 0:
        return []
    dist = np.full((h, w), 10 ** 6, np.int32)
    for c in bg:
        dist = np.minimum(dist, np.abs(a.astype(np.int32) - c.astype(np.int32)).sum(axis=2))
    fg = dist > CONTRAST
    cols, _ = _centres(a, key, fg, MIN_AREA)
    if len(cols) == 0:
        return []
    kept = []
    for c in cols:                                               # near-identical colours (one sprite smeared by JPEG or scaling) are one colour: the biggest class stands for them
        if all(np.abs(c - k).sum() >= MERGE for k in kept):
            kept.append(c)
    cols = np.array(kept[:40])
    px = a[fg].astype(np.int32)
    near = np.zeros(len(px), np.int32)
    best = np.full(len(px), 10 ** 6, np.int32)
    for i, c in enumerate(cols):
        d = np.abs(px - c.astype(np.int32)).sum(axis=1)
        better = d < best
        best[better], near[better] = d[better], i
    label = np.full((h, w), -1, np.int32)
    label[fg] = near
    found = []
    for i in range(len(cols)):
        m = (label == i).astype(np.uint8)
        if not m.any():
            continue
        n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
        for j in range(1, n):
            x, y, bw, bh, area = (int(v) for v in st[j])
            if area < MIN_AREA or area < MIN_FILL * bw * bh:
                continue
            colour = tuple(int(v) for v in a[y:y + bh, x:x + bw][lab[y:y + bh, x:x + bw] == j].mean(axis=0))
            found.append(dict(x=x, y=y, w=bw, h=bh, cx=int(cen[j][0]), cy=int(cen[j][1]), area=area, colour=colour))
    found = sorted(found, key=lambda o: -o["area"])[:MAX_OBJECTS]
    found.sort(key=lambda o: (o["y"] // 20, o["x"]))                 # reading order, rows of 20 px
    for i, o in enumerate(found, 1):
        o["id"] = i
    return found


def link(objs, prev, width):
    """Add o['move'] to each object: 'stays' (a look-alike of the same size is in the same place in the previous picture), 'moved dx,dy' (one is elsewhere, nearest first) or 'new'."""
    for o in objs:
        best, dist = None, None
        for p in prev or []:
            if sum(abs(u - v) for u, v in zip(o["colour"], p["colour"])) > LOOK_ALIKE or not 0.6 <= o["area"] / p["area"] <= 1.67:
                continue
            d = ((o["cx"] - p["cx"]) ** 2 + (o["cy"] - p["cy"]) ** 2) ** 0.5
            if dist is None or d < dist:
                best, dist = p, d
        if best is None or dist > MAX_MOVE * width:
            o["move"] = "new" if prev else "?"
        elif dist <= SAME_PLACE:
            o["move"] = "stays"
        else:
            o["move"] = f"moved {o['cx'] - best['cx']:+d},{o['cy'] - best['cy']:+d}"
    return objs


def line(o):
    shape = " thin" if max(o["w"], o["h"]) >= 6 * max(1, min(o["w"], o["h"])) else ""
    return f"#{o['id']} at ({o['cx']},{o['cy']}) {o['w']}x{o['h']} px{shape}, colour {o['colour']}, {o.get('move', '?')}"


def table(per_picture):
    """Text for the model: per picture k, one line per object (positions and sizes in pixels of the real frame)."""
    return chr(10).join(f"picture {k}: " + ("; ".join(line(o) for o in objs) or "no objects") for k, objs in enumerate(per_picture, 1))


def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except Exception:                                           # an old Pillow has only the small bitmap font
        return ImageFont.load_default()


def draw(im, objs, scale):
    """A copy of the picture with each object boxed (2 px, a colour that stands out on any background) and its number on a dark label (scale = picture width / real frame width)."""
    im = im.convert("RGB").copy()
    d = ImageDraw.Draw(im)
    font = _font(15)
    for o in objs:
        x0, y0 = o["x"] * scale - 3, o["y"] * scale - 3
        x1, y1 = (o["x"] + o["w"]) * scale + 3, (o["y"] + o["h"]) * scale + 3
        d.rectangle([x0, y0, x1, y1], outline=(255, 0, 90), width=2)
        t = str(o["id"])
        tw = d.textlength(t, font=font)
        ly = y0 - 17 if y0 >= 17 else y1 + 1
        d.rectangle([x0, ly, x0 + tw + 4, ly + 16], fill=(0, 0, 0))
        d.text((x0 + 2, ly), t, fill=(255, 255, 0), font=font)
    return im
