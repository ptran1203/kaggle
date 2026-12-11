"""Harness scaffolds that work on the picture itself, with no model and no game knowledge:

  find_blobs   objects that stand out by colour (a colour that fills only a small share of the picture), as boxes in the 0-999 units
  draw_marks   small numbers on those objects, so the actor can answer `mark 7` instead of reading coordinates
  StableIds    an object keeps its number from one picture to the next

Off unless GGA_MARKS=1 (lv/actor.py, lv/core.py). scipy is used when present; without it the blobs list is empty and the marks do nothing."""
import numpy as np
from PIL import Image, ImageDraw

try:
    from scipy import ndimage as _ndi
except Exception:                                   # no scipy: no blobs, so no marks
    _ndi = None

MIN_AREA = 0.00015          # smallest blob, as a share of the picture area (after growing it by 2 px)
MAX_AREA = 0.08             # largest blob
DOMINANT = 0.08             # a hue band that holds this share of the coloured pixels is the scene (floor, walls), not an object


def find_blobs(img, max_blobs=14, side=720):
    """[{'id', 'x', 'y' (centre, 0-999), 'x0', 'y0', 'x1', 'y1' (box, 0-999), 'px' (pixel box), 'colour' (mean RGB), 'area', 'cls' (colour class)}], most conspicuous first,
    numbered 1.. in reading order (top to bottom, left to right) so the numbers are stable between frames. Empty without scipy."""
    if _ndi is None:
        return []
    im = img.convert('RGB')
    k = min(1.0, side / max(im.size))
    if k < 1.0:
        im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.BILINEAR)
    a = np.asarray(im)
    h, w = a.shape[:2]
    hsv = np.asarray(im.convert('HSV')).astype(np.float32)
    hue, sat, val = hsv[..., 0] * 360 / 255, hsv[..., 1] / 255, hsv[..., 2] / 255
    coloured = (sat > 0.3) & (val > 0.5)
    band = (hue // 15).astype(np.int32) % 24
    count = np.bincount(band[coloured], minlength=24)
    scene = (count / max(1, count.sum())) >= DOMINANT            # the hues that fill the picture are its floor and walls: objects are what is NOT in those hues
    fg = coloured & ~scene[band]
    bright = val > 0.88
    if bright.mean() < 0.03:                                     # near-white things (a stairs icon, a cursor) when little of the picture is that bright
        fg |= bright
    mask = _ndi.binary_dilation(fg, iterations=2)
    lab, n = _ndi.label(mask)
    out = []
    for i, sl in enumerate(_ndi.find_objects(lab), 1):
        if sl is None:
            continue
        reg = lab[sl] == i
        area = int(reg.sum())
        bh, bw = reg.shape
        if area < MIN_AREA * h * w or area > MAX_AREA * h * w or max(bh, bw) > 0.35 * max(h, w):
            continue                                            # too small (noise), too big (a wall) or too stretched
        px = (sl[1].start, sl[0].start, sl[1].stop, sl[0].stop)
        col = a[sl][reg & fg[sl]].reshape(-1, 3).mean(axis=0) if (reg & fg[sl]).any() else a[sl][reg].reshape(-1, 3).mean(axis=0)
        out.append(dict(x=round((px[0] + px[2]) / 2 * 999 / w), y=round((px[1] + px[3]) / 2 * 999 / h), x0=round(px[0] * 999 / w), y0=round(px[1] * 999 / h),
                        x1=round(px[2] * 999 / w), y1=round(px[3] * 999 / h), px=px, colour=tuple(int(c) for c in col), area=area, score=float(area),
                        cls=tuple(int(c) // 64 for c in col)))
    out.sort(key=lambda b: -b['score'])
    out = sorted(out[:max_blobs], key=lambda b: (b['y'] // 60, b['x']))
    for i, b in enumerate(out, 1):
        b['id'] = i
    return out


def draw_marks(gridded, blobs):
    """A copy of the gridded picture with a small number tag beside every blob (the picture sits at gridded.pic_box inside its margin)."""
    out = gridded.copy()
    d = ImageDraw.Draw(out)
    m, _, w, h = getattr(gridded, 'pic_box', (0, 0, gridded.width, gridded.height))
    fs = max(10, min(w, h) // 40)
    from lv.core import _font
    font = _font(fs)
    for b in blobs:
        x, y = m + round(b['x'] * (w - 1) / 999), m + round(b['y'] * (h - 1) / 999)
        text = str(b['id'])
        tw = int(len(text) * fs * 0.62) + 4
        tx, ty = min(max(m, x - tw // 2), m + w - tw), max(m, y - fs - (b['y1'] - b['y0']) * h // 1998 - 3)
        d.rectangle([tx, ty, tx + tw, ty + fs + 2], fill=(200, 0, 90))
        d.text((tx + 2, ty), text, fill=(255, 255, 255), font=font)
    return out

def on():
    """GGA_MARKS=1 (read when needed, so tests can set it)."""
    import os
    return os.environ.get('GGA_MARKS', '0') == '1'


class StableIds:
    """Keeps a blob's number from one picture to the next: each new blob takes the number of the nearest earlier blob of a similar colour (within 40 units); the rest take free numbers (1-99)."""

    def __init__(self):
        self.prev = []

    def assign(self, blobs):
        pairs = []
        for b in blobs:
            for p in self.prev:
                d = ((b['x'] - p['x']) ** 2 + (b['y'] - p['y']) ** 2) ** 0.5
                c = sum(abs(int(u) - int(v)) for u, v in zip(b['colour'], p['colour']))
                if d <= 40 and c <= 90:
                    pairs.append((d + c / 3.0, id(b), id(p), b, p))
        pairs.sort(key=lambda t: t[0])
        taken_b, taken_p, used = set(), set(), set()
        for _, ib, ip, b, p in pairs:
            if ib in taken_b or ip in taken_p:
                continue
            taken_b.add(ib), taken_p.add(ip)
            b['id'] = p['id']
            used.add(p['id'])
        free = (i for i in range(1, 100) if i not in used)
        for b in blobs:
            if id(b) not in taken_b:
                b['id'] = next(free)
        self.prev = [dict(x=b['x'], y=b['y'], colour=b['colour'], id=b['id']) for b in blobs]
        return blobs
