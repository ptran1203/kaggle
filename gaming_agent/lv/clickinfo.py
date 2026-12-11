"""GGA_CLICKINFO=1: a report on the spot every click, multi-click or hover landed on, added to the result the player and the coach read for that input:
the colour there, and how much of the screen the connected region of that colour covers (with its extent). A click on a big region (the background, a wall) did not
hit an object; a click on a small region did. Plain image processing, no model and no game knowledge."""
import colorsys
import os

import numpy as np
from PIL import Image

try:
    from scipy import ndimage as _ndi
except Exception:
    _ndi = None

ON = os.environ.get('GGA_CLICKINFO', '0') == '1'


def colour_name(rgb):
    r, g, b = (float(x) / 255 for x in rgb)
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    if v < 0.25:
        return 'black'
    if s < 0.18:
        return 'white' if v > 0.75 else 'grey'
    h *= 360
    for top, name in ((15, 'red'), (45, 'orange'), (80, 'yellow'), (165, 'green'), (200, 'cyan'), (255, 'blue'), (290, 'purple'), (345, 'pink')):
        if h < top:
            return name
    return 'red'


def region_at(img, xy, side=240, tol=40):
    """{'colour', 'share' (0-1 of the picture), 'box' (x0, y0, x1, y1 in 0-999)} of the region of the colour under the point `xy` (0-999 units), or None without scipy."""
    if _ndi is None:
        return None
    im = img.convert('RGB')
    k = min(1.0, side / max(im.size))
    if k < 1.0:
        im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.BILINEAR)
    a = _ndi.uniform_filter(np.asarray(im).astype(np.float32), size=(3, 3, 1))
    h, w = a.shape[:2]
    x = min(w - 1, max(0, int(xy[0] * w / 1000)))
    y = min(h - 1, max(0, int(xy[1] * h / 1000)))
    c = a[y, x]
    mask = np.abs(a - c).sum(axis=2) <= tol
    lab, _ = _ndi.label(mask)
    reg = lab == lab[y, x]
    ys, xs = np.nonzero(reg)
    return {'colour': colour_name(c), 'share': float(reg.sum()) / (w * h),
            'box': (int(xs.min() * 999 / w), int(ys.min() * 999 / h), int((xs.max() + 1) * 999 / w), int((ys.max() + 1) * 999 / h))}


def report(img, xy):
    r = region_at(img, xy)
    if not r:
        return ''
    pct = 100 * r['share']
    x0, y0, x1, y1 = r['box']
    what = ', so it is background or a large area, not an object' if pct >= 20 else ', a small object' if pct < 1.5 else ''
    return f"the spot you aimed at is {r['colour']}; that {r['colour']} region covers {pct:.1f}% of the screen (x {x0}-{x1}, y {y0}-{y1}){what}"
