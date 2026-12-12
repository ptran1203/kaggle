"""GGA_DIFF: what an input changed, drawn for the coach. Pixels only, no game knowledge.

`make(before, after, mask, cmd, dt)` -> two pictures:
  1. the picture after the input with a numbered box round every place that changed (the mover's old and new spot, a HUD number, ...);
  2. a strip of the biggest places, each as 'before | after' enlarged, so the coach sees which small thing moved and what it looks like.
`mask` is the boolean 108x192 change mask from lv.core (ambient animation already left out)."""
import os

import numpy as np
from PIL import Image, ImageDraw

ON = os.environ.get('GGA_DIFF', '0') == '1'      # the coach is also shown what the last input that changed the picture changed (and how long ago)
KEEP = 6                         # changes kept per game
MAX_BLOBS = 3
MIN_PX = 2                       # changed pixels (of 192x108) a place needs to be drawn
FRAC_MAX = 0.25                  # a step that changed more than this share of the screen is a scene change or a scroll: nothing to point at
ZOOM = 5


def blobs(mask, gap=3):
    """Places that changed as boxes (x0, y0, x1, y1, pixels) on the mask grid; changed pixels within `gap` of each other form one place, biggest first."""
    h, w = mask.shape
    m = mask.copy()
    for _ in range(gap):                              # grow by one pixel per round: close gaps so a sprite's two moved pixels join
        g = m.copy()
        g[1:] |= m[:-1]; g[:-1] |= m[1:]; g[:, 1:] |= m[:, :-1]; g[:, :-1] |= m[:, 1:]
        m = g
    seen = np.zeros_like(m)
    out = []
    for y0, x0 in zip(*np.nonzero(m)):
        if seen[y0, x0]:
            continue
        stack, ys, xs = [(y0, x0)], [], []
        seen[y0, x0] = True
        while stack:
            y, x = stack.pop()
            ys.append(y); xs.append(x)
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < h and 0 <= nx < w and m[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        keep = [(y, x) for y, x in zip(ys, xs) if mask[y, x]]               # the box round the changed pixels themselves, not the grown ones
        if len(keep) >= MIN_PX:
            out.append((min(x for _, x in keep), min(y for y, _ in keep), max(x for _, x in keep), max(y for y, _ in keep), len(keep)))
    out.sort(key=lambda b: -b[4])
    return out[:MAX_BLOBS]


def usable(mask):
    """Is this change something to point at: some pixels, but not most of the screen."""
    n = int(mask.sum())
    return MIN_PX <= n <= FRAC_MAX * mask.size


def make(before, after, mask, cmd='', dt=None):
    """Returns [marked picture, strip] (PIL images) or [] when nothing local changed."""
    found = blobs(mask)
    if not found:
        return []
    W, H = after.size
    before = before.convert('RGB').resize((W, H))
    after = after.convert('RGB')
    kx, ky = W / mask.shape[1], H / mask.shape[0]
    boxes = []
    for x0, y0, x1, y1, _ in found:                   # to picture pixels, with a margin so the whole sprite is in
        m = 6
        boxes.append((max(0, int(x0 * kx) - m), max(0, int(y0 * ky) - m), min(W, int((x1 + 1) * kx) + m), min(H, int((y1 + 1) * ky) + m)))
    marked = after.copy()
    d = ImageDraw.Draw(marked)
    for i, b in enumerate(boxes, 1):
        d.rectangle(b, outline=(255, 0, 255), width=2)
        d.text((b[0] + 3, max(0, b[1] - 12)), str(i), fill=(255, 0, 255))
    rows = []
    for i, b in enumerate(boxes, 1):
        side = (b[2] - b[0], b[3] - b[1])
        z = max(1, min(ZOOM, 160 // max(side)))
        a = before.crop(b).resize((side[0] * z, side[1] * z), Image.NEAREST)
        c = after.crop(b).resize((side[0] * z, side[1] * z), Image.NEAREST)
        row = Image.new('RGB', (a.width + c.width + 10, a.height + 14), (30, 30, 30))
        row.paste(a, (0, 14)); row.paste(c, (a.width + 10, 14))
        ImageDraw.Draw(row).text((2, 1), f'{i}: before | after', fill=(255, 255, 255))
        rows.append(row)
    sw = max(r.width for r in rows)
    strip = Image.new('RGB', (sw, sum(r.height + 4 for r in rows)), (30, 30, 30))
    y = 0
    for r in rows:
        strip.paste(r, (0, y)); y += r.height + 4
    return [marked, strip]


DIFF_LEGEND = ('THE CHANGE PICTURES: after the screenshots come pictures of what your player\'s inputs changed. Picture A is the screen after the input "{cmd1}"{when1}, with a numbered magenta box round every place that changed '
               '(things that keep animating by themselves are left out). Picture B1 shows each boxed place enlarged as before | after.{second} '
               'Use them to find the player: it is the thing that moves when the player\'s input says so and stays when the input was blocked (a wall, a closed door). '
               'Things that move the same way whatever was pressed move by themselves (enemies, hazards, animals). A thing that never appears in any box did not move at all: it is not the player.')
SECOND = ' Picture B2 is the same kind of strip for the earlier input "{cmd2}"{when2}: compare the two to see which thing follows the keys.'


def pick(diffs):
    """The latest change and the latest one made by a different input (or None)."""
    diffs = list(diffs)
    last = diffs[-1]
    other = next((d for d in reversed(diffs[:-1]) if d[4] != last[4]), None)
    return last, other
