"""Scene analyzer v2 (no game knowledge): a frame -> the few things that matter, as measured numbers.

Differences from lv/scene.py:
  * a sprite made of several colours becomes ONE blob (touching same-size parts are merged),
  * a pattern that repeats (wall or floor tiles, the same blob 6+ times) is dropped, a row of small glyphs (text) is one blob,
  * every blob says whether it MOVED since the previous frame (`moved`), and the blobs that moved are listed first,
  * the rest is ranked by how rare its colour is, so one small odd-coloured thing beats 30 pieces of the same wall.
Same keys as v1 (name, cx, cy, w, h, area, vx, vy) plus kind ('thing' | 'text' | 'area' = big flat region | 'frame' = outline or line), moved (bool), colors (names, biggest first).
Coordinates are screenshot pixels, velocities pixels / second. The result also carries '_small' (the shrunk frame) for the next call.
"""
import numpy as np
from PIL import Image
from scipy import ndimage

from lv.scene import PALETTE, color_name, describe as _describe_v1     # noqa: F401  (same palette)

TILE_REPEAT = 6          # the same (colour, size) this many times = a texture, not an object
TEXT_MIN = 4             # this many small blobs on one row = text
CHANGE = 45              # summed RGB difference that counts as a changed pixel
BIG = 0.04               # a part whose box covers more than this share of the frame is an area / frame, never merged into a sprite
SPRITE = 0.14            # a merged sprite is at most this share of the frame width and height
MAX_PARTS = 150          # merge cost grows with the square of this; the commonest colours are the first to be cut
LINE = 0.35              # a part this long (share of the frame width or height) is a line or outline
SPARSE = 0.25            # fill ratio under which a big box is a frame or a line, not a solid thing


def analyze(img: Image.Image, prev=None, dt=None, scale=None, min_area=4, max_blobs=40):
    W, H = img.size
    scale = scale or max(1, round(W / 360))
    small = np.asarray(img.convert("RGB").resize((max(1, W // scale), max(1, H // scale)), Image.BILINEAR), dtype=np.int16)
    h, w = small.shape[:2]
    total = h * w
    q = small // 40
    key = q[..., 0] * 64 + q[..., 1] * 8 + q[..., 2]
    ids, counts = np.unique(key, return_counts=True)
    share = dict(zip(ids.tolist(), (counts / total).tolist()))
    order = np.argsort(-counts)
    background = {int(ids[i]) for i in order[:2] if counts[i] > 0.15 * total}

    changed = None
    pv = prev.get("_small") if prev else None
    if pv is not None and pv.shape == small.shape:
        changed = ndimage.binary_dilation(np.abs(small - pv).sum(axis=2) > CHANGE)      # grown by a pixel: a part counts the change along its edge too

    parts = []                                                    # colour components, small-pixel coordinates
    for k, c in zip(ids.tolist(), counts.tolist()):
        if k in background or c < min_area or c > 0.12 * total:
            continue
        labels, n = ndimage.label(key == k)
        for i, box in enumerate(ndimage.find_objects(labels), 1):
            ys, xs = box
            m = labels[box] == i
            area = int(m.sum())
            if area < min_area:
                continue
            chg = 0 if changed is None else int((changed[box] & m).sum())     # changed pixels on the part itself
            parts.append(dict(x0=xs.start, x1=xs.stop, y0=ys.start, y1=ys.stop, area=area, key=k, chg=chg,
                              name=color_name(small[box][m].mean(axis=0)), rare=share[k]))

    # 1. repeating pattern: drop
    groups = {}
    for p in parts:
        groups.setdefault((p["name"], round((p["x1"] - p["x0"]) / 2), round((p["y1"] - p["y0"]) / 2)), []).append(p)
    tile_ids = {id(p) for g in groups.values() if len(g) >= TILE_REPEAT for p in g}
    parts = [p for p in parts if id(p) not in tile_ids]

    def boxarea(p):
        return (p["x1"] - p["x0"]) * (p["y1"] - p["y0"])

    def long_thin(p):                                             # a line or an outline running across the screen
        return max((p["x1"] - p["x0"]) / w, (p["y1"] - p["y0"]) / h) > LINE
    frames = [dict(p, colors=[p["name"]], kind="frame", moved=False) for p in parts if long_thin(p) or (boxarea(p) >= BIG * total and p["area"] < SPARSE * boxarea(p))]
    areas = [dict(p, colors=[p["name"]], kind="area", moved=False) for p in parts if boxarea(p) >= BIG * total and p["area"] >= SPARSE * boxarea(p) and not long_thin(p)]
    small_parts = sorted((p for p in parts if boxarea(p) < BIG * total and not long_thin(p)), key=lambda p: (p["rare"], -p["area"]))[:MAX_PARTS]

    # 2. touching parts of one sprite: merge (and never into something bigger than a sprite)
    groups3 = [[p] for p in small_parts]
    boxes = [[p["x0"], p["y0"], p["x1"], p["y1"]] for p in small_parts]      # one box per group, kept up to date while merging
    box = lambda g: (min(p["x0"] for p in g), min(p["y0"] for p in g), max(p["x1"] for p in g), max(p["y1"] for p in g))
    merged_any = True
    while merged_any:                                             # sweep until nothing more touches
        merged_any = False
        i = 0
        while i < len(groups3):
            a, j = boxes[i], i + 1
            while j < len(groups3):
                b = boxes[j]
                if a[0] - 1 <= b[2] and b[0] - 1 <= a[2] and a[1] - 1 <= b[3] and b[1] - 1 <= a[3]:
                    u = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    if u[2] - u[0] <= SPRITE * w and u[3] - u[1] <= SPRITE * h:
                        groups3[i] += groups3.pop(j)
                        boxes[i] = a = u
                        boxes.pop(j)
                        merged_any = True
                        continue
                j += 1
            i += 1
    things = []
    for g in groups3:
        g.sort(key=lambda p: -p["area"])
        names = []
        for p in g:
            if p["name"] not in names:
                names.append(p["name"])
        x0, y0, x1, y1 = box(g)
        things.append(dict(x0=x0, x1=x1, y0=y0, y1=y1, area=sum(p["area"] for p in g), chg=sum(p["chg"] for p in g),
                           name=g[0]["name"], rare=min(p["rare"] for p in g), colors=names[:3], kind="thing"))

    # 3. several low blobs on one row: text, one blob per row
    rows, keep = {}, []
    for t in things:
        if t["y1"] - t["y0"] <= 8:
            rows.setdefault((t["y0"] + t["y1"]) // 6, []).append(t)
        else:
            keep.append(t)
    text = []
    for g in rows.values():
        if len(g) >= TEXT_MIN:
            text.append(dict(x0=min(t["x0"] for t in g), x1=max(t["x1"] for t in g), y0=min(t["y0"] for t in g), y1=max(t["y1"] for t in g),
                             area=sum(t["area"] for t in g), chg=sum(t["chg"] for t in g), name=g[0]["name"], rare=1.0, colors=[g[0]["name"]], kind="text"))
        else:
            keep.extend(g)
    things = keep + areas + frames

    # 4. which blobs moved since the last frame: changed pixels on the blob's own parts
    for b in things + text:
        if "moved" not in b:
            b["moved"] = bool(changed is not None and b["chg"] >= 3 and b["chg"] >= 0.1 * b["area"])
        if b["kind"] == "text":
            b["moved"] = bool(changed is not None and b["chg"] >= 3 and b["chg"] >= 0.1 * b["area"])

    out = []
    for b in things + text:
        out.append(dict(name=b["name"], cx=round((b["x0"] + b["x1"]) / 2 * scale), cy=round((b["y0"] + b["y1"]) / 2 * scale),
                        w=round((b["x1"] - b["x0"]) * scale), h=round((b["y1"] - b["y0"]) * scale), area=b["area"] * scale * scale,
                        vx=0.0, vy=0.0, kind=b["kind"], moved=b["moved"], colors=b["colors"], _rare=b["rare"]))
    rank = {"thing": 0, "text": 1, "area": 2, "frame": 3}
    out.sort(key=lambda b: (rank[b["kind"]], not b["moved"], b["_rare"], -b["area"]))
    out = out[:max_blobs]
    if prev and dt and dt > 0:                                    # nearest blob of similar size before = the same object
        for b in out:
            cand = [p for p in prev["blobs"] if 0.5 <= (p["area"] + 1) / (b["area"] + 1) <= 2 and abs(p["cx"] - b["cx"]) < 90 and abs(p["cy"] - b["cy"]) < 90]
            if cand:
                p = min(cand, key=lambda p: (p["cx"] - b["cx"]) ** 2 + (p["cy"] - b["cy"]) ** 2)
                if b["moved"]:
                    b["vx"], b["vy"] = round((b["cx"] - p["cx"]) / dt), round((b["cy"] - p["cy"]) / dt)
    for b in out:
        del b["_rare"]
    return {"w": W, "h": H, "blobs": out, "_small": small}


def describe(scene, limit=30):
    """Compact text for a prompt: moving blobs first, then the rest by rarity of colour."""
    lines = [f"screen {scene['w']}x{scene['h']} px; blobs, moving ones first (colour, centre x,y, size w x h, velocity vx,vy px/s):"]
    for b in scene["blobs"][:limit]:
        tag = ("MOVING " if b.get("moved") else "") + (b["kind"] + " " if b.get("kind") in ("text", "area", "frame") else "")
        more = "+" + "+".join(b["colors"][1:]) if len(b.get("colors", [])) > 1 else ""
        lines.append(f"- {tag}{b['name']}{more} ({b['cx']},{b['cy']}) {b['w']}x{b['h']} v=({b['vx']},{b['vy']})")
    return "\n".join(lines)
