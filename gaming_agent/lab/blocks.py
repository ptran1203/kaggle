"""Candidate blocks of one frame, no colour rule: whatever differs from the background of the last frames, split with connected components.
Writes a picture with numbered boxes and prints a table (position, size, shape, mean colour, share of its pixels that moved since the previous frame).

    python lab/blocks.py <frames.zip | frames folder> [--at N] [--n 15] [--out lab/out/blocks]
"""
import argparse, io, sys, zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

W = 640


def load(path):
    p = Path(path)
    if p.suffix == ".zip":
        z = zipfile.ZipFile(p)
        names = sorted(n for n in z.namelist() if n.endswith(".jpg"))
        return names, (lambda n: np.asarray(Image.open(io.BytesIO(z.read(n))).convert("RGB")))
    names = sorted(f.name for f in p.glob("*.jpg"))
    return names, (lambda n: np.asarray(Image.open(p / n).convert("RGB")))


def small(a):
    h = round(a.shape[0] * W / a.shape[1])
    return cv2.resize(a, (W, h), interpolation=cv2.INTER_AREA)


def _clean(fg):
    fg = fg.astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def masks(stack, k, thresh=40, ksize=25):
    """The three generators, each a boolean mask of the frame k. time: differs from the median of the last frames (movers);
    hue: saturated pixels whose hue is far from the dominant hue of the frame (things that have another colour than floor and walls);
    space: differs from the median of its own surroundings (small things on a plain floor)."""
    f = stack[k].astype(np.int16)
    med = np.median(np.stack(stack), axis=0).astype(np.int16)
    out = {"time": np.abs(f - med).max(axis=2) > thresh}
    hsv = cv2.cvtColor(stack[k], cv2.COLOR_RGB2HSV)
    sat = (hsv[..., 1] > 80) & (hsv[..., 2] > 90)
    hist = np.bincount(hsv[..., 0][sat].ravel(), minlength=180).astype(float)
    hist = np.convolve(np.r_[hist[-5:], hist, hist[:5]], np.ones(11) / 11, mode="same")[5:-5]
    dom = int(hist.argmax())
    dist = np.abs(hsv[..., 0].astype(int) - dom); dist = np.minimum(dist, 180 - dist)
    out["hue"] = cv2.dilate((sat & (dist > 20)).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    out["space"] = np.abs(f - cv2.medianBlur(stack[k], ksize).astype(np.int16)).max(axis=2) > thresh
    return out


def blocks(stack, k, thresh=40, min_area=12, max_share=0.08, space_max=80):
    """Candidate blocks of frame k: components of the union of time + hue (+ space, only when it gives at most space_max components:
    on a tiled wall it gives hundreds). Each block says which generators cover it (src) and how much of it moved since the previous frame."""
    f = stack[k].astype(np.int16)
    ms = masks(stack, k, thresh)
    used = ["time", "hue"]
    sp = _clean(ms["space"])
    if cv2.connectedComponents(sp)[0] - 1 <= space_max:
        used.append("space")
    fg = _clean(np.logical_or.reduce([ms[m] for m in used]))
    moved = (np.abs(f - stack[k - 1].astype(np.int16)).max(axis=2) > thresh) if k > 0 else np.zeros(fg.shape, bool)
    n, lab, st, cen = cv2.connectedComponentsWithStats(fg)
    out = []
    H, Wd = fg.shape
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < min_area or a > max_share * H * Wd:
            continue
        m = lab == i
        src = "".join(c for c, name in (("t", "time"), ("h", "hue"), ("s", "space")) if name in used and ms[name][m].mean() > 0.3)
        out.append(dict(cx=int(x + w / 2), cy=int(y + h / 2), w=int(w), h=int(h), area=int(a), fill=round(a / (w * h), 2), src=src or "-",
                        rgb=tuple(int(v) for v in stack[k][m].mean(axis=0)), moving=round(float(moved[m].mean()), 2)))
    out.sort(key=lambda b: -b["area"])
    for j, b in enumerate(out, 1):
        b["id"] = j
    out_used = "+".join(used)
    for b in out:
        b["used"] = out_used
    return out


def draw(img, bl):
    im = Image.fromarray(img).convert("RGB")
    d = ImageDraw.Draw(im)
    for b in bl:
        x0, y0, x1, y1 = b["cx"] - b["w"] // 2 - 1, b["cy"] - b["h"] // 2 - 1, b["cx"] + b["w"] // 2 + 1, b["cy"] + b["h"] // 2 + 1
        col = (255, 60, 60) if b["moving"] > 0.3 else (60, 220, 255)
        d.rectangle([x0, y0, x1, y1], outline=col)
        d.text((x0 + 1, max(0, y0 - 10)), str(b["id"]), fill=(255, 255, 0))
    return im


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("frames")
    ap.add_argument("--at", type=int, default=None, help="index of the frame (default: the middle)")
    ap.add_argument("--n", type=int, default=15, help="frames used for the background")
    ap.add_argument("--out", default=str(Path(__file__).parent / "out" / "blocks"))
    a = ap.parse_args()
    names, get = load(a.frames)
    at = a.at if a.at is not None else len(names) // 2
    sel = names[at - a.n + 1: at + 1]
    stack = [small(get(n)) for n in sel]
    bl = blocks(stack, len(stack) - 1)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tag = Path(a.frames).parent.name if Path(a.frames).suffix == ".zip" else Path(a.frames).name
    pic = draw(stack[-1], bl)
    both = Image.new("RGB", (pic.width * 2, pic.height))
    both.paste(Image.fromarray(stack[-1]), (0, 0)); both.paste(pic, (pic.width, 0))
    both.save(out / f"{tag}_{at}_union.jpg", quality=88)
    print(f"{tag} frame {sel[-1]}: {len(bl)} blocks (red box = moved since the previous frame) -> {out / f'{tag}_{at}_union.jpg'}")
    print("id   cx   cy    w    h  area fill  moving  rgb")
    for b in bl[:40]:
        print(f"{b['id']:>2} {b['cx']:>4} {b['cy']:>4} {b['w']:>4} {b['h']:>4} {b['area']:>5} {b['fill']:>4}  {b['moving']:>5}  {b['rgb']}")
