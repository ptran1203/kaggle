"""Look at how four object-finding methods do on recorded frames of each game: one video per game, a 2x2 grid with the boxes drawn.

    A  palette      stable colours of the game (background colours dropped) -> colour mask -> blobs
    B  diff         frame difference (what changed since the last frame) -> blobs
    C  background   median of the clip = the still background; what differs from it is an object (finds still objects too)
    D  library      the agent's ObjectLibrary: movers learned by their picture and found again with matchTemplate (ids stay with the object)

Frames come from a run's frames.zip (640x400, 0.2 s apart). Lab tool, nothing here is used by the agent.
    python lab/detect_video.py                       all games, ticks 700-850
    python lab/detect_video.py --start 300 --n 100
Videos land in lab/out/detect/<game>.mp4
"""
import argparse
import io
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from lv import policy_api as PA  # noqa: E402

RUNS = {
    "asteroid_capitalist": "runs/kaggle_run_ctl_qwen4_3/runs/ctl_qwen4__asteroid_capitalist",
    "off_line": "runs/kaggle_run_ctl_qwen4_3/runs/ctl_qwen4__off_line",
    "cavebots": "runs/kaggle_1/runs/ctl_review_watchdog_qwen4__cavebots",
    "blarglike": "runs/kaggle_1/runs/ctl_review_watchdog_qwen4__blarglike",
}
HUD_TOP = 0.08          # the top band holds the score: no object is looked for there


def load(game, start, n):
    z = zipfile.ZipFile(ROOT / RUNS[game] / "frames.zip")
    names = sorted(z.namelist())[start:start + n]
    return [cv2.imdecode(np.frombuffer(z.read(nm), np.uint8), cv2.IMREAD_COLOR) for nm in names]      # BGR


def blobs(mask, min_area=30, max_area=6000):
    n, _, st, cen = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        if min_area <= a <= max_area and w < 0.5 * mask.shape[1] and h < 0.5 * mask.shape[0]:
            out.append((x, y, w, h))
    return out


def cut_hud(mask):
    mask[: int(HUD_TOP * mask.shape[0])] = 0
    return mask


# ---- A: palette -------------------------------------------------------------------------------------
def make_palette(frames, bin_=24, bg_share=0.02, top=10):
    """Colours that stay on screen over the clip: the colour bins that cover most of the screen are background and dropped; the biggest of the rest are the object colours."""
    sample = frames[:: max(1, len(frames) // 10)]
    cnt = {}
    total = 0
    for f in sample:
        q = (f[int(HUD_TOP * f.shape[0]):] // bin_).astype(np.int32)
        key = q[..., 0] * 10000 + q[..., 1] * 100 + q[..., 2]
        v, c = np.unique(key, return_counts=True)
        total += key.size
        for a, b in zip(v, c):
            cnt[int(a)] = cnt.get(int(a), 0) + int(b)
    items = sorted(cnt.items(), key=lambda kv: -kv[1])
    pal = []
    for k, c in items:
        if c / total > bg_share:
            continue                                    # background
        if c / len(sample) < 150:
            break                                       # too few pixels per frame to be an object colour
        b, g, r = k // 10000, (k // 100) % 100, k % 100
        pal.append(np.array([b, g, r]) * bin_ + bin_ // 2)
        if len(pal) >= top:
            break
    return pal


def method_palette(frames):
    pal = make_palette(frames)
    cols = [(0, 255, 255), (255, 0, 255), (0, 255, 0), (255, 128, 0), (0, 128, 255), (255, 255, 0), (128, 0, 255), (0, 200, 120), (200, 200, 200), (60, 60, 255)]
    out = []
    masks = []                                          # a colour that makes dozens of small blobs on most frames is texture (tiles, dither, noise), not an object: dropped
    for ci, c in enumerate(pal):
        per = []
        for f in frames[:: max(1, len(frames) // 8)]:
            m = cv2.inRange(f, np.clip(c - 14, 0, 255).astype(np.uint8), np.clip(c + 14, 0, 255).astype(np.uint8))
            per.append(len(blobs(cut_hud(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))), 25, 4000)))
        masks.append(float(np.median(per)) <= 12)
    keep = [i for i, ok in enumerate(masks) if ok]
    for f in frames:
        boxes = []
        for ci in keep:
            c = pal[ci]
            m = cv2.inRange(f, np.clip(c - 14, 0, 255).astype(np.uint8), np.clip(c + 14, 0, 255).astype(np.uint8))
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            for b in blobs(cut_hud(m), 25, 4000):
                boxes.append((b, cols[ci % len(cols)], str(ci)))
        out.append(boxes)
    return out, [pal[i] for i in keep]


# ---- B: frame difference ------------------------------------------------------------------------------
def method_diff(frames):
    out = [[]]
    for a, b in zip(frames, frames[1:]):
        d = cv2.absdiff(a, b).max(axis=2) > 25
        m = cv2.morphologyEx(d.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.dilate(m, np.ones((5, 5), np.uint8))
        out.append([(bx, (0, 255, 255), "") for bx in blobs(cut_hud(m), 40, 6000)])
    return out


# ---- C: median background -------------------------------------------------------------------------------
def method_background(frames):
    bg = np.median(np.stack(frames[:: max(1, len(frames) // 15)]), axis=0).astype(np.uint8)
    out = []
    for f in frames:
        d = cv2.absdiff(f, bg).max(axis=2) > 35
        m = cv2.morphologyEx(d.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        out.append([(bx, (0, 255, 0), "") for bx in blobs(cut_hud(m), 40, 6000)])
    return out


# ---- D: the agent's library -----------------------------------------------------------------------------------
def method_library(frames):
    lib, state = PA.ObjectLibrary(), {}
    rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames]
    out = []
    for i, cur in enumerate(rgb):
        past = rgb[i - 1] if i else None
        sc = PA.PolicyScene(cur.shape[1], cur.shape[0], [], 0.2 * i, rgb=cur, state=state, past=(lambda k, p=past: p if k == 1 else None), lib=lib)
        boxes = []
        for o in sc.objects():
            x, y = int(o["cx"] - o["w"] / 2), int(o["cy"] - o["h"] / 2)
            boxes.append(((x, y, int(o["w"]), int(o["h"])), (255, 128, 0), str(o["id"])))
        out.append(boxes)
    return out


def panel(frame, boxes, title, extra=None):
    im = frame.copy()
    for (x, y, w, h), col, label in boxes:
        cv2.rectangle(im, (x, y), (x + w, y + h), col, 2)
        if label:
            cv2.putText(im, label, (x, max(10, y - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    cv2.rectangle(im, (0, 0), (im.shape[1], 18), (0, 0, 0), -1)
    cv2.putText(im, f"{title}  ({len(boxes)} boxes)", (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    if extra is not None:                                # the palette swatches along the bottom edge
        for i, c in enumerate(extra):
            cv2.rectangle(im, (4 + i * 22, im.shape[0] - 18), (22 + i * 22, im.shape[0] - 4), tuple(int(v) for v in c), -1)
            cv2.putText(im, str(i), (7 + i * 22, im.shape[0] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
    return im


def encode(frames_bgr, path, fps=5):
    h, w = frames_bgr[0].shape[:2]
    tmp = str(path) + ".tmp.mp4"
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames_bgr:
        vw.write(f)
    vw.release()
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(path)])
    if r.returncode == 0:
        os.remove(tmp)
    else:
        os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=700)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--games", nargs="*", default=list(RUNS))
    a = ap.parse_args()
    out_dir = ROOT / "lab" / "out" / "detect"
    out_dir.mkdir(parents=True, exist_ok=True)
    for game in a.games:
        frames = load(game, a.start, a.n)
        pal_boxes, pal = method_palette(frames)
        res = [("A palette", pal_boxes, pal), ("B frame diff", method_diff(frames), None), ("C median background", method_background(frames), None), ("D object library", method_library(frames), None)]
        vid = []
        for i, f in enumerate(frames):
            ps = [panel(f, boxes[i], title, extra) for title, boxes, extra in res]
            vid.append(np.vstack([np.hstack(ps[:2]), np.hstack(ps[2:])]))
        path = out_dir / f"{game}.mp4"
        encode(vid, path)
        avg = {t: round(sum(len(b[i]) for i in range(len(frames))) / len(frames), 1) for t, b, _ in res}
        print(game, path, "boxes per frame:", avg, "palette:", [tuple(int(v) for v in c[::-1]) for c in pal])


if __name__ == "__main__":
    main()
