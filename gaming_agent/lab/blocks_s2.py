"""The repo's blob finder (lv/scene2.py) on a stored frame, drawn with numbered boxes: python lab/blocks_s2.py <frames.zip|folder> --at N"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from PIL import Image, ImageDraw
import blocks as B
from lv import scene2 as S2

ap = argparse.ArgumentParser(); ap.add_argument("frames"); ap.add_argument("--at", type=int, default=300); ap.add_argument("--n", type=int, default=6)
a = ap.parse_args()
names, get = B.load(a.frames)
prev, scn = None, None
for n in names[a.at - a.n + 1: a.at + 1]:
    img = Image.fromarray(get(n))
    scn = S2.analyze(img, prev, 0.5); prev = scn
bl = scn["blobs"]
print(img.size, len(bl), "blobs; keys:", sorted(bl[0].keys()) if bl else None)
im = img.copy(); d = ImageDraw.Draw(im)
for i, b in enumerate(bl, 1):
    x0, y0, x1, y1 = b["cx"] - b["w"] / 2, b["cy"] - b["h"] / 2, b["cx"] + b["w"] / 2, b["cy"] + b["h"] / 2
    d.rectangle([x0, y0, x1, y1], outline=(255, 60, 60) if abs(b.get("vx", 0)) + abs(b.get("vy", 0)) > 0 else (60, 220, 255))
    d.text((x0 + 1, max(0, y0 - 10)), str(i), fill=(255, 255, 0))
both = Image.new("RGB", (im.width * 2, im.height)); both.paste(img, (0, 0)); both.paste(im, (im.width, 0))
out = Path(__file__).parent / "out" / "blocks"; out.mkdir(parents=True, exist_ok=True)
tag = (Path(a.frames).parent.name if Path(a.frames).suffix == ".zip" else Path(a.frames).name)
both.save(out / f"{tag}_{a.at}_s2.jpg", quality=88); print(out / f"{tag}_{a.at}_s2.jpg")
for i, b in enumerate(bl[:25], 1): print(i, b["name"], int(b["cx"]), int(b["cy"]), int(b["w"]), int(b["h"]), int(b["area"]))
