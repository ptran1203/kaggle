"""Contact sheets with a coordinate grid (640x400 frame, a line every 50 px) to read the player's position by eye.
    python lab/label_sheet.py <frames.zip> <name> <idx> [idx ...]   -> lab/out/blocks/label_<name>_<k>.jpg (4 frames per sheet)"""
import sys
from pathlib import Path
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import blocks as B

zip_, name, idx = sys.argv[1], sys.argv[2], [int(i) for i in sys.argv[3:]]
names, get = B.load(zip_)
out = Path(__file__).parent / "out" / "blocks"; out.mkdir(parents=True, exist_ok=True)
for s in range(0, len(idx), 4):
    sheet = Image.new("RGB", (1280, 800))
    for j, i in enumerate(idx[s:s + 4]):
        im = Image.fromarray(B.small(get(names[i]))).convert("RGB"); d = ImageDraw.Draw(im)
        for x in range(0, 640, 50):
            d.line([(x, 0), (x, 400)], fill=(255, 255, 0) if x % 100 == 0 else (120, 120, 0), width=1); d.text((x + 2, 2), str(x), fill=(255, 255, 0))
        for y in range(0, 400, 50):
            d.line([(0, y), (640, y)], fill=(255, 255, 0) if y % 100 == 0 else (120, 120, 0), width=1); d.text((2, y + 2), str(y), fill=(255, 255, 0))
        d.text((300, 380), f"#{i}", fill=(255, 80, 80))
        sheet.paste(im, ((j % 2) * 640, (j // 2) * 400))
    p = out / f"label_{name}_{s // 4}.jpg"; sheet.save(p, quality=90); print(p)
