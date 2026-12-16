"""Is the candidate list stable over a whole game? For each game: frames spread over the run (count of blocks, how many frames have none or too many)
and pairs of consecutive frames (how many blocks of one frame have a partner of about the same place and size in the next one).
Writes a contact sheet per game (12 frames spread over the run, numbered boxes). python lab/blocks_stability.py <frames.zip|folder> [more ...]"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))
import blocks as B

N_SPREAD, WIN = 48, 15


def partner(b, others, d=14):
    return any(abs(b["cx"] - o["cx"]) <= d and abs(b["cy"] - o["cy"]) <= d and 0.5 < (b["area"] + 1) / (o["area"] + 1) < 2 for o in others)


def study(path, out):
    names, get = B.load(path)
    tag = Path(path).parent.name if Path(path).suffix == ".zip" else Path(path).name
    idx = [int(i) for i in np.linspace(WIN, len(names) - 2, N_SPREAD)]
    counts, srcs, pers, pics = [], {"t": 0, "h": 0, "s": 0}, [], []
    cache = {}
    def frame(i):
        if i not in cache: cache[i] = B.small(get(names[i]))
        return cache[i]
    for n_i, i in enumerate(idx):
        stack = [frame(j) for j in range(i - WIN + 1, i + 1)]
        bl = B.blocks(stack, len(stack) - 1)
        counts.append(len(bl))
        for b in bl:
            for c in b["src"]:
                if c in srcs: srcs[c] += 1
        nxt = B.blocks(stack[1:] + [frame(i + 1)], len(stack) - 1)
        big = [b for b in bl if b["area"] >= 40]
        if big:
            pers.append(sum(partner(b, nxt) for b in big) / len(big))
        if n_i % 4 == 0 and len(pics) < 12:
            pics.append(B.draw(stack[-1], bl).resize((320, 200)))
    c = np.array(counts)
    print(f"{tag}: {len(idx)} frames spread over {len(names)}")
    print(f"   blocks per frame: median {int(np.median(c))}, min {c.min()}, max {c.max()}; frames with none {int((c == 0).sum())}, with over 100: {int((c > 100).sum())}")
    print(f"   blocks of area >= 40 that have a partner in the next frame: median {np.median(pers):.2f}, lowest {min(pers):.2f}")
    print(f"   which generator covers a block (over all frames): time {srcs['t']}, hue {srcs['h']}, space {srcs['s']}")
    sheet = Image.new("RGB", (320 * 4, 200 * 3))
    for k, p in enumerate(pics):
        sheet.paste(p, ((k % 4) * 320, (k // 4) * 200))
    sheet.save(out / f"{tag}_stability.jpg", quality=85)
    print("   sheet:", out / f"{tag}_stability.jpg")


if __name__ == "__main__":
    out = Path(__file__).parent / "out" / "blocks"; out.mkdir(parents=True, exist_ok=True)
    for p in sys.argv[1:]:
        study(p, out)
