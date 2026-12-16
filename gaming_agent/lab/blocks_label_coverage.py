"""Coverage of the hand labels (lab/labels/labels.json) by the candidate blocks. Covered = a block whose centre is within 14 px of the label (640 px frames);
clean = covered by a block that is not bigger than 50x50 px (a bigger one has the object merged into something else).
    python lab/blocks_label_coverage.py"""
import json, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import blocks as B

L = json.load(open(Path(__file__).parent / "labels" / "labels.json"))
Z = {"cavebots": "runs/kaggle_run_look_back/runs/look_back__cavebots/frames.zip", "blarglike": "runs/kaggle_run_look_back/runs/look_back__blarglike/frames.zip"}
for game, frames in L.items():
    names, get = B.load(Z[game])
    cache = {}
    def fr(i):
        if i not in cache: cache[i] = B.small(get(names[i]))
        return cache[i]
    stat = defaultdict(lambda: [0, 0, 0]); counts, misses = [], []
    for k, objs in frames.items():
        k = int(k)
        stack = [fr(j) for j in range(k - 14, k + 1)]
        bl = B.blocks(stack, 14); counts.append(len(bl))
        for x, y, kind in objs:
            near = [b for b in bl if abs(b["cx"] - x) <= 14 and abs(b["cy"] - y) <= 14]
            s = stat[kind]; s[0] += 1
            if near: s[1] += 1
            if any(b["w"] <= 50 and b["h"] <= 50 for b in near): s[2] += 1
            elif not near: misses.append((k, kind, x, y))
    print(f"{game}: candidates per frame median {int(np.median(counts))}, max {max(counts)}")
    for kind, (n, c, cl) in stat.items():
        print(f"   {kind:6} labelled {n:3}  covered {c:3} ({100 * c / n:.0f}%)  clean {cl:3} ({100 * cl / n:.0f}%)")
    print("   missed:", misses[:20])
