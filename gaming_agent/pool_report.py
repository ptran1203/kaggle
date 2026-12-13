"""Rate runs on the test pool against the baselines (the idle and random agents). Local, reads result.json files; no GPU.

    python pool_report.py runs\\kaggle_pool1 runs\\kaggle_pool2 ...      (run folders fetched with fetch_run.py; every config of every folder is compared)

A run folder holds runs/<config>__pool_<game>/result.json. The configs named idle and random are the baselines. Per game and config the table shows the best raw score and
(best - idle) / (top - idle), top = the best score seen on that game in any config: 0 = no better than doing nothing, 1 = the best seen on that game. A game whose score was never read is listed as unreadable and left out of the means.
"""
import json
import sys
from pathlib import Path


def load(folders):
    raw = {}                                                           # game -> config -> raw best
    for f in folders:
        for res in Path(f).glob("runs/*__pool_*/result.json"):
            cfg, game = res.parent.name.split("__", 1)
            d = json.loads(res.read_text(encoding="utf-8"))
            raw.setdefault(game, {})[cfg] = d.get("raw_best")
    return raw


def rate(raw, cfg):
    """{game: ratio} of one config against idle / random / itself, only for the games where idle and the config were both read."""
    out = {}
    for game, row in raw.items():
        idle, v = row.get("idle"), row.get(cfg)
        if idle is None or v is None:
            continue
        top = max(x for x in row.values() if x is not None)               # the best seen on that game, over every config
        out[game] = 0.0 if top <= idle else max(0.0, (v - idle) / (top - idle))
    return out


def main(folders):
    raw = load(folders)
    cfgs = sorted({c for row in raw.values() for c in row}, key=lambda c: (c not in ("idle", "random"), c))
    print(f"{'game':<20}" + "".join(f"{c:>12}" for c in cfgs))
    for game in sorted(raw):
        print(f"{game:<20}" + "".join(f"{('-' if raw[game].get(c) is None else format(raw[game][c], 'g')):>12}" for c in cfgs))
    unread = [g for g, row in raw.items() if all(v is None for v in row.values())]
    if unread:
        print("unreadable (no score ever read): " + ", ".join(sorted(unread)))
    for c in cfgs:
        if c in ("idle", "random"):
            continue
        r = rate(raw, c)
        if r:
            print(f"\n{c}: mean ratio {sum(r.values()) / len(r):.2f} over {len(r)} games  " + "  ".join(f"{g.replace('pool_', '')} {v:.2f}" for g, v in sorted(r.items())))


if __name__ == "__main__":
    main(sys.argv[1:] or ["."])
