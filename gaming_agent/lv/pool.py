"""Extra test games next to the competition ones (GGA_POOL = a folder with games.json and assets/, the same layout as the competition data; built by kaggle_nb/make_pool.py).

find_game(data, game_id, pool) -> (spec, assets_folder): the competition games first, then the pool. The pool is for our own tests only: its games are open-source web games with
a description and controls written by us, and no official scoring.
"""
import json
from pathlib import Path


def find_game(data, game_id, pool=None):
    for root in (Path(data), Path(pool) if pool else None):
        if root is None or not (root / "games.json").exists():
            continue
        games = json.loads((root / "games.json").read_text(encoding="utf-8"))["games"]
        if game_id in games:
            return games[game_id], root / "assets"
    raise KeyError(f"unknown game {game_id!r} (not in {data}/games.json" + (f" or {pool}/games.json" if pool else "") + "); set GGA_POOL for the test games")
