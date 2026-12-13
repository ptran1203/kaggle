"""Stage the test-game pool (game_pool/, cloned open-source web games) as a Kaggle dataset: USER/gga-game-pool.

    python kaggle_nb/make_pool.py            # build kaggle_nb/build/pool (games.json, assets/, LICENSES.md, dataset-metadata.json)
    python kaggle_nb/make_pool.py upload     # build, then create the dataset (private) or push a new version

Layout = the competition data's: games.json (id -> title, genre, description, controls, entry, scoring) and assets/<Genre>/<game>/... The games are ours to test on only: the dataset is private,
every game keeps its own license (LICENSES.md). Ids are pool_<name>. Scoring is not read for these games (no official metric): the runs still keep steps, calls, frames and the result file.
"""
import json, shutil, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "game_pool"
OUT = HERE.parent / "game_pool_dataset"       # outside kaggle_nb/build: ship.py wipes that folder on every upload
USER, SLUG = "ptran1203", "gga-game-pool"
GENERIC = "Use the keyboard and the mouse. The game explains its own controls on the screen."
# id, folder, entry, genre, title, repo, license, description, controls
GAMES = [
    ("2048", "2048", "index.html", "Puzzle", "2048", "gabrielecirulli/2048", "MIT", "Slide tiles on a grid; equal tiles merge. Reach high tiles; the score is shown on the page.", "Arrow keys slide all tiles."),
    ("asteroids", "HTML5-Asteroids", "index.html", "Action", "Asteroids", "dmcinnes/HTML5-Asteroids", "MIT", "Shoot the asteroids and the saucers and stay alive. Score is shown on the screen.", GENERIC),
    ("platformer", "HTML5_Platformer", "index.html", "Platformer", "HTML5 Platformer", "ZeroDayArcade/HTML5_Platformer", "MIT", "A side-scrolling platform game: move, jump, collect and avoid enemies.", GENERIC),
    ("solitaire", "KMN_Solitaire", "index.html", "Card", "Klondike Solitaire", "AJimber/KMN_Solitaire", "MIT", "Klondike solitaire: move all cards to the foundations.", GENERIC),
    ("match3", "Match-3-Game-HTML5", "match3.html", "Puzzle", "Match 3", "rembound/Match-3-Game-HTML5", "MIT", "Swap neighbouring tiles to make rows of three or more; the score is shown on the page.", "Mouse: click or drag a tile to swap it with a neighbour."),
    ("oldcar", "Old-Car-Game", "index.html", "Racing", "Old Car Game", "amithviswas/Old-Car-Game", "MIT", "A retro pseudo-3D car race on a canvas: stay on the road and avoid traffic.", "Arrow keys steer, accelerate and brake."),
    ("memory", "memory-game", "index.html", "Puzzle", "Memory Game", "mmenavas/memory-game", "MIT", "Flip cards to find the matching pairs in as few turns as you can.", "Mouse: click a card to flip it."),
    ("radiusraid", "radius-raid-js13k", "index.html", "Action", "Radius Raid", "jackrugile/radius-raid-js13k", "MIT", "A space shoot 'em up: blast the enemies and survive.", GENERIC),
    ("pacman", "pacman", "index.html", "Arcade", "Pac-Man", "mumuy/pacman", "MIT", "Eat all the dots, avoid the ghosts. Score is shown on the page.", GENERIC),
    ("minesweeper", "kaboom", "index.html", "Puzzle", "Kaboom (Minesweeper)", "pwmarcz/kaboom", "MIT", "Minesweeper: uncover all the squares that have no mine.", "Mouse: left click uncovers a square, right click puts a flag."),
    ("snake", "snake-game", "index.html", "Arcade", "Snake", "ramazancetinkaya/snake-game", "MIT", "Steer the snake to the food without hitting the walls or yourself.", "Arrow keys steer."),
    ("sokoban", "sokoban", "index.html", "Puzzle", "Sokoban", "flechajm/sokoban", "GPL-3.0", "Push the boxes onto the goal squares.", "Arrow keys move the player."),
    ("tetris", "tetr.js", "index.html", "Puzzle", "Tetris", "simonlc/tetr.js", "MIT", "Falling blocks: complete lines to clear them and score.", "Arrow keys move and rotate the piece."),
]

# Where each game keeps its score: JS expressions tried in order (scorer.py adds two general ones after them: a "Score" text in the page, a "Score" text drawn on a canvas).
# The ones without an entry rely on the general ones and may read nothing: the report then says unreadable. Found by reading each game's source, not by running it.
JS = {"2048": ["document.querySelector('.score-container').firstChild.textContent"], "asteroids": ["Game.score"], "platformer": ["points"], "pacman": ["_SCORE"],
      "radiusraid": ["$.score"], "snake": ["document.getElementById('sidebar-score').textContent"],
      "sokoban": ["document.getElementById('level').textContent"]}          # sokoban: the level reached (progress; the game has no score)


def build():
    if OUT.exists():
        shutil.rmtree(OUT)
    games, lic = {}, ["# Licenses of the games in this dataset (private test pool, not redistributed)", ""]
    for gid, folder, entry, genre, title, repo, license_, desc, controls in GAMES:
        src = SRC / folder
        if not (src / entry).exists():
            sys.exit(f"missing {src / entry}: clone it into game_pool/ first")
        dst = OUT / "assets" / genre / folder
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns(".git", "node_modules", ".github", "*.md"))
        games["pool_" + gid] = {"title": title, "genre": genre, "description": desc, "controls": controls, "split": "pool", "published": False,
                                "entry": f"{genre}/{folder}/{entry}", "scoring": {"metric": "score", "direction": "maximize", "reference": 1, "js": JS.get(gid, [])}}
        lic.append(f"- {title}: https://github.com/{repo} ({license_})")
    (OUT / "games.json").write_text(json.dumps({"comment": "test pool (kaggle_nb/make_pool.py); scoring.js lists where each game keeps its score; there is no reference, the games are rated against the idle and random baselines", "default_viewport": {"width": 1600, "height": 1000},
                                                 "default_minutes": 5, "games": games}, indent=1), encoding="utf-8")
    (OUT / "LICENSES.md").write_text("\n".join(lic) + "\n", encoding="utf-8")
    (OUT / "dataset-metadata.json").write_text(json.dumps({"title": "GGA game pool", "id": f"{USER}/{SLUG}", "licenses": [{"name": "other"}]}, indent=1), encoding="utf-8")
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
    print(f"built {OUT}: {len(games)} games, {size / 1e6:.1f} MB")


def upload():
    first = subprocess.run(["kaggle", "datasets", "status", f"{USER}/{SLUG}"], capture_output=True, text=True)
    new = first.returncode != 0 or "404" in (first.stdout + first.stderr)
    cmd = ["kaggle", "datasets", "create" if new else "version", "-p", str(OUT), "--dir-mode", "zip"] + ([] if new else ["-m", "pool"])
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    build()
    if "upload" in sys.argv[1:]:
        upload()
