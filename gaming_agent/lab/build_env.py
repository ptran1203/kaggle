"""Build the offline environment from a downloaded run: clips of recorded frames, the pipeline's system prompt, and one user prompt per game.

    python lab/build_env.py --run runs/kaggle_N/runs/<name>__<game> --game <id> --title "<Title as in data/games.json>"         --dev 120-200,300-380 --test 600-680,900-980 --first 128 [--out lab/env] [--holdout lab/holdout]

--run     a run folder with frames.zip (<tick>.jpg, 640x400) and steps.js
--dev     tick ranges the policy writer may look at; --test ranges kept back for scoring (give them to nobody who writes policies)
--first   the tick whose frame and blob list go into the user prompt (a frame where the game is running)
Writes <out>/system_prompt.txt (exactly SYSTEM + API_TEXT + CV2_TEXT of lv/code_prompts.py), <out>/games/<game>/{clips,clips.json,first_frame.jpg,prompt.txt}.
Untrusted run folders are only read: frames and text, nothing is executed."""
import argparse, ast, json, os, re, sys, zipfile
from pathlib import Path
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from lv import scene as S1  # noqa: E402
from lv import scene2 as S2  # noqa: E402
S = S1 if os.environ.get("GGA_SCENE", "2") == "1" else S2          # the blob finder the live agent uses (agent_code.py: GGA_SCENE, default 2)


def ranges(text):
    return [tuple(int(v) for v in r.split("-")) for r in text.split(",") if r]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--game", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--test", default="")
    ap.add_argument("--first", type=int, required=True)
    ap.add_argument("--out", default=str(HERE / "env"))
    ap.add_argument("--holdout", default=str(HERE / "holdout"))
    a = ap.parse_args()
    env, hold, run = Path(a.out), Path(a.holdout), Path(a.run)
    env.mkdir(parents=True, exist_ok=True)
    lit = {}
    for n in ast.parse((ROOT / "lv" / "code_prompts.py").read_text(encoding="utf8")).body:
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in ("SYSTEM", "API_TEXT", "CV2_TEXT") and n.targets[0].id not in lit:
            lit[n.targets[0].id] = ast.literal_eval(n.value)
    (env / "system_prompt.txt").write_text(lit["SYSTEM"] + lit["API_TEXT"] + lit["CV2_TEXT"], encoding="utf8")
    games = {g["title"]: g for g in json.load(open(ROOT / "data/games.json", encoding="utf8"))["games"].values()}
    z = zipfile.ZipFile(run / "frames.zip")
    steps = json.loads(re.search(r"const STEPS=(\[.*?\]);\s*(?:const|$)", (run / "steps.js").read_text(), re.S).group(1))
    tt = {x["n"]: x["t"] for x in steps}
    for split, root, spans in (("dev", env, ranges(a.dev)), ("test", hold, ranges(a.test))):
        if not spans:
            continue
        meta = {}
        for ci, (lo, hi) in enumerate(spans, 1):
            name = f"{split}{ci}"
            d = root / "games" / a.game / "clips" / name
            d.mkdir(parents=True, exist_ok=True)
            ticks = list(range(lo - 4, hi + 1))                         # four warm-up frames: velocities and scene.past_rgb are known from the first scored step
            for n in ticks:
                (d / f"{n:05d}.jpg").write_bytes(z.read(f"{n:05d}.jpg"))
            meta[name] = [{"tick": n, "t": tt[n]} for n in ticks]
        (root / "games" / a.game / "clips.json").write_text(json.dumps(meta))
    g = games[a.title]
    g_dir = env / "games" / a.game
    brief = f"Game: {g['title']}\nBrief: {g.get('description')}\nControls: {g.get('controls')}"
    meta = json.load(open(g_dir / "clips.json"))["dev1"]
    prev = None
    for i, m in enumerate(meta):
        img = Image.open(g_dir / "clips" / "dev1" / f"{m['tick']:05d}.jpg").convert("RGB")
        scn = S.analyze(img, prev, None if prev is None else m["t"] - meta[i - 1]["t"])
        prev = scn
        if m["tick"] == a.first:
            break
    img.save(g_dir / "first_frame.jpg", quality=90)
    (g_dir / "prompt.txt").write_text(brief + "\n\nBlobs measured now (pixel coordinates):\n" + S.describe(scn) + "\n\nWrite the policy now.", encoding="utf8")
    print("environment in", env, "| holdout in", hold if a.test else "(none)")


if __name__ == "__main__":
    main()
