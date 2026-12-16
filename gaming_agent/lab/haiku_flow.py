"""Drive the agent's writing flow with another model (Haiku, through Claude Code subagents) one step at a time, using the agent's own functions, so the ideas can be tested without Kaggle.

    python lab/haiku_flow.py look      frame -> grid picture + the question the writer gets            (writes look_prompt.txt, grid.jpg)
    python lab/haiku_flow.py crops     look_reply.txt -> crops with measured colours + the find() prompt (writes find_prompt.txt, find_system.txt, crop*.jpg)
    python lab/haiku_flow.py checkfind find_reply.py -> the checks the agent runs on a finder          (prints the problem or OK; writes find_sheet.jpg)
    python lab/haiku_flow.py strategy  -> the strategy prompt with the notes and the finder            (writes strat_prompt.txt, strat_system.txt)
    python lab/haiku_flow.py finish    strategy_reply.py -> finder + strategy joined and self-checked   (writes policy_flow.py)
Everything lives in lab/out/haiku_flow/. Needs the frame from lab/out/haiku_trace (a 1600x1000 view) and a run with consecutive frames (lab/out/haiku_asteroid_px2_run).
"""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
os.environ.setdefault("GGA_CODE_API", "pixels")
os.environ.setdefault("GGA_REVIEW", "1")
import test_loop  # noqa: F401,E402  (the fake harness package agent_code imports)
import agent_code as AC  # noqa: E402
from lv import code_check as CK, code_io as IO, code_prompts as P, code_write as W  # noqa: E402

D = ROOT / "lab" / "out" / "haiku_flow"
D.mkdir(parents=True, exist_ok=True)
SRC = ROOT / "lab" / "out" / "haiku_asteroid"
IO.POLICY_DIR = D / "policies"
IO.LOG = D / "agent.log"
IO.FILES.update(game="asteroid_capitalist", n=0, restart=None)
FRAME = sorted(glob.glob(str(ROOT / "lab/out/haiku_trace/trace/step*.jpg")))[10]
TEXT = (SRC / "prompt_user_clean.txt").read_text(encoding="utf8")          # brief, what the screen shows, plan, restart paragraph: what _request builds
BRIEF = TEXT.split("\n\n")[0]


def trace(n=40, start=30):
    run = ROOT / "lab/out/haiku_asteroid_px2_run/frames"
    out = []
    rows = [json.loads(l) for l in (ROOT / "lab/out/haiku_asteroid_px2_run/seen.jsonl").read_text(encoding="utf8").splitlines()]    # the keys the run really pressed
    for k in range(start, start + n):
        im = Image.open(run / f"{k:05d}.jpg").convert("RGB").resize((400, 250))
        out.append({"w": 1600, "h": 1000, "blobs": [], "_small": np.asarray(im), "_keys": list(rows[k].get("keys") or []) if k < len(rows) else []})
    return out


def main():
    cmd = sys.argv[1]
    full = Image.open(FRAME).convert("RGB")
    if cmd == "look":
        W.grid_image(full).save(D / "grid.jpg", quality=90)
        (D / "look_prompt.txt").write_text(P.LOOK_Q.format(W=full.size[0], H=full.size[1], brief=BRIEF), encoding="utf8")
        full.save(D / "frame_full.jpg", quality=90)
        print("wrote", D / "grid.jpg", D / "look_prompt.txt")
    elif cmd == "crops":
        reply = (D / "look_reply.txt").read_text(encoding="utf8")
        IO.ask_text = lambda system, q, image, n=200: reply
        lk = W.look(full, BRIEF)
        for k, c in enumerate(lk["crops"], 1):
            c["image"].save(D / f"crop{k}.jpg", quality=92)
        seen = "\n".join(l for l in TEXT.split("\n\n")[1].split("\n"))
        msg = BRIEF + "\n\n" + seen + "\n\n" + W.look_text(lk["crops"], 2) + ("\n\n" + IO.notes_text() if IO.notes_text() else "") + "\n\nWrite find(scene) now."
        (D / "find_prompt.txt").write_text(msg, encoding="utf8")
        (D / "find_system.txt").write_text(P.FIND_SYSTEM, encoding="utf8")
        print(W.look_text(lk["crops"], 2))
    elif cmd == "checkfind":
        code = Path(sys.argv[2]).read_text(encoding="utf8")
        fn = CK.compile_find(code)
        tr = trace()
        runs = CK.perception_run(CK._as_policy(fn), tr)
        problem = CK.perception_numbers(runs)
        sheet = CK.review_sheet(runs)
        if sheet is not None:
            sheet.save(D / "find_sheet.jpg", quality=88)
        print("measured:", CK.perception_report(runs))
        print("numbers:", problem or "OK", "| player found in", sum(1 for _, s in runs if s and s[0]), "of", len(runs))
    elif cmd == "strategy":
        code = (D / "find_final.py").read_text(encoding="utf8")
        fn = CK.compile_find(code)
        tr = trace()
        runs = CK.perception_run(CK._as_policy(fn), tr)
        n_pl = sum(1 for _, sn in runs if sn and sn[0])
        IO.note(f"find() passed its checks: player found in {n_pl} of {len(runs)} recorded frames")
        IO.model_notes(code)
        last = CK.perception_run(CK._as_policy(fn), tr[-3:], n=3)
        msg = (TEXT + ("\n\n" + IO.notes_text() if IO.notes_text() else "") + "\n\nThe finder, already written and checked; call find(scene) in your policy:\n```python\n" + code + "\n```\n"
               + W.describe_found(last[-1][1] if last else None) + "\nWrite policy(scene) now.")
        (D / "strat_prompt.txt").write_text(msg, encoding="utf8")
        (D / "strat_system.txt").write_text(P.STRAT_SYSTEM, encoding="utf8")
        print(W.describe_found(last[-1][1] if last else None))
    elif cmd == "finish":
        pol = Path(sys.argv[2]).read_text(encoding="utf8")
        code = W.join_find((D / "find_final.py").read_text(encoding="utf8"), pol)
        fn = CK.compile_policy(code)
        print("self_check:", CK.self_check(fn, trace(), True) or "OK")
        (D / "policy_flow.py").write_text(code, encoding="utf8")
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
