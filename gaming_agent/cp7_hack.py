"""Ceiling test on one state (labs/off_line.json checkpoint 7): what is the best move, and can ANY prompt make the model find it?

    python cp7_hack.py search      brute-force timed key programs, print the best ones (no model)
    python cp7_hack.py prompts     hand-crafted prompts -> model -> play -> score (local llama-server)

Judge: play the program, idle to WINDOW_MS, value = score gain + 0.25 * health change (-10 if the run ends). Longer window than
lab.py (1.2 s) so a two-step plan (dodge, then go back) can pay off.
"""
import itertools, json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "data"))
import lab as L

CP = 7
L.WINDOW_MS = 2500


def run(lab, prefix, prog):
    lab.replay(prefix)
    before = lab.read()
    value, after = lab.outcome(prog, before)
    return value, after["hp"] - before["hp"], after["score"] - before["score"]


def search():
    cps = json.loads((L.LABS / "off_line.json").read_text())
    lab = L.Lab("off_line"); lab.replay([(["Space"], 100)])
    prefix = cps[CP]["prefix"]
    res = []
    for w, a, b, c in itertools.product((0, 150, 300), (0, 150, 300, 450, 600), (0, 300), (0, 200, 400)):
        prog = [([], w), (["ArrowLeft"], a), ([], b), (["ArrowLeft"], c)]
        prog = [(k, ms) for k, ms in prog if ms]
        v, dhp, dsc = run(lab, prefix, prog)
        res.append((v, dhp, dsc, prog))
    for k in ("ArrowRight",):
        for a in (150, 300):
            res.append((*run(lab, prefix, [([k], a)]), [([k], a)]))
    res.sort(key=lambda r: -r[0])
    print("best programs over 2.5 s (value, health change, score gain, program):")
    for r in res[:8]:
        print(f"  {r[0]:+6.1f}  hp {r[1]:+5.1f}  score +{r[2]}  {r[3]}")
    print("worst:", f"{res[-1][0]:+.1f}", res[-1][3])
    print("do nothing:", [f"{r[0]:+.1f}" for r in res if not r[3]])
    lab.close()


# ---------------------------------------------------------------- prompts
SYS = """You control the player in Off Line, a real-time game. The player is a small black-and-purple block near the bottom of a square playfield.
Arrow keys move the player LEFT or RIGHT at 240 px per second (holding an arrow 100 ms moves 24 px). Up/Down do nothing.
Score rises while the player overlaps the vertical line. Off the line, health drains. Orange squares fall down the screen at 240 px per second and hurt on contact. Blue squares fall the same way and heal on contact.
Commands: hold ArrowLeft MS | hold ArrowRight MS | wait MS ; chain them with "; " to make a timed plan that runs in order. The game is frozen while you think, so the plan starts exactly at the moment described."""

FACTS = """Exact state now (playfield pixels, x grows to the right, y grows downward):
- Player centre x=680, y=470. Health 21/32.
- Line: x=576 (the player is 104 px RIGHT of the line).
- Orange square A: x=634, y=425 -> 46 px LEFT of the player, 45 px above: it reaches the player's row in 0.2 s.
- Orange square B: x=545, y=366 -> 135 px left, reaches the row in 0.4 s.
- Orange square C: x=572, y=355 -> 108 px left, reaches the row in 0.5 s.
- Orange square D: x=554, y=292 -> 126 px left, reaches the row in 0.7 s.
- Orange square E: x=609, y=290 -> 71 px left, reaches the row in 0.8 s.
- Blue square 1: x=501, y=408 -> 179 px left, reaches the row in 0.3 s.
- Blue square 2: x=464, y=360 -> 216 px left, reaches the row in 0.5 s."""


def ascii_map():
    """Text picture of the next 0.8 s: columns every 24 px (= 100 ms of movement), rows every 0.1 s."""
    objs = [("A", 634, 0.2), ("B", 545, 0.4), ("C", 572, 0.5), ("D", 554, 0.7), ("E", 609, 0.8), ("1", 501, 0.3), ("2", 464, 0.5)]
    cols = list(range(440, 721, 24))
    out = ["time  " + "".join(f"{x:>4d}" for x in cols)]
    for k in range(0, 9):
        t = k / 10
        row = []
        for x in cols:
            ch = "."
            if abs(x - 576) < 12:
                ch = "|"
            for n, ox, ot in objs:
                if abs(ot - t) < 0.05 and abs(ox - x) < 16:
                    ch = n
            if k == 0 and abs(x - 680) < 12:
                ch = "P"
            row.append(f"{ch:>4s}")
        out.append(f"{t:3.1f}s " + "".join(row))
    return ("Map of the player's row over time (P = you now at x=680, | = the line, A-E = orange squares, 1-2 = blue squares, "
            "each shown at the x and the time it crosses your row; one column = 24 px = 100 ms of holding an arrow):\n" + "\n".join(out))


PROMPTS = {
    "facts": (SYS, FACTS + "\nGive your plan for the next 2 seconds.\nACT:"),
    "facts+goal": (SYS, FACTS + "\nPriorities: never touch an orange square; get back on the line; take a blue square only if you can reach it in time "
                   "(you move 240 px/s, it reaches your row at the time given).\nGive your plan for the next 2 seconds.\nACT:"),
    "facts+map": (SYS, FACTS + "\n" + ascii_map() + "\nPriorities: never touch an orange square; get back on the line; take a blue square only if you can reach it in time.\n"
                  "Give your plan for the next 2 seconds.\nACT:"),
}


def think_then_act(system, text):
    """Free reasoning first (no grammar), then the ACT line."""
    from lv.backend import MANAGER
    out = MANAGER.generate(system + "\nFirst think step by step (where each square will be when, where you can be when), then end with one line: ACT: <plan>",
                           [], text.replace("\nACT:", ""), "", 500, "plan")
    m = re.findall(r"ACT:\s*(.+)", out)
    return out, (m[-1] if m else "")


def prompts():
    from lv import core
    from lv.backend import MANAGER
    cps = json.loads((L.LABS / "off_line.json").read_text())
    lab = L.Lab("off_line"); lab.replay([(["Space"], 100)])
    prefix = cps[CP]["prefix"]
    lab.replay(prefix)
    frame = lab.shot()
    MANAGER.start()
    try:
        for name, (system, text) in PROMPTS.items():
            for img in ([], [frame]):
                tag = name + ("+image" if img else "")
                reply = MANAGER.generate(system, img, text, "", 80, "line")
                prog = L.program_of(core.sanitize(core.parse_program(reply), idle=True))
                v, dhp, dsc = run(lab, prefix, prog)
                print(f"[{tag:16s}] {v:+6.1f} hp {dhp:+5.1f} score +{dsc}  ACT: {reply.strip()[:90]}", flush=True)
            out, act = think_then_act(system, text)
            prog = L.program_of(core.sanitize(core.parse_program("ACT: " + act), idle=True))
            v, dhp, dsc = run(lab, prefix, prog)
            print(f"[{name + '+think':16s}] {v:+6.1f} hp {dhp:+5.1f} score +{dsc}  ACT: {act[:90]}", flush=True)
            print("      reasoning: " + out.replace(chr(10), " / ")[:700], flush=True)
    finally:
        MANAGER.stop()
        lab.close()


if __name__ == "__main__":
    {"search": search, "prompts": prompts}[sys.argv[1]]()
