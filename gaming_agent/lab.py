"""Frame lab: judge a model's single move from a saved game state, in seconds, with the game clock frozen while the model thinks.

    python lab.py check                      determinism test of the clock + checkpoint replay (no model)
    python lab.py make off_line              find informative checkpoints, save labs/off_line.json
    python lab.py run off_line bare see ...  ask the model (local server) for a move at each checkpoint, per prompt variant

A checkpoint is a list of timed key segments that replay to the same state (the game runs on Playwright's fake clock, so replays
are deterministic). The move is judged by what happens in the next WINDOW_MS: value = score gain + 0.25 * health change,
-10 if the run ends. quality = (value - worst) / (best - worst) over the simple candidate moves AND the model's move, so 1.0 means
"as good as the best of left / right / nothing" and 0.0 as bad as the worst.
"""
import io, json, random, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

import play
from play import DATA, W, H, serve, to_program

WINDOW_MS = 1200
LABS = HERE / "labs"
LABS.mkdir(exist_ok=True)
READ = {"off_line": "({score: typeof score==='number' ? Math.floor(score/10) : 0, hp: player.inner.height, over: g.state === end})"}
CANDIDATES = {"none": [], "left150": [("ArrowLeft", 150)], "right150": [("ArrowRight", 150)],
              "left400": [("ArrowLeft", 400)], "right400": [("ArrowRight", 400)]}


class Lab:
    def __init__(self, game):
        self.game = game
        games = json.loads((DATA / "games.json").read_text())["games"]
        self.meta = games[game]
        self.srv = serve(DATA / "assets")
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}/{self.meta['entry']}"
        self.pw = sync_playwright().start()
        self.br = self.pw.chromium.launch(headless=True, args=["--autoplay-policy=no-user-gesture-required"])
        self.page = None

    def fresh(self):
        if self.page is not None:
            self.page.context.close()
        ctx = self.br.new_context(viewport={"width": W, "height": H})
        self.page = ctx.new_page()
        self.page.clock.install(time=1000)
        self.page.goto(self.url)
        self.page.clock.pause_at(3000)
        self.keys = set()
        return self.page

    def hold(self, keys, ms):
        """Hold `keys` for ms of game time, then release them."""
        p = self.page
        keys = [play.normalize_key(k) for k in keys]
        for k in keys:
            p.keyboard.down(k)
        p.clock.run_for(max(1, int(ms)))
        for k in keys:
            p.keyboard.up(k)

    def replay(self, prefix):
        self.fresh()
        for keys, ms in prefix:
            self.hold(keys, ms)

    def read(self):
        return self.page.evaluate(READ[self.game])

    def shot(self):
        return Image.open(io.BytesIO(self.page.screenshot(type="jpeg", quality=80))).convert("RGB")

    def outcome(self, program, before):
        """Run a [(keys, ms)] program, then idle to the end of WINDOW_MS; value of what changed."""
        used = 0
        for keys, ms in program:
            self.hold(keys, ms)
            used += ms
        if used < WINDOW_MS:
            self.hold([], WINDOW_MS - used)
        after = self.read()
        value = (after["score"] - before["score"]) + 0.25 * (after["hp"] - before["hp"]) - (10 if after["over"] and not before["over"] else 0)
        return value, after

    def trial(self, prefix, program):
        """Replay to the checkpoint, then run the program: (value, state after). `before` is read in the same replay."""
        self.replay(prefix)
        return self.outcome(program, self.read())

    def close(self):
        self.br.close()
        self.pw.stop()


def random_prefix(rng, n):
    seg = [(["Space"], 100)]
    for _ in range(n):
        seg.append((rng.choice([[], ["ArrowLeft"], ["ArrowRight"]]), rng.choice([150, 250, 400])))
    return seg


def cmd_check():
    lab = Lab("off_line")
    rng = random.Random(1)
    prefix = random_prefix(rng, 8)
    t = time.time()
    outs = []
    for _ in range(3):
        lab.replay(prefix)
        outs.append(lab.read())
    print("replay x3:", outs, f"{(time.time() - t) / 3:.2f} s each")
    lab.replay(prefix)
    before = lab.read()
    for name, prog in CANDIDATES.items():
        lab.replay(prefix)
        print(name, lab.outcome([([k], ms) for k, ms in prog], before))
    lab.close()


def cmd_make(game, n_try=40, keep=8):
    lab = Lab(game)
    rng = random.Random(7)
    found = []
    lab.replay([(["Space"], 100)])      # warm-up: the first replay of a session is a few frames off
    for i in range(n_try):
        prefix = random_prefix(rng, rng.randint(6, 16))
        lab.replay(prefix)
        before = lab.read()
        if before["over"]:
            continue
        vals = {}
        for name, prog in CANDIDATES.items():
            vals[name] = lab.trial(prefix, [([k], ms) for k, ms in prog])[0]
        spread = max(vals.values()) - min(vals.values())
        print(i, f"spread {spread:.1f}", {k: round(v, 1) for k, v in vals.items()}, flush=True)
        found.append(dict(prefix=prefix, before=before, oracle=vals, spread=spread))
    found.sort(key=lambda c: -c["spread"])
    (LABS / f"{game}.json").write_text(json.dumps(found[:keep]))
    print("saved", min(keep, len(found)), "checkpoints, spreads", [round(c["spread"], 1) for c in found[:keep]])
    lab.close()


# ---------------------------------------------------------------- the model's move at a checkpoint
def program_of(ops):
    """Parsed commands -> [(keys, ms)] for the lab (keyboard only; mouse commands are ignored)."""
    prog = []
    for o in ops:
        if o["op"] == "tap":
            for _ in range(o.get("n", 1)):
                prog += [([o["key"]], 100), ([], 50)]
        elif o["op"] == "hold" and o.get("keys"):
            prog.append((list(o["keys"]), int(o.get("ms") or 1200)))      # no MS = held until the next reply (~1.2 s)
        elif o["op"] == "wait":
            prog.append(([], int(o.get("ms") or 100)))
    return prog


def prompts(game_meta, frame, variant, card_text, state_text=""):
    """(system, text, images, mode) for a prompt variant. Variants combine parts: bare, see, blobs, card (join with +)."""
    from lv import core, scene
    parts = variant.split("+")
    info = {"title": game_meta["title"], "genre": game_meta["genre"], "description": game_meta["description"], "controls": game_meta["controls"]}
    b = core.read_brief(info)
    text = [f"Title: {info['title']}", f"Genre: {info['genre']}", f"Brief: {info['description']}", f"Controls: {info['controls']}", core.brief_hint(b)]
    if "card" in parts:
        text.append("GAME CARD (" + card_text + ")")
    if "blobs" in parts:
        text.append("Measured objects on the NOW screenshot (colour, centre x,y in screen pixels of a 1600x1000 screen):" + chr(10) + scene.describe(scene.analyze(frame, scale=2), 20))
    if "oracle" in parts:
        text.append(state_text)
    if "one" in parts:
        text.append("Give exactly ONE command lasting at most 300 ms (for example: hold ArrowLeft 150), or: wait 200 if the player is already in a good place. Never chain several commands; you will be asked again right away.")
    text.append("The screenshot is NOW. Your commands:")
    img = frame.copy()
    img.thumbnail((core.IMG_SIDE, core.IMG_SIDE))
    if core.GRID_OVERLAY:
        img = core.grid_overlay(img)
    system, mode = (core.SYSTEM_ACT_SEE, "see") if "see" in parts else (core.SYSTEM_ACT, "line")
    return system, chr(10).join(text), [img], mode


def oracle_text(page):
    """off_line only: the true state from the page, in plain words relative to the player (upper bound for what perception could give)."""
    st = page.evaluate("""(() => { const c = o => ({x: o.x + o.width / 2, y: o.y + o.height / 2, w: o.width});
        return {p: c(player), line: line.x + line.width / 2, ob: obstacles.map(c), po: potions.filter(q => q.visible).map(c), hp: player.inner.height}; })()""")
    px, py = st["p"]["x"], st["p"]["y"]
    side = lambda dx: f"{abs(dx):.0f} px to your {'RIGHT' if dx > 0 else 'LEFT'}" if abs(dx) >= 4 else "straight ahead"
    lines = [f"True state (playfield pixels; you move 240 px per second, so holding an arrow 100 ms moves you 24 px): "
             f"you are {side(px - st['line']).replace('to your RIGHT', 'RIGHT of').replace('to your LEFT', 'LEFT of')} the green line; health {st['hp']:.0f}/32."]
    half = (st["p"]["w"] + 5) / 2          # you count as on the line while you overlap it
    if abs(px - st["line"]) <= half:
        lines[0] += " You are ON the line (any movement away from it costs health)."
    else:
        lines[0] += f" Press {'ArrowLeft' if px > st['line'] else 'ArrowRight'} to get back on the line."
    for name, items in (("Orange hazard", st["ob"]), ("Blue health square", st["po"])):
        for o in sorted(items, key=lambda o: -o["y"]):
            dy = py - o["y"]
            if -20 < dy < 260:
                lines.append(f"{name}: {side(o['x'] - px)}, {dy:.0f} px above you, reaches your row in {max(dy, 0) / 240:.1f} s.")
    return chr(10).join(lines)


def cmd_run(game, *variants):
    from lv import backend, core
    from lv.backend import MANAGER
    cps = json.loads((LABS / f"{game}.json").read_text())
    lab = Lab(game)
    lab.replay([(["Space"], 100)])
    MANAGER.start()
    try:
        card_text = ""
        if any("card" in v for v in variants):
            lab.replay(cps[0]["prefix"])
            b = core.read_brief(lab.meta)
            c = core.parse_card(MANAGER.generate(core.SYSTEM_CARD, [lab.shot()], lab.meta["description"], "GENRE:", 120, "card"), b)
            card_text = c["lines"]
            print("card:", card_text)
        for v in variants:
            qs = []
            for i, cp in enumerate(cps):
                lab.replay(cp["prefix"])
                frame = lab.shot()
                system, text, images, mode = prompts(lab.meta, frame, v, card_text, oracle_text(lab.page) if "oracle" in v else "")
                if "intent" in v:        # the model only picks a direction; the lab turns it into a 150 ms press (the script layer of the hybrid)
                    reply = MANAGER.generate("You control a player in a real-time game. Reply with exactly one word: LEFT, RIGHT or STAY.", images, text.replace("Your commands:", "Your move (LEFT, RIGHT or STAY):"), "", 4, "plan")
                    w = reply.upper()
                    prog = [(["ArrowLeft"], 150)] if "LEFT" in w else [(["ArrowRight"], 150)] if "RIGHT" in w else []
                else:
                    reply = MANAGER.generate(system, images, text, "", 56, mode)
                    ops = core.sanitize(core.parse_program(reply))
                    prog = program_of(ops)
                value = lab.trial(cp["prefix"], prog)[0]
                vals = list(cp["oracle"].values()) + [value]
                lo, hi = min(vals), max(vals)
                q = 1.0 if hi - lo < 1e-9 else (value - lo) / (hi - lo)
                qs.append(q)
                print(f"  [{v}] cp{i} spread {cp['spread']:.0f}  move: {reply.splitlines()[-1][:60]!r}  value {value:+.1f}  quality {q:.2f}", flush=True)
            print(f"== {v}: mean quality {np.mean(qs):.2f}  (best-of-oracle = 1, worst = 0)", flush=True)
        idle = [ (cp["oracle"]["none"] - min(cp["oracle"].values())) / max(1e-9, max(cp["oracle"].values()) - min(cp["oracle"].values())) for cp in cps]
        print(f"reference: doing nothing = {np.mean(idle):.2f}")
    finally:
        MANAGER.stop()
        lab.close()


if __name__ == "__main__":
    {"check": cmd_check, "make": cmd_make, "run": cmd_run}[sys.argv[1]](*sys.argv[2:])
