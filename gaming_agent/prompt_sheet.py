"""Prompt sheet: ONE saved game state, MANY prompts for the actor, what the model did, and how good the move really was.

    python prompt_sheet.py off_line 0,1,2            # checkpoints 0,1,2 of labs/off_line.json (python lab.py make off_line creates them)
    python prompt_sheet.py off_line 0 bare,see,oracle   # only these variants (join parts with +)
    -> logs/prompt_sheet_off_line.html  (open in a browser) and .csv

Each row: the frame the model got, the prompt text, the model's reply, the program it turned into, and a score from the REAL game:
the lab replays the checkpoint, plays the move, and reads score/health change over the next 1.2 s (see lab.py).
quality 1.0 = as good as the best of {nothing, left, right} at that moment, 0.0 = as bad as the worst. Needs the local llama-server (started and stopped here).
"""
import base64, csv, html, io, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "data"))

import numpy as np
import lab as L
from lv import core
from lv.backend import MANAGER

VARIANTS = ["see", "reason", "one", "intent", "v2", "v2+move"]
REASON = core.SYSTEM_ACT.replace(
    "Reply with ONE line of commands and nothing else.",
    'Reply with exactly two lines. SEE: ONE sentence of at most 25 words, the reasoning, in the form "<what matters now>, so I should <action> to <goal>". '
    "ACT: ONE line of commands that does exactly what you said.")


def jpg_uri(im, w=560):
    im = im.copy(); im.thumbnail((w, w))
    b = io.BytesIO(); im.convert("RGB").save(b, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def move_fact(lab, prefix):
    """What the coach's MOVE line should learn: how far 100 ms of an arrow moves the player, in player widths (measured in the lab)."""
    lab.replay(prefix)
    a = lab.page.evaluate("({x: player.x, w: player.width})")
    lab.hold(["ArrowRight"], 100)
    b = lab.page.evaluate("({x: player.x})")
    return f"hold ArrowRight 100 -> about {abs(b['x'] - a['x']) / max(1, a['w']):.1f} player widths right (ArrowLeft: the same to the left)"


def ask(lab, v, frame, card_text, oracle, move=""):
    if v.startswith("v2"):                               # the redesigned actor prompt (lv/core.py act2_system / act2_text)
        b = core.read_brief(lab.meta)
        system = core.act2_system(bool(b["mouse"]))
        text = core.act2_text(lab.meta, b, 1.2, [move] if "move" in v else [])
        img = frame.copy(); img.thumbnail((core.IMG_SIDE, core.IMG_SIDE))
        if b["mouse"] and core.GRID_OVERLAY:
            img = core.grid_overlay(img)
        reply = MANAGER.generate(system, [img], text, "", 56, "see")
        prog = L.program_of(core.sanitize(core.parse_program(reply), idle=True))
        return system, text, img, reply, prog
    system, text, images, mode = L.prompts(lab.meta, frame, v, card_text, oracle)
    if "intent" in v:
        text = text.replace("Your commands:", "Your move (LEFT, RIGHT or STAY):")
        system, mode = "You control a player in a real-time game. Reply with exactly one word: LEFT, RIGHT or STAY.", "plan"
        reply = MANAGER.generate(system, images, text, "", 4, "plan")
        w = reply.upper()
        prog = [(["ArrowLeft"], 150)] if "LEFT" in w else [(["ArrowRight"], 150)] if "RIGHT" in w else []
        return system, text, images[0], reply, prog
    if "reason" in v:
        system, mode = REASON, "see"
    reply = MANAGER.generate(system, images, text, "", 56, mode)
    prog = L.program_of(core.sanitize(core.parse_program(reply)))
    return system, text, images[0], reply, prog


def main():
    game = sys.argv[1]
    which = [int(i) for i in (sys.argv[2] if len(sys.argv) > 2 else "0").split(",")]
    variants = sys.argv[3].split(",") if len(sys.argv) > 3 else VARIANTS
    cps = json.loads((L.LABS / f"{game}.json").read_text())
    lab = L.Lab(game)
    lab.replay([(["Space"], 100)])
    MANAGER.start()
    rows, blocks = [], []
    try:
        card_text = ""
        if any("card" in v for v in variants):
            lab.replay(cps[0]["prefix"])
            b = core.read_brief(lab.meta)
            card_text = core.parse_card(MANAGER.generate(core.SYSTEM_CARD, [lab.shot()], lab.meta["description"], "GENRE:", 120, "card"), b)["lines"]
        for ci in which:
            cp = cps[ci]
            lab.replay(cp["prefix"])
            frame = lab.shot()
            oracle = L.oracle_text(lab.page) if "oracle" in " ".join(variants) else ""
            move = move_fact(lab, cp["prefix"]) if any("move" in v for v in variants) else ""
            items = []
            for v in variants:
                system, text, img, reply, prog = ask(lab, v, frame, card_text, oracle if "oracle" in v else "", move)
                value = lab.trial(cp["prefix"], prog)[0]
                vals = list(cp["oracle"].values()) + [value]
                lo, hi = min(vals), max(vals)
                q = 1.0 if hi - lo < 1e-9 else (value - lo) / (hi - lo)
                items.append((v, system, text, img, reply, prog, value, q))
                rows.append(dict(checkpoint=ci, variant=v, reply=reply.replace("\n", " | "), program=str(prog), value=round(value, 2), quality=round(q, 2)))
                print(f"cp{ci} [{v:14s}] quality {q:.2f} value {value:+.1f}  {reply.splitlines()[-1][:70]!r}", flush=True)
            blocks.append((ci, cp, frame, items))
    finally:
        MANAGER.stop()
        lab.close()

    out = ["<meta charset=utf-8><style>body{font-family:sans-serif;margin:20px}table{border-collapse:collapse;margin:8px 0}td,th{border:1px solid #bbb;padding:4px 8px;vertical-align:top;font-size:13px}"
           "pre{white-space:pre-wrap;margin:0;font-size:12px}.q{font-weight:bold}details{max-width:560px}</style>", f"<h2>Prompt sheet: {game}</h2>"]
    for ci, cp, frame, items in blocks:
        out.append(f"<h3>checkpoint {ci}</h3><img src='{jpg_uri(frame, 640)}'><br>"
                   "<b>What simple moves are worth here (real game, next 1.2 s):</b> "
                   + ", ".join(f"{k} {v:+.1f}" for k, v in cp["oracle"].items()))
        out.append("<table><tr><th>variant</th><th>image sent</th><th>prompt (user text)</th><th>reply</th><th>program played</th><th>value</th><th>quality 0-1</th></tr>")
        for v, system, text, img, reply, prog, value, q in sorted(items, key=lambda r: -r[7]):
            col = f"hsl({int(120 * q)},60%,80%)"
            out.append(f"<tr><td><b>{html.escape(v)}</b></td><td><img width=260 src='{jpg_uri(img, 360)}'></td>"
                       f"<td><details><summary>show</summary><pre>{html.escape(text)}</pre><hr><pre>SYSTEM: {html.escape(system)}</pre></details></td>"
                       f"<td><pre>{html.escape(reply)}</pre></td><td><pre>{html.escape(str(prog))}</pre></td><td>{value:+.1f}</td><td class=q style='background:{col}'>{q:.2f}</td></tr>")
        out.append("</table>")
    (HERE / "logs").mkdir(exist_ok=True)
    (HERE / "logs" / f"prompt_sheet_{game}.html").write_text("\n".join(out), encoding="utf-8")
    with open(HERE / "logs" / f"prompt_sheet_{game}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    by = {}
    for r in rows:
        by.setdefault(r["variant"], []).append(r["quality"])
    print("\nmean quality per variant:")
    for v, qs in sorted(by.items(), key=lambda kv: -np.mean(kv[1])):
        print(f"  {v:14s} {np.mean(qs):.2f}  (n={len(qs)})")
    print("wrote logs/" + f"prompt_sheet_{game}.html")


main()
