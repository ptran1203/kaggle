"""Playbooks: short how-to-play texts per KIND of game (strategies/*.md), loaded on demand. GGA_PLAYBOOK=1 turns them on (read at call time).

The coach gets the menu (a name and a one-line "when") and writes a PLAYBOOK: line in its card; the actor then reads that playbook's text in its coach block. When the coach names
none (or a name that does not exist) the pace picks a default: fast -> action, turn -> turn_based, otherwise nothing. Kinds of game, never one game's name (the agent stays general).
File format: the first line is "when: <one line>", the rest is the text.
"""
import os
import re
from pathlib import Path

DIR = Path(__file__).resolve().parent.parent / "strategies"
BY_PACE = {"fast": "action", "turn": "turn_based"}


def on():
    return os.environ.get("GGA_PLAYBOOK", "0") == "1"


def load():
    """{name: (when, text)} for every strategies/*.md."""
    out = {}
    for f in sorted(DIR.glob("*.md")):
        first, _, rest = f.read_text(encoding="utf-8").partition("\n")
        out[f.stem] = (first.removeprefix("when:").strip(), rest.strip())
    return out


def coach_text():
    """The part appended to the coach's system prompt: the menu and the line to write."""
    books = load()
    if not books:
        return ""
    return ("\n\nPLAYBOOKS: short how-to-play texts the player can be given for a kind of game:\n" + "\n".join(f"- {n}: {w}" for n, (w, _) in books.items())
            + "\nAdd one more line to your reply, after PACE:\nPLAYBOOK: the ONE name from this list that fits this game best (as the screenshots show it, not by its title), or none")


def pick(said, pace=None):
    """The playbook name for the coach's PLAYBOOK line, else the pace default, else None."""
    books = load()
    for w in re.findall(r"[a-z_]+", (said or "").lower()):
        if w in books:
            return w
    name = BY_PACE.get(pace or "")
    return name if name in books else None


def text(name):
    return load().get(name, ("", ""))[1]
