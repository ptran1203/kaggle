"""Test agent: waits until the screen moves, runs the key probe, writes the result next to the run, then idles."""
import io, os
from pathlib import Path
from PIL import Image
from gga.protocol import Action
from lv.probe import Probe

OUT = Path(os.environ.get("PROBE_OUT", "runs/probe_test")); OUT.mkdir(parents=True, exist_ok=True)


class Agent:
    def __init__(self):
        self.p, self.n, self.game, self.start = None, 0, None, None

    def step(self, obs, tools):
        img = Image.open(io.BytesIO(obs.image)).convert("RGB")
        self.game = obs.info.get("game_id")
        if obs.elapsed_s < 3:                       # let the game load / start screen settle
            return Action("sequence", {"steps": [{"keys": [], "duration_ms": 200}]})
        if self.p is None:
            self.p = Probe()
        keys = self.p.tick(img) if not self.p.done else []
        if self.p.done and self.start is None:
            self.start = obs.elapsed_s
            (OUT / f"{self.game}.txt").write_text(self.p.text() + "\n\nraw: " + repr(self.p.results))
            print(self.game, "\n" + self.p.text(), flush=True)
        return Action("sequence", {"steps": [{"keys": keys, "duration_ms": 200}]})
