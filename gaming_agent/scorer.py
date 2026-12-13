"""Local, approximate game scoring (the official score readers are not shipped).

Per game we read the raw metric the way a player would, keep the run's best (as the official
scorer does), and normalise with games.json: (value - floor) / (reference - floor), clamped.

  off_line             exact: the page's `score` JS global / 10 (= the on-screen score; the
                       official reader's unit is not shipped, on-screen is assumed)
  asteroid_capitalist  OCR of the "$ N" counter (top centre)
  blarglike            OCR of the status line "... Score: N ..." (top-left)
  cavebots             survival seconds of the best battle: HUD ("Energy:") visible = battle on

OCR is approximate: expect the occasional misread digit; the best-so-far rule ignores dips but a
misread spike would inflate it, so only plausible increases are accepted.
"""
import io, json, os, re
from pathlib import Path

DATA = Path(os.environ.get("GGA_ROOT") or Path(__file__).resolve().parent / "data")   # Kaggle: competition folder
SUPPORTED = {"off_line", "asteroid_capitalist", "blarglike", "cavebots"}
_reader = None


def _ocr(jpg: bytes, box, scale=2):
    global _reader
    import easyocr, numpy as np
    from PIL import Image
    if _reader is None:
        _reader = easyocr.Reader(["en"], gpu=True, verbose=False)
    im = Image.open(io.BytesIO(jpg)).convert("RGB").crop(box)
    im = im.resize((im.width * scale, im.height * scale), Image.LANCZOS)
    return " ".join(_reader.readtext(np.array(im), detail=0))


class Scorer:
    def __init__(self, game_id: str, spec=None):
        spec = spec or json.loads((DATA / "games.json").read_text())["games"][game_id]["scoring"]     # spec: given for the test-pool games (lv/pool.py)
        self.game_id = game_id
        self.reference, self.floor = spec["reference"], spec.get("floor") or 0.0
        self.direction = spec.get("direction", "maximize")
        self.supported = game_id in SUPPORTED
        self.best = None
        self.last = None
        self.recent = []                                 # last OCR reads: the median of 3 drops a single misread frame
        self.battle_start = self.battle_last = None     # cavebots

    def read(self, page, jpg: bytes):
        """Raw metric now, or None if unreadable."""
        g = self.game_id
        if g == "off_line":
            v = page.evaluate("typeof score==='number' ? Math.floor(score/10) : null")
            return float(v) if v is not None else None
        if g == "asteroid_capitalist":
            nums = re.findall(r"\d+", _ocr(jpg, (604, 0, 780, 50)))   # starts right of the "$" glyph: OCR read it as a 5 (360 -> 5360)
            return float(nums[-1]) if nums else None
        if g == "blarglike":
            m = re.search(r"(?<!High )Score\W*(\d+)", _ocr(jpg, (60, 0, 820, 40)), re.I)
            return float(m.group(1)) if m else None
        return None

    def _cavebots(self, jpg: bytes, now: float):
        """Survival seconds of the best battle: a battle is on while the bottom HUD ("Energy: ..") shows."""
        from PIL import Image
        w, h = Image.open(io.BytesIO(jpg)).size
        alive = "energy" in _ocr(jpg, (0, int(h * 0.82), int(w * 0.7), int(h * 0.97)), scale=1).lower()
        if alive:
            if self.battle_start is None:
                self.battle_start = now
            self.battle_last = now
        elif self.battle_start is not None:               # HUD gone: the battle ended
            self.best = max(self.best or 0.0, self.battle_last - self.battle_start)
            self.battle_start = None
        if self.battle_start is not None:                 # still alive: counts up to now
            self.last = now - self.battle_start
            self.best = max(self.best or 0.0, self.last)

    def update(self, page, jpg: bytes, now: float = None):
        if not self.supported:
            return
        if self.game_id == "cavebots":
            if now is not None:
                try:
                    self._cavebots(jpg, now)
                except Exception:
                    pass
            return
        try:
            v = self.read(page, jpg)
        except Exception:
            return
        if v is None:
            return
        self.last = v
        if self.game_id != "off_line":                    # off_line is exact (JS); OCR games: one misread frame (1350 read as 1950) must not become the best
            self.recent = (self.recent + [v])[-3:]
            v = sorted(self.recent)[len(self.recent) // 2] if len(self.recent) == 3 else min(self.recent)
        # accept dips silently (best is kept); reject implausible jumps (OCR misreads)
        if self.best is None or v > self.best and v <= max(self.best * 3, self.best + 5 * self.reference / 20):
            self.best = v

    def normalized(self):
        if not self.supported:
            return None
        if self.best is None:
            return 0.0
        return min(1.0, max(0.0, (self.best - self.floor) / (self.reference - self.floor)))
