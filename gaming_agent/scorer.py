"""Local, approximate game scoring (the official score readers are not shipped).

Per game we read the raw metric the way a player would, keep the run's best (as the official
scorer does), and normalise with games.json: (value - floor) / (reference - floor), clamped.

  off_line             exact: the page's `score` JS global / 10 (= the on-screen score; the
                       official reader's unit is not shipped, on-screen is assumed)
  asteroid_capitalist  OCR of the "$ N" counter (top centre)
  blarglike            OCR of the status line "... Score: N ..." (top-left)
  cavebots             not scored yet (metric is survival seconds; needs game-over detection)

OCR is approximate: expect the occasional misread digit; the best-so-far rule ignores dips but a
misread spike would inflate it, so only plausible increases are accepted.
"""
import io, json, re
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
SUPPORTED = {"off_line", "asteroid_capitalist", "blarglike"}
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
    def __init__(self, game_id: str):
        spec = json.loads((DATA / "games.json").read_text())["games"][game_id]["scoring"]
        self.game_id = game_id
        self.reference, self.floor = spec["reference"], spec.get("floor") or 0.0
        self.direction = spec.get("direction", "maximize")
        self.supported = game_id in SUPPORTED
        self.best = None
        self.last = None

    def read(self, page, jpg: bytes):
        """Raw metric now, or None if unreadable."""
        g = self.game_id
        if g == "off_line":
            v = page.evaluate("typeof score==='number' ? Math.floor(score/10) : null")
            return float(v) if v is not None else None
        if g == "asteroid_capitalist":
            nums = re.findall(r"\d+", _ocr(jpg, (540, 0, 740, 50)))
            return float(nums[-1]) if nums else None
        if g == "blarglike":
            m = re.search(r"(?<!High )Score\W*(\d+)", _ocr(jpg, (60, 0, 820, 40)), re.I)
            return float(m.group(1)) if m else None
        return None

    def update(self, page, jpg: bytes):
        if not self.supported:
            return
        try:
            v = self.read(page, jpg)
        except Exception:
            return
        if v is None:
            return
        self.last = v
        # accept dips silently (best is kept); reject implausible jumps (OCR misreads)
        if self.best is None or v > self.best and v <= max(self.best * 3, self.best + 5 * self.reference / 20):
            self.best = v

    def normalized(self):
        if not self.supported:
            return None
        if self.best is None:
            return 0.0
        return min(1.0, max(0.0, (self.best - self.floor) / (self.reference - self.floor)))
