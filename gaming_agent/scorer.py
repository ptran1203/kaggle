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

# Test-pool games (lv/pool.py): the score is read from the page itself, on the CPU, no OCR and no GPU. The spec of the game lists JS expressions ("js"), tried in order, then two general ones.
GENERAL_JS = ["(document.body.innerText.match(/score\\D{0,15}?(\\d[\\d,]*)/i) || [])[1]",          # a "Score ..." text in the page
              "window.__gga_score && window.__gga_score()"]                                       # a "Score" text drawn on a canvas (CANVAS_TEXT_HOOK)
JS_TRY = """(cands) => {
  const num = v => { if (typeof v === 'number') return isFinite(v) ? v : null; if (typeof v === 'string') { const m = v.replace(/,/g, '').match(/-?\\d+(\\.\\d+)?/); return m ? parseFloat(m[0]) : null; } return null; };
  for (let i = 0; i < cands.length; i++) { try { const v = num((0, eval)(cands[i])); if (v !== null) return [i, v]; } catch (e) {} }
  return null; }"""
# Records every text the page draws on a canvas (play.py adds it as an init script for pool games); __gga_score() finds a 'Score 123' text or a 'Score' label followed by a number.
CANVAS_TEXT_HOOK = """(() => { const log = []; window.__gga_texts = log;
  for (const name of ['fillText', 'strokeText']) { const o = CanvasRenderingContext2D.prototype[name];
    CanvasRenderingContext2D.prototype[name] = function (t, ...a) { try { log.push(String(t)); if (log.length > 400) log.splice(0, 200); } catch (e) {} return o.call(this, t, ...a); }; }
  window.__gga_score = () => { for (let i = log.length - 1; i >= 0; i--) { const s = log[i]; const m = s.match(/score\\D{0,12}?(\\d[\\d,]*)/i); if (m) return m[1];
    if (/^\\s*score:?\\s*$/i.test(s) && log[i + 1] && /^\\s*\\d[\\d,]*\\s*$/.test(log[i + 1])) return log[i + 1]; } return null; }; })();"""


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
        self.js = list(spec.get("js") or [])             # test-pool game: JS expressions that give the score (the general ones are tried after them)
        self.pool = "js" in spec
        self.supported = game_id in SUPPORTED or self.pool
        self.how = None                                    # which expression gave the score (written to result.json)
        self.best = None
        self.last = None
        self.recent = []                                 # last OCR reads: the median of 3 drops a single misread frame
        self.battle_start = self.battle_last = None     # cavebots

    def read(self, page, jpg: bytes):
        """Raw metric now, or None if unreadable."""
        g = self.game_id
        if self.pool:
            cands = self.js + GENERAL_JS
            got = page.evaluate(JS_TRY, cands)
            if not got:
                return None
            self.how = self.how or (cands[got[0]][:60] + ("" if got[0] < len(self.js) else "  [general]"))
            return float(got[1])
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
        except Exception as e:
            if self.pool and not getattr(self, "err", False):
                self.err = True
                print(f"score reader failed for {self.game_id}: {type(e).__name__}: {str(e)[:200]}", flush=True)     # once; the run goes on unscored
            return
        if v is None:
            return
        self.last = v
        if self.pool:                                     # exact page reads: the best is the highest value seen (dips and restarts are ignored)
            self.best = v if self.best is None else max(self.best, v)
            return
        if self.game_id != "off_line":                    # off_line is exact (JS); OCR games: one misread frame (1350 read as 1950) must not become the best
            self.recent = (self.recent + [v])[-3:]
            v = sorted(self.recent)[len(self.recent) // 2] if len(self.recent) == 3 else min(self.recent)
        # accept dips silently (best is kept); reject implausible jumps (OCR misreads)
        if self.best is None or v > self.best and v <= max(self.best * 3, self.best + 5 * self.reference / 20):
            self.best = v

    def normalized(self):
        if not self.supported or self.pool:               # the pool has no reference: its games are rated against the idle and random baselines (pool_report.py)
            return None
        if self.best is None:
            return 0.0
        return min(1.0, max(0.0, (self.best - self.floor) / (self.reference - self.floor)))
