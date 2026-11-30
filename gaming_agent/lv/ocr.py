"""On-screen text reader (EasyOCR, GPU). New code, not part of the public notebook.

read(frame) -> [(text, x, y)] with x, y on the 0-999 action grid, reading order, confident words only.
"""
import re
import numpy as np
from PIL import Image

_reader = None
START_WORDS = re.compile(r"\b(play|start|begin|retry|restart|continue|again|resume|new game|next|ok|launch|go)\b", re.I)
KEY_HINT = re.compile(r"\bpress\s+(?:the\s+)?(space|enter|return|esc|escape|[a-z0-9])\b", re.I)


def load():
    global _reader
    if _reader is None:
        import easyocr
        _reader = easyocr.Reader(["en"], gpu=True, verbose=False)
    return _reader


def read(frame: Image.Image, min_conf=0.35, max_items=14):
    load()
    im = frame.convert("RGB")
    scale = 800 / im.width if im.width > 800 else 1.0
    if scale != 1.0:
        im = im.resize((int(im.width * scale), int(im.height * scale)), Image.BILINEAR)
    w, h = im.size
    out = []
    for box, text, conf in _reader.readtext(np.asarray(im)):
        text = text.strip()
        if conf < min_conf or len(text) < 2 or not re.search(r"[A-Za-z0-9]", text):
            continue
        xs = [p[0] for p in box]; ys = [p[1] for p in box]
        out.append((text[:40], int(sum(xs) / 4 / w * 999), int(sum(ys) / 4 / h * 999)))
    out.sort(key=lambda t: (round(t[2] / 60), t[1]))
    return out[:max_items]


def actions(texts):
    """Start-like targets from the text: ['click X Y', 'tap Space', ...] in priority order."""
    cands = []
    for text, x, y in texts:
        m = KEY_HINT.search(text)
        if m:
            k = m.group(1).lower()
            cands.append("tap " + {"space": "Space", "enter": "Enter", "return": "Enter", "esc": "Escape", "escape": "Escape"}.get(k, k))
        if START_WORDS.search(text):
            cands.append(f"click {x} {y}")
    return list(dict.fromkeys(cands))
