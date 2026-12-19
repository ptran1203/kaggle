"""Debug a written policy on recorded frames: what does each color_mask / centroid call select, and what does the policy return?

    python lab/trace_policy.py <policy.py> <run folder with frames.zip> --at 30 60 120 [--out DIR]
    python lab/trace_policy.py <policy.py> <run folder> --ticks 150 300          # tick numbers = the jpg names in frames.zip

For every chosen frame it writes <out>/frame_<tick>.jpg: the frame first, then one panel per color_mask call with the pixels it selected painted on, and under each panel
the source line, the colour range, the pixel count and the centre. The text log (calls, counts, returned keys, errors) is printed and saved as trace.txt.
Hooks: scene.color_mask and scene.centroid are wrapped, nothing else changes; the policy runs in the same sandbox as live. Frames are the stored 640x400 ones (colours are the same as live).
The run folder is only read."""
import argparse, io, json, re, sys, zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from lv import policy_api as PA  # noqa: E402
from lv import code_check as CK  # noqa: E402

PAINT = [(255, 0, 255), (0, 255, 255), (80, 255, 0), (255, 60, 60), (255, 200, 0), (120, 120, 255)]
PANEL_W = 480


class Traced:
    """The scene a policy sees, with color_mask and centroid logged (which source line called, the range, how many pixels, where)."""

    def __init__(self, scene, source):
        object.__setattr__(self, "_s", scene)
        object.__setattr__(self, "_src", source.splitlines())
        object.__setattr__(self, "calls", [])
        object.__setattr__(self, "masks", [])

    def _line(self):
        n = sys._getframe(2).f_lineno
        return n, (self._src[n - 1].strip() if 0 < n <= len(self._src) else "")

    def color_mask(self, lo, hi):
        m = self._s.color_mask(lo, hi)
        n, text = self._line()
        c = self._s.centroid(m)
        self.masks.append((n, text, tuple(lo), tuple(hi), np.array(m, dtype=bool), c))
        self.calls.append(f"line {n}: color_mask{tuple(lo)}..{tuple(hi)} -> {int(m.sum())} px" + (f", centre ({c[0]:.0f}, {c[1]:.0f})" if c else ", NOTHING selected"))
        return m

    def centroid(self, mask, rows=None):
        c = self._s.centroid(mask, rows)
        n, _ = self._line()
        self.calls.append(f"line {n}: centroid -> " + (f"({c[0]:.0f}, {c[1]:.0f}) from {c[2]} px" if c else "None (empty mask)"))
        return c

    def __getattr__(self, name):
        if name in PA.PixelView._OK:
            return getattr(self._s, name)
        raise AttributeError(f"scene.{name} does not exist")


def load_frames(run):
    z = zipfile.ZipFile(Path(run) / "frames.zip")
    return {int(Path(n).stem): n for n in z.namelist() if n.endswith(".jpg")}, z


def panel(rgb, mask, title, lines):
    a = np.array(rgb, dtype=np.uint8)
    h, w = a.shape[:2]
    scale = PANEL_W / w
    img = Image.fromarray(a).resize((PANEL_W, int(h * scale)))
    if mask is not None:
        m = np.array(Image.fromarray(mask.astype(np.uint8) * 255).resize(img.size, Image.NEAREST)) > 0
        if mask.sum() and mask.sum() < 0.02 * mask.size:                       # a small thing stays visible
            ys, xs = np.nonzero(m)
            for y, x in zip(ys, xs):
                m[max(0, y - 3):y + 4, max(0, x - 3):x + 4] = True
        b = np.array(img)
        b[m] = title[1]
        img = Image.fromarray(b)
    out = Image.new("RGB", (PANEL_W, img.height + 14 * len(lines) + 6), (25, 25, 25))
    out.paste(img, (0, 0))
    d = ImageDraw.Draw(out)
    for i, t in enumerate(lines):
        d.text((4, img.height + 3 + 14 * i), t[:80], fill=(255, 255, 255))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy")
    ap.add_argument("run")
    ap.add_argument("--at", nargs="*", type=float, default=[], help="game seconds")
    ap.add_argument("--ticks", nargs="*", type=int, default=[])
    ap.add_argument("--out", default=str(HERE.parent / "runs" / "policy_debug"))
    a = ap.parse_args()
    code = Path(a.policy).read_text(encoding="utf-8")
    names, z = load_frames(a.run)
    have = sorted(names)
    want = list(a.ticks) + [round(t / 0.2) for t in a.at]
    if not want:
        want = [have[int(len(have) * f)] for f in (0.1, 0.4, 0.7)]
    ticks = [min(have, key=lambda k: abs(k - t)) for t in want]
    fn = CK.compile_policy(code)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    state, log = {}, []
    for k in ticks:
        rgb = np.array(Image.open(io.BytesIO(z.read(names[k]))).convert("RGB"))
        h, w = rgb.shape[:2]
        scene = PA.PolicyScene(w, h, [], k * 0.2, rgb=rgb, state=state, past=lambda j: None)
        tr = Traced(PA.PixelView(scene), code)
        try:
            res = fn(tr)
            keys, buttons, aim = CK.parse_out(res, w, h)
            ret = f"keys {keys + [b + 'Mouse' for b in buttons]}" + (f", aim {aim}" if aim else "")
        except Exception as e:
            ret = f"RAISED {type(e).__name__}: {str(e)[:200]}"
        log.append(f"== tick {k} (t={k * 0.2:.1f} s, {w}x{h}) -> {ret}")
        log += ["   " + c for c in tr.calls]
        if state.get("debug") is not None:
            log.append(f"   scene.state['debug'] = {str(state['debug'])[:200]}")
        panels = [panel(rgb, None, (None, None), [f"tick {k}  t={k * 0.2:.1f}s", ret])]
        for i, (n, text, lo, hi, m, c) in enumerate(tr.masks[:8]):
            col = PAINT[i % len(PAINT)]
            panels.append(panel(rgb, m, (None, col), [f"L{n}: {text}", f"{lo}..{hi}", f"{int(m.sum())} px" + (f", centre ({c[0]:.0f},{c[1]:.0f})" if c else ", EMPTY")]))
        cols = 3
        rows = (len(panels) + cols - 1) // cols
        ph = max(p.height for p in panels)
        sheet = Image.new("RGB", (PANEL_W * cols, ph * rows), (0, 0, 0))
        for i, p in enumerate(panels):
            sheet.paste(p, ((i % cols) * PANEL_W, (i // cols) * ph))
        sheet.save(out / f"frame_{k:05d}.jpg", quality=88)
        log.append(f"   picture: {out / f'frame_{k:05d}.jpg'}")
    text = "\n".join(log)
    (out / "trace.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
