"""Draw the agent's inputs on a replay frame (used by make_video.py and viewer_app.py), so you see what was pressed, not only the text.

    ov = ActionOverlay()
    for step in steps:           # steps.js rows, in order
        ov.feed(step)            # remembers the newest action (tool + params) and the mouse position
        ov.draw(frame, step["t"])  # frame: PIL RGB image of the whole screen (any size, the game is 1600x1000)

What is drawn (about half a second for short inputs, as long as the input lasts for long ones):
  left click    lime ring + crosshair, ring shrinks            right click  magenta ring + crosshair
  hover / move  yellow ring (the pointer stays as a small yellow dot until the next mouse input)
  hold mouse    filled orange ring + "Hold L 1.2/3.0s"          drag         cyan arrow from start to end
  keys          key caps at the bottom of the frame: "Tap" or "Hold 0.3s" + the caps; arrows are drawn as arrows
"""
from PIL import Image, ImageDraw, ImageFont

GAME_W, GAME_H = 1600, 1000                     # the harness viewport: mouse x/y in the actions are in these pixels
SHOW_S = 0.5                                    # a short input stays on screen at least this long
LEFT, RIGHT, HOVER, HOLD, DRAG = (90, 255, 90), (255, 80, 255), (255, 225, 0), (255, 150, 30), (60, 220, 255)
ARROWS = {"ArrowLeft": (-1, 0), "ArrowRight": (1, 0), "ArrowUp": (0, -1), "ArrowDown": (0, 1)}
NAMES = {"Space": "Space", " ": "Space", "Enter": "Enter", "Escape": "Esc", "Shift": "Shift", "Control": "Ctrl", "Alt": "Alt",
         "Tab": "Tab", "Backspace": "Bksp", "Delete": "Del"}


def _font(size):
    for name in ("consolab.ttf", "DejaVuSansMono-Bold.ttf", "consola.ttf", "DejaVuSansMono.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def key_label(key):
    """'KeyA' / 'a' -> 'A', 'Digit1' -> '1', 'ArrowLeft' stays (drawn as an arrow), others get a short name."""
    if key in ARROWS:
        return key
    if key in NAMES:
        return NAMES[key]
    if key.startswith("Key") and len(key) == 4:
        return key[3]
    if key.startswith("Digit") and len(key) == 6:
        return key[5]
    return key.upper() if len(key) == 1 else key


def program_of(tool, p):
    """The action as [(keys, buttons, (x, y) or None, seconds)], like play.to_program but without the keys held from before."""
    xy = (p["x"], p["y"]) if "x" in p and tool != "drag" else None
    btn = [p.get("button") or "left"]
    if tool == "sequence":
        return [(list(s.get("keys") or []), list(s.get("buttons") or []), (s["x"], s["y"]) if s.get("x") is not None else None,
                 (s["duration_ms"] / 1000 if s.get("duration_ms") is not None else s.get("duration_frames", 0) / 20)) for s in p["steps"]]
    if tool == "click":
        return [([], [], xy, 0.03), ([], btn, xy, 0.08), ([], [], xy, 0)]
    if tool == "move":
        return [([], [], xy, 0)]
    if tool == "drag":
        return [([], btn, (p["x"], p["y"]), p.get("hold_ms", 100) / 1000 + 0.3), ([], [], (p["x2"], p["y2"]), 0)]
    if tool == "press_key":
        return [([p["key"]], [], None, p.get("hold_ms", 100) / 1000), ([], [], None, 0)]
    if tool == "hold_keys":
        return [(list(p["keys"]), [], None, p["duration_ms"] / 1000), ([], [], None, 0)]
    if tool == "key_down":
        return [([p["key"]], [], None, 0)]
    return []                                    # wait, skip, key_up ...: nothing to draw


def _at(program, dt):
    """The segment of the program that is running dt seconds after it started (None once it is over) and the total length."""
    total = sum(d for *_, d in program)
    t = 0.0
    for keys, buttons, xy, d in program:
        if dt < t + d or (d == 0 and dt <= t):
            return (keys, buttons, xy, dt - t, d), total
        t += d
    return None, total


class ActionOverlay:
    def __init__(self):
        self.pointer = None                      # last mouse position in game pixels
        self.act = None                          # (start time, tool, params, program)

    def feed(self, step):
        """Call for every step of steps.js, in order."""
        tool = step.get("tool")
        if not tool:
            return
        p = step.get("params") or {}
        prog = program_of(tool, p)
        self.act = (step["t"], tool, p, prog)
        for _, _, xy, _ in prog:
            if xy is not None:
                self.pointer = xy

    def draw(self, img, t):
        """Draw on img (PIL RGB) in place and return it."""
        d = ImageDraw.Draw(img, "RGBA")
        sx, sy = img.width / GAME_W, img.height / GAME_H
        unit = max(4, int(img.width / 90))        # ring radius scale (mouse marks are small so they do not hide the game)
        kunit = max(6, int(img.width / 40))       # key cap size
        if self.act is None:
            return img
        t0, tool, p, prog = self.act
        dt = max(0.0, t - t0)
        seg, total = _at(prog, dt)
        # key caps
        keys = []
        hold_s = {}
        for ks, _, _, dur in prog:
            for k in ks:
                hold_s[k] = hold_s.get(k, 0) + dur
        if hold_s and dt <= max(total, SHOW_S):
            keys = list(hold_s)
        # mouse
        if tool in ("click", "move", "sequence", "drag") and self.pointer is not None:
            if tool == "drag":
                self._drag(d, p, dt, total, sx, sy, unit)
            else:
                self._mouse(d, tool, p, prog, seg, dt, total, sx, sy, unit)
        if keys:
            self._keys(d, img, keys, hold_s, dt, total, kunit)
        return img

    def _dot(self, d, x, y, r, col):
        d.ellipse([x - r, y - r, x + r, y + r], fill=col + (255,), outline=(0, 0, 0, 255), width=1)

    def _mouse(self, d, tool, p, prog, seg, dt, total, sx, sy, unit):
        f = _font(max(11, unit * 3 // 2))
        if tool == "click":
            x, y = p["x"] * sx, p["y"] * sy
            if dt > SHOW_S:
                self._dot(d, x, y, max(2, unit // 3), HOVER)
                return
            col = RIGHT if p.get("button") == "right" else LEFT
            self._ring(d, x, y, unit * (1.2 - 0.7 * dt / SHOW_S), col)
            d.text((x + unit * 0.9, y - unit * 1.3), "right click" if p.get("button") == "right" else "click", fill=col + (255,), font=f, stroke_width=2, stroke_fill=(0, 0, 0))
            return
        # sequence / move: the position of the running segment, else the last known position
        if seg is None or seg[2] is None:                 # keys only (no mouse position in this segment): just mark where the pointer rests
            x, y = self.pointer[0] * sx, self.pointer[1] * sy
            self._dot(d, x, y, max(2, unit // 3), HOVER)
            return
        x, y = seg[2][0] * sx, seg[2][1] * sy
        btn = seg[1] if seg else []
        if btn:
            self._ring(d, x, y, unit, HOLD, fill=True)
            lab = "Hold " + ("R" if "right" in btn else "L") + (f" {dt:.1f}/{total:.1f}s" if total > 0.3 else "")
            d.text((x + unit * 0.9, y - unit * 1.3), lab, fill=HOLD + (255,), font=f, stroke_width=2, stroke_fill=(0, 0, 0))
        elif dt <= max(total, SHOW_S) + 0.3:
            self._ring(d, x, y, unit * 0.8, HOVER)
            d.text((x + unit * 0.9, y - unit * 1.3), "hover", fill=HOVER + (255,), font=f, stroke_width=2, stroke_fill=(0, 0, 0))
        else:
            self._dot(d, x, y, max(2, unit // 3), HOVER)

    def _ring(self, d, x, y, r, col, fill=False):
        d.ellipse([x - r, y - r, x + r, y + r], outline=col + (255,), width=2, fill=(col + (70,)) if fill else None)
        d.line([x - r * 1.5, y, x + r * 1.5, y], fill=col + (255,), width=2)
        d.line([x, y - r * 1.5, x, y + r * 1.5], fill=col + (255,), width=2)

    def _drag(self, d, p, dt, total, sx, sy, unit):
        a, b = (p["x"] * sx, p["y"] * sy), (p["x2"] * sx, p["y2"] * sy)
        if dt > total + SHOW_S:
            return
        d.line([a, b], fill=DRAG + (255,), width=4)
        vx, vy = b[0] - a[0], b[1] - a[1]
        n = max(1e-6, (vx * vx + vy * vy) ** 0.5)
        ux, uy = vx / n, vy / n
        h = unit * 0.7
        d.polygon([b, (b[0] - ux * h - uy * h * 0.5, b[1] - uy * h + ux * h * 0.5), (b[0] - ux * h + uy * h * 0.5, b[1] - uy * h - ux * h * 0.5)], fill=DRAG + (255,))
        self._dot(d, a[0], a[1], max(3, unit // 4), DRAG)
        d.text((a[0] + unit * 0.5, a[1] - unit * 1.3), "drag", fill=DRAG + (255,), font=_font(max(11, unit * 3 // 2)), stroke_width=2, stroke_fill=(0, 0, 0))

    def _keys(self, d, img, keys, hold_s, dt, total, unit):
        f = _font(max(12, unit * 2 // 3))
        cap = unit * 2
        longest = max(hold_s.values())
        head = "Tap" if longest <= 0.2 else (f"Hold {longest:.1f}s" if total - dt <= 0 else f"Hold {dt:.1f}/{longest:.1f}s")
        widths = [cap * 2 if key_label(k) in ("Space",) else (cap if len(key_label(k)) <= 2 or k in ARROWS else cap * 1.5) for k in keys]
        tw = d.textlength(head, font=f)
        total_w = tw + 12 + sum(widths) + 8 * len(keys)
        x = (img.width - total_w) / 2
        y = img.height - cap - 10
        d.rounded_rectangle([x - 8, y - 6, x + total_w + 4, y + cap + 6], radius=8, fill=(0, 0, 0, 170))
        d.text((x, y + cap / 2 - f.size / 2), head, fill=(255, 255, 255, 255), font=f)
        x += tw + 12
        for k, w in zip(keys, widths):
            d.rounded_rectangle([x, y, x + w, y + cap], radius=6, fill=(235, 235, 240, 255), outline=(40, 40, 50, 255), width=2)
            if k in ARROWS:
                vx, vy = ARROWS[k]
                cx, cy, r = x + w / 2, y + cap / 2, cap * 0.28
                d.polygon([(cx + vx * r, cy + vy * r), (cx - vx * r - vy * r * 0.9, cy - vy * r + vx * r * 0.9), (cx - vx * r + vy * r * 0.9, cy - vy * r - vx * r * 0.9)], fill=(20, 20, 30, 255))
            else:
                lab = key_label(k)
                ff = f if len(lab) <= 2 else _font(max(10, f.size * 3 // 4))
                d.text((x + w / 2, y + cap / 2), lab, fill=(20, 20, 30, 255), font=ff, anchor="mm")
            x += w + 8


# ---- static marks from a command (for the coach's pictures) --------------------------------------------------
# The video draws what is being played at one instant (ActionOverlay). The coach sees only a few still pictures, so it gets the commands themselves: where they land on the 0-999 grid
# the player reads, drawn on the picture. `box` is the game area inside the image (x0, y0, w, h in pixels): the grid pictures keep it in `pic_box` (a black margin holds the numbers).
_HELPER = ActionOverlay()
LEGEND = ('Marks drawn on the pictures: the player\'s own inputs, where they land on the game. lime ring+cross = left click, magenta = right click, yellow ring = pointer hover, orange filled = mouse held, '
          'cyan arrow = drag, key caps at the bottom = keys (Tap or Hold). A ring with a time (-1.2s) is an earlier input, that many seconds before the picture. The marks are not part of the game.')


def pic_box(img):
    return getattr(img, 'pic_box', None) or (0, 0, img.width, img.height)


def _grid_px(box, gx, gy):
    return box[0] + gx * (box[2] - 1) / 999, box[1] + gy * (box[3] - 1) / 999


def draw_ops(img, ops, box=None, age=None, keys=True):
    """Draw the commands `ops` (lv.core.parse_program output, grid coordinates) on img. age: seconds before the picture (a small ghost ring with that time) or None (a full mark)."""
    box = box or pic_box(img)
    d = ImageDraw.Draw(img, 'RGBA')
    unit = max(4, int(box[2] / 90))
    f = _font(max(11, unit * 3 // 2))
    held, any_key = {}, False
    for op in ops or []:
        kind, xy = op.get('op'), op.get('xy')
        if xy and kind in ('click', 'clicks', 'move', 'drag', 'hold'):
            x, y = _grid_px(box, *xy)
            col = RIGHT if op.get('b') == 'right' else LEFT if kind in ('click', 'clicks') else HOVER if kind == 'move' else DRAG if kind == 'drag' else HOLD
            if age is not None:
                r = unit * 0.8
                d.ellipse([x - r, y - r, x + r, y + r], outline=col + (230,), width=2)
                d.text((x + r + 2, y - r), f'-{age:.1f}s', fill=col + (255,), font=f, stroke_width=2, stroke_fill=(0, 0, 0))
            elif kind == 'drag':
                x2, y2 = _grid_px(box, *op['xy2'])
                d.line([x, y, x2, y2], fill=DRAG + (255,), width=3)
                _HELPER._dot(d, x, y, max(3, unit // 2), DRAG)
                _HELPER._dot(d, x2, y2, max(3, unit // 2), DRAG)
            else:
                _HELPER._ring(d, x, y, unit * (1.0 if kind != 'move' else 0.8), col, fill=(kind == 'hold'))
                lab = {'click': 'right click' if op.get('b') == 'right' else 'click', 'clicks': f"clicks x{op.get('n')}", 'move': 'hover', 'hold': 'hold', 'drag': 'drag'}[kind]
                d.text((x + unit * 0.9, y - unit * 1.3), lab, fill=col + (255,), font=f, stroke_width=2, stroke_fill=(0, 0, 0))
        for k in (op.get('keys') or ([op['key']] if op.get('key') else [])):
            held[k] = max(held.get(k, 0), (op.get('ms') or 0) / 1000 if kind == 'hold' else 0)
            any_key = True
    if keys and any_key and age is None:
        longest = max(held.values())
        _HELPER._keys(d, img, list(held), held, longest, longest, max(6, int(box[2] / 40)))


def draw_trail(img, entries, t_frame, window=3.0, keep=3):
    """entries: [(landing time, ops)]. Draw the ones that landed in the `window` s before this picture (the newest in full, earlier ones as small ghost rings with their age). Returns how many were drawn."""
    box = pic_box(img)
    recent = [(t, ops) for t, ops in entries if t_frame - window < t <= t_frame][-keep:]
    for i, (t, ops) in enumerate(recent):
        draw_ops(img, ops, box, age=None if i == len(recent) - 1 else t_frame - t)
    return len(recent)
