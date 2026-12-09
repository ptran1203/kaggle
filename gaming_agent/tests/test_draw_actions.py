"""Offline tests for lv/draw_actions.py (what is drawn on a replay frame). Run from gaming_agent/:  python tests/test_draw_actions.py"""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from PIL import Image
from lv import draw_actions as D

BG = (20, 20, 20)


def frame():
    return Image.new("RGB", (640, 400), BG)


def drawn(img, box):
    """Number of pixels in box (x0, y0, x1, y1) that differ from the background."""
    c = img.crop(box)
    return sum(1 for px in c.getdata() if px != BG)


def step(t, tool, params):
    return {"n": 0, "t": t, "tool": tool, "params": params}


def has_colour(img, col, tol=40):
    return any(all(abs(a - b) <= tol for a, b in zip(px, col)) for px in img.getdata())


def test_left_and_right_click_use_different_colours_at_the_point():
    for button, col in ((None, D.LEFT), ("right", D.RIGHT)):
        ov = D.ActionOverlay()
        p = {"x": 800, "y": 500}
        if button:
            p["button"] = button
        s = step(1.0, "click", p)
        ov.feed(s)
        im = ov.draw(frame(), 1.0)
        assert im.getpixel((320, 200 - 14)) != BG or drawn(im, (300, 180, 340, 220)) > 20     # 800,500 in game pixels = 320,200 on a 640x400 frame
        assert has_colour(im, col)


def test_click_fades_to_a_dot_after_half_a_second():
    ov = D.ActionOverlay()
    ov.feed(step(1.0, "click", {"x": 800, "y": 500}))
    early = drawn(ov.draw(frame(), 1.1), (0, 0, 640, 400))
    late = drawn(ov.draw(frame(), 1.0 + D.SHOW_S + 0.4), (0, 0, 640, 400))
    assert early > late > 0                              # a small dot stays: it marks where the pointer is


def test_tap_a_key_shows_the_label_and_cap_at_the_bottom_only():
    ov = D.ActionOverlay()
    ov.feed(step(2.0, "press_key", {"key": "KeyA"}))
    im = ov.draw(frame(), 2.1)
    assert drawn(im, (0, 330, 640, 400)) > 200 and drawn(im, (0, 0, 640, 300)) == 0
    assert D.key_label("KeyA") == "A" and D.key_label("Digit3") == "3" and D.key_label("Escape") == "Esc"


def test_arrow_keys_are_drawn_without_a_text_glyph():
    ov = D.ActionOverlay()
    ov.feed(step(0.0, "hold_keys", {"keys": ["ArrowLeft", "ArrowUp"], "duration_ms": 400}))
    im = ov.draw(frame(), 0.2)
    assert drawn(im, (0, 330, 640, 400)) > 300
    assert D.key_label("ArrowLeft") == "ArrowLeft"        # the cap shows a triangle, the name is never printed


def test_hold_mouse_sequence_is_an_orange_ring_for_its_whole_length_then_gone():
    ov = D.ActionOverlay()
    ov.feed(step(5.0, "sequence", {"steps": [{"keys": [], "buttons": ["left"], "x": 896, "y": 350, "duration_ms": 3000},
                                              {"keys": [], "buttons": [], "x": 896, "y": 350, "duration_ms": 0}]}))
    assert has_colour(ov.draw(frame(), 7.5), D.HOLD)
    assert not has_colour(ov.draw(frame(), 9.5), D.HOLD)


def test_sequence_keys_and_hover_and_drag():
    ov = D.ActionOverlay()
    ov.feed(step(0.0, "sequence", {"steps": [{"keys": ["KeyD"], "buttons": [], "x": 400, "y": 300, "duration_ms": 300},
                                              {"keys": [], "buttons": [], "x": 400, "y": 300, "duration_ms": 0}]}))
    im = ov.draw(frame(), 0.1)
    assert has_colour(im, D.HOVER) and drawn(im, (0, 330, 640, 400)) > 100
    ov.feed(step(1.0, "drag", {"x": 400, "y": 400, "x2": 1200, "y2": 800}))
    assert has_colour(ov.draw(frame(), 1.1), D.DRAG)


def test_wait_and_unknown_tools_draw_nothing_and_no_action_yet_draws_nothing():
    ov = D.ActionOverlay()
    assert drawn(ov.draw(frame(), 0.0), (0, 0, 640, 400)) == 0
    ov.feed(step(0.0, "wait", {"duration_ms": 1000}))
    assert drawn(ov.draw(frame(), 0.5), (0, 0, 640, 400)) == 0


def test_keys_only_input_does_not_redraw_the_old_mouse_ring():
    ov = D.ActionOverlay()
    ov.feed(step(0.0, "click", {"x": 800, "y": 500}))
    ov.feed(step(5.0, "sequence", {"steps": [{"keys": ["ArrowLeft"], "buttons": [], "x": None, "y": None, "duration_ms": 3000},
                                              {"keys": [], "buttons": [], "x": None, "y": None, "duration_ms": 0}]}))
    im = ov.draw(frame(), 5.5)
    assert im.getpixel((320 + 18, 200)) == BG and im.getpixel((320, 200)) != BG         # a small dot at the pointer, no ring or crosshair arm


def test_frame_of_any_size_scales_the_position():
    ov = D.ActionOverlay()
    ov.feed(step(0.0, "click", {"x": 1400, "y": 900}))
    im = Image.new("RGB", (800, 500), BG)
    ov.draw(im, 0.0)
    assert drawn(im, (600, 350, 800, 500)) > 30 and drawn(im, (0, 0, 400, 250)) == 0       # 1400,900 -> 700,450


if __name__ == "__main__":
    bad = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok  ", name)
            except Exception as e:
                bad += 1
                print("FAIL", name, type(e).__name__, e)
    sys.exit(1 if bad else 0)
