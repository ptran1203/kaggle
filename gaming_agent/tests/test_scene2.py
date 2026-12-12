"""Offline tests of lv/scene2.py (GGA_SCENE=2): sprites merge, tile patterns drop, text rows collapse, movers are marked, frames never 'move'.
Run from gaming_agent/:  python tests/test_scene2.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_loop  # noqa: F401  (sets up the import paths and env)
from PIL import Image, ImageDraw

from lv import scene2

BG, WALL, RED, WHITE, GREEN = (30, 30, 40), (80, 110, 140), (220, 30, 30), (255, 255, 255), (40, 190, 60)


def world(x, tiles=True, text=True):
    im = Image.new("RGB", (640, 400), BG)
    d = ImageDraw.Draw(im)
    if tiles:
        for i in range(12):
            for j in range(4):
                d.rectangle([20 + i * 16, 300 + j * 16, 29 + i * 16, 309 + j * 16], fill=WALL)      # 48 identical tiles
    if text:
        for i in range(8):
            d.rectangle([30 + i * 11, 20, 34 + i * 11 + (i % 3), 26], fill=WHITE)                    # 8 glyphs of different widths on one row
    d.rectangle([x, 150, x + 9, 159], fill=RED)                                                      # a two-colour sprite
    d.rectangle([x + 10, 150, x + 17, 159], fill=WHITE)
    d.rectangle([500, 80, 520, 100], fill=GREEN)                                                     # a still object
    d.rectangle([5, 5, 634, 394], outline=WALL)                                                      # a frame around everything
    return im


def test_scene():
    a = scene2.analyze(world(100))
    b = scene2.analyze(world(112), a, 0.2)
    kinds = [x["kind"] for x in b["blobs"]]
    assert not any(x["kind"] == "thing" and x["name"] == "gray" and x["w"] < 25 and x["cy"] > 290 for x in b["blobs"]), "tile pattern was not dropped"
    assert kinds.count("text") == 1, f"text row should be one blob: {kinds}"
    sprite = [x for x in b["blobs"] if abs(x["cy"] - 155) < 12 and x["kind"] == "thing"]
    assert len(sprite) == 1 and sprite[0]["moved"], f"two-colour sprite should be one moving blob: {sprite}"
    assert len(sprite[0]["colors"]) >= 2, sprite[0]["colors"]
    assert sprite[0]["vx"] > 0, f"moving right at 12 px / 0.2 s: {sprite[0]}"
    still = [x for x in b["blobs"] if abs(x["cx"] - 510) < 15 and abs(x["cy"] - 90) < 15]
    assert still and not still[0]["moved"], "the still object must not be marked moving"
    assert not any(x["moved"] for x in b["blobs"] if x["kind"] == "frame"), "a frame cannot move"
    assert b["blobs"][0]["moved"], "the moving blob comes first"
    c = scene2.analyze(world(112), b, 0.2)
    assert not any(x["moved"] for x in c["blobs"]), "nothing moved between two equal frames"
    assert "MOVING" in scene2.describe(b)


if __name__ == "__main__":
    test_scene()
    print("ok")
