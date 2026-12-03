"""Light test: can the local model point at the score / signals on a game frame?  python signal_test.py [frame_index]
Needs the llama server on :8891 (python -m lv.backend). Saves runs/signal_test/<game>.jpg (frame with markers) + prints replies."""
import base64, io, json, re, sys, zipfile
from pathlib import Path
from PIL import Image, ImageDraw
from lv.backend import action_prefix, server_json, MANAGER

SRC = Path("runs/kaggle_exp5test/runs")
OUT = Path("runs/signal_test"); OUT.mkdir(parents=True, exist_ok=True)
idx = int(sys.argv[1]) if len(sys.argv) > 1 else 400
SYSTEM = "You look at one frame of a browser game and answer only with JSON."
ASK = ('List the numbers or bars on screen that show the player\'s progress or state: score, points, money/coins, health, lives, timer, level. '
       'For each give its kind and the centre of the number on a 0-999 grid (x from left, y from top). '
       'Answer only with a JSON list like [{"kind":"score","x":120,"y":30}]. If the screen shows none, answer [].')
MANAGER.start()
for game in ["off_line", "asteroid_capitalist", "blarglike", "cavebots"]:
    z = zipfile.ZipFile(SRC / f"general__{game}" / "frames.zip")
    img = Image.open(io.BytesIO(z.read(f"{idx:05d}.jpg"))).convert("RGB")
    small = img.copy(); small.thumbnail((960, 600))
    buf = io.BytesIO(); small.save(buf, "JPEG", quality=90)
    prefix = action_prefix(SYSTEM, ASK, MANAGER.marker, 1, lead="[")
    r = server_json("/completion", dict(prompt=dict(prompt_string=prefix, multimodal_data=[base64.b64encode(buf.getvalue()).decode()]),
                                        temperature=0, top_k=1, n_predict=200, cache_prompt=False, stop=["<|end_message|>"]), timeout=120)
    reply = "[" + r["content"].strip()
    print(f"\n== {game} (frame {idx}, {img.size}): {reply}")
    d = ImageDraw.Draw(img)
    for m in re.finditer(r'"kind"\s*:\s*"([^"]+)"\s*,\s*"x"\s*:\s*(\d+)\s*,\s*"y"\s*:\s*(\d+)', reply):
        x, y = int(m[2]) * img.width // 1000, int(m[3]) * img.height // 1000
        d.rectangle([x - 150, y - 40, x + 150, y + 40], outline="magenta", width=4)
        d.text((x - 150, y - 58), m[1], fill="magenta")
    img.save(OUT / f"{game}.jpg", quality=85)
