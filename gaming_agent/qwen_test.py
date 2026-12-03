"""One-shot check of the Qwen3.5 prompt format: python qwen_test.py   (env GGA_GGUF, GGA_MMPROJ, GGA_PROMPT=chatml are set below)"""
import io, os, sys, time, zipfile
os.environ.update(GGA_GGUF=os.path.abspath("data/models/qwen35/Qwen3.5-9B-UD-Q4_K_XL.gguf"), GGA_MMPROJ=os.path.abspath("data/models/qwen35/mmproj-F16.gguf"),
                  GGA_PROMPT="chatml", GGA_PROFILE="local")
sys.path.insert(0, "."); sys.path.insert(0, "data")
from PIL import Image
from lv.backend import MANAGER
from lv import core as C
MANAGER.start()
for game in ["off_line", "asteroid_capitalist"]:
    z = zipfile.ZipFile(f"runs/kaggle_exp5test/runs/general__{game}/frames.zip")
    img = Image.open(io.BytesIO(z.read("00400.jpg"))).convert("RGB")
    for mode, system, lead in (("line", C.SYSTEM_ACT, ""), ("see", C.SYSTEM_ACT_SEE, ""), ("plan", C.SYSTEM_PLAN, "SCREEN:")):
        t = time.time()
        r = MANAGER.generate(system, [img], f"Game: {game}\nControls: arrow keys\nThe screenshot is NOW. Your commands:", lead, 120, mode)
        print(f"--- {game} {mode} {time.time()-t:.1f}s\n{r[:300]}")
