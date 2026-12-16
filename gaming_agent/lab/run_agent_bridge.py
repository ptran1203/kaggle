"""Run the REAL agent (agent_code.py through play.py) on this PC with Haiku instead of Qwen4 (see lab/model_bridge.py for what is and is not the same).

    python lab/run_agent_bridge.py --game asteroid_capitalist --minutes 5 --name haiku_real1
Output: runs/<stamp>_<game>/ (play.py's usual run folder), lab/out/<name>/ (every model call: prompt, pictures, reply), logs/<name>.log is whatever you redirect.
"""
import argparse
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "lab"))

ap = argparse.ArgumentParser()
ap.add_argument("--game", default="asteroid_capitalist")
ap.add_argument("--minutes", type=float, default=5)
ap.add_argument("--name", default="haiku_real")
ap.add_argument("--model", default="haiku")
a = ap.parse_args()

os.environ.setdefault("GGA_LLAMA_PORT", "8891")
os.environ.update(GGA_ARMS="code", GGA_PROFILE="kaggle", GGA_PROMPT="qwen4", GGA_WARMUP="0", PYTHONIOENCODING="utf8")     # the controller config of the Kaggle runs; the rest is the shipped default
os.environ.setdefault("GGA_MAX_REPLY_S", "600")      # a reply from another model may take 10-60 s; play.py must not stop the run for it

import model_bridge  # noqa: E402
from lv import backend  # noqa: E402

backend.gpu_check = lambda *args, **kw: None         # there is no model on the GPU here
backend.speed_check = lambda *args, **kw: None
_json = backend.server_json
backend.server_json = lambda path, body=None, timeout=60: _json(path, body, max(timeout, 600))        # a Haiku reply takes 10-90 s, the agent's own socket limits (60 s) are for a GPU
out = ROOT / "lab" / "out" / a.name
srv, bridge = model_bridge.serve(out, backend.PORT, a.model)
print("bridge on", backend.ADDRESS, "model", a.model, "| calls saved in", out, flush=True)
sys.argv = ["play.py", "--game", a.game, "--agent", str(ROOT / "agent_code.py"), "--minutes", str(a.minutes), "--no-open"]
os.chdir(ROOT)
runpy.run_path(str(ROOT / "play.py"), run_name="__main__")
