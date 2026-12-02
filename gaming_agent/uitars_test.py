"""Does UI-TARS-1.5-7B (Q4, local llama-server) click the right place on game menus, and how fast?

    python uitars_test.py

Cases: saved first frames of public games. For the games with a Play button the true position comes from OCR of the
word PLAY (lv/ocr.py); the others only check which action type it picks. The image is resized to 1120x700 (multiples of
28, the Qwen2.5-VL patch size) so the model's pixel coordinates need no extra mapping. Prints one line per case.
"""
import base64, io, json, os, re, subprocess, sys, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "data"))
from PIL import Image

PORT = 8892
MODEL = HERE / "data/models/uitars/UI-TARS-1.5-7B.Q4_K_M.gguf"
MMPROJ = HERE / "data/models/uitars/UI-TARS-1.5-7B.mmproj-f16.gguf"
EXE = HERE / "data/llama/bin/llama-server.exe"
SIZE = (1120, 700)
SYSTEM = """You are a GUI agent. You are given a task and a screenshot. You need to perform the next action to complete the task.

## Output Format
Thought: <one short sentence>
Action: <action>

## Action Space
click(start_box='(x,y)')
left_double(start_box='(x,y)')
right_single(start_box='(x,y)')
drag(start_box='(x1,y1)', end_box='(x2,y2)')
hotkey(key='')
type(content='')
scroll(start_box='(x,y)', direction='down or up or right or left')
wait()
finished()

## Note
- (x,y) are pixel coordinates in the screenshot. Keep Thought to one short sentence."""

CASES = [  # name, frame, task, expect_ocr_word
    ("asteroid title", "runs/ab_asteroid_capitalist_m1/frames/00000.jpg", "Start playing this game.", "PLAY"),
    ("cavebots menu", "runs/20261130_170415_cavebots/frames/00000.jpg", "Start playing this game.", "PLAY"),
    ("off_line title", "runs/abo_off_line_o1/frames/00000.jpg", "Start playing this game.", None),
    ("blarglike title", "runs/ab_blarglike_m1/frames/00000.jpg", "Start playing this game.", None),
]


def post(path, body, timeout=120):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def healthy():
    try:
        return urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2).status == 200
    except OSError:
        return False


def start_server():
    log = open(HERE / "logs" / "uitars-server.log", "w")
    proc = subprocess.Popen([str(EXE), "--model", str(MODEL), "--mmproj", str(MMPROJ), "--host", "127.0.0.1", "--port", str(PORT),
                             "-ngl", "99", "-c", "8192", "-np", "1", "-fa", "on", "--jinja", "--no-webui"],
                            cwd=str(EXE.parent), stdout=log, stderr=subprocess.STDOUT)
    t0 = time.time()
    while not healthy():
        if proc.poll() is not None:
            sys.exit("server exited:\n" + (HERE / "logs" / "uitars-server.log").read_text(errors="replace")[-2000:])
        if time.time() - t0 > 300:
            sys.exit("server not ready")
        time.sleep(1)
    return proc


def ask(img, task):
    buf = io.BytesIO(); img.save(buf, "JPEG", quality=90)
    url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    body = dict(messages=[{"role": "system", "content": SYSTEM},
                          {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                                       {"type": "text", "text": "Task: " + task}]}],
                temperature=0, max_tokens=160)
    t0 = time.time()
    r = post("/v1/chat/completions", body)
    return r["choices"][0]["message"]["content"], time.time() - t0, r.get("usage", {}).get("completion_tokens")


def truth(img, word):
    from lv import ocr
    for text, x, y in ocr.read(img, min_conf=0.2, max_items=30):
        if word.lower() in text.lower():
            return x, y                                   # 0-999 grid
    return None


def main():
    proc = None if healthy() else start_server()
    try:
        for name, frame, task, word in CASES:
            raw = Image.open(HERE / frame).convert("RGB")
            tgt = truth(raw, word) if word else None
            reply, secs, ntok = ask(raw.resize(SIZE, Image.LANCZOS), task)
            m = re.search(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)", reply.split("Action:")[-1])
            got = (round(int(m.group(1)) / SIZE[0] * 999), round(int(m.group(2)) / SIZE[1] * 999)) if m else None
            err = None if not (tgt and got) else round(((got[0] - tgt[0]) ** 2 + (got[1] - tgt[1]) ** 2) ** .5)
            print(f"\n== {name}: {secs:.1f}s, {ntok} tokens | true={tgt} predicted={got} off_by={err} (grid units, 1000 = full width)")
            print(reply.strip()[:300])
    finally:
        if proc is not None:
            proc.terminate()


if __name__ == "__main__":
    main()
