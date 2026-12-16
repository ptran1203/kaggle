"""Talking to the model, logging, and the files the controller leaves in the run folder (policies/, notes, the log).

Everything that reaches the model server goes through ask_model / see_line / ask_text / screen_line; tests patch them here."""
import io, os, re, time
from pathlib import Path

from lv.backend import MANAGER, STOPS, TIMINGS, action_prefix, server_json
from lv.code_prompts import SCREEN_Q

HERE = Path(__file__).resolve().parent.parent

LOG = Path(os.environ.get("GGA_LOGDIR") or HERE / "logs") / "code_policies.log"   # Kaggle: the run folder (the dataset is read-only)
POLICY_TOKENS = int(os.environ.get("GGA_POLICY_TOKENS", 2400))        # reply budget for the policy code: a cut-off function does not compile (runs 017/019 lost most policies at 700)
POLICY_TOKENS_MAX = int(os.environ.get("GGA_POLICY_TOKENS_MAX", 4800))  # a reply that still hits the budget is asked again with double, up to this
FLASH = os.environ.get("GGA_BACKEND") == "flashnext"   # the model is Flash-Next on SGLang (OpenAI-style API through MANAGER.generate): there is no llama-server /completion to call


# -- the model ---------------------------------------------------------------------------------------

def _imgs(image):
    """One picture or a list of pictures -> a list: pictures are always sent one by one (never stitched into one image)."""
    return list(image) if isinstance(image, (list, tuple)) else [image]


def _b64s(images):
    import base64
    out = []
    for im in images:
        buf = io.BytesIO(); im.save(buf, "JPEG", quality=85)
        out.append(base64.b64encode(buf.getvalue()).decode())
    return out


def flash_text(system, text, image, max_new):
    """The same question through the active backend's generate() (Flash-Next): the reply without a leading SEE: / STATE: / VERDICT: label. Helper mode: a slow reply never stops the run."""
    out = MANAGER.generate(system, _imgs(image), text, "", max_new, "judge")
    return re.sub(r"^\s*(SEE|STATE|VERDICT)\s*:\s*", "", out or "").strip()


POLICY_TEMP = {"t": 0.2}          # sampling temperature of the policy writer: write_policy raises it on a retry


def ask_model(system, text, image):
    if FLASH:                                            # Flash-Next answers a chat message: take the code out of its reply (fenced or not)
        t0 = time.time()
        out = MANAGER.generate(system, _imgs(image), text, "", POLICY_TOKENS, "judge") or ""
        TIMINGS["policy"].append(time.time() - t0)
        m = re.search(r"```(?:python)?\s*\n(.*?)(?:```|\Z)", out, re.S)
        body = m.group(1) if m else out
        i = body.find("def policy")
        return body[i:].rstrip() if i >= 0 else "def policy(scene):" + chr(10) + body.rstrip()
    b64s = _b64s(_imgs(image))
    t0 = time.time()
    prefix = action_prefix(system, text, MANAGER.marker, len(b64s), lead="```python\ndef policy(scene):\n")
    budget = POLICY_TOKENS
    while True:
        r = server_json("/completion", dict(prompt=dict(prompt_string=prefix, multimodal_data=b64s), temperature=POLICY_TEMP["t"],
                                            n_predict=budget, cache_prompt=False, stop=["```"] + STOPS), timeout=240)
        if r.get("stop_type") != "limit" or budget >= POLICY_TOKENS_MAX:      # a reply cut by the budget is not code: ask again with more room
            break
        log(f"[policy reply cut at {budget} tokens, asking again with {min(POLICY_TOKENS_MAX, budget * 2)}]")
        budget = min(POLICY_TOKENS_MAX, budget * 2)
    TIMINGS["policy"].append(time.time() - t0)
    return "def policy(scene):\n" + r["content"].rstrip()


def see_line(image, question):
    """One short observation line from the model about a frame, used as extra context for policy writing."""
    buf = io.BytesIO(); image.save(buf, "JPEG", quality=85)
    import base64
    b64 = base64.b64encode(buf.getvalue()).decode()
    if FLASH:
        return flash_text("You look at one frame of a browser game and answer in one short factual line.", question, image, 70)
    t0 = time.time()
    prefix = action_prefix("You look at one frame of a browser game and answer in one short factual line.", question, MANAGER.marker, 1, lead="SEE: ")
    r = server_json("/completion", dict(prompt=dict(prompt_string=prefix, multimodal_data=[b64]), temperature=0, top_k=1,
                                        n_predict=70, cache_prompt=False, stop=[chr(10)] + STOPS), timeout=120)
    TIMINGS["observe"].append(time.time() - t0)
    return r["content"].strip()


def ask_text(system, question, image, n=200):
    """A few lines from the model about one frame or a few frames sent as separate pictures (the answer may have several lines)."""
    if FLASH:
        return flash_text(system, question, image, n)
    b64s = _b64s(_imgs(image))
    t0 = time.time()
    prefix = action_prefix(system, question, MANAGER.marker, len(b64s), lead="")
    r = server_json("/completion", dict(prompt=dict(prompt_string=prefix, multimodal_data=b64s), temperature=0, top_k=1,
                                        n_predict=n, cache_prompt=False, stop=STOPS), timeout=120)
    TIMINGS["spec"].append(time.time() - t0)
    return r["content"].strip()


# -- what kind of screen is it (the screen ledger) -------------------------------------------------------

SCREEN_KINDS = ("playing", "menu", "death", "settings", "dialog", "other")
NEEDS_RESTART = ("menu", "death", "settings", "dialog")


def parse_screen(reply):
    """{'kind', 'note', 'button': (x%, y%) or None} from the helper's one line, else None."""
    t = (reply or "").strip()
    m = re.search(r"KIND:\s*([A-Za-z]+)", t, re.I)
    if not m or m.group(1).lower() not in SCREEN_KINDS:
        return None
    n = re.search(r"NOTE:\s*(.*?)(?:\||BUTTON:|$)", t, re.I | re.S)
    b = re.search(r"BUTTON:\s*(\d+(?:\.\d+)?)[ ,]+(\d+(?:\.\d+)?)", t, re.I)
    button = (min(100.0, float(b.group(1))), min(100.0, float(b.group(2)))) if b else None
    return {"kind": m.group(1).lower(), "note": (n.group(1).strip() if n else "")[:120], "button": button}


def screen_line(image):
    """One line from the model about the kind of screen (a background call)."""
    sysm = "You look at one frame of a browser game and answer in one short factual line."
    if FLASH:
        return flash_text(sysm, SCREEN_Q, image, 70)
    buf = io.BytesIO(); image.save(buf, "JPEG", quality=85)
    import base64
    b64 = base64.b64encode(buf.getvalue()).decode()
    t0 = time.time()
    prefix = action_prefix(sysm, SCREEN_Q, MANAGER.marker, 1, lead="KIND: ")
    r = server_json("/completion", dict(prompt=dict(prompt_string=prefix, multimodal_data=[b64]), temperature=0, top_k=1,
                                        n_predict=70, cache_prompt=False, stop=[chr(10)] + STOPS), timeout=60)
    TIMINGS["screen"].append(time.time() - t0)
    return "KIND: " + r["content"].strip()


# -- files and log -----------------------------------------------------------------------------------

POLICY_DIR = LOG.parent / "policies"     # every written policy as a .py file next to the log (the run folder on Kaggle), rejected ones too
FILES = {"game": "game", "n": 0}         # game tag and a running number for the file names


def save_policy(code, header, kind="policy"):
    """Write a policy to policies/<kind>_<game>_<n>.py with a comment header; returns the path (None when the folder cannot be written)."""
    FILES["n"] += 1
    path = POLICY_DIR / f"{kind}_{FILES['game']}_{FILES['n']:02d}.py"
    try:
        POLICY_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text("# " + header.replace(chr(10), " ") + chr(10) + code.rstrip() + chr(10), encoding="utf8")
        return path
    except OSError:
        return None


def note_file(path, line):
    """Append a result line to a saved policy file."""
    if path is not None:
        try:
            with path.open("a", encoding="utf8") as f:
                f.write("# " + line + chr(10))
        except OSError:
            pass


def log(msg):
    try:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with LOG.open("a", encoding="utf8") as f:
            f.write(msg + "\n")
    except OSError:
        pass
    print(msg, flush=True)


NOTES = {"game": None, "lines": []}


def note(line):
    """A line the agent keeps about the game it is playing (what worked, what failed, what the writer noted): shown to the writer on its next steps, saved next to the policies."""
    g = FILES.get("game")
    if NOTES["game"] != g:
        NOTES.update(game=g, lines=[])
    line = " ".join(str(line).split())[:200]
    if not line or line in NOTES["lines"]:
        return
    NOTES["lines"].append(line)
    del NOTES["lines"][:-25]
    try:
        POLICY_DIR.mkdir(parents=True, exist_ok=True)
        (POLICY_DIR / f"notes_{g}.txt").write_text(chr(10).join(NOTES["lines"]), encoding="utf8")
    except OSError:
        pass


def notes_text():
    lines = NOTES["lines"] if NOTES["game"] == FILES.get("game") else []
    return ("NOTES ABOUT THIS GAME from earlier steps (yours and the program's, newest last): use them and do not repeat what failed:" + chr(10) + chr(10).join("- " + l for l in lines[-15:])) if lines else ""


def model_notes(code):
    for m in re.finditer(r"#\s*NOTE:\s*(.+)", code or ""):
        note("you noted: " + m.group(1))
