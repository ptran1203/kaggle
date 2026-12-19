"""Writing the controller. Given the last 30 seconds of play (pictures), the model
  1. makes a plan (goal, what to avoid, how to tell the objects apart in pixels, which actions to use),
  2. writes policy(scene) with numpy / cv2,
  3. sees what the code decides on those pictures and corrects it, at most ADJUSTS times, then the last good version is used.

write_policy() is the entry point (agent_code.Agent runs it on a helper thread). Every write is recorded for pages/2_Code_writing.py."""
import io, json, os, re, time

import numpy as np
from PIL import Image, ImageFilter

from lv import code_io as IO
from lv.code_check import compile_policy, run_on_pictures
from lv.code_io import FILES, log, save_policy
from lv import code_probe as CP
from lv import objects as OBJ
from lv.code_prompts import ENDS_Q, OBJ_Q, PLAN_Q, PROBE_FINAL, PROBE_HISTORY, PROBE_MORE, PROBE_Q, PROBE_SYSTEM, REVISE_Q, WRITER_SYSTEM

ADJUSTS = int(os.environ.get("GGA_ADJUSTS", 3))     # corrections after the first code (each one sees what the code decided on the pictures)
PICTURES = max(1, int(os.environ.get("GGA_PICTURES", 6)))   # pictures taken from the last 30 s: the model looks at them (every call of a write) and the code is tested on them
PROBES = int(os.environ.get("GGA_PROBES", 2))      # rounds in which the model tests its beliefs on the real pixels before the code is written (0 = off)
PLAN_TOKENS = 700
WRITES = {"n": 0, "system": False}


def pick(n, k=PICTURES):
    """k positions spread over a buffer of n frames (the first four are kept for scene.past_rgb)."""
    lo = min(4, max(0, n - 1))
    return sorted({round(lo + i * (n - 1 - lo) / max(1, k - 1)) for i in range(k)})


def _decode(jpg):
    return Image.open(io.BytesIO(jpg)).convert("RGB")


def shots_of(buf, idx):
    """Test pictures for run_on_pictures: the frame at each position of buf, with the four before it as scene.past_rgb."""
    out = []
    for i in idx:
        im = _decode(buf[i][1])
        out.append({"t": buf[i][0], "w": im.width, "h": im.height, "rgb": np.asarray(im, dtype=np.uint8),
                    "past": lambda k, i=i: np.asarray(_decode(buf[i - k][1]), dtype=np.uint8) if i - k >= 0 else None})
    return out


def thumbs_of(buf, idx, width=768):
    """The pictures the model looks at: shrunk with Lanczos (sharper than the default) and sharpened a little, since small sprites blur when shrunk.
    Only the model's copy: the code under test and the live policy read the real pixels."""
    return [shrink(_decode(buf[i][1]), width) for i in idx]


def shrink(im, width=768):
    k = min(1.0, width / max(im.size))
    if k < 1.0:
        im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.LANCZOS)
    return im.filter(ImageFilter.UnsharpMask(radius=1.2, percent=60, threshold=2))


def extract_code(reply):
    """The policy in a model reply: the ```python block that defines policy, else everything from `def policy`. None when there is none."""
    for m in re.finditer(r"```(?:python)?\s*\n(.*?)(?:```|\Z)", reply or "", re.S):
        if "def policy" in m.group(1):
            return m.group(1).strip()
    i = (reply or "").find("def policy")
    return reply[i:].split("```")[0].strip() if i >= 0 else None


def begin_record(pics, plan_prompt, head):
    """One record per write (policy_writes.jsonl next to the log): the pictures, the plan, every try. For pages/2_Code_writing.py."""
    WRITES["n"] += 1
    rec = {"id": WRITES["n"], "game": FILES["game"], "el": FILES.get("el"), "kind": FILES.get("kind"), "t0": time.time(), "image": None, "seen": [head], "spec": None, "tries": []}
    try:
        IO.POLICY_DIR.mkdir(parents=True, exist_ok=True)
        names = []
        for k, im in enumerate(pics):
            names.append(f"write_{rec['id']:02d}_spec{k + 1}.jpg")
            im.save(IO.POLICY_DIR / names[-1], quality=80)
        rec["image"] = names[-1]
        rec["spec"] = {"plan": "", "plan_prompt": plan_prompt, "frames": [{} for _ in names], "raws": [], "images": names, "screen": [pics[0].width, pics[0].height]}
    except Exception:
        pass
    return rec


def end_record(rec, outcome):
    rec["t1"], rec["outcome"] = time.time(), outcome
    try:
        IO.POLICY_DIR.mkdir(parents=True, exist_ok=True)
        if not WRITES["system"]:
            (IO.POLICY_DIR / "write_system.txt").write_text(WRITER_SYSTEM, encoding="utf8")
            WRITES["system"] = True
        with (IO.LOG.parent / "policy_writes.jsonl").open("a", encoding="utf8") as f:
            f.write(json.dumps(rec, default=str) + chr(10))
    except Exception:
        pass


def probe_beliefs(brief, plan, pics, shots, rec):
    """The model tests the plan's beliefs on the real pixels: up to PROBES rounds of (probe snippet -> printed numbers + pictures with its masks painted on), then the FACTS it can stand behind
    and the beliefs it refuted. Returns that text ('' when it gave none)."""
    history, cur, w, h = "", pics, shots[0]["w"], shots[0]["h"]
    for k in range(PROBES + 1):
        last = k == PROBES
        msg = PROBE_Q.format(brief=brief, n=len(pics), plan=plan, w=w, h=h, k=w / max(1, pics[0].width),
                             history=PROBE_HISTORY.format(history=history) if history else "", ask=PROBE_FINAL if last else PROBE_MORE)
        t0, reply = time.time(), IO.ask_text(PROBE_SYSTEM, msg, cur, PLAN_TOKENS)
        code = re.search(r"```(?:python)?\s*\n(.*?)(?:```|\Z)", reply, re.S)
        entry = {"prompt": msg, "reply": reply, "code": code.group(1).strip() if code else None, "output": None, "secs": round(time.time() - t0, 1)}
        rec["probes"].append(entry)
        if code is None or last:
            facts = re.sub(r"```.*?(```|\Z)", "", reply, flags=re.S).strip()
            log("[probe] facts: " + facts.replace(chr(10), " | ")[:400])
            return facts
        entry["output"], marked = CP.run_probe(entry["code"], shots)
        log(f"[probe {k + 1}] " + entry["output"].replace(chr(10), " | ")[:300])
        history += f"Probe {k + 1}:" + chr(10) + "```python" + chr(10) + entry["code"] + chr(10) + "```" + chr(10) + "It printed:" + chr(10) + entry["output"] + chr(10)
        cur = [shrink(Image.fromarray(a)) for _, a in marked] or pics
    return ""


def write_policy(text, buf, endings=()):
    """text: what the model is told (the game, its controls, the code that ran so far and how it did). buf: [(game seconds, jpeg bytes)] of the last 30 s of play.
    endings: how the last runs ended, [{'note': text, 'jpegs': [jpeg bytes, oldest first]}], shown to the plan so it can say what went wrong.
    Returns (code, fn, corrections used). Raises ValueError when no version compiled and ran."""
    idx = pick(len(buf))
    pics, shots = thumbs_of(buf, idx), shots_of(buf, idx)
    times = ", ".join(f"{buf[i][0]:.0f}" for i in idx)
    plan_prompt = PLAN_Q.format(n=len(idx), times=times, brief=text)
    plan_pics = pics
    try:
        frames = [np.asarray(_decode(buf[i][1])) for i in idx]
        per = []
        for fr in frames:
            per.append(OBJ.link(OBJ.find(fr), per[-1] if per else None, fr.shape[1]))
        plan_pics = [OBJ.draw(p, o, p.width / fr.shape[1]) for p, o, fr in zip(pics, per, frames)]
        plan_prompt += OBJ_Q.format(w=frames[0].shape[1], h=frames[0].shape[0], table=OBJ.table(per))
    except Exception as e:
        log(f"[objects failed] {repr(e)[:120]}")
    end_pics = [shrink(_decode(j)) for e in endings for j in e["jpegs"]]
    if end_pics:
        plan_prompt += ENDS_Q.format(a=len(pics) + 1, b=len(pics) + len(end_pics), ends=" ".join(e["note"] for e in endings))
    rec = begin_record(plan_pics, plan_prompt, text.split(chr(10) * 2)[0])
    rec["probes"] = []
    plan = ""
    try:
        t0 = time.time()
        plan = IO.ask_text("You look at game screenshots and think about how to play well.", plan_prompt, plan_pics + end_pics, PLAN_TOKENS)
        if rec["spec"]:
            rec["spec"]["plan"] = plan
        rec["plan_secs"] = round(time.time() - t0, 1)
        log("[plan] " + plan.replace(chr(10), " | ")[:500])
    except Exception as e:
        log(f"[plan failed] {repr(e)[:120]}")
    facts = ""
    if PROBES > 0 and plan:
        try:
            facts = probe_beliefs(text.split(chr(10) * 2)[0], plan, pics, shots, rec)
        except Exception as e:
            log(f"[probe failed] {repr(e)[:160]}")
    base = (text + (chr(10) * 2 + "PLAN (thought out before the code; follow it):" + chr(10) + plan if plan else "")
            + (chr(10) * 2 + "FACTS CHECKED ON THE REAL PIXELS (probes on these pictures; use these colours and places, not the guesses of the plan where they differ):" + chr(10) + facts if facts else ""))
    msg = base + chr(10) * 2 + "Write policy(scene) now."
    best, problem, t_try = None, "no code", time.time()
    reply = IO.ask_model(WRITER_SYSTEM, msg, pics)
    for n in range(ADJUSTS + 1):
        report = ""
        try:
            fn = compile_policy(reply)
            report, problem = run_on_pictures(fn, shots)
        except Exception as e:
            problem = f"it does not compile or has no policy(scene): {repr(e)[:160]}"
        rec["tries"].append({"stage": "code" if n == 0 else "correction", "prompt": msg, "reply": reply, "secs": round(time.time() - t_try, 1), "problem": problem, "report": report, "file": None})
        if problem is None:
            best = (reply, fn, n)
        else:
            log(f"[policy try {n + 1} failed] {problem}")
            rec["tries"][-1]["file"] = getattr(save_policy(reply, f"REJECTED (try {n + 1}): {problem}", "rejected"), "name", None)
        if n == ADJUSTS:
            break
        t_try = time.time()
        msg = (base + chr(10) * 2 + "Your code:" + chr(10) + "```python" + chr(10) + reply + chr(10) + "```" + chr(10)
               + REVISE_Q.format(n=len(idx), report=report or "(it did not run)", problem=(f"Problem: {problem}." + chr(10)) if problem else "", left=ADJUSTS - n - 1))
        out = IO.ask_text(WRITER_SYSTEM, msg, pics, IO.POLICY_TOKENS)
        if problem is None and out.strip().upper().startswith("KEEP"):
            break
        new = extract_code(out)
        if new is None:
            break
        if " ".join(new.split()) == " ".join(reply.split()):          # the model gave the same code back (it does not answer KEEP): another round would change nothing
            log(f"[write] correction {n + 1} is the same code as the last try: stopped")
            break
        reply = new
    if best is None:
        end_record(rec, "not installed")
        raise ValueError(problem)
    end_record(rec, "accepted")
    return best
