"""Model backend: llama.cpp `llama-server` running Inkling-2-Mini (Windows, local GPU).

Request code (action_prefix, grammar, /completion, /v1/chat/completions) follows lightningv08's notebook; the
server launch is new (that notebook launches a Linux binary from Kaggle inputs).

`MANAGER.start()` reuses a server that is already listening on PORT (start one once with
`python -m lv.backend` and every play.py run attaches to it), otherwise it launches one and stops it at exit.
Override files with GGA_GGUF / GGA_MMPROJ, the binary with GGA_LLAMA_SERVER.
"""
import atexit, base64, io, json, os, subprocess, sys, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
PORT = int(os.environ.get("GGA_LLAMA_PORT", "8891"))
ADDRESS = f"http://127.0.0.1:{PORT}"
SERVER_EXE = Path(os.environ.get("GGA_LLAMA_SERVER", HERE / "data" / "llama" / "bin" / "llama-server.exe"))
GGUF = Path(os.environ.get("GGA_GGUF", HERE / "data" / "models" / "Inkling-2-Mini-8GB-32K.gguf"))
MMPROJ = Path(os.environ.get("GGA_MMPROJ", HERE / "data" / "models" / "mmproj-Inkling-2-Mini-F16.gguf"))
NP = int(os.environ.get("GGA_NP", "1"))
CTX = int(os.environ.get("GGA_CTX", "8192")) * NP   # context per slot x slots

_MARKS = os.environ.get('GGA_MARKS', '0') == '1'   # LOCAL: allow the `mark N` command
ACTION_GRAMMAR = r'''root ::= "continue" | command ("; " command){0,3}
command ::= ("click" | "rclick" | "dblclick") point | "clicks" point " " count | "move" point duration? | "drag" point point | "tap " key (" " count)? | "hold " keys duration? | "hold " mousechord point duration? | "wait" duration | "type " printable
point ::= " " coord " " coord
coord ::= [0-9]{1,3}
duration ::= " " [0-9]{1,4}
count ::= [1-9] [0-9]?
chord ::= button ("+" button){0,3}
keys ::= key ("+" key){0,3}
mousechord ::= (key "+"){0,3} ("Mouse" | "RightMouse") ("+" key){0,2}
button ::= key | "Mouse" | "RightMouse"
key ::= "ArrowLeft" | "ArrowRight" | "ArrowUp" | "ArrowDown" | "Space" | "Enter" | "Escape" | "Shift" | "Tab" | "Backspace" | "Control" | "Alt" | "Digit" [0-9] | [a-zA-Z]
printable ::= [a-zA-Z0-9!?.,_+-] [a-zA-Z0-9 !?.,_+-]{0,29}
'''
if os.environ.get('GGA_ONE', '0') == '1':      # one command per reply (the frame lab showed chained commands wiggle and do worse than idle)
    ACTION_GRAMMAR = ACTION_GRAMMAR.replace('command ("; " command){0,3}', 'command')
if _MARKS:
    ACTION_GRAMMAR =ACTION_GRAMMAR.replace('| "type " printable', '| "type " printable | "mark " [1-9]')


# "see" mode: the actor first states in one short line what it sees, then gives the commands (same command grammar)
SEE_TAIL = (
    'root ::= seen "\\n" "ACT: " program\n'
    "seen ::= [a-zA-Z0-9 ,.:'()/%+-]{1,260}\n")
SEE_GRAMMAR = ACTION_GRAMMAR.replace("root ::=", "program ::=", 1) + SEE_TAIL


def _build(keys, mouse):
    """Grammar limited to the keys (and the mouse, if used) this game uses; the full grammar when keys is None."""
    if not keys:
        return ACTION_GRAMMAR, SEE_GRAMMAR
    alt = " | ".join('"%s"' % (("Digit" + k) if k.isdigit() else k) for k in keys)
    nl = chr(10)
    g = ACTION_GRAMMAR.split(nl)
    for i, l in enumerate(g):
        if l.startswith("key ::="):
            g[i] = "key ::= " + alt
        if l.startswith("command ::=") and not mouse:
            g[i] = 'command ::= "tap " key (" " count)? | "hold " chord duration? | "wait" duration'
        if l.startswith("button ::=") and not mouse:
            g[i] = "button ::= key"
    act = nl.join(g)
    see = act.replace("root ::=", "program ::=", 1) + SEE_TAIL
    return act, see


_GRAMMARS = (ACTION_GRAMMAR, SEE_GRAMMAR)


def restrict(keys=None, mouse=True):
    """Limit the actor's commands to these keys for the current game (None = everything)."""
    global _GRAMMARS
    _GRAMMARS = _build(keys, mouse)


def server_json(path, body=None, timeout=60):
    encoded = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(ADDRESS + path, data=encoded, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def healthy():
    try:
        with urllib.request.urlopen(ADDRESS + "/health", timeout=2) as r:
            return r.status == 200
    except OSError:
        return False


def server_args():
    return [str(SERVER_EXE), "--model", str(GGUF), "--mmproj", str(MMPROJ), "--alias", "inkling",
            "--host", "127.0.0.1", "--port", str(PORT), "-ngl", "99", "-c", str(CTX), "-np", str(NP),
            "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-ub", "512", "-b", "2048", "--cache-ram", "0",
            "--jinja", "--reasoning-budget", "0",
            "--chat-template-kwargs", '{"reasoning_effort":"none"}', "--no-webui"]


import collections
TIMINGS = collections.defaultdict(list)             # model-call durations (s) per kind of call
CALLS, SYSTEMS, CALL_IMGS = [], {}, {}                            # every model call: when, mode, full user text, reply (play.py writes calls.json); system prompts stored once by id


def log_call(t0, mode, system, images, text, reply, who="actor"):
    sid = str(abs(hash(system)) % 10**8)
    SYSTEMS.setdefault(sid, system)
    files = []
    for k, im in enumerate(images):                      # the exact images the model got (grid included), JPEG q60, zipped by play.py as callimgs.zip
        if hasattr(im, "save"):
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=60)
            CALL_IMGS[f"{len(CALLS):05d}_{k}.jpg"] = buf.getvalue()
            files.append(f"{len(CALLS):05d}_{k}.jpg")
    CALLS.append(dict(t0=t0, t1=time.time(), mode=mode, who=who, system=sid, images=len(images), files=files, text=text, reply=reply))
PROMPT = os.environ.get("GGA_PROMPT", "inkling")   # "inkling" (native format) or "chatml" (Qwen3.5, thinking off)
STOPS = ["<|end_message|>", "<|im_end|>"]


def action_prefix(system, text, marker, frames, lead="ACT: ", effort="0", thought=None):
    # Render the system, images and user text in the checkpoint's native message format.
    if PROMPT == "chatml":      # the empty think block turns thinking off; the image marker stands where the image goes
        return ("<|im_start|>system\n" + system + "<|im_end|>\n<|im_start|>user\n" + marker * frames + text
                + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" + lead)
    end = "<|end_message|>"
    system_text = "<|message_system|><|content_text|>"
    head = (system_text + system + end + system_text + "Thinking effort level: " + effort + end
            + ("<|message_user|><|content_image|>" + marker + end) * frames
            + "<|message_user|><|content_text|>" + text + end)
    if thought is None:                                  # thinking off: the answer message comes right away
        return head + "<|message_model|><|content_text|>" + lead
    if thought == "":                                    # thinking on, step 1: the model writes its own thinking message
        return head + "<|message_model|><|content_thinking|>"
    return head + "<|message_model|><|content_thinking|>" + thought + end + "<|message_model|><|content_text|>" + lead   # step 2: answer after it


ACT_THINK = os.environ.get("GGA_ACT_THINK", "")          # Inkling actor thinking: effort level such as 0.2 / 0.7 / 0.9 ("" = off, effort 0)
ACT_THINK_TOKENS = int(os.environ.get("GGA_ACT_THINK_TOKENS", 300))


class VisualBackend:
    concurrent = os.environ.get("GGA_CONCURRENT", "0") == "1"   # server has 2 slots: the actor keeps playing while a plan is written (no explorer fill-in)
    timing = dict(PLAN_EVERY_S=30.0 if os.environ.get("GGA_COACH") == "1" else 20.0, PLAN_MIN_GAP_S=6.0, ACT_MAX_TOKENS=56,
                  PLAN_MAX_TOKENS=int(os.environ.get("GGA_PLAN_TOKENS", 1024 if os.environ.get("GGA_COACH") == "1" else 260)))  # LOCAL: env override
    last_reply = ""

    def __init__(self):
        self.proc = None
        self.marker = None

    def start(self, timeout_s=600):
        if not healthy():
            for f in (SERVER_EXE, GGUF, MMPROJ):
                if not Path(f).is_file():
                    raise FileNotFoundError(f)
            (HERE / "logs").mkdir(exist_ok=True)
            log = open(HERE / "logs" / "llama-server.log", "w")
            self.proc = subprocess.Popen(server_args(), cwd=str(SERVER_EXE.parent), stdout=log,
                                         stderr=subprocess.STDOUT)
            atexit.register(self.stop)
            until = time.monotonic() + timeout_s
            while not healthy():
                if self.proc.poll() is not None:
                    raise RuntimeError("llama-server exited:\n" + (HERE / "logs" / "llama-server.log").read_text(errors="replace")[-3000:])
                if time.monotonic() > until:
                    raise TimeoutError("llama-server not ready")
                time.sleep(0.5)
        self.marker = server_json("/props")["media_marker"]
        print("llama-server ready", ADDRESS, flush=True)

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()

    def ready(self):
        return self.marker is not None and (self.proc is None or self.proc.poll() is None)

    def generate(self, system, images, text, prefill, max_new, mode, budget=None):
        t0 = time.time()
        reply = ""
        try:
            reply = self._generate(system, images, text, prefill, max_new, mode, budget)
            return reply
        finally:
            TIMINGS[mode].append(time.time() - t0)       # seconds per model call, by mode (line / see / plan); written to timings.json by play.py
            thought = getattr(self, "last_thought", "") if mode in ("line", "see") and ACT_THINK else ""
            log_call(t0, mode, system, images, text, ("THINK: " + thought + chr(10) if thought else "") + reply)

    def _generate(self, system, images, text, prefill, max_new, mode, budget=None):
        frames = []
        for image in images:
            buf = io.BytesIO()
            image.save(buf, format="JPEG", quality=90)
            frames.append(base64.b64encode(buf.getvalue()).decode("ascii"))
        effort, thought = "0", None
        if ACT_THINK and PROMPT != "chatml" and mode in ("line", "see"):      # two calls: think freely (capped), then answer with the grammar
            effort = ACT_THINK
            think = server_json("/completion", dict(
                prompt=dict(prompt_string=action_prefix(system, text, self.marker, len(frames), effort=effort, thought=""), multimodal_data=frames),
                temperature=0, top_k=1, n_predict=ACT_THINK_TOKENS, cache_prompt=True, stop=["<|end_message|>"]))
            thought = think["content"].strip()
            self.last_thought = thought
        if mode == "line":
            prefix = action_prefix(system, text, self.marker, len(frames), effort=effort, thought=thought)
            result = server_json("/completion", dict(
                prompt=dict(prompt_string=prefix, multimodal_data=frames),
                grammar=_GRAMMARS[0], temperature=0, top_k=1, n_predict=int(max_new),
                cache_prompt=True, stop=["\n"] + STOPS))
            self.last_reply = result["content"].strip()
            return self.last_reply
        if mode == "see":
            prefix = action_prefix(system, text, self.marker, len(frames), lead="SEE: ", effort=effort, thought=thought)
            result = server_json("/completion", dict(
                prompt=dict(prompt_string=prefix, multimodal_data=frames),
                grammar=_GRAMMARS[1], temperature=0, top_k=1, n_predict=int(max_new) + 90,
                cache_prompt=True, stop=STOPS))
            self.last_reply = "SEE: " + result["content"].strip()
            return self.last_reply
        # LOCAL: plans use the same native /completion route as actions (the chat route returned only
        # <|content_thinking|> tokens on stock llama.cpp), prefilled with "SCREEN: ", no grammar.
        prefix = action_prefix(system, text, self.marker, len(frames), lead=(prefill.rstrip(":") + ": ") if prefill else "")
        result = server_json("/completion", dict(
            prompt=dict(prompt_string=prefix, multimodal_data=frames),
            temperature=0, top_k=1, n_predict=int(max_new), cache_prompt=True, stop=STOPS))
        reply = result["content"].strip()
        if prefill:
            reply = prefill.rstrip(":") + ": " + reply
        self.last_reply = reply
        return reply



class FlashNextBackend:
    """Qwen3.8-Flash-Next behind SGLang's OpenAI-compatible API (GGA_BACKEND=flashnext). Same generate() call as VisualBackend.

    Request shape adapted from the public QwenFN agent (nihilisticneuralnet, as used in kozykappa's "GGA LB[0.360]"): chat messages with
    data-URL images, greedy, thinking off for the actor; the planner ("plan") thinks (GGA_THINK=1, default) because it runs in the
    background. No grammar: the reply is parsed by parse_program, which tolerates free text.
    """
    timing = dict(PLAN_EVERY_S=30.0 if os.environ.get("GGA_COACH") == "1" else 15.0, PLAN_MIN_GAP_S=6.0, ACT_MAX_TOKENS=56, PLAN_MAX_TOKENS=1024 if os.environ.get("GGA_COACH") == "1" else 260)
    THINK = os.environ.get("GGA_THINK", "1") == "1"
    concurrent = True                                  # SGLang batches the planner and the actor calls
    THINK_TOKENS = 1500
    last_reply = ""

    def __init__(self):
        self.url = os.environ.get("GGA_FLASH_URL", "http://127.0.0.1:8001").rstrip("/")
        self.model = os.environ.get("GGA_FLASH_MODEL", "flashnext")
        self.marker, self._ok_at = "flash", 0.0

    def _healthy(self, timeout=2.0):
        try:
            with urllib.request.urlopen(self.url + "/health", timeout=timeout) as r:
                return r.status == 200
        except Exception:
            return False

    def start(self, timeout_s=1200):
        until = time.monotonic() + timeout_s
        while not self._healthy():
            if time.monotonic() > until:
                raise TimeoutError("Flash-Next server not ready")
            time.sleep(3)
        print("flash-next server ready", self.url, flush=True)

    def stop(self):
        pass

    def ready(self):
        if time.monotonic() - self._ok_at < 5.0:
            return True
        if self._healthy(1.5):
            self._ok_at = time.monotonic()
            return True
        return False

    def generate(self, system, images, text, prefill, max_new, mode, budget=None):
        t0 = time.time()
        reply = ""
        try:
            reply = self._generate(system, images, text, prefill, max_new, mode)
            return reply
        finally:
            TIMINGS[mode].append(time.time() - t0)
            log_call(t0, mode, system, images, text, reply, who=self.marker)

    def _generate(self, system, images, text, prefill, max_new, mode):
        import re
        content = []
        for im in images:
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=90)
            content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}})
        content.append({"type": "text", "text": text})
        think = self.THINK and mode == "plan"
        extra = 90 if mode == "see" else 0                 # the SEE line comes before the commands
        body = {"model": self.model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
                "temperature": 0.0, "top_p": 1.0, "top_k": 1, "max_tokens": int(max_new) + extra + (self.THINK_TOKENS if think else 0),
                "chat_template_kwargs": {"enable_thinking": think}, "skip_special_tokens": True}
        if mode == "line":
            body["stop"] = [chr(10)]
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=15 if mode in ("line", "see") else 180) as r:
            msg = json.loads(r.read())["choices"][0]["message"]
        out = (msg.get("content") or ("" if think else msg.get("reasoning_content")) or "").strip()
        out = re.sub(r"(?s)<think>.*?</think>", "", out).strip()
        if mode == "see" and not out.upper().startswith("SEE"):
            out = "SEE: " + out
        if prefill and not out.lstrip().upper().startswith(prefill.rstrip(":").upper()):
            out = prefill + " " + out
        self.last_reply = out
        return out


class PlannerBackend(FlashNextBackend):
    """A second llama-server (GGA_PLANNER_URL, e.g. Qwen3.8-27B on :8892) that only writes the coach's plans, with thinking on.
    The actor stays on MANAGER; both servers run at once, so the actor keeps playing while the planner thinks."""
    THINK = True
    THINK_TOKENS = int(os.environ.get("GGA_PLANNER_THINK", 1536))

    def __init__(self):
        self.url = os.environ["GGA_PLANNER_URL"].rstrip("/")
        self.model = "planner"
        self.marker, self._ok_at = "planner", 0.0


MANAGER = FlashNextBackend() if os.environ.get("GGA_BACKEND") == "flashnext" else VisualBackend()
PLANNER = PlannerBackend() if os.environ.get("GGA_PLANNER_URL") else None

if __name__ == "__main__":      # python -m lv.backend : keep a server running for repeated play.py runs
    MANAGER.start()
    try:
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        pass
