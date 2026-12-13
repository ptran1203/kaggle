"""Model backend: llama.cpp `llama-server` running Inkling-2-Mini (Windows, local GPU).

Request code (action_prefix, grammar, /completion, /v1/chat/completions) follows lightningv08's notebook; the
server launch is new (that notebook launches a Linux binary from Kaggle inputs).

`MANAGER.start()` reuses a server that is already listening on PORT (start one once with
`python -m lv.backend` and every play.py run attaches to it), otherwise it launches one and stops it at exit.
Override files with GGA_GGUF / GGA_MMPROJ, the binary with GGA_LLAMA_SERVER.
"""
import atexit, base64, contextlib, io, json, os, re, socket, subprocess, sys, time, urllib.request
from pathlib import Path

from lv import see_forms as _see_forms
from lv import nav as _nav

HERE = Path(__file__).resolve().parent.parent
PORT = int(os.environ.get("GGA_LLAMA_PORT", "8891"))
ADDRESS = f"http://127.0.0.1:{PORT}"
SERVER_EXE = Path(os.environ.get("GGA_LLAMA_SERVER", HERE / "data" / "llama" / "bin" / "llama-server.exe"))
GGUF = Path(os.environ.get("GGA_GGUF", HERE / "data" / "models" / "Inkling-2-Mini-8GB-32K.gguf"))
MMPROJ = Path(os.environ.get("GGA_MMPROJ", HERE / "data" / "models" / "mmproj-Inkling-2-Mini-F16.gguf"))
NP = int(os.environ.get("GGA_NP", "1"))
CTX = int(os.environ.get("GGA_CTX", "8192")) * NP   # context per slot x slots

ACTION_GRAMMAR = r'''root ::= "continue" | command ("; " command){0,3}
command ::= ("click" | "rclick" | "dblclick") point | "clicks" point " " count | "hover" point duration? | "drag" point point | "tap " key (" " count)? | "hold " keys duration? | "hold " mousechord point duration? | "wait" duration | "type " printable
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


# "see" mode: the actor first states in one short line what it sees, then gives the commands (same command grammar)
SEE_TAIL = (
    'root ::= seen "\\n" "ACT: " program\n'
    "seen ::= [a-zA-Z0-9 ,.:'()/%+-]{1," + os.environ.get("GGA_SEE_CHARS", "260") + "}\n")
# GGA_SEE_FORM=<name>: the medium SEE line takes another shape (lv/see_forms.py); default "decide"; GGA_SEE_FORM= (empty) = the old plain line; low and high effort keep the plain SEE line
SEE_FORM = os.environ.get("GGA_SEE_FORM", "decide")
_see_forms.get(SEE_FORM)                                  # a typo in the name stops here, it does not run the plain form
# GGA_SLOW_FORM=<name>: slow and turn-based games use this form instead of GGA_SEE_FORM (effort "slow", chosen by actor._actor_effort); empty = off
SLOW_FORM = os.environ.get("GGA_SLOW_FORM", "")
if SLOW_FORM:
    _see_forms.get(SLOW_FORM)
SEE_GRAMMAR = ACTION_GRAMMAR.replace("root ::=", "program ::=", 1) + (_see_forms.get(SEE_FORM).tail if SEE_FORM else SEE_TAIL)
# actor effort levels: (characters allowed in the SEE line, extra tokens for it); med is the long-standing default
SEE_LEVELS = {"low": (140, 60), "med": (int(os.environ.get("GGA_SEE_CHARS", "260")), int(os.environ.get("GGA_SEE_TOKENS", str(_see_forms.get(SEE_FORM).tokens if SEE_FORM else 90)))), "high": (600, 240)}
if SLOW_FORM:
    SEE_LEVELS["slow"] = (SEE_LEVELS["med"][0], int(_see_forms.get(SLOW_FORM).tokens))   # the form carries its own token budget (GGA_SLOW_TOKENS)
BACK = os.environ.get("GGA_BACK", "0") == "1"                 # slow and turn-based games: the actor may answer "back N" to see the screenshot its N-th previous answer was given on (with that answer drawn on it)
CROP_OK = os.environ.get("GGA_ZOOM", "0") == "1" or not BACK   # "crop" is offered with GGA_ZOOM=1; GGA_BACK=1 alone offers only "back"
_FORM_NOW = [None]                                        # SLOW_FORM while the effort is "slow", else None (= SEE_FORM)
_SEE_EXTRA = [SEE_LEVELS["med"][1]]


def see_tail(chars):
    form = _see_forms.get(_FORM_NOW[0] or SEE_FORM)
    if form and chars == SEE_LEVELS["med"][0]:
        return form.tail
    return SEE_TAIL.replace("{1," + os.environ.get("GGA_SEE_CHARS", "260") + "}", "{1,%d}" % chars)


# GGA_WHY=1: no SEE line; every command is preceded by its reason and " => " ("the object from the top will hit me, so I step left => hold KEY 300"): the reason is written first, so it can steer the command
WHY = os.environ.get("GGA_WHY", "0") == "1"
WHY_CHARS = int(os.environ.get("GGA_WHY_CHARS", "140"))


def _why(grammar):
    """The program (root or program rule) is made of steps: a short reason, then " => ", then the command. The reason cannot hold ';' or '>' so the steps stay separable."""
    nl = chr(10)
    g = [l.replace("command", "step") if l.startswith(("root ::=", "program ::=")) else l for l in grammar.split(nl)]
    g = [l.replace(' ("; " step){0,3}', '') for l in g]            # ONE step per reply: a second one made the model write a command as its "reason" and run on to the token cap (local off_line run)
    g.append('step ::= reason " => " command')
    g.append("reason ::= [a-zA-Z0-9 ,.:'()/%+-]{1," + str(WHY_CHARS) + "}")
    return nl.join(g) + nl


def _build(keys, mouse, turn=False, see_chars=None, zoom=False):
    act, see = _build_plain(keys, mouse, turn, see_chars, zoom)
    if WHY:
        act = _why(act)
        see = act.replace("root ::=", "program ::=", 1) + 'root ::= program\n'      # no SEE line: the prompt already ends with "ACT: "
    return act, see


def _build_plain(keys, mouse, turn=False, see_chars=None, zoom=False):
    """Grammar limited to the keys (and the mouse, if used) this game uses; turn-based games: no hold / wait / continue, one command per reply.
    The full grammar when nothing is restricted."""
    marks = _nav.on()
    if not keys and mouse and not turn and not zoom and not marks and see_chars in (None, SEE_LEVELS["med"][0]) and not _FORM_NOW[0]:
        return ACTION_GRAMMAR, SEE_GRAMMAR
    alt = " | ".join('"%s"' % (("Digit" + k) if k.isdigit() else k) for k in keys) if keys else None
    nl = chr(10)
    g = ACTION_GRAMMAR.split(nl)
    for i, l in enumerate(g):
        if l.startswith("key ::=") and alt:
            g[i] = "key ::= " + alt
        if l.startswith("command ::="):
            if turn and mouse:
                g[i] = 'command ::= ("click" | "rclick") point | "clicks" point " " count | "hover" point duration? | "drag" point point | "tap " key | "type " printable'
            elif turn:
                g[i] = 'command ::= "tap " key'
            elif not mouse:
                g[i] = 'command ::= "tap " key (" " count)? | "hold " chord duration? | "wait" duration'
        if l.startswith("command ::=") and zoom:                  # GGA_ZOOM: "crop X Y W H" (top-left corner and size, 0-999 units) asks for a closer look; GGA_BACK: "back N" shows the screenshot of the answer N back
            if CROP_OK:
                g[i] += ' | "crop" point point'
            if BACK:
                g[i] += ' | "back " [1-4]'
        if l.startswith("command ::=") and marks and mouse:      # GGA_MARKS: "mark N" / "rmark N" click the numbered object, hmark hovers, cmark clicks N times, dmark drags between two
            g[i] += ' | ("mark" | "rmark") " " [0-9] [0-9]? | "hmark " [0-9] [0-9]? duration? | "cmark " [0-9] [0-9]? " " count | "dmark " [0-9] [0-9]? " " [0-9] [0-9]?'
        if l.startswith("button ::=") and not mouse:
            g[i] = "button ::= key"
        if l.startswith("root ::=") and turn:
            g[i] = "root ::= command"
    act = nl.join(g)
    see = act.replace("root ::=", "program ::=", 1) + see_tail(see_chars or SEE_LEVELS["med"][0])
    return act, see


_LEAD = ["ACT: " if WHY else (_see_forms.get(SEE_FORM).lead if SEE_FORM else "SEE: ")]
_GRAMMARS = _build(None, True)
_RESTRICT = [None]


def restrict(keys=None, mouse=True, turn=False, effort="med", zoom=False):
    """Limit the actor's commands to these keys for the current game (None = everything); mouse False = no mouse commands; turn = taps only."""
    global _GRAMMARS
    args = (tuple(keys) if keys else None, bool(mouse), bool(turn), effort, bool(zoom))
    if _RESTRICT[0] != args:
        _RESTRICT[0] = args
        _SEE_EXTRA[0] = SEE_LEVELS[effort][1]
        _FORM_NOW[0] = SLOW_FORM if effort == "slow" else None
        form = _see_forms.get(_FORM_NOW[0] or SEE_FORM)
        _LEAD[0] = "ACT: " if WHY else (form.lead if form and effort in ("med", "slow") else "SEE: ")
        _GRAMMARS = _build(keys, mouse, turn, SEE_LEVELS[effort][0], zoom)


# A model reply slower than GGA_MAX_REPLY_S seconds (plans and the analyst: 4x) stops the run: play.py sees ABORT, saves what it has and exits with code 3. 0 = off.
MAX_REPLY_S = float(os.environ.get("GGA_MAX_REPLY_S", "30"))
ABORT = []


class ModelTooSlow(RuntimeError):
    pass


def _slow(mode, seconds, timed_out=False):
    if mode == "judge":                                  # the background referee (lv/judge.py) may be slow or fail: its call is dropped, it never stops the run
        return
    limit = MAX_REPLY_S * (4 if mode in ("plan", "tune") else 1)
    if MAX_REPLY_S > 0 and (seconds > limit or timed_out):
        msg = (f"ModelTooSlow: a {mode} request got no reply in {seconds:.0f} s (the request timed out; limit {limit:.0f} s)" if timed_out
               else f"ModelTooSlow: a {mode} reply took {seconds:.1f} s (limit {limit:.0f} s, GGA_MAX_REPLY_S={MAX_REPLY_S:g})")
        ABORT.append(msg)
        print(msg, flush=True)
        raise ModelTooSlow(msg)


def gpu_check(log_text, min_used_mib=4000):
    """After the server is up: the weights must be on the GPU. Reads llama.cpp's 'offloaded N/M layers to GPU' line and the GPU memory in use; raises if either says CPU."""
    m = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", log_text or "")
    try:
        used = max(int(x) for x in subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True).split())
    except Exception:
        used = None
    print("GPU check:", f"offloaded {m[-1][0]}/{m[-1][1]} layers" if m else "no 'offloaded' line in the server log", "|", f"{used} MiB in use" if used is not None else "nvidia-smi unavailable", flush=True)
    if m and int(m[-1][0]) < int(m[-1][1]):
        raise RuntimeError(f"model not fully on the GPU: offloaded {m[-1][0]}/{m[-1][1]} layers")
    if used is not None and used < min_used_mib:
        raise RuntimeError(f"model not on the GPU: only {used} MiB of GPU memory in use after the server started")


def speed_check(min_tps=5.0, log_path=None):
    """After the server is up: two short text requests (the first warms it up, the second uses words the server has not seen), then the second one's own timings from the server. Prints decode and prompt tokens/s and raises
    below min_tps, so a model that sits in GPU memory but computes slowly (crawling for a whole run) stops here with the numbers. A server that does not answer a 48-token
    request within 2 minutes is dead for our purposes (loaded, listening, never replying): that raises too, with the tail of its log. Returns the decode tokens/s."""
    t0 = time.time()
    try:
        import random
        words = "lantern river copper meadow orbit canyon violin harbor ember glacier thistle mosaic quartz falcon saffron tundra marble beacon willow cobalt prairie lagoon anchor velvet summit ripple cedar pixel nectar garnet fjord ivory zephyr bramble cinder dune ember loom opal quill rust sable talon umber vortex wren yarrow".split()
        r = None
        for first in (True, False):                          # 1st: warm-up. 2nd: words never seen before: a server that is fast only on text it has already seen (weights read lazily from a slow disk) shows here
            prompt = "Count: 1, 2, 3, 4, 5," if first else "Write these words in capitals, one per line: " + " ".join(random.sample(words, 24))
            r = server_json("/completion", dict(prompt=prompt, n_predict=48, temperature=0, cache_prompt=False), timeout=120)
    except Exception as e:
        tail = ""
        with contextlib.suppress(Exception):
            tail = Path(log_path).read_text(errors="replace")[-2500:] if log_path else ""
        raise RuntimeError(f"server does not answer a 48-token request after {time.time() - t0:.0f} s ({repr(e)[:120]}): loaded but not serving. Log tail:\n{tail}")
    t = (r or {}).get("timings") or {}
    tps, pps = t.get("predicted_per_second"), t.get("prompt_per_second")
    print(f"speed check: decode {tps if tps is None else round(tps, 1)} tokens/s, prompt {pps if pps is None else round(pps)} tokens/s (a stop below {min_tps} tokens/s)", flush=True)
    if tps is not None and tps < min_tps:
        raise RuntimeError(f"server too slow: {tps:.1f} tokens/s decoding (a model that is loaded but not computing on the GPU?). See its server log and nvidia-smi.")
    return tps


def server_json(path, body=None, timeout=60):
    encoded = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(ADDRESS + path, data=encoded, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def server_stream(path, body, on_partial, timeout=300):
    """POST with stream=true; returns the whole text. on_partial(text so far) is called each time a line is finished."""
    req = urllib.request.Request(ADDRESS + path, data=json.dumps(dict(body, stream=True)).encode(), headers={"Content-Type": "application/json"})
    text = ""
    with urllib.request.urlopen(req, timeout=timeout) as response:
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            d = json.loads(payload)
            piece = d.get("content") or ""
            text += piece
            if "\n" in piece and on_partial is not None:
                try:
                    on_partial(text)
                except Exception as e:
                    print("on_partial error:", repr(e)[:200], flush=True)
            if d.get("stop"):
                break
    return text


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
    if "KAGGLE_IS_COMPETITION_RERUN" in os.environ:      # the submission rerun: nobody reads these logs (play.py writes them), so no JPEG encoding and no growth over 12 games
        return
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
PROMPT = os.environ.get("GGA_PROMPT", "inkling")   # "inkling" (native format), "chatml" (Qwen3.5, thinking off) or "qwen4" (Qwen4: effort line in the system turn, <think></think>)
NO_THINK_PASS = ("chatml", "qwen4")                # formats whose coach and actor have no separate thinking message
STOPS = ["<|end_message|>", "<|im_end|>"]


def detect_prompt_format(props):
    """Prompt format of the model the server runs, read from its chat template: ChatML (<|im_start|>, Qwen family) or Inkling's native tokens.
    An explicit GGA_PROMPT wins; so a Qwen model can no longer get Inkling tokens by a forgotten setting."""
    tpl = props.get("chat_template") or ""
    if "<|im_start|>" in tpl and "Reasoning effort is set to" in tpl:       # Qwen4's template (llama.cpp models/templates/Qwen4-35B-A3B.jinja)
        return "qwen4"
    return "chatml" if "<|im_start|>" in tpl and "<|message_system|>" not in tpl else "inkling"


def action_prefix(system, text, marker, frames, lead="ACT: ", effort="0", thought=None):
    # Render the system, images and user text in the checkpoint's native message format.
    if PROMPT == "chatml":      # the empty think block turns thinking off; the image marker stands where the image goes
        return ("<|im_start|>system\n" + system + "<|im_end|>\n<|im_start|>user\n" + text + marker * frames
                + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" + lead)
    if PROMPT == "qwen4":       # exactly what Qwen4-35B-A3B.jinja renders with reasoning effort off: a first system turn with the effort, our system prompt as a second one, then <think></think> and the answer
        return ("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>system\n" + system + "<|im_end|>\n<|im_start|>user\n" + text + marker * frames
                + "<|im_end|>\n<|im_start|>assistant\n<think></think>" + lead)
    end = "<|end_message|>"
    system_text = "<|message_system|><|content_text|>"
    head = (system_text + system + end + system_text + "Thinking effort level: " + effort + end
            + "<|message_user|><|content_text|>" + text + end                 # text first, image last: the server's prompt cache reuses everything before the first changed token
            + ("<|message_user|><|content_image|>" + marker + end) * frames)
    if thought is None:                                  # thinking off: the answer message comes right away
        return head + "<|message_model|><|content_text|>" + lead
    if thought == "":                                    # thinking on, step 1: the model writes its own thinking message
        return head + "<|message_model|><|content_thinking|>"
    return head + "<|message_model|><|content_thinking|>" + thought + end + "<|message_model|><|content_text|>" + lead   # step 2: answer after it


ACT_THINK = os.environ.get("GGA_ACT_THINK", "")          # Inkling actor thinking: effort level such as 0.2 / 0.7 / 0.9 ("" = off, effort 0)
ACT_THINK_TOKENS = int(os.environ.get("GGA_ACT_THINK_TOKENS", 300))
_THINK = [ACT_THINK]                                       # the actor thinking level in force; the tuner (lv/tuner.py) may change it for one game


def set_think(level):
    """Actor thinking level now: '' = off, else an Inkling effort such as 0.2 / 0.7."""
    _THINK[0] = level
COACH_THINK = os.environ.get("GGA_COACH_THINK", "5")   # Inkling coach thinking: effort such as 0.7, on by default ("" = off): it thinks freely first (capped), then writes the card
COACH_THINK_TOKENS = int(os.environ.get("GGA_COACH_THINK_TOKENS", 768))


def _b64(image):
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class VisualBackend:
    concurrent = os.environ.get("GGA_CONCURRENT", "1") == "1"   # server has 2 slots: the actor keeps playing while a plan is written (no explorer fill-in)
    timing = dict(PLAN_EVERY_S=float(os.environ.get("GGA_PLAN_EVERY", 30.0 if os.environ.get("GGA_COACH", "1") == "1" else 20.0)), PLAN_MIN_GAP_S=6.0, ACT_MAX_TOKENS=int(os.environ.get("GGA_ACT_TOKENS", 56)),
                  PLAN_MAX_TOKENS=int(os.environ.get("GGA_PLAN_TOKENS", 1024 if os.environ.get("GGA_COACH", "1") == "1" else 260)))  # LOCAL: env override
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
        try:
            gpu_check((HERE / "logs" / "llama-server.log").read_text(errors="replace"))
        except FileNotFoundError:
            pass
        props = server_json("/props")
        self.marker = props["media_marker"]
        global PROMPT
        if "GGA_PROMPT" not in os.environ:
            PROMPT = detect_prompt_format(props)
        print("llama-server ready", ADDRESS, "| prompt format:", PROMPT, flush=True)
        if os.environ.get("GGA_WARMUP", "1") == "1":
            self._warm()

    def _warm(self):
        """One throw-away request with a picture before the game: the first request after a start is far slower (kernels, vision tower, grammar); it must not be charged to the game's first move."""
        from PIL import Image
        for label, frames in (("text only", []), ("with a picture", [_b64(Image.new("RGB", (640, 400), (90, 90, 90)))]), ("with a second picture", [_b64(Image.new("RGB", (640, 400), (60, 120, 90)))])):
            t0 = time.time()
            try:
                prefix = action_prefix("You play a game.", "Say OK.", self.marker, len(frames), lead="SEE: ")
                server_json("/completion", dict(prompt=dict(prompt_string=prefix, multimodal_data=frames), grammar=_GRAMMARS[1], temperature=0, top_k=1, n_predict=8, cache_prompt=False), timeout=900)
                print(f"warm-up request {label}: {time.time() - t0:.1f} s", flush=True)
            except Exception as e:
                print(f"warm-up request {label} failed after {time.time() - t0:.1f} s: {e!r}"[:200], flush=True)
                break

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()

    def ready(self):
        return self.marker is not None and (self.proc is None or self.proc.poll() is None)

    def generate(self, system, images, text, prefill, max_new, mode, budget=None, on_partial=None):
        t0 = time.time()
        reply = ""
        try:
            reply = self._generate(system, images, text, prefill, max_new, mode, budget, on_partial)
            _slow(mode, time.time() - t0)
            return reply
        except (socket.timeout, TimeoutError):
            _slow(mode, time.time() - t0, timed_out=True)
            raise
        finally:
            TIMINGS[mode].append(time.time() - t0)       # seconds per model call, by mode (line / see / plan); written to timings.json by play.py
            thought = getattr(self, "last_thought", "") if (mode in ("line", "see") and _THINK[0]) or (mode == "plan" and COACH_THINK) else ""
            log_call(t0, mode, system, images, text, ("THINK: " + thought + chr(10) if thought else "") + reply)

    def _generate(self, system, images, text, prefill, max_new, mode, budget=None, on_partial=None):
        frames = []
        for image in images:
            buf = io.BytesIO()
            image.save(buf, format="JPEG", quality=90)
            frames.append(base64.b64encode(buf.getvalue()).decode("ascii"))
        effort, thought = "0", None
        if _THINK[0] and PROMPT not in NO_THINK_PASS and mode in ("line", "see"):      # two calls: think freely (capped), then answer with the grammar
            effort = _THINK[0]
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
            lead = _LEAD[0]                                    # "SEE: ", or "ACT: " for GGA_WHY and the why forms (the reason stands before the commands, no SEE line)
            prefix = action_prefix(system, text, self.marker, len(frames), lead=lead, effort=effort, thought=thought)
            result = server_json("/completion", dict(
                prompt=dict(prompt_string=prefix, multimodal_data=frames),
                grammar=_GRAMMARS[1], temperature=0, top_k=1, n_predict=int(max_new) + _SEE_EXTRA[0],
                cache_prompt=True, stop=STOPS))
            self.last_reply = lead + result["content"].strip()
            return self.last_reply
        # LOCAL: plans use the same native /completion route as actions (the chat route returned only
        # <|content_thinking|> tokens on stock llama.cpp), prefilled with "SCREEN: ", no grammar.
        effort, thought = "0", None
        if COACH_THINK and PROMPT not in NO_THINK_PASS and mode not in ("tune", "judge"):           # the coach thinks first (the tuner and the judge do not) (its own thinking message, capped), then writes the card after it
            effort, thought = COACH_THINK, ""
            think = server_json("/completion", dict(
                prompt=dict(prompt_string=action_prefix(system, text, self.marker, len(frames), effort=effort, thought=""), multimodal_data=frames),
                temperature=0, top_k=1, n_predict=COACH_THINK_TOKENS, cache_prompt=True, stop=["<|end_message|>"]))
            thought = think["content"].strip()
            self.last_thought = thought
        prefix = action_prefix(system, text, self.marker, len(frames), lead=(prefill.rstrip(":") + ": ") if prefill else "", effort=effort, thought=thought)
        body = dict(prompt=dict(prompt_string=prefix, multimodal_data=frames), temperature=0, top_k=1, n_predict=int(max_new), cache_prompt=True, stop=STOPS)
        lead = (prefill.rstrip(":") + ": ") if prefill else ""
        if on_partial is not None:                      # the coach's lines are used as they are finished, not when the whole reply is done
            reply = server_stream("/completion", body, (lambda t: on_partial(lead + t.lstrip()))).strip()
        else:
            reply = server_json("/completion", body)["content"].strip()
        if prefill:
            reply = lead + reply
        self.last_reply = reply
        return reply



class FlashNextBackend:
    """Qwen3.8-Flash-Next behind SGLang's OpenAI-compatible API (GGA_BACKEND=flashnext). Same generate() call as VisualBackend.

    Request shape adapted from the public QwenFN agent (nihilisticneuralnet, as used in kozykappa's "GGA LB[0.360]"): chat messages with
    data-URL images, greedy, thinking off for the actor; the planner ("plan") thinks because it runs in the
    background. No grammar: the reply is parsed by parse_program, which tolerates free text.
    """
    timing = dict(PLAN_EVERY_S=30.0 if os.environ.get("GGA_COACH", "1") == "1" else 15.0, PLAN_MIN_GAP_S=6.0, ACT_MAX_TOKENS=int(os.environ.get("GGA_ACT_TOKENS", 56)), PLAN_MAX_TOKENS=1024 if os.environ.get("GGA_COACH", "1") == "1" else 260)
    THINK = True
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

    def generate(self, system, images, text, prefill, max_new, mode, budget=None, on_partial=None):   # on_partial: not streamed on this backend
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
        content.append({"type": "text", "text": text})        # text first, images last (prompt cache)
        for im in images:
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=90)
            content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}})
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
    THINK_TOKENS = 1536

    def __init__(self):
        self.url = os.environ["GGA_PLANNER_URL"].rstrip("/")
        self.model = os.environ.get("GGA_PLANNER_MODEL", "planner")     # SGLang answers to its served name ("flashnext"), llama-server to anything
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
