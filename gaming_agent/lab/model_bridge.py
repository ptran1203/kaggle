"""A stand-in for llama-server so the REAL agent (agent_code.py, via play.py) runs on this PC with another model.

Everything the agent sends is kept exactly as it would go to Qwen4: the same /completion requests with the same
prompt_string (qwen4 chat format) and the same pictures. Differences, on purpose and the only ones:
  * every call (the general agent's actions, observation lines, the plan, the look step, find(), policy(), the review of the boxes)
    is answered by `claude -p --model haiku`, which reads the prompt as a file and the pictures as image files, so a reply takes
    about 10-20 s (Qwen4 takes 1-80 s depending on the call); a grammar, which the real server enforces, is appended to the prompt in words.
Every exchange is saved under <out>/NNN_<kind>/ (prompt.txt, img_k.jpg, reply.txt, meta.json) so the whole thing can be read later.

    python lab/run_agent_bridge.py --game asteroid_capitalist --minutes 5
"""
import base64
import json
import os
import re
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MARKER = "<__media__>"
WRAP = ("The file {prompt} is a chat transcript in ChatML format (<|im_start|>role ... <|im_end|>). The text {marker_note}"
        "Read the file{images_note}. The transcript ends in the middle of the assistant's message: the start of that message is already written. "
        "Write ONLY the continuation of that message, starting exactly where the file stops, following what the system and user parts ask for. "
        "Do not repeat what is already in the file (no ```python fence and no def line when the transcript already ends inside them): your first characters are the next characters after the last ones in the file. No preface, no explanation of your own. Do not read any other file and do not run anything.")


class Bridge:
    def __init__(self, out, model="haiku"):
        self.out, self.model, self.n, self.lock = Path(out), model, 0, threading.Lock()
        self.out.mkdir(parents=True, exist_ok=True)
        self.work = self.out / "_work"
        self.work.mkdir(exist_ok=True)

    def next_id(self):
        with self.lock:
            self.n += 1
            return self.n

    def answer(self, body):
        prompt = body.get("prompt")
        text, imgs = (prompt.get("prompt_string", ""), prompt.get("multimodal_data", [])) if isinstance(prompt, dict) else (str(prompt or ""), [])
        stops = [s for s in (body.get("stop") or []) if s]
        i = self.next_id()
        d = self.out / f"{i:03d}"
        d.mkdir(exist_ok=True)
        shown = text
        for k in range(len(imgs)):
            shown = shown.replace(MARKER, f"[image {k + 1}]", 1)
        if body.get("grammar"):                        # llama-server would force this grammar on the reply: say it in words
            shown += "\n[The reply must follow this grammar, nothing else:]\n" + body["grammar"]
        (d / "prompt.txt").write_text(shown, encoding="utf8")
        for k, b in enumerate(imgs, 1):
            (d / f"img_{k}.jpg").write_bytes(base64.b64decode(b))
        files = [str((d / f"img_{k}.jpg").resolve()) for k in range(1, len(imgs) + 1)]
        ask = WRAP.format(prompt=str((d / "prompt.txt").resolve()), marker_note="shows [image k] where the k-th picture stands. " if imgs else "has no pictures. ",
                          images_note=(" and the picture files " + ", ".join(files)) if files else "")
        t0 = time.time()
        cmd = ["claude", "-p", "--model", self.model, "--allowedTools", "Read", "--add-dir", str(d.resolve())]
        try:
            r = subprocess.run(cmd, input=ask, capture_output=True, text=True, encoding="utf8", cwd=str(self.work), timeout=600)
            reply = (r.stdout or "").lstrip("\r\n").rstrip()      # keep the first line's indentation: the reply continues a function body
            err = (r.stderr or "")[-300:] if r.returncode else ""
        except Exception as e:
            reply, err = "", repr(e)[:300]
        if re.search(r"def \w+\(scene\):\s*$", text.rstrip()) or text.rstrip().endswith("```python"):
            reply = re.sub(r"^\s*```(?:python)?\s*\n", "", reply)            # the prompt already ends inside the function: a model that writes the fence and the def line again is cut back to the body
            reply = re.sub(r"^\s*def \w+\(scene\):[ \t]*\n", "", reply)
        for s in stops:                                # what the server does with `stop`
            j = reply.find(s)
            if j >= 0:
                reply = reply[:j]
        n_pred = int(body.get("n_predict") or 0)
        cut = n_pred > 0 and len(reply) > 4 * n_pred
        if cut:
            reply = reply[:4 * n_pred]
        (d / "reply.txt").write_text(reply, encoding="utf8")
        (d / "meta.json").write_text(json.dumps({"secs": round(time.time() - t0, 1), "n_images": len(imgs), "n_predict": n_pred, "stop": stops, "cut": cut, "error": err}), encoding="utf8")
        return reply, "limit" if cut else "word"


def serve(out, port, model="haiku"):
    bridge = Bridge(out, model)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, obj, code=200):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path.startswith("/health"):
                return self._send({"status": "ok"})
            if self.path.startswith("/props"):
                return self._send({"media_marker": MARKER, "chat_template": "<|im_start|> Reasoning effort is set to"})
            self._send({}, 404)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if self.path.startswith("/completion"):
                reply, stop = bridge.answer(body)
                if body.get("stream"):
                    data = ("data: " + json.dumps({"content": reply, "stop": False}) + "\n\n" + "data: " + json.dumps({"content": "", "stop": True}) + "\n\n").encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                return self._send({"content": reply, "stop_type": stop, "stop": True})
            self._send({}, 404)

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, bridge
