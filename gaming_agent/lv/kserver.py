"""Kaggle (Linux, RTX PRO 6000) setup shared by the experiment and the submission notebook.

install_kit(): Playwright + Chromium from the competition kit (recipe of the host's starter notebooks).
start_server(): llama.cpp `llama-server` with Inkling-2-Mini, from the public inputs used by lightningv08's
notebook (dataset lightningv08/generalist-gaming-agent-artifacts + model paulter/inkling-2-mini-mirror).
start_flashnext(): Qwen3.8-Flash-Next on SGLang (port 8001, from flashnext_server.py); start_server(model="flashnext") calls it.
Both notebooks attach those inputs; nothing here runs locally on Windows.
"""
import os, re, shutil, site, subprocess, sys, time, urllib.request, zipfile
from pathlib import Path

ROOT = Path("/kaggle/input")
PORT = 8891
SERVER_DIR = Path("/tmp/gga-inkling")
RELEASE = "app-b12649-mix-c7059d6-linux-x64-cuda13-newer"
# model key -> (weights file, vision projector file, extra llama-server flags). Files come from Kaggle inputs (any dataset / model).
MODELS = {
    "inkling": ("Inkling-2-Mini-UD-Q4_K_XL.gguf", "mmproj-F16.gguf",
                ["--reasoning-budget", "0", "--chat-template-kwargs", '{"reasoning_effort":"none"}']),
    "qwen35": ("Qwen3.5-9B-UD-Q4_K_XL.gguf", "mmproj-F16.gguf",
               ["--reasoning-budget", "0", "--chat-template-kwargs", '{"enable_thinking":false}']),
    "uitars": ("UI-TARS-1.5-7B.Q4_K_M.gguf", "UI-TARS-1.5-7B.mmproj-f16.gguf", []),
    "qwen38_27b": ("Qwen3.8-27B-Q5_K_M.gguf", "mmproj-F16.gguf", []),     # planner (thinking on), model professorice/qwen3-8-27b-gguf
    "lumine2": ("Lumine2-EN.Q4_K_M.gguf", "Lumine2-EN.mmproj-f16.gguf", ["--reasoning-budget", "0", "--chat-template-kwargs", '{"enable_thinking":false}']),   # Lumine2-EN (Qwen3.5-9B game fine-tune), mradermacher GGUF; dataset ptran1203/lumine2-en-gguf
    "gamescaling": ("GameScaling-9B-S3.Q4_K_M.gguf", "GameScaling-9B-S3.mmproj-f16.gguf", ["--reasoning-budget", "0", "--chat-template-kwargs", '{"enable_thinking":false}']),   # GameScaling-9B-S3 (Qwen3.5-9B game fine-tune), mradermacher GGUF; dataset ptran1203/gamescaling-9b-s3-gguf
    "qwen3vl30b": ("Qwen3VL-30B-A3B-Instruct-Q4_K_M.gguf", "mmproj-Qwen3VL-30B-A3B-Instruct-Q8_0.gguf", []),   # MoE, ~3B active; Instruct has no thinking. Dataset iyppmx/qwen3-vl-30b-a3b-instruct-gguf (18.6 GB + 0.7 GB)
    "qwen4": ("Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf", "mmproj-F16.gguf", ["--reasoning-budget", "0", "--chat-template-kwargs", '{"enable_thinking":false}']),   # Qwen4-35B-A3B (MoE, 3B active, qwen4exp): both shards (the second is the engram) and the projector in ONE folder; dataset ptran1203/qwen4-35b-a3b-gguf
}
# models the shared build (RELEASE, llama.cpp 2026-11-23) cannot load: model key -> folder name of a newer llama.cpp build (real files, no symlinks) in a Kaggle input, dataset ptran1203/llama-cpp-b13077-cuda128
BINARIES = {"qwen4": "llama-b13077-cuda128"}
# weights that may be downloaded in the notebook when no input holds them (the notebook needs Internet on; an experiment only, a submission attaches the dataset): model key -> (HF repo, files in the repo)
HUB = {"qwen4": ("unsloth/Qwen4-35B-A3B-GGUF", ["UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf", "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf", "mmproj-F16.gguf"])}
PLANNER_PORT = 8892
PROC, CURRENT = None, None
CURRENT_PAR = 1          # slots of the running main server (2 = actor and planner run at once)


def harness():
    for p in (ROOT / "competitions/generalist-gaming-agent", ROOT / "generalist-gaming-agent"):
        if (p / "gga/protocol.py").is_file():
            return p
    return next(ROOT.rglob("gga/protocol.py")).parents[1]


def install_kit():
    """Chromium (copied out: the input folder drops executable bits), its debs, Playwright wheel, Xvfb."""
    h = harness()
    kit = next(ROOT.rglob("kit/wheels")).parent
    chromium = subprocess.Popen(f"cp -r {kit}/browsers /tmp && chmod -R +x /tmp/browsers"
                                f" && dpkg -i {kit}/debs/*.deb > /dev/null 2>&1", shell=True)
    subprocess.run(f"pip install -q --no-index --find-links {kit}/wheels playwright", shell=True, check=True)
    subprocess.Popen(["Xvfb", ":99", "-screen", "0", "1920x1080x24"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if chromium.wait():
        raise RuntimeError("Installing Chromium failed")
    os.environ.update(GGA_ROOT=str(h), GGA_SEED="0", DISPLAY=":99", PLAYWRIGHT_BROWSERS_PATH="/tmp/browsers")
    if str(h) not in sys.path:
        sys.path.insert(0, str(h))
    return h


def _healthy(port=PORT):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
            return r.status == 200
    except OSError:
        return False


def stop_server():
    global PROC, CURRENT
    if PROC is not None and PROC.poll() is None:
        PROC.terminate()
        try:
            PROC.wait(30)
        except subprocess.TimeoutExpired:
            PROC.kill()
    subprocess.run(["pkill", "-f", f"llama-server.*--port {PORT}"], capture_output=True)   # also one started before this module was loaded (not the planner)
    PROC, CURRENT = None, None
    for _ in range(60):
        if not _healthy():
            return
        time.sleep(0.5)


def _download(model, wfile):
    """No input holds the weights: fetch them from the Hugging Face hub into /tmp (parallel curl, resumable), flat in one folder. Needs Internet on in the notebook settings."""
    if model not in HUB:
        raise FileNotFoundError(f"{wfile} is in no Kaggle input and model {model!r} has no hub download")
    repo, files = HUB[model]
    dest = Path("/tmp/gga-models") / model
    dest.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    jobs = [(f, subprocess.Popen(["curl", "-sS", "-L", "-C", "-", "--retry", "5", "-o", str(dest / Path(f).name), f"https://huggingface.co/{repo}/resolve/main/{f}"])) for f in files]
    for f, job in jobs:
        if job.wait():
            raise RuntimeError(f"download of {f} from {repo} failed (is Internet on in the notebook settings?)")
    print(f"downloaded {model} from {repo}: {sum(x.stat().st_size for x in dest.iterdir()) / 1e9:.1f} GB in {time.monotonic() - t0:.0f} s", flush=True)
    return dest / wfile


def start_planner(model="qwen38_27b", ctx=16384, timeout_s=900):
    """A second llama-server on PLANNER_PORT for the coach (lv/backend.py PlannerBackend). Returns its URL."""
    start_server(ctx=ctx, timeout_s=timeout_s, model=model, port=PLANNER_PORT)
    return f"http://127.0.0.1:{PLANNER_PORT}"


FLASH_PORT = 8001
FLASH_SCRIPT = next((p for p in (Path(__file__).resolve().parent.parent / "flashnext_server.py", Path(__file__).resolve().parent.parent / "kaggle_nb" / "flashnext_server.py") if p.is_file()),
                    Path(__file__).resolve().parent.parent / "flashnext_server.py")      # shipped next to lv/ in the code dataset


def _flash_healthy():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{FLASH_PORT}/health", timeout=3) as r:
            return r.status == 200
    except Exception:
        return False


PREREAD = {"qwen4"}     # models whose weight shards are read into the page cache before the server starts (see _preread)


def _preread(weights, threads=8):
    """Read every shard of a split GGUF once, front to back, into the OS page cache (the box has 175 GB of RAM). llama.cpp keeps the tensors that are not offloaded to the
    GPU (Qwen4's second shard, the n-gram embedding table) memory-mapped from the input disk and reads a row from it the first time a token needs it: about 1 s per NEW
    token on Kaggle's network-backed /kaggle/input (a 17-token prompt took 20 s), 5 ms per token once read. One sequential pass here costs a minute or two instead."""
    import threading
    pattern = re.sub(r"-\d{5}-of-(\d{5})", r"-*-of-\1", weights.name)
    shards = sorted(p for p in weights.parent.glob(pattern) if p.is_file())
    if not shards:
        return
    t0, total, lock = time.monotonic(), [0], threading.Lock()

    def read(path):
        with path.open("rb", buffering=0) as f:
            while True:
                n = len(f.read(64 << 20))
                if not n:
                    return
                with lock:
                    total[0] += n
    jobs = [threading.Thread(target=read, args=(p,), daemon=True) for p in shards]
    for j in jobs:
        j.start()
    for j in jobs:
        j.join()
    print(f"pre-read {len(shards)} shard(s) of {weights.name[:24]}...: {total[0] / 1e9:.1f} GB in {time.monotonic() - t0:.0f} s (page cache)", flush=True)


def start_flashnext(memfrac=None, timeout_min=25):
    """Qwen3.8-Flash-Next on SGLang (OpenAI-compatible, port FLASH_PORT): started in the background by running flashnext_server.py (needs its weights, drafter and
    wheelhouse among the notebook inputs), then wait until /health answers. Does nothing if it already answers. A llama-server on PORT is stopped first (SGLang takes the
    whole card unless memfrac, its GPU share, is smaller). Sets GGA_BACKEND so the agent in this process talks to it. Returns the URL."""
    url = f"http://127.0.0.1:{FLASH_PORT}"
    os.environ["GGA_BACKEND"] = "flashnext"
    if _flash_healthy():
        return url
    if _healthy():
        stop_server()
    if memfrac is not None:
        os.environ["GGA_FLASH_MEMFRAC"] = str(memfrac)
    exec(compile(FLASH_SCRIPT.read_text(encoding="utf-8"), "flashnext_server.py", "exec"), {"__name__": "flashnext_server"})
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_min * 60:
        if _flash_healthy():
            print(f"flash-next (SGLang) server ready on :{FLASH_PORT} after {time.monotonic() - t0:.0f} s", flush=True)
            return url
        if int(time.monotonic() - t0) % 60 < 3:
            print(f"waiting for flash-next ... {time.monotonic() - t0:.0f} s (log: /kaggle/working/serve.log)", flush=True)
        time.sleep(3)
    raise RuntimeError("flash-next server did not come up; see /kaggle/working/serve.log")


def start_server(ctx=8192, parallel=1, timeout_s=620, model="inkling", port=PORT):
    """Start (or switch to) the llama-server for `model` (a key of MODELS). A running server of another model is stopped first. model="flashnext" starts the SGLang server instead (start_flashnext).
    port != PORT: an extra server (the planner) that runs next to the main one; it is started once and never switched."""
    global PROC, CURRENT
    if model == "flashnext":                                            # SGLang, not a llama-server: its own start and wait
        start_flashnext()
        return None
    if port != PORT:
        if _healthy(port):
            return None
    elif _healthy():
        if CURRENT in (None, model) and not (CURRENT is None and model != "inkling") and CURRENT_PAR == parallel:
            return None
        stop_server()
    wfile, pfile, extra = MODELS[model]
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True).strip()
    print("GPU:", gpu, flush=True)
    weights = next(ROOT.rglob(wfile), None) or _download(model, wfile)
    projector = weights.with_name(pfile)
    if model in PREREAD:
        _preread(weights)
    assert projector.is_file(), projector
    if model in BINARIES:                                               # a newer llama.cpp build for this model (own folder; the shared build stays untouched)
        timeout_s = max(timeout_s, 1500)                                # and a big file (36 GB) to read from the input disk
        source = next(p for p in ROOT.rglob(BINARIES[model]) if p.is_dir())
        server_dir = Path("/tmp/gga-" + BINARIES[model])
    else:
        source = next(p for p in ROOT.rglob(RELEASE) if "generalist-gaming-agent-artifacts" in str(p))
        server_dir = SERVER_DIR
    server_dir.mkdir(exist_ok=True)
    for f in source.iterdir():
        if f.is_file() and not re.search(r"\.so\.\d+$", f.name) and not (server_dir / f.name).exists():   # skip soname stubs (links below); keep files a running server uses
            shutil.copyfile(f, server_dir / f.name)
            (server_dir / f.name).chmod(0o755)
    for f in list(server_dir.glob("*.so.*.*.*")):                       # libX.so.1.0.0 -> libX.so.1
        link = server_dir / re.sub(r"(\.so\.\d+)\.\d+\.\d+$", r"\1", f.name)
        if not link.exists():
            link.symlink_to(f.name)
    binary = server_dir / "llama-server"
    lib_dirs = [str(p) for s in site.getsitepackages() for p in Path(s).glob("nvidia/*/lib")]
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join([str(server_dir), *lib_dirs, "/usr/local/cuda/lib64", env.get("LD_LIBRARY_PATH", "")])

    def missing(show=False):
        gone = set()
        for target in (binary, server_dir / "libggml-cuda.so", server_dir / "libllama-server-impl.so"):
            r = subprocess.run(["ldd", str(target)], env=env, capture_output=True, text=True)
            if r.returncode and show:
                print("ldd", target.name, "rc", r.returncode, (r.stdout + r.stderr).strip()[:300], flush=True)
            gone |= {l.split()[0] for l in r.stdout.splitlines() if "=> not found" in l}
        return gone

    print("server dir:", sorted(p.name for p in server_dir.iterdir()), flush=True)
    print("source dir:", sorted(p.name for p in source.iterdir()), flush=True)
    missing(show=True)
    gone = missing()
    for wheel_prefix, lib_prefix in [("nvidia_cublas-13.1.1.3-", "libcublas"), ("nvidia_cuda_runtime-13.0.96-", "libcudart")]:
        if any(m.startswith(lib_prefix) for m in gone):
            with zipfile.ZipFile(next(ROOT.rglob(wheel_prefix + "*.whl"))) as z:
                for member in z.namelist():
                    name = Path(member).name
                    if name.startswith(lib_prefix) and ".so." in name:
                        with z.open(member) as src, (server_dir / name).open("wb") as dst:
                            shutil.copyfileobj(src, dst)
    assert not missing(), missing()
    flags = ["--model", str(weights), "--mmproj", str(projector), "--alias", "inkling", "--host", "127.0.0.1",
             "--port", str(port), "--gpu-layers", "all", "--ctx-size", str(ctx * parallel), "--parallel", str(parallel),
             "--flash-attn", "on", "--jinja", *extra, "--no-webui"]
    log_path = Path(f"/kaggle/working/{model}-server.log" if model != "inkling" else "/kaggle/working/inkling-server.log")
    with log_path.open("w") as log:
        proc = subprocess.Popen([str(binary), *flags], cwd=server_dir, env=env, stdout=log, stderr=subprocess.STDOUT)
    until = time.monotonic() + timeout_s
    while time.monotonic() < until:
        if proc.poll() is not None:
            raise RuntimeError(log_path.read_text(errors="replace")[-9000:])
        if _healthy(port):
            if port == PORT:
                PROC, CURRENT = proc, model
                globals()['CURRENT_PAR'] = parallel
            print(f"{model} vision server ready on :{port}", flush=True)
            from lv.backend import gpu_check, speed_check
            gpu_check(log_path.read_text(errors="replace"))               # the weights must be on the GPU, or stop now instead of crawling for the whole run
            if port == PORT:
                speed_check(log_path=log_path)                             # and it must answer, at a real speed (tokens/s printed in the log)
            return proc
        time.sleep(0.5)
    raise TimeoutError(log_path.read_text(errors="replace")[-9000:])
