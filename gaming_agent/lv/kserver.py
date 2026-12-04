"""Kaggle (Linux, RTX PRO 6000) setup shared by the experiment and the submission notebook.

install_kit(): Playwright + Chromium from the competition kit (recipe of the host's starter notebooks).
start_server(): llama.cpp `llama-server` with Inkling-2-Mini, from the public inputs used by lightningv08's
notebook (dataset lightningv08/generalist-gaming-agent-artifacts + model paulter/inkling-2-mini-mirror).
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
}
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


def start_planner(model="qwen38_27b", ctx=16384, timeout_s=900):
    """A second llama-server on PLANNER_PORT for the coach (lv/backend.py PlannerBackend). Returns its URL."""
    start_server(ctx=ctx, timeout_s=timeout_s, model=model, port=PLANNER_PORT)
    return f"http://127.0.0.1:{PLANNER_PORT}"


def start_server(ctx=8192, parallel=1, timeout_s=620, model="inkling", port=PORT):
    """Start (or switch to) the llama-server for `model` (a key of MODELS). A running server of another model is stopped first.
    port != PORT: an extra server (the planner) that runs next to the main one; it is started once and never switched."""
    global PROC, CURRENT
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
    weights = next(ROOT.rglob(wfile))
    projector = weights.with_name(pfile)
    assert projector.is_file(), projector
    source = next(p for p in ROOT.rglob(RELEASE) if "generalist-gaming-agent-artifacts" in str(p))
    SERVER_DIR.mkdir(exist_ok=True)
    for f in source.iterdir():
        if f.is_file() and not re.search(r"\.so\.\d+$", f.name) and not (SERVER_DIR / f.name).exists():   # skip soname stubs (links below); keep files a running server uses
            shutil.copyfile(f, SERVER_DIR / f.name)
            (SERVER_DIR / f.name).chmod(0o755)
    for f in list(SERVER_DIR.glob("*.so.*.*.*")):                       # libX.so.1.0.0 -> libX.so.1
        link = SERVER_DIR / re.sub(r"(\.so\.\d+)\.\d+\.\d+$", r"\1", f.name)
        if not link.exists():
            link.symlink_to(f.name)
    binary = SERVER_DIR / "llama-server"
    lib_dirs = [str(p) for s in site.getsitepackages() for p in Path(s).glob("nvidia/*/lib")]
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join([str(SERVER_DIR), *lib_dirs, "/usr/local/cuda/lib64", env.get("LD_LIBRARY_PATH", "")])

    def missing(show=False):
        gone = set()
        for target in (binary, SERVER_DIR / "libggml-cuda.so", SERVER_DIR / "libllama-server-impl.so"):
            r = subprocess.run(["ldd", str(target)], env=env, capture_output=True, text=True)
            if r.returncode and show:
                print("ldd", target.name, "rc", r.returncode, (r.stdout + r.stderr).strip()[:300], flush=True)
            gone |= {l.split()[0] for l in r.stdout.splitlines() if "=> not found" in l}
        return gone

    print("server dir:", sorted(p.name for p in SERVER_DIR.iterdir()), flush=True)
    print("source dir:", sorted(p.name for p in source.iterdir()), flush=True)
    missing(show=True)
    gone = missing()
    for wheel_prefix, lib_prefix in [("nvidia_cublas-13.1.1.3-", "libcublas"), ("nvidia_cuda_runtime-13.0.96-", "libcudart")]:
        if any(m.startswith(lib_prefix) for m in gone):
            with zipfile.ZipFile(next(ROOT.rglob(wheel_prefix + "*.whl"))) as z:
                for member in z.namelist():
                    name = Path(member).name
                    if name.startswith(lib_prefix) and ".so." in name:
                        with z.open(member) as src, (SERVER_DIR / name).open("wb") as dst:
                            shutil.copyfileobj(src, dst)
    assert not missing(), missing()
    flags = ["--model", str(weights), "--mmproj", str(projector), "--alias", "inkling", "--host", "127.0.0.1",
             "--port", str(port), "--gpu-layers", "all", "--ctx-size", str(ctx * parallel), "--parallel", str(parallel),
             "--flash-attn", "on", "--jinja", *extra, "--no-webui"]
    log_path = Path(f"/kaggle/working/{model}-server.log" if model != "inkling" else "/kaggle/working/inkling-server.log")
    with log_path.open("w") as log:
        proc = subprocess.Popen([str(binary), *flags], cwd=SERVER_DIR, env=env, stdout=log, stderr=subprocess.STDOUT)
    until = time.monotonic() + timeout_s
    while time.monotonic() < until:
        if proc.poll() is not None:
            raise RuntimeError(log_path.read_text(errors="replace")[-9000:])
        if _healthy(port):
            if port == PORT:
                PROC, CURRENT = proc, model
                globals()['CURRENT_PAR'] = parallel
            print(f"{model} vision server ready on :{port}", flush=True)
            return proc
        time.sleep(0.5)
    raise TimeoutError(log_path.read_text(errors="replace")[-9000:])
