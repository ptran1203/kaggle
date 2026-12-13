"""Build the two Kaggle notebooks and the code dataset they load. Run from gaming_agent/:

    python kaggle_nb/make.py build         # stage build/ (code dataset + the notebook), nothing is uploaded
    python kaggle_nb/make.py upload-code   # new version of the code dataset (creates it the first time)
    python kaggle_nb/make.py push exp      # push + RUN the notebook (spends GPU quota; resets the accelerator, so the user publishes it instead)

Code lives in the dataset USER/gga-agent-code; the notebooks only attach it, so editing the agent never means
editing a notebook. ONE notebook does both jobs: Save & Run All plays exp_config.json's games; in the competition rerun
(env KAGGLE_IS_COMPETITION_RERUN) it serves the agent named by exp_config 'submit_agent' instead. Settings: kaggle_nb/exp_config.json.
"""
import json, shutil, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BUILD = HERE / "build"
USER = "ptran1203"
CODE_SLUG = "gga-agent-code"
CODE_FILES = ["agent_lv.py", "agent_v2.py", "agent_code.py", "agent_uitars.py", "play.py", "scorer.py", "rescore.py", "viewer.html"]
SOURCES = {
    "competition_sources": ["generalist-gaming-agent"],
    "dataset_sources": [f"{USER}/{CODE_SLUG}", "lightningv08/generalist-gaming-agent-artifacts", "jsday96/vllm-0-32-0", "dfranzen/pennyroyal-v253",
                       f"{USER}/llama-cpp-b13077-cuda128", f"{USER}/qwen4-35b-a3b-gguf",
                       "ozertuu/gga-sglang-jit-cache",
                       f"{USER}/gga-game-pool"],        # open-source test games (kaggle_nb/make_pool.py); optional: the notebook runs without it        # prebuilt SGLang bundle + SM120 JIT cache for a faster Flash-Next start (kaggle_nb/flashnext_server.py)
    "model_sources": ["paulter/inkling-2-mini-mirror/Gguf/ud-q4-k-xl/1",
                      "dfranzen/intel-qwen3.8-flash-next-w4a16-autoround/Transformers/default/1",
                      "dfranzen/albucino-qwen3-8-flash-next-drafter/Transformers/default/1",
                      "professorice/qwen3-8-27b-gguf/Gguf/q5-k-m/1"],
}


def sh(cmd, **kw):
    print("$", " ".join(map(str, cmd)))
    return subprocess.run(cmd, check=True, **kw)


def version_tag():
    try:
        rev = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--", "."], cwd=ROOT, text=True).strip()
        return rev + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


def nb(cells):
    def cell(src):
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                "source": src.strip("\n").splitlines(keepends=True)}
    return {"cells": [cell(c) for c in cells], "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}}


SETUP = '''
import sys, subprocess
from pathlib import Path
code = next(Path('/kaggle/input').rglob('agent_lv.py')).parent        # the code dataset
sys.path.insert(0, str(code))
print('code version:', (code / 'VERSION').read_text().strip())
subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'])
'''

EXPERIMENT = [SETUP, '''
import os
from lv import kserver
if 'KAGGLE_IS_COMPETITION_RERUN' in os.environ:                         # submission rerun: the gateway runs the games, no browser here
    os.environ['GGA_PROFILE'] = 'kaggle'
    harness = kserver.harness()
    sys.path.insert(0, str(harness))
else:                                                                   # interactive / Save & Run All: we play the public games ourselves
    harness = kserver.install_kit()
# no model is started here: exp_run starts the one each config names ("_model", default inkling); starting Inkling first only cost minutes before switching
''', '''
import exp_run                      # from the code dataset: submission rerun -> serves the agent; otherwise plays exp_config.json and reports
exp_run.main(
    code,
    minutes=5,
    show=False,
    frames=False,
    configs={"general": {}},        # Inkling-2-Mini (llama.cpp). Flash-Next is opt-in: see flashnext_server.py and the "flash_coach" config in make.py history (d9d9be1+)
)
''']


def meta(slug, title, code_file):
    return dict(id=f"{USER}/{slug}", title=title, code_file=code_file, language="python", kernel_type="notebook",
                is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=False, keywords=["gpu"],
                kernel_sources=[], **SOURCES)


def build():
    shutil.rmtree(BUILD, ignore_errors=True)
    code = BUILD / "code"
    (code / "lv").mkdir(parents=True)
    for f in CODE_FILES:
        shutil.copy(ROOT / f, code / f)
    for f in (ROOT / "lv").glob("*.py"):
        shutil.copy(f, code / "lv" / f.name)
    shutil.copytree(ROOT / "strategies", code / "strategies")                                       # playbooks per kind of game (lv/playbooks.py, GGA_PLAYBOOK=1)
    shutil.copytree(ROOT / "replay", code / "replay", ignore=shutil.ignore_patterns("__pycache__"))     # prompt replay experiment + its bundle of logged cases
    (code / "dataset-metadata.json").write_text(json.dumps(
        {"title": CODE_SLUG, "id": f"{USER}/{CODE_SLUG}", "licenses": [{"name": "CC0-1.0"}]}, indent=1))
    shutil.copy(HERE / "exp_run.py", code / "exp_run.py")
    shutil.copy(HERE / "flashnext_server.py", code / "flashnext_server.py")
    shutil.copy(HERE / "exp_config.json", code / "exp_config.json")
    import hashlib, time                                         # content hash: every upload with different code gets a different tag
    h = hashlib.sha1(b"".join(f.read_bytes() for f in sorted([*code.rglob("*.py"), *code.rglob("*.md")]))).hexdigest()[:7]
    (code / "VERSION").write_text(f"{version_tag()} code {h} built {time.strftime('%Y-%m-%d %H:%M')}\n")
    d = BUILD / "exp"
    d.mkdir()
    slug = "gga-experiment-public-games"
    (d / f"{slug}.ipynb").write_text(json.dumps(nb(EXPERIMENT), indent=1))
    (d / "kernel-metadata.json").write_text(json.dumps(meta(slug, "GGA experiment public games", f"{slug}.ipynb"), indent=1))
    print("built", BUILD, "| code version", version_tag())


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    if cmd == "build":
        build()
    elif cmd == "upload-code":
        build()
        code = BUILD / "code"
        exists = subprocess.run(["kaggle", "datasets", "status", f"{USER}/{CODE_SLUG}"], capture_output=True, text=True)
        if exists.returncode == 0 and "ready" in exists.stdout.lower():
            sh(["kaggle", "datasets", "version", "-p", str(code), "-m", f"code {version_tag()}", "--dir-mode", "zip"])
        else:
            sh(["kaggle", "datasets", "create", "-p", str(code), "--dir-mode", "zip"])
    elif cmd == "push":
        build()
        sh(["kaggle", "kernels", "push", "-p", str(BUILD / sys.argv[2])])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
