"""Build the two Kaggle notebooks and the code dataset they load. Run from gaming_agent/:

    python kaggle_nb/make.py build         # stage build/ (code dataset + both notebooks), nothing is uploaded
    python kaggle_nb/make.py upload-code   # new version of the code dataset (creates it the first time)
    python kaggle_nb/make.py push exp      # push + RUN the experiment notebook   (spends GPU quota)
    python kaggle_nb/make.py push sub      # push + run the submission notebook   (spends GPU quota)

Code lives in the dataset USER/gga-agent-code; the notebooks only attach it, so editing the agent never means
editing a notebook. Experiment settings are in kaggle_nb/exp_config.json (baked into the experiment notebook).
"""
import json, shutil, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BUILD = HERE / "build"
USER = "ptran1203"
CODE_SLUG = "gga-agent-code"
CODE_FILES = ["agent_lv.py", "play.py", "scorer.py", "rescore.py"]
SOURCES = {
    "competition_sources": ["generalist-gaming-agent"],
    "dataset_sources": [f"{USER}/{CODE_SLUG}", "lightningv08/generalist-gaming-agent-artifacts", "jsday96/vllm-0-32-0"],
    "model_sources": ["paulter/inkling-2-mini-mirror/Gguf/ud-q4-k-xl/1"],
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
from lv import kserver
harness = kserver.install_kit()
server = kserver.start_server()
''', '''
import json, os, shutil, subprocess, time
CFG = json.loads(r\'\'\'%(cfg)s\'\'\')
out_root = Path('/kaggle/working/runs'); out_root.mkdir(exist_ok=True)
results = []
for name, extra in CFG['configs'].items():
    for game in CFG['games']:
        out = out_root / f'{name}__{game}'
        env = dict(os.environ, GGA_PROFILE='kaggle', PYTHONUNBUFFERED='1', **extra)
        t0 = time.time()
        p = subprocess.run([sys.executable, str(code / 'play.py'), '--game', game, '--agent', str(code / 'agent_lv.py'),
                            '--minutes', str(CFG['minutes']), '--no-open', '--score-frames', '--out', str(out)],
                           cwd=code, env=env, capture_output=True, text=True, timeout=CFG['minutes'] * 60 + 600)
        (out / 'play.log').write_text(p.stdout[-6000:] + p.stderr[-6000:])
        shutil.rmtree(out / 'frames', ignore_errors=True)               # keep result.json, steps.js, score/ frames
        res = json.loads((out / 'result.json').read_text()) if (out / 'result.json').exists() else {'error': p.stderr[-500:]}
        results.append(dict(config=name, game=game, seconds=round(time.time() - t0), **res))
        print(name, game, {k: res.get(k) for k in ('raw_best', 'score', 'error')}, flush=True)
Path('/kaggle/working/results.json').write_text(json.dumps(dict(version=(code / 'VERSION').read_text().strip(), results=results), indent=1))
print('DONE. Download with `kaggle kernels output`, then `python rescore.py <dir>` for the OCR-scored games.')
''']

SUBMISSION = [SETUP, '''
import os
os.environ['GGA_PROFILE'] = 'kaggle'
from lv import kserver
harness = kserver.harness()                                             # the gateway runs the games; no browser here
sys.path.insert(0, str(harness))
server = kserver.start_server()
''', '''
from agent_lv import Agent                                              # the submitted agent: built once, plays every game
Path('/kaggle/working/agent.py').write_text('from __main__ import Agent\\n', encoding='utf-8')
from kaggle_evaluation.gga.gga_inference_server import GGAInferenceServer
GGAInferenceServer().run()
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
    (code / "VERSION").write_text(version_tag() + "\n")
    (code / "dataset-metadata.json").write_text(json.dumps(
        {"title": CODE_SLUG, "id": f"{USER}/{CODE_SLUG}", "licenses": [{"name": "CC0-1.0"}]}, indent=1))
    cfg = (HERE / "exp_config.json").read_text()
    for kind, slug, title, cells in (("exp", "gga-experiment", "GGA experiment (public games)", EXPERIMENT),
                                     ("sub", "gga-submission", "GGA submission", SUBMISSION)):
        d = BUILD / kind
        d.mkdir()
        cells = [c % {"cfg": cfg} if "%(cfg)s" in c else c for c in cells]
        (d / f"{slug}.ipynb").write_text(json.dumps(nb(cells), indent=1))
        (d / "kernel-metadata.json").write_text(json.dumps(meta(slug, title, f"{slug}.ipynb"), indent=1))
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
