# Generalist Gaming Agent (Kaggle)

Competition: https://www.kaggle.com/competitions/generalist-gaming-agent (Research, $50k, deadline 2027-03-01)

## Objective
Build ONE offline agent that plays 32 browser games (10 genres) using only screen frames + mouse/keyboard input.
- Each game scored 0–1 (1 = matches human baseline); 10 min game time per game, real-time (game doesn't wait for the agent).
- 4 games public for practice, 28 hidden at evaluation.
- Everything before the server listens (installs, model server, `Agent.__init__`) must fit in 15 min.
- Details above are from public search snippets; re-check the competition Overview/Rules/Data pages before relying on them.

## Environment
- Windows 10, PowerShell (give PowerShell commands, e.g. `Get-Content -Wait`). Working dir: `d:\kaggle\gaming_agent\gaming_agent`.
- 1 GPU: RTX 3060 12GB.
- `kaggle` CLI is set up (e.g. `kaggle competitions files|download|submit|submissions generalist-gaming-agent`).

## Workflow
- Code and run locally on this machine by default.
- Use Kaggle notebooks only when the user says so.
- Push code to git: https://github.com/ptran1203/kaggle (branch `main`). One repo for all competitions: git root is `d:\kaggle\gaming_agent`, each competition lives in its own subfolder (this one: `gaming_agent/`). Root `.gitignore` ignores `data/`.
- Give a tracking command whenever launching a background job.

## Data (`data/`, 738 MB, extracted from the competition zip; don't commit — gitignore it)
- `games.json` / `dataset_provenance.json`: metadata for the 4 public games (asteroid_capitalist [Action], blarglike [Adventure], cavebots [Strategy], off_line [Racing]); 1600x1000 viewport, 10 min each, per-game scoring metric + human reference.
- `assets/<Genre>/<game>/web_build/dist/`: playable web builds of the 4 games.
- `submission/agent.py`: the file to submit; implement `Agent.step(obs, tools) -> Action` (docstring there documents the full contract: 20 fps, 200 ms action grid, JPEG frames, tools like click/press_key/hold_keys/sequence/skip). `Agent()` is built once and plays every game (reset state when `obs.elapsed_s` restarts).
- `gga/`: harness (browser, runner, scoring, protocol); `kaggle_evaluation/`: inference server/gateway; `kit/`: Linux Chromium build (not usable on Windows as-is).

## Local running (Windows)
- Official `gga.runner` is Linux-only (setsid/killpg/xvfb); WSL here fails to start. Use our runner instead:
  `python play.py --game off_line --agent agent.py --minutes 1` (games: asteroid_capitalist, blarglike, cavebots, off_line)
- It plays in headless Chromium (Playwright), calls `Agent.step` with real `gga.protocol` types, and writes `runs/<stamp>_<game>/viewer.html` (frames + action overlay replay; open in browser). Unscored; ~2-3 frames/s because screenshots are slow, so timing differs from the real harness.
- `agent.py` = our agent (currently a random baseline); `viewer.html` = replay template; runs/ and data/ are gitignored.
- `agent_lv.py` + `lv/` = v2 agent ported from lightningv08's public notebook (explorer + planner/actor, no practice-game solvers). Needs `data/llama/bin/llama-server.exe` (llama.cpp b12858 CUDA 12.4) and `data/models/Inkling-2-Mini-8GB-32K.gguf` + mmproj (`dl_inkling.py`). `lv/backend.py` starts the server (or reuses one on :8891, e.g. `python -m lv.backend`); local-hardware env defaults are in `agent_lv.py`. Run: `python play.py --game off_line --agent agent_lv.py --minutes 2 --headed`.
- `scorer.py` gives approximate local scores (best-so-far, normalised with games.json refs): off_line from the page's JS `score/10`, asteroid_capitalist and blarglike by OCR (easyocr), cavebots by survival seconds (battle on while the bottom HUD "Energy:" shows; assumes the HUD disappears on defeat, untested because no local run has lost a battle). `play.py` prints `raw_best`/`normalized` and writes `result.json`. off_line's unit (on-screen = score/10) is an assumption. Log runs in `experiments/experiments.csv`.
- Kaggle notebooks (`kaggle_nb/make.py`): `build` stages the code dataset `ptran1203/gga-agent-code` and ONE notebook (`gga-experiment-public-games`, fixed 3 cells) that is also the submission: `exp_run.main` plays `exp_config.json` and prints the model's replies, but in the competition rerun (env `KAGGLE_IS_COMPETITION_RERUN`) it serves the agent named by `submit_agent` in exp_config via `GGAInferenceServer`. Submitting = Submit that notebook (its saved run also plays the games first, ~85 min). **Workflow: Claude only edits files and runs `upload-code`; the user runs/publishes the notebook in the Kaggle editor** (a CLI `push` resets the accelerator to 2xT4, so never push notebooks unless asked). User must pick the RTX Pro 6000 accelerator and the newest code-dataset version in the editor. Kaggle has no OCR (internet off): download results with `kaggle kernels output`, then `python rescore.py <dir>` scores asteroid/blarglike/cavebots from the saved `score/` frames (writes rescored.json, never touches result.json; never point it at all of `runs/`). `lv/kserver.py` = Linux server + Chromium-kit setup (adapted from lightningv08's inputs). First RTX runs hit setup errors in kserver (fixed one by one); not yet confirmed working end to end.
- Scripted solvers for the 4 public games (`lv/solver_*.py`, from public kernels) are OFF by default (`GGA_SOLVERS=1` turns them on, reference runs only): they use per-game pixel geometry and rules, inflate the public LB and do nothing for the private LB. Submissions and experiments measure the general agent. Run 013/014 (solvers on): mean 0.624.

## No cheating: the agent must stay general (user rule, strict)
- Nothing in the agent (prompts, regexes, thresholds, detectors, tools) may be tuned to, keyed on, or worded after a specific game, including the 4 public ones. 28 of 32 games are hidden; a fix that only works because I read one game's brief or frames is a per-game solver in disguise and inflates the score.
- Mechanisms must be detected from behaviour (what the screen does after inputs) or from generic categories, not from phrases copied from one game's brief or from per-game pixel geometry.
- If a change is motivated by one game, say so, state how it generalises, and prefer a behavioural trigger. Do not add game-specific logic unless the user explicitly says so in that message.
- Fixed: the turn-based regex fitted to the blarglike brief wording is gone. Turn mode now follows the coach's PACE line (judged from measured screen behaviour: idle moments, change between replies); `GGA_TURN=0` disables the mode.
