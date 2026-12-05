# Kaggle workspace (all competitions)

Repo: https://github.com/ptran1203/kaggle (branch `main`). One subfolder per competition, each with its own `CLAUDE.md` (objective, env, data notes). Read that first.
Global defaults: Windows + PowerShell, `kaggle` CLI set up, 1 GPU (RTX 3060 12GB), code and run locally; Kaggle notebooks only when the user says so. `data/` and `runs/` are gitignored.

## Standard workflow (applies to every competition)

### 1. Experiment tracking
- Every experiment is logged to `<competition>/experiments/experiments.csv`, one row per run, ordered by `run_id` (ascending, never reorder or delete rows).
- Columns, in this order: `run_id, date, env, method, cv_score, lb_score, note, config` (`config` = JSON of every GGA_* setting the agent read, defaults included; `fetch_run.py` fills it from the run's `config.json`, older rows are empty)
  - `env`: where the run happened, `local` (this PC) or `kaggle` (Kaggle RTX Pro 6000 notebook). Compare scores only within the same env: timing, model quantisation and the scorer differ.
  - `run_id`: zero-padded sequence (`001`, `002`, ...), also used to name the run's artifacts (`experiments/001_<slug>/` for configs, logs, outputs).
  - `method`: short description (model/approach + key params).
  - `cv_score` / `lb_score`: numbers; leave `lb_score` empty until submitted, then fill it in. If the competition has no CV (e.g. unscored local runs), put the local metric used and say so in `note`.
  - `note`: what changed vs. the previous run, result, next idea. Keep it one line.
- Log the run when it finishes (even failed or bad ones: those are the useful ones to compare). Before starting a new experiment, read the CSV to avoid repeating one.
- Create the folder and header on first use if missing.

### 2. Kernel tracking (skill: `/kernel-tracker`)
- Use the `kernel-tracker` skill (`.claude/skills/kernel-tracker/`) to pull the best public kernels of a competition, learn from them and extract ideas into `<competition>/notes/kernel_ideas.md`.
- Run it at the start of a competition and again occasionally (new top kernels appear). Turn the extracted ideas into experiments (workflow 1) rather than copying code blindly.

<!-- add further standard workflows below -->
