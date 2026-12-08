# Generalist Gaming Agent (Kaggle)

Competition: https://www.kaggle.com/competitions/generalist-gaming-agent (Research, $50k, deadline 2027-03-01)

## Objective
Build ONE offline two-agent system (Coach + Actor) that plays website-based browser games as well as possible, using only screen frames + mouse/keyboard input.

### Competition setup
- 32 browser games across 10 genres. 4 public for practice, 28 hidden at evaluation.
- Each game is scored 0–1 (1 = matches human baseline). 10 min game time per game.
- Real-time: the game does not wait for the agent.
- Everything before the server listens (installs, model server, `Agent.__init__`) must fit in 15 min.
- Details above are from public search snippets; re-check the competition Overview/Rules/Data pages before relying on them.

### System roles
**Actor** (fast): takes the action.
- Input: current frame, context (notes, status, recent results), and tools.
- Output: the next action(s), kept short to keep latency low.
- Follows the Coach's current plan and tips, and falls back to safe defaults if there is none.

**Coach** (slow): thinks more and drives the Actor to make better moves.
- Studies frames and results of past actions, works out the game's rules and what scores.
- Writes gameplay tips, strategy and the current plan for the Actor.
- Reviews outcomes (score trend, deaths, stuck states) and updates the plan.
- Runs less often and never blocks the Actor. The Actor keeps playing on the latest plan while the Coach thinks.

### Goal
Maximize the average score across all games, including unseen ones.
- Reliable partial credit on every game comes first (no stuck screens, correct restarts, no wasted actions).
- Then push higher on the genres where fast perception and a good plan make the biggest difference.

## Environment
- Windows 10, PowerShell (give PowerShell commands, e.g. `Get-Content -Wait`). Working dir: `d:\kaggle\gaming_agent\gaming_agent`.
- 1 GPU: RTX 3060 12GB.
- `kaggle` CLI is set up (e.g. `kaggle competitions files|download|submit|submissions generalist-gaming-agent`).

## Workflow
- Code and run locally on this machine by default.
- Use Kaggle notebooks only when the user says so.
- Push code to git: https://github.com/ptran1203/kaggle (branch `main`). One repo for all competitions: git root is `d:\kaggle\gaming_agent`, each competition lives in its own subfolder (this one: `gaming_agent/`). Root `.gitignore` ignores `data/`.
- Give a tracking command whenever launching a background job.
- After a run, `/gameplay-analyst` (`../.claude/skills/gameplay-analyst/`) reads one run folder (steps, calls, coach notes, frames) and finds why it went badly: coach advice, coach or actor too late, actor ignoring the coach, lost commands. It writes `notes/run_analysis/<run>.md`.

## Data (`data/`, 738 MB, extracted from the competition zip; don't commit — gitignore it)
- `games.json` / `dataset_provenance.json`: metadata for the 4 public games (asteroid_capitalist [Action], blarglike [Adventure], cavebots [Strategy], off_line [Racing]); 1600x1000 viewport, 10 min each, per-game scoring metric + human reference.
- `assets/<Genre>/<game>/web_build/dist/`: playable web builds of the 4 games.
- `submission/agent.py`: the file to submit; implement `Agent.step(obs, tools) -> Action` (docstring there documents the full contract: 20 fps, 200 ms action grid, JPEG frames, tools like click/press_key/hold_keys/sequence/skip). `Agent()` is built once and plays every game (reset state when `obs.elapsed_s` restarts).
- `gga/`: harness (browser, runner, scoring, protocol); `kaggle_evaluation/`: inference server/gateway; `kit/`: Linux Chromium build (not usable on Windows as-is).
