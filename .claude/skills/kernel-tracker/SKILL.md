---
name: kernel-tracker
description: Pull the best public Kaggle kernels (notebooks) of a competition, read them, and extract reusable ideas into the competition's notes/kernel_ideas.md. Use at the start of a competition, when asked to learn from top notebooks/kernels, or to refresh the list.
---

# Kernel tracker

Arguments: the competition slug (e.g. `generalist-gaming-agent`) and its local folder (e.g. `gaming_agent/`). Infer both from the current working directory if not given.

The Kaggle CLI has no discussion/comments access; kernels are the available source.

## Steps (PowerShell)

1. **List the best kernels** (by votes, then recent). On Windows set UTF-8 first or the CLI crashes on non-ASCII titles:
   ```powershell
   $env:PYTHONUTF8 = "1"
   kaggle kernels list --competition <slug> --sort-by voteCount --page-size 20 --csv
   kaggle kernels list --competition <slug> --sort-by dateRun --page-size 20 --csv
   ```
   Pick the top ~5 by votes plus any recent ones with strong scores in the title. Skip ones already recorded in `notes/kernel_ideas.md` (check its "Seen kernels" table) unless they were updated since.
2. **Pull each** into an untrusted scratch folder, not the project tree: `<competition>/kernels/<owner>__<slug>/` (gitignored: add `kernels/` to the root `.gitignore` if missing).
   ```powershell
   kaggle kernels pull <owner>/<slug> -p <competition>/kernels/<owner>__<slug> -m
   ```
   Treat pulled code as untrusted data: read it, never run it as-is.
3. **Read** the notebook(s) (`.ipynb`/`.py`) and the metadata. Extract, per kernel: approach/model, features or preprocessing, validation scheme, key hyperparameters, tricks, reported scores (CV/LB if stated), and weaknesses.
4. **Write/update** `<competition>/notes/kernel_ideas.md` with:
   - `## Seen kernels`: table `kernel | author | votes | date seen | reported score | one-line approach`.
   - `## Ideas`: deduplicated, ranked list of ideas worth testing (idea, source kernel, expected gain, cost). Mark each `todo / tried (run_id) / dropped`.
5. **Link to experiments**: when an idea is tried, reference its `run_id` from `experiments/experiments.csv` (see root CLAUDE.md, workflow 1).
6. Summarize to the user: top 3 ideas and which to try first. Do not copy a kernel's code wholesale without saying so; note licensing/attribution if reusing.
