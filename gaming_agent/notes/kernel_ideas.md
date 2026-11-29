# Kernel ideas: generalist-gaming-agent
Last updated 2026-11-29. Source: `kaggle kernels list/pull` (pulled copies in `kernels/`, gitignored). Scores are the authors' claims unless noted.

## Competition facts learned from kernels
- Eval runs the submitted **notebook** on an **RTX Pro 6000 (96 GB)**, internet OFF, up to 9 h; startup (installs + model load + `Agent.__init__`) <= 15 min; one decision <= 90 s; 5 submissions/day; score arrives ~6 h later. CPU-only agents are allowed.
- Models/wheels come in as Kaggle inputs (competition `kit/` has Playwright, Chromium, debs, wheels). Submit via `GGAInferenceServer().run()` with `agent.py` doing `from __main__ import Agent`.
- Score per game = (value - floor) / (human - floor), clipped to 0-1; floor = do-nothing score. Leaderboard = mean over games.
- **Public LB averages 16 games (includes the 4 practice games); private LB (decides the ranking) averages the other 16, none of them practice games.** Scripting the 4 practice games lifts public only.
- Board noise: re-runs of the same agent differ by ~+-0.02 (e.g. authors' 0.339-0.360 vs 0.316-0.326 measured by others).
- Local `play.py` is unscored; the dataset ships no score readers.

## Seen kernels
| kernel | author | votes | seen | reported | one-line approach |
|---|---|---|---|---|---|
| gga-starter-gemma-4-31b-on-transformers | MartynaPlomecka (host) | 100 | 2026-11-29 | 0.093 | Gemma 4 31B (4-bit), screenshot -> one JSON action, replies padded to 1.25 s, prompt-lookup decoding |
| gga-starter-drex-max-decision-model | MartynaPlomecka (host) | 72 | 2026-11-29 | ~0.1 | Drex Max picks 1 of 255 fixed actions (59 keys, 195 click cells on 15x13 grid) in one forward pass |
| gga-agent-0-351 | ozertuu | 65 | 2026-11-29 | 0.351+ | Qwen3.8-Flash-Next stack + prebuilt SGLang cache (not read in detail) |
| gga-public-solver | huikang | 63 | 2026-11-29 | ~0.34 | Scripted pixel solvers for the 4 practice games + QwenFN agent for the rest |
| gga-lb-0-360 | kozykappa | 53 | 2026-11-29 | 0.360 (others measure 0.316-0.326) | huikang solvers + start step + QwenFN actor + background coach, canvas crop + 0-999 grid overlay |
| gga-qwen3-8-flash-next-agent | parthenos | 52 | 2026-11-29 | ~0.29 | Qwen3.8-Flash-Next 125B MoE (6B active) via SGLang, planner/actor |
| 0-294-qwen3-8-flash-next-125b-background-coach | lightningv08 | 29 | 2026-11-29 | 0.294 | Adds background "coach" (slow thinking, every ~15 s) next to a fast actor |
| gga-the-0-36-agent-explained-in-pictures | asteriospanoras | 20 | 2026-11-29 | n/a (re-runs 0.316-0.326) | Analysis guide of the competition and the public agents; best source for facts above |
Also seen (not pulled): Inkling-2-Mini + CPU explorer variants, "Asynchronous Multi-Tier Policy", "Adaptive VLA & Fast-Reflex Solver".

## Ideas (ranked)
| # | idea | source | expected gain | cost | status |
|---|---|---|---|---|---|
| 1 | Fast actor + slow background coach: actor answers one short line of commands (<=56 tokens, no thinking, greedy); coach thinks every ~15 s on 3 frames (now, -3 s, -8 s) and writes SCREEN/LEARNED/PLAN notes into the actor prompt; discard stale coach replies (>12 s) | lightningv08, parthenos, kozykappa | high (0.09 -> ~0.29) | medium | todo |
| 2 | Let timed programs run to the end (up to ~1.5 s) answering `skip` meanwhile, instead of replacing the program every reply | kozykappa | medium | low | todo |
| 3 | Pre-process frame: crop the game canvas (flat-colour page), upscale small canvases, overlay a faint 0-999 grid so the model names positions as numbers | kozykappa | medium | low | todo |
| 4 | Feedback in prompt: last 4 inputs with % of screen that changed and where; warn "these inputs did nothing" -> smart unstick | kozykappa, malyshevdanil | medium | low | todo |
| 5 | Small command DSL for the actor (`click X Y`, `clicks X Y N`, `drag`, `tap KEY N`, `hold KEYS MS`, `hold KEYS+Mouse X Y MS`, `wait`, `;` chaining) mapped to harness tools | kozykappa | medium | low | todo |
| 6 | Start step: scripted/CPU explorer handles the first screen (Space/Enter/centre click, find Play) before the model is ready; explorer favours inputs that changed the screen | lightningv08, kozykappa | medium | low | todo |
| 7 | Scripted pixel solvers for the 4 practice games (physics-sim dodging, grid planners, colour-based finders) | huikang | high on public LB, ~0 on private | high | todo, low priority for the real goal |
| 8 | Model: Qwen3.8-Flash-Next 125B MoE (6B active) on SGLang + MTP drafter, from ARC-AGI-3 milestone-2 stack; install/launch must fit the 15 min startup | parthenos | enabler for 1 | high | todo |
| 9 | Stuck/loop detection (frozen screen, repeated action) triggers earlier replan | lightningv08 | low-medium | low | todo |

## Takeaways
- All top agents are the same shape: a **fast, tiny-output actor** + **slow coach** + **scripted practice-game solvers**. Gains over the host starter (0.093) come from the agent *around* the model, not the model.
- Generalisation to the 16 private games is the real target; practice-game scripts mostly game the public board. Evaluate by hold-out thinking: do not tune on the 4 practice games alone.
- Compute assumption: eval GPU is 96 GB, local dev GPU is 12 GB. Local runs can only validate the harness/logic with a small model.
