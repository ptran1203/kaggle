# Strategy: combining kernel findings and research

Sources: `notes/kernel_ideas.md` (public kernels) and the earlier literature search (Game-TARS, SIMA, GameWorld/BALROG/Orak, NitroGen, Dreamer/Agent57). Literature facts come from search snippets, not full papers; verify before relying on them.

## Where research and kernels agree
| Theme | Research | Kernels | Design consequence |
|---|---|---|---|
| Latency is the main enemy | Game-TARS reads pixels at low frequency but acts at 30 Hz; VLM agents "struggle with real-time precision" | Models answering in 1.25 s act on a world 1.4 s old; top agents use the `sequence` tool and run programs to their end | Decouple thinking from acting: a model plans, a cheap loop executes timed programs |
| Small shared action space | Game-TARS: one keyboard/mouse space across games; SIMA: keyboard+mouse only | Command DSL (`click X Y`, `hold KEYS MS`, `tap KEY N`, `;` chaining); Drex: 255 fixed actions | Fixed DSL mapped to harness tools, game-independent |
| Slow reasoning + fast reflex | Hierarchical/modular VLM agents with memory (Pokemon agents, LLM-game-agent survey: perception, memory, thinking, action) | Actor (no thinking, <=56 tokens) + background coach (thinking, every ~15 s) | Two roles on one model: actor every step, coach occasionally, notes passed as memory |
| Memory of what works | Survey/Pokemon agents rely on memory modules | Coach `LEARNED` notes, log of last inputs with % screen change | Per-game scratchpad reset when `elapsed_s` restarts |
| Pretrained beats per-game training | SIMA/Game-TARS/GEA generalise via pretrained VLMs; per-game RL (Agent57, Dreamer) needs millions of steps | All public agents are off-the-shelf models, no fine-tuning | Spend effort on scaffolding, not training |

## Where they differ (the open choices)
- **Behaviour cloning (NitroGen) vs VLM:** research shows cloned policies transfer to unseen games and act fast with no language call; no kernel uses one. Unverified here: whether weights fit our input/action format. Possible role: fast reflex layer under the VLM planner. Check availability and gamepad->keyboard mapping before investing.
- **Pixel solvers for practice games:** kernels do this and gain public LB; research says generalisation is the goal and the private LB excludes these games. Treat as low priority.
- **World-model RL (Dreamer):** strong in single games, but 10 min per game and 28 hidden games rule it out.

## Proposed architecture
1. **Frame prep:** crop game canvas, upscale small ones, faint 0-999 grid overlay. Keep last few frames (`obs.frames`, `obs.history`) for motion.
2. **Start step (CPU, no model):** try Space / Enter / centre click, then look for a button; works while the model loads or thinks.
3. **Actor (fast):** one short command line per step, no thinking, greedy; commands compile to `sequence` programs; timed programs run to the end while answering `skip`.
4. **Coach (slow, background):** every ~15 s or on screen freeze / big change / actor loop, reads frames from now, -3 s, -8 s; writes SCREEN / LEARNED / PLAN; stale (>12 s) replies dropped.
5. **Feedback + unstick:** log last 4 inputs with % of screen change and where; flag inputs that did nothing; earlier replan when stuck.
6. **Optional later:** a cloned-policy or small vision reflex layer for real-time genres (racing, shooters), if a usable pretrained policy exists.

## Evaluation discipline
- Only 4 practice games; do not tune on them alone. Test the generic path on unseen-style screens (single Play button, key-to-start, menus).
- Board noise is about +-0.02 per submission, so log every run (`experiments/experiments.csv`) and avoid chasing small differences. 5 submissions per day.
- Local runs are unscored; judge behaviour from replays (`viewer.html`) and the proxy signals the kernels use (screen change, game-over detection).
- Dev GPU is 12 GB vs 96 GB at evaluation: develop the scaffolding locally with a small VLM, keep model choice swappable.

## Next steps
1. Baseline: log the random agent as run 001.
2. Build the scaffolding with a small local VLM (frame prep, DSL, start step, program-to-end execution) and check it on the four games with `play.py`.
3. Add the coach and feedback loop; compare against the baseline in `experiments.csv`.
4. Decide on the large model (Qwen3.8-Flash-Next stack vs alternatives) once scaffolding works and the 15 min startup budget is measured.
