# lab/: offline workflow for writing and scoring controller policies

Goal: any agent (a person, Claude, a smaller model) can improve the controller (`agent_code.py`: the model writes `policy(scene)`, run every 0.2 s on the CPU) and *measure* the change on this PC, on the CPU, without Kaggle, a GPU or llama-server. Everything here reads the same code the live agent uses (`lv/scene.py`, `lv/policy_api.py`, the prompt text in `agent_code.py`), so a number measured here is a number for the real pipeline.

## The idea: test each layer on its own, cheapest first

A bad score has one of four causes. Test them in this order, and only move on when the layer below is good.

| Layer | Question | Tool | Needs | Cost |
|---|---|---|---|---|
| 1. Measurement | Do the blobs and velocities the policy receives describe the game right? | `velocity_bench.py` (ground truth: known objects pasted on real frames) | recorded frames | seconds |
| 2. Perception | Does the policy find the right player / hazards / targets? | `check_policy.py perceive` (boxes drawn on frames + numbers: found %, jumps, huge boxes) | env from `build_env.py` | seconds |
| 3. Behaviour on clips | Does it run fast, never raise, press sensible keys? | `check_policy.py check [--sheet]` | env | seconds |
| 4. Play | Does it score in the real game? | `run_lab.py` (real game build, headless, CPU) | `data/assets` builds | 3 min per run |

Always run the idle baseline (`lab/baselines/idle.py`, presses nothing) first: it is what "doing nothing" scores, and some games give points for surviving, so a policy must beat it.

## Commands (PowerShell, from `gaming_agent/`)

```powershell
# 1. measurement: velocities with ground truth, v1 = default scene analyzer, 2 = scene2
python lab/velocity_bench.py --frames <folder with jpg frames> --scene 1

# build the clip environment from a downloaded run (frames.zip + steps.js)
python lab/build_env.py --run runs\kaggle_N\runs\<name>__<game> --game <id> --title "<Title>" --dev 120-200,300-380 --test 600-680 --first 128
#   -> lab\env (prompt, clips the writer may see) and lab\holdout (clips nobody who writes policies sees)

# 2-3. checks on recorded clips
python lab/check_policy.py check <game> <policy.py> --sheet      # self-check, speed, key histogram, sheets in lab\env\out
python lab/check_policy.py blobs <game> dev1 <tick>              # the blob list the pipeline would give for that frame

# 4. play the real game on this PC (CPU, no model); add --view 1600 for the live frame size
python lab/run_lab.py --game asteroid_capitalist --policy lab\baselines\idle.py --minutes 3
python lab/run_lab.py --game asteroid_capitalist --policy <policy.py> --minutes 3
Get-Content -Wait lab\out\<game>_<policy>\fixed.log          # attempts, errors, hand-offs while it runs
```

## Protocol for an agent that writes policies (hand it `lab/TASK_TEMPLATE.md`)

1. **One shot first**: from the system prompt, the game brief and one frame only, like the pipeline's model. This measures the prompt, not the agent's cleverness.
2. **Self-check** (as the pipeline does: compile, no error, fast, output varies); fix only what the checker says.
3. **Perceive before strategy**: save what the policy believes is the player / hazards / targets in `scene.state['seen']`, draw them on frames, and look at them. Wrong boxes are the commonest failure (a still marker taken for the player, a dark band taken for a ship). Fix identification first, then the rules.
4. **Improve in small rounds**, each version a new file, judged by what the frames show and by `run_lab.py`, not by the check numbers alone.
5. **Score only on held-out data**: clips or games the writer never saw. A policy tuned to its dev clips (a colour name, a fixed position) scores well there and fails live.
6. **Report**: per version one line on what changed, the numbers, what could not be verified offline.

## Rules that keep it transferable

- General, not per game: never write a game name, a colour word for one game or a pixel position into the prompt or `agent_code.py`. Lab tools may know the four public games (start keys in `run_lab.py`); the agent may not.
- Change one thing, measure it, keep the number in `experiments/experiments.csv` (`env` = `local`) or in a note.
- A frame in a recorded run is 640x400 JPEG; the live frame is 1600x1000. `--view 640` makes `run_lab.py` shrink and re-encode like the recorder, so a policy written on clips sees the same pixels.
- The numbers that matter: velocity right-rate for fast small objects (layer 1), player found in 90% of steps and no jumps (layer 2), ms per call under 100 (layer 3), best attempt vs idle baseline (layer 4).
