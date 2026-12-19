# The system today (2026-12-14)

One offline agent plays every browser game from screenshots. Two kinds of players share the work:

- **General agent** (`agent_lv.py`): a fast **actor** and a slow **coach**. Plays every game.
- **Controller** (`agent_code.py`): the model writes a small Python program that steers at 5 steps per second. Used only in *hostile real-time* games (standing still gets you hurt). The general agent plays the first 30 s, menus, restarts and anything the program cannot handle. Loop: after 30 s of play the model looks at 6 pictures of the last 30 s with every object boxed and numbered (`lv/objects.py`: size, colour, stays / moved since the previous picture, in real pixels), writes a plan that names the player, hazards and targets by those numbers, writes `policy(scene)` with numpy / cv2, sees what the code decides on those pictures and corrects it (at most `GGA_ADJUSTS` = 3 times); before writing, the model tests its plan on the real pixels (up to `GGA_PROBES` = 2 probe rounds: a snippet prints counts and paints its masks on the pictures; the result is a list of checked FACTS and REFUTED beliefs), and after a run ends the pictures from just before the end plus the code's last keys and debug note go to the next write, which says WHY it ended; the policy is rewritten every 30 s; a big scene change (threshold learned from the game's own screens) hands the game to the general agent and the code is reviewed on the new pictures. "Is the game running?" is decided by matching each frame against the screen ledger's small grey pictures (playing vs menu / death / settings / dialog, 40 each, nearest one wins by a clear margin); pixel motion and the ledger label are the fallback while a bank has fewer than 3 pictures or the match is unsure.

## 1. The big picture

```mermaid
flowchart TD
    G["Game in browser<br/>runs on its own, 200 ms grid"] -->|screenshot| 
    
    
    
    
    A
    subgraph LV["General agent (lv/)"]
        A["ACTOR, about 1 s per call<br/>SEE a short look, then ACT one input"]
        C["COACH, a card every ~30 s<br/>GAME, CONTROLS, PACE, THREAT, STRATEGY, AVOID, START"]
        H["HELPER THREAD, background<br/>referee, insights, scratchpad"]
    end
    C -->|"strategy + playbook"| A
    H -->|"rules + notes"| A
    H -->|"rules + notes"| C
    A -->|input| G
    subgraph CODE["Controller (agent_code.py)"]
        P["policy(scene) written by the model<br/>runs every 0.2 s on the CPU"]
    end
    C -->|"THREAT = hostile?"| P
    P -->|input| G
    P -. "handoff, scene change,<br/>death, menu" .-> A
```

## 2. Which player plays which game

```mermaid
flowchart TD
    S["Coach card says PACE and THREAT<br/>harness measures how much the screen changes"] --> Q{"Kind of game?"}
    Q -->|"turn-based<br/>nothing moves until you act"| T["Actor with the SLOW form<br/>DID, GO, BLOCK, SO, then ACT<br/>may LOOK up to 3 times before acting"]
    Q -->|"slow<br/>changes now and then"| SL["Actor with the SLOW form<br/>one LOOK allowed"]
    Q -->|"real-time, benign<br/>waiting only wastes time"| F["Actor with the DECIDE form<br/>GO, BLOCK, SO, then ACT"]
    Q -->|"real-time, hostile<br/>standing still gets you hurt"| K["Controller plays<br/>actor restarts and handles menus"]
```

## 3. What each part does

| Part | Files | Job |
|---|---|---|
| Actor | `lv/actor.py`, `lv/see_forms.py` | One screenshot in, one input out. The SEE form decides what it writes before ACT. |
| Coach | `lv/coach.py`, `lv/notes.py` | Writes the card: game model, strategy, pace, threat. Pace also comes from the measured share of changing ticks. |
| Playbooks | `strategies/*.md`, `lv/playbooks.py` | How-to text per kind of game (shooter, action, racing, puzzle, turn-based, clicker, exploration). Coach picks one. |
| Helper thread | `lv/judge.py`, `lv/insights.py`, `lv/learned.py` | Referee judges each input from before/after pictures. Insights = general rules. Scratchpad = facts about this board. One call at a time, dropped if slow. |
| Controller | `agent_code.py` (the Agent loop), `lv/code_write.py` (writing find + policy), `lv/code_check.py` (compile and perception checks), `lv/code_io.py` (model calls, log, files), `lv/code_prompts.py`, `lv/policy_api.py`, `lv/scene2.py` | Model writes `policy(scene)`. `scene` has blobs, helpers (`lead`, `coming`, `dodge_dir`...), raw pixels (`rgb`, `np`, limited `cv2`). Rewritten every 30 s. |
| Backend | `lv/backend.py`, `lv/kserver.py` | Starts the model server (Qwen4, Inkling, Flash-Next). Grammar forces the reply format. |
| Run and read | `kaggle_nb/exp_run.py`, `ship.py`, `fetch_run.py`, `make_video.py` | Run on Kaggle, commit and upload, download and log, render video. |

## 4. The config you pasted, line by line

```python
configs={run_name: {
    "_model": PICK,                 # which model: qwen4, inkling, flashnext
    "_agent": "agent_code.py",      # controller + general agent. Leave out for the general agent alone
    "GGA_COACH_THINK": "0.9",       # coach thinking effort
    "GGA_COACH_THINK_TOKENS": "2048",  # cap on the coach's thinking
    "GGA_GRID_STYLE": "cross",      # draw a grid on the screenshot so the model can give coordinates
    "GGA_GRID_STEP": "50",          # grid spacing (screenshot units)
    "GGA_EVIDENCE": "1",            # coach must give a reason for each strategy rule (default on)
    "GGA_SLOW_FORM": "slow",        # turn-based and slow games use the DID/GO/BLOCK/SO form
    "GGA_PREV": "1",                # slow games also get the previous screenshot with the last answer drawn on it
    "GGA_JUDGE": "1",               # background referee judges each input
    "GGA_INSIGHTS": "0",            # background general rules (replaces the per-input memory block)
    "GGA_SCRATCHPAD": "0",          # background facts about the current board (not GGA_NOTES!)
    "GGA_PLAYBOOK": "0",            # genre how-to text from strategies/*.md
    "GGA_BACK": "1",                # turn-based: may ask "back N" (see an earlier screenshot with the answer drawn on it)
    "GGA_ZOOM": "1",                # turn-based: may ask "crop X Y W H" (see that part enlarged)
    "GGA_LOOKS": "3",               # turn-based: looks allowed before it must act
}}
```

Notes on the paste: `"_agent"` appears twice, so the last one (`agent_code.py`) wins. `GGA_NOTES` is a different, older switch (the coach's harness notes); do not use it for the scratchpad.

## 5. Other switches worth knowing

| Switch | Default | Effect |
|---|---|---|
| `GGA_SEE` | 1 | `0`: actor writes only ACT, no SEE line |
| `GGA_SEE_FORM` | decide | form for real-time games (empty = old plain line) |
| `GGA_SEE_TOKENS` / `GGA_SLOW_TOKENS` | 80 / 160 | length of the SEE line; word limits follow |
| `GGA_CODE_KIND` | hostile | controller plays only hostile real-time games (`any` = all) |
| `GGA_ADJUSTS` | 3 | corrections of the written code after the first try; each one sees what the code decided on the recorded pictures (lv/code_write.py) |
| `GGA_PICTURES` | 6 | pictures of the last 30 s the writer looks at (sent with every call of a write) and the code is tested on |
| (trace) | | every 50th policy step, every error / hand-off (first 5) and every `scene.log(text, frame=True, masks={...})` is kept in `policy_trace/` of the run: picture with the masks painted and the numbered objects boxed, `trace.jsonl` with the object table; review offline with `lab/trace_policy.py` |
| `GGA_PROBES` | 2 | probe rounds before the code is written (the model checks its plan on the pixels; 0 = off) |
| `GGA_SCREENS` | 1 | A background call (one job at a time, every `GGA_SCREEN_EVERY` = 4 s, sooner on a big scene change) sorts the screen into playing / menu / death / settings / dialog and appends it to `screens.jsonl` (+ `policies/screen_NNN.jpg`). The newest menu / death / settings / dialog screen is shown to the policy writer next to the current screen, with the order to click its button when the policy sees such a screen. |
| (controller prompt) | always | the policy gets only the picture (`scene.rgb`, `small`, `past_rgb`, `diff`, `color_mask`, `centroid`) and numpy / cv2, and can leave a note for the writer in `scene.state['debug']` |
| `GGA_FAST_RESTART` | 1 | after a death the controller presses the START key itself (3 tries) |
| `GGA_POLICY_EVERY` | 30 | seconds of play before the first write and between two writes (0 = never) |
| `GGA_WAKE_SHARE` | 0.35 | upper limit of the scene-change threshold (share of the screen that jumped between two steps); the threshold itself is learned between 0.12 and this from the game's playing steps and from the jumps before menu / death screens |
| `GGA_SCENE` | 2 | blob finder: `2` merges the colour parts of a sprite into one blob, drops tile patterns, marks what moved and runs about 5x faster at 1600x1000; `1` = the old colour-word finder |
| `GGA_MULTI` | 0 | N earlier screenshots in slow games |
| `GGA_POOL` | set by exp_run | extra test games from the `gga-game-pool` dataset |

## 6. Where we stand

- Best leaderboard score: **0.134** (`grid3_margin_objects`). Differences under ±0.07 on 4 games are noise.
- **Tried on Kaggle, results mixed:** the controller (asteroid up, cavebots down, off_line no change; it dies in 2 to 3 s and the actor restarts it). Fixes since then (fast restart, shorter hold, self-check) are untested.
- **Not tried on Kaggle yet:** playbooks, insights, scratchpad, `GGA_BACK`, multiple looks, the lead-aim and dodge rules.
- **Known weak spots:** the controller picks the wrong colour roles and sometimes aims at HUD text; insights show `confirmed xN` without real checking; the coach can mislabel THREAT.
- **Rules we keep:** no game-specific text in the agent, one change per upload, commit before every upload (`python kaggle_nb/ship.py "message"`), log every run in `experiments/experiments.csv`.

See `DIAGRAM.md` for the older actor/coach/harness diagram.

## 5. Offline lab (`lab/`)

How to write and score controller policies on this PC without Kaggle: layer-by-layer tests (velocity bench with ground truth, perception check, replay on clips, real game on CPU) and the protocol for an agent that writes policies. See [lab/README.md](../lab/README.md); `lv/track.py` is the blob velocity tracker (small fast objects get a velocity, still look-alikes get none).
