# The system today (2026-12-14)

One offline agent plays every browser game from screenshots. Two kinds of players share the work:

- **General agent** (`agent_lv.py`): a fast **actor** and a slow **coach**. Plays every game.
- **Controller** (`agent_code.py`): the model writes a small Python program that steers at 5 steps per second. Used only in *hostile real-time* games (standing still gets you hurt). The general agent still plays menus, restarts and anything the program cannot handle.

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
| Controller | `agent_code.py`, `lv/policy_api.py`, `lv/scene2.py` | Model writes `policy(scene)`. `scene` has blobs, helpers (`lead`, `coming`, `dodge_dir`...), raw pixels (`rgb`, `np`, limited `cv2`). Rewritten every 30 s. |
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
    "GGA_WAKE": "1",                # controller gives the screen to the general agent on a scene change or a handoff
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
| `GGA_CODE_BLOBS` | 0 | 0: the controller writer gets no colour-word blob list (`scene.blobs` empty, pixels only: masks, cv2, `blobs_from`, `moving_blobs`); 1: old blob list |
| `GGA_SPEC` | 1 | before the code the model marks player/hazards/targets on 5 recorded frames and writes a plan (lv/spec.py); a new policy is graded on them (player >= 75% of frames, objects >= 50%) and told what it missed for up to 3 tries; the test cases only advise: when the tries run out the policy that came closest is still installed (log `[spec unresolved ... using the best policy anyway]`), it never counts as a failed write. A policy that does not compile or crashes is still rejected. 0 = older review |
| `GGA_SCREENS` | 1 | A background call (one job at a time, every `GGA_SCREEN_EVERY` = 4 s, sooner on a big scene change) sorts the screen into playing / menu / death / settings / dialog and appends it to `screens.jsonl` (+ `policies/screen_NNN.jpg`). The newest menu / death / settings / dialog screen is shown to the policy writer next to the current screen, with the order to click its button when the policy sees such a screen. |
| `GGA_COMMIT_S` | 0 (off; 30 made the policy sit on game-over screens) | A policy keeps the screen for this many game seconds from its first step (and again for each new policy): no wake event, no lost-player gate, no watchdog hand-over in that window, so it gets a fair try. 0 = off. The attempt ending, a policy error and the idle rewrite still apply. |
| `GGA_WATCHDOG` / `GGA_WATCH_EVERY` | 0 / 15 | while the controller plays, a background model call looks at the screenshot every 15 s and answers PLAYING or STUCK (menu, game over, dialog); STUCK: the general agent plays and looks again every 5 s until it says PLAYING |
| (controller prompt) | always | the policy-writing prompt prefers pixels (colour masks, `cv2.connectedComponentsWithStats`, `scene.small()`) to the colour-word blob list, and the policy can see the 4 frames before the current one: `scene.past_rgb(k)`, `scene.diff(k, step)` (motion), k = 1..4 |
| `GGA_REVIEW` | 0 | perception review: a new policy must also record `scene.state['seen']` (player, hazards, targets); plain numbers check it (player found, not a background band, does not jump), then the model looks at those boxes drawn on 4 recorded frames and says OK or BAD (saved as `policies/review_*.jpg`); BAD sends it back, on the last try the policy is used anyway; while it plays, a policy that records no player for 10 steps in a row (2 s) gives the screen to the general agent (menus, game over) until it sees the player again |
| `GGA_FAST_RESTART` | 1 | after a death the controller presses the START key itself (3 tries) |
| `GGA_WAKE_HOLD_S` / `GGA_WAKE_HANDOFF_HOLD_S` | 2 / 1 | seconds the general agent plays after a wake event |
| `GGA_POLICY_EVERY` | 30 | seconds between controller rewrites |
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
