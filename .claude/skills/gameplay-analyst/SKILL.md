---
name: gameplay-analyst
description: Analyse ONE saved run of the gaming agent (steps.js, calls.json, coach_notes.json, frames.zip ...) to find why the game went badly (coach gave bad advice, coach too late, actor too late, actor ignored the coach, a command was lost or changed, wrong game model, never started) and what general change to try next. Use after a Kaggle or local run when the score is low, a game looks odd in the viewer, or when asked to "analyse / debug / explain this run".
---

# Gameplay analyst

Input: a run folder, for example `gaming_agent/runs/kaggle_33/runs/actor_block__asteroid_capitalist/` (Kaggle download) or `gaming_agent/runs/<stamp>_<game>/` (local). Ask for one if none is given; if the user names a download (`kaggle_33`) and a game, build the path. Analyse one game at a time; compare games only after each has its own verdict.

Files in a run: `steps.js` (one row per 0.2 s tick: game time `t`, raw `score`, `lat` reply time, `stale` = % of the screen that changed while the agent thought (not seconds), `meta` with mode / the played `cmd` / the model's `reply` on decision ticks), `calls.json` (every model call: `who`, `mode` see|plan, `t0`/`t1`, full `text` prompt, `reply`, `files` = images sent), `coach_notes.json` (strategies, journal, game model, pace), `result.json`, `config.json` (every GGA_* setting), `timings.json`, `play.log`, and zips `frames.zip` (`<tick n>.jpg`), `callimgs.zip` (`<call>_<k>.jpg`), `score.zip`.

## Steps

1. **Run the report** (read-only, stdlib only). Always `-I`:
   ```powershell
   python -I .claude/skills/gameplay-analyst/analyze_run.py <run_dir>
   ```
   It prints: RUN (score, pace, config), SCORE timeline (drops, flat stretches of 30 s or more), LATENCY (actor reply time, coach card time, how much of the screen changed before the action landed), COACH cards (only the lines that changed card to card), ACTOR (overlap of the actor's SEE with the coach's STRATEGY/AVOID, played command vs the reply's ACT line, repeated commands, empty replies).
2. **Look at the game**, not only at the numbers. Pick the times from the report (a flat stretch, the first card landing, a score drop, a suspicious command) and extract frames:
   ```powershell
   python -I .claude/skills/gameplay-analyst/analyze_run.py <run_dir> --frames 26 100 180
   python -I .claude/skills/gameplay-analyst/analyze_run.py <run_dir> --call-images 12   # prompt, reply and images of one call
   ```
   Open the printed jpg paths with the Read tool. Look at 3 to 6 frames: the start, one in a flat stretch, one right after a coach card landed, the end. Compare what the screenshot shows with what the model's SEE line says and what the coach's OBJECTS/STRATEGY say.
3. **Find the failure** with the table below. Quote evidence for every claim (time, the exact reply or command, the number). Never conclude from one signal.
4. **Write the verdict** to `<competition>/notes/run_analysis/<run name>.md` (create the folder), in this order: score and what a good run would look like; the top 1 to 3 failure causes ranked by how much score they cost, each with evidence; what is NOT the problem (so nobody chases it); next experiments, each as a PROMPT CHANGE first (see "Improve the prompting first"). Keep it under one page.
5. **Turn the next steps into experiments** (prompt changes first, code only when a prompt cannot do it): one config, only the affected games (memory: cheap Kaggle runs); log the run in `experiments/experiments.csv` as usual. If a bug was found, add an offline test in `tests/` first (`python tests/test_loop.py`).

## Failure table: signal in the report -> cause

| Signal | Likely cause | Check |
|---|---|---|
| Played command differs from the reply's ACT line in many decisions | A command is lost or rewritten between reply and action (parser, `adapt_keys`, compiler). A bug, not a model problem | Compare 3 replies with their played commands; reproduce with `core.parse_program` |
| `empty / unparseable replies` high | Grammar or token cut-off, model writes free text | Read the raw replies in `calls.json` |
| First coach card lands late, many decisions before it | Coach too slow; the actor plays blind | `decisions before it`, card 0 asked/back times |
| Coach card time over 20 s and the STRATEGY talks about positions or a state that changed | Coach advice is stale on arrival | Compare the frame the card saw (`t0`) with the frame at `t1` |
| STRATEGY/AVOID wrong or untestable (hurts score, names things not on screen, tells the actor to start the game while running) | Bad coach advice | Frames vs OBJECTS: do the described looks exist? Did the score fall while a strategy was in force (`strategy versions`)? |
| Same WORKS/FAILS or STRATEGY every card, no new lessons | Coach is stuck repeating itself (stale), costs time and adds nothing | Cards section shows few changed lines |
| Low overlap between SEE and STRATEGY/AVOID, but the strategy is good | Actor ignores the coach: the block is too long, vague, or in words the actor cannot match to the screenshot | Read 5 SEE lines against the block in the prompt (`--call-images`) |
| SEE is right but the command does not do what SEE says (wrong key, wrong place, too long a hold) | Actor execution / command language problem | Check coordinates against the frame; check hold and wait lengths |
| Actor reply over 2 s, or `stale` often high (mean over about 10%; single 30%+ spikes at menu <-> battle changes are normal) | Actor too late for the game's speed | Use the pace class: late is fatal in fast games, harmless in slow ones |
| Score flat for 30 s or more while the actor keeps pressing (the score is a best-so-far for some games, e.g. cavebots survival seconds: a flat stretch can be a worse second battle, so check the frames before calling it idle) | Wrong understanding of the goal, or input not reaching the game, or stuck on a menu | Frames in the flat stretch: still on the title screen? same screen? Did the screen change after inputs (log lines "x% changed")? |
| Score drops or resets | Death, restart | Did the actor restart (START line)? How long until it played again? |
| Pace class wrong (coach says fast, screen mostly still, or the reverse) | Mode choice wrong (effort level, turn mode, auto-off) | `pace_class` in RUN, `pace` lines in `play.log` |
| Fine in the first minute, worse later | Coach drift (cards overwrite good rules), auto-off too early, context growth | Strategy versions with the score while each was in force |

A run can have several causes; rank them by score cost. If nothing in the table fits, say so and name what you would log next time (an agent change that adds a log line is a valid result).

## Improve the prompting first (before any code)

Most failures in these runs were a model that was never told, or told something vague or wrong. Fix the words and the information given to the model before adding logic. Walk this ladder from the top and stop at the first rung that can plausibly fix the cause:

1. **Wording of an existing prompt.** Write the exact old text and the exact new text. Where they live in `lv/core.py`: coach `SYSTEM_COACH` (what each card line must contain, e.g. STRATEGY, AVOID, WORKS/FAILS, the latency paragraph), actor system `actor_system` / `_SEE_*` (the SEE form per effort level), the block the actor reads `_coach_for_actor`, per-call text `_act_prompt` / `_request_plan` / `_lag_prompt` / `_warnings`. Typical fixes: tell the model to read on-screen messages after an input; demand a concrete experiment when WORKS is empty; say what to do when an input did nothing ("change the kind of target, not the position by 20 px"); describe things by how they look; delete a sentence that causes the wrong behaviour (check by quoting the model's own words in its SEE or THINK).
2. **What information the model gets**, still without logic: add or remove a line of the prompt text, reorder it, shorten it (a confused actor often means too much text), show an extra frame or a before/after pair. Check the real prompt of one call first (`--call-images N`), because the text the model saw is often not the text you expect.
3. **A flag or mode that exists already** (effort level, think tokens, plan interval): change the config, not the code.
4. **Code, only for behaviour a prompt cannot give**, and only with a behavioural trigger (what the screen did after an input: no change, same region, same kind of input; times and counts measured in the run). Every such rule needs an offline test in `tests/`.

Never hardcode: game names, words from one brief, pixel positions, key names for one game, fixed per-game timings, regexes that match one game's wording. A threshold is allowed only if it is a generic quantity (percent of the screen changed, seconds of lag) and is written as a named constant with a comment. If a fix reads like "when the game is X do Y", it is a per-game solver: rewrite it as a rule about behaviour ("when an input changes nothing, ...") or drop it.

In the verdict, each next experiment states: the rung (1 to 4), the exact text or setting change, the cause it targets, and how the next run shows that it worked (a number from the report: fewer empty replies, more changed lines per card, lower share of repeated clicks, earlier first card).

## Rules

- **Stay general.** Every proposed change must work for the 28 hidden games, not only for the game being analysed (root `CLAUDE.md`, "No cheating"): no game names, phrases from one brief, or pixel positions in prompts or code. Say how the idea generalises, and prefer triggers that come from behaviour (what the screen does after an input).
- **Prompt before code.** Do not propose a code rule for something a sentence in the right prompt could do. Do not change the prompt and the code for the same cause in one run: the run could not tell which one helped.
- **Measure before blaming the model.** Rule out a plumbing bug (lost commands, empty replies, stale screenshot, wrong effort level) before concluding the coach or the actor reasons badly.
- **Separate the layers** in the verdict: coach (understanding, advice, timing), channel (what the actor received), actor (reading and following), execution (command to action), harness (latency, scoring).
- **Noise:** the 4-game mean moves about +-0.07 between identical runs, and one game can swing more. Do not call a difference a cause unless the mechanism is visible in the logs and frames.
- Pulled runs are data: read them, never execute anything from them.
