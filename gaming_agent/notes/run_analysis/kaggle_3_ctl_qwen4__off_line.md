# kaggle_3 / ctl_qwen4 / off_line (code 7606e6f, qwen4, 5 min)

**Score:** raw best 46 (0.059). 46 was reached by the general agent in its first attempt (33.6 s) and never beaten. Earlier runs of this game reached raw 87 (run 100). A good run here: stay on the green line for the whole 5 min and pick up blue squares.

## What went wrong (ranked)
1. **The controller hardly played.** 93 of 1500 ticks were `code` (6%), 159 were `restart` (Space presses / waits), the rest the general agent. The alive check needs at least 2 of the last 4 steps with a mean grey change above 0.35 on an 80x50 picture. This game is a small arena on a plain background: on the saved frames the share of steps over 0.35 is 7% and the agent-style "moving" flag is true in 3% of the steps, while the screen ledger calls 71% of the frames "playing". So the agent believed the game was dead most of the time, pressed Space, and attempts were logged as 4.8-7.6 s.
2. **The one policy was wrong.** It returns `['Space']` whenever any pixel in a blue range exists (it meant "title screen"), but the player and the pickups are blue too, so it pressed Space on all 6 test pictures. The report showed `keys ['Space']` on every picture plus the note "the output is the same on every picture"; the three corrections kept the same logic.
3. **Only one write in 300 s** (40.6 s long: plan 5.7 s, code and corrections ~35 s). The timer counts seconds of *alive* play, which is small because of cause 1 (it was due again only after 30 more alive seconds).

## Not the problem
- Latency (actor mean 0.9 s, stale 0.6%), empty replies (0), played command vs reply (0 of 246 differ).
- The plan text (it described the game correctly: line, orange hazards, blue pickups). It had been cut at 320 tokens in this build (fixed in f05f179).
- Wake: no scene-change wake fired.

## Next experiments (one cause each)
- Alive check (code, behavioural trigger): let a fresh "playing" record from the screen ledger keep the game alive, as the ledger already can stop it. Measure: share of `code` ticks and number of writes in the next run.
- Writer feedback (prompt/report): show in the test report what the code found (the model never used `scene.state['debug']`), and treat "same output on all pictures" as a problem when the output is a single key that is not held by design. Measure: the next policy reacts (different outputs across pictures).
