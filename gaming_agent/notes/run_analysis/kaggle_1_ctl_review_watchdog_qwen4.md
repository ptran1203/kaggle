# ctl_review_watchdog_qwen4 (code c56c505, 5 min x 4 games, run 101) — mean 0.162

Scores (raw): asteroid 0.137 (790), blarglike 0.001 (2), cavebots 0.437 (262), off_line 0.072 (56).
Previous run 100 (inkling, ctl_review_all): 0.144 (0.181 / 0.002 / 0.282 / 0.111). Differences are inside the +-0.07 noise; no gain shown.
The Kaggle notebook did run c56c505 (the dataset update worked); NameError from the old exec bug is gone.

## Causes, ranked
1. The writer model does not follow the perception rules, so reviews fail and the policy is used anyway.
   - Every game: "review unresolved after 3 tries, using the policy anyway" ("found a player in only 0 of 40 scenes").
   - asteroid policy_21: `'green' in b['name'] and cy < 100 and |cx - w/2| < 200` = colour word + a guessed top-centre position (the ship is at the left edge). Falls to `('handoff', 'cannot find player ship')`: 364 of 639 decision ticks were `none`.
   - cavebots policy_21: "Core" picked by `cx < 400, 200 < cy < 400` + size; else handoff. Every accepted policy ends in handoff when its first lookup fails.
   - blarglike: no working policy for the first 2 attempts; later ones hand off ("cannot find player").
2. off_line: 13 attempts survive 2-5 s (idle survives ~8.6 s, first attempt 38 s was idle). The policies steer into the orange squares: worse than doing nothing. Reviewer said BAD 3 times, policy used anyway.
3. "using the policy anyway" after a failed review is the plumbing flaw: a policy known to find no player is installed and replaces the general agent's play.

## Not the problem
- Dataset/code version (printed c56c505), policy compile (no NameError), latency, scene2 speed.
- Pace classifier shows `unknown` 4/4 but GGA_CODE_KIND=any bypasses the gate here.

## Next experiments (one change each)
- After a failed review do not install the policy: keep the general agent playing (or the last accepted policy), and retry on the next wake.
- Make a handoff policy count as failed (it already returns the same output for all scenes); do not accept it after the tries run out.
- Let the writer see the first frame with the model's own player guess drawn before it codes (perception check on a picture, not only on numbers).
