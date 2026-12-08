# kaggle_34 / defaults_1206b (row 073, analysed 2026-12-06)

Mean 0.160 (off_line 0.119, asteroid 0.181, blarglike 0.006, cavebots 0.337). Previous: 072 actor_block 0.121, 071 lag_text_on 0.131. Noise +-0.07: the mean alone proves nothing; the cavebots mechanism below is visible in the logs.

## Confound to keep in mind
`config.json` shows the coach thinking setting changed between kaggle_33 and kaggle_34: `GGA_COACH_THINK` 0.7 -> 5 and `GGA_COACH_THINK_TOKENS` 1024 -> 768 (the defaults in `lv/backend.py` were edited by the project owner, not by the prompt work). Coach cards also got faster (cavebots 31 s -> 27 s, asteroid 23 s, off_line 18 s). So the gains cannot be credited to the prompt rewrite alone. `GGA_NOTES` was 0 in this run (no decision log, no strategy versions).

## What worked (one run, so a hypothesis)
- **cavebots 0.205 -> 0.337 (one battle of 202 s, was 123 s).** The coach's STRATEGY changed from "dig east" to "hover the coloured blocks in the tunnel and press Q/W/E/R to build; dig dark blocks next to open ground". The actor then used `move` + `tap q/w` (99 key commands, was 5; 181 `move` commands) instead of clicking the border strip. It matches the two coach rules added today (read on-screen messages, test a different kind of target when WORKS is empty), but I cannot separate them from the coach rewrite as a whole.
- asteroid: mouse holds are now played (the 50 of 153 "differences" left are prose replies and the 3 s clamp); score 0.160 -> 0.181, flat after 100 s at 1040 (best-so-far, not necessarily idle).

## What failed
1. **blarglike (0.006, was 0.008): the coach's advice cannot be carried out.** From card 2 on, FAILS says "presses made while a step is still animating are ignored; wait for the step to finish before pressing again", and STRATEGY ends with "wait for each step to finish". The turn-based grammar gives the actor `tap` only (no `wait`/`continue`), so it can only tap every ~1.2 s. Its SEE lines repeat "wait for the step to finish" and then tap anyway. Score stuck at 6 from 65 s to 300 s; 15 `tap ArrowRight` in a row, left/right oscillation, and the stairs position flips between "left" and "right" in consecutive SEE lines. Cause layer: channel / execution (action space vs advice), not perception.
2. **The Options step is mostly boilerplate in blarglike.** Many SEE lines read "ArrowRight is free toward the stairs..." while the player is mid-animation or the key was just ignored: the model fills the list without checking. No evidence yet that it helps.
3. **Coach cards still land 18-27 s late** (asteroid 23 s, cavebots 27 s, blarglike 22 s, off_line 18 s); first card back at 25-38 s after 11-13 blind decisions in each game.
4. **Light plumbing issues:** 7 off_line / ~9 blarglike decisions are prose replies; one reply "hold ArrowUp 60000 until the run ends or I see a change" was played as `hold ArrowUp+i+ArrowLeft 3000` (free-text words parsed as keys).

## Not the problem
Actor latency (1.2-1.7 s), lost commands, restarts after a defeat, the SEE/coach overlap (about 20% in all games, unchanged).

## Next experiments (prompt first)
1. Turn-based games: let the actor use `wait MS` again (one change to `restrict(..., turn=True)`), or tell the coach in its prompt that the player in turn-based games can only tap, so lessons must be about which key to tap, not about waiting. Decide which by reading the grammar: if input during an animation is really ignored, the wait command is the fix.
2. Options step: only keep it if a run shows blocked inputs chosen less often; otherwise remove (it costs tokens).
3. Coach latency (18-27 s): try `GGA_COACH_THINK=0.3`, separate run.
