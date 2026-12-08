# kaggle_35 (coach_write_prompt, run 074): mean 0.117

off_line 0.065 (073: 0.119), asteroid 0.186 (0.181), blarglike 0.003 (0.006), cavebots 0.215 (0.337). Noise on the mean is about +-0.07, so the drop is not proof of harm, but the logs show three defects in the new mechanics.

## Failure causes (ranked by what they cost)
1. **The actor does not follow the coach's main rule, and the coach cannot see it.** off_line: coach FAILS/AVOID say "long holds cause every death, use 100-300 ms". Played: 70 of 413 holds were >= 2 s (e.g. `tap Space; wait 400; hold ArrowUp 200; hold ArrowRight 3000` right after a restart; 120 s: `hold ArrowLeft 700; ...; hold ArrowUp 3000`). The score stayed at the first life's 51 from 28 s to the end; each later life died in a few seconds (score 2-4). HOW YOUR BRIEF WAS USED only samples "no visible change" results, so it never shows the 3000 ms habit.
2. **The brief changes on nearly every card, so the per-version review has no data.** Versions in 300 s: off_line 28, asteroid 24, blarglike 21, cavebots 12 (OBJECTS/GAME are reworded each card). The block compares the last two versions with ~5 decisions each.
3. **The SEE template is copied literally.** `(x,y)` appears as text in 82 of 194 off_line SEE lines and 49 of 133 asteroid lines ("green vertical line center (x,y)"). Where the numbers are real the player position is unstable in asteroid (185,255 -> 985,250 -> 40,40 within 25 s), so the coordinates are often wrong.

## Not the problem
- Plumbing: 0 of 204 played commands differ from the reply; no empty replies.
- Direction words: no compass words in the SEE lines read.
- Latency: actor 1.3-2.0 s, coach card 19-27 s (same as before).

## Next (prompt first)
- SEE form without placeholders: ask for the two numbers directly ("the player at 500,520"), no `(x,y)` pattern to copy.
- Version the brief by its rule lines only (HOW TO PLAY, START, STRATEGY, AVOID); show whole-run numbers when a version is short.
- Add "MOST USED INPUTS" to the coach input: top command shapes with count, share, and average change, so a rule the actor breaks (long holds) is visible. Generic, no game words.
- Check cavebots 113-218 s (repeated clicks on dug tiles after the coach said so) and blarglike (one tap per ~2 s) in the next pass.
