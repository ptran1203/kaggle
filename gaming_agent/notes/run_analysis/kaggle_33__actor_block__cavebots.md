# kaggle_33 / actor_block / cavebots (analysed 2026-12-06)

**Score 0.205** (raw 123 s: best of 3 battles; lengths about 90 s, 120 s and a third that was still running at 300 s). Score = seconds the Core survives in one battle, up to 600 s. A good run keeps the Core alive for minutes by building defences.

## Causes, ranked by cost

1. **Bad coach advice: it points the digging the wrong way (coach).** Every STRATEGY from card 1 on says "dig out toward the east (left-click blocks next to open ground along the corridor)". In the frame at 30 s the east end of the tunnel is the sandy border strip, and the screen already shows the game's own answer: "Error: can't dig here" and the tooltip "Outer block (indestructible)". East of it is open grass where the mutants walk. The dark rock above and below the tunnel is untouched in every frame I looked at (30 s, 47 s, 100 s, 175 s). The coach does know digging matters (card 0 NEXT "begin digging", the brief says so) and later writes FAILS "clicking the sandy border does nothing" (card 3, 131 s), but it keeps "dig east" in the STRATEGY for all 9 cards and never says where digging works or what it gives (it read the coloured blocks as "building spots or resources" in its thinking, then dropped the question). Iron and Stone stay 0 in all frames.
2. **The actor follows the bad advice and loops (execution).** 241 of 277 clicks hit y 500-540 and 231 hit x 320-530: the border strip and the tunnel row. Only 5 key commands in the whole run, all `q` before 55 s, so it never built again. The prompt's WARNING lists the inputs that "did nothing", but the actor only shifts the numbers by about 20 px and clicks the same row again. Its SEE keeps saying "keep digging east". It obeys the coach, so fixing the loop alone would not have helped: it would also have needed a better idea.
3. **Nobody reads the game's own messages.** The error and tooltip text that appears after the click is the cheapest lesson in the run, and it is on screen from 30 s. It only shows up in a SEE line at 234 s, on the defeat screen.
4. **Coach lessons arrive about 30 s late** (cards take 31 s, card 0 back at 33 s after 12 blind decisions; the defeat lesson at 267 s).
5. **Probable, not confirmed:** `rclick 520 520` (66 right-clicks, many from 143 s on) moved the Core out into the grass; the frames at 100 s and 175 s show it outside the tunnel, HP 44% at 100 s.

## Not the problem
- Actor latency: 1.7 s mean (p90 1.9 s); pace "fast" is plausible (the screen changes all the time).
- Lost commands: the played command equals the reply's ACT line, apart from 13 replies (8%) that were prose without coordinates (`act+empty`, played `continue`). Small, but worth a look.
- Restarts: after each defeat it clicked OK and PLAY within 2-10 s.
- `stale` peaks (70-75%) are menu <-> battle screen changes, not old screenshots.

## Next experiments (prompt changes first; one config, cavebots + one more game)
1. **Rung 1, SYSTEM_COACH (STRATEGY and FAILS wording):** add "On-screen messages that appear after an input (errors, hints, tooltips) say why it worked or failed: put their meaning into FAILS or WORKS, and never keep a STRATEGY step that a message said is not allowed." Targets causes 1 and 3. Shows it worked if: a FAILS line quoting the error appears within 1-2 cards and the "dig east" step disappears from STRATEGY.
2. **Rung 1, SYSTEM_COACH (when WORKS is empty):** "If WORKS has been empty for two cards, the STRATEGY must name one experiment that changes the KIND of target (not the position), then say what to look at to judge it." Targets cause 1 and 2. Shows: STRATEGY text changes between cards; the actor's clicks spread over more than one region.
3. **Rung 1, actor WARNING text (`_warnings`):** say what to do when inputs did nothing: "do not repeat or shift this input; pick a different kind of target or a control you have not used yet (CONTROLS lists them)". Targets cause 2 with a sentence, no logic. Shows: share of clicks in the most-clicked 100 px region drops (today 231 of 277).
4. **Rung 3, config:** `GGA_COACH_THINK=0.3` (about 512 tokens) for cards in about 15 s. Run it separately from 1-3.
5. **Rung 4 only if 1-3 do not break the loop:** a behavioural loop breaker (4+ decisions, under X% screen change, same kind of input in the same region) that adds the unused control kinds to the prompt. Needs a test first.
