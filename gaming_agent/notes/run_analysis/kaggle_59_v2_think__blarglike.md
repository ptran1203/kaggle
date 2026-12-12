# kaggle_59 blarglike (config v2_think, v1 agent: free-text SEE, mode act) - score 0.0 (raw 1)

Good run: reach the stairs (blue page icon, mid-map) several times; score = floor x nutrients. Raw stayed 1 all 300 s.

## Failure causes (ranked)
1. Actor misreads the screen. SEE says "stairs at right edge (850,270)" for ~100 decisions (15-110 s). That spot is the player's own yellow box, top-right dead end. The real stairs (blue page icon, mid-map, about (400,208) in the 640x400 frame) is never named. Evidence: frames t=40 (player top-right, battery 30/50) and t=85 (battery 0/50); 60+ consecutive "tap ArrowRight" into a wall.
2. Battery runs out each life (about 50 presses, bumps cost too). 0/50 at 85 s; first R at 111.8 s; a second death by ~200 s (battery 0 again, frame t=200); R again only at 272-274 s. About 25 s of pressing arrows on a dead screen after each death.
3. Coach adds nothing to location: cards come 39-44 s after the screen they saw, in a turn-based game; text is generic (walk to batteries/stairs); player-vs-SEE overlap 8%. Card 0 has no object positions. Coach never says which icon is the player or the stairs.

## Not the problem
Replies/commands: 1 of 268 played commands differs from ACT; 0 empty replies. Latency 0.8 s per decision is fine for a turn-based game. Start screen is passed (Space at t=0).

## Next (general, no game names)
- Make the actor name the player and the goal by icon appearance first (first-frame "who am I" check), and have the harness flag when SEE's target coordinate is the player's own position or the same key repeats with the picture unchanged.
- Treat a repeated key with a near-identical picture as a wall bump: stop after 2, try another direction (the v1 repeat guard exists for 3 identical commands in v2 only).
- Detect a dead screen (stats text unchanged, keys ignored) and press restart key from the game card sooner than 25 s.
