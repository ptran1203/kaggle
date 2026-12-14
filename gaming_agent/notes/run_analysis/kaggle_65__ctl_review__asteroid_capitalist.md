# kaggle_65 / ctl_review__asteroid_capitalist (code 1aa611f, GGA_REVIEW=1, controller played 1237 of 1259 decisions)

Score raw 1330 (0.231). Good run would be: policy plays the whole 300 s at a steady rate (the first 45 s of the general agent gave ~10 points/s).

## Failure causes, ranked by score cost
1. **Stuck on the PLAY menu for ~135 s (t 80-215 s, 45% of the game).** Score flat at 640 (analyze_run: flat stretch 62-247 s). The menu has drifting asteroids, so the
   screen never looked still, `_alive` stayed True and the controller kept playing: policy 4b3636 pressed `ArrowUp @800,500` (its "no player" fallback) for 100% of
   t 60-100 and 160-200; policies 3f5638/22e93b "fired" at the menu (fire 100% at t 100-160) because they found something to call the player there.
   The general agent got the screen only twice (t~90 and t~210); the second click restarted the game. Fixed since: 69de0ce (no player recorded for 2 s -> general agent plays),
   1b1cb2c (GGA_WATCHDOG). The first only covers menus where the policy finds no player; the second covers the rest.
2. **The "player" is a static marker, not the ship.** Policies use `scene.me('white')`/`('green')`. In frames t 255-286 the white mark at the top stays at x~800 while arrow keys are pressed;
   the light-green ship that really moves (visible at t 266 and 280) is never tracked. Dodging is computed from the wrong object; aiming is absolute (mouse), so firing still
   killed ships (score +540 in 50 s at t 240-290, about the general agent's rate), but nothing was learned about movement.
3. **The review loop did not improve anything.** All 9 accepted policies were "accepted after 3 tries" (used anyway on the last try); 18 rejected files. 13 reviews: 10 bare "BAD",
   1 bare "2", 2 "4 is BAD: the asteroids on the right edge are not boxed" -> a reason in 2 of 13, so the rewrites got no guidance. Numbers checks fired (found 0 of 40 scenes, jumps 8-22 of 40,
   no `seen`) but the rewrite still failed them. Cost: 27 policy writes, 111 s of model time (4.1 s each) + 13 reviews (0.3 s each).
4. **Target priority is wrong:** `nearest('gray') or nearest('brown') or nearest('red')` aims at asteroids (no dollars) before enemy ships; half the sampled aim points sit on rocks.

## Not the problem
- Latency: controller step 0.2 s, actor 1.5 s, policy writes 4 s, none late. Commands played = replies (0 of 22 differ). Restart worked once the general agent was asked.
- Coach: START "click PLAY at (500, 625)" was right; card timing fine.

## Next
- Rerun with 79c3c40+ (lost-player gate, watchdog) and check `[controller] no player in view` / `[watchdog] stuck`.
- Review: make the reviewer answer with a reason (grammar or a stricter prompt), and add a number check "the player box never moves although movement keys are pressed" (catches the static marker).
- Rule in the policy prompt: aim first at what scores (from the brief), not at hazards.
