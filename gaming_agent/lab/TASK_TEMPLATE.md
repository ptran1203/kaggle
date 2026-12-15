# Task: write a control policy for a real-time browser game

You play the role of the language model in a game-playing pipeline that writes a small Python function `policy(scene)` for a game it has never seen.
Work only inside the repo folder given to you; no network, no GPU. You cannot play the game while writing; you have recorded frames (640x400, 5 per second) and offline checks.

Files (made by `python lab/build_env.py`, see lab/README.md): `lab/env/system_prompt.txt` (your spec: API, rules, keys), `lab/env/games/<game>/prompt.txt` (brief, controls, blob list of one frame),
`first_frame.jpg`, `clips/<clip>/<tick>.jpg` (0.2 s apart). Save policies under `lab/policies/<game>/`, one file per version, never overwrite.

Procedure:
1. ONE SHOT: read system_prompt.txt, prompt.txt and first_frame.jpg and save `policy_v1.py` straight away; do not open clips or run anything before that.
2. SELF-CHECK: `python lab/check_policy.py check <game> <policy>`; if it fails, save the fix as policy_v1b.py and say what the checker told you.
3. PERCEIVE: write a small file that defines `perceive(scene)` returning `{'player': box or None, 'hazards': [...], 'targets': [...]}` (box = {'cx','cy','w','h'} or (x, y)) using the same detection code your policy uses; `python lab/check_policy.py perceive <game> <file> [--clips dev1,dev3]` draws the boxes on frames and prints sanity numbers. Look at the image. Fix wrong boxes before touching the rules. Frames in `games/<game>/live/` come from the real game (same pixels the live agent sees): check the same detection on them too.
4. IMPROVE: up to 4 rounds, v2, v3, ...; judge by the frames, then `python lab/run_lab.py --game <game> --policy <file> --minutes 3` against the idle baseline. Copy the best to policy_final.py.
5. REPORT (under 400 words): one line per version, the numbers, what you assume about the game, what you could not verify, any problem with the task, harness or spec.

Do not use the held-out clips (`lab/holdout`); they are the final score.
