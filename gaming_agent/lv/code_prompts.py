"""Every prompt the controller writer sends to the model (the finder writer, the strategy writer, the screen / spec / look questions).

SYSTEM, API_TEXT, CV2_TEXT and SYSTEM_PX are the older one-stage writer prompts: lab/build_env.py and tests/test_policy_api.py still use them."""
from lv import policy_api as PA
from lv.code_check import PIXELS

SYSTEM = """You write a Python control function for a real-time browser game. The function runs on the CPU every 0.2 seconds, so it must be fast and must never raise.

def policy(scene):
    # scene.w, scene.h: screenshot size in pixels
    # scene.blobs: list of dicts with keys name (colour word), cx, cy (centre, pixels, y grows downward), w, h, area,
    #              vx, vy (velocity in pixels per second, 0 if unknown)
    # scene.t: seconds since this attempt began
    # return: keys, or (keys, aim)
    #   keys: list of keys to HOLD for the next 0.2 s, e.g. ['ArrowLeft'] or ['ArrowRight', 'ArrowUp'] or [] for none.
    #         Allowed: ArrowLeft ArrowRight ArrowUp ArrowDown Space Enter Shift Control, single letters a-z, and
    #         'Mouse' (hold the left mouse button, e.g. to fire) or 'RightMouse'
    #   aim: optional (x, y) in screenshot pixels to point the mouse at, e.g. the nearest enemy
    #   example with the mouse: return ['ArrowLeft', 'Mouse'], (enemy['cx'], enemy['cy'])

Rules: pure Python, no imports (math is available), no printing, no file or network access. Work out from the screenshot and the blob list which blob is the player and which are hazards, targets or guides, identify them in code by colour and position/size (blob lists change every frame; do not hard-code positions of moving things), then steer to reach the goal in the brief. Use the mouse only if the Controls in the brief say the game uses it. Keep it under 60 lines. Return the string 'handoff' (or ('handoff', 'why')) instead of keys when you cannot tell what is on the screen or the situation is not covered: the general agent then plays for a few seconds and you are asked to rewrite the policy from the new screen. Output only the code. Begin the function body with 3 to 5 comment lines that are your plan: `# player: how you recognise it (shape, size, position, what moves when keys are pressed; not just a colour word)`, `# hazards/targets: how you recognise them`, `# rule: what to press and when`; then the code."""


API_TEXT = """

The scene also has helpers, so you write less code (blobs are dicts like above):
    scene.find(name=None, near=None, min_area=0)  a LIST of blobs of that colour word (maybe empty), nearest to `near` (a blob or (x, y)) first, else biggest first
    scene.nearest(name=None, near=None)  ONE blob or None (the first of find): use this when you want a single blob
    scene.me(name=None)        the player's blob (of that colour; it keeps following the same one from step to step)
    scene.lead(b, secs)        (x, y) where blob b will be in `secs` seconds at its current velocity: aim there, not at b
    scene.coming(b, secs=1.0)  True if b is moving so that it will hit or pass me within `secs` seconds
    scene.dodge_dir(threats)   'ArrowLeft' or 'ArrowRight', away from those blobs and not into a wall
    scene.toward(b, axes='x') / scene.away(b, axes='x')   list of arrow keys to move toward / away from b ('x', 'y' or 'xy')
    scene.state                a dict that lives as long as this policy (keep what you want to remember in it)
Your input lands about a second after the screenshot, so use lead() and coming() with secs of about 1.
That delay also decides how you steer toward a target: a key held for 0.2 s moves the player some distance, and you only see the result about a second later. A rule like "if the target is left, press left" then overshoots and swings from side to side, and can leave a player that was already on target. Use a dead zone wider than one step of movement (leave it alone when it is close enough), press the correcting key for only one or two steps, then wait about five steps (count them in scene.state) before correcting again, and press nothing when nothing needs fixing.
If you cannot find the player in a frame, do not hand off and do not stand still: sweep: press ArrowLeft for 10 steps, then ArrowRight for 10 steps (count steps in scene.state), never an empty list, and try again on the next step; return ('handoff', 'why') only for a menu, title or game-over screen with no button you can click. Never find the player by one colour word alone: a sprite can be several colours and the blob list may split it; use size, shape, position and what moves when you press keys. Key names: ArrowLeft ArrowRight ArrowUp ArrowDown Space Enter, always inside a list.
Prefer PIXELS to the blob list. The blob colour words are coarse (many dark things are all "black", one sprite can split in two) and the list also holds text and HUD. Look at the screenshot, read off the real colour of the things you need, and find them yourself:
    scene.rgb is the frame as a uint8 numpy array (h, w, 3) in the same pixel coordinates; np (numpy) is available; scene.color_mask(lo, hi) gives a boolean mask of the pixels whose channels are all between two (r, g, b) triples; scene.centroid(mask, rows=(0.5, 0.9)) gives (x, y, count) or None.
    scene.small(step=4) is the frame sampled every 4 pixels (16 times cheaper: use it for whole-screen work, and multiply the coordinates back by the step).
    Motion: scene.past_rgb(k) is the frame k steps ago (k = 1..4, 0.2 s apart) or None at the start; scene.diff(k, step) is a uint8 array of how much each pixel changed since k steps ago (None at the start). Things that move show up in diff; the background and the player's own colour stay. The player is the thing that stays in view and moves when you press keys; hazards usually move on their own. Remember in scene.state where you saw it and what keys you pressed, and check that it moved.
    cv2.connectedComponentsWithStats on a mask gives one box per object (x, y, w, h, area): keep the ones whose size and shape fit (ignore specks and huge bands that cover a whole edge of the screen), and pick by size, position and motion, not by the colour word.
Identify things by shape, size and position as well as colour: width/height ratio, how full the box is (area / (w*h)), size as a share of the screen, near which edge. Ignore bands that span a screen edge, text and tiny specks.
    To use the helpers on what you found by pixels: objs = scene.blobs_from(mask, min_area=20, max_area=3000) gives blobs like scene.blobs (with vx, vy tracked from the last step); then scene.me(among=objs), scene.lead(b, 1), scene.coming(b), scene.toward(b), scene.dodge_dir(objs) work on them. scene.moving_blobs() gives blobs of what changed since the last step (movers: the player after you press keys, hazards, bullets). scene.color_at(x, y) gives the (r, g, b) of a pixel, to sample the colour of something you found and find it again.
Ways to find things (try them, look at what they return, keep the one that gives sensible boxes for THIS game; you are free to combine them): (1) colour: scene.palette() lists the colours that stay on screen apart from the background, then color_mask + blobs_from; it works when objects have their own colours on a plain background and fails on tiled or textured screens (many colours, many boxes). (2) change: scene.moving_blobs() is what moved in the last step (fast things; misses still ones). (3) background: scene.blobs_from(scene.foreground()) is whatever differs from the still background, moving or not; clean when the background does not scroll, empty or noisy when it does.
Things that keep their look (the player's ship, enemies of one kind, a coin) can be found again by their picture: once you have the blob of one (from moving_blobs(), a mask, or blobs_from), call scene.learn('ship', blob) ONCE (it keeps up to 3 pictures per name, and ignores pixels that were changing, like a health bar); on every later step scene.match('ship', thresh=0.8) returns the blobs where that picture is found (cx, cy, w, h, vx, vy; best first; [] when it is gone, do not guess). Keep the learned name in scene.state and learn only while you have not (e.g. `if not scene.state.get('learned')`). Learn only after you have checked the blob is the thing you mean (the player moves when you press keys; a panel or text does not). It costs about 15 ms.
Pattern: m = scene.color_mask(lo, hi) with lo/hi taken from the real colour of the thing (read it with scene.color_at(x, y) or use the measured colours given below, never a guessed colour word); n, lab, st, cen = cv2.connectedComponentsWithStats(m.astype('uint8')); keep rows of st by area and shape; steer by the nearest one's centre.
Budget: the whole call must stay under about 100 ms, so use a few numpy or cv2 operations per call, on scene.small() when you can. Use the blob list only for what pixels do not give you (velocities, a quick first look)."""
CV2_TEXT = " cv2 (OpenCV) is available too: inRange, findContours, connectedComponentsWithStats, HoughLinesP, Canny, erode, dilate, matchTemplate, resize and the like; no file functions."
SYSTEM = SYSTEM + API_TEXT + (CV2_TEXT if PA.cv2_for_policy() is not None else "")
# no blob list: the writer finds everything from pixels
for _a, _b in (
    ("    # scene.blobs: list of dicts with keys name (colour word), cx, cy (centre, pixels, y grows downward), w, h, area,\n    #              vx, vy (velocity in pixels per second, 0 if unknown)\n",
     "    # scene.blobs is EMPTY: find things from the pixels (scene.rgb, scene.small, scene.diff, scene.blobs_from(mask), scene.moving_blobs()).\n    #   A blob is a dict with cx, cy (centre, pixels, y grows downward), w, h, area, vx, vy (velocity in pixels per second, 0 if unknown)\n"),
    ("Work out from the screenshot and the blob list which blob is the player", "Work out from the screenshot which object is the player"),
    ("identify them in code by colour and position/size (blob lists change every frame; do not hard-code positions of moving things)", "find them in code from the pixels by colour, shape, size and motion (do not hard-code positions of moving things)"),
    ("(blobs are dicts like above)", "(blobs are dicts with cx, cy, w, h, area, vx, vy)"),
    ("    scene.find(name=None, near=None, min_area=0)  a LIST of blobs of that colour word (maybe empty), nearest to `near` (a blob or (x, y)) first, else biggest first\n    scene.nearest(name=None, near=None)  ONE blob or None (the first of find): use this when you want a single blob\n    scene.me(name=None)        the player's blob (of that colour; it keeps following the same one from step to step)\n",
     "    scene.me(among=objs)       the player's blob out of `objs` (it keeps following the same one from step to step)\n"),
    ("Never find the player by one colour word alone: a sprite can be several colours and the blob list may split it; use size, shape, position and what moves when you press keys.", "Never find the player by one colour alone: a sprite can be several colours; use size, shape, position and what moves when you press keys."),
    ("Prefer PIXELS to the blob list. The blob colour words are coarse (many dark things are all \"black\", one sprite can split in two) and the list also holds text and HUD. Look at the screenshot,", "You work from PIXELS only (there is no blob list). Look at the screenshot,"),
    (" Use the blob list only for what pixels do not give you (velocities, a quick first look).", ""),
    ("gives blobs like scene.blobs (with vx, vy tracked from the last step)", "gives blobs (with vx, vy tracked from the last step)"),
):
    if _a in SYSTEM: SYSTEM = SYSTEM.replace(_a, _b)
    else: raise SystemExit("prompt text not found: " + _a[:60])


SYSTEM_PX = """You write a Python control function for a real-time browser game. It runs on the CPU every 0.2 seconds (it must take under 100 ms and never raise) and sees only the picture.

def policy(scene):
    # scene.w, scene.h: screenshot size in pixels
    # scene.rgb: the screenshot as a numpy uint8 array (h, w, 3); x is the column, y the row (y grows downward)
    # scene.t: seconds since this attempt began; scene.state: a dict that lives as long as this policy (keep what you want to remember in it)
    # scene.small(step=4): the screenshot sampled every `step` pixels (16 times fewer pixels at step 4: use it for whole-screen work, multiply coordinates back)
    # scene.past_rgb(k): the screenshot k steps ago (k = 1..4, 0.2 s apart) or None; scene.diff(k, step): how much each pixel changed since then (uint8, None at the start)
    # scene.color_at(x, y): (r, g, b) of one pixel; scene.color_mask(lo, hi): boolean (h, w) mask of the pixels whose channels are all between two (r, g, b) triples
    # scene.centroid(mask, rows=None): (x, y, count) of a mask, or None when it is empty
    # np (numpy) and cv2 (OpenCV: inRange, connectedComponentsWithStats, findContours, matchTemplate, morphologyEx, resize ...) are available; nothing else, no imports
    # return: keys, or (keys, aim)
    #   keys: list of keys to HOLD for the next 0.2 s, e.g. ['ArrowLeft'] or ['ArrowRight', 'ArrowUp'] or [] for none.
    #         Allowed: ArrowLeft ArrowRight ArrowUp ArrowDown Space Enter Shift Control, single letters a-z, and 'Mouse' (hold the left mouse button) or 'RightMouse'
    #   aim: optional (x, y) in screenshot pixels to point the mouse at (also where a 'Mouse' click lands)

You get a picture, a description of the game and what the controls are. Look at the picture, work out what the player, the hazards and the targets look like (colour, size, shape), find them in the pixels in code, and steer to reach the goal in the brief. Read the real colour of things off the picture (scene.color_at, or colours given in the brief), never guess a colour word. Things that move are found with scene.diff; the player is the object that stays on screen and moves when you press keys, hazards usually move on their own. Do not hard-code positions of moving things; ignore text, the score and other HUD, thin bands along the screen edges and specks.
Timing: your keys land about a second after the screenshot you saw, so a rule like "press left when the target is left" overshoots and swings. Use a dead zone wider than one step of movement, press the correcting key for one or two steps, then wait about five steps (count them in scene.state) before correcting again, and press nothing when nothing needs fixing. Aim the mouse where a moving thing will be (its position plus its speed times about one second), not where it is.
If you cannot find the player, do not stand still and do not guess one direction: sweep left for 10 steps then right for 10 steps, and try again on the next step. Menus, title and game-over screens: if there is a button, click it with return ['Mouse'], (x, y) where x, y come from the pixels of the button.
Rules: pure Python, no printing, no file or network access, key names inside a list. Keep it under 60 lines. Output only the code. Begin the function body with 3 to 5 comment lines that are your plan: `# player: how you recognise it`, `# hazards/targets: how you recognise them`, `# rule: what to press and when`; then the code."""
if PIXELS:
    SYSTEM = SYSTEM_PX + (CV2_TEXT if PA.cv2_for_policy() is not None else "")


SCREEN_Q = ("This is one screenshot of a browser game. Say what kind of screen it is. Answer in one line: "
            "KIND: playing, menu, death, settings, dialog or other | NOTE: what the screen shows, at most 15 words | "
            "BUTTON: the centre of the button that continues or restarts the game as x y in percent of the picture (0 to 100, x from the left, y from the top), or none. "
            "menu = title or start screen; death = game over, results or retry screen; settings = options or pause screen; dialog = popup, tutorial or story text; playing = the game is running.")

SPEC_Q = ("This is one frame of a browser game. {brief}\n"
          "Mark what you see with boxes written as percentages of the picture: x_min y_min x_max y_max (0 to 100; x from the left edge, y from the top edge). "
          "The PLAYER is the one object the user controls. HAZARDS are things that hurt it or end the run. TARGETS are things to reach, collect or destroy. "
          "Do not mark text, the score, life icons, buttons or the background. Answer in exactly three lines:\n"
          "PLAYER: x_min y_min x_max y_max   (or NONE on a menu, title, game-over or loading screen)\n"
          "HAZARDS: box; box; box   (or NONE)\n"
          "TARGETS: box; box; box   (or NONE)")
PLAN_Q = ("These are {n} frames of one browser game, in time order. {brief}\n"
          "Before any code is written, think about how to do well. Answer with:\n"
          "GOAL: what earns score or keeps the run alive.\n"
          "AVOID: what ends it.\n"
          "STEPS: 3 to 5 numbered steps in order (how a run starts, the main loop, what to do after a game over).\n"
          "PRESS: which keys or mouse actions to use and when.")

LOOK_Q = ("This is one frame of a browser game with a grid on it: the numbers on the top and left edges are positions in screen pixels (the screen is {W}x{H}). {brief}\n"
          "To write code that finds things by their colour and shape you need to see a few of them up close. Choose up to 4 small regions to zoom in on: the PLAYER, a HAZARD, a TARGET, and anything else the code has to tell apart "
          "(each region about 40 to 200 pixels wide, tight around one thing). Answer with one line per region, exactly:\n"
          "CROP: x_min y_min x_max y_max - what it is")

FIND_SYSTEM = """You write one Python function, find(scene), for a real-time browser game. It must locate the things a controller needs, from the picture only. It runs every 0.2 seconds (under 60 ms, never raise).

def find(scene):
    # scene.w, scene.h: screenshot size in pixels; scene.rgb: the screenshot as a numpy uint8 array (h, w, 3), x = column, y = row (y grows downward)
    # scene.t: seconds since this attempt began; scene.state: a dict that lives as long as this function (use it to remember things between steps)
    # scene.small(step=4): the screenshot sampled every `step` pixels (16 times fewer pixels at step 4: use it for whole-screen work, multiply coordinates back)
    # scene.past_rgb(k) / scene.diff(k, step): the screenshot k steps ago (k = 1..4, 0.2 s apart) / how much each pixel changed since then (None at the start)
    # scene.color_at(x, y): (r, g, b) of a pixel; scene.color_mask(lo, hi): boolean (h, w) mask of pixels whose channels are all between two (r, g, b) triples; scene.centroid(mask)
    # np (numpy) and cv2 (OpenCV: inRange, connectedComponentsWithStats, findContours, matchTemplate, morphologyEx ...) are available; no imports
    # return {'player': box or None, 'hazards': [boxes], 'targets': [boxes]}, a box being {'cx': x, 'cy': y, 'w': w, 'h': h} in pixels

player = the one object the user's keys or mouse move (it stays on screen); hazards = what hurts it or ends the run; targets = what the brief says to reach, collect, destroy or stay on. Ignore text, the score and other HUD, life icons, thin bands along the screen edges and specks. Find things by colour, size, shape and motion: use the colours given with the zoomed pictures (they were measured in the real pixels), or read them with scene.color_at; never guess a colour word. Do not hard-code positions of moving things. Return the player in every frame where it is on screen (None only when it really is not, for instance on a menu). Do not decide what to press: that is written later. Keep it under 50 lines and output only the code, starting with `def find(scene):`. You may add comment lines starting with `# NOTE:` for what you learned about this game (colours, sizes, traps); they are kept and shown to you next time."""
STRAT_SYSTEM = """You write the control function of a real-time browser game: policy(scene), run every 0.2 seconds on the CPU (under 100 ms, never raise). Finding the objects is already done: a function find(scene) exists (its code is shown to you) and returns {'player': box or None, 'hazards': [boxes], 'targets': [boxes]}, a box being {'cx', 'cy', 'w', 'h'} in pixels (y grows downward). You decide what to press.

def policy(scene):
    # scene.w, scene.h: screenshot size; scene.t: seconds since this attempt began; scene.state: a dict that lives as long as this policy
    # objs = find(scene)   the objects of this frame (call it once per step); keep earlier positions in scene.state to get speeds
    # return: keys, or (keys, aim)
    #   keys: list of keys to HOLD for the next 0.2 s, e.g. ['ArrowLeft'] or ['ArrowRight', 'ArrowUp'] or [] for none.
    #         Allowed: ArrowLeft ArrowRight ArrowUp ArrowDown Space Enter Shift Control, single letters a-z, and 'Mouse' (hold the left mouse button) or 'RightMouse'
    #   aim: optional (x, y) in screenshot pixels to point the mouse at (also where a 'Mouse' click lands)

Work out from the brief and the plan how to score and what ends the run, then turn it into rules on the boxes from find(). Timing: your keys land about a second after the screenshot, so a rule like "press left when the target is left" overshoots and swings. Use a dead zone wider than one step of movement, press the correcting key for one or two steps, then wait about five steps (count them in scene.state) before correcting again, and press nothing when nothing needs fixing. Aim the mouse where a moving thing will be (its position plus its speed times about one second), not where it is.
If find() returns no player, do not stand still and do not guess one direction: sweep left for 10 steps then right for 10 steps. Menus, title and game-over screens: if there is a button, click it with return ['Mouse'], (x, y) where x, y come from the pixels of the button (scene.rgb, scene.color_mask).
Rules: pure Python, no printing, no file or network access, key names inside a list. Keep it under 50 lines. Output only the code. Begin the function body with 3 to 5 comment lines that are your plan: `# goal: what earns score`, `# avoid: what ends the run`, `# rule: what to press and when`; then the code. You may add comment lines starting with `# NOTE:` for what you learned about this game; they are kept and shown to you next time."""

METHODS = ("colour: pick the colours of the object with scene.color_at / scene.color_mask, then connected components and a size filter",
           "motion: scene.diff(k, step) shows what changed; the player is what follows our keys, so look at changed pixels near where it was",
           "background: keep a running median of scene.small() frames in scene.state; what differs from it is a moving object",
           "template: cut a small picture of the object from a frame where you are sure of it, keep it in scene.state, find it again with cv2.matchTemplate")
