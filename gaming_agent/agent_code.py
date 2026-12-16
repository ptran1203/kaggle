"""Prototype: the model WRITES a control policy while it plays (code-as-policy), no per-game code.

    python play.py --game off_line --agent agent_code.py --minutes 3

Loop: while the screen is changing (the game runs), a Python function `policy(scene)` chosen by the model steers on the
CPU every grid step; while it is static (menu, game over), the normal general agent (agent_lv) gets the game going again.
The model writes the first policy from a gameplay screenshot + the brief + measured blobs (lv/scene.py), and rewrites it
after every death with the outcome of the previous attempt (how long it survived).
"""
import collections, io, json, math, os, random, re, sys, time, traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lv import spec as SP  # noqa: E402
from lv.spec import seen_of, _item  # noqa: E402,F401  (what a policy says it sees: scene.state["seen"] -> boxes; also the perception test cases)
from agent_lv import Agent as BaseAgent  # noqa: E402  (general agent: starts games, handles menus)
from gga.protocol import Action  # noqa: E402
from lv import core as C  # noqa: E402
from lv import scene as S1  # noqa: E402
from lv import scene2 as S2  # noqa: E402
from lv import policy_api as PA  # noqa: E402
from lv import judge as J  # noqa: E402   (the background helper thread: the watchdog runs on it)
S = S1 if os.environ.get("GGA_SCENE", "2") == "1" else S2        # GGA_SCENE=2: the blob finder that merges sprites, drops tile patterns and marks what moved
from lv.backend import MANAGER, STOPS, TIMINGS, action_prefix, server_json  # noqa: E402

LOG = Path(os.environ.get("GGA_LOGDIR") or HERE / "logs") / "code_policies.log"   # Kaggle: the run folder (the dataset is read-only)
ATTEMPT_MAX_S = float(os.environ.get("GGA_ATTEMPT_MAX_S", 60))   # a game without death (asteroid) is cut into attempts of this length so arms still rotate
MIN_ATTEMPT_S = 2.0       # an attempt shorter than this is ignored
POLICY_TOKENS = int(os.environ.get("GGA_POLICY_TOKENS", 2400))        # reply budget for the policy code: a cut-off function does not compile (runs 017/019 lost most policies at 700)
POLICY_TOKENS_MAX = int(os.environ.get("GGA_POLICY_TOKENS_MAX", 4800))  # a reply that still hits the budget is asked again with double, up to this
IDLE_MAX = 0.8            # a policy that presses nothing in this share of its steps (after IDLE_MIN_STEPS) is rewritten during the attempt
IDLE_MIN_STEPS = 25
POLICY_EVERY_S = float(os.environ.get("GGA_POLICY_EVERY", 30))     # the policy is rewritten this often (game seconds) from the current screen and how the running one did; 0 = only after an attempt ends or when idle
SPEC = os.environ.get("GGA_SPEC", "1") == "1"   # perception test cases: the model marks the player, hazards and targets on a few recorded frames and writes a plan BEFORE the code; a new policy must find them there (lv/spec.py) or it is not used
PIXELS = os.environ.get("GGA_CODE_API", "pixels") == "pixels"   # pixels (default): the policy gets only the picture (scene.rgb, small, past_rgb, diff, color_at, color_mask, centroid) and numpy / cv2: no blobs, tracking, lead, coming, templates, background or palette helpers (they stay in lv/policy_api.py, hidden); full: all of them
FIND_TRIES = int(os.environ.get("GGA_FIND_TRIES", "4"))   # experiments the finder writer may run: each one is checked on the recorded frames and the numbers come back before the next
TWO_STAGE = os.environ.get("GGA_TWO_STAGE", "1") == "1"   # the policy is written in two steps with a small prompt each: 1) find(scene) = where the player, hazards and targets are (checked on recorded frames, kept for the game), 2) policy(scene) = what to press, using find(); a find() that fails its checks is not installed
LOOK = os.environ.get("GGA_LOOK", "1") == "1"   # before writing, the writer is shown the frame with a labelled pixel grid and picks up to 4 regions to zoom in on; it gets those crops as pictures with the real colour measured in them by code
SPEC_TESTS = os.environ.get("GGA_SPEC_TESTS", "0") == "1"   # test-driven writing: show the marked boxes as TEST CASES (with the colours measured in them) and grade the policy against them; the VLM marks are wrong in some frames. Off: the writer gets the plan only, the marks are used just to see that a game is being played, and the check is the model looking at the boxes the policy drew
SPEC_FRAMES = 5           # how many recorded frames are marked
SPEC_KEEP_S = 90          # the test cases are reused by the periodic rewrites for this long (seconds), then made again from the current screens
BLOBS = os.environ.get("GGA_CODE_BLOBS", "0") == "1"   # 0 (default): the writer gets no colour-word blob list and scene.blobs is empty: it must find things by pixels (masks, cv2, scene.blobs_from, moving_blobs); 1: the old blob list
KIND = os.environ.get("GGA_CODE_KIND", "hostile")   # where the written controller may play: 'hostile' = only games the coach calls hostile real-time (standing still gets you hurt) ; 'any' = every game
FLASH = os.environ.get("GGA_BACKEND") == "flashnext"   # the model is Flash-Next on SGLang (OpenAI-style API through MANAGER.generate): there is no llama-server /completion to call
REVIEW = os.environ.get("GGA_REVIEW", "0") == "1"   # perception review: a new policy also records what it thinks the player, hazards and targets are (scene.state['seen']); the boxes are checked by numbers and drawn on recorded frames for the model to look at before the policy is used
WATCHDOG = os.environ.get("GGA_WATCHDOG", "0") == "1"   # a background model call looks at the screen while the controller plays and says whether the game is running or stuck on a menu / game over / dialog; stuck: the general agent plays until it says running again
WATCH_EVERY_S = float(os.environ.get("GGA_WATCH_EVERY", 15))   # seconds between two looks while the controller plays
SCREENS = os.environ.get("GGA_SCREENS", "1") == "1"   # a background call sorts the screen (playing / menu / death / settings / dialog) into screens.jsonl; the policy writer is shown the newest screen that needs a restart
SCREEN_EVERY_S = float(os.environ.get("GGA_SCREEN_EVERY", 4))   # seconds between two looks (sooner when the screen changes a lot); one job at a time, a busy helper skips it
WATCH_BACK_S = 5.0        # seconds between two looks while the general agent holds the screen because of the watchdog
COMMIT_S = float(os.environ.get("GGA_COMMIT_S", 0))   # a policy that has started playing keeps the screen this long (game seconds): no wake event, no lost-player gate, no watchdog hand-over (0 = off). The attempt ending, a policy error and the idle rewrite still apply
LOST_STEPS = 10           # with GGA_REVIEW: this many steps in a row without a player box (2 s) and the general agent plays instead of the policy (a menu, a game-over screen, a cutscene)
FOUND_STEPS = 3           # ... and the policy plays again after this many steps with the player in view
WAKE = os.environ.get("GGA_WAKE", "0") == "1"     # wake events: while the policy plays, a big scene change or its own 'handoff' return gives the screen to the general agent for a few seconds and asks for a rewrite from the new screen
WAKE_SHARE = float(os.environ.get("GGA_WAKE_SHARE", 0.35))   # share of the (80x50) screen whose brightness jumped between two steps that counts as a scene change (a menu, a death screen, a shop)
WAKE_HOLD_S = float(os.environ.get("GGA_WAKE_HOLD_S", 2.0))  # the general agent plays this long after a scene-change wake event
WAKE_HANDOFF_HOLD_S = float(os.environ.get("GGA_WAKE_HANDOFF_HOLD_S", 1.0))   # ... and after the policy asked for help (the screen has not changed: a short look is enough)
FAST_RESTART = os.environ.get("GGA_FAST_RESTART", "1") == "1"      # after a death the controller presses the coach's START key itself (no model call) a few times before the general agent takes over
RESTART_TRIES = 3         # scripted restart presses before the general agent is asked
RESTART_GAP_S = 1.0       # seconds between two of them
SELF_CHECK_S_PER_CALL = 0.12   # a written policy must answer in this many seconds on average on the recorded scenes (the step is 0.2 s; the frame build is not counted)
WAKE_COOLDOWN_S = 8.0     # least time between two wake events (a scrolling background must not wake it every step)
MENU_WAITS_MAX = 4        # writes put off because no test frame shows a player; after this many the policy is written anyway (a game whose player the model cannot mark must not wait forever)
MENU_RETRY_S = 8.0        # wait this long before asking again
SETTLE_S = 1.5            # write / rewrite only from a frame this far into a running attempt (not a title screen)
SAFE = {k: __builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k)
        for k in ("abs", "min", "max", "sum", "len", "range", "sorted", "enumerate", "zip", "float", "int", "round",
                  "list", "dict", "tuple", "any", "all", "bool", "str", "reversed", "map", "filter", "isinstance", "set", "divmod", "pow", "Exception", "ValueError", "TypeError", "KeyError", "IndexError", "ZeroDivisionError", "AttributeError")}
# Arms: strategies the agent can play in one attempt. GGA_ARMS="plain,see,code" lets it sample among them per game;
# a single name fixes the strategy. Each arm sets knobs on lv.core before the attempt; "code" plays the written policy.
ARM_KNOBS = {"general": {}, "plain": {"SEE": False}, "see": {"SEE": True}, "code": {}, "idle": {}}   # idle: press nothing (baseline)
ARMS = [a for a in os.environ.get("GGA_ARMS", "code").replace(" ", "").split(",") if a in ARM_KNOBS] or ["code"]
ARM_TEMP = 0.5            # softmax temperature on the arms' mean survival (relative to the best arm)
MOUSE = {"Mouse": "left", "RightMouse": "right"}
KEYS_OK = {"ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Space", "Enter", "Shift", "Control"} | set("abcdefghijklmnopqrstuvwxyz")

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
if not BLOBS:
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


SEEN_TEXT = """

Also record what you think is on the screen, on every step: scene.state['seen'] = {'player': blob or None, 'hazards': [blobs], 'targets': [blobs]}
(blobs are dicts with cx, cy, w, h, so scene.me() and scene.find() results work; for something you found from pixels build {'cx': x, 'cy': y, 'w': w, 'h': h}).
player = what your keys or mouse move; hazards = what hurts you or ends the run; targets = what the Brief says to reach, collect, destroy or stay on.
Before the policy is used it is run on recorded screenshots, these boxes are drawn on four of them (cyan = player, red = hazards, yellow = targets) and checked; wrong boxes send it back to you.
Decide what the player is first (it is one object that stays on the screen and moves when you press keys); never pick a background band, a panel, text or a life icon."""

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
SEEN_TEXT_PX = """

Also record what you think is on the screen, on every step: scene.state['seen'] = {'player': box or None, 'hazards': [boxes], 'targets': [boxes]}, a box being {'cx': x, 'cy': y, 'w': w, 'h': h} in pixels.
player = what your keys or mouse move; hazards = what hurts you or ends the run; targets = what the brief says to reach, collect, destroy or stay on."""
if PIXELS:
    SYSTEM = SYSTEM_PX + (CV2_TEXT if PA.cv2_for_policy() is not None else "")
    SEEN_TEXT = SEEN_TEXT_PX


def _view(sc):
    """What the policy is handed: the whole scene, or only its picture functions in pixel mode."""
    return PA.PixelView(sc) if PIXELS else sc


def _imgs(image):
    """One picture or a list of pictures -> a list: pictures are always sent one by one (never stitched into one image)."""
    return list(image) if isinstance(image, (list, tuple)) else [image]


def _b64s(images):
    import base64
    out = []
    for im in images:
        buf = io.BytesIO(); im.save(buf, "JPEG", quality=85)
        out.append(base64.b64encode(buf.getvalue()).decode())
    return out


def flash_text(system, text, image, max_new):
    """The same question through the active backend's generate() (Flash-Next): the reply without a leading SEE: / STATE: / VERDICT: label. Helper mode: a slow reply never stops the run."""
    out = MANAGER.generate(system, _imgs(image), text, "", max_new, "judge")
    return re.sub(r"^\s*(SEE|STATE|VERDICT)\s*:\s*", "", out or "").strip()


def watch_line(image, cmds):
    """One line from the model: 'PLAYING' or 'STUCK: what the screen shows and what to press or click to go on' (a background call)."""
    buf = io.BytesIO(); image.save(buf, "JPEG", quality=85)
    import base64
    b64 = base64.b64encode(buf.getvalue()).decode()
    q = ("This is the current screenshot of a browser game. A program has been sending these inputs for the last seconds: " + (", ".join(cmds[-4:]) or "none") + ". "
         "Is the game running right now (the player can be controlled and things on the screen move because of the game), or is it stopped on a menu, title, game-over or results screen, a dialog, or otherwise stuck? "
         "Answer in one line: PLAYING, or STUCK: what the screen shows and what to press or click to go on.")
    if FLASH:
        return flash_text("You look at one frame of a browser game and answer in one short factual line.", q, image, 60)
    t0 = time.time()
    prefix = action_prefix("You look at one frame of a browser game and answer in one short factual line.", q, MANAGER.marker, 1, lead="STATE: ")
    r = server_json("/completion", dict(prompt=dict(prompt_string=prefix, multimodal_data=[b64]), temperature=0, top_k=1,
                                        n_predict=60, cache_prompt=False, stop=[chr(10)] + STOPS), timeout=60)
    TIMINGS["watch"].append(time.time() - t0)
    return r["content"].strip()


SCREEN_Q = ("This is one screenshot of a browser game. Say what kind of screen it is. Answer in one line: "
            "KIND: playing, menu, death, settings, dialog or other | NOTE: what the screen shows, at most 15 words | "
            "BUTTON: the centre of the button that continues or restarts the game as x y in percent of the picture (0 to 100, x from the left, y from the top), or none. "
            "menu = title or start screen; death = game over, results or retry screen; settings = options or pause screen; dialog = popup, tutorial or story text; playing = the game is running.")
SCREEN_KINDS = ("playing", "menu", "death", "settings", "dialog", "other")
NEEDS_RESTART = ("menu", "death", "settings", "dialog")


def parse_screen(reply):
    """{'kind', 'note', 'button': (x%, y%) or None} from the helper's one line, else None."""
    t = (reply or "").strip()
    m = re.search(r"KIND:\s*([A-Za-z]+)", t, re.I)
    if not m or m.group(1).lower() not in SCREEN_KINDS:
        return None
    n = re.search(r"NOTE:\s*(.*?)(?:\||BUTTON:|$)", t, re.I | re.S)
    b = re.search(r"BUTTON:\s*(\d+(?:\.\d+)?)[ ,]+(\d+(?:\.\d+)?)", t, re.I)
    button = (min(100.0, float(b.group(1))), min(100.0, float(b.group(2)))) if b else None
    return {"kind": m.group(1).lower(), "note": (n.group(1).strip() if n else "")[:120], "button": button}


def screen_line(image):
    """One line from the model about the kind of screen (a background call)."""
    sysm = "You look at one frame of a browser game and answer in one short factual line."
    if FLASH:
        return flash_text(sysm, SCREEN_Q, image, 70)
    buf = io.BytesIO(); image.save(buf, "JPEG", quality=85)
    import base64
    b64 = base64.b64encode(buf.getvalue()).decode()
    t0 = time.time()
    prefix = action_prefix(sysm, SCREEN_Q, MANAGER.marker, 1, lead="KIND: ")
    r = server_json("/completion", dict(prompt=dict(prompt_string=prefix, multimodal_data=[b64]), temperature=0, top_k=1,
                                        n_predict=70, cache_prompt=False, stop=[chr(10)] + STOPS), timeout=60)
    TIMINGS["screen"].append(time.time() - t0)
    return "KIND: " + r["content"].strip()


def restart_key(start):
    """The key the coach's START line says to press (Space, Enter or a capital letter like R), else None (a click or anything else: the general agent does it)."""
    s = str(start or "")
    m = re.search(r"\b(?:press|tap|hit|push)\s+(?:the\s+)?(space(?:bar)?|enter|return)\b", s, re.I)
    if m:
        return "Space" if m.group(1).lower().startswith("space") else "Enter"
    m = re.search(r"\b(?i:press|tap|hit|push)\s+(?i:the\s+)?([A-Z])\b(?!\w)", s)       # the letter itself must be a capital
    return m.group(1).lower() if m else None


CV2 = PA.cv2_for_policy()      # the limited OpenCV a policy may use (None when it is not installed)


class Lost(Exception):
    """The policy sees no player: the general agent plays this step."""


class NotPlaying(Exception):
    """The test frames show no player anywhere (menu, title screen): no policy is written yet, the general agent keeps going and the write is tried again later."""


class Handoff(Exception):
    """The policy asked for help (returned 'handoff')."""


def handoff_reason(res):
    """None, or the reason (maybe '') when a policy's return value is 'handoff' or ('handoff', 'why')."""
    if res == "handoff":
        return ""
    if isinstance(res, tuple) and len(res) == 2 and res[0] == "handoff":
        return str(res[1])[:80]
    return None


def compile_policy(code):
    env = {"__builtins__": SAFE, "math": math, "np": PA.np_for_policy()}
    if CV2 is not None:
        env["cv2"] = CV2
    exec(compile(code, "<policy>", "exec"), env)                # one namespace: the helper functions and constants a policy defines at module level are visible inside policy()
    return env["policy"]


POLICY_TEMP = {"t": 0.2}          # sampling temperature of the policy writer: write_policy raises it on a retry


def ask_model(system, text, image):
    if FLASH:                                            # Flash-Next answers a chat message: take the code out of its reply (fenced or not)
        t0 = time.time()
        out = MANAGER.generate(system, _imgs(image), text, "", POLICY_TOKENS, "judge") or ""
        TIMINGS["policy"].append(time.time() - t0)
        m = re.search(r"```(?:python)?\s*\n(.*?)(?:```|\Z)", out, re.S)
        body = m.group(1) if m else out
        i = body.find("def policy")
        return body[i:].rstrip() if i >= 0 else "def policy(scene):" + chr(10) + body.rstrip()
    b64s = _b64s(_imgs(image))
    t0 = time.time()
    prefix = action_prefix(system, text, MANAGER.marker, len(b64s), lead="```python\ndef policy(scene):\n")
    budget = POLICY_TOKENS
    while True:
        r = server_json("/completion", dict(prompt=dict(prompt_string=prefix, multimodal_data=b64s), temperature=POLICY_TEMP["t"],
                                            n_predict=budget, cache_prompt=False, stop=["```"] + STOPS), timeout=240)
        if r.get("stop_type") != "limit" or budget >= POLICY_TOKENS_MAX:      # a reply cut by the budget is not code: ask again with more room
            break
        log(f"[policy reply cut at {budget} tokens, asking again with {min(POLICY_TOKENS_MAX, budget * 2)}]")
        budget = min(POLICY_TOKENS_MAX, budget * 2)
    TIMINGS["policy"].append(time.time() - t0)
    return "def policy(scene):\n" + r["content"].rstrip()


def see_line(image, question):
    """One short observation line from the model about a frame, used as extra context for policy writing."""
    buf = io.BytesIO(); image.save(buf, "JPEG", quality=85)
    import base64
    b64 = base64.b64encode(buf.getvalue()).decode()
    if FLASH:
        return flash_text("You look at one frame of a browser game and answer in one short factual line.", question, image, 70)
    t0 = time.time()
    prefix = action_prefix("You look at one frame of a browser game and answer in one short factual line.", question, MANAGER.marker, 1, lead="SEE: ")
    r = server_json("/completion", dict(prompt=dict(prompt_string=prefix, multimodal_data=[b64]), temperature=0, top_k=1,
                                        n_predict=70, cache_prompt=False, stop=[chr(10)] + STOPS), timeout=120)
    TIMINGS["observe"].append(time.time() - t0)
    return r["content"].strip()


CANON = {k.lower(): k for k in sorted(KEYS_OK) + sorted(MOUSE)}


def parse_out(res, w, h):
    """Policy output -> (keys, buttons, aim). `res` is keys or (keys, (x, y)); 'Mouse'/'RightMouse' in keys hold that button."""
    aim = None
    if isinstance(res, tuple) and len(res) == 2 and isinstance(res[0], (list, tuple, str)) and res[0] != 'handoff':
        res, aim = res
    if res is None:
        res = []
    if isinstance(res, str):                                    # one key as a plain string
        res = [res]
    if isinstance(res, (list, tuple)):                          # 'enter', 'arrowleft', 'space' are the keys they say
        res = [CANON.get(k.lower(), k) if isinstance(k, str) else k for k in res]
    if not isinstance(res, (list, tuple)) or any(k not in KEYS_OK and k not in MOUSE for k in res):
        raise ValueError(f"returned {str(res)[:80]}, which is not a list of allowed key names")
    buttons = [MOUSE[k] for k in res if k in MOUSE]
    keys = [k for k in res if k in KEYS_OK][:3]
    if aim is not None:
        aim = (max(0, min(w - 1, int(aim[0]))), max(0, min(h - 1, int(aim[1]))))
    return keys, buttons, aim


def _rgb_of(scn):
    """The recorded frame of a trace scene as a function that builds it at full size (None when the scene kept no pixels)."""
    small = scn.get("_small")
    if small is None:
        return None
    return lambda s=small, w=scn["w"], h=scn["h"]: np.asarray(Image.fromarray(s.astype("uint8")).resize((w, h), Image.NEAREST))


def _past_of(seq, i):
    """past(k) for the scene at seq[i]: the frame k scenes earlier, from the recorded trace."""
    def past(k):
        f = _rgb_of(seq[i - k]) if i - k >= 0 else None
        return None if f is None else f()
    return past


def self_check(fn, trace, first_try):
    """Run a compiled policy on recorded scenes. Returns None if fine, else a sentence telling the model what is wrong."""
    outs, t0, state, scenes = [], time.time(), {}, []
    base = max(0, len(trace) - 15)
    for i, scn in enumerate(trace[base:], base):         # the last scenes: a policy that reads pixels must stay fast, and 15 are enough to see that it reacts
        try:
            scenes.append(PA.PolicyScene(scn["w"], scn["h"], scn["blobs"] if BLOBS else [], 1.0, rgb=_rgb_of(scn), state=state, past=_past_of(trace, i)))
            res = fn(_view(scenes[-1]))
            if handoff_reason(res) is not None:
                outs.append((("handoff",), (), None))
                continue
            keys, buttons, aim = parse_out(res, scn["w"], scn["h"])
        except Exception as e:
            return f"it raised or returned something invalid ({repr(e)[:120]}) on a recorded scene"
        outs.append((tuple(keys), tuple(buttons), aim))
    spent = time.time() - t0 - sum(s.rgb_s for s in scenes)          # the policy's own time: building the frame is not its fault
    if spent > SELF_CHECK_S_PER_CALL * max(1, len(outs)):
        return f"it is too slow ({1000 * spent / max(1, len(outs)):.0f} ms per call; it must stay under {1000 * SELF_CHECK_S_PER_CALL:.0f}): use fewer pixel operations, or work on the blobs"
    if first_try and len(outs) >= 8 and len(set(outs)) == 1:
        return f"it returns the same output {list(outs[0][0])} for every recorded scene, so it does not react to the objects"
    return None


def perception_run(fn, trace, n=40):
    """Run the policy over the last n recorded scenes with one shared state, as it runs live; returns [(scene dict, seen or None)]."""
    state, out = {}, []
    base = max(0, len(trace) - n)
    for i, scn in enumerate(trace[base:], base):
        state.pop("seen", None)
        try:
            fn(_view(PA.PolicyScene(scn["w"], scn["h"], scn["blobs"] if BLOBS else [], 1.0, rgb=_rgb_of(scn), state=state, past=_past_of(trace, i))))
        except Exception:
            pass
        out.append((scn, seen_of(state)))
    return out


def perception_numbers(runs):
    """A sentence about what is wrong with the recorded boxes (plain numbers, no model), or None."""
    n = len(runs)
    if n < 4:
        return None
    if sum(1 for _, s in runs if s is None) > 0.5 * n:
        return "it did not set scene.state['seen'] = {'player': ..., 'hazards': [...], 'targets': [...]} on the recorded scenes (set it on every step, before any return)"
    found = [(scn, s[0]) for scn, s in runs if s and s[0]]
    if len(found) < 0.4 * n:      # the player may really be missing for a while (dead and about to respawn, a menu, a cut scene), so only a finder that rarely finds it is wrong
        return f"it found a player in only {len(found)} of {n} recorded scenes: the player is on screen most of the time, find it whenever it is (by what it looks like and does, not one colour name)"
    if sum(1 for scn, p in found if p[2] * p[3] > 0.05 * scn["w"] * scn["h"]) > 0.3 * len(found):
        return "the 'player' box covers more than 5% of the screen in many scenes: that is a background band or panel, not the player"
    pairs = [(s1, a[0], b[0]) for (s1, a), (_, b) in zip(runs, runs[1:]) if a and a[0] and b and b[0]]      # two steps in a row with a player: a respawn after a gap may land anywhere
    jumps = sum(1 for s1, a, b in pairs if math.hypot(a[0] - b[0], a[1] - b[1]) > 0.2 * s1["w"])
    if jumps > 0.25 * max(1, len(pairs)):
        return f"the player box jumps across the screen in {jumps} of {len(pairs)} steps: it does not follow one object"
    moved = [k for scn, _ in found for k in scn.get("_keys", []) if k.startswith("Arrow") or k in "wasd"]
    xs, ys = [p[0] for _, p in found], [p[1] for _, p in found]
    if len(moved) >= 0.5 * len(found) and max(xs) - min(xs) < 0.02 * found[0][0]["w"] and max(ys) - min(ys) < 0.02 * found[0][0]["h"]:
        return "the player box never moved on the recorded scenes although movement keys were being pressed: it is a static marker or panel, not what the keys move (look for what moves: scene.moving_blobs())"
    steered, agree = key_agreement(runs)
    if steered >= 8 and agree < 0.4 * steered:      # a box that moves at random agrees about a third of the time
        return f"the player box does not move the way the keys push it: in {steered} steps with a direction key it moved that way only {agree} times (it is probably a fixed icon, a bullet or an enemy, not what the keys move; look for what follows the keys)"
    return None


KEY_DIRS = {"ArrowLeft": (-1, 0), "a": (-1, 0), "ArrowRight": (1, 0), "d": (1, 0), "ArrowUp": (0, -1), "w": (0, -1), "ArrowDown": (0, 1), "s": (0, 1)}


def key_agreement(runs):
    """(steps with a direction key, how many of them moved the player box that way into this scene): the program's own test of 'the box is what the keys move'."""
    steered = agree = 0
    for (scn, s), (nxt, t) in zip(runs, runs[1:]):
        dirs = [KEY_DIRS[k] for k in nxt.get("_keys", []) if k in KEY_DIRS]      # _keys of a scene = what was held on the step before it, so it explains the move from the scene before
        if not dirs or not s or not s[0] or not t or not t[0]:
            continue
        steered += 1
        dx, dy = t[0][0] - s[0][0], t[0][1] - s[0][1]
        step = 0.005 * scn["w"]
        if any((ax and dx * ax >= step) or (ay and dy * ay >= step) for ax, ay in dirs):
            agree += 1
    return steered, agree


def perception_report(runs):
    """What the recorded frames say about a finder, in plain numbers (shown to the model after every try, passed or failed)."""
    n = len(runs)
    rows = [s for _, s in runs if s]
    found = [(scn, s[0]) for scn, s in runs if s and s[0]]
    lines = []
    if found:
        path = sum(math.hypot(a[0] - b[0], a[1] - b[1]) for (_, a), (_, b) in zip(found, found[1:]))
        lines.append(f"player: found in {len(found)} of {n} frames, typical size {int(np.median([p[2] for _, p in found]))}x{int(np.median([p[3] for _, p in found]))}, moved {int(path)} px in total")
    else:
        lines.append(f"player: found in 0 of {n} frames")
    steered, agree = key_agreement(runs)
    if steered:
        lines.append(f"keys: in {steered} steps with a direction key the player box moved that way {agree} times")
    for name, k in (("hazards", 1), ("targets", 2)):
        c = [len(s[k]) for s in rows] or [0]
        lines.append(f"{name}: {min(c)} to {max(c)} boxes per frame (median {int(np.median(c))})")
    return "; ".join(lines)


def review_sheet(runs, k=4):
    """Four recorded frames side by side with the policy's boxes (cyan player, red hazards, yellow targets); None without recorded pixels."""
    if not runs or runs[0][0].get("_small") is None:
        return None
    pick = [runs[round(i * (len(runs) - 1) / (k - 1))] for i in range(k)]
    W, H = 480, 300
    sheet = Image.new("RGB", (W * 2, H * 2))
    for i, (scn, s) in enumerate(pick):
        im = Image.fromarray(scn["_small"].astype("uint8")).resize((W, H))
        d, sx, sy = ImageDraw.Draw(im), W / scn["w"], H / scn["h"]
        if s:
            pl, haz, tar = s
            for items, col, wd in ((haz, (255, 60, 60), 2), (tar, (255, 220, 0), 2), ([pl] if pl else [], (0, 255, 255), 3)):
                for x, y, w, h in items:
                    d.rectangle([(x - w / 2) * sx, (y - h / 2) * sy, (x + w / 2) * sx, (y + h / 2) * sy], outline=col, width=wd)
        d.text((4, 3), str(i + 1), fill=(255, 255, 0))
        sheet.paste(im, ((i % 2) * W, (i // 2) * H))
    return sheet


def review_line(sheet):
    """The model looks at the four drawn frames: 'OK' or 'BAD: what is wrong'."""
    buf = io.BytesIO(); sheet.save(buf, "JPEG", quality=85)
    import base64
    b64 = base64.b64encode(buf.getvalue()).decode()
    q = ("This picture has 4 numbered frames of a browser game. A program marked what it thinks it sees: a CYAN box = the PLAYER (what the user controls), RED boxes = HAZARDS, YELLOW boxes = TARGETS. "
         "Check the boxes by eye in every frame. Answer in one line: OK if the cyan box is on the same real player in each frame (or the player is really not visible) and the red and yellow boxes sit on real objects with nothing important left out; "
         "otherwise BAD: and say what is wrong (for example: cyan box on the background, on text or on a life icon, enemies without a box, boxes on the score text).")
    if FLASH:
        return flash_text("You check object detection on game screenshots and answer in one short factual line.", q, sheet, 90)
    t0 = time.time()
    prefix = action_prefix("You check object detection on game screenshots and answer in one short factual line.", q, MANAGER.marker, 1, lead="VERDICT: ")
    r = server_json("/completion", dict(prompt=dict(prompt_string=prefix, multimodal_data=[b64]), temperature=0, top_k=1,
                                        n_predict=90, cache_prompt=False, stop=[chr(10)] + STOPS), timeout=120)
    TIMINGS["review"].append(time.time() - t0)
    return r["content"].strip()


def ask_text(system, question, image, n=200):
    """A few lines from the model about one frame or a few frames sent as separate pictures (the answer may have several lines)."""
    if FLASH:
        return flash_text(system, question, image, n)
    b64s = _b64s(_imgs(image))
    t0 = time.time()
    prefix = action_prefix(system, question, MANAGER.marker, len(b64s), lead="")
    r = server_json("/completion", dict(prompt=dict(prompt_string=prefix, multimodal_data=b64s), temperature=0, top_k=1,
                                        n_predict=n, cache_prompt=False, stop=STOPS), timeout=120)
    TIMINGS["spec"].append(time.time() - t0)
    return r["content"].strip()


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
SPEC_CACHE = {"game": None, "t": -1e9, "spec": None}


def _image_of(scn, width=640):
    a = scn["_small"].astype("uint8")
    im = Image.fromarray(a)
    return im.resize((width, max(1, round(width * a.shape[0] / a.shape[1]))))


def make_spec(trace, brief):
    """Test cases from recorded scenes: the model marks the player, hazards and targets on SPEC_FRAMES of the last 40 scenes and says how to play. None when too few frames could be marked.
    Returns {'window': scenes, 'idx': their positions in it, 'frames': boxes in pixels, 'plan': text}."""
    window = [c for c in trace[-40:] if c.get("_small") is not None]
    if len(window) < 3:                                   # the first write of a game has few recorded scenes: mark what there is
        return None
    idx = sorted({round(i * (len(window) - 1) / (SPEC_FRAMES - 1)) for i in range(SPEC_FRAMES)})
    sysm = "You look at game screenshots and answer exactly in the format you are asked for."
    frames, keep, raws = [], [], []
    for i in idx:
        scn = window[i]
        try:
            raw = ask_text(sysm, SPEC_Q.format(brief=brief), _image_of(scn), 160)
            f = SP.parse_annotation(raw, scn["w"], scn["h"])
        except Exception as e:
            log(f"[spec frame failed] {repr(e)[:100]}")
            continue
        if f is not None:
            frames.append(f); keep.append(i); raws.append(raw)
    if len(frames) >= 3 and not any(f["player"] for f in frames):
        log(f"[spec] no player on any of the {len(frames)} marked frames: the game has not started (menu or title screen)")
        return {"menu": True}
    if len(frames) < 3:
        log(f"[spec] only {len(frames)} frames could be marked, no test cases")
        return None
    plan = ""
    pick = sorted({keep[0], keep[len(keep) // 2], keep[-1]})
    try:
        plan = ask_text(sysm, PLAN_Q.format(brief=brief, n=len(pick)), [_image_of(window[i]) for i in pick], 260)
    except Exception as e:
        log(f"[spec plan failed] {repr(e)[:100]}")
    spec = {"window": window, "idx": keep, "frames": frames, "plan": plan, "raws": raws, "plan_prompt": PLAN_Q.format(brief=brief, n=len(pick))}
    try:
        spec["colours"] = measured_colours(spec)
    except Exception as e:
        spec["colours"] = ""
        log(f"[spec colours failed] {repr(e)[:100]}")
    return spec


def _box_colour(rgb, b):
    """The colour of the thing inside a marked box (cx, cy, w, h in pixels): the median of the pixels that differ from the ring around the box. None when the box is mostly background."""
    H, W = rgb.shape[:2]
    cx, cy, bw, bh = b
    x0, x1, y0, y1 = max(0, int(cx - bw / 2)), min(W, int(cx + bw / 2) + 1), max(0, int(cy - bh / 2)), min(H, int(cy + bh / 2) + 1)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    px = rgb[y0:y1, x0:x1].reshape(-1, 3).astype(int)
    m = max(4, int(max(bw, bh) / 2))
    X0, X1, Y0, Y1 = max(0, x0 - m), min(W, x1 + m), max(0, y0 - m), min(H, y1 + m)
    big = rgb[Y0:Y1, X0:X1].astype(int).copy()
    ring = np.ones(big.shape[:2], bool)
    ring[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = False
    rp = big[ring]
    if len(rp) < 8:
        return None
    bg = np.median(rp, axis=0)
    fg = px[np.abs(px - bg).max(axis=1) > 40]
    if len(fg) < 12 or len(fg) < 0.08 * len(px):
        return None
    far = np.abs(fg - bg).max(axis=1)
    fg = fg[far >= np.median(far)]                         # the frame is stored at a quarter size: edge pixels are blended with the background, so keep the half that differs most
    return tuple(int(v) for v in np.median(fg, axis=0))


def measured_colours(spec):
    """Real colours of what the model marked, read from the pixels: lines for the prompt, or '' when no two frames agree. A colour counts when at least two marked frames give nearly the same one."""
    out = []
    for kind, label in (("player", "player"), ("hazards", "hazards"), ("targets", "targets")):
        found = []
        for f, i in zip(spec["frames"], spec["idx"]):
            rgb = _rgb_of(spec["window"][i])()
            boxes = [f["player"]] if kind == "player" and f.get("player") else (f.get(kind) or [])[:6] if kind != "player" else []
            for b in boxes:
                c = _box_colour(rgb, b)
                if c is not None:
                    found.append((c, b[2], b[3], i))
        groups = []
        for c, w, h, i in found:
            for g in groups:
                if max(abs(a - b) for a, b in zip(g["c"], c)) <= 40:
                    g["m"].append((c, w, h, i)); break
            else:
                groups.append({"c": c, "m": [(c, w, h, i)]})
        for g in sorted(groups, key=lambda g: -len(g["m"]))[:2 if kind != "player" else 1]:
            frames = {m[3] for m in g["m"]}
            if len(frames) >= 2:
                c = tuple(int(np.median([m[0][k] for m in g["m"]])) for k in range(3))
                w, h = int(np.median([m[1] for m in g["m"]])), int(np.median([m[2] for m in g["m"]]))
                lo, hi = [max(0, v - 40) for v in c], [min(255, v + 40) for v in c]
                out.append(f"  {label}: colour about {c}, marked box about {w}x{h} px (seen in {len(frames)} frames); use scene.color_mask({tuple(lo)}, {tuple(hi)})")
    return "\n".join(out)


LOOK_Q = ("This is one frame of a browser game with a grid on it: the numbers on the top and left edges are positions in screen pixels (the screen is {W}x{H}). {brief}\n"
          "To write code that finds things by their colour and shape you need to see a few of them up close. Choose up to 4 small regions to zoom in on: the PLAYER, a HAZARD, a TARGET, and anything else the code has to tell apart "
          "(each region about 40 to 200 pixels wide, tight around one thing). Answer with one line per region, exactly:\n"
          "CROP: x_min y_min x_max y_max - what it is")
LOOK_GRID = 100          # a grid line every this many screen pixels


def grid_image(full, width=960):
    """The frame shrunk to `width` with a line every LOOK_GRID screen pixels and the pixel numbers on the top and left edges (the numbers are screen pixels, not picture pixels)."""
    W, H = full.size
    k = width / W
    im = full.convert("RGB").resize((width, max(1, round(H * k))))
    d = ImageDraw.Draw(im)
    for x in range(0, W, LOOK_GRID):
        X = round(x * k)
        d.line([(X, 0), (X, im.height)], fill=(255, 0, 255) if x % 500 == 0 else (150, 60, 150), width=1)
        if x % 200 == 0:
            d.text((X + 2, 1), str(x), fill=(255, 255, 0))
    for y in range(0, H, LOOK_GRID):
        Y = round(y * k)
        d.line([(0, Y), (im.width, Y)], fill=(255, 0, 255) if y % 500 == 0 else (150, 60, 150), width=1)
        if y % 200 == 0:
            d.text((2, Y + 1), str(y), fill=(255, 255, 0))
    return im


def look(full, brief):
    """Show the writer the gridded frame, let it pick regions, and cut them from the full-size frame: [{'box', 'label', 'image', 'colour'}] (colour measured in the real pixels), plus the grid picture and the raw answer."""
    W, H = full.size
    grid = grid_image(full)
    raw = ask_text("You look at game screenshots and answer exactly in the format you are asked for.", LOOK_Q.format(W=W, H=H, brief=brief), grid, 160)
    arr = np.asarray(full.convert("RGB"))
    crops = []
    for m in re.finditer(r"CROP:\s*(\d+)\D+?(\d+)\D+?(\d+)\D+?(\d+)\s*[-:]?\s*(.*)", raw):
        x0, y0, x1, y1 = (int(v) for v in m.groups()[:4])
        x0, x1 = sorted((max(0, min(W - 1, x0)), max(0, min(W, x1))))
        y0, y1 = sorted((max(0, min(H - 1, y0)), max(0, min(H, y1))))
        if x1 - x0 < 16 or y1 - y0 < 16:
            continue
        pic = full.convert("RGB").crop((x0, y0, x1, y1))
        z = 320 / max(pic.size)
        pic = pic.resize((max(1, round(pic.size[0] * z)), max(1, round(pic.size[1] * z))), Image.NEAREST if z > 1 else Image.BILINEAR)
        crops.append({"box": (x0, y0, x1, y1), "label": m.group(5).strip()[:60], "image": pic, "colour": _box_colour(arr, ((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0))})
        if len(crops) >= 4:
            break
    return {"grid": grid, "raw": raw, "crops": crops}


def look_text(crops, first):
    lines = []
    for k, c in enumerate(crops):
        x0, y0, x1, y1 = c["box"]
        col = c["colour"]
        lines.append(f"  picture {first + k}: {c['label'] or 'region'} at ({x0}, {y0})-({x1}, {y1}): " + (f"main colour {col}, scene.color_mask({tuple(max(0, v - 35) for v in col)}, {tuple(min(255, v + 35) for v in col)})" if col else "no single object colour (mostly background)"))
    return ("ZOOMED REGIONS you asked to see are the pictures after the screen picture(s), in this order; the colours were measured by a program in the real pixels, not by eye:" + chr(10) + chr(10).join(lines))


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


NOTES = {"game": None, "lines": []}


def note(line):
    """A line the agent keeps about the game it is playing (what worked, what failed, what the writer noted): shown to the writer on its next steps, saved next to the policies."""
    g = FILES.get("game")
    if NOTES["game"] != g:
        NOTES.update(game=g, lines=[])
    line = " ".join(str(line).split())[:200]
    if not line or line in NOTES["lines"]:
        return
    NOTES["lines"].append(line)
    del NOTES["lines"][:-25]
    try:
        POLICY_DIR.mkdir(parents=True, exist_ok=True)
        (POLICY_DIR / f"notes_{g}.txt").write_text(chr(10).join(NOTES["lines"]), encoding="utf8")
    except OSError:
        pass


def notes_text():
    lines = NOTES["lines"] if NOTES["game"] == FILES.get("game") else []
    return ("NOTES ABOUT THIS GAME from earlier steps (yours and the program's, newest last): use them and do not repeat what failed:" + chr(10) + chr(10).join("- " + l for l in lines[-15:])) if lines else ""


def model_notes(code):
    for m in re.finditer(r"#\s*NOTE:\s*(.+)", code or ""):
        note("you noted: " + m.group(1))


FIND_CACHE = {"game": None, "code": None, "fn": None}


def _as_policy(find_fn):
    """find() as a policy that records what it found, so the perception checks and the review sheet work on it unchanged."""
    def fn(scene):
        scene.state["seen"] = find_fn(scene)
        return []
    return fn


def compile_find(code):
    env = {"__builtins__": SAFE, "math": math, "np": PA.np_for_policy()}
    if CV2 is not None:
        env["cv2"] = CV2
    exec(compile(code, "<find>", "exec"), env)
    return env["find"]


def join_find(find_code, policy_code):
    """One file for the controller: the finder (renamed, wrapped so every call records scene.state['seen']) and the strategy that calls find(scene)."""
    impl = re.sub(r"\bdef find\(", "def _find_impl(", find_code, count=1)
    wrap = "def find(scene):\n    r = _find_impl(scene)\n    scene.state['seen'] = r\n    return r\n"
    return impl.rstrip() + chr(10) * 2 + wrap + chr(10) + policy_code


def describe_found(seen):
    if not seen:
        return "find() found nothing on this frame"
    pl, hz, tg = seen
    one = lambda b: f"({b[0]:.0f}, {b[1]:.0f}) {b[2]:.0f}x{b[3]:.0f}"
    return ("find() on the frame shown: player " + (one(pl) if pl else "none") + "; hazards " + ("; ".join(one(b) for b in hz[:12]) or "none") + "; targets " + ("; ".join(one(b) for b in tg[:12]) or "none"))


METHODS = ("colour: pick the colours of the object with scene.color_at / scene.color_mask, then connected components and a size filter",
           "motion: scene.diff(k, step) shows what changed; the player is what follows our keys, so look at changed pixels near where it was",
           "background: keep a running median of scene.small() frames in scene.state; what differs from it is a moving object",
           "template: cut a small picture of the object from a frame where you are sure of it, keep it in scene.state, find it again with cv2.matchTemplate")


def write_two_stage(rec, text, seen_lines, image, pics, looked, trace, tries):
    """Step 1: find(scene) (kept per game while it still passes the checks on the recorded frames). Step 2: policy(scene) that calls it. Returns (code, fn, tries_used)."""
    game = FILES["game"]
    head = text.split(chr(10) * 2)[0]
    found = None
    if FIND_CACHE["game"] == game and FIND_CACHE["fn"] is not None:
        runs = perception_run(_as_policy(FIND_CACHE["fn"]), trace)
        if perception_numbers(runs) is None:
            found = (FIND_CACHE["code"], FIND_CACHE["fn"])
            log("[find] the finder of this game still passes on the recorded frames: kept")
        else:
            log("[find] the kept finder fails on the recent frames: written again")
    if found is None:
        msg0 = head + chr(10) * 2 + chr(10).join(seen_lines) + (chr(10) * 2 + look_text(looked, 2) if looked else "") + (chr(10) * 2 + notes_text() if notes_text() else "") + chr(10) * 2 + "Write find(scene) now."
        msg, last = msg0, None
        for i in range(FIND_TRIES):
            t_try = time.time()
            POLICY_TEMP["t"] = min(0.8, 0.2 + 0.3 * i)
            reply = ask_model(FIND_SYSTEM, msg, [image] + [c["image"] for c in looked] if looked else image)
            reply = reply if "def find" in reply else reply.replace("def policy(scene):", "def find(scene):", 1)
            tr = {"stage": "find", "prompt": msg, "reply": reply, "secs": round(time.time() - t_try, 1), "problem": None, "file": None}
            rec["tries"].append(tr)
            runs = []
            try:
                fn = compile_find(reply)
                last = (reply, fn)
                runs = perception_run(_as_policy(fn), trace)
                problem = perception_numbers(runs)
                if problem is None and REVIEW:
                    problem, sheet = review_policy(_as_policy(fn), trace)
                    if sheet is not None:
                        try:
                            POLICY_DIR.mkdir(parents=True, exist_ok=True)
                            sheet.save(POLICY_DIR / f"review_{game}_{FILES['n'] + 1:02d}_find{i + 1}.jpg", quality=85)
                        except OSError:
                            pass
            except Exception as e:
                problem = f"it does not compile or run: {repr(e)[:160]}"
            if problem is not None and any(reply.strip() == t["reply"].strip() for t in rec["tries"][:-1]):
                problem += ". This is the same code as an earlier try: do something different (another way to find the player and the objects)"
            tr["problem"] = problem
            if problem is None:
                found = (reply, fn)
                FIND_CACHE.update(game=game, code=reply, fn=fn)
                n_pl = sum(1 for _, sn in runs if sn and sn[0])
                note(f"find() passed its checks: player found in {n_pl} of {len(runs)} recorded frames" + (f", typical size {int(np.median([sn[0][2] for _, sn in runs if sn and sn[0]]))}x{int(np.median([sn[0][3] for _, sn in runs if sn and sn[0]]))} px" if n_pl else ""))
                model_notes(reply)
                break
            log(f"[find try {i + 1} failed] {problem}")
            note(f"find() try {i + 1} failed: {problem[:150]}")
            model_notes(reply)
            report = perception_report(runs) if runs else ""
            msg = (msg0 + chr(10) * 2 + "Your previous answer:" + chr(10) + "```python" + chr(10) + reply + chr(10) + "```" + chr(10) + f"Problem: {problem}." + chr(10) + f"What it measured on the recorded frames: {report}." + chr(10)
                   + "If the same method keeps failing, change method. Some ways to find things: " + " | ".join(METHODS) + chr(10) + "Write the complete corrected function, kept short.")
        if found is None and last is not None:      # no threshold decides: the last finder that compiles is used anyway and the score of the attempts tells whether it was good
            found = last
            log(f"[find] no try passed its checks ({problem}): the last one is used anyway")
            note(f"find() never passed its checks, used anyway: {str(problem)[:120]}")
        if found is None:
            end_record(rec, "not installed: find() did not compile")
            raise ValueError("find() did not compile: " + str(problem))
    find_code, find_fn = found
    last_runs = perception_run(_as_policy(find_fn), trace[-3:], n=3)
    msg0 = (text + (chr(10) * 2 + notes_text() if notes_text() else "") + chr(10) * 2 + "The finder, already written and checked; call find(scene) in your policy:" + chr(10) + "```python" + chr(10) + find_code + chr(10) + "```" + chr(10)
            + describe_found(last_runs[-1][1] if last_runs else None) + chr(10) + "Write policy(scene) now.")
    msg = msg0
    for i in range(tries):
        t_try = time.time()
        POLICY_TEMP["t"] = min(0.8, 0.2 + 0.3 * i)
        reply = ask_model(STRAT_SYSTEM, msg, pics if len(pics) > 1 else image)
        tr = {"stage": "policy", "prompt": msg, "reply": reply, "secs": round(time.time() - t_try, 1), "problem": None, "file": None}
        rec["tries"].append(tr)
        try:
            code = join_find(find_code, reply)
            fn = compile_policy(code)
            problem = self_check(fn, trace, i == 0)
        except Exception as e:
            problem = f"it does not compile: {repr(e)[:160]}"
        tr["problem"] = problem
        if problem is None:
            model_notes(reply)
            end_record(rec, "accepted")
            return code, fn, i
        log(f"[policy try {i + 1} failed] {problem}")
        note(f"policy try failed: {problem[:150]}")
        tr["file"] = getattr(save_policy(reply, f"REJECTED (try {i + 1}): {problem}", "rejected"), "name", None)
        msg = msg0 + chr(10) * 2 + "Your previous answer:" + chr(10) + "```python" + chr(10) + reply + chr(10) + "```" + chr(10) + f"Problem: {problem}." + chr(10) + "Write the complete corrected function, kept short (under 50 lines)."
    end_record(rec, "not installed")
    raise ValueError(problem)


def spec_problem(fn, spec):
    """Run the policy over the recorded window like the live agent and grade the boxes it reports on the marked frames: (a sentence about what is wrong or None, a rank: higher is closer to the test cases)."""
    runs = perception_run(fn, spec["window"])
    problem = perception_numbers(runs)
    if problem is not None:
        return problem, -1.0
    seens = [runs[i][1] for i in spec["idx"]]
    nums, bad = SP.grade(spec["frames"], seens, spec["window"][0]["w"], strict_none=False)
    (pl_ok, pl_n), (ob_ok, ob_n) = nums["player"], nums["objects"]
    return bad, (pl_ok / pl_n if pl_n else 1.0) + (ob_ok / ob_n if ob_n else 1.0) - 0.5 * nums["junk_frames"]


def review_policy(fn, trace):
    """The perception review of a policy that passed the self-check: (problem sentence or None, the drawn sheet or None)."""
    runs = perception_run(fn, trace)
    problem = perception_numbers(runs)
    sheet = review_sheet(runs)
    if problem is None and sheet is not None:
        say = review_line(sheet)
        log("[review] " + say)
        if not say.upper().startswith("OK"):
            problem = "a reviewer looking at the boxes you recorded, drawn on four recorded frames (cyan = player, red = hazards, yellow = targets), said: " + say
    return problem, sheet


def write_policy(text, image, trace, tries=3, end_image=None, full=None):
    """Ask the model for a policy; if it does not compile or fails the self-check, show it the error and ask again.
    The model first states what it sees now (and what ended the last attempt); that line is added to the prompt."""
    rec = begin_record(image)
    seen = []
    try:
        seen = ["What the screen shows now: " + see_line(image, "In one line: where is the player, and what are the hazards, targets or buttons?")]
        if end_image is not None:
            seen.append("The last frame before the previous attempt ended: " + see_line(end_image, "This is the last frame before the player lost or the run ended. In one line: what most likely ended it?"))
        text += chr(10) * 2 + chr(10).join(seen)
        log("[observation] " + " | ".join(seen))
    except Exception as e:
        log(f"[observation failed] {repr(e)[:120]}")
    spec, menu = None, False
    if SPEC:
        try:
            game = FILES["game"]
            if SPEC_CACHE["game"] == game and SPEC_CACHE["spec"] is not None and time.time() - SPEC_CACHE["t"] < SPEC_KEEP_S:
                spec = SPEC_CACHE["spec"]
            else:
                t_spec = time.time()
                spec = make_spec(trace, text.split(chr(10) * 2)[0])
                rec["spec_secs"] = round(time.time() - t_spec, 1)
                if spec is not None and spec.get("menu"):
                    menu, spec = True, None                       # not cached: the next write looks again
                else:
                    SPEC_CACHE.update(game=game, t=time.time(), spec=spec)
            if spec is not None:
                text += (chr(10) * 2 + "PLAN (thought out before the code; follow it):" + chr(10) + spec["plan"] if spec["plan"] else "")
                if SPEC_TESTS:
                    text += chr(10) * 2 + "TEST CASES: your policy is run on recorded frames and what it reports in scene.state['seen'] is compared with this (pixels; centre x, y and size w x h):" + chr(10) + SP.describe(spec["frames"]) \
                    + chr(10) + "It must box the player in the frames that have one and box most hazards and targets. The marks come from a quick look and may be a little off: aim for the real objects."
                cols = spec.get("colours", "") if SPEC_TESTS else ""          # colours measured inside the marked boxes inherit their mistakes: shown only with the test cases
                if cols:
                    text += chr(10) * 2 + "MEASURED COLOURS (read from the pixels inside those marked boxes, not guessed; use them, with a tolerance of about 40 per channel, for scene.color_mask):" + chr(10) + cols
                log("[spec] " + SP.describe(spec["frames"]).replace(chr(10), " | ")[:600])
        except Exception as e:
            spec = None
            log(f"[spec failed] {repr(e)[:160]}")
    if menu and FILES.get("menu_waits", 0) < MENU_WAITS_MAX:
        rec["seen"] = seen
        end_record(rec, "not started: no player on any test frame")
        raise NotPlaying("no player on any test frame")
    looked = []
    if LOOK and full is not None:
        try:
            t_look = time.time()
            lk = look(full, text.split(chr(10) * 2)[0])
            looked = lk["crops"]
            rec["look"] = {"raw": lk["raw"], "secs": round(time.time() - t_look, 1), "crops": [{"box": c["box"], "label": c["label"], "colour": c["colour"]} for c in looked]}
            try:
                POLICY_DIR.mkdir(parents=True, exist_ok=True)
                lk["grid"].save(POLICY_DIR / f"write_{rec['id']:02d}_grid.jpg", quality=80)
                for k, c in enumerate(looked):
                    c["image"].save(POLICY_DIR / f"write_{rec['id']:02d}_crop{k + 1}.jpg", quality=90)
            except OSError:
                pass
            log("[look] " + " | ".join(f"{c['label']} {c['box']} colour {c['colour']}" for c in looked))
        except Exception as e:
            log(f"[look failed] {repr(e)[:120]}")
    rs = FILES.get("restart")
    pics = [image]
    if rs:
        pics.append(rs["thumb"])                                      # a second picture, sent as its own image
        pos = f" The button is near ({rs['button_px'][0]:.0f}, {rs['button_px'][1]:.0f}) of a {rs['w']}x{rs['h']} screen (a rough guess)." if rs.get("button_px") else ""
        text += (chr(10) * 2 + f"There are two pictures. Picture 1: the screen now. Picture 2: a {rs['kind']} screen seen at {rs['t']:.0f} s ({rs['note']}), where the game is not being played.{pos} "
                 "When the policy sees a screen like picture 2 it must click the button that continues or restarts the game: return ['Mouse'], (x, y) with x, y found in the pixels "
                 "(a template cut from the button, or its colour), not a guessed position. On screens like picture 1 it plays as before.")
        rec["restart"] = {k: rs[k] for k in ("kind", "t", "note", "image") if k in rs}
    text_nolook, pics_nolook = text, list(pics)
    if looked:
        text += chr(10) * 2 + look_text(looked, len(pics) + 1)
        pics += [c["image"] for c in looked]
    msg = text
    rec["seen"] = seen
    spec_record(rec, spec)
    if TWO_STAGE:
        return write_two_stage(rec, text_nolook, seen, image, pics_nolook, looked, trace, tries)
    best = None
    for i in range(tries):
        t_try = time.time()
        POLICY_TEMP["t"] = min(0.8, 0.2 + 0.3 * i)
        code = ask_model(SYSTEM + (SEEN_TEXT if (REVIEW or SPEC) else ""), msg, pics if len(pics) > 1 else image)
        tr = {"prompt": msg, "reply": code, "secs": round(time.time() - t_try, 1), "problem": None, "file": None}
        rec["tries"].append(tr)
        soft = False
        try:
            fn = compile_policy(code)
            problem = self_check(fn, trace, i == 0)
            if problem is None and spec is not None and SPEC_TESTS:
                problem, rank = spec_problem(fn, spec)          # the test cases advise: a policy that runs but misses them is still used (the best one) when the tries run out
                soft = problem is not None
                if soft and (best is None or rank > best[0]):
                    best = (rank, code, fn)
            elif problem is None and REVIEW:                   # no test cases: the model looks at its own boxes drawn on recorded frames instead
                problem, sheet = review_policy(fn, trace)
                soft = problem is not None
                if sheet is not None:
                    try:
                        POLICY_DIR.mkdir(parents=True, exist_ok=True)
                        sheet.save(POLICY_DIR / f"review_{FILES['game']}_{FILES['n'] + 1:02d}_try{i + 1}.jpg", quality=85)
                    except OSError:
                        pass
        except Exception as e:
            problem = f"it does not compile: {repr(e)[:160]}"
        if problem is not None and any(code.strip() == t["reply"].strip() for t in rec["tries"][:-1]):
            problem += ". This is the same code as an earlier try: do something different (another way to find the player and the objects)"
        tr["problem"] = problem
        if problem is None:
            end_record(rec, "accepted")
            return code, fn, i
        if soft and i == tries - 1:                      # out of tries and the code runs: use it (the best against the test cases), the doubt stays in the log
            if best is not None:
                code, fn = best[1], best[2]
            log(f"[{'spec' if spec is not None else 'review'} unresolved after {tries} tries, using the {'best ' if best is not None else ''}policy anyway] {problem}")
            end_record(rec, f"accepted anyway ({'spec' if spec is not None else 'review'} unresolved)")
            return code, fn, i
        log(f"[policy try {i + 1} failed] {problem}")
        tr["file"] = getattr(save_policy(code, f"REJECTED (try {i + 1}): {problem}", "rejected"), "name", None)
        nl = chr(10)
        msg = (text + nl + nl + "Your previous answer:" + nl + "```python" + nl + code + nl + "```" + nl
               + f"Problem: {problem}." + nl + "Write the complete corrected function, kept short (under 50 lines).")
    end_record(rec, "not installed")
    raise ValueError(problem)


WRITES = {"n": 0, "system": False}


def begin_record(image):
    """One record per policy write (policy_writes.jsonl next to the log): what the model saw, the prompts, every reply and why it failed. For pages/2_Code_writing.py (streamlit run viewer_app.py)."""
    WRITES["n"] += 1
    rec = {"id": WRITES["n"], "game": FILES["game"], "el": FILES.get("el"), "kind": FILES.get("kind"), "t0": time.time(), "image": None, "seen": [], "spec": None, "tries": []}
    try:
        POLICY_DIR.mkdir(parents=True, exist_ok=True)
        rec["image"] = f"write_{rec['id']:02d}_screen.jpg"
        image.save(POLICY_DIR / rec["image"], quality=80)
    except Exception:
        rec["image"] = None
    return rec


def spec_record(rec, spec):
    if spec is None:
        return
    files = []
    for k, i in enumerate(spec["idx"]):
        try:
            name = f"write_{rec['id']:02d}_spec{k + 1}.jpg"
            _image_of(spec["window"][i]).save(POLICY_DIR / name, quality=80)
            files.append(name)
        except Exception:
            files.append(None)
    rec["spec"] = {"plan": spec["plan"], "plan_prompt": spec.get("plan_prompt"), "frames": spec["frames"], "raws": spec.get("raws"), "images": files,
                   "screen": [spec["window"][0].get("w"), spec["window"][0].get("h")]}


def end_record(rec, outcome):
    rec["t1"], rec["outcome"] = time.time(), outcome
    try:
        POLICY_DIR.mkdir(parents=True, exist_ok=True)
        if not WRITES["system"]:
            (POLICY_DIR / "write_system.txt").write_text(SYSTEM + (SEEN_TEXT if (REVIEW or SPEC) else ""), encoding="utf8")
            WRITES["system"] = True
        with (LOG.parent / "policy_writes.jsonl").open("a", encoding="utf8") as f:
            f.write(json.dumps(rec, default=str) + chr(10))
    except Exception:
        pass


POLICY_DIR = LOG.parent / "policies"     # every written policy as a .py file next to the log (the run folder on Kaggle), rejected ones too
FILES = {"game": "game", "n": 0}         # game tag and a running number for the file names


def save_policy(code, header, kind="policy"):
    """Write a policy to policies/<kind>_<game>_<n>.py with a comment header; returns the path (None when the folder cannot be written)."""
    FILES["n"] += 1
    path = POLICY_DIR / f"{kind}_{FILES['game']}_{FILES['n']:02d}.py"
    try:
        POLICY_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text("# " + header.replace(chr(10), " ") + chr(10) + code.rstrip() + chr(10), encoding="utf8")
        return path
    except OSError:
        return None


def note_file(path, line):
    """Append a result line to a saved policy file."""
    if path is not None:
        try:
            with path.open("a", encoding="utf8") as f:
                f.write("# " + line + chr(10))
        except OSError:
            pass


def log(msg):
    try:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with LOG.open("a", encoding="utf8") as f:
            f.write(msg + "\n")
    except OSError:
        pass
    print(msg, flush=True)


class Agent:
    def __init__(self):
        self.base = BaseAgent()
        self.pool = ThreadPoolExecutor(1)
        self.reset_game()

    def reset_game(self):
        self.key = None
        self.policy, self.code, self.pending = None, None, None
        self.history = []                      # (code, survived_seconds)
        self.prev_gray, self.motion = None, []
        self.alive, self.alive_since, self.static_n = False, None, 0
        self.prev_scene, self.prev_t = None, None
        self.last_img = None                   # newest frame of the running attempt
        self.trace = []                        # recent scenes, used to self-check new policies
        self.errors = 0
        self.retry_at = -1e9
        self.screens, self.screen_t, self.screen_id, self.screen_kind = [], -1e9, 0, None     # the screen ledger (kept in memory: kind, note, button; thumbnails of the newest screens that need a restart)
        self.last_keys = []
        self.stats = {a: [] for a in ARMS}     # per arm: (survival seconds, planner score reading or None) per attempt
        self.duds = collections.Counter()      # attempts of an arm that could not be credited to it
        self.candidate, self.fails = None, 0   # newest policy rewrite (trial), failed writes
        self.arm = ARMS[0]
        self.used_policy = False
        self.idle_rewrites, self.files = 0, {}                 # files: policy code -> the .py file it was saved to
        self.pol_recent, self.ledger_of, self.idle_asked, self.last_share = collections.deque(maxlen=40), None, False, None   # ledger: 1 per recent policy step that pressed nothing; kept across attempts (a still screen makes attempts flicker)
        self.periodic, self.last_el = False, 0.0
        self.pstate = {}                       # scene.state of the running policy
        self.lib = PA.ObjectLibrary()          # pictures of the movers seen in this game: outlives the policies, so a rewrite starts with what the last one learned
        self.frames, self.prev_frames = collections.deque(maxlen=4), []
        self.restart_tries, self.restart_t, self.restarts = 0, -1e9, 0     # scripted restarts: presses since the screen last moved, time of the last one, total
        self.watch_t, self.watch_off, self.cmds = -1e9, False, collections.deque(maxlen=8)      # watchdog: time of the last look, whether the general agent holds the screen because it said stuck, the last inputs played
        self.commit_from = None                # game time the playing policy started its commit window
        self.lost, self.found, self.ctl_off = 0, 0, False      # steps without / with the player in view, and whether the general agent has the screen for that reason
        self.gate_seen = None                  # the last answer of eligible() that was logged
        self.big_change, self.wake_until, self.wake_last, self.wake_reason, self.wakes = 0.0, -1e9, -1e9, "", collections.Counter()   # wake events
        self.ask_kind, self.written_t = "after_death", None   # why the running request was made (first / idle / periodic / after_death) and the game time of the last request
        self.cur, self.versions = None, []                    # stats of the running policy, and of the ones it replaced: {code, t0, steps, idle, outs}
        self.attempts, self.ops = [], collections.Counter()   # memory: one record per finished attempt
        C.MEMORY = ""
        self.rng = random.Random(0)

    def eligible(self):
        """May the controller play this game? With GGA_CODE_KIND=hostile only when the coach's THREAT line says hostile and the game is real-time (not turn-based or slow); until the coach has spoken the general agent plays."""
        if KIND == "any":
            return True
        g = self.base.general
        gm = getattr(g, "game_model", None) or {}
        pace = getattr(getattr(g, "nt", None), "pace", "unknown")
        ok = str(gm.get("THREAT", "")).lower().startswith("hostile") and pace not in ("turn", "slow")
        if ok != self.gate_seen and gm.get("THREAT"):
            self.gate_seen = ok
            log(f"[controller] {'on' if ok else 'off'}: coach says THREAT {str(gm.get('THREAT'))[:60]!r}, pace {pace}")
        return ok

    def committed(self, el):
        """Inside the commit window: the policy that is playing has not had COMMIT_S seconds yet, so suspicion alone must not take the screen from it."""
        return COMMIT_S > 0 and self.commit_from is not None and el - self.commit_from < COMMIT_S

    def wake(self, reason, el):
        """A wake event: the general agent plays for WAKE_HOLD_S and the policy is rewritten from this screen (the request carries the reason). False when it is off, no policy plays, or one just happened."""
        kind = reason.split(":")[0]
        cool = WAKE_COOLDOWN_S * (2 ** min(3, self.wakes[kind])) if kind.startswith("the policy asked") else WAKE_COOLDOWN_S      # a policy that keeps asking for help is not fixed by being asked again at once
        if not WAKE or self.arm != "code" or self.policy is None or el - self.wake_last < cool or self.committed(el):
            return False
        hold = WAKE_HANDOFF_HOLD_S if kind.startswith("the policy asked") else WAKE_HOLD_S
        self.wake_last, self.wake_until, self.wake_reason = el, el + hold, reason
        self.wakes[kind] += 1
        log(f"[wake] {reason} at {el:.0f} s: the general agent plays for {hold:g} s, the policy is rewritten from this screen")
        if self.fails < 3 and self.pending is None and self.candidate is None:
            self.want_rewrite, self.periodic = True, True
        return True

    # -- screen state -----------------------------------------------------------------------------------
    def _alive(self, img, el):
        gray = np.asarray(img.convert("L").resize((80, 50)), dtype=np.float32)
        diff = 0.0 if self.prev_gray is None else float(np.abs(gray - self.prev_gray).mean())
        self.big_change = 0.0 if self.prev_gray is None else float((np.abs(gray - self.prev_gray) > 40).mean())      # share of the screen that jumped: a scene change, not sprites moving
        self.prev_gray = gray
        self.prev_frames = list(self.frames)               # the 4 frames before this one, for scene.past_rgb / scene.diff
        self.frames.append(img)
        self.motion = (self.motion + [diff > 0.35])[-4:]
        moving = sum(self.motion) >= 2
        if moving:
            self.static_n = 0
            if self.alive and el - self.alive_since >= ATTEMPT_MAX_S:     # time limit: close this attempt, open the next
                self.on_death(el - self.alive_since)
                self.alive_since = el
                self.start_attempt()
            if not self.alive:
                self.alive, self.alive_since = True, el
                self.restart_tries = 0
                self.start_attempt()
        else:
            self.static_n += 1
            if self.alive and self.static_n >= 6:          # ~1.2 s without motion: the attempt ended
                survived = el - self.alive_since - 1.2
                self.alive = False
                if survived >= MIN_ATTEMPT_S:          # shorter blips are screen flicker, not attempts
                    self.on_death(survived)
        return self.alive

    def _rewards(self):
        """Per-arm reward lists. Survival time is the default; the planner's SCORE readings replace it only when every
        attempt so far (all arms) has one, so the two scales are never mixed."""
        entries = [e for v in self.stats.values() for e in v]
        use_score = bool(entries) and all(e[1] is not None for e in entries)
        return {a: [e[1] if use_score else e[0] for e in v] for a, v in self.stats.items()}, use_score

    def pick_arm(self):
        """Every arm once, then sample by softmax of mean reward (relative to the best arm): good arms get most attempts,
        the others keep a share. Score is the best single attempt, so trying the others costs little. "code" waits for a policy."""
        cands = [a for a in ARMS if a != "code" or self.policy is not None] or [ARMS[0]]      # no policy yet and "code" the only arm: still "code" (the general agent plays until one is written)
        untried = [a for a in cands if not self.stats[a] and self.duds[a] < 2]
        if untried:
            return untried[0]
        rewards, _ = self._rewards()
        means = {a: sum(v) / len(v) for a, v in rewards.items() if v and a in cands}
        if not means:
            return cands[0]
        top = max(means.values()) or 1.0
        arms = list(means)
        return self.rng.choices(arms, [math.exp(means[a] / top / ARM_TEMP) for a in arms])[0]

    def _watch(self, img, el):
        """Queue one look at the screen on the helper thread; its answer switches the controller off (stuck) or back on (playing)."""
        thumb = img.copy(); thumb.thumbnail((768, 480))
        cmds = list(self.cmds)

        def done(say):
            stuck = say.upper().lstrip(" *\"'").startswith("STUCK")
            if stuck != self.watch_off:
                log(f"[watchdog] {'stuck' if stuck else 'playing again'} at {el:.0f} s: {say[:140]}")
            self.watch_off = stuck
        J.submit_job("watch", lambda: watch_line(thumb, cmds), done, max_age=20.0)

    def _note_screen(self, img, el):
        """Queue one look at the screen on the helper thread; the answer goes to screens.jsonl and, when the screen needs a restart, is kept with its picture for the policy writer. Returns whether a job was queued."""
        thumb = img.copy(); thumb.thumbnail((640, 400))
        w, h = img.size

        def done(say):
            rec = parse_screen(say)
            if rec is None:
                return
            self.screen_id += 1
            rec.update(id=self.screen_id, t=round(el, 1), w=w, h=h, image=None)
            if rec["button"]:
                rec["button_px"] = (rec["button"][0] * w / 100, rec["button"][1] * h / 100)
            try:
                POLICY_DIR.mkdir(parents=True, exist_ok=True)
                rec["image"] = f"screen_{rec['id']:03d}.jpg"
                thumb.save(POLICY_DIR / rec["image"], quality=70)
                with (LOG.parent / "screens.jsonl").open("a", encoding="utf8") as f:
                    f.write(json.dumps(rec, default=str) + chr(10))
            except OSError:
                rec["image"] = None
            if rec["kind"] in NEEDS_RESTART:
                rec["thumb"] = thumb
                for old in [r for r in self.screens if "thumb" in r][:-2]:
                    old.pop("thumb")                                   # only the newest few pictures stay in memory
            self.screens = (self.screens + [rec])[-40:]
            if rec["kind"] != self.screen_kind:
                self.screen_kind = rec["kind"]
                log(f"[screen] {rec['kind']} at {el:.0f} s: {rec['note']}" + (f" | button ~({rec['button'][0]:.0f}%, {rec['button'][1]:.0f}%)" if rec["button"] else ""))
        return J.submit_job("screens", lambda: screen_line(thumb), done, max_age=10.0)

    def _restart_screen(self):
        """The newest recorded screen that needs a restart (with its picture), or None."""
        return next((r for r in reversed(self.screens) if "thumb" in r), None)

    def start_attempt(self):
        self.lost, self.found, self.ctl_off = 0, 0, False
        self.commit_from = None
        self.arm = self.pick_arm()
        self.used_policy = False
        self.ops = collections.Counter()
        if self.policy is None and "code" in ARMS and self.fails < 3:
            self.want_rewrite = True                           # (re)try writing the first policy during this attempt
        if self.arm == "code":
            if self.candidate is not None:                     # trial of the newest rewrite for one attempt
                (self.code, self.policy), self.candidate = self.candidate, None
            elif self.history:                                 # otherwise play the best policy seen so far
                best = max(self.history, key=lambda h: h[1])
                self.code, self.policy = best[0], best[2]
        for k, v in ARM_KNOBS[self.arm].items():
            setattr(C, k, v)

    def attempt_score(self):
        """Largest number the planner read as the score during this attempt (None if it read none)."""
        g = self.base.general
        vals = [float(m.group(0).replace(",", "")) for t, text in (list(g.score_all) if g is not None else []) if t >= (self.alive_since or 0)
                for m in [re.search(r"\d[\d,]*\.?\d*", text)] if m]
        return max(vals) if vals else None

    def note_cmd(self, cmd):
        """Count what this attempt played (verb + key; waits and start taps left out) for the attempt memory."""
        for part in re.split(r"[;|]", re.sub(r"^\[[\w+]+\]\s*", "", cmd or "")):
            w = part.split()
            if not w or w[0] in ("wait", "skip", "continue", "none"):
                continue
            key = " ".join(w[:2]) if w[0] in ("hold", "tap", "press", "key") else w[0]
            if key not in ("tap Space", "tap Enter"):
                self.ops[key] += 1

    def remember(self, arm, survived, score=None):
        """Memory shown to the planner and the actor: what each recent attempt did and how long it lasted."""
        top = ", ".join(f"{k} x{n}" for k, n in self.ops.most_common(3)) or "nothing much"
        self.attempts.append(dict(n=len(self.attempts) + 1, arm=arm, secs=round(survived, 1), ops=top, score=score))
        best = max(self.attempts, key=lambda a: a["secs"])
        rows = [f"  #{a['n']} ({a['arm']}): survived {a['secs']}s" + (f", score {a['score']:g}" if a['score'] is not None else "")
                + f", mostly {a['ops']}" for a in self.attempts[-8:]]
        C.MEMORY = ("Earlier attempts in this game (survival time is the progress measure):" + chr(10) + chr(10).join(rows) + chr(10)
                    + f"Best so far: #{best['n']} ({best['secs']}s). Do more of what the best attempt did and change what the short attempts did.")

    def on_death(self, survived):
        score = self.attempt_score()
        if self.arm == "code" and not self.used_policy:        # no policy ran: the general agent played, do not credit "code"
            self.duds["code"] += 1
            log(f"[attempt] arm=code had no working policy, survived {survived:.1f}s (not counted)")
            self.remember("general", survived, score)
            return
        self.remember(self.arm, survived, score)
        self.stats[self.arm].append((round(survived, 1), score))
        rewards, use_score = self._rewards()
        summary = {a: f"{len(v)}x mean {sum(v) / len(v):.1f}" for a, v in rewards.items() if v}
        if self.arm == "code" and self.code:
            self.history.append((self.code, round(survived, 1), self.policy))
            note(f"a policy played an attempt: survived {survived:.1f} s, score {score}")
            note_file(self.files.get(self.code), f"attempt {len(self.attempts)}: survived {survived:.1f}s score={score}"
                      + (f" idle={100 * sum(self.pol_recent) / len(self.pol_recent):.0f}%" if self.pol_recent else ""))
        self.last_share = sum(self.pol_recent) / len(self.pol_recent) if self.pol_recent else None
        idle = f" idle={100 * self.last_share:.0f}%" if self.last_share is not None else ""
        log(f"[attempt] arm={self.arm} survived {survived:.1f}s score={score}{idle} | reward={'score' if use_score else 'survival'} {summary}")
        if self.arm == "code" and self.candidate is None and self.fails < 3:
            self.want_rewrite = True

    # -- policy versions --------------------------------------------------------------------------------
    def _span(self, t0):
        """First and last number the planner read as the score from game time t0 on (None, None when it read none). score_all is the list of every reading."""
        g = self.base.general
        vals = []
        for t, text in (list(g.score_all) if g is not None else []):
            m = re.search(r"\d[\d,]*\.?\d*", text) if t >= t0 else None
            if m:
                try:
                    vals.append(float(m.group(0).replace(",", "")))
                except ValueError:
                    pass
        return (vals[0], vals[-1]) if vals else (None, None)

    def _kpi(self, v, now):
        """One line on how a policy version did: steps, share of steps that pressed nothing, its most used outputs, the score readings during its life."""
        a, b = self._span(v["t0"])
        top = ", ".join(f"{'+'.join(k) or 'nothing'} x{n}" for k, n in v["outs"].most_common(3))
        ms = f", {v.get('ms', 0.0) / max(1, v['steps']):.0f} ms per step" if v.get("ms") else ""
        return (f"ran {v['steps']} steps over {now - v['t0']:.0f} s{ms}, pressed nothing in {100 * v['idle'] / max(1, v['steps']):.0f}% of them, most used: {top or 'n/a'}; "
                + (f"score readings {a:g} -> {b:g}" if a is not None else "no score readings"))

    def _install(self, code, fn, el):
        """Play this policy now; the one it replaces goes to the version list with its numbers."""
        if self.cur is not None:
            old = self.cur
            old["end"] = el
            self.versions = (self.versions + [old])[-6:]
            note_file(self.files.get(old["code"]), "retired: " + self._kpi(old, el))
        self.policy, self.code = fn, code
        self.cur = dict(code=code, fn=fn, t0=el, steps=0, idle=0, outs=collections.Counter())
        self.pol_recent.clear(); self.ledger_of = fn

    def _rollback(self, el):
        """The new policy presses nothing: bring back the earlier version that did best (most steps with keys pressed, then the highest last score reading)."""
        good = [v for v in self.versions if v["steps"] >= IDLE_MIN_STEPS and v["idle"] < 0.5 * v["steps"]]
        if not good:
            return False
        best = max(good, key=lambda v: (self._span(v["t0"])[1] or 0, v["steps"]))
        log(f"[policy rollback] back to the version written at {best['t0']:.0f} s: " + self._kpi(best, best.get("end", el)))
        self._install(best["code"], best["fn"], el)
        return True

    # -- policy writing ---------------------------------------------------------------------------------
    def _brief(self, info):
        return f"Game: {info.get('title') or 'unknown'}\nBrief: {info.get('description')}\nControls: {info.get('controls')}"

    def _request(self, info, img, scn):
        text = [self._brief(info)] + (["Blobs measured now (pixel coordinates):", S.describe(scn)] if BLOBS else [])
        if self.history and self.ask_kind not in ("periodic", "idle"):
            code, secs, _ = max(self.history, key=lambda h: h[1])
            last = self.history[-1][1]
            text.append(f"Your best policy so far ran {secs} s before the attempt ended (the last attempt ran {last} s, "
                        f"{len(self.history)} attempts). The best one was:" + chr(10) + "```python" + chr(10) + code + chr(10) + "```")
            text.append("Write an improved version: fix what likely went wrong (wrong blob chosen as the player, wrong direction, too slow to avoid hazards).")
        elif self.ask_kind in ("periodic", "idle") and self.code:        # a rewrite of the running policy (found idle, or on the timer)
            text.append("The policy running now is:" + chr(10) + "```python" + chr(10) + self.code + chr(10) + "```")
        else:
            text.append("Write the policy now.")
        if self.cur is not None and self.ask_kind in ("periodic", "idle"):
            now = self.last_el
            text.append("HOW YOUR RUNNING POLICY DID: " + self._kpi(self.cur, now))
            if self.versions:
                text.append("EARLIER VERSIONS (oldest first):" + chr(10) + chr(10).join(f"  v{i + 1}: " + self._kpi(v, v.get("end", now)) for i, v in enumerate(self.versions[-4:])))
            text.append("Rewrite the policy. If the score rose while it played, keep its logic and fix only what is wrong; if it pressed nothing or the score did not move, change how it finds the player and the targets.")
        share = sum(self.pol_recent) / len(self.pol_recent) if self.idle_asked and self.pol_recent else self.last_share
        if share is not None and share >= IDLE_MAX:
            text.append(f"The policy pressed no key in {100 * share:.0f}% of its steps: it did not find the player or a target. "
                        "Pick the player by what it does (it moves when keys are pressed) or by size and position, and always return some key.")
        if self.wake_reason:
            text.append("WHY YOU ARE ASKED NOW: " + self.wake_reason + ". The policy gave up the screen for a moment; check that it still fits what the screen shows now.")
            self.wake_reason = ""
        small = img.copy(); small.thumbnail((768, 480))
        end = None
        if self.history and self.last_img is not None:
            end = self.last_img.copy(); end.thumbnail((768, 480))
        FILES["el"], FILES["kind"] = self.last_el, self.ask_kind
        FILES["restart"] = self._restart_screen()
        return self.pool.submit(write_policy, (chr(10) * 2).join(text), small, list(self.trace), 3, end, full=img.copy())

    def _poll(self):
        if self.pending is not None and self.pending.done():
            try:
                code, fn, tries = self.pending.result()
                self.files[code] = save_policy(code, f"{self.ask_kind}, accepted after {tries + 1} tries, game time {self.last_el:.0f} s")
                if self.policy is None or self.ask_kind in ("idle", "periodic"):      # first, idle replacement or periodic rewrite: play it now
                    self._install(code, fn, self.last_el)
                    self.idle_asked = False
                else:
                    self.candidate = (code, fn)                 # played for one attempt as a trial, then the best is kept
                self.errors, self.fails = 0, 0
                log(f"[new policy #{len(self.history) + 1}, accepted after {tries + 1} tries -> {getattr(self.files[code], 'name', 'not saved')}]\n{code}\n")
            except NotPlaying:
                FILES["menu_waits"] = FILES.get("menu_waits", 0) + 1
                self.want_rewrite, self.retry_at = True, self.last_el + MENU_RETRY_S
                log(f"[policy put off {FILES['menu_waits']}/{MENU_WAITS_MAX}] no player on the test frames: the game has not started, the general agent plays on")
            except Exception as e:
                self.fails += 1
                log(f"[policy rejected, {self.fails} in a row] {repr(e)[:200]}")
            self.pending = None

    # -- Agent API --------------------------------------------------------------------------------------
    def step(self, obs, tools):
        info = obs.info
        key = info.get("game_id"), info.get("description")
        if key != self.key:
            self.reset_game(); self.key = key; self.want_rewrite = True
            FILES["game"] = re.sub(r"[^A-Za-z0-9]+", "_", str(info.get("game_id") or "game"))[:30]; FILES["n"] = 0; FILES["menu_waits"] = 0
        img = Image.open(io.BytesIO(obs.image)).convert("RGB")
        el = obs.elapsed_s
        self.last_el = el
        alive = self._alive(img, el)
        if alive and self.big_change >= WAKE_SHARE:
            self.wake(f"scene change: {100 * self.big_change:.0f}% of the screen changed in one step", el)
        if SCREENS and (el - self.screen_t >= SCREEN_EVERY_S or (self.big_change >= WAKE_SHARE and el - self.screen_t >= 1.0)):
            if self._note_screen(img, el):
                self.screen_t = el
        self._poll()
        dt = None if self.prev_t is None else el - self.prev_t
        scn = S.analyze(img, self.prev_scene, dt) if alive else None
        if alive:
            self.prev_scene, self.prev_t = scn, el
            self.last_img = img
            scn["_keys"] = list(self.last_keys)                       # what was held on the step before this scene: the perception check wants to know if keys were pressed
            if "_small" not in scn:                                   # recorded pixels for the self-check and the perception review (scene2 sets its own)
                scn["_small"] = np.asarray(img.resize((max(1, scn["w"] // 4), max(1, scn["h"] // 4))), dtype=np.uint8)
            self.trace = (self.trace + [{k: v for k, v in scn.items() if k not in ("_cand", "_g")}])[-60:]        # the tracker's candidates and grey picture stay with prev_scene only
            wants = "code" in ARMS and (self.arm == "code" or self.policy is None) and self.eligible()
            if (POLICY_EVERY_S > 0 and self.policy is not None and self.arm == "code" and not self.want_rewrite and self.pending is None
                    and self.written_t is not None and el - self.written_t >= POLICY_EVERY_S and self.fails < 3):
                self.want_rewrite = True                          # the periodic rewrite: from the current screen and the numbers of the running policy
                self.periodic = True
            if wants and self.want_rewrite and self.pending is None and self.candidate is None and el - self.alive_since >= SETTLE_S and el >= self.retry_at:
                self.want_rewrite = False
                self.ask_kind = "first" if self.policy is None else "idle" if self.idle_asked else "periodic" if self.periodic else "after_death"
                self.periodic, self.written_t = False, el
                self.pending = self._request(info, img, scn)
        else:
            self.prev_scene, self.prev_t = None, None
        if (not alive and FAST_RESTART and self.arm == "code" and self.policy is not None and self.restart_tries < RESTART_TRIES and self.eligible()
                and restart_key(getattr(self.base.general, "game_model", {}).get("START"))):
            key = restart_key(self.base.general.game_model.get("START"))
            press = el - self.restart_t >= RESTART_GAP_S
            if press:
                self.restart_t, self.restart_tries, self.restarts = el, self.restart_tries + 1, self.restarts + 1
                if self.restarts == 1:
                    log(f"[restart] the controller presses {key} itself after a death (the coach's START line), {RESTART_TRIES} tries, then the general agent")
            a = Action("sequence", {"steps": [{"keys": [key] if press else [], "duration_ms": 200}]})
            a.meta = {"arm": "code", "mode": "restart", "cmd": f"tap {key}" if press else "wait", "notes": "", "reply": "", "frozen": 0}
            return a
        if alive and self.arm == "idle":                      # baseline: press nothing while the game runs
            a = Action("sequence", {"steps": [{"keys": [], "duration_ms": 200}]})
            a.meta = {"arm": "idle", "mode": "idle", "cmd": "none", "notes": "", "reply": "", "frozen": 0}
            return a
        if WATCHDOG and alive and self.arm == "code" and self.policy is not None and not self.committed(el) and el - self.watch_t >= (WATCH_BACK_S if self.watch_off else WATCH_EVERY_S):
            self.watch_t = el
            self._watch(img, el)
        if alive and self.arm == "code" and self.policy is not None and el >= self.wake_until and (not self.watch_off or self.committed(el)) and self.eligible():
            try:
                t_pol = time.perf_counter()
                self.pstate.pop("seen", None)
                out = self.policy(_view(PA.PolicyScene(scn["w"], scn["h"], scn["blobs"] if BLOBS else [], el - self.alive_since, rgb=lambda: np.asarray(img, dtype=np.uint8), state=self.pstate, lib=self.lib,
                                                        past=lambda k, fr=self.prev_frames: np.asarray(fr[-k], dtype=np.uint8) if len(fr) >= k else None)))
                t_pol = time.perf_counter() - t_pol
                ho = handoff_reason(out)
                if ho is not None:
                    raise Handoff(ho)
                if REVIEW:                                      # a policy that records what it sees plays only while it sees the player
                    sn = seen_of(self.pstate)
                    if sn is None or sn[0] is None:
                        self.lost, self.found = self.lost + 1, 0
                    else:
                        self.lost, self.found = 0, self.found + 1
                    if self.ctl_off and self.committed(el):
                        self.ctl_off = False
                    if not self.ctl_off and self.lost >= LOST_STEPS and not self.committed(el):
                        self.ctl_off = True
                        log(f"[controller] no player in view for {LOST_STEPS} steps at {el:.0f} s: the general agent plays until the policy sees it again")
                    elif self.ctl_off and self.found >= FOUND_STEPS:
                        self.ctl_off = False
                        log(f"[controller] player in view again at {el:.0f} s: the policy plays")
                    if self.ctl_off:
                        raise Lost()
                keys, buttons, aim = parse_out(out, scn["w"], scn["h"])
                self.last_keys = keys
                self.lib.keys = list(keys)
                self.used_policy = True
                if self.ledger_of is not self.policy or self.commit_from is None:
                    self.commit_from = el                                   # a policy starts its commit window at its first step
                if self.ledger_of is not self.policy:                       # a different policy: its own ledger
                    self.pol_recent.clear(); self.ledger_of = self.policy
                    self.pstate.clear()
                    if self.cur is None or self.cur["fn"] is not self.policy:      # a policy that did not come through _install (the best one of an attempt start)
                        self._install(self.code, self.policy, el)
                none = 0 if (keys or buttons or aim) else 1
                self.pol_recent.append(none)
                self.cur["steps"] += 1; self.cur["ms"] = self.cur.get("ms", 0.0) + 1000 * t_pol; self.cur["idle"] += none; self.cur["outs"][tuple(keys + [b.title() + "Mouse" for b in buttons])] += 1
                if (len(self.pol_recent) >= IDLE_MIN_STEPS and sum(self.pol_recent) >= IDLE_MAX * len(self.pol_recent) and not self.idle_asked
                        and self.pending is None and self.candidate is None and self.fails < 3 and self.idle_rewrites < 3):
                    log(f"[policy idle] it pressed nothing in {sum(self.pol_recent)} of its last {len(self.pol_recent)} steps")
                    if not self._rollback(el):
                        self.idle_rewrites += 1
                        self.idle_asked, self.want_rewrite = True, True       # rewrite now, from this frame, not after the attempt ends
                cmd = "hold " + "+".join(keys + [b.title() + "Mouse" for b in buttons]) + (f" @{aim[0]},{aim[1]}" if aim else "") if (keys or buttons or aim) else "none"
                self.note_cmd(cmd)
                self.cmds.append(cmd)
                step = {"keys": keys, "buttons": buttons, "duration_ms": 200}
                if aim:
                    step["x"], step["y"] = aim
                a = Action("sequence", {"steps": [step]})
                a.meta = {"arm": "code", "mode": "code", "cmd": cmd, "notes": (self.code or "")[:300], "reply": "", "frozen": 0, "policy": getattr(self.files.get(self.code), "name", None)}
                return a
            except Lost:
                pass
            except Handoff as h:
                self.wake("the policy asked for help" + (f": {h}" if str(h) else ""), el)
            except Exception as e:
                self.errors += 1
                if self.errors in (1, 20):
                    log(f"[policy error] {repr(e)[:160]}")
        a = self.base.step(obs, tools)
        m = getattr(a, "meta", None) or {}
        if self.alive:
            self.note_cmd(str(m.get("cmd") or ""))
        m["arm"] = self.arm
        a.meta = m
        return a
