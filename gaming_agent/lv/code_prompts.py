"""Every prompt of the controller writer: the plan, the code, the revision, and the screen sorter."""


WRITER_SYSTEM = """You write a Python control function for a real-time browser game. It runs on the CPU every 0.2 seconds (it must take under 100 ms and never raise) and sees only the picture.

def policy(scene):
    # scene.w, scene.h: screenshot size in pixels
    # scene.rgb: the screenshot as a numpy uint8 array (h, w, 3); x is the column, y the row (y grows downward)
    # scene.t: seconds since this attempt began; scene.state: a dict that lives as long as this policy (keep what you want to remember in it)
    # scene.small(step=4): the screenshot sampled every `step` pixels (16 times fewer pixels at step 4: use it for whole-screen work, multiply coordinates back)
    # scene.past_rgb(k): the screenshot k steps ago (k = 1..4, 0.2 s apart) or None; scene.diff(k, step): how much each pixel changed since then (uint8, None at the start)
    # scene.color_mask(lo, hi): boolean (h, w) mask of pixels whose channels are all between two (r, g, b) triples
    # scene.centroid(mask, rows=None): (x, y, count) of a mask, or None when it is empty
    # np (numpy) and cv2 (OpenCV: inRange, connectedComponentsWithStats, findContours, matchTemplate, morphologyEx, resize ...) are available; nothing else, no imports
    # scene.state['debug'] = anything short: shown to you next to the output when the code is tested on recorded pictures (use it to see what the code found)
    # scene.log('text', frame=True, masks={'name': mask}): keeps a note and this picture (with every color_mask result and your masks painted on it) in the run's review folder; use it when something unexpected happens, e.g. the player was not found
    # return: keys, or (keys, aim)
    #   keys: list of keys to HOLD for the next 0.2 s, e.g. ['ArrowLeft'] or ['ArrowRight', 'ArrowUp'] or [] for none.
    #         Allowed: ArrowLeft ArrowRight ArrowUp ArrowDown Space Enter Shift Control, single letters a-z, and 'Mouse' (hold the left mouse button) or 'RightMouse'
    #   aim: optional (x, y) in screenshot pixels to point the mouse at (also where a 'Mouse' click lands)
    #   return 'handoff' to let the general agent play this step

You get pictures of the game taken over the last 30 seconds, a description of the game, its controls (the keys and mouse actions you may use) and a plan. Work out what the player, the hazards and the targets look like (colour, size, shape), find them in the pixels in code, and steer to reach the goal in the brief. Read the real colour of things from the pixels (scene.rgb[y, x]) of what you see, never guess a colour word. Things that move are found with scene.diff; the player is the object that stays on screen and moves when you press keys, hazards usually move on their own. Do not hard-code positions of moving things; ignore text, the score and other HUD, thin bands along the screen edges and specks.
Timing: your keys land about a second after the screenshot you saw, so a rule like "press left when the target is left" overshoots and swings. Use a dead zone wider than one step of movement, press the correcting key for one or two steps, then wait about five steps (count them in scene.state) before correcting again, and press nothing when nothing needs fixing. Aim the mouse where a moving thing will be (its position plus its speed times about one second), not where it is.
If you cannot find the player, do not stand still and do not guess one direction: sweep left for 10 steps then right for 10 steps, and try again on the next step.
Rules: pure Python, no printing, no file or network access, key names inside a list, valid syntax. Keep it under 60 lines; helper functions and constants at module level are fine. Begin the function body with 3 to 5 comment lines that are your plan: `# player: how you recognise it`, `# hazards/targets: how you recognise them`, `# rule: what to press and when`."""


SCREEN_Q = ("This is one screenshot of a browser game. Say what kind of screen it is. Answer in one line: "
            "KIND: playing, menu, death, settings, dialog or other | NOTE: what the screen shows, at most 15 words | "
            "BUTTON: the centre of the button that continues or restarts the game as x y in percent of the picture (0 to 100, x from the left, y from the top), or none. "
            "menu = title or start screen; death = game over, results or retry screen; settings = options or pause screen; dialog = popup, tutorial or story text; playing = the game is running.")

PLAN_Q = ("These are {n} pictures of one browser game, taken over the last 30 seconds, in time order (picture k was taken at these seconds of the run: {times}). {brief}\n"
          "Before any code is written, work out how to do well. Answer with:\n"
          "GOAL: what earns score or keeps the run alive.\n"
          "AVOID: what ends the run.\n"
          "OBJECTS: the player, the hazards and the targets, each with how to tell it apart in pixels (colour, size, shape, whether it moves).\n"
          "ACTIONS: which of the allowed keys or mouse actions to use, and when.\n"
          "Keep the whole answer under 200 words and finish every section.")
OBJ_Q = ("\nIn these pictures every object found by colour and size is boxed in yellow and numbered (numbers are local to each picture). Here is what was measured, in pixels of the real {w}x{h} frame "
         "(position of the centre, width x height, mean colour, and whether a look-alike of the same size was in the same place in the previous picture: 'stays', 'moved dx,dy' or 'new'):\n{table}\n"
         "In OBJECTS, name the player, the hazards and the targets by these numbers and give each one's colour, size and movement from the table, so that two objects of the same colour can be told apart.")
REVISE_Q = ("Your code was run on the {n} pictures above, in order, with the state kept between them (they are seconds apart, so a speed estimated from the state will not look right here). What it did:\n{report}\n"
            "{problem}If the decisions fit what each picture shows, answer exactly KEEP. Otherwise write the complete corrected function in a ```python block (you may change how it finds things or the rules). "
            "{left} correction(s) left after this one.")

PROBE_SYSTEM = "You check beliefs about a game on its real pixels, with small Python snippets, before anything is written. You never write the control function here."

PROBE_Q = """{brief}

You looked at {n} pictures of this game and made this plan:
{plan}

The plan is a guess made from small pictures: colours, sizes and positions may be wrong. Check it on the real pixels before any code is written. The real screenshot is {w}x{h} pixels; the pictures you see were shrunk (and sharpened), so multiply a coordinate read from a picture by about {k:.1f}.
A probe is a short Python snippet (numpy as np, cv2, no imports) that runs on the pictures. It has:
  scenes: a list, scenes[0] is picture 1. Each has scene.rgb (h, w, 3 uint8; scene.rgb[y, x] is the real colour at a place), scene.color_mask(lo, hi), scene.centroid(mask), scene.small(step), scene.diff(k, step), scene.past_rgb(k), scene.w, scene.h
  show(...): prints values for you to read
  mark(i, mask, name): paints a boolean (h, w) mask on picture i and prints how many pixels it selected and where; you then see the marked pictures
For each thing the plan names (the player, hazards, targets, a track or line, the arena), test your belief: read the real colour at a place where you saw it, make a colour mask from it, mark it, and look: does the mask select that thing and nothing else (not nothing, not half the screen)? Print counts for each picture, because a thing that is there in one picture may be absent in another.
{history}{ask}"""

PROBE_MORE = ("Write ONE probe now in a ```python block (it may check several things at once). If every belief in the plan is already checked and the numbers and marked pictures agree, write FACTS instead (format below).\n"
              + "FACTS: one line per thing: name | how to find it in pixels (real colour range, size, where on the screen) | checked: what the probe showed. Then REFUTED: beliefs of the plan that the probes disproved. Under 150 words, no code.")
PROBE_FINAL = ("No more probes. Write FACTS now: one line per thing: name | how to find it in pixels (real colour range, size, where on the screen) | checked: what the probe showed, or 'not checked'. "
               "Then REFUTED: beliefs of the plan that the probes disproved. Under 150 words, no code.")
PROBE_HISTORY = "Your probes so far, with what they printed (the pictures you see now have the masks painted on):\n{history}\n"

ENDS_Q = ("\nPictures {a} to {b} are NOT from the current play: they show the moments before the last run(s) ended, oldest first (the last picture of each group is the final screen). {ends}\n"
          "Add one more line to your answer: WHY: what ended the run, what the running code believed or did at that moment (its keys and debug note), and which belief or rule has to change.")
