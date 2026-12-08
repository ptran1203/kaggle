"""EXPERIMENT ONLY, NEVER FOR A SUBMISSION: hand-written actor prompts per game id, to measure how far prompting alone can go (the barrier).

This breaks the 'no game-specific text' rule on purpose, by the project owner's request (2026-12-06). It is off by default (GGA_HACK=1 turns it on) and covers
only the 4 public games. To remove it: delete this file and the four lines tagged `# HACK` in lv/actor.py (`_act_prompt`); nothing else imports it.

When a game has an entry, its text replaces the coach's block for the actor (the coach may still run; its PACE line still sets turn mode). Coordinates are on the
0-999 grid of the screenshot, commands use the actor's command language.
"""
import os

HACK = os.environ.get('GGA_HACK', '0') == '1'

PROMPTS = {
    'off_line': '''HAND-WRITTEN NOTES FOR THIS GAME (follow them exactly; they come from the game's code)
GAME: Off Line. The screenshot is the playfield. You are the square at the bottom (x about 500, y about 890): a black frame with a blue fill; the fill is your health and empties from the top. A thin GREEN line runs down the middle (x = 500). Score = time your square overlaps the line (about 6 points per second), so staying on the line is everything.
HEALTH: off the line you lose about 1/3 of your health per second (the line turns purple) and die after about 3 s; an orange square that overlaps you drains half your health per pass; a blue square gives back a quarter. The orange and blue squares fall straight down, fast: about 2 s from the top to the bottom, and faster the longer you live.
MOVING: you move only while a key is held, about 450 units per second left or right. `hold ArrowLeft 60` moves you about 27 units, `hold ArrowLeft 120` about 55 (your own width is about 60). You are on the line while the middle of your square is within about 40 units of x = 500. You start on the line.
START / RESTART: on the title screen (big OFF LINE, "press space to start", your last score) send `tap Space` once. After you die the title comes back: `tap Space` again. Nothing else on the title screen.
POLICY (your reply lands about 1.5 s after the screenshot, and squares cross the field in 2 s, so you cannot dodge what you see: do not chase blue squares and do not run from orange ones). One line, one command:
- square on the line (middle within 40 units of 500): `wait 1000`
- square left of the line: `hold ArrowRight 60` (`hold ArrowRight 120` if it is more than 100 units away)
- square right of the line: `hold ArrowLeft 60` (`hold ArrowLeft 120` if it is more than 100 units away)
Never ArrowUp or ArrowDown, never two keys in one line, never a hold over 150 ms.''',

    'asteroid_capitalist': '''HAND-WRITTEN NOTES FOR THIS GAME (follow them exactly)
GAME: Asteroid Capitalist, a space shooter. You are the small GREEN-AND-WHITE ship. Score = dollars shown at the top centre ("$ N"), earned by destroying the RED-AND-WHITE horseshoe-shaped enemy ships. Your bullets are short GREEN dashes, enemy bullets are short BLUE dashes. Grey and brown polygons are asteroids and the red-yellow circle is a sun: touching them hurts. The small green ship icons at the top left are your lives. Controls: WASD move, the mouse aims, holding the left mouse button fires continuously.
START / RESTART: if a menu with a PLAY button is on screen (title or after your last life), `click 500 620`, then play. A normal click fires only one shot.
HOW TO PLAY: you must always be moving AND firing. Every reply is ONE line of the form `hold <key>+Mouse X Y 900`, where X Y is the centre of the nearest red enemy ship and <key> is one of w a s d. Choose the key that moves you away from the nearest asteroid or blue bullet; if nothing threatens you, move sideways across the enemies (a or d) or towards the biggest group of red ships. Examples: `hold d+Mouse 640 430 900`, `hold w+Mouse 300 520 900`.
Aim at where the enemy will be: enemies drift, your input lands about 1.5 s after the screenshot. Do not stand still, do not hold the same key into a screen edge, never use `click` while fighting (it fires once and stops). Keep each hold at most 1200 ms so you can react.''',

    'blarglike': '''HAND-WRITTEN NOTES FOR THIS GAME (follow them exactly)
GAME: Blarglike, a turn-based dungeon crawl. One arrow-key press = one step on the grid. Every step, including bumping into a wall, costs 1 battery (the top line shows "Battery: 22 / 50 | Nutrients: 3 | Floor: 2 | Score"). Score = floor number x nutrients collected, so go DOWN the stairs and collect nutrients on the way. When the battery reaches 0 the run ends: a short line "MISSION SUCCESS, press R to restart" appears at the left edge: send `tap r`.
START: if nothing has started yet, send `tap ArrowRight`.
YOU (the yellow square with a small face). GOAL = the STAIRS (a white-and-blue stairs icon). Orange capsules = batteries (take them when the battery is below 25 or when they are within 3 steps of your path). Small green dots = flowers (nutrients, +score): step on them if they are within 2 steps of your path. Pink or red winged creatures are enemies: do not walk into them, go around. Dark blue ground is floor; the light-blue brick texture is wall.
HOW TO PLAY: ONE reply = ONE `tap ArrowLeft|ArrowRight|ArrowUp|ArrowDown`, nothing else (no wait, no hold, no second command). Look at where the stairs are relative to you and take the step that gets closer along dark floor. Count the steps, name them in your SEE (for example "stairs 6 right 2 down: right, right, ..."). If the last tap showed only a tiny change you bumped a wall: that direction is blocked here, take another one and never repeat a blocked tap. Do not walk back and forth: if you were here two steps ago, take a different way. When the stairs are not visible, walk towards the biggest unexplored dark area.''',

    'cavebots': '''HAND-WRITTEN NOTES FOR THIS GAME (follow them exactly)
GAME: Cavebots, a real-time defence game. Your CORE (a small round white-and-blue unit) sits in a tunnel in a dark-blue cave on the left half. The BEIGE vertical strip in the middle (x about 500-540) is the border to the green field on the right where the mutants come from: the strip can NOT be dug, never click it. Score = seconds your Core survives in one battle; the energy count (Energy: N (+1.0), Iron, Stone) is at the bottom.
START / RESTART: on the title screen `click 500 390` (PLAY). After a defeat or a victory click OK on the message, then `click 500 390` again.
HOW TO PLAY: you survive by building defences, so do this loop and never click the same place twice in a row:
1. BUILD (the most important). The coloured tiles in the tunnel row around the Core (green, lavender, purple, y about 470-580, x about 235-500) are building spots. Hover one and READ the tooltip that appears: it names the build keys and their costs. Command: `hover X Y 400; tap q` (try q, w, e, r on different spots; take what the tooltip offers and what Energy allows). Build generators first (they raise the energy income), then turrets on the spots closest to the beige strip, then bot factories.
2. DIG. Left-click a dark diggable block that touches open ground (the tooltip says "Diggable block, LMB to dig"): `click X Y`. Digging is free and gives Stone. Never dig the beige strip, never click an already open tile.
3. MOVE the Core only if you need a different spot: `rclick X Y` on open ground; right-clicking the Core's own tile does nothing.
If the last input changed nothing, use a different spot or a different kind of input. Do not click the green field. Keep the pointer in the middle of the screen (a pointer at a window edge scrolls the camera).''',
}

TITLES = {'off line': 'off_line', 'asteroid capitalist': 'asteroid_capitalist', 'cavebots': 'cavebots'}


def hack_block(info):
    """The hand-written text for the game in `info` (game_id, else the title), or '' when GGA_HACK is off or the game has none."""
    if not HACK:
        return ''
    gid = (info or {}).get('game_id')
    if gid not in PROMPTS:
        title = str((info or {}).get('title') or '').lower()
        gid = next((v for k, v in TITLES.items() if title.startswith(k)), 'blarglike' if title.startswith('blarglike') else None)
    return PROMPTS.get(gid, '')
