"""Offline tests of hand_policies.py (the demo policies): the dungeon route and its handling of walls, bats and a blocked move.
Run from gaming_agent/:  python tests/test_hand.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_loop  # noqa: F401  (import paths)
import hand_policies as H


def grid(rows):
    kinds = {}
    for r, line in enumerate(rows):
        for c, ch in enumerate(line):
            kinds[(r, c)] = {'.': 'floor', '@': 'me', 'S': 'stairs', 'B': 'battery', 'x': 'bat'}.get(ch)
    return {k: v for k, v in kinds.items() if v}


def test_route_goes_round_walls_and_bats_and_respects_blocked_moves():
    k = grid(["@...",
              ".##.",
              "...S"])
    path = H.route(k, (0, 0), [(2, 3)], set())
    assert len(path) == 5 and path[0] in ('ArrowRight', 'ArrowDown'), path
    assert H.route(k, (0, 0), [(2, 3)], {((0, 0), 'ArrowRight'), ((0, 0), 'ArrowDown')}) is None, 'every first move blocked: no route'
    k = grid(["@...S",
              "....."])
    k[(0, 2)] = 'bat'
    p = H.route(k, (0, 0), [(0, 4)], set())
    cells, cur = [], (0, 0)
    for key in p:
        cur = (cur[0] + H.DIRS[key][0], cur[1] + H.DIRS[key][1]); cells.append(cur)
    assert (0, 2) not in cells and (0, 1) not in cells, ('the route keeps off a bat and the tiles beside it', p)


def test_blarglike_policy_presses_space_without_a_player_and_walks_to_the_stairs():
    import numpy as np
    blank = np.zeros((400, 640, 3), np.uint8)
    pol = H.Blarglike()
    assert pol.step(blank, 0.0, {})['keys'] == ['Space']
    px = blank.copy()
    for r in range(3, 12):                                              # a dark corridor, the player on the left, the stairs on the right
        for c in range(6, 24):
            if r == 7:
                y0, x0 = int(H.Y0 + r * H.TILE), int(H.X0 + c * H.TILE)
                px[y0:y0 + 18, x0:x0 + 18] = (9, 35, 60)
    def put(r, c, rgb):
        y0, x0 = int(H.Y0 + r * H.TILE), int(H.X0 + c * H.TILE)
        px[y0 + 4:y0 + 14, x0 + 4:x0 + 14] = rgb
    put(7, 6, (240, 250, 215))
    put(7, 23, (195, 225, 255))
    st = {}
    res = pol.step(px, 1.0, st)
    assert res['keys'] == ['ArrowRight'] and 'stairs' in res['info'], res


if __name__ == '__main__':
    test_route_goes_round_walls_and_bats_and_respects_blocked_moves()
    test_blarglike_policy_presses_space_without_a_player_and_walks_to_the_stairs()
    print('ok')
