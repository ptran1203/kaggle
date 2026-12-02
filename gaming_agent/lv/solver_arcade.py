# Copied verbatim from a public Kaggle notebook (credit to the authors).
# Asteroid Capitalist controller (ArcadeTracker) by lightningv08, from lightningv08 "0.294 | Qwen3.8-Flash-Next 125B + Background Coach" (https://www.kaggle.com/code/lightningv08/0-294-qwen3-8-flash-next-125b-background-coach)
import io

import numpy as np
from PIL import Image
from scipy import ndimage
from gga.protocol import Action


class ArcadeTracker:
    """Track moving sprites and choose a short flight path from the current screen."""

    def __init__(self, sweep=False):
        self.sweep = sweep
        self.player = np.array([200., 112.])
        self.previous = {}
        self.last_time = None
        self.direction = 1

    @staticmethod
    def centers(mask, minimum, radius):
        labels, _ = ndimage.label(ndimage.maximum_filter(mask, size=radius))
        points = []
        for i, box in enumerate(ndimage.find_objects(labels), 1):
            if box is None:
                continue
            ys, xs = box
            if np.count_nonzero(mask[box] & (labels[box] == i)) >= minimum:
                points.append(((xs.start+xs.stop-1)/2, (ys.start+ys.stop-1)/2))
        return np.asarray(points, dtype=float).reshape(-1, 2)

    def tracks(self, group, positions, dt, expected_velocity, gate):
        previous = self.previous.get(group)
        velocities = np.tile(expected_velocity, (len(positions), 1)).astype(float)
        if previous is not None and len(previous[0]) and len(positions) and .05 <= dt <= .6:
            old_pos, old_speed = previous
            extrapolated = old_pos + old_speed*dt
            distances = np.linalg.norm(positions[:, None, :] - extrapolated[None, :, :], axis=2)
            while distances.size:
                i, j = np.unravel_index(np.argmin(distances), distances.shape)
                if distances[i, j] > gate:
                    break
                velocities[i] = .65*(positions[i]-old_pos[j])/dt + .35*old_speed[j]
                distances[i, :] = np.inf
                distances[:, j] = np.inf
        self.previous[group] = positions, velocities
        return velocities

    def step(self, obs, tools):
        with Image.open(io.BytesIO(obs.image)) as screen:
            w, h = screen.size
            view = np.asarray(screen.convert('RGB').resize((400, round(h*400/w))), dtype=np.int16)
        r, g, b = view.transpose(2, 0, 1)
        white = (r > 175) & (g > 175) & (b > 175)
        if white[8:32, 60:340].sum() > 230:
            self.previous.clear()
            self.last_time = None
            return Action('click', {'x': w//2, 'y': round(w*.39)})
        white_near = ndimage.maximum_filter(white, size=5)
        green = (g > r+24) & (g > b+32) & (g > 105) & white_near
        green[:10] = False
        ships = self.centers(green, 3, 5)
        if len(ships):
            self.player = ships[np.argmin(np.linalg.norm(ships-self.player, axis=1))]
        red = (r > 100) & (r > 1.5*g) & (r > 1.35*b) & white_near
        red[:8] = False
        rivals = self.centers(red, 4, 5)
        blue = (b > 130) & (b > r+55) & (b > g+12)
        blue[:8] = False
        bolts = self.centers(blue, 2, 3)
        dt = obs.elapsed_s-self.last_time if self.last_time is not None else 0.
        self.last_time = obs.elapsed_s
        rival_v = self.tracks('ships', rivals, dt, (-37.5, 0.), 17.)
        bolt_v = self.tracks('bolts', bolts, dt, (-165., 0.), 35.)
        x, y = self.player
        aim = np.array([395., y])
        if len(rivals):
            # Project the next sprite position in the screenshot. Updates arrive on a 200-ms grid.
            duration = .2 + np.linalg.norm(rivals-self.player, axis=1)/185.
            predicted = rivals + rival_v*duration[:, None]
            duration = .2 + np.linalg.norm(predicted-self.player, axis=1)/185.
            predicted = rivals + rival_v*duration[:, None]
            distance = np.linalg.norm(rivals-self.player, axis=1)
            priority = distance + 65*(rivals[:, 0] < x-12) + 90*(predicted[:, 0] < 3)
            aim = predicted[np.argmin(priority)]
        if y < 22:
            self.direction = 1
        elif y > 200:
            self.direction = -1
        velocities = np.array([[0, -83.], [0, 0], [0, 83.]])
        times = np.arange(.2, 1.41, .2)
        paths = self.player + velocities[:, None, :]*times[None, :, None]
        paths[:, :, 1] = np.clip(paths[:, :, 1], 11., 213.)
        cost = np.zeros(3)
        for objects, speed, radius, weight in ((rivals, rival_v, 29., 3.), (bolts, bolt_v, 20., 6.)):
            if len(objects):
                future = objects[:, None, :] + speed[:, None, :]*times[None, :, None]
                clearance = np.linalg.norm(paths[:, None, :, :]-future[None, :, :, :], axis=-1)
                cost += weight*np.maximum(0., 1.-clearance/radius).max(axis=1).sum(axis=1)
        desired_y = (206. if self.direction > 0 else 18.) if self.sweep else 112.
        cost += np.abs(paths[:, 2, 1] - desired_y)*(.008 if self.sweep else .0015)
        keys = ['a'] if x > 48 else (['d'] if x < 20 else [])
        vertical = ('w', None, 's')[int(np.argmin(cost))]
        if vertical:
            keys.append(vertical)
        target = np.clip(np.rint(aim*w/400), [0, 0], [w-1, h-1]).astype(int)
        return Action('sequence', {'steps': [dict(keys=keys, buttons=['left'], x=int(target[0]),
                                                  y=int(target[1]), duration_ms=450)]})