# Copied verbatim from a public Kaggle notebook (credit to the authors).
# Cavebots controller (CaveBuilder) by lightningv08, from lightningv08 "0.294 | Qwen3.8-Flash-Next 125B + Background Coach" (https://www.kaggle.com/code/lightningv08/0-294-qwen3-8-flash-next-125b-background-coach)
import io

import numpy as np
from PIL import Image
from scipy import ndimage
from gga.protocol import Action


class CaveBuilder:
    """Excavate visible bot caches and building sites near the starting tunnel."""
    def __init__(self):
        self.tried = {}
        self.sites = []
        self.next_order = 0
        self.orders = 0

    def step(self, obs, tools):
        with Image.open(io.BytesIO(obs.image)) as frame:
            w, h = frame.size
            view = np.asarray(frame.convert('RGB').resize((400, 225)), dtype=np.int16)
        r, g, b = view.transpose(2,0,1)
        if (view[:15].max(axis=2) < 18).mean() > .90:
            if (view[70:98, 114:286].mean(axis=2) > 28).mean() > .6:
                self.__init__()
                return Action('click', {'x':w//2, 'y':round(h*.37)})
            return Action('click', {'x':w//2,'y':round(h*.66)})
        if obs.elapsed_s < self.next_order:
            return Action('skip')
        self.next_order = obs.elapsed_s + 3
        self.orders += 1
        # Green blocks contain bots, pale deposits yield iron, and purple rock uncovers building sites.
        green = (g > r+8) & (g > b+8) & (r > 56) & (r < 150)
        pale = (b > r+6) & (r > 127) & (g > 115) & (g < 190)
        ore = (b > r+42) & (r > 47) & (r > g+9)
        weak = (abs(r-84) < 10) & (abs(g-88) < 10) & (abs(b-111) < 12)
        stones = (r > g+25) & (r > b+20) & (r < 155) & (g > 60)
        for mask in (green, pale, ore, weak, stones):
            mask[:62] = False
            mask[195:] = False
            mask[:, 260:] = False
            mask[:, :8] = False
        if self.sites and self.orders % 4 == 0:
            x,y = self.sites[(self.orders//4-1) % len(self.sites)]
            key = ('q', 'w', 'w', 'e')[(self.orders//4-1)//len(self.sites) % 4]
            return Action('sequence', {'steps':[{'x':x, 'y':y, 'duration_ms':100},
                                                {'x':x, 'y':y, 'keys':[key], 'duration_ms':120}]})
        prospects = []
        for priority, mask in enumerate((green, ore, weak, pale, stones)):
            smooth = ndimage.binary_closing(mask, structure=np.ones((3,3)))
            labels,_ = ndimage.label(smooth)
            for box in ndimage.find_objects(labels):
                if box is None:
                    continue
                ys,xs = box
                if not 6 <= xs.stop-xs.start <= 33 or not 6 <= ys.stop-ys.start <= 31:
                    continue
                x,y = (xs.start+xs.stop)//2,(ys.start+ys.stop)//2
                if mask[ys,xs].mean() < .34:
                    continue
                pos = round(x*w/400), round(y*h/225)
                recent = min(60, min((obs.elapsed_s-t for (ox,oy),t in self.tried.items()
                                      if abs(pos[0]-ox)<30 and abs(pos[1]-oy)<30), default=100))
                weight = priority*5 + max(0, 18-recent)*4 + abs(y-119)*.2 + abs(x-159)*.08
                prospects.append((weight, priority, pos))
        if prospects:
            _, priority, pos = min(prospects)
            self.tried[pos] = obs.elapsed_s
            if priority == 1 and all(abs(pos[0]-x)+abs(pos[1]-y)>28 for x,y in self.sites):
                self.sites.append(pos)
            return Action('click', {'x':pos[0], 'y':pos[1]})
        return Action('skip')