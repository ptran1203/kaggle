"""Hand labels read off lab/label_sheet.py sheets (640x400 frames, +-8 px). kinds: me = what the user steers / robots, enemy = creatures that move on their own, item = fixed things to pick up."""
import json
cave = {  # frame index in look_back__cavebots/frames.zip : [(x, y, kind)]
 150: [(290,210,"me"),(300,208,"me"),(582,212,"enemy")],
 200: [(288,187,"me"),(450,211,"me"),(582,212,"enemy")],
 250: [(308,208,"me"),(480,210,"me"),(582,210,"enemy")],
 300: [(267,208,"me"),(415,210,"me"),(582,210,"enemy")],
 350: [(247,207,"me"),(452,210,"me"),(582,211,"enemy")],
 400: [(225,207,"me"),(515,210,"me"),(582,212,"enemy")],
 450: [(222,207,"me"),(543,210,"me"),(588,208,"enemy")],
 500: [(287,207,"me"),(543,210,"me")],
 550: [(309,210,"me"),(457,210,"enemy"),(476,212,"enemy"),(517,210,"enemy"),(543,210,"enemy")],
 850: [(308,210,"me"),(583,205,"enemy"),(590,213,"enemy")],
 900: [(308,210,"me"),(582,205,"enemy")],
 950: [(265,210,"me"),(583,205,"enemy"),(590,213,"enemy")],
 1000: [(458,211,"me"),(582,205,"enemy")],
 1050: [(472,210,"me"),(580,205,"enemy"),(590,213,"enemy")],
 1100: [(525,210,"enemy"),(545,212,"enemy")],
}
items = [(220,172,"item"),(183,263,"item"),(128,299,"item"),(202,299,"item")]
blar = {
 100: [(165,228,"me"),(202,172,"enemy"),(438,282,"enemy"),(346,318,"enemy")] + items,
 160: [(110,227,"me"),(147,209,"enemy"),(401,282,"enemy"),(419,282,"enemy")] + items,
 220: [(128,227,"me"),(128,207,"enemy"),(383,281,"enemy"),(419,299,"enemy")] + items,
 280: [(128,207,"me"),(165,190,"enemy"),(455,280,"enemy"),(382,299,"enemy")] + items,
 340: [(165,227,"me"),(183,209,"enemy"),(455,282,"enemy"),(401,318,"enemy")] + items,
 400: [(147,208,"me"),(128,263,"enemy"),(437,299,"enemy"),(401,354,"enemy")] + items,
 460: [(92,263,"me"),(147,281,"enemy"),(437,335,"enemy"),(401,353,"enemy")] + items,
 520: [(110,300,"me"),(184,281,"enemy"),(419,335,"enemy"),(455,353,"enemy")] + items,
 580: [(110,299,"me"),(183,282,"enemy"),(419,335,"enemy"),(455,354,"enemy")],
 640: [(110,299,"me"),(184,282,"enemy"),(419,335,"enemy"),(455,354,"enemy")],
 760: [(183,207,"me"),(201,153,"enemy"),(419,281,"enemy"),(328,317,"enemy")],
 820: [(183,188,"me"),(202,172,"enemy"),(401,282,"enemy"),(328,299,"enemy")],
 880: [(220,171,"me"),(401,300,"enemy"),(328,318,"enemy")],
 940: [(238,153,"me"),(401,299,"enemy"),(291,317,"enemy")],
 1000: [(274,153,"me"),(238,299,"enemy"),(346,317,"enemy")],
}
json.dump({"cavebots": {str(k): v for k, v in cave.items()}, "blarglike": {str(k): v for k, v in blar.items()}}, open(__file__.replace("make_labels.py", "labels.json"), "w"), indent=0)
print("cavebots", sum(len(v) for v in cave.values()), "objects in", len(cave), "frames; blarglike", sum(len(v) for v in blar.values()), "in", len(blar))
