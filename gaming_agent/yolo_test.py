"""YOLO-World on one saved frame per public game: python yolo_test.py [frame_index] -> runs/yolo_test/<game>.jpg"""
import io, sys, time, zipfile
from pathlib import Path
from PIL import Image
from ultralytics import YOLOWorld

idx = int(sys.argv[1]) if len(sys.argv) > 1 else 400
SRC = Path("runs/kaggle_exp5test/runs"); OUT = Path("runs/yolo_test"); OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ["player character", "enemy", "obstacle", "button", "number", "coin", "wall", "line"]
model = YOLOWorld("yolov8s-worldv2.pt")
model.set_classes(CLASSES)
for game in ["off_line", "asteroid_capitalist", "blarglike", "cavebots"]:
    z = zipfile.ZipFile(SRC / f"general__{game}" / "frames.zip")
    img = Image.open(io.BytesIO(z.read(f"{idx:05d}.jpg"))).convert("RGB")
    t = time.time()
    res = model.predict(img, conf=0.08, imgsz=800, verbose=False)[0]
    print(game, f"{(time.time() - t) * 1000:.0f} ms", [(CLASSES[int(c)], round(float(s), 2)) for c, s in zip(res.boxes.cls, res.boxes.conf)][:12])
    Image.fromarray(res.plot()[..., ::-1]).save(OUT / f"{game}.jpg", quality=88)
