"""Grounding DINO (tiny, 172 M parameters) as a picture-recognition helper: names and boxes the things on a screenshot.

Not fast enough for every tick (about 0.15-0.3 s per frame on a 3060): it is used once in a while, either for a line in the actor's prompt
(GGA_GDINO=actor) or to put words on the numbered objects the rule writer sees (GGA_GDINO=ctrl). Weights: Kaggle dataset
ptran1203/grounding-dino-tiny (attach it to the notebook), or GGA_GDINO_PATH, or the Hugging Face cache for a local test.
Generic category words only; the detector is unreliable on small sprites, so its output is always shown as a hint.
"""
import os
import threading
import time
from pathlib import Path

QUERY = 'character. ship. enemy. creature. vehicle. item. obstacle. projectile. button.'
THRESHOLD = 0.2
EDGE = 640                      # shortest edge of the picture the model sees


def _find_weights():
    p = os.environ.get('GGA_GDINO_PATH')
    if p and Path(p).is_dir():
        return p
    root = Path('/kaggle/input')
    if root.is_dir():
        for f in root.rglob('preprocessor_config.json'):
            if 'grounding' in str(f).lower() and (f.parent / 'config.json').is_file():
                return str(f.parent)
    return 'IDEA-Research/grounding-dino-tiny'        # local test: the Hugging Face cache


class Detector:
    def __init__(self):
        self.model = self.proc = None
        self.failed = False
        self.lock = threading.Lock()

    def _load(self):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        path = _find_weights()
        t0 = time.time()
        self.proc = AutoProcessor.from_pretrained(path)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(path).to('cuda' if torch.cuda.is_available() else 'cpu').eval()
        print(f'grounding dino loaded from {path} in {time.time() - t0:.1f} s', flush=True)

    def detect(self, img, query=QUERY, threshold=THRESHOLD):
        """[(label, score, (x0, y0, x1, y1))] with boxes on the 0-999 grid of the picture; [] when the model is not available."""
        if self.failed:
            return []
        try:
            import torch
            with self.lock:
                if self.model is None:
                    self._load()
                t0 = time.time()
                img = img.convert('RGB')
                inp = self.proc(images=img, text=query, return_tensors='pt',
                                size={'shortest_edge': EDGE, 'longest_edge': int(EDGE * 1333 / 800)}).to(self.model.device)
                with torch.no_grad(), torch.autocast(self.model.device.type, dtype=torch.float16, enabled=self.model.device.type == 'cuda'):
                    out = self.model(**inp)
                res = self.proc.post_process_grounded_object_detection(out, inp.input_ids, threshold=threshold, text_threshold=threshold,
                                                                      target_sizes=[img.size[::-1]])[0]
                w, h = img.size
                dets = []
                for b, s, lab in zip(res['boxes'], res['scores'], res['labels']):
                    x0, y0, x1, y1 = [float(v) for v in b]
                    lab = str(lab).strip()
                    if lab:
                        dets.append((lab, float(s), (x0 * 999 / w, y0 * 999 / h, x1 * 999 / w, y1 * 999 / h)))
                from lv.backend import TIMINGS, log_call
                TIMINGS['gdino'].append(time.time() - t0)
                log_call(t0, 'gdino', 'grounding dino: ' + query, [], '', '; '.join(f'{l} {s:.2f} ({(b[0] + b[2]) / 2:.0f},{(b[1] + b[3]) / 2:.0f})' for l, s, b in dets), who='gdino')
                return dets
        except Exception as e:
            print('grounding dino unavailable:', repr(e)[:300], flush=True)
            self.failed = True
            return []


DETECTOR = Detector()
