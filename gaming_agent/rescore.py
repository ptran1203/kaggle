"""Score a Kaggle experiment's runs locally (Kaggle has no OCR, internet off).

    python rescore.py <results_dir>        # the folder downloaded with `kaggle kernels output`

Every run folder there (result.json + score/*.jpg from `play.py --score-frames`) is replayed through scorer.Scorer;
off_line was already scored live from the page's JS. Writes rescored.json next to each result.json (never modifies result.json) and prints a table + the mean.
"""
import json, shutil, sys
from pathlib import Path
from scorer import Scorer


def rescore(run: Path):
    res = json.loads((run / "result.json").read_text())
    if res["game"] != "off_line":
        if not (run / "score").is_dir() and (run / "score.zip").exists():      # Kaggle output packs score/ into a zip
            shutil.unpack_archive(run / "score.zip", run / "score")
        sc = Scorer(res["game"])
        for f in sorted((run / "score").glob("*.jpg")):
            n, t = f.stem.split("_")
            sc.update(None, f.read_bytes(), float(t))
        res.update(raw_best=sc.best, score=sc.normalized(), scored=sc.supported)
        (run / "rescored.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    rows = [(d.name, rescore(d)) for d in sorted(Path(sys.argv[1]).rglob("result.json")) for d in [d.parent]]
    for name, r in rows:
        print(f"{name:40s} raw_best={r.get('raw_best')}  score={r.get('score')}")
    vals = [r["score"] for _, r in rows if r.get("score") is not None]
    if vals:
        print(f"mean over {len(vals)} runs: {sum(vals) / len(vals):.4f}")
