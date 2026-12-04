"""Download the newest saved run of the Kaggle notebook, rescore it and print everything worth reading.

    python fetch_run.py            # -> runs/kaggle_<n> (next free number), prints table + per-arm summary
    python fetch_run.py exp7       # custom folder name runs/kaggle_exp7
    python fetch_run.py --all      # also download viewer.html (about 1 GB)

Unless --no-log, one draft row per config is appended to experiments/experiments.csv (scores, setup, code version; the note says
AUTO so the what-changed / next-idea part is filled in by hand). Running it twice on the same download adds nothing.
Every run with frames.zip also gets runs/<exp>/videos/<run>.mp4 (make_video.py, needs ffmpeg); the full prompt of every model
call is in calls.json next to steps.js. Watch both in `streamlit run viewer_app.py` (Replay tab).

Prints: version, per config x game score table, which arm played how many decisions, [attempt] lines from the policy
log, policy errors and tracebacks. Nothing is logged to experiments.csv automatically.
"""
import collections, json, re, sys
from pathlib import Path
from rescore import rescore

SLUG = "ptran1203/gga-experiment-public-games"
HERE = Path(__file__).resolve().parent


SKIP = ("viewer.html",)        # frames.zip (640x400, ~40 MB per game) comes with every download; viewer.html is the huge base64 copy


def download(out):
    """Like `kaggle kernels output` but skips the big replay files (frames.zip, viewer.html) unless --all."""
    import requests
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    api = KaggleApi(); api.authenticate()
    owner, slug = SLUG.split("/")
    token, n, skipped = None, 0, 0
    while True:
        with api.build_kaggle_client() as kaggle:
            req = ApiListKernelSessionOutputRequest(); req.user_name, req.kernel_slug = owner, slug
            if token:
                req.page_token = token
            resp = kaggle.kernels.kernels_api_client.list_kernel_session_output(req)
        for f in resp.files:
            if "--all" not in sys.argv and f.file_name.endswith(SKIP):
                skipped += 1
                continue
            dest = out / f.file_name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(requests.get(f.url).content)
            n += 1
        if resp.log and not (out / (slug + ".log")).exists():
            (out / (slug + ".log")).write_text(resp.log, encoding="utf8")
        token = resp.next_page_token
        if not token:
            break
    print(f"downloaded {n} files, skipped {skipped} replay files (--all adds viewer.html)")


def log_experiments(res, table):
    """Append one draft row per config to experiments/experiments.csv (append-only; skips a config+code version already logged)."""
    import csv, time
    path = HERE / "experiments" / "experiments.csv"
    rows = list(csv.reader(path.read_text(encoding="utf8").splitlines()))
    ids = [int(r[0]) for r in rows[1:] if r and r[0].isdigit()]
    version = res.get("version")
    logged = path.read_text(encoding="utf8")
    for cfg in dict.fromkeys(r["config"] for r in res["results"]):
        tag = f"[{cfg} | {version}]"
        if tag in logged:
            continue
        mine = [r for r in res["results"] if r["config"] == cfg]
        setup = mine[0].get("setup") or {}
        scores = {g: table.get(g, {}).get(cfg) for g in dict.fromkeys(r["game"] for r in mine)}
        vals = [v for v in scores.values() if v is not None]
        mean = round(sum(vals) / len(vals), 3) if vals else ""
        env = " ".join(f"{k}={v}" for k, v in sorted((setup.get("env") or {}).items())) or "defaults"
        method = (f"{tag} {setup.get('model', 'inkling')}" + (f" + planner {setup['planner']}" if setup.get("planner") else "")
                  + f", {env}, {mine[0].get('minutes')} min x {len(mine)} games")
        per = ", ".join(f"{g} {scores[g]:.3f} (raw {next(r.get('raw_best') for r in mine if r['game'] == g)})" for g in scores if scores[g] is not None)
        note = f"AUTO from fetch_run: {per}. Fill in: what changed vs the previous run, result, next idea"
        new_id = f"{max(ids, default=0) + 1:03d}"
        ids.append(int(new_id))
        with path.open("a", encoding="utf8", newline="") as f:
            if not logged.endswith(chr(10)):
                f.write(chr(10))
            csv.writer(f, lineterminator=chr(10)).writerow([new_id, time.strftime("%Y-%m-%d"), "kaggle", method, mean, "", note])
        logged += tag
        print(f"logged run {new_id} to experiments.csv: {cfg} mean {mean}")


def main():
    runs = HERE / "runs"
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if args:
        out = runs / f"kaggle_{args[0]}"
    else:
        n = 1
        while (runs / f"kaggle_{n}").exists():
            n += 1
        out = runs / f"kaggle_{n}"
    out.mkdir(parents=True, exist_ok=True)
    download(out)
    res = json.loads((out / "results.json").read_text())
    print(f"\n=== {out}  code version {res.get('version')}")

    import make_video
    (out / "videos").mkdir(exist_ok=True)
    for run in sorted(p.parent for p in out.glob("runs/*/frames.zip")):
        mp4 = out / "videos" / f"{run.name}.mp4"
        if not mp4.exists():
            try:
                print(f"video {mp4.name}: {make_video.video(run, mp4)} frames", flush=True)
            except Exception as e:
                print(f"  video failed for {run.name}: {e!r}")

    table = collections.defaultdict(dict)
    for run in sorted(out.rglob("result.json")):
        run = run.parent
        try:
            r = rescore(run)
        except Exception as e:                       # e.g. no score frames: fall back to the live score
            r = json.loads((run / "result.json").read_text())
            print(f"  rescore failed for {run.name}: {e!r}")
        cfg, _, game = run.name.partition("__")
        table[game][cfg] = r.get("score") or 0.0
        table[game][cfg + "_raw"] = r.get("raw_best")
    cfgs = sorted({c for v in table.values() for c in v if not c.endswith("_raw")})
    print("\nscore (raw)   " + "".join(f"{c:>20s}" for c in cfgs))
    for g, v in sorted(table.items()):
        print(f"{g:22s}" + "".join(f"{v.get(c, float('nan')):>10.3f} ({v.get(c + '_raw')})".rjust(20) for c in cfgs))
    print(f"{'MEAN':22s}" + "".join(f"{sum(v.get(c, 0) for v in table.values()) / len(table):>20.3f}" for c in cfgs))

    if "--no-log" not in sys.argv:
        log_experiments(res, table)

    for run in sorted(out.rglob("steps.js")):
        d = run.parent
        text = run.read_text(errors="replace")
        arms = collections.Counter(re.findall(r'"arm": *"(\w+)"', text))
        print(f"\n--- {d.name}: decisions per arm {dict(arms) or '(general agent, no arm tag)'}")
        for f in ("code_policies.log", "play.log"):
            p = d / f
            if p.exists() and f == "code_policies.log":
                for line in p.read_text(errors="replace").splitlines():
                    if line.startswith("[attempt]") or line.startswith("[policy rejected"):
                        print("   ", line[:200])
        pl = d / "play.log"
        if pl.exists() and "Traceback" in pl.read_text(errors="replace"):
            print("    play.log has a Traceback:", pl)


if __name__ == "__main__":
    main()
