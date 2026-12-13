"""Download the newest saved run of the Kaggle notebook, rescore it and print everything worth reading.

    python fetch_run.py            # -> runs/kaggle_<n> (next free number), prints table + per-arm summary
    python fetch_run.py exp7       # custom folder name runs/kaggle_exp7
    python fetch_run.py --all      # also download viewer.html (about 1 GB)
    python fetch_run.py results_qwen4.zip     # unpack a saved zip -> runs/kaggle_qwen4 (name taken from the file name)
    python fetch_run.py results.zip qwen4     # same, with a name you choose
    python fetch_run.py --zip      # no download: unpack the newest runs/results*.zip (saved from the Kaggle Output tab) into runs/kaggle_<n>, then report
    python fetch_run.py results_3.zip   # same for a named zip (a name in runs/ or a full path)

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


MAKE_VIDEOS = True             # an mp4 per run is rendered after a download or unpack (4 at a time, existing ones skipped); False turns it off
SKIP = ("viewer.html",)       # frames.zip (640x400, ~40 MB per game) comes with every download; viewer.html is the huge base64 copy


def download(out, progress=None):
    """Like `kaggle kernels output` but skips the big replay files (frames.zip, viewer.html) unless --all.
    progress(fraction 0-1, text) is called while files come in (weighted by file size)."""
    import requests
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    api = KaggleApi(); api.authenticate()
    owner, slug = SLUG.split("/")
    token, n, skipped = None, 0, 0
    files = []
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
            files.append(f)
        if resp.log and not (out / (slug + ".log")).exists():
            (out / (slug + ".log")).write_text(resp.log, encoding="utf8")
        token = resp.next_page_token
        if not token:
            break
    sizes = []                                     # bytes per file (HEAD), so the bar moves with the data and not with the file count
    for f in files:
        try:
            sizes.append(int(requests.head(f.url, allow_redirects=True, timeout=20).headers.get("Content-Length") or 0) or 100000)
        except Exception:
            sizes.append(100000)
    total, done = float(sum(sizes)) or 1.0, 0.0
    for f, size in zip(files, sizes):
        dest = out / f.file_name
        dest.parent.mkdir(parents=True, exist_ok=True)
        with requests.get(f.url, stream=True, timeout=120) as r, open(dest, "wb") as fh:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)
                done += len(chunk)
                if progress is not None:
                    progress(min(0.999, done / total), f"{f.file_name} ({done / 1e6:.0f}/{total / 1e6:.0f} MB)")
        n += 1
    if progress is not None:
        progress(1.0, f"{n} files")
    print(f"downloaded {n} files, skipped {skipped} replay files (--all adds viewer.html)")


def local_zip(runs):
    """The zip to unpack: the one named on the command line, or with --zip the newest runs/results*.zip. None = download from Kaggle instead."""
    named = [a for a in sys.argv[1:] if a.lower().endswith(".zip")]
    if named:
        p = Path(named[0])
        return p if p.is_absolute() or p.exists() else runs / p
    if "--zip" in sys.argv:
        zips = sorted(runs.glob("results*.zip"), key=lambda p: p.stat().st_mtime)
        if not zips:
            sys.exit(f"no results*.zip in {runs}")
        return zips[-1]
    return None


def unpack(zip_path, runs, name=None):
    """Extract into runs/kaggle_<name> (name given, else the part after "results_" in the zip's file name, else the next free number);
    a zip that was unpacked before is reused (marker file .from_zip)."""
    import zipfile
    for old in runs.glob("kaggle_*/.from_zip"):
        if old.read_text(encoding="utf8").strip() == zip_path.name:
            print(f"{zip_path.name} was already unpacked into {old.parent.name}; reporting on that")
            return old.parent
    name = name or (zip_path.stem[len("results_"):] if zip_path.stem.lower().startswith("results_") else "")
    n = name or 1
    while (runs / f"kaggle_{n}").exists():
        n = f"{name}_{2 if n == name else int(str(n).rsplit('_', 1)[1]) + 1}" if name else n + 1
    out = runs / f"kaggle_{n}"
    out.mkdir(parents=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(out)
    (out / ".from_zip").write_text(zip_path.name, encoding="utf8")
    print(f"unpacked {zip_path.name} -> {out.name}")
    return out


def log_experiments(res, table, out=None):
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
        conf = dict(setup.get("env") or {})                 # what the config set explicitly; config.json (written by play.py) has every GGA_* value the agent read, defaults included
        if out is not None:
            for r in mine:
                cj = out / "runs" / f"{r['config']}__{r['game']}" / "config.json"
                if cj.exists():
                    conf = json.loads(cj.read_text(encoding="utf8"))
                    break
        env = " ".join(f"{k}={v}" for k, v in sorted((setup.get("env") or {}).items())) or "defaults"
        method = (f"{tag} {setup.get('model', 'inkling')}" + (f" + planner {setup['planner']}" if setup.get("planner") else "")
                  + f", {env}, {mine[0].get('minutes')} min x {len(mine)} games")
        per = ", ".join(f"{g} {scores[g]:.3f} (raw {next(r.get('raw_best') for r in mine if r['game'] == g)})" for g in scores if scores[g] is not None)
        pace = ""
        if out is not None:
            import pace_eval                                    # the pace classifier against the known pace of each game (pace_truth.json, eval only)
            pace = pace_eval.summary(pace_eval.judge_runs(out, cfg))
        note = f"AUTO from fetch_run: {per}." + (f" PACE: {pace}." if pace else "") + " Fill in: what changed vs the previous run, result, next idea"
        new_id = f"{max(ids, default=0) + 1:03d}"
        ids.append(int(new_id))
        with path.open("a", encoding="utf8", newline="") as f:
            if not logged.endswith(chr(10)):
                f.write(chr(10))
            csv.writer(f, lineterminator=chr(10)).writerow([new_id, time.strftime("%Y-%m-%d"), "kaggle", method, mean, "", note, json.dumps(conf, sort_keys=True)])
        logged += tag
        print(f"logged run {new_id} to experiments.csv: {cfg} mean {mean}")


def results_of(out):
    """results.json of the experiment; a zip of only /kaggle/working/runs has none: then it is built from each run's own result.json (config = the folder name before "__")."""
    f = out / "results.json"
    if f.exists():
        return json.loads(f.read_text())
    results = []
    for rj in sorted(out.glob("runs/*/result.json")):
        r = json.loads(rj.read_text())
        cfg, _, game = rj.parent.name.partition("__")
        results.append(dict(r, config=cfg, game=r.get("game") or game))
    if not results:
        sys.exit(f"no results.json and no runs/*/result.json in {out}")
    print(f"(no results.json in {out.name}: built from {len(results)} run result.json files; code version unknown)")
    return {"version": "unknown (no results.json)", "results": results}


def score_table(out):
    """{game: {config: score, config_raw: raw}} from the rescored score frames (live score where rescoring fails)."""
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
    return table


def log_download(out):
    """Rescore a downloaded experiment and add its draft rows to experiments.csv (what `python fetch_run.py` does after the download)."""
    res = results_of(out)
    log_experiments(res, score_table(out), out)


def make_videos(out, progress=None, workers=4):
    """One real-time mp4 per run that has frames.zip (skipped when it exists), into <out>/videos/, `workers` videos at a time
    (each in its own process: make_video.py --one). progress(fraction 0-1, text) covers all the videos of the experiment."""
    if not MAKE_VIDEOS:
        return
    import subprocess, threading, time
    import make_video
    (out / "videos").mkdir(exist_ok=True)
    def done(r):                                                    # a finished video: not an empty stub left by an interrupted run
        f = out / "videos" / f"{r.name}.mp4"
        return f.exists() and f.stat().st_size > 10_000
    todo = [r for r in sorted(p.parent for p in out.glob("runs/*/frames.zip")) if not done(r)]
    if not todo:
        print(f"videos: all {len(list(out.glob('runs/*/frames.zip')))} already rendered in {out / 'videos'}")
        return
    if progress is None:
        progress = make_video.bar("videos")
    frac = [0.0] * len(todo)
    failed = []
    slots = threading.Semaphore(max(1, workers))

    def work(i, run):
        with slots:
            mp4 = out / "videos" / f"{run.name}.mp4"
            part = out / "videos" / f"{run.name}.part.mp4"             # written under this name, renamed when finished: Ctrl-C leaves no half video that looks done
            p = subprocess.Popen([sys.executable, str(HERE / "make_video.py"), "--one", str(run), str(part)],
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
            tail = []
            for line in p.stdout:
                if line.startswith("PROGRESS "):
                    frac[i] = float(line.split()[1])
                else:
                    tail.append(line.rstrip())
            if p.wait() != 0:
                failed.append(f"{run.name}: {' '.join(tail[-3:])}")
                part.unlink(missing_ok=True)
            else:
                part.replace(mp4)
            frac[i] = 1.0

    threads = [threading.Thread(target=work, args=(i, r), daemon=True) for i, r in enumerate(todo)]
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        done = sum(f >= 1.0 for f in frac)
        progress(sum(frac) / len(todo), f"videos {done}/{len(todo)} done")
        time.sleep(0.3)
    progress(1.0, f"videos {len(todo)}/{len(todo)} done")
    for f in failed:
        print(f"  video failed for {f}")


def prompt_lengths(out):
    """Printed last: how long the prompts were, per run folder. Actor = every 'see'/'line' call (system prompt + text), coach = 'plan' calls; images are not
    counted. Tokens are about chars / 4 (the server's own token counts are not logged), so compare runs with each other, not with a limit."""
    rows = []
    for f in sorted(out.rglob("calls.json")):
        try:
            data = json.loads(f.read_text(errors="replace"))
        except ValueError:
            continue
        systems, calls = data.get("systems", {}), data.get("calls", [])
        size = {}
        for who, modes in (("actor", ("see", "line")), ("coach", ("plan",))):
            n = [len(systems.get(c.get("system"), "")) + len(c.get("text") or "") for c in calls if c.get("mode") in modes]
            size[who] = (len(n), sum(n) // len(n), max(n)) if n else (0, 0, 0)
        rows.append((f.parent.name, size))
    if not rows:
        return
    print("\nprompt length (chars of system + text, ~tokens = chars / 4)")
    print(f"{'run':52s}{'actor calls':>12s}{'mean':>8s}{'max':>8s}{'~tok':>7s}{'coach calls':>13s}{'mean':>8s}{'max':>8s}{'~tok':>7s}")
    for name, s in rows:
        a, c = s["actor"], s["coach"]
        print(f"{name[:51]:52s}{a[0]:>12d}{a[1]:>8d}{a[2]:>8d}{a[1] // 4:>7d}{c[0]:>13d}{c[1]:>8d}{c[2]:>8d}{c[1] // 4:>7d}")


def main():
    runs = HERE / "runs"
    args = [a for a in sys.argv[1:] if not a.startswith("--") and not a.lower().endswith(".zip")]
    zp = local_zip(runs)
    if zp is not None:
        out = unpack(zp, runs, args[0].removeprefix("kaggle_") if args else None)
    elif args:
        out = runs / f"kaggle_{args[0].removeprefix('kaggle_')}"
    else:
        n = 1
        while (runs / f"kaggle_{n}").exists():
            n += 1
        out = runs / f"kaggle_{n}"
    if zp is None:
        out.mkdir(parents=True, exist_ok=True)
        from make_video import bar
        download(out, progress=bar("download"))
    res = results_of(out)
    print(f"\n=== {out}  code version {res.get('version')}")

    make_videos(out)

    table = score_table(out)
    cfgs = sorted({c for v in table.values() for c in v if not c.endswith("_raw")})
    print("\nscore (raw)   " + "".join(f"{c:>20s}" for c in cfgs))
    for g, v in sorted(table.items()):
        print(f"{g:22s}" + "".join(f"{v.get(c, float('nan')):>10.3f} ({v.get(c + '_raw')})".rjust(20) for c in cfgs))
    print(f"{'MEAN':22s}" + "".join(f"{sum(v.get(c, 0) for v in table.values()) / len(table):>20.3f}" for c in cfgs))

    if "--no-log" not in sys.argv:
        log_experiments(res, table, out)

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

    prompt_lengths(out)
    import pace_eval
    rows = pace_eval.judge_runs(out)
    if rows:
        print("\npace classifier vs the known pace (pace_truth.json):")
        pace_eval.table(rows)
        print(pace_eval.summary(rows))


if __name__ == "__main__":
    main()
