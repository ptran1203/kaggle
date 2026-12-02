"""Download the newest saved run of the Kaggle notebook, rescore it and print everything worth reading.

    python fetch_run.py            # -> runs/kaggle_<n> (next free number), prints table + per-arm summary
    python fetch_run.py exp7       # custom folder name runs/kaggle_exp7
    python fetch_run.py --all      # also download frames.zip and viewer.html (about 1 GB)

Prints: version, per config x game score table, which arm played how many decisions, [attempt] lines from the policy
log, policy errors and tracebacks. Nothing is logged to experiments.csv automatically.
"""
import collections, json, re, sys
from pathlib import Path
from rescore import rescore

SLUG = "ptran1203/gga-experiment-public-games"
HERE = Path(__file__).resolve().parent


SKIP = ("frames.zip", "viewer.html")        # ~90% of the output; add --all to get them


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
    print(f"downloaded {n} files, skipped {skipped} replay files (use --all for everything)")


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
