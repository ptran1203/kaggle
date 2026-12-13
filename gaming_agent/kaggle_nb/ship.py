"""One command: offline tests, git commit (no push), upload the code dataset to Kaggle. The Kaggle VERSION hash then matches the commit.

    python kaggle_nb/ship.py "what changed"          commit + upload
    python kaggle_nb/ship.py "msg" --no-tests        skip the offline tests
    python kaggle_nb/ship.py "msg" --push            also `git push` the commit to GitHub

Stops before committing when a test fails. Commits everything under gaming_agent/ (data/ and runs/ are gitignored).
"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent                      # gaming_agent/
REPO = PROJECT.parent                      # git root


def run(cmd, cwd, check=True):
    print("$", " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run(cmd, cwd=cwd)
    if check and r.returncode:
        sys.exit(f"failed ({r.returncode}): {' '.join(str(c) for c in cmd)}")
    return r.returncode


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    msg = args[0] if args else f"code upload {time.strftime('%Y-%m-%d %H:%M')}"
    if "--no-tests" not in sys.argv:
        for t in ("test_loop.py", "test_notes.py", "test_draw_actions.py", "test_replay.py", "test_nav.py", "test_v2.py", "test_diff.py", "test_scene2.py", "test_evidence.py", "test_slow_form.py", "test_learned.py", "test_insights.py", "test_pool.py", "test_pool_scores.py", "test_pace_eval.py", "test_game_minutes.py", "test_playbooks.py", "test_kserver_flash.py", "test_speed_check.py", "test_code_policy.py", "test_policy_api.py"):
            if run([sys.executable, "-W", "ignore", str(PROJECT / "tests" / t)], PROJECT, check=False):
                sys.exit(f"{t} failed: nothing committed or uploaded (fix it, or pass --no-tests)")
    run(["git", "add", "-A", "gaming_agent"], REPO)
    if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=REPO).returncode:        # something staged
        run(["git", "commit", "-q", "-m", msg], REPO)
    else:
        print("nothing new to commit: uploading the current HEAD", flush=True)
    if "--push" in sys.argv:
        run(["git", "push"], REPO)
    run([sys.executable, str(HERE / "make.py"), "upload-code"], PROJECT)
    rev = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True).strip()
    print(f"\nshipped: commit {rev}; the notebook prints this hash as the code version", flush=True)


if __name__ == "__main__":
    main()
