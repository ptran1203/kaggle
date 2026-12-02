#!/bin/bash
# smoke test: the 3 other public-game solvers, 1 minute each
cd /d/kaggle/gaming_agent/gaming_agent
export PYTHONUTF8=1
for g in asteroid_capitalist blarglike cavebots; do
  echo "=== $g $(date +%T)"
  python play.py --game $g --agent agent_lv.py --minutes 1 --no-open --out runs/solver_$g 2>&1 | grep -v -i "warn" | tail -3
done
echo "ALL DONE $(date +%T)"
