#!/bin/bash
# A/B: numbered boxes off vs on, same games, same 2-minute budget
cd /d/kaggle/gaming_agent/gaming_agent
export PYTHONUTF8=1 GGA_NP=2
python -m lv.backend > logs/server_ab.log 2>&1 &
SRV=$!
until curl -s http://127.0.0.1:8891/health | grep -q ok; do sleep 3; done
for g in asteroid_capitalist blarglike; do
  for m in 0 1; do
    echo "=== $g marks=$m $(date +%T)"
    GGA_MARKS=$m python play.py --game $g --agent agent_lv.py --minutes 2 --no-open --video --out runs/ab_${g}_m$m 2>&1 | tail -2
  done
done
kill $SRV 2>/dev/null; echo "ALL DONE $(date +%T)"
