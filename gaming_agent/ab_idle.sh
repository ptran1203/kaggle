#!/bin/bash
cd /d/kaggle/gaming_agent/gaming_agent
export PYTHONUTF8=1 GGA_ARMS=idle
for spec in "asteroid_capitalist 1" "blarglike 1" "off_line 3" "cavebots 10"; do
  set -- $spec
  echo "=== $1 $2 min  $(date +%T)"
  python play.py --game $1 --agent agent_code.py --minutes $2 --no-open --out runs/idle_$1 2>&1 | grep -v -i warn | grep "raw_best\|Traceback\|Error"
done
echo "ALL DONE $(date +%T)"
