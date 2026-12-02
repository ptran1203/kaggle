#!/bin/bash
cd /d/kaggle/gaming_agent/gaming_agent
export PYTHONUTF8=1 GGA_SOLVERS=0
python play.py --game off_line --agent agent_lv.py --minutes 2 --no-open --out runs/fix_offline2 2>&1 | grep -v -i warn | tail -3
echo "ALL DONE $(date +%T)"
