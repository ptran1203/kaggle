#!/bin/bash
cd /d/kaggle/gaming_agent/gaming_agent
export PYTHONUTF8=1
python play.py --game off_line --agent agent_code.py --minutes 3 --no-open --out runs/code_offline2 2>&1 | grep -v -i warn | tail -12
echo "ALL DONE $(date +%T)"
