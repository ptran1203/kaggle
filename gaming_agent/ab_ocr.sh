#!/bin/bash
# A/B: on-screen text (OCR) off vs on, same games, same 2-minute budget
cd /d/kaggle/gaming_agent/gaming_agent
export PYTHONUTF8=1 GGA_NP=2
python -m lv.backend > logs/server_ab.log 2>&1 &
SRV=$!
until curl -s http://127.0.0.1:8891/health | grep -q ok; do sleep 3; done
for g in off_line asteroid_capitalist; do
  for o in 0 1; do
    echo "=== $g ocr=$o $(date +%T)"
    GGA_OCR=$o python play.py --game $g --agent agent_lv.py --minutes 2 --no-open --video --out runs/abo_${g}_o$o 2>&1 | tail -2
  done
done
kill $SRV 2>/dev/null; taskkill //F //IM llama-server.exe >/dev/null 2>&1; echo "ALL DONE $(date +%T)"
