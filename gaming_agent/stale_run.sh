#!/bin/bash
cd /d/kaggle/gaming_agent/gaming_agent
export PYTHONUTF8=1 GGA_CARD=0
python -m lv.backend > logs/stale_server.log 2>&1 &
SP=$!
for i in $(seq 1 120); do curl -s http://127.0.0.1:8891/health >/dev/null && break; sleep 5; done
for g in off_line blarglike cavebots asteroid_capitalist; do
  python play.py --game $g --agent agent_lv.py --minutes 1.5 --no-frames --no-open > logs/stale_$g.log 2>&1
  d=$(ls -dt runs/2026*_$g | head -1)
  python - "$d" "$g" <<'PY'
import json,sys,numpy as np
d,g=sys.argv[1],sys.argv[2]
t=open(d+'/steps.js',encoding='utf-8').read();S=json.loads(t[t.index('const STEPS=')+12:t.rindex(']')+1])
st=[s['stale'] for s in S if 'stale' in s]; lat=[s['lat'] for s in S if 'lat' in s]
print(f"{g}: decisions {len(st)}  stale mean {np.mean(st):.2f}% median {np.median(st):.2f}% p90 {np.percentile(st,90):.2f}%  lat mean {np.mean(lat):.2f}s", flush=True)
PY
done >> logs/stale_summary.log
taskkill //F //IM llama-server.exe >/dev/null 2>&1
kill $SP 2>/dev/null
echo finished >> logs/stale_summary.log
