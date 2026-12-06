#!/bin/bash
# usage: bench-model.sh <config-name e.g. qwen36-ud-q4_k_m>
# Official tools only: setup's own start script (run-<name>.sh) under a transient unit; polystrata.py benchmark (poly.10 checkout)
# x3 default prompts + x3 --prompt-tokens 24000, fresh load each; then poly.10 tools/strata_bench.py --runs 3 --clients 2 --long on a fresh load.
set -u
N=$1; S=<run-dir>; T=$S/upstream/terminal; R=$S/results/$N; mkdir -p $R/A $R/B $R/metrics $R/journal
NAME=$(python3 -c "import json;print(json.load(open('$T/strata-$N.json'))['model_name'])")
U=<bench-unit>
start() { systemctl stop $U 2>/dev/null; sleep 2
  systemd-run -q --unit $U -p MemoryMax=48G -p MemorySwapMax=0 -p Restart=no -p Environment=PYTHONDONTWRITEBYTECODE=1 -p Environment=HOME=$S/home $T/run-$N.sh
  for i in $(seq 1 180); do curl -s -m 3 http://127.0.0.1:8099/health | grep -q '"loaded": true' && return 0; systemctl is-active -q $U || break; sleep 2; done; return 1; }
stopit() { INV=$(systemctl show -p InvocationID --value $U); systemctl stop $U; journalctl _SYSTEMD_INVOCATION_ID=$INV -o short-iso --no-pager > $R/journal/load$1.txt 2>/dev/null; }
met() { curl -s -m 10 http://127.0.0.1:8099/metrics > $R/metrics/load$1-$2.json; }
n=0
for set in default 24000; do for k in 1 2 3; do n=$((n+1)); L=A-$set-run$k
  echo "== $N load $n $L start $(date -u +%T)"
  if ! start; then echo "LOAD FAILED load $n ($L)"; stopit $n; continue; fi
  curl -s -m 5 http://127.0.0.1:8099/health > $R/metrics/load$n-health.json; met $n before
  extra=""; [ $set = 24000 ] && extra="--prompt-tokens 24000"
  (cd $T && timeout 1800 .venv/bin/python -u polystrata.py benchmark --model $NAME --port 8099 $extra --json $R/A/$L.json) > $R/A/$L.txt 2>&1; echo "exit $? $(date -u +%T)"
  met $n after; stopit $n
done; done
n=7; echo "== $N load 7 B-strata_bench start $(date -u +%T)"
if start; then
  curl -s -m 5 http://127.0.0.1:8099/health > $R/metrics/load7-health.json; met 7 before
  (cd $T && timeout 5400 .venv/bin/python -u tools/strata_bench.py --url http://127.0.0.1:8099 --runs 3 --clients 2 --long --out $R/B) > $R/B/strata_bench.txt 2>&1; echo "B exit $? $(date -u +%T)"
  met 7 after; stopit 7
else echo "LOAD FAILED load 7 (B)"; stopit 7; fi
cp $T/strata-$N.log $R/engine.log 2>/dev/null
echo "== $N done $(date -u +%T)"
