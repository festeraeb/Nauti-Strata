#!/bin/bash
# Qwen4 poly.10 vs llama.cpp (64K) + BasinKV (128K) + plain 128K references, one production downtime window.
set -u
W=<run-dir>; T=$W/upstream/terminal; PY=$T/.venv/bin/python; U=<bench-unit>
export PYTHONDONTWRITEBYTECODE=1
log() { echo "$* $(date -u +%T)"; }
swap_in() { rm -f $T/strata-*.json $T/run-*.sh $T/strata-*.log; cp $W/variants/$1/* $T/; CFG=$(basename $W/variants/$1/strata-*.json .json); CFG=${CFG#strata-}
  NAME=$(python3 -c "import json;print(json.load(open('$T/strata-$CFG.json'))['model_name'])"); }
pstart() { systemctl stop $U 2>/dev/null; sleep 2
  systemd-run -q --unit $U -p MemoryMax=50G -p MemorySwapMax=0 -p Restart=no -p Environment=PYTHONDONTWRITEBYTECODE=1 -p Environment=HOME=$W/home $T/run-$CFG.sh
  for i in $(seq 1 240); do curl -s -m 3 http://127.0.0.1:8099/health | grep -q '"loaded": true' && return 0; systemctl is-active -q $U || break; sleep 2; done; return 1; }
lstart() { systemctl stop $U 2>/dev/null; sleep 2
  systemd-run -q --unit $U -p MemoryMax=50G -p MemorySwapMax=0 -p Restart=no $W/llama-serve.sh
  for i in $(seq 1 240); do curl -s -m 3 http://127.0.0.1:8095/health | grep -q '"ok"' && return 0; systemctl is-active -q $U || break; sleep 2; done; return 1; }
stopit() { INV=$(systemctl show -p InvocationID --value $U); systemctl stop $U; journalctl _SYSTEMD_INVOCATION_ID=$INV -o short-iso --no-pager > $R/journal/load$1.txt 2>/dev/null; }
met() { curl -s -m 10 http://127.0.0.1:8099/metrics > $R/metrics/load$1-$2.json; }
newr() { R=$W/results/$1; mkdir -p $R/A $R/B $R/metrics $R/journal $R/ladder $R/needle $R/mirror; n=0; FAILED=0; }
fail() { echo "FAILED $V load $n: $*"; FAILED=1; tail -60 $R/journal/load$n.txt > $R/FAILURE-load$n-journal-tail.txt 2>/dev/null
  tail -60 $T/strata-$CFG.log > $R/FAILURE-load$n-engine-tail.txt 2>/dev/null; cp $T/strata-$CFG.json $R/FAILURE-config.json; }
# one fresh PolyStrata load running one command (stdout/stderr to $2)
pload() { local label=$1 out=$2; shift 2; n=$((n+1)); log "== $V load $n $label start"
  if ! pstart; then stopit $n; fail "load did not reach health loaded ($label)"; return 1; fi
  curl -s -m 5 http://127.0.0.1:8099/health > $R/metrics/load$n-health.json; met $n before
  (cd $T && timeout 3600 "$@") > $out 2>&1; local rc=$?; log "exit $rc"
  met $n after; stopit $n; echo "$n,$label,$rc" >> $R/loads-index.csv
  if [ $rc -ne 0 ]; then fail "tool exit $rc ($label)"; return 1; fi; }
lload() { local label=$1 out=$2; shift 2; n=$((n+1)); log "== $V load $n $label start"
  if ! lstart; then stopit $n; fail "llama-server did not come up ($label)"; return 1; fi
  (cd $T && timeout 3600 "$@") > $out 2>&1; local rc=$?; log "exit $rc"
  stopit $n; echo "$n,$label,$rc" >> $R/loads-index.csv; [ $rc -ne 0 ] && echo "NOTE $V load $n $label exit $rc"; return 0; }
endv() { cp $T/strata-$CFG.log $R/engine.log 2>/dev/null; cp $T/strata-$CFG.json $T/run-$CFG.sh $R/ 2>/dev/null; log "== $V done (failed=$FAILED)"; }
LADDER=3000,12000,24000,46000

log "== production stop"; systemctl stop <production-service>

# 1. poly.10, setup --context 65536
V=q4-64k; newr $V; swap_in $V
for k in 1 2 3; do pload A-default-run$k $R/A/A-default-run$k.txt $PY -u polystrata.py benchmark --model $NAME --port 8099 --json $R/A/A-default-run$k.json || break; done
[ $FAILED = 0 ] && for k in 1 2 3; do pload A-24000-run$k $R/A/A-24000-run$k.txt $PY -u polystrata.py benchmark --model $NAME --port 8099 --prompt-tokens 24000 --json $R/A/A-24000-run$k.json || break; done
[ $FAILED = 0 ] && pload B-strata_bench $R/B/strata_bench.txt $PY -u tools/strata_bench.py --url http://127.0.0.1:8099 --runs 3 --clients 2 --long --out $R/B
[ $FAILED = 0 ] && pload mirror-bench $R/mirror/mirror-bench.txt $PY -u $W/mirror.py --url http://127.0.0.1:8099 --mode bench --prompt-tokens 2000,8000,24000 --json $R/mirror/mirror-bench.json
[ $FAILED = 0 ] && pload ladder $R/ladder/ladder.txt $PY -u $W/mirror.py --url http://127.0.0.1:8099 --mode ladder --prompt-tokens $LADDER --passes 3 --json $R/ladder/ladder.json
endv

# 2. llama.cpp 59b7165, the morning trial's flags (MTP on, -c 65536), 127.0.0.1, no vision
V=llamacpp-64k; newr $V; CFG=none
for k in 1 2 3; do lload mirror-default-run$k $R/mirror/mirror-default-run$k.txt $PY -u $W/mirror.py --url http://127.0.0.1:8095 --mode bench --prompt-tokens 2000,8000 --json $R/mirror/mirror-default-run$k.json; done
for k in 1 2 3; do lload mirror-24000-run$k $R/mirror/mirror-24000-run$k.txt $PY -u $W/mirror.py --url http://127.0.0.1:8095 --mode bench --prompt-tokens 24000 --json $R/mirror/mirror-24000-run$k.json; done
lload B-strata_bench $R/B/strata_bench.txt $PY -u tools/strata_bench.py --url http://127.0.0.1:8095 --runs 3 --clients 2 --long --out $R/B
lload ladder $R/ladder/ladder.txt $PY -u $W/mirror.py --url http://127.0.0.1:8095 --mode ladder --prompt-tokens $LADDER --passes 3 --json $R/ladder/ladder.json
cp $W/llama-serve.sh $R/; log "== $V done"

# 3-4. BasinKV (setup --context 131072 --basinkv): 3 fresh loads per prompt size, then needle_bench
for V in q4-bkv128k q36-bkv128k; do newr $V; swap_in $V
  for N in 6000 24000 47000 94000; do for k in 1 2 3; do
    pload A-$N-run$k $R/A/A-$N-run$k.txt $PY -u polystrata.py benchmark --model $NAME --port 8099 --prompt-tokens $N --json $R/A/A-$N-run$k.json || break 2
  done; done
  [ $FAILED = 0 ] && pload needle $R/needle/needle.txt $PY -u tools/needle_bench.py --url http://127.0.0.1:8099 --lengths 32k,64k,128k --depths 10,50,90 --out $R/needle/needle.json
  endv
done

# 5. plain 128K references (setup --context 131072, no BasinKV): one 128K speed load, one needle load at 128K
for V in q4-128k q36-128k; do newr $V; swap_in $V
  pload A-94000-run1 $R/A/A-94000-run1.txt $PY -u polystrata.py benchmark --model $NAME --port 8099 --prompt-tokens 94000 --json $R/A/A-94000-run1.json
  [ $FAILED = 0 ] && pload needle $R/needle/needle.txt $PY -u tools/needle_bench.py --url http://127.0.0.1:8099 --lengths 128k --depths 10,50,90 --out $R/needle/needle.json
  endv
done

systemctl stop $U 2>/dev/null; rm -f $T/strata-*.json $T/run-*.sh
log "== all done"
systemctl start <production-service>
for i in $(seq 1 90); do curl -s -m 3 http://127.0.0.1:8080/health | grep -q '"loaded": true' && break; sleep 2; done
echo "== production restored $(date -u +%T) $(curl -s -m 5 http://127.0.0.1:8080/health | head -c 90)"
