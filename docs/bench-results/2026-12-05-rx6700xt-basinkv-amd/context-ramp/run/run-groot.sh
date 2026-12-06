#!/bin/bash
# Groot 19B-A3B Q4_K_M + BasinKV (UNOFFICIAL: --basinkv hand-added; poly.10 setup.py does not offer it for groot, POLY_BASINKV setup.py:10372)
# Usage: run-groot.sh stage   (stage = setup | smoke | bkv128k | plain128k | ramp196k | ramp262k | all)
# Stops at the first failure, leaving production down for manual troubleshooting (the operator restores it).
set -u
W=<run-dir>; T=$W/upstream/terminal; PY=$T/.venv/bin/python; U=<bench-unit>
export PYTHONDONTWRITEBYTECODE=1
log() { echo "$* $(date -u +%T)"; }
swap_in() { rm -f $T/strata-*.json $T/run-*.sh $T/strata-*.log; cp $W/variants/$1/strata-*.json $W/variants/$1/run-*.sh $T/; CFG=$(basename $W/variants/$1/strata-*.json .json); CFG=${CFG#strata-}
  NAME=$(python3 -c "import json;print(json.load(open('$T/strata-$CFG.json'))['model_name'])"); }
pstart() { systemctl stop $U 2>/dev/null; sleep 2
  systemd-run -q --unit $U -p MemoryMax=50G -p MemorySwapMax=0 -p Restart=no -p Environment=PYTHONDONTWRITEBYTECODE=1 -p Environment=HOME=$W/home $T/run-$CFG.sh
  for i in $(seq 1 300); do curl -s -m 3 http://127.0.0.1:8099/health | grep -q '"loaded": true' && return 0; systemctl is-active -q $U || break; sleep 2; done; return 1; }
stopit() { INV=$(systemctl show -p InvocationID --value $U); systemctl stop $U; journalctl _SYSTEMD_INVOCATION_ID=$INV -o short-iso --no-pager > $R/journal/load$1.txt 2>/dev/null; }
met() { curl -s -m 10 http://127.0.0.1:8099/metrics > $R/metrics/load$1-$2.json; }
newr() { R=$W/results/$1; mkdir -p $R/A $R/metrics $R/journal $R/needle; n=$(ls $R/journal 2>/dev/null | wc -l); FAILED=0; }
# RAM guard (stop rule: keep >= 6 GiB available); stops the server if it drops below, recorded in LOWMEM-load$n.txt
memwatch() { local f=$R/memavail-load$n.txt lm=$R/LOWMEM-load$n.txt
  ( while sleep 5; do m=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo); echo "$(date -u +%T) $m" >> $f
      if [ $m -lt 6144 ]; then echo "$(date -u +%T) MemAvailable $m MiB < 6144: stopping server" >> $lm; systemctl stop $U; break; fi; done ) & MW=$!; }
fail() { echo "FAILED $V load $n: $*"; FAILED=1; tail -80 $R/journal/load$n.txt > $R/FAILURE-load$n-journal-tail.txt 2>/dev/null
  tail -80 $T/strata-$CFG.log > $R/FAILURE-load$n-engine-tail.txt 2>/dev/null; cp $T/strata-$CFG.json $R/FAILURE-config.json; }
pload() { local label=$1 out=$2; shift 2; n=$((n+1)); log "== $V load $n $label start"
  memwatch
  if ! pstart; then kill $MW; stopit $n; fail "load did not reach health loaded ($label)"; return 1; fi
  curl -s -m 5 http://127.0.0.1:8099/health > $R/metrics/load$n-health.json; met $n before
  (cd $T && timeout ${TMO:-5400} "$@") > $out 2>&1; local rc=$?; log "exit $rc"
  met $n after; kill $MW; stopit $n; echo "$n,$label,$rc" >> $R/loads-index.csv
  echo "min MemAvailable MiB: $(awk '{print $2}' $R/memavail-load$n.txt | sort -n | head -1)"
  if [ $rc -ne 0 ]; then fail "tool exit $rc ($label)"; return 1; fi; }
endv() { cp $T/strata-$CFG.log $R/engine.log 2>/dev/null; cp $T/strata-$CFG.json $T/run-$CFG.sh $R/ 2>/dev/null; log "== $V done (failed=$FAILED)"; }
bench() { pload A-$1-run$2 $R/A/A-$1-run$2.txt $PY -u polystrata.py benchmark --model $NAME --port 8099 --prompt-tokens $1 --json $R/A/A-$1-run$2.json; }
needle() { pload needle-$1 $R/needle/needle-$1.txt $PY -u tools/needle_bench.py --url http://127.0.0.1:8099 --lengths $1 --depths $2 --out $R/needle/needle-$1.json; }

# setup.py for groot at each context (card idle when this runs), then the hand-edited BasinKV copies
do_setup() {
  export HOME=$W/home XDG_CONFIG_HOME=$W<path> XDG_DATA_HOME=$W<path> XDG_CACHE_HOME=$W<path>
  for spec in groot-128k:131072 groot-196k:196608 groot-262k:262144; do v=${spec%%:*}; c=${spec##*:}
    log "######## $v: setup.py --family groot --model Q4_K_M --context $c"
    (cd $T && .venv/bin/python -u setup.py --family groot --model Q4_K_M --context $c --yes --no-start --data-dir $W/data --host 127.0.0.1 --port 8099) > $W/variants/setup-$v.log 2>&1; echo "exit $?"
    mkdir -p $W/variants/$v; mv $T/strata-*.json $T/run-*.sh $W/variants/$v/ 2>/dev/null; cp $W/variants/setup-$v.log $W/variants/$v/; ls $W/variants/$v
    b=${v/groot-/groot-bkv}; rm -rf $W/variants/$b; mkdir -p $W/variants/$b/setup-original; cp $W/variants/$v/* $W/variants/$b/setup-original/
    cp $W/variants/$v/strata-*.json $W/variants/$v/run-*.sh $W/variants/$b/
    python3 $W/add-basinkv.py $W/variants/$b/strata-*.json && (cd $W/variants/$b && diff -u setup-original/strata-*.json strata-*.json > basinkv-hand-edit.diff; cat basinkv-hand-edit.diff)
    echo "UNOFFICIAL: --basinkv hand-added to the setup-written config (setup.py poly.10 does not offer BasinKV for groot)" > $W/variants/$b/UNOFFICIAL.txt
  done; log "== setups done"; }

stage=${1:-all}; V=none; R=$W/results/groot-misc; mkdir -p $R
[ $stage = setup ] || [ $stage = all ] && do_setup
if [ $stage = smoke ] || [ $stage = all ]; then V=groot-bkv128k; newr $V; swap_in $V
  bench 6000 1 || exit 3; endv; fi
if [ $stage = bkv128k ] || [ $stage = all ]; then V=groot-bkv128k; newr $V; swap_in $V
  for N in 6000 24000 47000 94000; do for k in 1 2 3; do
    [ -f $R/A/A-$N-run$k.json ] && continue; bench $N $k || exit 3; done; done
  needle 32k,64k,128k 10,50,90 || exit 3; endv; fi
# From here a failure is a RESULT (the limit), recorded by fail(); the script moves on and does not troubleshoot.
# Ramp tools get a 35 min timeout (stop rule: a single prefill past ~30 min); a timeout counts as the limit.
# step V N needlelen -> 0 ok, 1 failed (load or recall tool)
step() { V=$1; newr $V; swap_in $V; TMO=2100; bench $2 1 && needle $3 50; local rc=$?; TMO=5400; endv; [ $rc -eq 0 ] && return 0; echo "LIMIT/FAIL at $V (recorded)"; return 1; }
qsetup() { export HOME=$W/home XDG_CONFIG_HOME=$W<path> XDG_DATA_HOME=$W<path> XDG_CACHE_HOME=$W<path>
  local v=$1; shift; log "######## $v: setup.py $*"
  (cd $T && .venv/bin/python -u setup.py "$@" --yes --no-start --data-dir $W/data --host 127.0.0.1 --port 8099) > $W/variants/setup-$v.log 2>&1; echo "exit $?"
  mkdir -p $W/variants/$v; mv $T/strata-*.json $T/run-*.sh $W/variants/$v/ 2>/dev/null; cp $W/variants/setup-$v.log $W/variants/$v/; ls $W/variants/$v; }
if [ $stage = plain128k ] || [ $stage = all ]; then V=groot-128k; newr $V; swap_in $V
  bench 94000 1 && needle 128k 10,50,90; endv; fi
if [ $stage = gramp ] || [ $stage = all ]; then
  step groot-bkv196k 133000 192k && step groot-bkv262k 177500 256k; fi
# Qwen4 context ramp with BasinKV (OFFICIAL: setup.py offers --basinkv for qwen4; configs unedited), user-requested;
# plus a plain (no BasinKV) 262144 step at the same prompt to show where plain stops.
if [ $stage = q4ramp ] || [ $stage = all ]; then
  qsetup q4-bkv196k --family qwen4 --model UD-Q4_K_XL --context 196608 --basinkv
  qsetup q4-bkv262k --family qwen4 --model UD-Q4_K_XL --context 262144 --basinkv
  qsetup q4-262k --family qwen4 --model UD-Q4_K_XL --context 262144
  step q4-bkv196k 133000 192k && step q4-bkv262k 177500 256k
  step q4-262k 177500 256k
fi
rm -f $T/strata-*.json $T/run-*.sh
log "== stage $stage complete"
