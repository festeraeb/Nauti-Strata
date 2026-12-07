#!/bin/bash
# PolyStrata poly.11 first set on the RX 6700 XT (gfx1031, 12 GB). Bench mode (production stays down; not restored here).
# Approved: Sonny via Foreman ("move testing to poly.11"; order: package check on the card, then P11-qwen4-q4kxl, then P11-qwen36-q4km).
# Per config: poly.11 setup.py (unedited) writes the config; fresh load on 127.0.0.1:8099; the expert profile is reset to its snapshot first.
# Card-level package check on the first load: /health, engine log lines, one short chat, error scan.
# Method (as last night's q4vq36): A/ strata_bench --runs 3 --clients 2 --long; mirror x3 default (2000,8000) + x3 24000 (run 1 cold, 2-3 warm);
# needle 32K 10/50/90; demo (5 fixed prompts); plus needle ladder 8k,16k,32k,48k,60k at 10/50/90.
# Stop rules (end the job): crash (server not loaded after a tool), OOM/HIP/segfault lines, MemAvailable < 4 GiB, garbage output, disk/pool guard.
# A load failure ends only that config. A tool timeout (90 min) or error ends only that tool.
set -u
J=<job-dir>; R=$J/results; J0=<tonight-job-dir>
P=<poly11-dir>; PT=$P/upstream/terminal; PPY=$PT/.venv/bin/python; U=<bench-unit>
W=<poly10-run-dir>   # mirror.py lives here (same file as last night)
export PYTHONDONTWRITEBYTECODE=1
STOP=0; mkdir -p $R
log() { echo "$* $(date -u +%T)"; }
fail() { echo "$1" >> $R/FAILURES-raw.txt; log "$1"; }
memwatch() { ( while sleep 5; do m=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo); echo "$(date -u +%T) $m" >> $1/memavail.txt
    if [ $m -lt 4096 ]; then echo "$(date -u +%T) MemAvailable $m MiB < 4096" > $1/LOWMEM.txt; systemctl stop $U 2>/dev/null; break; fi; done ) & MW=$!
  ( while sleep 2; do for f in /sys/class/drm/card*/device/mem_info_vram_used; do echo "$(date -u +%T) $(cat $f)"; done >> $1/vram.txt; done ) & VW=$!; }
unwatch() { kill $MW $VW 2>/dev/null; }
tool() { local d=$1 name=$2 out=$3 url=$4; shift 4; log "== $(basename $d) $name"
  (cd $PT && timeout 5400 "$@") > $out 2>&1; local rc=$?; log "$name exit $rc"; echo "$name,$rc" >> $d/tools-index.csv
  [ $rc = 124 ] && fail "TIMEOUT $(basename $d): $name over 90 min (that tool stopped; job continues)"
  [ $rc != 0 ] && [ $rc != 124 ] && fail "NOTE $(basename $d): $name exit $rc (recorded; job continues)"
  curl -s -m 5 $url/health | grep -q '"loaded": true' || { fail "FAILED $(basename $d): server not loaded after $name (crash) (stop rule)"; STOP=1; return 1; }
  [ -f $d/LOWMEM.txt ] && { fail "FAILED $(basename $d): $(cat $d/LOWMEM.txt) (stop rule)"; STOP=1; return 1; }; return 0; }
methods() { local d=$1 url=$2
  tool $d strata_bench $d/A/strata_bench.txt $url $PPY -u tools/strata_bench.py --url $url --runs 3 --clients 2 --long --out $d/A || return
  for k in 1 2 3; do tool $d mirror-default-run$k $d/mirror/mirror-default-run$k.txt $url $PPY -u $W/mirror.py --url $url --mode bench --prompt-tokens 2000,8000 --json $d/mirror/mirror-default-run$k.json || return; done
  for k in 1 2 3; do tool $d mirror-24000-run$k $d/mirror/mirror-24000-run$k.txt $url $PPY -u $W/mirror.py --url $url --mode bench --prompt-tokens 24000 --json $d/mirror/mirror-24000-run$k.json || return; done
  tool $d needle $d/needle/needle.txt $url $PPY -u tools/needle_bench.py --url $url --out $d/needle/needle.json || return
  tool $d demo $d/demo/demo.txt $url $PPY -I $J/demo.py --url $url --prompts $J/demo/prompts.json --out $d/demo || return
  grep -q "^EMPTY_OR_ERROR: none" $d/demo/demo.txt || { fail "FAILED $(basename $d): demo replies empty/error ($(grep EMPTY_OR_ERROR $d/demo/demo.txt)) (garbage-output stop rule; check by hand)"; STOP=1; return; }
  tool $d needle-ladder $d/needle/ladder.txt $url $PPY -u tools/needle_bench.py --url $url --lengths 8k,16k,32k,48k,60k --depths 10,50,90 --out $d/needle/ladder.json || return; }
newd() { local d=$R/$1; mkdir -p $d/setup $d/A $d/mirror $d/needle $d/demo $d/journal $d/metrics; touch $d/.start; echo "$2" > $d/LABEL.txt; echo $d; }
errscan() { local d=$1; grep -i -E "out of memory|hipError|HIP error|segmentation|core dumped|oom-kill" $d/engine.log $d/setup/*.log $d/setup/*.txt $d/journal/*.txt 2>/dev/null | grep -v -i "no out of memory" | head -8 > $d/error-scan.txt
  [ -s $d/error-scan.txt ] && { fail "FAILED $(basename $d): OOM/HIP/crash line in logs (see error-scan.txt) (stop rule)"; STOP=1; }; }
smoke() { local d=$1 url=$2 EL=$3; mkdir -p $d/verify
  { echo "# card-level package check, $(date -u +%FT%TZ), first load of the poly.11 rdna2 engine on a physical RX 6700 XT (gfx1031)"
    echo "engine: $(tr -d '\n ' < $PT/engine-poly/BUILD.json)"
    echo "health: $(curl -s -m5 $url/health)"
    echo "--- engine log, load lines:"; grep -E "engine started|loaded in|routed experts|HIP|hip|gfx|ROCm|device|VRAM pressure|expert cache|conversation cache" $EL | head -20
    echo "--- short chat (temperature 0, max_tokens 64, thinking off):"
    curl -s -m 120 $url/v1/chat/completions -H 'Content-Type: application/json' \
      -d '{"messages":[{"role":"user","content":"Reply with exactly the word: ready"}],"temperature":0,"max_tokens":64,"chat_template_kwargs":{"enable_thinking":false}}'
    echo; echo "--- error scan of the engine log so far:"; grep -i -E "out of memory|hipError|HIP error|segmentation|abort|fatal" $EL | head -5 || true
    echo "--- vision: none in this package (BUILD.json vision none; setup: images off on AMD); no vision smoke possible"; } > $d/verify/card-check.txt 2>&1
  grep -q '"content"' $d/verify/card-check.txt && log "card check: chat answered" || { fail "FAILED $(basename $d): card check chat gave no content (stop rule)"; STOP=1; }; }

# pconf NAME PACK LABEL setup-args...
pconf() { local N=$1 PK=$2 L=$3; shift 3
  [ $STOP = 1 ] && { log "skip $N (job stopped)"; return; }
  local d=$(newd $N "$L"); rm -f $PT/strata-*.json $PT/run-*.sh $PT/strata-*.log
  log "######## $N: poly.11 setup.py $*"
  (cd $PT && env HOME=$P/home XDG_CONFIG_HOME=$P<path> XDG_DATA_HOME=$P<path> XDG_CACHE_HOME=$P<path> STRATA_POLY_PREBUILT_URL=$P/pkg \
     $PPY -u setup.py "$@" --yes --no-start --data-dir $P/data --host 127.0.0.1 --port 8099) > $d/setup/setup-console.txt 2>&1
  log "setup exit $?"; cp $PT/strata-*.json $PT/run-*.sh $d/setup/ 2>/dev/null
  local CFG=$(ls $PT/run-*.sh 2>/dev/null | head -1); [ -z "$CFG" ] && { fail "FAILED $N: setup wrote no run script (no load)"; STOP=1; return; }
  local PROF=$P/data/packs/$PK/expert-profile.txt; cp $J/profiles/$PK.txt $PROF; echo "$(date -u +%T) $N $(sha256sum $PROF | cut -c1-64)" >> $R/profile-resets.txt
  memwatch $d
  systemd-run -q --unit $U -p MemoryMax=50G -p MemorySwapMax=0 -p Restart=no -p Environment=HOME=$P/home -p Environment=PYTHONDONTWRITEBYTECODE=1 $CFG
  local ok=0; for i in $(seq 1 600); do curl -s -m 3 http://127.0.0.1:8099/health | grep -q '"loaded": true' && { ok=1; break; }; systemctl is-active -q $U || break; sleep 2; done
  if [ $ok = 0 ]; then fail "FAILED $N: did not reach health loaded (no load)"; STOP=1; else
    curl -s -m5 http://127.0.0.1:8099/health > $d/metrics/health.json; curl -s -m10 http://127.0.0.1:8099/metrics > $d/metrics/before.json
    cp $d/metrics/before.json $d/experts-at-load.txt
    [ "${SMOKE:-0}" = 1 ] && smoke $d http://127.0.0.1:8099 $(ls $PT/strata-*.log | head -1)
    [ $STOP = 0 ] && methods $d http://127.0.0.1:8099
    curl -s -m10 http://127.0.0.1:8099/metrics > $d/metrics/after.json; fi
  unwatch; local INV=$(systemctl show -p InvocationID --value $U); systemctl stop $U
  journalctl _SYSTEMD_INVOCATION_ID=$INV -o short-iso --no-pager > $d/journal/server.txt 2>/dev/null
  journalctl --since "@$(stat -c %Y $d/.start)" -o short-iso --no-pager 2>/dev/null | grep -i -E "amdgpu|oom|hip|killed" > $d/journal/system.txt
  cp $PT/strata-*.log $d/engine.log 2>/dev/null; cp $PROF $d/setup/expert-profile-after.txt; rm -f $PT/strata-*.json $PT/run-*.sh $PT/strata-*.log
  errscan $d; log "== $N done (stop=$STOP)"; }
loadfail_ok() { local d=$1
  if [ $STOP = 1 ] && [ ! -s $d/tools-index.csv ] && [ ! -f $d/LOWMEM.txt ] && [ ! -f $d/verify/card-check.txt ]; then
    { echo "== engine.log tail"; tail -40 $d/engine.log 2>/dev/null; echo "== server journal tail"; tail -40 $d/journal/server.txt 2>/dev/null; } > $d/FAILURE-log-tail.txt
    fail "RESULT $(basename $d): did not load (load failure ends only this config; see FAILURE-log-tail.txt); job continues"; STOP=0; fi; }
gpuidle() { local v=0; for i in $(seq 1 90); do v=$(cat /sys/class/drm/card*/device/mem_info_vram_used | sort -n | tail -1)
    [ $v -lt 1073741824 ] && { log "GPU idle check: VRAM used $((v/1048576)) MiB"; echo "$(date -u +%T) $((v/1048576)) MiB" >> $R/gpu-idle-checks.txt; return 0; }; sleep 2; done
  fail "NOTE: VRAM not back to idle ($((v/1048576)) MiB after 180 s) before the next load"; }

# ---- start
log "== start; pool $(cat $J/pool-pct.txt 2>/dev/null)%"
gpuidle
SMOKE=1 pconf P11-qwen4-q4kxl qwen4-ud-q4_k_xl "PolyStrata poly.11 setup.py --family qwen4 --model UD-Q4_K_XL --context 65536 (official, unedited)" \
      --family qwen4 --model UD-Q4_K_XL --context 65536
loadfail_ok $R/P11-qwen4-q4kxl; gpuidle
pconf P11-qwen36-q4km qwen36-ud-q4_k_m "PolyStrata poly.11 setup.py --family qwen36 --model UD-Q4_K_M --context 65536 (official, unedited; production's quant but NOT production's settings: setup default 65536, cache auto, tail skip 6)" \
      --family qwen36 --model UD-Q4_K_M --context 65536
loadfail_ok $R/P11-qwen36-q4km; gpuidle
for k in qwen4-ud-q4_k_xl qwen36-ud-q4_k_m; do cp $J/profiles/$k.txt $P/data/packs/$k/expert-profile.txt; done
log "expert profiles restored to the job's start snapshots"
log "== job finished (stop=$STOP); production NOT restored (Bench mode)"
