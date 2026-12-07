#!/bin/bash
# Follow-up after the run-groot.sh harness error: Qwen4 BasinKV 196K and 262K (official setup configs, unedited), then restore production.
W=<run-dir>
until grep -q "== production restored\|STOPPED" $W/run-groot.log; do sleep 5; done
echo "== run-groot finished; stopping production again for the q4 BasinKV steps $(date -u +%T)"
systemctl stop <production-service>
source <(sed -n "/^set -u/,/^stage=/p" $W/run-groot.sh | grep -v "^stage=")
source <(sed -n "/^# From here a failure/,/^if \[ \$stage = plain128k/p" $W/run-groot.sh | grep -v "^if ")
rm -f $T/strata-*.json $T/run-*.sh
step q4-bkv196k 133000 192k; rm -f $T/strata-*.json $T/run-*.sh
step q4-bkv262k 177500 256k; rm -f $T/strata-*.json $T/run-*.sh
log "== q4 BasinKV steps complete"
systemctl start <production-service>
for i in $(seq 1 90); do curl -s -m 3 http://127.0.0.1:8080/health | grep -q "\"loaded\": true" && break; sleep 2; done
echo "== production restored $(date -u +%T) $(curl -s -m 5 http://127.0.0.1:8080/health | head -c 90)"
