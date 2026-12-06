#!/bin/bash
S=<run-dir>
until grep -q "pincheck done" $S/pincheck.log; do sleep 15; done
echo "== production stop $(date -u +%T)"; systemctl stop <production-service>
for N in qwen36-ud-q4_k_m qwen36-ud-q3_k_m gemma4-ud-q4_k_m gemma4-ud-q3_k_m gemma4-qat-ud-q4_k_xl groot-q4_k_m ornith-apex-i-compact tiel-ud-q3_k_xl qwen4-ud-q4_k_xl inkling-ud-q4_k_xl; do
  $S/bench-model.sh $N || echo "RUNNER ERROR $N"
done
systemctl stop <bench-unit> 2>/dev/null
echo "== all models done $(date -u +%T)"
systemctl start <production-service>
for i in $(seq 1 90); do curl -s -m 3 http://127.0.0.1:8080/health | grep -q '"loaded": true' && break; sleep 2; done
echo "== production restored $(date -u +%T) $(curl -s -m 5 http://127.0.0.1:8080/health | head -c 90)"
