#!/bin/bash
W=<run-dir>
export HOME=$W/home XDG_CONFIG_HOME=$W<path> XDG_DATA_HOME=$W<path> XDG_CACHE_HOME=$W<path>
cd $W/upstream/terminal
run() { v=$1; shift; echo "######## $v: setup.py $* $(date -u +%T)"
  .venv/bin/python -u setup.py "$@" --yes --no-start --data-dir $W/data --host 127.0.0.1 --port 8099 > $W/variants/setup-$v.log 2>&1; echo "exit $?"
  mkdir -p $W/variants/$v; mv strata-*.json run-*.sh $W/variants/$v/ 2>/dev/null; ls $W/variants/$v; }
run q4-64k --family qwen4 --model UD-Q4_K_XL --context 65536
run q4-bkv128k --family qwen4 --model UD-Q4_K_XL --context 131072 --basinkv
run q36-bkv128k --family qwen36 --model UD-Q4_K_M --context 131072 --basinkv
run q4-128k --family qwen4 --model UD-Q4_K_XL --context 131072
run q36-128k --family qwen36 --model UD-Q4_K_M --context 131072
echo "== setups done $(date -u +%T)"
