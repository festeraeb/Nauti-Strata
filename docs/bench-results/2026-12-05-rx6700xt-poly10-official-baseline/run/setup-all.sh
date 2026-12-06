#!/bin/bash
S=<run-dir>
export HOME=$S/home XDG_CONFIG_HOME=$S<path> XDG_DATA_HOME=$S<path> XDG_CACHE_HOME=$S<path>
cd $S/upstream/terminal
for fm in qwen36:UD-Q3_K_M gemma4:UD-Q3_K_M gemma4:UD-Q4_K_M gemma4:QAT-UD-Q4_K_XL groot:Q4_K_M ornith:APEX-I-COMPACT tiel:UD-Q3_K_XL qwen4:UD-Q4_K_XL; do
  f=${fm%%:*}; m=${fm#*:}; echo "######## $f $m $(date -u +%T)"
  .venv/bin/python -u setup.py --family $f --model $m --yes --no-start --data-dir $S/data --host 127.0.0.1 --port 8099 > $S/setup-$f-$m.log 2>&1
  echo "exit $? $(date -u +%T)"; grep -E "\[ok\] (size|context|conversation|start script)|\[!\]|error|Error|refus|download" $S/setup-$f-$m.log | head -12 | cut -c1-200
done
echo "== setup-all done $(date -u +%T)"
