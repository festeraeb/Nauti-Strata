#!/bin/bash
S=<run-dir>
until grep -q "setup-all done" $S/setup-all.log; do sleep 15; done
export HOME=$S/home XDG_CONFIG_HOME=$S<path> XDG_DATA_HOME=$S<path> XDG_CACHE_HOME=$S<path>
cd $S/upstream/terminal; echo "######## inkling UD-Q4_K_XL $(date -u +%T)"
.venv/bin/python -u setup.py --family inkling --model UD-Q4_K_XL --yes --no-start --data-dir $S/data --host 127.0.0.1 --port 8099 > $S/setup-inkling-UD-Q4_K_XL.log 2>&1
echo "exit $? $(date -u +%T)"; echo "== inkling setup done"
