#!/bin/bash
S=<run-dir>
export HOME=$S/home XDG_CONFIG_HOME=$S<path> XDG_DATA_HOME=$S<path> XDG_CACHE_HOME=$S<path>
cd $S/upstream/terminal && exec .venv/bin/python -u setup.py --family qwen36 --model UD-Q4_K_M --yes --no-start --data-dir $S/data --host 127.0.0.1 --port 8099
