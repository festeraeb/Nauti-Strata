#!/bin/sh
cd "<polystrata-checkout>/terminal"
exec "<polystrata-checkout>/terminal/.venv/bin/python" "<polystrata-checkout>/terminal/serve/server.py" "--engine" "strata" "--config" "<polystrata-checkout>/terminal/strata-qwen36-ud-q4_k_m.json" "--port" "8099"
