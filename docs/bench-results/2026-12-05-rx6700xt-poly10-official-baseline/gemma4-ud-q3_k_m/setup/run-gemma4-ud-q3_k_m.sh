#!/bin/sh
cd "<polystrata-checkout>/terminal"
exec "<polystrata-checkout>/terminal/.venv/bin/python" "<polystrata-checkout>/terminal/serve/server.py" "--engine" "strata" "--config" "<polystrata-checkout>/terminal/strata-gemma4-ud-q3_k_m.json" "--port" "8099"
