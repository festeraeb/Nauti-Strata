#!/bin/sh
cd "<polystrata-checkout>/terminal"
exec "<polystrata-checkout>/terminal/.venv/bin/python" "<polystrata-checkout>/terminal/serve/server.py" "--engine" "strata" "--config" "<polystrata-checkout>/terminal/strata-inkling-ud-q4_k_xl.json" "--port" "8099"
