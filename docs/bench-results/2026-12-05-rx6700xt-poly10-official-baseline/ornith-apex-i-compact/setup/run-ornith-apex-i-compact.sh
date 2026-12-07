#!/bin/sh
cd "<polystrata-checkout>/terminal"
exec "<polystrata-checkout>/terminal/.venv/bin/python" "<polystrata-checkout>/terminal/serve/server.py" "--engine" "strata" "--config" "<polystrata-checkout>/terminal/strata-ornith-apex-i-compact.json" "--port" "8099"
