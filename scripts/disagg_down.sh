#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"   # ROOT, M (models), DS (datasets), PYTHONPATH
# Stop a deployment started by disagg_up.sh. Usage: disagg_down.sh <tag>
F="$ROOT/results/disagg/${1:-d1}/pids"
[ -f "$F" ] || { echo "no pid file"; exit 0; }
while read -r p; do kill "$p" 2>/dev/null; done < "$F"; sleep 6
while read -r p; do kill -9 "$p" 2>/dev/null; done < "$F"; echo stopped
