#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"   # ROOT, M (models), DS (datasets), PYTHONPATH
# Usage: fleet_down.sh <dir>
F="$1/pids"; [ -f "$F" ] || exit 0
while read -r p; do kill "$p" 2>/dev/null; done < "$F"; sleep 6
while read -r p; do kill -9 "$p" 2>/dev/null; done < "$F"; echo "fleet stopped"
