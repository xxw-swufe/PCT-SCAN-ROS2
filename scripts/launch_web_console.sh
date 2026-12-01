#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd -P)"

source "$SCRIPT_DIR/_pct_scan_env.sh"
cd "$PROJECT_ROOT/web_console"
exec python3 server.py
