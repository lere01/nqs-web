#!/usr/bin/env bash
# Serves the playground locally. Usage: scripts/serve_demo.sh [port]
set -euo pipefail
port="${1:-8998}"
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
echo "playground: http://localhost:$port/app/"
exec python3 -m http.server "$port" --directory "$repo"
