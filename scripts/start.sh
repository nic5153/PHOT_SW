#!/usr/bin/env bash
# Start NEON Astro Console on Linux (Pop!_OS, Ubuntu, ...) or WSL.
# Opens the default browser unless --no-browser is given; other options
# (--host, --port) pass through to `python -m neon_photometry serve`.
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/find_python.sh"

echo "Using Python: $PYTHON"
exec "$PYTHON" -m neon_photometry serve "$@"
