#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/find_python.sh"
"$PYTHON" -m unittest discover -s "$PROJECT_ROOT/tests" -v
