#!/usr/bin/env bash
# Start NEON Astro Console under WSL/Linux with the first Python that can
# import numpy, scipy and astropy. Override with: NEON_PYTHON=/path/to/python
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

candidates=()
[[ -n "${NEON_PYTHON:-}" ]] && candidates+=("$NEON_PYTHON")
[[ -n "${CONDA_PREFIX:-}" ]] && candidates+=("$CONDA_PREFIX/bin/python")
for base in "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/miniforge3" "$HOME/mambaforge" "/opt/conda"; do
  candidates+=("$base/envs/neon-astro/bin/python" "$base/envs/dsp/bin/python" "$base/bin/python")
done
for name in python3 python; do
  if command -v "$name" >/dev/null 2>&1; then candidates+=("$(command -v "$name")"); fi
done

PYTHON=""
for candidate in "${candidates[@]}"; do
  if [[ -x "$candidate" ]] && "$candidate" -c "import numpy, scipy, astropy" >/dev/null 2>&1; then
    PYTHON="$candidate"
    break
  fi
done

if [[ -z "$PYTHON" ]]; then
  cat >&2 <<EOF

NEON Astro Console could not find a Python with numpy, scipy and astropy installed.

Fix it one of these ways, then run this script again:
  1. Conda (recommended):  conda env create -f "$PROJECT_ROOT/environment.yml"
                           conda activate neon-astro
  2. Existing Python:      python3 -m pip install -r "$PROJECT_ROOT/requirements.txt"
  3. Point at a Python that already has them:
                           NEON_PYTHON=/path/to/python $0

EOF
  exit 1
fi

echo "Using Python: $PYTHON"
exec "$PYTHON" -m neon_photometry serve "$@"
