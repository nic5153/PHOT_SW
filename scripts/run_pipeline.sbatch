#!/usr/bin/env bash
#SBATCH --job-name=neon-photometry
#SBATCH --output=neon-photometry-%j.out
#SBATCH --error=neon-photometry-%j.err
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G

set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: sbatch scripts/run_pipeline.sbatch /absolute/path/to/pipeline.json" >&2
  exit 2
fi

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

python -m neon_photometry run "$1"

