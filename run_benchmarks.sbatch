#!/bin/bash
#SBATCH --job-name=gqa-bench
#SBATCH --partition=GPU-shared
#SBATCH --account=cis260009p
#SBATCH --gpus=v100-32:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=40G
#SBATCH --time=01:00:00
#SBATCH --output=logs/bench_%j.out
#SBATCH --error=logs/bench_%j.err

set -euo pipefail

mkdir -p logs

module load cuda/12.6.1
module load anaconda3/2024.10-1
module load gcc/10.2.0
export CC="$(which gcc)"
export CXX="$(which g++)"

echo "=== Job $SLURM_JOB_ID on $(hostname) ==="
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "CUDA: $(nvcc --version | tail -1)"
echo "GCC:  $(gcc --version | head -1)"
echo ""

# SLURM_SUBMIT_DIR is the directory you were in when you ran sbatch.
# Run:  cd .../llmsys-gqa && sbatch run_benchmarks.sbatch
cd "$SLURM_SUBMIT_DIR"
if [ ! -f requirements.txt ]; then
  echo "ERROR: requirements.txt not found in \$SLURM_SUBMIT_DIR=$SLURM_SUBMIT_DIR" >&2
  echo "Submit from the llmsys-gqa repo root, e.g. cd .../llmsys-gqa && sbatch run_benchmarks.sbatch" >&2
  exit 1
fi

# ---------------------------------------------------------------------------
# Build/cache directories (avoid /var/tmp and home quota issues)
# ---------------------------------------------------------------------------
mkdir -p "$SLURM_SUBMIT_DIR/.tmp"
mkdir -p "$SLURM_SUBMIT_DIR/.torch_extensions"
export TMPDIR="$SLURM_SUBMIT_DIR/.tmp"
export TEMP="$SLURM_SUBMIT_DIR/.tmp"
export TMP="$SLURM_SUBMIT_DIR/.tmp"
export TORCH_EXTENSIONS_DIR="$SLURM_SUBMIT_DIR/.torch_extensions"

echo "TMPDIR: $TMPDIR"
echo "TORCH_EXTENSIONS_DIR: $TORCH_EXTENSIONS_DIR"
echo ""

# ---------------------------------------------------------------------------
# Python environment
# ---------------------------------------------------------------------------
# Default: activate repo-local .venv (create once on login node — see requirements.txt).
# Override: export GQA_VENV=/path/to/other/venv before sbatch.
if [ -n "${GQA_VENV:-}" ] && [ -f "${GQA_VENV}/bin/activate" ]; then
  # shellcheck source=/dev/null
  source "${GQA_VENV}/bin/activate"
elif [ -f "${SLURM_SUBMIT_DIR}/.venv/bin/activate" ]; then
  # shellcheck source=/dev/null
  source "${SLURM_SUBMIT_DIR}/.venv/bin/activate"
else
  echo "ERROR: No venv found. Create one from the repo root:" >&2
  echo "  cd $SLURM_SUBMIT_DIR && python3 -m venv .venv && source .venv/bin/activate" >&2
  echo "  pip install -U pip setuptools wheel && pip install -r requirements.txt && pip install -e ." >&2
  exit 1
fi

python --version
which python
echo ""

# Option B — optional one-shot installs (NOT recommended every job):
#   - Does not use the GPU; uses CPU, network, and shared filesystem.
#   - Re-running on many jobs can slow the file server for everyone.
#   Submit with:  sbatch --export=ALL,INSTALL_DEPS=1 run_benchmarks.sbatch
if [ "${INSTALL_DEPS:-0}" = "1" ]; then
  pip install torch --index-url https://download.pytorch.org/whl/cu124
  pip install einops pyyaml tabulate tqdm pytest ninja
  pip install -e .
fi

echo ""
echo "=== Running tests ==="
python -m pytest tests/test_reference.py -v 2>&1 || true
python -m pytest tests/test_naive_cuda.py -v 2>&1 || true

echo ""
echo "=== Running benchmarks ==="
python -m benchmarks.run_all 2>&1

echo ""
echo "=== Done ==="
