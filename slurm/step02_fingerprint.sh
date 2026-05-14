#!/bin/bash
#SBATCH --job-name=step02_fingerprint
#SBATCH --output=/work/%u/endo-xeno-smiles-ml/logs/%x-%j.out
#SBATCH --error=/work/%u/endo-xeno-smiles-ml/logs/%x-%j.err
#SBATCH --time=01:30:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=16
##SBATCH --mail-type=END,FAIL
##SBATCH --mail-user=alek.vettermann@gmail.com

# =============================================================================
# Morgan Fingerprint Generation (Step 2/6) - SINGLE JOB VERSION
# =============================================================================
# Implements Morgan fingerprint generation as documented in:
# - main.pdf Chapter 2 (Theorie): Morgan fingerprint algorithm (ECFP4)
# - main.pdf Chapter 3 (Methoden): Implementation with radius=2, 2048 bits
#
# Data Flow:
#   INPUT:  results/processed/molecules_with_descriptors.csv (from Step 1)
#   OUTPUT: results/fingerprints/morgan_fingerprints.npz (sparse matrix)
#           results/fingerprints/fingerprint_metadata.csv (labels + SMILES)
#           results/fingerprints/generation_info.yaml (parameters)
#
# Expected Statistics (from main.pdf):
# - Fingerprint sparsity: ~3.2% (average 65 active bits per molecule)
# - Endogenous molecules: ~62 ± 18 bits (compact structures)
# - Xenobiotic molecules: ~69 ± 23 bits (higher diversity)
# =============================================================================
set -euo pipefail

start_ts=$(date +%s)

# ---------- Path Detection ----------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"

# Detect work directory
if [[ -d "/work/${USER:-$(whoami)}" ]]; then
    WORK_DIR="${WORK_DIR:-/work/${USER:-$(whoami)}/endo-xeno-smiles-ml}"
else
    WORK_DIR="${WORK_DIR:-$REPO_DIR}"
fi

RESULTS_DIR="$WORK_DIR/results"
LOG_DIR="$WORK_DIR/logs"
CONFIG_FILE="$REPO_DIR/config/config.yaml"

mkdir -p "$RESULTS_DIR/fingerprints" "$LOG_DIR"

echo "========================================================================"
echo "  Fingerprint Generation (Step 2/6)"
echo "========================================================================"
echo "  Job ID:      ${SLURM_JOB_ID:-local}"
echo "  Node:        ${SLURMD_NODENAME:-$(hostname)}"
echo "  CPUs:        ${SLURM_CPUS_PER_TASK:-$(nproc)}"
echo "  Memory:      ${SLURM_MEM_PER_NODE:-?}MB"
echo "  Started:     $(date)"
echo "  Repo Dir:    $REPO_DIR"
echo "  Work Dir:    $WORK_DIR"
echo "  Results Dir: $RESULTS_DIR"
echo "========================================================================"

# ---------- Environment Setup ----------
module purge 2>/dev/null || true
module load Conda 2>/dev/null || module load Miniconda3 2>/dev/null || true
conda activate endo-xeno-ml || { echo "[ERR] Failed to activate conda env"; exit 1; }

echo "[INFO] Python: $(python --version 2>&1)"
echo "[INFO] Python path: $(which python)"

export PYTHONPATH="$REPO_DIR/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-$(nproc)}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-$(nproc)}

# ---------- Input Validation ----------
INPUT_CSV="$RESULTS_DIR/processed/molecules_with_descriptors.csv"
if [[ ! -s "$INPUT_CSV" ]]; then
    echo "[ERR] Missing input file: $INPUT_CSV"
    echo "[ERR] Please run Step 1 (preprocessing) first!"
    exit 1
fi

INPUT_LINES=$(wc -l < "$INPUT_CSV")
echo "[INFO] Input file: $INPUT_CSV ($((INPUT_LINES - 1)) molecules)"

# ---------- Execute Fingerprint Generation ----------
cd "$REPO_DIR"

echo "[INFO] Starting fingerprint generation..."
echo "[INFO] Configuration: radius=2, nbits=2048, useChirality=true"

# Use --force flag if FORCE_RERUN=1 is set
FORCE_FLAG=""
if [[ "${FORCE_RERUN:-0}" == "1" ]]; then
    FORCE_FLAG="--force"
    echo "[INFO] Force mode enabled - ignoring checkpoints"
fi

python src/step02_fingerprint_analysis.py \
    --input-file "$INPUT_CSV" \
    --output-dir "$RESULTS_DIR" \
    --config-path "$CONFIG_FILE" \
    --max-workers ${SLURM_CPUS_PER_TASK:-$(nproc)} \
    --log-level INFO \
    $FORCE_FLAG

RC=$?
if (( RC != 0 )); then
    echo "[ERR] Fingerprint generation failed with exit code $RC"
    exit $RC
fi

# ---------- STRICT Output Validation ----------
FP_FILE="$RESULTS_DIR/fingerprints/morgan_fingerprints.npz"
META_FILE="$RESULTS_DIR/fingerprints/fingerprint_metadata.csv"
INFO_FILE="$RESULTS_DIR/fingerprints/generation_info.yaml"

echo ""
echo "=== STRICT Output Validation ==="

# Check fingerprint file
if [[ ! -f "$FP_FILE" ]]; then
    echo "[ERR] CRITICAL: Fingerprint file not created: $FP_FILE"
    exit 1
fi
if [[ ! -s "$FP_FILE" ]]; then
    echo "[ERR] CRITICAL: Fingerprint file is empty: $FP_FILE"
    exit 1
fi
fp_size=$(du -h "$FP_FILE" | cut -f1)
echo "[OK] morgan_fingerprints.npz ($fp_size)"

# Check metadata file
if [[ ! -f "$META_FILE" ]]; then
    echo "[ERR] CRITICAL: Metadata file not created: $META_FILE"
    exit 1
fi
if [[ ! -s "$META_FILE" ]]; then
    echo "[ERR] CRITICAL: Metadata file is empty: $META_FILE"
    exit 1
fi
meta_size=$(du -h "$META_FILE" | cut -f1)
echo "[OK] fingerprint_metadata.csv ($meta_size)"

# Validate molecule count
meta_lines=$(wc -l < "$META_FILE")
mol_count=$((meta_lines - 1))
echo "[OK] Metadata contains $mol_count molecules"

if (( mol_count < 1000 )); then
    echo "[ERR] CRITICAL: Metadata has suspiciously few molecules: $mol_count"
    echo "[ERR] Expected hundreds of thousands of molecules. Something went wrong."
    exit 1
fi

# ---------- Summary ----------
duration=$(( $(date +%s) - start_ts ))
echo ""
echo "========================================================================"
echo "  Step 2/6 (Fingerprint Generation) COMPLETE ✅"
echo "========================================================================"
echo "  Duration:    ${duration}s (~$(echo "scale=1; $duration/60" | bc) min)"
echo "  Output:      $RESULTS_DIR/fingerprints/"
echo "  Files:       morgan_fingerprints.npz, fingerprint_metadata.csv"
echo "  Next Step:   Step 3 (Model Training)"
echo "========================================================================"
