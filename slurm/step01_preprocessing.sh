#!/bin/bash
#SBATCH --job-name=step01_preprocessing
#SBATCH --output=/work/%u/endo-xeno-smiles-ml/logs/%x-%j.out
#SBATCH --error=/work/%u/endo-xeno-smiles-ml/logs/%x-%j.err
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
# Optional mail
##SBATCH --mail-type=BEGIN,END,FAIL
##SBATCH --mail-user=alek.vettermann@gmail.com
# NOTE: Adjust /work/vetterma if your user work path differs.

# =============================================================================
# Data Preprocessing (Step 1/6)
# =============================================================================
# Implements SMILES standardization and descriptor calculation as documented in:
# - main.pdf Chapter 3 (Methoden): Standardization procedure and descriptor set
# - main.pdf Chapter 4 (Ergebnisse): Data statistics and quality metrics
#
# Key Processing (from config/config.yaml):
# - Input: Raw SMILES files (endo-smiles_v2.smi, xeno-smiles_v2.smi)
# - Data sources: COCONUT, HMDB (endogenous); CECscreen (xenobiotic)
# - Standardization: Salt removal, neutralization, canonical SMILES
# - Descriptors: 14 RDKit descriptors (MolWt, MolLogP, TPSA, etc.)
# - Expected statistics (documented in Chapter 4):
#   * Initial: 940,365 molecules (66.3% endo, 33.7% xeno)
#   * After standardization: 923,789 (98.2% success)
#   * After deduplication: 612,558 (final dataset)
# - Output: standardized_smiles.csv with descriptors and labels
#
# Tunable env vars (export before sbatch or edit here):
#   PREPROC_MAX_WORKERS      -> override auto worker count (default = min(SLURM_CPUS, 4))
#   PREPROC_CHUNKS_PER_WORKER-> target chunks per worker (default 6)
#   PREPROC_MIN_CHUNK        -> minimum chunk size (default 200)
#   PREPROC_MAX_CHUNK        -> MAXIMUM chunk size (default 500) - CRITICAL for preventing
#                               "BrokenProcessPool" errors when cluster kills processes
#                               due to memory limits. Reduce to 100-200 if OOM kills occur.
#   PREPROC_FORCE=1          -> force re-run ignoring checkpoints
#
# If you see "BrokenProcessPool" errors, try:
#   export PREPROC_MAX_CHUNK=100
#   export PREPROC_MAX_WORKERS=2
# Or request more memory: #SBATCH --mem-per-cpu=8G
# =============================================================================
set -euo pipefail

# Disable core dumps to prevent huge core-python files
ulimit -c 0

start_ts=$(date +%s)

# ---------- Robust Path Detection ---------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Primary candidates in priority order
CANDIDATES=()
# 1. User provided
[[ -n ${REPO_DIR:-} ]] && CANDIDATES+=("$REPO_DIR")
# 2. SLURM submission directory (original cwd at sbatch)
[[ -n ${SLURM_SUBMIT_DIR:-} ]] && CANDIDATES+=("$SLURM_SUBMIT_DIR")
# 3. Parent of script location (works when not copied to spool or when --chdir used)
CANDIDATES+=("$(cd "${SCRIPT_DIR}/.." && pwd)")
# 4. Home clone default
CANDIDATES+=("$HOME/endo-xeno-smiles-ml")
# Deduplicate
DEDUP=()
for c in "${CANDIDATES[@]}"; do
  skip=false
  for d in "${DEDUP[@]}"; do [[ $c == "$d" ]] && skip=true && break; done
  [[ $skip == true ]] || DEDUP+=("$c")
done
REPO_DIR=""
for c in "${DEDUP[@]}"; do
  if [[ -f "$c/config/config.yaml" ]]; then REPO_DIR="$c"; break; fi
done
if [[ -z $REPO_DIR ]]; then
  echo "[ERR] Could not locate repository (searched: ${DEDUP[*]}). Export REPO_DIR=/path/to/clone." >&2; exit 1
fi

# Default WORK_ROOT to /work/vetterma if present else REPO_DIR
WORK_ROOT_DEFAULT="/work/vetterma"
if [[ -d $WORK_ROOT_DEFAULT ]]; then
  WORK_DIR="${WORK_DIR:-$WORK_ROOT_DEFAULT/endo-xeno-smiles-ml}"
else
  WORK_DIR="${WORK_DIR:-$REPO_DIR}"
fi
BASE_DIR="${BASE_DIR:-$WORK_DIR}"
RESULTS_DIR="$WORK_DIR/results"
LOG_DIR="$WORK_DIR/logs"
TMP_DIR="$WORK_DIR/tmp/preprocessing"
RAW_DIR="${RAW_DIR_OVERRIDE:-$REPO_DIR/data/raw}"  # allow RAW_DIR_OVERRIDE to point elsewhere
CONFIG_FILE="$REPO_DIR/config/config.yaml"
mkdir -p "$RESULTS_DIR/processed" "$LOG_DIR" "$TMP_DIR" "$WORK_DIR/tmp"

# Strict validation - raw data MUST exist, no fallbacks
if [[ ! -d $RAW_DIR ]]; then
  echo "[ERR] RAW data directory not found: $RAW_DIR"
  echo "[ERR] Please ensure raw data is available at $REPO_DIR/data/raw/"
  exit 1
fi

# (No extra exec redirection needed; #SBATCH now uses absolute path)

echo "[INFO] Step01 preprocessing starting $(date)"
echo "[INFO] Directories:"
echo "        SCRIPT_DIR=$SCRIPT_DIR"
echo "        REPO_DIR=$REPO_DIR"
echo "        WORK_DIR=$WORK_DIR"
echo "        RESULTS_DIR=$RESULTS_DIR"
echo "        LOG_DIR=$LOG_DIR"
echo "        RAW_DIR=$RAW_DIR"
[[ -d $REPO_DIR ]] || { echo "[ERR] REPO_DIR not found: $REPO_DIR"; exit 1; }
[[ -d $RAW_DIR ]] || { echo "[ERR] RAW_DIR missing: $RAW_DIR"; exit 1; }
[[ -f $CONFIG_FILE ]] || { echo "[ERR] CONFIG_FILE not found: $CONFIG_FILE"; exit 1; }

echo "[INFO] Checking raw data files..."
ls -lh "$RAW_DIR"/*.smi || { echo "[ERR] No .smi files in $RAW_DIR"; exit 1; }

# ---------- Conda / Python Env ----------
activate_ok=false
have_conda(){ command -v conda >/dev/null 2>&1; }
module purge >/dev/null 2>&1 || true
if ! have_conda; then module load Conda 2>/dev/null || true; fi
if ! have_conda; then module load Miniconda3 2>/dev/null || true; fi
if ! have_conda; then module load Anaconda3 2>/dev/null || true; fi
if have_conda; then set +e; conda activate endo-xeno-ml 2>/dev/null && activate_ok=true; set -e; fi
if [[ $activate_ok != true ]]; then
  echo "[ERR] Could not activate 'endo-xeno-ml' conda env"
  echo "[INFO] Available conda envs:"
  conda env list 2>/dev/null || echo "  (conda env list failed)"
  exit 1
else
  echo "[INFO] Activated conda env 'endo-xeno-ml'"
  echo "[INFO] Python version: $(python --version 2>&1)"
  echo "[INFO] Python path: $(which python)"
fi

# ---------- Runtime Environment Vars ----------
CPUS=${SLURM_CPUS_PER_TASK:-${SLURM_NTASKS:-1}}
JOB_ID=${SLURM_JOB_ID:-none}
NODE=${SLURMD_NODENAME:-$(hostname 2>/dev/null || echo unknown)}
MEM_PER_CPU=${SLURM_MEM_PER_CPU:-?}
export PYTHONPATH="$REPO_DIR/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=$CPUS
export MKL_NUM_THREADS=$CPUS
export OPENBLAS_NUM_THREADS=$CPUS
export NUMEXPR_NUM_THREADS=$CPUS
echo "[INFO] CPUs=$CPUS MEM/CPU=$MEM_PER_CPU NODE=$NODE JOB=$JOB_ID"

# ---------- Input Checks ----------
for f in endo-smiles_v2.smi xeno-smiles_v2.smi; do
  path="$RAW_DIR/$f"
  if [[ ! -s "$path" ]]; then echo "[ERR] Missing input file: $path"; exit 1; fi
  echo "[INFO] Found $(basename "$path") (lines: $(wc -l < "$path"))"
done

cd "$REPO_DIR"

OUT_CSV="$RESULTS_DIR/processed/molecules_with_descriptors.csv"
# NOTE: SKIP_IF_PRESENT removed - always run preprocessing to ensure real data is generated

MAX_WORKERS=${PREPROC_MAX_WORKERS:-${SLURM_CPUS_PER_TASK:-1}}
ARGS=(
  --input-dir "$RAW_DIR"
  --output-dir "$RESULTS_DIR"
  --config-path "$CONFIG_FILE"
  --max-workers "$MAX_WORKERS"
  --log-level INFO
)
[[ "${PREPROC_FORCE:-0}" = 1 ]] && ARGS+=(--force)

echo "[INFO] Python interpreter: $(command -v python || echo none)"
python -V || true

echo "[INFO] Using arguments: ${ARGS[*]}"
if [[ ! -f src/step01_preprocessing.py ]]; then
  echo "[ERR] Missing script src/step01_preprocessing.py in $REPO_DIR"; exit 1
fi
python src/step01_preprocessing.py "${ARGS[@]}" || { RC=$?; echo "[ERR] Preprocessing failed ($RC)"; exit $RC; }

# STRICT OUTPUT VALIDATION - no fallbacks
if [[ ! -f "$OUT_CSV" ]]; then
  echo "[ERR] CRITICAL: Output file not created: $OUT_CSV"
  echo "[ERR] Preprocessing failed to generate required output."
  exit 1
fi

if [[ ! -s "$OUT_CSV" ]]; then
  echo "[ERR] CRITICAL: Output file is empty: $OUT_CSV"
  echo "[ERR] Preprocessing failed to generate valid data."
  exit 1
fi

lines=$(( $(wc -l < "$OUT_CSV") - 1 ))
if (( lines < 1000 )); then
  echo "[ERR] CRITICAL: Output file has suspiciously few molecules: $lines"
  echo "[ERR] Expected hundreds of thousands of molecules. Something went wrong."
  exit 1
fi

echo "[OK] Output file validated: $OUT_CSV"
echo "[OK] Molecules processed: $lines"

rm -rf "$TMP_DIR" || true

duration=$(( $(date +%s) - start_ts ))
printf '[INFO] Step01 done in %ss (~%.1f min)\n' "$duration" "$(echo "$duration/60" | bc -l)"
echo "Step 1/6 (Data Preprocessing) completed successfully ✅"
echo "[INFO] Job finished at $(date)"
exit 0