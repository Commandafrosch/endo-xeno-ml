#!/usr/bin/env bash
# =============================================================================
# FULL PIPELINE RUNNER - Endo-Xeno SMILES Classification
# =============================================================================
# Submits all pipeline steps with proper dependencies to SLURM.
# 
# Usage:
#   ./slurm/run_full_pipeline.sh [--dry-run]
#   
# Environment Variables:
#   WORK_DIR         - Working directory (default: /work/$USER/endo-xeno-smiles-ml)
#   PARTITION        - SLURM partition (optional)
#   ACCOUNT          - SLURM account (optional)
#   MAIL_USER        - Email for notifications (optional)
#
# Pipeline Steps:
#   1. Preprocessing  → molecules_with_descriptors.csv
#   2. Fingerprints   → morgan_fingerprints.npz, fingerprint_metadata.csv
#   3. Training       → random_forest_model.pkl, evaluation_results.json
#   4. Visualization  → plots/*.png (copied to doc/figures/)
#   6. Doc Variables  → doc_variables.tex, doc_variables.json
#
# Data Flow Verification:
#   Step 1 OUTPUT: results/processed/molecules_with_descriptors.csv
#   Step 2 INPUT:  results/processed/molecules_with_descriptors.csv ✓
#   Step 2 OUTPUT: results/fingerprints/morgan_fingerprints.npz
#                  results/fingerprints/fingerprint_metadata.csv
#   Step 3 INPUT:  results/fingerprints/morgan_fingerprints.npz ✓
#                  results/fingerprints/fingerprint_metadata.csv ✓
#   Step 3 OUTPUT: results/models/random_forest_model.pkl
#                  results/models/evaluation_results.json
#   Step 4 INPUT:  All above files ✓
#   Step 6 INPUT:  results/models/evaluation_results.json ✓
#                  results/fingerprints/fingerprint_metadata.csv ✓
# =============================================================================
set -euo pipefail

# ---------- Configuration ----------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Detect work directory
if [[ -d "/work/${USER:-$(whoami)}" ]]; then
    WORK_DIR="${WORK_DIR:-/work/${USER:-$(whoami)}/endo-xeno-smiles-ml}"
else
    WORK_DIR="${WORK_DIR:-$REPO_DIR}"
fi

LOG_DIR="$WORK_DIR/logs"
RESULTS_DIR="$WORK_DIR/results"
mkdir -p "$LOG_DIR" "$RESULTS_DIR"

# Parse arguments
DRY_RUN=false
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=true

# Build SBATCH extra args
SBATCH_EXTRA=""
[[ -n "${PARTITION:-}" ]] && SBATCH_EXTRA+=" --partition=$PARTITION"
[[ -n "${ACCOUNT:-}" ]] && SBATCH_EXTRA+=" --account=$ACCOUNT"
[[ -n "${MAIL_USER:-}" ]] && SBATCH_EXTRA+=" --mail-type=END,FAIL --mail-user=$MAIL_USER"

echo "=================================================================="
echo "  ENDO-XENO SMILES CLASSIFICATION PIPELINE"
echo "=================================================================="
echo "  Repo Dir:    $REPO_DIR"
echo "  Work Dir:    $WORK_DIR"
echo "  Results Dir: $RESULTS_DIR"
echo "  Log Dir:     $LOG_DIR"
echo "  Mode:        $([[ $DRY_RUN == true ]] && echo 'DRY-RUN' || echo 'LIVE')"
echo "  Extra Args:  ${SBATCH_EXTRA:-<none>}"
echo "=================================================================="

# ---------- Pre-flight Validation ----------
echo ""
echo "=== Pre-flight Validation ==="

# Check config file exists
if [[ ! -f "$REPO_DIR/config/config.yaml" ]]; then
    echo "[ERR] Config file not found: $REPO_DIR/config/config.yaml"
    exit 1
fi
echo "[OK] Config file exists"

# Check raw data files exist
RAW_DIR="$REPO_DIR/data/raw"
if [[ ! -f "$RAW_DIR/endo-smiles_v2.smi" ]]; then
    echo "[ERR] Missing raw data: $RAW_DIR/endo-smiles_v2.smi"
    exit 1
fi
if [[ ! -f "$RAW_DIR/xeno-smiles_v2.smi" ]]; then
    echo "[ERR] Missing raw data: $RAW_DIR/xeno-smiles_v2.smi"
    exit 1
fi
echo "[OK] Raw data files exist"

# Check Python scripts exist
for script in step01_preprocessing.py step02_fingerprint_analysis.py step03_train.py run_visualization.py step06_generate_doc_variables.py; do
    if [[ ! -f "$REPO_DIR/src/$script" ]]; then
        echo "[ERR] Missing Python script: $REPO_DIR/src/$script"
        exit 1
    fi
done
echo "[OK] All Python scripts exist"

# Check SLURM scripts exist and are executable
for script in step01_preprocessing.sh step02_fingerprint.sh step03_train.sh step04_visualization.sh step06_doc_variables.sh; do
    if [[ ! -f "$SCRIPT_DIR/$script" ]]; then
        echo "[ERR] Missing SLURM script: $SCRIPT_DIR/$script"
        exit 1
    fi
done
echo "[OK] All SLURM scripts exist"

# Create required directories
mkdir -p "$WORK_DIR/results/processed" \
         "$WORK_DIR/results/fingerprints" \
         "$WORK_DIR/results/models" \
         "$WORK_DIR/results/plots/data_exploration" \
         "$WORK_DIR/results/plots/model_performance" \
         "$WORK_DIR/results/plots/fingerprint_analysis" \
         "$WORK_DIR/results/plots/documentation" \
         "$WORK_DIR/results/documentation" \
         "$LOG_DIR"
echo "[OK] Output directories created"

# Verify doc directories exist
mkdir -p "$REPO_DIR/doc/figures" "$REPO_DIR/doc/variables"
echo "[OK] Documentation directories ready"

echo "=== Pre-flight Validation Complete ✅ ==="
echo ""

# Check for sbatch
if ! command -v sbatch &>/dev/null; then
    echo "[WARN] sbatch not found - switching to dry-run mode"
    DRY_RUN=true
fi

# Function to submit job
# Returns only the job ID on stdout, logs to stderr
submit_job() {
    local name=$1
    local script=$2
    local deps=${3:-}
    
    local script_path="$SCRIPT_DIR/$script"
    [[ -f "$script_path" ]] || { echo "[ERR] Script not found: $script_path" >&2; exit 1; }
    
    local dep_arg=""
    [[ -n "$deps" ]] && dep_arg="--dependency=afterok:$deps"
    
    if [[ $DRY_RUN == true ]]; then
        local fake_id="DRY_$((RANDOM % 10000))"
        echo "[DRY] Would submit: $name" >&2
        echo "      Script: $script" >&2
        [[ -n "$deps" ]] && echo "      Depends on: $deps" >&2
        echo "$fake_id"
    else
        local job_id
        # shellcheck disable=SC2086
        job_id=$(sbatch --parsable \
            --export=ALL,REPO_DIR="$REPO_DIR",WORK_DIR="$WORK_DIR" \
            $SBATCH_EXTRA \
            $dep_arg \
            "$script_path")
        echo "[OK] Submitted $name -> Job ID: $job_id" >&2
        echo "$job_id"
    fi
}

echo ""
echo "=== Submitting Pipeline Jobs ==="
echo ""

# Step 1: Preprocessing
echo "--- Step 1/5: Data Preprocessing ---"
JOB1=$(submit_job "preprocessing" "step01_preprocessing.sh")

# Step 2: Fingerprints (depends on step 1)
echo ""
echo "--- Step 2/5: Fingerprint Generation ---"
JOB2=$(submit_job "fingerprints" "step02_fingerprint.sh" "$JOB1")

# Step 3: Training (depends on step 2)
echo ""
echo "--- Step 3/5: Model Training ---"
JOB3=$(submit_job "training" "step03_train.sh" "$JOB2")

# Step 4: Visualization (depends on step 3)
echo ""
echo "--- Step 4/5: Visualization ---"
JOB4=$(submit_job "visualization" "step04_visualization.sh" "$JOB3")

# Step 6: Documentation Variables (depends on step 4 - needs plots and all prior results)
echo ""
echo "--- Step 5/5: Documentation Variables ---"
JOB6=$(submit_job "doc_variables" "step06_doc_variables.sh" "$JOB4")

echo ""
echo "=================================================================="
echo "  PIPELINE SUBMISSION COMPLETE"
echo "=================================================================="
echo ""
printf "  %-15s %-12s %s\n" "STEP" "JOB_ID" "DEPENDS_ON"
printf "  %-15s %-12s %s\n" "─────────────" "───────────" "──────────"
printf "  %-15s %-12s %s\n" "1-Preprocess" "$JOB1" "-"
printf "  %-15s %-12s %s\n" "2-Fingerprints" "$JOB2" "$JOB1"
printf "  %-15s %-12s %s\n" "3-Training" "$JOB3" "$JOB2"
printf "  %-15s %-12s %s\n" "4-Visualization" "$JOB4" "$JOB3"
printf "  %-15s %-12s %s\n" "6-DocVariables" "$JOB6" "$JOB4"
echo ""
echo "  Monitor with: squeue -u $USER"
echo "  Logs at:      $LOG_DIR/"
echo "=================================================================="

# Save job tracking info
cat > "$LOG_DIR/pipeline_jobs.txt" << EOF
# Endo-Xeno Pipeline Jobs - $(date)
STEP1_PREPROCESS=$JOB1
STEP2_FINGERPRINTS=$JOB2
STEP3_TRAINING=$JOB3
STEP4_VISUALIZATION=$JOB4
STEP6_DOC_VARIABLES=$JOB6
EOF

echo "  Job tracking saved to: $LOG_DIR/pipeline_jobs.txt"
echo ""
echo "  Expected outputs:"
echo "    - results/processed/molecules_with_descriptors.csv"
echo "    - results/fingerprints/morgan_fingerprints.npz"
echo "    - results/models/random_forest_model.pkl"
echo "    - results/models/evaluation_results.json"
echo "    - results/plots/*.png (individual plots)"
echo "    - doc/figures/*.png (copied for LaTeX)"
echo "    - doc/variables/doc_variables.tex (LaTeX macros)"
echo ""
echo "  NOTE: Dashboard/overview plots are SKIPPED."
echo "        Only individual plots are generated for documentation."
