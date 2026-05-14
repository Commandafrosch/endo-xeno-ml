#!/bin/bash
#SBATCH --job-name=step03_train
#SBATCH --output=/work/%u/endo-xeno-smiles-ml/logs/%x-%j.out
#SBATCH --error=/work/%u/endo-xeno-smiles-ml/logs/%x-%j.err
#SBATCH --time=02:00:00
#SBATCH --mem=128G
#SBATCH --cpus-per-task=16
##SBATCH --mail-type=END,FAIL
##SBATCH --mail-user=alek.vettermann@gmail.com

# =============================================================================
# Model Training (Step 3/6)
# =============================================================================
# Implements Random Forest classification as documented in:
# - main.pdf Chapter 3 (Methoden): Model configuration and training approach
# - main.pdf Chapter 4 (Ergebnisse): Performance metrics and validation
#
# Data Flow:
#   INPUT:  results/fingerprints/morgan_fingerprints.npz (from Step 2)
#           results/fingerprints/fingerprint_metadata.csv (from Step 2)
#   OUTPUT: results/models/random_forest_model.pkl (trained model)
#           results/models/evaluation_results.json (all metrics)
#           results/models/model_summary.yaml (summary for docs)
#           results/models/classification_report.csv
#           results/plots/roc_curve.png, confusion_matrix.png, etc.
#
# Model Configuration (from config.yaml):
# - n_estimators: 500, max_depth: 30, class_weight: balanced
# - Cross-validation: 10-fold scaffold-based
# - Hyperparameter tuning: DISABLED for reproducibility
# =============================================================================
set -euo pipefail

start_ts=$(date +%s)

# ---------- Path Detection ----------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"

if [[ -d "/work/${USER:-$(whoami)}" ]]; then
    WORK_DIR="${WORK_DIR:-/work/${USER:-$(whoami)}/endo-xeno-smiles-ml}"
else
    WORK_DIR="${WORK_DIR:-$REPO_DIR}"
fi

RESULTS_DIR="$WORK_DIR/results"
LOG_DIR="$WORK_DIR/logs"
CONFIG_FILE="$REPO_DIR/config/config.yaml"

mkdir -p "$RESULTS_DIR/models" "$RESULTS_DIR/plots" "$LOG_DIR"

echo "========================================================================"
echo "  Model Training (Step 3/6)"
echo "========================================================================"
echo "  Job ID:      ${SLURM_JOB_ID:-local}"
echo "  Node:        ${SLURMD_NODENAME:-$(hostname)}"
echo "  CPUs:        ${SLURM_CPUS_PER_TASK:-$(nproc)}"
echo "  Started:     $(date)"
echo "  Repo Dir:    $REPO_DIR"
echo "  Work Dir:    $WORK_DIR"
echo "========================================================================"

# ---------- Environment Setup ----------
module purge 2>/dev/null || true
module load Conda 2>/dev/null || module load Miniconda3 2>/dev/null || true
conda activate endo-xeno-ml || { echo "[ERR] Failed to activate conda env"; exit 1; }

echo "[INFO] Python: $(python --version 2>&1)"
export PYTHONPATH="$REPO_DIR/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-$(nproc)}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-$(nproc)}

# ---------- Input Validation ----------
FP_FILE="$RESULTS_DIR/fingerprints/morgan_fingerprints.npz"
META_FILE="$RESULTS_DIR/fingerprints/fingerprint_metadata.csv"

for f in "$FP_FILE" "$META_FILE"; do
    if [[ ! -s "$f" ]]; then
        echo "[ERR] Missing input: $f"
        echo "[ERR] Please run Step 2 (fingerprints) first!"
        exit 1
    fi
    echo "[INFO] Found: $(basename "$f") ($(du -h "$f" | cut -f1))"
done

# ---------- Execute Training ----------
cd "$REPO_DIR"

echo ""
echo "[INFO] Training Random Forest classifier..."
echo "[INFO] Config: n_estimators=500, max_depth=30, 10-fold scaffold CV"

python src/step03_train.py \
    --fingerprint-file "$FP_FILE" \
    --metadata-file "$META_FILE" \
    --output-dir "$RESULTS_DIR" \
    --config-path "$CONFIG_FILE" \
    --log-level INFO

RC=$?
if (( RC != 0 )); then
    echo "[ERR] Training failed with exit code $RC"
    exit $RC
fi

# ---------- STRICT Output Validation ----------
echo ""
echo "=== STRICT Output Validation ==="

# Check model file (REQUIRED)
MODEL_FILE="$RESULTS_DIR/models/random_forest_model.pkl"
if [[ ! -f "$MODEL_FILE" ]]; then
    echo "[ERR] CRITICAL: Model file not created: $MODEL_FILE"
    exit 1
fi
if [[ ! -s "$MODEL_FILE" ]]; then
    echo "[ERR] CRITICAL: Model file is empty: $MODEL_FILE"
    exit 1
fi
echo "[OK] random_forest_model.pkl ($(du -h "$MODEL_FILE" | cut -f1))"

# Check evaluation results (REQUIRED)
EVAL_FILE="$RESULTS_DIR/models/evaluation_results.json"
if [[ ! -f "$EVAL_FILE" ]]; then
    echo "[ERR] CRITICAL: Evaluation results not created: $EVAL_FILE"
    exit 1
fi
if [[ ! -s "$EVAL_FILE" ]]; then
    echo "[ERR] CRITICAL: Evaluation results file is empty: $EVAL_FILE"
    exit 1
fi
echo "[OK] evaluation_results.json ($(du -h "$EVAL_FILE" | cut -f1))"

# Check model summary (optional but expected)
SUMMARY_FILE="$RESULTS_DIR/models/model_summary.yaml"
if [[ -s "$SUMMARY_FILE" ]]; then
    echo "[OK] model_summary.yaml ($(du -h "$SUMMARY_FILE" | cut -f1))"
else
    echo "[WARN] model_summary.yaml missing (optional)"
fi

# STRICT: Validate evaluation results contain required metrics
echo ""
echo "=== Model Performance Validation ==="
python -c "
import json
import sys
with open('$EVAL_FILE') as f:
    r = json.load(f)
    e = r.get('evaluation', r)
    
    # Check required metrics exist
    required = ['roc_auc', 'classification_report', 'confusion_matrix']
    missing = [m for m in required if m not in e]
    if missing:
        print(f'[ERR] CRITICAL: Missing required metrics: {missing}')
        sys.exit(1)
    
    # Display metrics
    print(f'  ROC-AUC:      {e[\"roc_auc\"]:.4f}')
    report = e['classification_report']
    print(f'  Accuracy:     {report[\"accuracy\"]:.4f}')
    
    # Validate metrics are reasonable (not zeros or near-zero)
    if e['roc_auc'] < 0.5:
        print(f'[ERR] CRITICAL: ROC-AUC ({e[\"roc_auc\"]:.4f}) is below random chance!')
        sys.exit(1)
    if report['accuracy'] < 0.5:
        print(f'[ERR] CRITICAL: Accuracy ({report[\"accuracy\"]:.4f}) is below random chance!')
        sys.exit(1)
        
    print('[OK] Metrics validated - model performance is reasonable')
" || { echo "[ERR] CRITICAL: Failed to validate evaluation results"; exit 1; }

# ---------- Summary ----------
duration=$(( $(date +%s) - start_ts ))
echo ""
echo "========================================================================"
echo "  Step 3/6 (Model Training) COMPLETE ✅"
echo "========================================================================"
echo "  Duration:    ${duration}s (~$(echo "scale=1; $duration/60" | bc) min)"
echo "  Model:       $RESULTS_DIR/models/random_forest_model.pkl"
echo "  Results:     $RESULTS_DIR/models/evaluation_results.json"
echo "  Plots:       $RESULTS_DIR/plots/"
echo "  Next Step:   Step 4 (Visualization)"
echo "========================================================================"