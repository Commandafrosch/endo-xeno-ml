#!/bin/bash
#SBATCH --job-name=step06_doc_variables
#SBATCH --output=/work/%u/endo-xeno-smiles-ml/logs/%x-%j.out
#SBATCH --error=/work/%u/endo-xeno-smiles-ml/logs/%x-%j.err
#SBATCH --time=00:30:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=2
##SBATCH --mail-type=END,FAIL
##SBATCH --mail-user=alek.vettermann@gmail.com

# =============================================================================
# Documentation Variables Generator (Step 6/6)
# =============================================================================
# Generates LaTeX macros and JSON/YAML exports from model results.
#
# Data Flow:
#   INPUT:  results/models/evaluation_results.json (from Step 3)
#           results/fingerprints/fingerprint_metadata.csv (from Step 2)
#   OUTPUT: doc/variables/doc_variables.tex (LaTeX macros for main.pdf)
#           results/documentation/doc_variables.json (JSON export)
#           results/documentation/doc_variables.yaml (YAML export)
#
# Generated LaTeX Macros (examples):
#   \rocAUC{0.947}           - ROC-AUC score
#   \accuracy{0.935}         - Classification accuracy
#   \totalMolecules{612558}  - Total molecules in dataset
#   \endoCount{405432}       - Endogenous molecule count
#   \xenoCount{207126}       - Xenobiotic molecule count
#
# These macros are used directly in main.tex sections (especially 04_ergebnisse.tex)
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
DOC_VARIABLES_DIR="$REPO_DIR/doc/variables"
CONFIG_FILE="$REPO_DIR/config/config.yaml"

mkdir -p "$RESULTS_DIR/documentation" "$LOG_DIR" "$DOC_VARIABLES_DIR"

echo "========================================================================"
echo "  Documentation Variables Generator (Step 6/6)"
echo "========================================================================"
echo "  Job ID:      ${SLURM_JOB_ID:-local}"
echo "  Node:        ${SLURMD_NODENAME:-$(hostname)}"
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

# ---------- Input Validation ----------
EVAL_JSON="$RESULTS_DIR/models/evaluation_results.json"
META_CSV="$RESULTS_DIR/fingerprints/fingerprint_metadata.csv"

echo "[INFO] Checking required input files..."
if [[ ! -s "$EVAL_JSON" ]]; then
    echo "[ERR] Missing: $EVAL_JSON"
    echo "[ERR] Please run Step 3 (training) first!"
    exit 1
fi
echo "[OK] $(basename "$EVAL_JSON")"

if [[ ! -s "$META_CSV" ]]; then
    echo "[ERR] Missing: $META_CSV"
    echo "[ERR] Please run Step 2 (fingerprints) first!"
    exit 1
fi
echo "[OK] $(basename "$META_CSV")"

# ---------- Execute Variable Generation ----------
cd "$REPO_DIR"

echo ""
echo "[INFO] Generating documentation variables..."

python src/step06_generate_doc_variables.py \
    --results-file "$EVAL_JSON" \
    --metadata-file "$META_CSV" \
    --output-dir "$RESULTS_DIR/documentation" \
    --config-file "$CONFIG_FILE" \
    --base-name doc_variables \
    --log-level INFO

RC=$?
if (( RC != 0 )); then
    echo "[ERR] Variable generation failed with exit code $RC"
    exit $RC
fi

# ---------- STRICT Output Validation & Copy ----------
echo ""
echo "=== STRICT Output Validation ==="

TEX_FILE="$RESULTS_DIR/documentation/doc_variables.tex"
JSON_FILE="$RESULTS_DIR/documentation/doc_variables.json"

# REQUIRED: LaTeX file
if [[ ! -f "$TEX_FILE" ]]; then
    echo "[ERR] CRITICAL: doc_variables.tex not created"
    echo "[ERR] Variable generation failed."
    exit 1
fi
if [[ ! -s "$TEX_FILE" ]]; then
    echo "[ERR] CRITICAL: doc_variables.tex is empty"
    exit 1
fi

# Validate LaTeX file contains actual macros (not empty definitions)
macro_count=$(grep -c '\\def\\' "$TEX_FILE" 2>/dev/null || echo 0)
if (( macro_count < 10 )); then
    echo "[ERR] CRITICAL: doc_variables.tex has too few macros ($macro_count)"
    echo "[ERR] Expected at least 10 LaTeX macro definitions."
    exit 1
fi
echo "[OK] doc_variables.tex contains $macro_count macro definitions"

# REQUIRED: JSON file
if [[ ! -f "$JSON_FILE" ]]; then
    echo "[ERR] CRITICAL: doc_variables.json not created"
    exit 1
fi
if [[ ! -s "$JSON_FILE" ]]; then
    echo "[ERR] CRITICAL: doc_variables.json is empty"
    exit 1
fi
echo "[OK] doc_variables.json validated"

# Copy to doc/variables
echo ""
echo "[INFO] Copying to doc/variables/..."
cp "$TEX_FILE" "$DOC_VARIABLES_DIR/" || { echo "[ERR] Failed to copy tex file"; exit 1; }
echo "[OK] doc_variables.tex -> doc/variables/"

cp "$JSON_FILE" "$DOC_VARIABLES_DIR/" || { echo "[ERR] Failed to copy json file"; exit 1; }
echo "[OK] doc_variables.json -> doc/variables/"

# Optional: YAML file
YAML_FILE="$RESULTS_DIR/documentation/doc_variables.yaml"
if [[ -f "$YAML_FILE" ]]; then
    cp "$YAML_FILE" "$DOC_VARIABLES_DIR/"
    echo "[OK] doc_variables.yaml -> doc/variables/"
fi

# ---------- Display Generated Variables Preview ----------
echo ""
echo "=== LaTeX Variables Preview ==="
if [[ -f "$DOC_VARIABLES_DIR/doc_variables.tex" ]]; then
    echo "[INFO] Key macros from doc_variables.tex:"
    grep -E "^\\\\def\\\\(rocAUC|accuracy|totalMolecules|endoCount|xenoCount|precision|recall)" \
        "$DOC_VARIABLES_DIR/doc_variables.tex" 2>/dev/null | head -10 || \
    head -20 "$DOC_VARIABLES_DIR/doc_variables.tex"
fi

# ---------- Verify Documentation Plots Exist ----------
echo ""
echo "=== Verifying Documentation Plots ==="
DOC_FIGURES="$REPO_DIR/doc/figures"
REQUIRED_PLOTS=(
    "confusion_matrix.png"
    "roc_pr_curves.png"
    "feature_importance.png"
    "chemical_space_pca.png"
    "bit_distribution.png"
)
plot_count=$(find "$DOC_FIGURES" -name "*.png" 2>/dev/null | wc -l)
echo "[INFO] Found $plot_count plot files in doc/figures/"

# List all plots for verification
echo "[INFO] Available plots:"
ls -la "$DOC_FIGURES"/*.png 2>/dev/null | head -20 || echo "  (no plots found)"

# ---------- Summary ----------
duration=$(( $(date +%s) - start_ts ))
echo ""
echo "========================================================================"
echo "  Step 6/6 (Documentation Variables) COMPLETE ✅"
echo "========================================================================"
echo "  Duration:    ${duration}s"
echo "  LaTeX:       $DOC_VARIABLES_DIR/doc_variables.tex"
echo "  JSON:        $RESULTS_DIR/documentation/doc_variables.json"
echo "  YAML:        $RESULTS_DIR/documentation/doc_variables.yaml"
echo ""
echo "  PIPELINE COMPLETE! All steps finished successfully."
echo "  Results are ready for LaTeX compilation."
echo "========================================================================"