#!/bin/bash
#SBATCH --job-name=step04_visualization
#SBATCH --output=/work/%u/endo-xeno-smiles-ml/logs/%x-%j.out
#SBATCH --error=/work/%u/endo-xeno-smiles-ml/logs/%x-%j.err
#SBATCH --time=01:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
##SBATCH --mail-type=END,FAIL
##SBATCH --mail-user=alek.vettermann@gmail.com

# =============================================================================
# Comprehensive Visualization (Step 4/6)
# =============================================================================
# Generates all plots for documentation and analysis as documented in:
# - main.pdf Chapter 4 (Ergebnisse): Results visualization
#
# Data Flow:
#   INPUT:  results/fingerprints/morgan_fingerprints.npz
#           results/fingerprints/fingerprint_metadata.csv
#           results/models/random_forest_model.pkl
#           results/models/evaluation_results.json
#   OUTPUT: results/plots/*.png (all plots)
#           doc/figures/*.png (copied for LaTeX documentation)
#
# Generated Plots (as specified in config.yaml):
# - Data Exploration: molecular_weight_distribution, logp_distribution,
#                     smiles_length_distribution, ring_count_analysis,
#                     descriptor_correlation_heatmap, scaffold_diversity,
#                     class_distribution, molecular_properties, chemical_space_pca
# - Model Performance: roc_curves, confusion_matrix, feature_importance
# - Fingerprint Analysis: bit_distribution, tanimoto_heatmap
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
DOC_FIGURES="$REPO_DIR/doc/figures"
CONFIG_FILE="$REPO_DIR/config/config.yaml"

mkdir -p "$RESULTS_DIR/plots" "$LOG_DIR" "$DOC_FIGURES"

echo "========================================================================"
echo "  Comprehensive Visualization (Step 4/6)"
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
export MPLBACKEND=Agg  # Non-interactive backend for cluster

# ---------- Input Validation ----------
REQUIRED_FILES=(
    "$RESULTS_DIR/fingerprints/morgan_fingerprints.npz"
    "$RESULTS_DIR/fingerprints/fingerprint_metadata.csv"
    "$RESULTS_DIR/models/random_forest_model.pkl"
    "$RESULTS_DIR/models/evaluation_results.json"
)

echo "[INFO] Checking required input files..."
for f in "${REQUIRED_FILES[@]}"; do
    if [[ ! -s "$f" ]]; then
        echo "[ERR] Missing input: $f"
        echo "[ERR] Please run Steps 2 and 3 first!"
        exit 1
    fi
    echo "[OK] $(basename "$f")"
done

# ---------- Execute Visualization ----------
cd "$REPO_DIR"

echo ""
echo "[INFO] Generating comprehensive visualizations..."

python src/run_visualization.py \
    --fingerprint-file "$RESULTS_DIR/fingerprints/morgan_fingerprints.npz" \
    --metadata-file "$RESULTS_DIR/fingerprints/fingerprint_metadata.csv" \
    --model-file "$RESULTS_DIR/models/random_forest_model.pkl" \
    --results-file "$RESULTS_DIR/models/evaluation_results.json" \
    --output-dir "$RESULTS_DIR/plots" \
    --config-path "$CONFIG_FILE" \
    --log-level INFO \
    --skip-dashboards

RC=$?
if (( RC != 0 )); then
    echo "[ERR] Visualization failed with exit code $RC"
    exit $RC
fi

# ---------- Copy Plots to Documentation Directory ----------
echo ""
echo "[INFO] Copying individual plots to doc/figures/ for LaTeX (no dashboards/overviews)..."

# Individual plots for documentation - organized by category
# These are SEPARATE plots, NOT dashboards or overview plots
copied=0

# Copy individual plots from each category subdirectory
echo "[INFO] Processing data_exploration plots..."
for f in "$RESULTS_DIR/plots/data_exploration"/*.png; do
    [[ -f "$f" ]] || continue
    base=$(basename "$f")
    # Skip any dashboard/overview/combined plots
    if [[ "$base" == *"dashboard"* ]] || [[ "$base" == *"overview"* ]] || [[ "$base" == *"combined"* ]]; then
        echo "[SKIP] Skipping dashboard/overview: $base"
        continue
    fi
    cp "$f" "$DOC_FIGURES/"
    echo "[OK] Copied data_exploration/$base"
    ((copied++))
done

echo "[INFO] Processing model_performance plots..."
for f in "$RESULTS_DIR/plots/model_performance"/*.png; do
    [[ -f "$f" ]] || continue
    base=$(basename "$f")
    # Skip any dashboard/overview/combined plots
    if [[ "$base" == *"dashboard"* ]] || [[ "$base" == *"overview"* ]] || [[ "$base" == *"combined"* ]]; then
        echo "[SKIP] Skipping dashboard/overview: $base"
        continue
    fi
    cp "$f" "$DOC_FIGURES/"
    echo "[OK] Copied model_performance/$base"
    ((copied++))
done

echo "[INFO] Processing fingerprint_analysis plots..."
for f in "$RESULTS_DIR/plots/fingerprint_analysis"/*.png; do
    [[ -f "$f" ]] || continue
    base=$(basename "$f")
    # Skip any dashboard/overview/combined plots
    if [[ "$base" == *"dashboard"* ]] || [[ "$base" == *"overview"* ]] || [[ "$base" == *"combined"* ]]; then
        echo "[SKIP] Skipping dashboard/overview: $base"
        continue
    fi
    cp "$f" "$DOC_FIGURES/"
    echo "[OK] Copied fingerprint_analysis/$base"
    ((copied++))
done

# Explicitly SKIP documentation dashboard plots (user does not want these)
echo "[INFO] Skipping documentation/summary_dashboard.png (user requested no dashboards)"

# Apply documentation-friendly naming for key plots
echo ""
echo "[INFO] Applying documentation-friendly names..."
declare -A PLOT_RENAMES=(
    ["roc_pr_curves.png"]="roc_curve_results.png"
    ["confusion_matrix.png"]="confusion_matrix_results.png"
    ["bit_distribution.png"]="bit_distribution_analysis.png"
    ["chemical_space_pca.png"]="class_distribution_pca.png"
    ["molecular_properties.png"]="molecular_properties_comparison.png"
)

for src_name in "${!PLOT_RENAMES[@]}"; do
    dst_name="${PLOT_RENAMES[$src_name]}"
    if [[ -f "$DOC_FIGURES/$src_name" ]] && [[ ! -f "$DOC_FIGURES/$dst_name" ]]; then
        mv "$DOC_FIGURES/$src_name" "$DOC_FIGURES/$dst_name"
        echo "[RENAME] $src_name -> $dst_name"
    fi
done

echo "[INFO] Copied $copied individual plot files to documentation (no dashboards)"

# ---------- STRICT Output Validation ----------
echo ""
echo "=== STRICT Output Validation ==="

# Count plots in each category
data_plots=$(find "$RESULTS_DIR/plots/data_exploration" -name "*.png" 2>/dev/null | wc -l)
model_plots=$(find "$RESULTS_DIR/plots/model_performance" -name "*.png" 2>/dev/null | wc -l)
fp_plots=$(find "$RESULTS_DIR/plots/fingerprint_analysis" -name "*.png" 2>/dev/null | wc -l)
total_plots=$((data_plots + model_plots + fp_plots))

echo "[INFO] Data exploration plots: $data_plots"
echo "[INFO] Model performance plots: $model_plots"
echo "[INFO] Fingerprint analysis plots: $fp_plots"
echo "[INFO] Total plots generated: $total_plots"

# STRICT: Ensure minimum plots were generated
if (( total_plots < 5 )); then
    echo "[ERR] CRITICAL: Too few plots generated ($total_plots). Expected at least 5."
    echo "[ERR] Visualization likely failed."
    exit 1
fi

if (( data_plots < 2 )); then
    echo "[ERR] CRITICAL: Too few data exploration plots ($data_plots). Check visualization."
    exit 1
fi

if (( model_plots < 2 )); then
    echo "[ERR] CRITICAL: Too few model performance plots ($model_plots). Check visualization."
    exit 1
fi

echo "[OK] Plot generation validated"

# Verify plots were copied to doc/figures
doc_plot_count=$(find "$DOC_FIGURES" -name "*.png" 2>/dev/null | wc -l)
echo "[INFO] Plots in doc/figures: $doc_plot_count"

if (( copied < 5 )); then
    echo "[ERR] CRITICAL: Too few plots copied to documentation ($copied). Expected at least 5."
    exit 1
fi

echo "[OK] Documentation plots validated"

# ---------- Summary ----------
duration=$(( $(date +%s) - start_ts ))
echo ""
echo "========================================================================"
echo "  Step 4/6 (Visualization) COMPLETE ✅"
echo "========================================================================"
echo "  Duration:    ${duration}s (~$(echo "scale=1; $duration/60" | bc) min)"
echo "  Plots:       $RESULTS_DIR/plots/ ($plot_count files)"
echo "  Doc Figures: $DOC_FIGURES/"
echo "  Next Step:   Step 6 (Documentation Variables)"
echo "========================================================================"