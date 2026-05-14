#!/usr/bin/env python3
"""
CLI wrapper for step04_comprehensive_visualizer.

This script provides a command-line interface for running the comprehensive
visualization step independently from the full pipeline orchestrator.
"""

import argparse
import logging
from pathlib import Path

import joblib
import json
import numpy as np
import pandas as pd
import yaml
from scipy import sparse

from results_manager import ResultsManager
from step04_comprehensive_visualizer import ComprehensiveVisualizer
from utils import setup_logging

logger = logging.getLogger(__name__)


def load_config(config_path: Path) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(
        description="Generate comprehensive visualizations for the Endo-Xeno pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    
    parser.add_argument(
        "--fingerprint-file",
        type=Path,
        default="results/fingerprints/morgan_fingerprints.npz",
        help="Path to the Morgan fingerprints file",
    )
    parser.add_argument(
        "--metadata-file",
        type=Path,
        default="results/fingerprints/fingerprint_metadata.csv",
        help="Path to the fingerprint metadata file",
    )
    parser.add_argument(
        "--model-file",
        type=Path,
        default="results/models/random_forest_model.pkl",
        help="Path to the trained model file",
    )
    parser.add_argument(
        "--results-file",
        type=Path,
        default="results/models/evaluation_results.json",
        help="Path to the evaluation results JSON file",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default="results/plots",
        help="Directory to save visualization outputs",
    )
    parser.add_argument(
        "--config-path",
        type=Path,
        default="config/config.yaml",
        help="Path to the configuration file",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Set the logging level",
    )
    parser.add_argument(
        "--skip-dashboards",
        action="store_true",
        help="Skip generation of dashboard/overview plots (for documentation use)",
    )
    
    args = parser.parse_args()
    
    # Set up logging
    setup_logging(log_level=args.log_level)
    logger.info("Starting visualization generation...")
    
    # Validate input files
    required_files = [
        ("fingerprint-file", args.fingerprint_file),
        ("metadata-file", args.metadata_file),
        ("model-file", args.model_file),
        ("results-file", args.results_file),
        ("config-path", args.config_path),
    ]
    
    for name, path in required_files:
        if not path.exists():
            logger.error(f"Required file not found: {path} ({name})")
            return 1
        logger.info(f"Found {name}: {path}")
    
    # Load configuration
    config = load_config(args.config_path)
    
    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize results manager
    results_dir = args.output_dir.parent if args.output_dir.name == "plots" else args.output_dir
    results_manager = ResultsManager(config, results_dir)
    
    # Initialize visualizer
    visualizer = ComprehensiveVisualizer(config, results_manager)
    
    # Set skip_dashboards flag if requested (for documentation use)
    if args.skip_dashboards:
        visualizer.skip_dashboards = True
        logger.info("Dashboard/overview plots will be SKIPPED (--skip-dashboards flag set)")
    
    # Load fingerprint data
    logger.info("Loading fingerprint data...")
    X = sparse.load_npz(args.fingerprint_file)
    df = pd.read_csv(args.metadata_file)
    y = df["class"].apply(lambda x: 1 if x == "endogenous" else 0).values
    
    logger.info(f"Loaded {X.shape[0]} molecules with {X.shape[1]} features")
    
    # Load visualizer data
    visualizer.load_data(df, X, y)
    
    # Load model
    logger.info("Loading trained model...")
    model = joblib.load(args.model_file)
    visualizer.set_model(model)
    
    # Load evaluation results
    logger.info("Loading evaluation results...")
    with open(args.results_file, "r") as f:
        eval_results = json.load(f)
    
    # Extract predictions from results if available
    if "evaluation" in eval_results:
        eval_data = eval_results["evaluation"]
        if "predictions" in eval_data and "probabilities" in eval_data:
            y_pred = np.array(eval_data["predictions"])
            y_proba = np.array(eval_data["probabilities"])
            
            # Use test indices from split info if available
            split_info = eval_results.get("data_split", {})
            test_indices = split_info.get("test_indices")
            
            if test_indices:
                y_test = y[test_indices]
            else:
                # Assume last 20% is test set
                test_size = len(y_pred)
                y_test = y[-test_size:]
            
            # Set predictions dict on visualizer
            visualizer.predictions = {
                "y_true": y_test,
                "y_pred": y_pred,
                "y_proba": y_proba,
            }
            logger.info(f"Loaded predictions for {len(y_pred)} test samples")
    
    # Generate all visualizations
    logger.info("Generating visualizations...")
    visualizer.generate_all_plots()
    
    # Log summary
    stats = visualizer.plot_stats
    logger.info("=" * 60)
    logger.info("VISUALIZATION SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Plots generated: {stats.get('generated', 0)}")
    logger.info(f"Data points processed: {stats.get('data_points_processed', 0)}")
    logger.info(f"Errors encountered: {stats.get('errors_encountered', 0)}")
    logger.info(f"Output directory: {args.output_dir}")
    logger.info("=" * 60)
    
    logger.info("Visualization generation completed successfully!")
    return 0


if __name__ == "__main__":
    exit(main())
