"""
Centralized Results Management System for Molecular Classification Pipeline.

This module provides a comprehensive system for collecting, organizing, and
reporting all pipeline results including metrics, plots, and model artifacts.
"""

import json
import logging
import pickle
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import classification_report

logger = logging.getLogger(__name__)


class ResultsManager:
    """
    Centralized manager for all pipeline results and outputs.

    This class handles result collection, organization, visualization coordination,
    and report generation for the molecular classification pipeline.
    """

    def __init__(self, config: Dict, base_output_dir: Union[str, Path]):
        """
        Initialize the ResultsManager.

        Args:
            config: Pipeline configuration dictionary.
            base_output_dir: Base directory for all outputs.
        """
        self.config = config
        self.base_dir = Path(base_output_dir)
        self.results = {
            "metadata": {
                "pipeline_version": "1.0.0",
                "created_at": datetime.now().isoformat(),
                "config_hash": self._hash_config(config),
            },
            "data_info": {},
            "preprocessing_results": {},
            "fingerprint_results": {},
            "training_results": {},
            "evaluation_results": {},
            "plots_generated": {},
            "timing_info": {},
        }

        self._setup_directory_structure()
        self._start_time = datetime.now()

    def _hash_config(self, config: Dict) -> str:
        """Generate a hash of the configuration for reproducibility tracking."""
        import hashlib

        config_str = json.dumps(config, sort_keys=True)
        return hashlib.md5(config_str.encode()).hexdigest()[:8]

    def _setup_directory_structure(self) -> None:
        """Create the organized directory structure for outputs."""
        self.dirs = {}
        structure = self.config["output"]["structure"]

        for key, dirname in structure.items():
            dir_path = self.base_dir / dirname
            dir_path.mkdir(parents=True, exist_ok=True)
            self.dirs[key] = dir_path

        # Create plot subdirectories
        plot_categories = self.config["visualization"]["plot_categories"]
        for category in plot_categories:
            category_dir = self.dirs["plots"] / category
            category_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Created directory structure in {self.base_dir}")

    def add_data_info(self, **kwargs) -> None:
        """Add dataset information to results."""
        self.results["data_info"].update(kwargs)
        logger.debug(f"Added data info: {list(kwargs.keys())}")

    def add_preprocessing_results(self, **kwargs) -> None:
        """Add preprocessing results to results."""
        self.results["preprocessing_results"].update(kwargs)
        logger.debug(f"Added preprocessing results: {list(kwargs.keys())}")

    def add_fingerprint_results(self, **kwargs) -> None:
        """Add fingerprint generation results to results."""
        self.results["fingerprint_results"].update(kwargs)
        logger.debug(f"Added fingerprint results: {list(kwargs.keys())}")

    def add_training_results(self, **kwargs) -> None:
        """Add model training results to results."""
        self.results["training_results"].update(kwargs)
        logger.debug(f"Added training results: {list(kwargs.keys())}")

    def add_evaluation_results(self, **kwargs) -> None:
        """Add model evaluation results to results."""
        self.results["evaluation_results"].update(kwargs)
        logger.debug(f"Added evaluation results: {list(kwargs.keys())}")

    def add_timing_info(self, stage: str, duration: float) -> None:
        """Add timing information for a pipeline stage."""
        self.results["timing_info"][stage] = duration
        logger.debug(f"Added timing for {stage}: {duration:.2f}s")

    def register_plot(self, plot_name: str, plot_path: Path, category: str) -> None:
        """Register a generated plot in the results."""
        if category not in self.results["plots_generated"]:
            self.results["plots_generated"][category] = {}

        self.results["plots_generated"][category][plot_name] = str(
            plot_path.relative_to(self.base_dir)
        )
        logger.debug(f"Registered plot: {plot_name} in {category}")

    def get_plot_path(self, category: str, plot_name: str) -> Path:
        """Get the standardized path for a plot."""
        plot_dir = self.dirs["plots"] / category
        file_format = self.config["visualization"]["plot_style"]["save_format"]
        return plot_dir / f"{plot_name}.{file_format}"

    def save_artifact(self, artifact: Any, name: str, category: str = "models") -> Path:
        """Save a pipeline artifact (model, data, etc.)."""
        artifact_dir = self.dirs[category]

        if name.endswith(".pkl"):
            filepath = artifact_dir / name
            with open(filepath, "wb") as f:
                pickle.dump(artifact, f)
        elif name.endswith(".csv"):
            filepath = artifact_dir / name
            if isinstance(artifact, pd.DataFrame):
                artifact.to_csv(filepath, index=False)
            else:
                raise ValueError("CSV format requires pandas DataFrame")
        elif name.endswith(".json"):
            filepath = artifact_dir / name
            with open(filepath, "w") as f:
                json.dump(artifact, f, indent=2, default=str)
        elif name.endswith(".npz"):
            filepath = artifact_dir / name
            if hasattr(artifact, "save_npz"):
                artifact.save_npz(filepath)
            else:
                np.savez_compressed(filepath, **artifact)
        else:
            # Default to pickle
            filepath = artifact_dir / f"{name}.pkl"
            with open(filepath, "wb") as f:
                pickle.dump(artifact, f)

        logger.info(f"Saved artifact: {filepath}")
        return filepath

    def calculate_summary_metrics(self) -> Dict:
        """Calculate and return summary metrics from all results."""
        summary = {
            "pipeline_completion_time": (datetime.now() - self._start_time).total_seconds(),
            "total_plots_generated": sum(
                len(plots) for plots in self.results["plots_generated"].values()
            ),
        }

        # Add data summary
        if self.results["data_info"]:
            summary.update(
                {
                    "total_molecules": self.results["data_info"].get("total_molecules", 0),
                    "endogenous_molecules": self.results["data_info"].get("endogenous_count", 0),
                    "xenobiotic_molecules": self.results["data_info"].get("xenobiotic_count", 0),
                }
            )

        # Add model performance summary
        if "roc_auc" in self.results["evaluation_results"]:
            summary.update(
                {
                    "model_roc_auc": self.results["evaluation_results"]["roc_auc"],
                    "model_pr_auc": self.results["evaluation_results"].get("pr_auc", 0),
                    "model_accuracy": self.results["evaluation_results"].get("accuracy", 0),
                }
            )

        return summary

    def save_results(self, filename: Optional[str] = None) -> Path:
        """Save all collected results to a file."""
        if filename is None:
            filename = self.config["reporting"].get("results_file", "pipeline_results.json")

        # Add summary metrics
        self.results["summary"] = self.calculate_summary_metrics()

        # Update metadata
        self.results["metadata"]["completed_at"] = datetime.now().isoformat()
        self.results["metadata"]["total_runtime"] = self.results["summary"][
            "pipeline_completion_time"
        ]

        # Save to JSON
        results_path = self.dirs["reports"] / filename
        with open(results_path, "w", encoding="utf-8") as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False, default=str)

        logger.info(f"Saved complete results to {results_path}")

        # Also save as YAML for readability
        yaml_path = results_path.with_suffix(".yaml")
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(self.results, f, indent=2, default_flow_style=False)

        # Save summary as CSV
        if self.results["evaluation_results"]:
            self._save_summary_csv()

        return results_path

    def _save_summary_csv(self) -> None:
        """Save a summary CSV with key metrics."""
        summary_data = []

        # Collect key metrics
        eval_results = self.results["evaluation_results"]
        if "classification_report" in eval_results:
            report = eval_results["classification_report"]

            for class_name, metrics in report.items():
                if isinstance(metrics, dict) and "precision" in metrics:
                    summary_data.append(
                        {
                            "metric_type": "per_class",
                            "class": class_name,
                            "precision": metrics["precision"],
                            "recall": metrics["recall"],
                            "f1_score": metrics["f1-score"],
                            "support": metrics["support"],
                        }
                    )

        # Add overall metrics
        overall_metrics = {
            "roc_auc": eval_results.get("roc_auc"),
            "pr_auc": eval_results.get("pr_auc"),
            "accuracy": eval_results.get("accuracy"),
            "balanced_accuracy": eval_results.get("balanced_accuracy"),  # added P4 extension
            "mcc": eval_results.get("mcc"),  # added P4 extension
        }

        for metric_name, value in overall_metrics.items():
            if value is not None:
                summary_data.append(
                    {"metric_type": "overall", "metric_name": metric_name, "value": value}
                )

        if summary_data:
            df = pd.DataFrame(summary_data)
            csv_path = self.dirs["reports"] / "metrics_summary.csv"
            df.to_csv(csv_path, index=False)
            logger.info(f"Saved metrics summary to {csv_path}")

    def create_documentation_plots(self) -> None:
        """Create specific plots needed for documentation."""
        from step04_comprehensive_visualizer import ComprehensiveVisualizer

        # Initialize visualizer with results
        visualizer = ComprehensiveVisualizer(self.config, self)

        # Generate documentation-specific plots
        doc_plots = self.config["documentation"]["publication_figures"]

        for figure_name, plot_spec in doc_plots.items():
            if "/" in plot_spec:
                category, plot_name = plot_spec.split("/")
                plot_path = self.get_plot_path("documentation", figure_name)

                # This would call specific plotting methods
                logger.info(f"Generating documentation plot: {figure_name}")
                # Implementation depends on specific plot types

    def cleanup_old_results(self, keep_latest: int = 5) -> None:
        """Clean up old result files, keeping only the latest ones."""
        if not self.config["execution"]["checkpoints"]["cleanup_old"]:
            return

        results_files = list(self.dirs["reports"].glob("pipeline_results*.json"))
        results_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)

        for old_file in results_files[keep_latest:]:
            old_file.unlink()
            logger.info(f"Cleaned up old results file: {old_file}")

    def export_results(self, formats: Optional[List[str]] = None) -> List[Path]:
        """Export results in multiple formats."""
        if formats is None:
            export_config = self.config["reporting"]["export"]
            # Remove Excel export to avoid openpyxl dependency
            formats = [fmt for fmt, enabled in export_config.items() if enabled and fmt != "excel"]

        exported_files = []

        for fmt in formats:
            if fmt == "json":
                exported_files.append(self.save_results())  # Already saved as JSON
            # Add other formats as needed

        return exported_files

    # Excel export removed to avoid openpyxl dependency
