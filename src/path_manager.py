"""
Path management for both local and SLURM execution environments.

This module provides centralized path management to handle the distinction between
local development paths and cluster-specific paths, ensuring consistent file
access across different execution contexts.
"""

import logging
import os
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class PathManager:
    """
    Central path management for both local and SLURM execution environments.

    Handles the distinction between local development paths and cluster-specific
    paths, ensuring consistent file access across different execution contexts.
    """

    def __init__(self, base_output_dir: Optional[Path] = None):
        self.is_slurm = self._detect_slurm_environment()
        self.user = os.environ.get("USER", "default")

        if base_output_dir:
            self.base_output_dir = Path(base_output_dir)
        else:
            self.base_output_dir = self._get_default_output_dir()

        logger.info(
            f"PathManager initialized - SLURM: {self.is_slurm}, Base: {self.base_output_dir}"
        )

    def _detect_slurm_environment(self) -> bool:
        """Detect if running in SLURM environment."""
        return any(
            [
                "SLURM_JOB_ID" in os.environ,
                "SLURM_ARRAY_TASK_ID" in os.environ,
                "SLURM_TMPDIR" in os.environ,
                os.path.exists("/work"),
            ]
        )

    def _get_default_output_dir(self) -> Path:
        """Get the default output directory based on environment."""
        if self.is_slurm:
            return Path(f"/work/{self.user}/endo-xeno-pipeline/results")
        else:
            return Path("results")

    def get_processed_dir(self) -> Path:
        """Get the processed data directory."""
        return self.base_output_dir / "processed"

    def get_fingerprints_dir(self) -> Path:
        """Get the fingerprints directory."""
        return self.base_output_dir / "fingerprints"

    def get_models_dir(self) -> Path:
        """Get the models directory."""
        return self.base_output_dir / "models"

    def get_plots_dir(self) -> Path:
        """Get the plots directory."""
        return self.base_output_dir / "plots"

    def get_reports_dir(self) -> Path:
        """Get the reports directory."""
        return self.base_output_dir / "reports"

    def get_logs_dir(self) -> Path:
        """Get the logs directory."""
        if self.is_slurm:
            return Path(f"/work/{self.user}/endo-xeno-pipeline/logs")
        else:
            return Path("logs")

    def get_temp_dir(self, subdir: str = "") -> Path:
        """Get temporary directory for intermediate processing."""
        if self.is_slurm:
            temp_base = Path(
                os.environ.get("SLURM_TMPDIR", f"/work/{self.user}/endo-xeno-pipeline/tmp")
            )
        else:
            temp_base = Path("tmp")

        if subdir:
            return temp_base / subdir
        return temp_base

    def get_input_data_dir(self) -> Path:
        """Get the input data directory."""
        if self.is_slurm:
            return Path(f"/home/{self.user}/endo-xeno-smiles-ml/data/raw")
        else:
            return Path("data/raw")

    def ensure_directories(self):
        """Create all necessary directories."""
        directories = [
            self.get_processed_dir(),
            self.get_fingerprints_dir(),
            self.get_models_dir(),
            self.get_plots_dir(),
            self.get_reports_dir(),
            self.get_logs_dir(),
        ]

        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
            logger.debug(f"Ensured directory exists: {directory}")

    def get_file_path(self, category: str, filename: str) -> Path:
        """
        Get full file path for a given category and filename.

        Args:
            category: Category of file ('processed', 'fingerprints', 'models', etc.)
            filename: Name of the file

        Returns:
            Full path to the file
        """
        category_map = {
            "processed": self.get_processed_dir(),
            "fingerprints": self.get_fingerprints_dir(),
            "models": self.get_models_dir(),
            "plots": self.get_plots_dir(),
            "reports": self.get_reports_dir(),
            "logs": self.get_logs_dir(),
            "temp": self.get_temp_dir(),
        }

        if category not in category_map:
            raise ValueError(
                f"Unknown category: {category}. Available: {list(category_map.keys())}"
            )

        return category_map[category] / filename

    def get_standard_files(self) -> dict:
        """
        Get standard file paths used throughout the pipeline.

        Returns:
            Dictionary with standard file paths for each pipeline step
        """
        return {
            # Step 1 outputs
            "processed_molecules": self.get_file_path(
                "processed", "molecules_with_descriptors.csv"
            ),
            # Step 2 outputs
            "morgan_fingerprints": self.get_file_path("fingerprints", "morgan_fingerprints.npz"),
            "fingerprint_metadata": self.get_file_path("fingerprints", "fingerprint_metadata.csv"),
            # Step 3 outputs
            "trained_model": self.get_file_path("models", "random_forest_model.pkl"),
            "evaluation_results": self.get_file_path("models", "evaluation_results.json"),
            "model_summary": self.get_file_path("models", "model_summary.yaml"),
            # Input files
            "endo_smiles": self.get_input_data_dir() / "endo-smiles_v2.smi",
            "xeno_smiles": self.get_input_data_dir() / "xeno-smiles_v2.smi",
        }

    def validate_input_files(self) -> dict:
        """
        Validate that required input files exist.

        Returns:
            Dictionary with validation results
        """
        files = self.get_standard_files()
        validation = {}

        input_files = ["endo_smiles", "xeno_smiles"]
        for file_key in input_files:
            file_path = files[file_key]
            validation[file_key] = {
                "path": str(file_path),
                "exists": file_path.exists(),
                "size": file_path.stat().st_size if file_path.exists() else 0,
            }

        return validation

    def validate_pipeline_dependencies(self, step: int) -> dict:
        """
        Validate that required files exist for a given pipeline step.

        Args:
            step: Pipeline step number (1-6)

        Returns:
            Dictionary with validation results
        """
        files = self.get_standard_files()
        validation = {"step": step, "dependencies": {}}

        if step == 1:
            # Step 1 needs input SMILES files
            required_files = ["endo_smiles", "xeno_smiles"]
        elif step == 2:
            # Step 2 needs processed molecules from step 1
            required_files = ["processed_molecules"]
        elif step == 3:
            # Step 3 needs fingerprints from step 2
            required_files = ["morgan_fingerprints", "fingerprint_metadata"]
        elif step == 4:
            # Step 4 needs model from step 3
            required_files = ["trained_model", "evaluation_results"]
        elif step == 5:
            # Step 5 needs model from step 3
            required_files = ["trained_model"]
        elif step == 6:
            # Step 6 needs results from steps 2 and 3
            required_files = ["fingerprint_metadata", "evaluation_results"]
        else:
            raise ValueError(f"Invalid step number: {step}. Must be 1-6.")

        for file_key in required_files:
            file_path = files[file_key]
            validation["dependencies"][file_key] = {
                "path": str(file_path),
                "exists": file_path.exists(),
                "size": file_path.stat().st_size if file_path.exists() else 0,
            }

        # Check if all dependencies are satisfied
        validation["all_satisfied"] = all(
            dep["exists"] and dep["size"] > 0 for dep in validation["dependencies"].values()
        )

        return validation
