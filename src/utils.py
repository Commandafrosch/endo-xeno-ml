"""
Utility funcs for the classification pipeline.
Checkpoint managment, scaffold splitting, etc.
"""

import json
import logging
import pickle
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Tuple, Union

import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

logger = logging.getLogger(__name__)


def standardize_smiles(smiles: str) -> Optional[str]:
    """Standardize SMILES with salt removal and neutralisation. Returns None if invalid."""
    if not smiles or not isinstance(smiles, str):
        return None

    try:
        # Handle multi-component molecules (e.g., salts)
        if "." in smiles:
            # Take the largest component
            components = smiles.split(".")
            smiles = max(components, key=len)

        # Parse and validate molecule
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        # Salt removal and neutralization as documented in main.pdf
        try:
            from rdkit.Chem.MolStandardize import rdMolStandardize

            # Neutralize charged groups
            uncharger = rdMolStandardize.Uncharger()
            mol = uncharger.uncharge(mol)

            # Tautomer canonicalization (SOTA improvement)
            # Ensures different tautomers map to the same canonical SMILES
            try:
                enumerator = rdMolStandardize.TautomerEnumerator()
                mol = enumerator.Canonicalize(mol)
            except Exception as e:
                logger.debug(f"Tautomer canonicalization failed for '{smiles}': {e}")

        except ImportError:
            # Fallback if MolStandardize is not available
            logger.warning("MolStandardize not available, skipping charge neutralization")
        except Exception as e:
            logger.debug(f"Charge neutralization failed for '{smiles}': {e}")

        # Return canonical SMILES
        return Chem.MolToSmiles(mol, canonical=True)

    except Exception as e:
        logger.debug(f"Could not standardize SMILES '{smiles}': {e}")
        return None


def categorize_smiles_error(smiles: str) -> str:
    """Categorize smiles error type (valences, rings, sytax, or valid)."""
    if not smiles or not isinstance(smiles, str):
        return "syntax"

    try:
        # Check for basic syntax issues
        if smiles.count("(") != smiles.count(")"):
            return "syntax"

        if smiles.count("[") != smiles.count("]"):
            return "syntax"

        # Try to parse the molecule
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            # Check for ring closure issues
            ring_numbers = set()
            i = 0
            while i < len(smiles):
                if smiles[i].isdigit():
                    # Extract full ring number (could be multi-digit)
                    ring_num = ""
                    while i < len(smiles) and smiles[i].isdigit():
                        ring_num += smiles[i]
                        i += 1

                    if ring_num in ring_numbers:
                        ring_numbers.remove(ring_num)
                    else:
                        ring_numbers.add(ring_num)
                else:
                    i += 1

            if ring_numbers:  # Unclosed rings
                return "rings"
            else:
                # Default to valence errors for other parsing failures
                return "valences"

        return "valid"

    except Exception:
        return "syntax"


class CheckpointManager:
    """Manages checkpointing for pipeline resumability."""

    def __init__(self, checkpoint_dir: Union[str, Path]):
        """Init checkpoint manager with directory path."""
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_file = self.checkpoint_dir / "checkpoint_metadata.json"
        self._load_metadata()

    def _load_metadata(self) -> None:
        """Load metadata or create defaults."""
        try:
            if self.metadata_file.exists():
                with open(self.metadata_file, "r", encoding="utf-8") as f:
                    self.metadata = json.load(f)

                # Ensure required keys exist for backward compatibility
                if "last_checkpoint" not in self.metadata:
                    self.metadata["last_checkpoint"] = None
                if "checkpoints" not in self.metadata:
                    self.metadata["checkpoints"] = {}
                if "pipeline_version" not in self.metadata:
                    self.metadata["pipeline_version"] = "1.0.0"
            else:
                self._create_default_metadata()
        except (json.JSONDecodeError, KeyError) as e:
            logger.warning(f"Error loading metadata file: {e}. Creating new metadata.")
            self._create_default_metadata()

    def _create_default_metadata(self) -> None:
        """Create defualt metadata."""
        self.metadata = {
            "last_checkpoint": None,
            "checkpoints": {},
            "pipeline_version": "1.0.0",
            "created_at": datetime.now().isoformat(),
        }

    def _save_metadata(self) -> None:
        """Save metadata to json."""
        try:
            self.metadata["updated_at"] = datetime.now().isoformat()
            with open(self.metadata_file, "w", encoding="utf-8") as f:
                json.dump(self.metadata, f, indent=2, ensure_ascii=False)
        except IOError as e:
            logger.error(f"Failed to save metadata: {e}")
            raise

    def create_checkpoint(self, stage: str, data: Any) -> Path:
        """Create checkpoint for pipeline stage. Returns path to file."""
        if not stage or not isinstance(stage, str):
            raise ValueError("Stage name must be a non-empty string")

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        checkpoint_file = self.checkpoint_dir / f"checkpoint_{stage}_{timestamp}.pkl"

        try:
            with open(checkpoint_file, "wb") as f:
                pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)

            self.metadata["last_checkpoint"] = {
                "stage": stage,
                "timestamp": timestamp,
                "file": str(checkpoint_file),
            }
            self.metadata["checkpoints"][stage] = str(checkpoint_file)
            self._save_metadata()

            logger.info(f"Created checkpoint for stage '{stage}' at {timestamp}")
            return checkpoint_file

        except (IOError, pickle.PickleError) as e:
            logger.error(f"Failed to create checkpoint for stage '{stage}': {e}")
            # Clean up partial file if it exists
            if checkpoint_file.exists():
                checkpoint_file.unlink()
            raise

    def load_checkpoint(self, stage: Optional[str] = None) -> Optional[Any]:
        """Load checkpoint data. Returns None if not found."""
        if stage is None:
            if not self.metadata.get("last_checkpoint"):
                logger.info("No last checkpoint available.")
                return None
            stage = self.metadata["last_checkpoint"]["stage"]

        checkpoint_file = self.metadata["checkpoints"].get(stage)

        if not checkpoint_file:
            logger.warning(f"No checkpoint found for stage '{stage}'.")
            return None

        checkpoint_path = Path(checkpoint_file)
        if not checkpoint_path.exists():
            logger.warning(f"Checkpoint file for stage '{stage}' does not exist: {checkpoint_file}")
            return None

        try:
            with open(checkpoint_path, "rb") as f:
                data = pickle.load(f)

            logger.info(f"Loaded checkpoint for stage '{stage}' from {checkpoint_file}")
            return data

        except (IOError, pickle.PickleError) as e:
            logger.error(f"Failed to load checkpoint for stage '{stage}': {e}")
            raise

    def clear_checkpoints(self) -> None:
        """Remove all checkpoints and reset."""
        removed_count = 0
        failed_count = 0

        for stage, file_path in self.metadata["checkpoints"].items():
            try:
                checkpoint_path = Path(file_path)
                if checkpoint_path.exists():
                    checkpoint_path.unlink()
                    removed_count += 1
                    logger.info(f"Removed checkpoint file for stage '{stage}': {file_path}")
                else:
                    logger.warning(f"Checkpoint file for stage '{stage}' not found: {file_path}")
            except OSError as e:
                failed_count += 1
                logger.error(f"Failed to remove checkpoint file for stage '{stage}': {e}")

        self._create_default_metadata()
        self._save_metadata()

        logger.info(f"Checkpoint cleanup complete: {removed_count} removed, {failed_count} failed")

    def list_checkpoints(self) -> dict:
        """List all availabe checkpoints."""
        checkpoints_info = {}
        for stage, file_path in self.metadata["checkpoints"].items():
            checkpoint_path = Path(file_path)
            checkpoints_info[stage] = {
                "file": file_path,
                "exists": checkpoint_path.exists(),
                "size": checkpoint_path.stat().st_size if checkpoint_path.exists() else 0,
                "modified": (
                    datetime.fromtimestamp(checkpoint_path.stat().st_mtime).isoformat()
                    if checkpoint_path.exists()
                    else None
                ),
            }
        return checkpoints_info


def generate_scaffold(smiles: str, include_chirality: bool = False) -> Optional[str]:
    """Generate Murcko scaffold from SMILES. Returns None on failure."""
    if not smiles or not isinstance(smiles, str):
        return None

    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=include_chirality)
    except Exception as e:
        logger.debug(f"Failed to generate scaffold for SMILES '{smiles}': {e}")

    return None


def scaffold_split(
    df: pd.DataFrame, smiles_col: str = "smiles", test_size: float = 0.2, random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split by Murcko scaffolds to prevent data leakage. Returns (train_df, test_df)."""
    if not isinstance(df, pd.DataFrame):
        raise ValueError("Input must be a pandas DataFrame")

    if smiles_col not in df.columns:
        raise KeyError(f"Column '{smiles_col}' not found in DataFrame")

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")

    if df.empty:
        logger.warning("Empty DataFrame provided for scaffold split")
        return df.copy(), df.copy()

    logger.info(f"Performing scaffold split with test_size={test_size}...")

    # Group molecules by scaffold
    scaffolds = defaultdict(list)
    invalid_smiles_count = 0

    for i, smiles in enumerate(df[smiles_col]):
        scaffold = generate_scaffold(smiles)
        if scaffold:
            scaffolds[scaffold].append(i)
        else:
            invalid_smiles_count += 1
            # Put invalid SMILES in a separate group
            scaffolds[f"invalid_{i}"].append(i)

    if invalid_smiles_count > 0:
        logger.warning(f"Found {invalid_smiles_count} invalid SMILES strings")

    # Sort scaffold groups by size (largest first) for balanced splitting
    scaffold_sets = sorted(scaffolds.values(), key=len, reverse=True)

    train_indices, test_indices = [], []
    target_train_size = len(df) * (1 - test_size)

    # Assign scaffolds to splits
    for group in scaffold_sets:
        if len(train_indices) + len(group) <= target_train_size:
            train_indices.extend(group)
        else:
            test_indices.extend(group)

    # Handle edge case where all large scaffolds go to test set
    if not train_indices and test_indices:
        # Move the largest scaffold group to training set
        largest_group = max(scaffold_sets, key=len)
        train_indices = largest_group
        test_indices = [i for i in test_indices if i not in largest_group]

    train_df = df.iloc[train_indices].copy()
    test_df = df.iloc[test_indices].copy()

    actual_test_ratio = len(test_indices) / len(df)
    logger.info(
        f"Scaffold split complete: {len(train_indices)} train, {len(test_indices)} test "
        f"(actual test ratio: {actual_test_ratio:.3f}, unique scaffolds: {len(scaffolds)})"
    )

    return train_df, test_df


def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None) -> None:
    """Setup logging config. Defaults to INFO level."""
    numeric_level = getattr(logging, log_level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f"Invalid log level: {log_level}")

    # Create formatter
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Set up console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.setLevel(numeric_level)

    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)
    root_logger.addHandler(console_handler)

    # Add file handler if specified
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        file_handler.setLevel(numeric_level)
        root_logger.addHandler(file_handler)

    logger.info(f"Logging configured at {log_level} level")
