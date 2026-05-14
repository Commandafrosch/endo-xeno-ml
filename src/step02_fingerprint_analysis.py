"""
Morgan fingerprint generation for the endo/xeno classifcation.
Generates 2048-bit Morgan FPs with radius=2.
"""

import argparse
import logging
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import yaml
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, rdFingerprintGenerator
from scipy import sparse
from tqdm import tqdm

from array_job_coordinator import ArrayJobCoordinator
from path_manager import PathManager
from utils import CheckpointManager
from visualize import plot_class_distribution, plot_descriptor_distributions, setup_plotting_style

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

tqdm.pandas()


class FingerprintErrorTracker:
    """Track FP generation errors by category."""

    def __init__(self):
        self.error_counts = defaultdict(int)
        self.error_examples = defaultdict(list)

    def categorize_error(self, smiles: str, error: Exception) -> str:
        """Categorize smiles error (valence, rings, syntax, other)."""
        error_str = str(error).lower()

        if "valence" in error_str or "valency" in error_str:
            category = "valence"
        elif "ring" in error_str or "unclosed" in error_str:
            category = "rings"
        elif "syntax" in error_str or "parse" in error_str:
            category = "syntax"
        else:
            category = "other"

        self.error_counts[category] += 1
        if len(self.error_examples[category]) < 5:  # Keep examples for debugging
            self.error_examples[category].append(smiles)

        return category

    def get_summary(self) -> dict:
        """Get error summary stats."""
        total_errors = sum(self.error_counts.values())
        if total_errors == 0:
            return {"total": 0, "categories": {}}

        summary = {"total": total_errors, "categories": {}}

        for category, count in self.error_counts.items():
            percentage = (count / total_errors) * 100
            summary["categories"][category] = {
                "count": count,
                "percentage": percentage,
                "examples": self.error_examples[category][:3],  # First 3 examples
            }

        return summary


def load_config(config_path: Path) -> dict:
    """Load and validate yaml config."""
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    logger.info(f"Loading configuration from {config_path}")

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # Validate required sections
    required_sections = ["fingerprints"]
    for section in required_sections:
        if section not in config:
            raise ValueError(f"Required configuration section '{section}' not found")

    # Set defaults for missing optional configurations
    if "execution" not in config:
        config["execution"] = {}
    if "parallel" not in config["execution"]:
        config["execution"]["parallel"] = {}
    if "memory" not in config["execution"]:
        config["execution"]["memory"] = {}

    # Ensure use_features is present in config (P5)
    if "use_features" not in config["fingerprints"]["morgan"]:
        config["fingerprints"]["morgan"]["use_features"] = False

    return config


def optimize_processing_parameters(config: dict, dataset_size: int) -> tuple:
    """Dynamicaly optimize processing params based on dataset size and memory."""
    # Get memory information
    memory_gb = psutil.virtual_memory().available / (1024**3)
    cpu_count = os.cpu_count()

    # Default values
    max_workers = (
        config.get("execution", {})
        .get("parallel", {})
        .get("max_workers_fingerprints", min(cpu_count, 8))
    )
    chunk_size = config.get("execution", {}).get("memory", {}).get("chunk_size", 1000)

    # Memory limit check
    memory_limit_gb = (
        config.get("execution", {}).get("memory", {}).get("memory_limit_gb", memory_gb * 0.8)
    )

    # Adjust for large datasets
    if dataset_size > 100000:
        logger.info(
            f"Large dataset detected ({dataset_size:,} molecules), optimizing parameters..."
        )

        # Reduce chunk size for very large datasets
        if dataset_size > 500000:
            chunk_size = max(chunk_size // 4, 100)
        elif dataset_size > 200000:
            chunk_size = max(chunk_size // 2, 200)

        # Adjust workers based on available memory
        if memory_gb < 8:
            max_workers = min(max_workers, 4)
            logger.warning(f"Limited memory ({memory_gb:.1f}GB), reducing workers to {max_workers}")

    # Low memory mode adjustments
    if config.get("execution", {}).get("memory", {}).get("low_memory_mode", False):
        chunk_size = min(chunk_size, 500)
        max_workers = min(max_workers, 4)
        logger.info("Low memory mode enabled: reduced chunk_size and max_workers")

    logger.info(f"Optimized parameters: max_workers={max_workers}, chunk_size={chunk_size}")
    return max_workers, chunk_size


def generate_fingerprint(
    smiles: str,
    radius: int,
    nbits: int,
    use_chirality: bool,
    error_tracker: FingerprintErrorTracker = None,
    use_features: bool = False,
) -> np.ndarray | None:
    """Generate morgan FP for a smiles. Returns None on failure."""
    if not smiles or not isinstance(smiles, str):
        return None

    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            if error_tracker:
                error_tracker.categorize_error(smiles, ValueError("Invalid SMILES: parsing failed"))
            return None

        # Use the modern MorganGenerator API (no deprecation warnings)
        # For feature-based fingerprints, use atomInvariantsGenerator
        if use_features:
            feature_inv_gen = rdFingerprintGenerator.GetMorganFeatureAtomInvGen()
            generator = rdFingerprintGenerator.GetMorganGenerator(
                radius=radius,
                fpSize=nbits,
                includeChirality=use_chirality,
                atomInvariantsGenerator=feature_inv_gen,
            )
        else:
            generator = rdFingerprintGenerator.GetMorganGenerator(
                radius=radius,
                fpSize=nbits,
                includeChirality=use_chirality,
            )

        fp = generator.GetFingerprint(mol)
        arr = np.zeros((nbits,), dtype=np.int8)
        DataStructs.ConvertToNumpyArray(fp, arr)
        return arr

    except ValueError as ve:
        if error_tracker:
            error_tracker.categorize_error(smiles, ve)
        logger.debug(f"Invalid SMILES '{smiles}': {ve}")
    except Exception as e:
        if error_tracker:
            error_tracker.categorize_error(smiles, e)
        logger.debug(f"Unexpected error for SMILES '{smiles}': {e}")

    return None


def generate_fingerprints_parallel(
    smiles_list: list,
    radius: int,
    nbits: int,
    use_chirality: bool,
    max_workers: int = None,
    chunk_size: int = 1000,
    show_progress: bool = True,
    use_features: bool = False,
) -> tuple:
    """Generate FPs in paralel using threadpool. Returns (fps, error_tracker)."""
    if max_workers is None:
        max_workers = min(os.cpu_count(), 8)

    total_molecules = len(smiles_list)
    logger.info(f"Starting fingerprint generation:")
    logger.info(f"  Molecules: {total_molecules:,}")
    logger.info(f"  Threads: {max_workers}")
    logger.info(f"  Chunk size: {chunk_size}")
    logger.info(f"  Parameters: radius={radius}, nbits={nbits}, chirality={use_chirality}")

    fingerprints = [None] * total_molecules
    error_tracker = FingerprintErrorTracker()

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit tasks in chunks to manage memory
        chunk_iterator = range(0, total_molecules, chunk_size)
        if show_progress:
            chunk_iterator = tqdm(chunk_iterator, desc="Processing chunks")

        for start_idx in chunk_iterator:
            end_idx = min(start_idx + chunk_size, total_molecules)
            chunk = smiles_list[start_idx:end_idx]

            # Submit chunk to thread pool
            future_to_idx = {
                executor.submit(
                    generate_fingerprint,
                    smiles,
                    radius,
                    nbits,
                    use_chirality,
                    error_tracker,
                    use_features=use_features,
                ): start_idx
                + i
                for i, smiles in enumerate(chunk)
            }

            # Collect results
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    fingerprints[idx] = future.result()
                except Exception as e:
                    logger.error(f"Error processing SMILES at index {idx}: {e}")
                    fingerprints[idx] = None
                    error_tracker.categorize_error(f"index_{idx}", e)

    return fingerprints, error_tracker


def log_processing_statistics(
    total_molecules: int, fingerprints: list, error_tracker: FingerprintErrorTracker
):
    """Log proccessing statistics."""
    valid_count = sum(1 for fp in fingerprints if fp is not None)
    invalid_count = total_molecules - valid_count
    success_rate = (valid_count / total_molecules) * 100

    logger.info("=== Fingerprint Generation Results (main.pdf format) ===")
    logger.info(f"Input molecules: {total_molecules:,}")
    logger.info(f"Valid fingerprints: {valid_count:,} ({success_rate:.1f}% success rate)")
    logger.info(f"Failed fingerprints: {invalid_count:,}")

    # Error analysis in main.pdf format
    if invalid_count > 0:
        error_summary = error_tracker.get_summary()
        logger.info(f"Error analysis (n={error_summary['total']}):")
        for category, data in error_summary["categories"].items():
            percentage = data["percentage"]
            count = data["count"]
            logger.info(f"  {category.capitalize()} errors: {count} ({percentage:.0f}%)")

            # Log examples for debugging
            if data["examples"]:
                logger.debug(f"    Examples: {', '.join(data['examples'])}")


def create_sparse_matrix_optimized(fingerprints: list, exclude_invalid: bool = False) -> tuple:
    """Create sparse matrix from FPs. Returns (matrix, valid_indices)."""
    logger.info("Creating sparse fingerprint matrix...")

    if exclude_invalid:
        # Filter out None values and track indices
        valid_data = []
        valid_indices = []

        for i, fp in enumerate(fingerprints):
            if fp is not None:
                valid_data.append(fp)
                valid_indices.append(i)

        if not valid_data:
            raise ValueError("No valid fingerprints found after filtering")

        logger.info(
            f"Using {len(valid_data):,} valid fingerprints (excluded {len(fingerprints) - len(valid_data):,} invalid)"
        )
        X = sparse.csr_matrix(np.vstack(valid_data), dtype=np.int8)

    else:
        # Replace None with zero vectors
        fingerprints_clean = []
        nbits = None

        for fp in fingerprints:
            if fp is not None:
                fingerprints_clean.append(fp)
                if nbits is None:
                    nbits = len(fp)
            else:
                if nbits is None:
                    # Find first valid fingerprint to get nbits
                    for fp_temp in fingerprints:
                        if fp_temp is not None:
                            nbits = len(fp_temp)
                            break
                    if nbits is None:
                        raise ValueError("No valid fingerprints found to determine nbits")

                fingerprints_clean.append(np.zeros(nbits, dtype=np.int8))

        valid_indices = list(range(len(fingerprints)))
        X = sparse.csr_matrix(np.vstack(fingerprints_clean), dtype=np.int8)

    # Calculate sparsity statistics
    sparsity = 1.0 - (X.nnz / (X.shape[0] * X.shape[1]))
    avg_bits_per_molecule = X.sum(axis=1).mean()

    logger.info(f"Sparse matrix created:")
    logger.info(f"  Shape: {X.shape}")
    logger.info(f"  Sparsity: {sparsity:.1%}")
    logger.info(f"  Average bits per molecule: {avg_bits_per_molecule:.1f}")
    logger.info(f"  Memory usage: {X.data.nbytes / (1024**2):.1f} MB")

    return X, valid_indices


def main(
    input_file: Path,
    output_dir: Path,
    config_path: Path,
    force: bool,
    max_workers: int = None,
    chunk_suffix: str = "",
    use_array_coordination: bool = False,
):
    """Main fingerprint pipeline. Generate morgan FPs from preprocessed data."""
    try:
        # Initialize path manager for environment detection
        path_manager = PathManager(output_dir)

        # Initialize array job coordinator if requested
        array_coordinator = None
        if use_array_coordination and path_manager.is_slurm:
            array_coordinator = ArrayJobCoordinator(
                work_dir=path_manager.base_output_dir.parent, job_name="fingerprints"
            )
            logger.info(f"Array job coordination enabled: {array_coordinator.get_status_info()}")

        # Load and validate configuration
        config = load_config(config_path)
        fp_config = config["fingerprints"]["morgan"]
        # Ensure manageable defaults in quick-mode
        if "development" in config and isinstance(config["development"], dict):
            if config["development"].get("test_subset_size"):
                fp_config["nbits"] = min(int(fp_config.get("nbits", 2048)), 2048)

        # Set up checkpoint management
        checkpoint_dir = output_dir / "checkpoints"
        checkpoint_manager = CheckpointManager(checkpoint_dir)

        if force:
            logger.info("Force flag is set. Clearing all previous checkpoints.")
            checkpoint_manager.clear_checkpoints()

        # --- Stage 1: Load Processed Data ---
        logger.info("=== Stage 1: Loading preprocessed data ===")

        if not input_file.exists():
            raise FileNotFoundError(f"Input file not found: {input_file}")

        # Handle array job data chunking
        if array_coordinator:
            logger.info("Creating data chunk for array job processing...")
            chunk_file, chunk_size = array_coordinator.create_data_chunks(input_file, "smiles")
            logger.info(f"Processing chunk with {chunk_size} molecules")
            df = pd.read_csv(chunk_file)
        else:
            logger.info(f"Loading processed data from {input_file}")
            df = pd.read_csv(input_file)
            # Optional: reduce to a small subset for quick tests (ONLY if test_subset_size is explicitly set)
            dev_cfg = (
                config.get("development", {}) if isinstance(config.get("development"), dict) else {}
            )
            # Only use test_subset_size for subsetting - chunk_size is for processing batches, not limiting data
            subset_n = dev_cfg.get("test_subset_size")
            if subset_n and isinstance(subset_n, int) and subset_n > 0:
                original_len = len(df)
                if "class" in df.columns:
                    try:
                        classes = df["class"].unique().tolist()
                        per_class = max(1, subset_n // max(1, len(classes)))
                        sampled = []
                        for c in classes:
                            group = df[df["class"] == c]
                            take_n = min(per_class, len(group))
                            if take_n > 0:
                                sampled.append(group.sample(n=take_n, random_state=42))
                        if sampled:
                            df = pd.concat(sampled).sample(
                                n=min(subset_n, sum(len(s) for s in sampled)), random_state=42
                            )
                            logger.info(
                                f"Using stratified subset of {len(df)} molecules (from {original_len}) for quick run"
                            )
                        else:
                            df = df.head(subset_n)
                            logger.info(
                                f"Using subset of {len(df)} molecules (from {original_len}) for quick run"
                            )
                    except Exception:
                        df = df.head(subset_n)
                        logger.info(
                            f"Using subset of {len(df)} molecules (from {original_len}) for quick run"
                        )
                else:
                    df = df.head(subset_n)
                    logger.info(
                        f"Using subset of {len(df)} molecules (from {original_len}) for quick run"
                    )
            else:
                logger.info(f"Using FULL dataset: {len(df):,} molecules")

        # Validate required columns
        # Prefer standardized SMILES if available; fall back to original
        smiles_col = (
            "smiles"
            if "smiles" in df.columns
            else ("original_smiles" if "original_smiles" in df.columns else None)
        )
        if smiles_col is None:
            raise ValueError(
                "Missing required SMILES column: expected 'smiles' or 'original_smiles'"
            )

        logger.info(f"Loaded dataset with {len(df):,} molecules")
        if "class" in df.columns:
            class_distribution = df["class"].value_counts()
            for class_name, count in class_distribution.items():
                logger.info(f"  {class_name}: {count:,} molecules")

        # --- Stage 2: Generate Fingerprints ---
        fp_data = checkpoint_manager.load_checkpoint("fingerprints")

        if fp_data is None:
            logger.info("=== Stage 2: Generating Morgan fingerprints ===")

            # Optimize processing parameters
            smiles_list = df[smiles_col].astype(str).tolist()
            optimized_max_workers, chunk_size = optimize_processing_parameters(
                config, len(smiles_list)
            )

            # Use command line max_workers if provided, otherwise use optimized value
            if max_workers is not None:
                final_max_workers = max_workers
                logger.info(f"Using command line max_workers: {final_max_workers}")
            else:
                final_max_workers = optimized_max_workers
                logger.info(f"Using optimized max_workers: {final_max_workers}")

            # Generate fingerprints with error tracking
            fingerprints, error_tracker = generate_fingerprints_parallel(
                smiles_list,
                fp_config["radius"],
                fp_config["nbits"],
                fp_config["use_chirality"],
                max_workers=final_max_workers,
                chunk_size=chunk_size,
                show_progress=True,
                use_features=fp_config.get("use_features", False),
            )

            # Log detailed statistics
            log_processing_statistics(len(smiles_list), fingerprints, error_tracker)

            # Serial fallback if no valid fingerprints were created
            if sum(1 for fp in fingerprints if fp is not None) == 0:
                logger.warning(
                    "No valid fingerprints from parallel path. Retrying serially on a small subset..."
                )
                try:
                    subset_n = min(200, len(smiles_list))
                    serial_fps = []
                    for i in range(subset_n):
                        smi = str(smiles_list[i])
                        mol = Chem.MolFromSmiles(smi)
                        if mol is None:
                            error_tracker.categorize_error(smi, ValueError("Serial parse failed"))
                            serial_fps.append(None)
                            continue
                        try:
                            fp = AllChem.GetMorganFingerprintAsBitVect(
                                mol,
                                fp_config["radius"],
                                nBits=fp_config["nbits"],
                                useChirality=fp_config["use_chirality"],
                            )
                            arr = np.zeros((fp_config["nbits"],), dtype=np.int8)
                            DataStructs.ConvertToNumpyArray(fp, arr)
                            serial_fps.append(arr)
                        except Exception as e:
                            error_tracker.categorize_error(smi, e)
                            serial_fps.append(None)
                    valid_serial = sum(1 for fp in serial_fps if fp is not None)
                    logger.info(
                        f"Serial retry produced {valid_serial}/{subset_n} valid fingerprints"
                    )
                    if valid_serial > 0:
                        # Replace first subset_n with serial results to allow matrix creation
                        fingerprints[:subset_n] = serial_fps
                    else:
                        logger.error("Serial fallback also produced zero valid fingerprints")
                except Exception as e:
                    logger.error(f"Serial fallback failed: {e}")

            # Create sparse matrix
            exclude_invalid = fp_config.get("exclude_invalid", False)
            X, valid_indices = create_sparse_matrix_optimized(fingerprints, exclude_invalid)

            # Create metadata for valid fingerprints
            if exclude_invalid:
                fp_metadata = df.iloc[valid_indices].copy()
            else:
                fp_metadata = df.copy()

            fp_metadata.reset_index(drop=True, inplace=True)

            # Store comprehensive checkpoint data
            fp_data = {
                "X": X,
                "metadata": fp_metadata,
                "config": fp_config,
                "statistics": {
                    "total_molecules": len(smiles_list),
                    "valid_fingerprints": len(valid_indices),
                    "error_summary": error_tracker.get_summary(),
                    "matrix_shape": X.shape,
                    "sparsity": 1.0 - (X.nnz / (X.shape[0] * X.shape[1])),
                },
            }

            checkpoint_manager.create_checkpoint("fingerprints", fp_data)

        else:
            logger.info("=== Stage 2: Loaded fingerprints from checkpoint ===")

            # Robust checkpoint validation
            required_keys = ["X", "metadata"]
            missing_keys = [key for key in required_keys if key not in fp_data]

            if missing_keys:
                logger.warning(
                    f"Checkpoint missing keys {missing_keys}, regenerating fingerprints..."
                )

                # Regenerate with current logic
                smiles_list = df[smiles_col].astype(str).tolist()
                optimized_max_workers, chunk_size = optimize_processing_parameters(
                    config, len(smiles_list)
                )

                # Use command line max_workers if provided, otherwise use optimized value
                if max_workers is not None:
                    final_max_workers = max_workers
                    logger.info(f"Using command line max_workers: {final_max_workers}")
                else:
                    final_max_workers = optimized_max_workers
                    logger.info(f"Using optimized max_workers: {final_max_workers}")

                fingerprints, error_tracker = generate_fingerprints_parallel(
                    smiles_list,
                    fp_config["radius"],
                    fp_config["nbits"],
                    fp_config["use_chirality"],
                    max_workers=final_max_workers,
                    chunk_size=chunk_size,
                    use_features=fp_config.get("use_features", False),
                )

                log_processing_statistics(len(smiles_list), fingerprints, error_tracker)

                exclude_invalid = fp_config.get("exclude_invalid", False)
                X, valid_indices = create_sparse_matrix_optimized(fingerprints, exclude_invalid)

                if exclude_invalid:
                    fp_metadata = df.iloc[valid_indices].copy()
                else:
                    fp_metadata = df.copy()

                fp_metadata.reset_index(drop=True, inplace=True)

                fp_data = {
                    "X": X,
                    "metadata": fp_metadata,
                    "config": fp_config,
                    "statistics": {
                        "total_molecules": len(smiles_list),
                        "valid_fingerprints": len(valid_indices),
                        "error_summary": error_tracker.get_summary(),
                        "matrix_shape": X.shape,
                        "sparsity": 1.0 - (X.nnz / (X.shape[0] * X.shape[1])),
                    },
                }

                checkpoint_manager.create_checkpoint("fingerprints", fp_data)
            else:
                X = fp_data["X"]
                fp_metadata = fp_data["metadata"]

                # Log checkpoint statistics
                if "statistics" in fp_data:
                    stats = fp_data["statistics"]
                    logger.info(f"Checkpoint statistics:")
                    logger.info(f"  Total molecules: {stats.get('total_molecules', 'N/A'):,}")
                    logger.info(f"  Valid fingerprints: {stats.get('valid_fingerprints', 'N/A'):,}")
                    logger.info(f"  Matrix shape: {stats.get('matrix_shape', 'N/A')}")
                    logger.info(f"  Sparsity: {stats.get('sparsity', 0):.1%}")

        logger.info(f"Final fingerprint matrix shape: {X.shape}")

        # --- Stage 3: Save Fingerprint Data ---
        logger.info("=== Stage 3: Saving fingerprint data ===")

        fingerprint_dir = output_dir / "fingerprints"
        fingerprint_dir.mkdir(parents=True, exist_ok=True)

        # Handle array job result saving and coordination
        if array_coordinator:
            # Save chunk results
            array_coordinator.save_chunk_results(X, fp_metadata, fingerprint_dir)

            # Wait for all chunks and merge if this is the final task
            if array_coordinator.wait_for_all_chunks(fingerprint_dir):
                merge_success = array_coordinator.merge_chunk_results(fingerprint_dir)
                if merge_success:
                    logger.info("Array job merge completed successfully")
                else:
                    logger.error("Array job merge failed")
                    raise RuntimeError("Failed to merge array job results")

            # Early return for array jobs - individual tasks don't need to save final files
            logger.info(f"Array job task {array_coordinator.array_task_id} completed successfully")
            return

        # Regular single-job processing - save final files directly

        # Save sparse matrix and metadata with chunk suffix if provided
        fingerprint_filename = f"morgan_fingerprints{chunk_suffix}.npz"
        metadata_filename = f"fingerprint_metadata{chunk_suffix}.csv"

        sparse.save_npz(fingerprint_dir / fingerprint_filename, X)
        fp_metadata.to_csv(fingerprint_dir / metadata_filename, index=False)

        # Save configuration and statistics for reproducibility
        output_config = {
            "fingerprint_parameters": fp_config,
            "generation_statistics": fp_data.get("statistics", {}),
            "file_info": {
                "input_file": str(input_file),
                "output_directory": str(fingerprint_dir),
                "generation_timestamp": pd.Timestamp.now().isoformat(),
            },
        }

        with open(fingerprint_dir / "generation_info.yaml", "w") as f:
            yaml.dump(output_config, f, default_flow_style=False)

        logger.info(f"Successfully saved fingerprint data to {fingerprint_dir}")
        logger.info(f"Files created:")
        logger.info(f"  - {fingerprint_filename} ({X.data.nbytes / (1024**2):.1f} MB)")
        logger.info(f"  - {metadata_filename} ({len(fp_metadata):,} rows)")
        logger.info(f"  - generation_info.yaml (configuration and statistics)")

        logger.info("Fingerprint analysis pipeline completed successfully.")
        logger.info(f"Ready for model training with {X.shape[0]:,} fingerprints")

    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Endo-Xeno Morgan Fingerprint Analysis Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  python step02_fingerprint_analysis.py

  # With custom paths
  python step02_fingerprint_analysis.py --input-file data/processed.csv --output-dir results

  # Force regeneration
  python step02_fingerprint_analysis.py --force

  # With custom configuration and parallel processing
  python step02_fingerprint_analysis.py --config-path config/custom_config.yaml --max-workers 8

  # For cluster chunk processing
  python step02_fingerprint_analysis.py --max-workers 4 --chunk-suffix "_1"
        """,
    )

    parser.add_argument(
        "--input-file",
        type=Path,
        default="results/processed/molecules_with_descriptors.csv",
        help="Path to the processed molecules CSV file",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default="results",
        help="Directory to save fingerprint data and checkpoints",
    )
    parser.add_argument(
        "--config-path",
        type=Path,
        default="config/config.yaml",
        help="Path to the configuration file",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-running the entire pipeline, ignoring checkpoints",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Set the logging level",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Maximum number of worker threads for parallel processing",
    )
    parser.add_argument(
        "--chunk-suffix",
        type=str,
        default="",
        help="Suffix to append to output files for chunk processing",
    )
    parser.add_argument(
        "--use-array-coordination",
        action="store_true",
        help="Enable SLURM array job coordination for parallel processing",
    )

    args = parser.parse_args()

    # Set up logging level
    logging.getLogger().setLevel(getattr(logging, args.log_level))

    try:
        main(
            args.input_file,
            args.output_dir,
            args.config_path,
            args.force,
            args.max_workers,
            args.chunk_suffix,
            args.use_array_coordination,
        )
    except Exception as e:
        logger.error(f"Pipeline execution failed: {e}")
        exit(1)
