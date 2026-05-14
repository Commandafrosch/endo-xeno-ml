"""
Data preprocessing pipeline for molecular classification.

This module handles the preprocessing of molecular SMILES data including
standardization, descriptor calculation, and data cleaning for the
endogenous vs xenobiotic classification task, as documented in main.pdf Chapter 3.

Current Configuration (config.yaml):
preprocessing:
  input_files:
    endogenous: "endo-smiles_v2.smi"  # COCONUT, HMDB sources
    xenobiotic: "xeno-smiles_v2.smi"  # CECscreen source
  descriptors:                         # 14 RDKit descriptors (see Chapter 3, Table 3.1)
    - MolWt, MolLogP, TPSA, NumHDonors, NumHAcceptors
    - NumRotatableBonds, NumAromaticRings, NumSaturatedRings, NumAliphaticRings
    - BertzCT, HeavyAtomCount, LabuteASA, MaxEStateIndex, MinEStateIndex
  validation:
    remove_duplicates: true
    remove_invalid: true
    max_mol_weight: 1000
    min_mol_weight: 50

Expected data processing according to main.pdf Chapter 3 and Chapter 4:
- Initial compounds: 940,365 (66.3% endogenous, 33.7% xenobiotic)
- After standardization: 923,789 (98.2% success rate)
- After duplicate removal: 612,558 (65.1% of original, final dataset)
- Error categories documented: valence errors (54%), ring closures (27%), syntax (19%)
- Standardization: Salt removal, neutralization, canonical SMILES generation
- Output: standardized_smiles.csv with descriptors and labels
"""

import argparse
import logging
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Dict, List, Optional, Union

import pandas as pd
import yaml
from rdkit import Chem
from rdkit.Chem import Descriptors
from tqdm import tqdm

from utils import CheckpointManager, categorize_smiles_error, setup_logging, standardize_smiles

logger = logging.getLogger(__name__)

# Enable tqdm integration with pandas
tqdm.pandas()


def load_config(config_path: Union[str, Path]) -> Dict:
    """
    Load the YAML configuration file.

    Args:
        config_path: Path to the configuration file.

    Returns:
        Configuration dictionary.

    Raises:
        FileNotFoundError: If config file doesn't exist.
        yaml.YAMLError: If config file is malformed.
    """
    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    logger.info(f"Loading configuration from {config_path}")

    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

        # Validate required configuration sections
        required_sections = ["preprocessing"]
        for section in required_sections:
            if section not in config:
                raise KeyError(f"Required configuration section '{section}' not found")

        return config

    except yaml.YAMLError as e:
        logger.error(f"Error parsing configuration file: {e}")
        raise


def load_smiles_from_file(file_path: Union[str, Path]) -> List[str]:
    """
    Load a list of SMILES from a file, one per line.

    Args:
        file_path: Path to the SMILES file.

    Returns:
        List of SMILES strings.

    Raises:
        FileNotFoundError: If the file doesn't exist.
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"SMILES file not found: {file_path}")

    logger.info(f"Loading SMILES from {file_path}")

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            smiles_list = [line.strip() for line in f if line.strip()]

        logger.info(f"Loaded {len(smiles_list)} SMILES from {file_path}")
        return smiles_list

    except UnicodeDecodeError as e:
        logger.error(f"Error reading file {file_path}: {e}")
        raise


def calculate_descriptors(smiles: str, descriptor_list: List[str]) -> Optional[Dict]:
    """
    Calculate RDKit descriptors for a SMILES string.

    Args:
        smiles: SMILES string.
        descriptor_list: List of descriptor names to calculate.

    Returns:
        Dictionary with descriptor values, or None if calculation fails.
    """
    if not smiles or not descriptor_list:
        return None

    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        descriptors = {"smiles": smiles}

        for desc_name in descriptor_list:
            try:
                if not hasattr(Descriptors, desc_name):
                    logger.warning(f"Descriptor '{desc_name}' not found in RDKit Descriptors")
                    continue

                descriptor_func = getattr(Descriptors, desc_name)
                descriptors[desc_name] = descriptor_func(mol)

            except Exception as e:
                logger.warning(f"Error calculating descriptor '{desc_name}' for {smiles}: {e}")
                descriptors[desc_name] = None

        return descriptors

    except Exception as e:
        logger.error(f"Failed to process SMILES '{smiles}' for descriptor calculation: {e}")
        return None


def validate_input_files(input_dir: Path, config: Dict) -> None:
    """
    Validate that required input files exist.

    Args:
        input_dir: Input directory path.
        config: Configuration dictionary.

    Raises:
        FileNotFoundError: If required files are missing.
    """
    try:
        input_files = config["preprocessing"]["input_files"]
        required_files = ["endogenous", "xenobiotic"]

        for file_type in required_files:
            if file_type not in input_files:
                raise KeyError(f"Required input file '{file_type}' not specified in config")

            file_path = input_dir / input_files[file_type]
            if not file_path.exists():
                raise FileNotFoundError(f"Required input file not found: {file_path}")

    except KeyError as e:
        logger.error(f"Configuration error: {e}")
        raise


def analyze_standardization_errors(df: pd.DataFrame) -> Dict[str, int]:
    """
    Analyze and categorize SMILES standardization errors.

    Args:
        df: DataFrame with original_smiles and smiles columns

    Returns:
        Dictionary with error counts by category
    """
    logger.info("Analyzing SMILES standardization errors...")

    # Find failed standardizations
    failed_df = df[df["smiles"].isna()].copy()

    if len(failed_df) == 0:
        return {}

    # Categorize errors using progress bar for large datasets
    failed_df["error_category"] = failed_df["original_smiles"].progress_apply(
        categorize_smiles_error
    )

    # Count errors by category
    error_counts = failed_df["error_category"].value_counts().to_dict()

    # Log results in main.pdf format
    total_errors = len(failed_df)
    logger.info(f"Error analysis (n={total_errors}):")
    for category, count in error_counts.items():
        percentage = (count / total_errors) * 100
        logger.info(f"  {category.capitalize()} errors: {count} ({percentage:.0f}%)")

    return error_counts


def _compute_chunks(sequence_length: int, max_workers: int, role: str) -> int:
    """Compute an adaptive chunk size for parallel processing.
    
    Strategy:
      - Aim for multiple chunks per worker to keep all workers busy (default 6)
      - Enforce a minimum chunk size to reduce scheduling overhead
      - Apply a MAXIMUM chunk size to prevent memory issues on clusters
      - Allow override via environment variables:
        * PREPROC_CHUNKS_PER_WORKER (default 6)
        * PREPROC_MIN_CHUNK (default 200)
        * PREPROC_MAX_CHUNK (default 500 - very conservative for cluster memory limits)
    
    The max chunk size is critical for cluster environments where processes
    are killed if they exceed memory limits (causing BrokenProcessPool errors).
    RDKit descriptor calculation can be memory-intensive for complex molecules.
    """
    if sequence_length <= 0 or max_workers <= 0:
        return sequence_length
    
    chunks_per_worker = int(os.environ.get("PREPROC_CHUNKS_PER_WORKER", "6"))
    min_chunk = int(os.environ.get("PREPROC_MIN_CHUNK", "200"))
    # Very conservative max chunk to prevent OOM kills on cluster nodes
    # RDKit descriptor calculation can use significant memory per molecule
    max_chunk = int(os.environ.get("PREPROC_MAX_CHUNK", "500"))
    
    target_chunks = max_workers * chunks_per_worker
    raw_chunk = max(sequence_length // max(target_chunks, 1), 1)
    chunk_size = max(raw_chunk, min_chunk)
    
    # Apply maximum chunk size to prevent memory issues
    chunk_size = min(chunk_size, max_chunk)
    
    # Avoid overshooting for small datasets
    if sequence_length < 50000:
        chunk_size = max(sequence_length // max_workers, min_chunk // 4)
        chunk_size = min(chunk_size, max_chunk)
    
    logger.info(
        f"Adaptive chunk sizing ({role}): length={sequence_length:,} workers={max_workers} "
        f"-> chunk_size={chunk_size:,} (target_chunks~{target_chunks}, max_chunk={max_chunk})"
    )
    return chunk_size


def _run_standardization_safe(
    smiles_list: List[str],
    max_workers: int,
    chunk_size: int
) -> tuple:
    """
    Run SMILES standardization with ProcessPoolExecutor, handling BrokenProcessPool.
    
    Returns:
        Tuple of (results_list, completed_count, failed_count, broke_pool)
    """
    import traceback
    
    # Build chunks with their actual start indices
    chunks_with_indices = []
    for i in range(0, len(smiles_list), chunk_size):
        chunk = smiles_list[i : i + chunk_size]
        if chunk:
            chunks_with_indices.append((i, chunk))
    
    if not chunks_with_indices:
        return [None] * len(smiles_list), 0, 0, False
    
    results = [None] * len(smiles_list)
    completed = 0
    failed = 0
    broke_pool = False
    
    logger.info(f"Processing {len(chunks_with_indices)} chunks with chunk_size={chunk_size:,}, workers={max_workers}")
    
    try:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            future_to_info = {
                executor.submit(process_smiles_chunk, chunk): (start_idx, len(chunk))
                for start_idx, chunk in chunks_with_indices
            }
            
            try:
                for future in tqdm(
                    as_completed(future_to_info), total=len(future_to_info), desc="Standardizing chunks"
                ):
                    start_idx, chunk_len = future_to_info[future]
                    try:
                        chunk_results = future.result(timeout=300)  # 5 minute timeout
                        if chunk_results is not None and len(chunk_results) > 0:
                            results[start_idx : start_idx + len(chunk_results)] = chunk_results
                            completed += 1
                        else:
                            failed += 1
                            logger.warning(f"Chunk at {start_idx} returned empty/None results")
                    except TimeoutError:
                        failed += 1
                        logger.error(f"Chunk at {start_idx} timed out")
                    except BrokenProcessPool:
                        raise
                    except Exception as e:
                        failed += 1
                        logger.error(f"Error processing chunk at {start_idx}: {type(e).__name__}: {e}")
                        
            except BrokenProcessPool as e:
                logger.error(f"BrokenProcessPool during iteration: {e}")
                broke_pool = True
                
    except BrokenProcessPool as e:
        logger.error(f"BrokenProcessPool on executor: {e}")
        broke_pool = True
    except Exception as e:
        logger.error(f"ProcessPoolExecutor failed: {type(e).__name__}: {e}")
        logger.error(f"Traceback:\n{traceback.format_exc()}")
        broke_pool = True
    
    return results, completed, failed, broke_pool


def standardize_smiles_parallel(
    smiles_list: List[str], max_workers: int = None
) -> List[Optional[str]]:
    """
    Parallel SMILES standardization using multiprocessing with automatic fallback.

    Args:
        smiles_list: List of SMILES strings to standardize
        max_workers: Number of worker processes (default: CPU count, capped for stability)

    Returns:
        List of standardized SMILES (None for invalid ones)
    """
    if not smiles_list:
        return []
    
    # Cap max_workers for cluster stability
    if max_workers is None:
        max_workers = min(os.cpu_count() or 1, 4)  # Cap at 4 for stability
    else:
        max_workers = min(max_workers, 8)  # Never more than 8

    logger.info(
        f"Standardizing {len(smiles_list):,} SMILES using {max_workers} processes"
    )

    # Fallback to sequential for small datasets
    if len(smiles_list) < 5000:
        logger.info(f"Small dataset ({len(smiles_list):,} molecules), using sequential processing")
        return [standardize_smiles(smiles) for smiles in tqdm(smiles_list, desc="Standardizing")]

    chunk_size = _compute_chunks(len(smiles_list), max_workers, role="standardize")
    
    if chunk_size <= 0:
        logger.warning(f"Invalid chunk_size={chunk_size}, falling back to sequential processing")
        return [standardize_smiles(smiles) for smiles in tqdm(smiles_list, desc="Standardizing")]
    
    # Try parallel processing
    results, completed, failed, broke_pool = _run_standardization_safe(
        smiles_list, max_workers, chunk_size
    )
    
    # If pool broke, try with smaller chunks and fewer workers
    if broke_pool and completed < len(smiles_list) // chunk_size // 2:
        logger.warning(
            f"Process pool broke with chunk_size={chunk_size}, workers={max_workers}. "
            f"Retrying with smaller chunks and fewer workers..."
        )
        retry_chunk_size = max(chunk_size // 4, 100)
        retry_workers = max(max_workers // 2, 1)
        
        results, completed, failed, broke_pool = _run_standardization_safe(
            smiles_list, retry_workers, retry_chunk_size
        )
    
    # If still failing, fall back to sequential
    if broke_pool or completed == 0:
        logger.warning(
            f"Parallel processing failed (completed={completed}, broke_pool={broke_pool}). "
            f"Falling back to sequential processing..."
        )
        logger.warning(
            "TIP: This usually means memory limits were exceeded. "
            "Try: export PREPROC_MAX_CHUNK=100 or request more memory in SLURM."
        )
        return [standardize_smiles(smiles) for smiles in tqdm(smiles_list, desc="Standardizing (sequential)")]
    
    logger.info(f"Completed {completed} chunks, {failed} failed")
    non_none = sum(1 for r in results if r is not None)
    logger.info(f"Total results: {non_none:,} valid out of {len(results):,}")
    return results


def process_smiles_chunk(smiles_chunk: List[str]) -> List[Optional[str]]:
    """Process a chunk of SMILES strings.
    
    This function runs in a worker process.
    """
    # Verify RDKit is available in this worker process
    try:
        from rdkit import Chem
    except ImportError as e:
        raise RuntimeError(f"RDKit import failed in worker process: {e}") from e
    
    if not smiles_chunk:
        return []
    
    results = []
    for smiles in smiles_chunk:
        try:
            result = standardize_smiles(smiles)
            results.append(result)
        except Exception:
            results.append(None)
    
    return results


def _run_descriptor_calculation_safe(
    smiles_list: List[str], 
    descriptor_list: List[str], 
    max_workers: int,
    chunk_size: int
) -> tuple:
    """
    Run descriptor calculation with ProcessPoolExecutor, handling BrokenProcessPool.
    
    Returns:
        Tuple of (results_list, completed_count, failed_count, broke_pool)
    """
    import traceback
    
    # Build chunks with their actual start indices
    chunks_with_indices = []
    for i in range(0, len(smiles_list), chunk_size):
        chunk = smiles_list[i : i + chunk_size]
        if chunk:
            chunks_with_indices.append((i, chunk))
    
    if not chunks_with_indices:
        return [None] * len(smiles_list), 0, 0, False
    
    results = [None] * len(smiles_list)
    completed = 0
    failed = 0
    broke_pool = False
    
    logger.info(f"Processing {len(chunks_with_indices)} chunks with chunk_size={chunk_size:,}, workers={max_workers}")
    
    try:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            future_to_info = {
                executor.submit(process_descriptors_chunk, chunk, descriptor_list): (start_idx, len(chunk))
                for start_idx, chunk in chunks_with_indices
            }
            
            try:
                for future in tqdm(
                    as_completed(future_to_info), total=len(future_to_info), desc="Calculating descriptor chunks"
                ):
                    start_idx, chunk_len = future_to_info[future]
                    try:
                        chunk_results = future.result(timeout=300)  # 5 minute timeout per chunk
                        
                        if chunk_results is not None and len(chunk_results) > 0:
                            results[start_idx : start_idx + len(chunk_results)] = chunk_results
                            completed += 1
                        else:
                            failed += 1
                            logger.warning(f"Chunk at {start_idx} returned empty/None results")
                            
                    except TimeoutError:
                        failed += 1
                        logger.error(f"Chunk at {start_idx} timed out")
                    except BrokenProcessPool:
                        # Re-raise to outer handler
                        raise
                    except Exception as e:
                        failed += 1
                        logger.error(f"Error processing chunk at {start_idx}: {type(e).__name__}: {e}")
                        
            except BrokenProcessPool as e:
                logger.error(f"BrokenProcessPool during iteration: {e}")
                broke_pool = True
                # Don't re-raise, return what we have
                
    except BrokenProcessPool as e:
        logger.error(f"BrokenProcessPool on executor: {e}")
        broke_pool = True
    except Exception as e:
        logger.error(f"ProcessPoolExecutor failed: {type(e).__name__}: {e}")
        logger.error(f"Traceback:\n{traceback.format_exc()}")
        broke_pool = True
    
    return results, completed, failed, broke_pool


def calculate_descriptors_parallel(
    smiles_list: List[str], descriptor_list: List[str], max_workers: int = None
) -> List[Optional[Dict]]:
    """
    Parallel descriptor calculation using multiprocessing with automatic fallback.

    Args:
        smiles_list: List of SMILES strings
        descriptor_list: List of descriptor names to calculate
        max_workers: Number of worker processes (default: CPU count, capped at 4 for stability)

    Returns:
        List of descriptor dictionaries (None for invalid molecules)
    """
    if not descriptor_list:
        return []
    
    if not smiles_list:
        return []
    
    # Cap max_workers more aggressively for cluster stability
    # More workers = more memory pressure = more likely to hit OOM
    if max_workers is None:
        max_workers = min(os.cpu_count() or 1, 4)  # Cap at 4 for stability
    else:
        max_workers = min(max_workers, 8)  # Never more than 8
    
    # Fallback to sequential for small datasets
    if len(smiles_list) < 5000:
        logger.info(f"Small dataset ({len(smiles_list):,} molecules), using sequential processing")
        return [
            calculate_descriptors(smiles, descriptor_list)
            for smiles in tqdm(smiles_list, desc="Calculating descriptors")
        ]
    
    logger.info(
        f"Calculating descriptors for {len(smiles_list):,} molecules using {max_workers} processes"
    )
    
    chunk_size = _compute_chunks(len(smiles_list), max_workers, role="descriptors")
    
    if chunk_size <= 0:
        logger.warning(f"Invalid chunk_size={chunk_size}, falling back to sequential processing")
        return [
            calculate_descriptors(smiles, descriptor_list)
            for smiles in tqdm(smiles_list, desc="Calculating descriptors")
        ]
    
    # Try parallel processing
    results, completed, failed, broke_pool = _run_descriptor_calculation_safe(
        smiles_list, descriptor_list, max_workers, chunk_size
    )
    
    # If pool broke, try with smaller chunks and fewer workers
    if broke_pool and completed < len(smiles_list) // chunk_size // 2:
        logger.warning(
            f"Process pool broke with chunk_size={chunk_size}, workers={max_workers}. "
            f"Retrying with smaller chunks and fewer workers..."
        )
        # Retry with much smaller chunks and fewer workers
        retry_chunk_size = max(chunk_size // 4, 100)
        retry_workers = max(max_workers // 2, 1)
        
        results, completed, failed, broke_pool = _run_descriptor_calculation_safe(
            smiles_list, descriptor_list, retry_workers, retry_chunk_size
        )
    
    # If still failing, fall back to sequential
    if broke_pool or completed == 0:
        logger.warning(
            f"Parallel processing failed (completed={completed}, broke_pool={broke_pool}). "
            f"Falling back to sequential processing..."
        )
        logger.warning(
            "TIP: This usually means memory limits were exceeded. "
            "Try: export PREPROC_MAX_CHUNK=100 or request more memory in SLURM."
        )
        return [
            calculate_descriptors(smiles, descriptor_list)
            for smiles in tqdm(smiles_list, desc="Calculating descriptors (sequential)")
        ]
    
    logger.info(f"Completed {completed} chunks, {failed} failed")
    non_none = sum(1 for r in results if r is not None)
    logger.info(f"Total results: {non_none:,} valid out of {len(results):,}")
    return results


def process_descriptors_chunk(
    smiles_chunk: List[str], descriptor_list: List[str]
) -> List[Optional[Dict]]:
    """Process a chunk of SMILES for descriptor calculation.
    
    This function runs in a worker process. It catches any import or initialization
    errors to provide better diagnostics.
    """
    # Verify RDKit is available in this worker process
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors as RDKitDescriptors
    except ImportError as e:
        # This can happen if RDKit isn't properly installed in the worker environment
        raise RuntimeError(f"RDKit import failed in worker process: {e}") from e
    
    if not smiles_chunk:
        return []
    
    if not descriptor_list:
        return [None] * len(smiles_chunk)
    
    results = []
    for smiles in smiles_chunk:
        try:
            result = calculate_descriptors(smiles, descriptor_list)
            results.append(result)
        except Exception as e:
            # Log but don't fail the entire chunk
            results.append(None)
    
    return results


def main(
    input_dir: Path, output_dir: Path, config_path: Path, force: bool, max_workers: int = None
) -> None:
    """
    Main function for the data preprocessing pipeline.

    Args:
        input_dir: Directory containing raw SMILES files.
        output_dir: Directory to save processed data and checkpoints.
        config_path: Path to the configuration file.
        force: Whether to force re-running the entire pipeline.
        max_workers: Number of worker processes for parallel processing.
    """
    try:
        # Load configuration and validate inputs
        config = load_config(config_path)
        validate_input_files(input_dir, config)

        # Set up checkpoint management
        checkpoint_dir = output_dir / "checkpoints"
        checkpoint_manager = CheckpointManager(checkpoint_dir)

        if force:
            logger.info("Force flag is set. Clearing all previous checkpoints.")
            checkpoint_manager.clear_checkpoints()

        # --- Stage 1: Load and Standardize Data ---
        df = checkpoint_manager.load_checkpoint("standardized_data")
        if df is None:
            logger.info("=== Stage 1: Loading and standardizing data ===")

            # Load SMILES data
            input_files = config["preprocessing"]["input_files"]
            endo_smiles = load_smiles_from_file(input_dir / input_files["endogenous"])
            xeno_smiles = load_smiles_from_file(input_dir / input_files["xenobiotic"])

            # Use FULL dataset - no subsetting applied by default
            # Note: test_subset_size is only used when explicitly set in config for quick testing
            quick_limit = (config.get("development", {}) or {}).get("test_subset_size")
            if isinstance(quick_limit, int) and quick_limit > 0:
                logger.warning(f"QUICK MODE: Limiting to {quick_limit} molecules for testing only!")
                endo_smiles = endo_smiles[: quick_limit // 2]
                xeno_smiles = xeno_smiles[: quick_limit // 2]
            else:
                logger.info(f"Using FULL dataset: {len(endo_smiles):,} endogenous + {len(xeno_smiles):,} xenobiotic molecules")

            # Create DataFrames
            df_endo = pd.DataFrame(endo_smiles, columns=["original_smiles"])
            df_endo["class"] = "endogenous"
            df_xeno = pd.DataFrame(xeno_smiles, columns=["original_smiles"])
            df_xeno["class"] = "xenobiotic"

            df = pd.concat([df_endo, df_xeno], ignore_index=True)
            initial_total = len(df)
            logger.info(f"Initial dataset: {initial_total:,} molecules")
            logger.info(
                f"  Endogenous compounds: {len(df_endo):,} ({len(df_endo)/initial_total*100:.1f}%)"
            )
            logger.info(
                f"  Xenobiotic compounds: {len(df_xeno):,} ({len(df_xeno)/initial_total*100:.1f}%)"
            )

            # Standardize SMILES with parallel processing
            logger.info("Standardizing SMILES...")
            df["smiles"] = standardize_smiles_parallel(df["original_smiles"].tolist(), max_workers)

            # Count successful standardizations
            valid_count = df["smiles"].notna().sum()
            success_rate = (valid_count / initial_total) * 100
            logger.info(f"Standardization results:")
            logger.info(f"  Valid SMILES: {valid_count:,} ({success_rate:.1f}% success rate)")
            logger.info(f"  Invalid SMILES: {initial_total - valid_count:,}")

            # Analyze errors in detail
            if valid_count < initial_total:
                error_analysis = analyze_standardization_errors(df)

            # Remove invalid SMILES
            df = df.dropna(subset=["smiles"]).copy()
            logger.info(f"After removing invalid SMILES: {len(df):,} molecules")

            # Remove duplicates
            before_dedup = len(df)
            df = df.drop_duplicates(subset=["smiles"]).copy()
            duplicate_count = before_dedup - len(df)
            final_percentage = (len(df) / initial_total) * 100

            logger.info(f"Duplicate removal:")
            logger.info(f"  Removed {duplicate_count:,} duplicate SMILES")
            logger.info(
                f"  Final unique dataset: {len(df):,} molecules ({final_percentage:.1f}% of original)"
            )

            checkpoint_manager.create_checkpoint("standardized_data", df)
        else:
            logger.info("=== Stage 1: Loaded standardized data from checkpoint ===")

        # --- Stage 2: Calculate Descriptors ---
        desc_df = checkpoint_manager.load_checkpoint("descriptors")
        if desc_df is None:
            logger.info("=== Stage 2: Calculating molecular descriptors ===")

            if "descriptors" not in config["preprocessing"]:
                logger.warning(
                    "No descriptors specified in configuration. Skipping descriptor calculation."
                )
                desc_df = df[["smiles"]].copy()
            else:
                descriptor_list = config["preprocessing"]["descriptors"]
                logger.info(
                    f"Calculating {len(descriptor_list)} descriptors for {len(df):,} molecules..."
                )

                # Calculate descriptors with parallel processing
                desc_results = calculate_descriptors_parallel(
                    df["smiles"].tolist(), descriptor_list, max_workers
                )
                logger.info(f"Descriptor calculation returned {len(desc_results):,} results")

                # Filter out None results and create DataFrame
                valid_results = [res for res in desc_results if res is not None]
                logger.info(f"Filtering: {len(valid_results):,} valid results (non-None)")
                if not valid_results:
                    raise ValueError("No valid descriptor calculations were produced")

                desc_df = pd.DataFrame(valid_results)
                success_rate = (len(desc_df) / len(df)) * 100
                logger.info(f"Descriptor calculation results:")
                logger.info(f"  Successful calculations: {len(desc_df):,} ({success_rate:.1f}%)")
                logger.info(f"  Failed calculations: {len(df) - len(desc_df):,}")

            checkpoint_manager.create_checkpoint("descriptors", desc_df)
        else:
            logger.info("=== Stage 2: Loaded descriptors from checkpoint ===")

        # --- Stage 3: Merge and Save Final Data ---
        logger.info("=== Stage 3: Finalizing processed data ===")

        # Merge data and descriptors
        final_df = df.merge(desc_df, on="smiles", how="inner")

        if len(final_df) == 0:
            raise ValueError("No molecules remain after merging data and descriptors")

        # Create output directory
        processed_data_dir = output_dir / "processed"
        processed_data_dir.mkdir(parents=True, exist_ok=True)

        # Save final processed data
        final_df_path = processed_data_dir / "molecules_with_descriptors.csv"
        final_df.to_csv(final_df_path, index=False)

        # Log comprehensive summary statistics in main.pdf format
        logger.info("=== Processing Summary (main.pdf format) ===")
        logger.info(f"Final dataset: {len(final_df):,} molecules")
        logger.info(
            f"Molecular descriptors: {len(final_df.columns) - 3}"
        )  # Exclude smiles, original_smiles, class
        logger.info("Class distribution:")
        for class_name, count in final_df["class"].value_counts().items():
            percentage = (count / len(final_df)) * 100
            logger.info(f"  {class_name.capitalize()}: {count:,} molecules ({percentage:.1f}%)")
        logger.info(f"Output file: {final_df_path}")

        logger.info("Data preprocessing pipeline completed successfully.")
        logger.info("Ready for fingerprint generation and model training")

    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Endo-Xeno SMILES Data Preprocessing Pipeline")
    parser.add_argument(
        "--input-dir", type=Path, default="data/raw", help="Directory containing raw SMILES files"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default="results",
        help="Directory to save processed data and checkpoints",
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
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Set the logging level",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Number of worker processes for parallel processing (default: CPU count)",
    )

    args = parser.parse_args()

    # Set up logging
    setup_logging(log_level=args.log_level)

    exit_code = 0
    try:
        main(args.input_dir, args.output_dir, args.config_path, args.force, args.max_workers)
        logger.info("Preprocessing pipeline completed successfully")
    except KeyboardInterrupt:
        logger.warning("Pipeline interrupted by user")
        exit_code = 130
    except Exception as e:
        logger.error(f"Pipeline execution failed: {e}", exc_info=True)
        exit_code = 1
    finally:
        # Ensure all handlers are flushed and closed
        logging.shutdown()
    
    exit(exit_code)

