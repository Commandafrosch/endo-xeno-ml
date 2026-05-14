"""
Array Job Coordinator for SLURM parallel processing.

This module provides coordination for SLURM array jobs to ensure consistent
chunk processing and proper result merging, especially for step02 fingerprint
generation which uses parallel processing.
"""

import logging
import os
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import sparse

logger = logging.getLogger(__name__)


class ArrayJobCoordinator:
    """
    Coordinates SLURM array jobs for parallel processing of molecular data.

    Handles chunk creation, processing coordination, and result merging
    to ensure consistent and complete parallel processing.
    """

    def __init__(self, work_dir: Path, job_name: str):
        self.work_dir = Path(work_dir)
        self.job_name = job_name
        self.temp_dir = self.work_dir / "tmp" / job_name
        self.temp_dir.mkdir(parents=True, exist_ok=True)

        # SLURM environment variables
        self.array_task_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", "1"))
        self.array_job_id = os.environ.get("SLURM_ARRAY_JOB_ID", "local")
        self.total_tasks = self._get_total_array_tasks()

        logger.info(
            f"ArrayJobCoordinator initialized - Task: {self.array_task_id}/{self.total_tasks}"
        )

    def _get_total_array_tasks(self) -> int:
        """Get total number of array tasks from SLURM environment."""
        array_spec = os.environ.get("SLURM_ARRAY_TASK_COUNT", "1")
        try:
            return int(array_spec)
        except ValueError:
            logger.warning(f"Could not parse SLURM_ARRAY_TASK_COUNT: {array_spec}, defaulting to 1")
            return 1

    def create_data_chunks(
        self, input_file: Path, chunk_column: str = "smiles"
    ) -> Tuple[Path, int]:
        """
        Create data chunks for parallel processing.

        Args:
            input_file: Path to input CSV file
            chunk_column: Column to use for chunk size estimation

        Returns:
            Tuple of (chunk_file_path, total_molecules_in_chunk)
        """
        logger.info(f"Creating data chunk for task {self.array_task_id}")

        # Count molecules without loading the full file
        total_molecules = 0
        for chunk in pd.read_csv(input_file, usecols=[chunk_column], chunksize=10000):
            total_molecules += len(chunk)

        # Adjust total tasks to match available molecules
        if total_molecules == 0:
            logger.warning("Input file contains no molecules")
            columns = pd.read_csv(input_file, nrows=0).columns
            chunk_file = self.temp_dir / f"chunk_{self.array_task_id}.csv"
            pd.DataFrame(columns=columns).to_csv(chunk_file, index=False)
            return chunk_file, 0

        self.total_tasks = min(self.total_tasks, total_molecules)

        if self.array_task_id > self.total_tasks:
            logger.warning(
                f"Task {self.array_task_id} exceeds total tasks {self.total_tasks}; creating empty chunk"
            )
            columns = pd.read_csv(input_file, nrows=0).columns
            chunk_file = self.temp_dir / f"chunk_{self.array_task_id}.csv"
            pd.DataFrame(columns=columns).to_csv(chunk_file, index=False)
            return chunk_file, 0

        # Calculate chunk boundaries
        base_chunk = total_molecules // self.total_tasks
        remainder = total_molecules % self.total_tasks

        if self.array_task_id <= remainder:
            chunk_size = base_chunk + 1
            start_idx = (self.array_task_id - 1) * chunk_size
        else:
            chunk_size = base_chunk
            start_idx = (
                remainder * (base_chunk + 1) + (self.array_task_id - remainder - 1) * base_chunk
            )

        end_idx = start_idx + chunk_size

        # Stream rows to chunk file
        chunk_file = self.temp_dir / f"chunk_{self.array_task_id}.csv"
        rows_written = 0
        current_pos = 0

        for df_chunk in pd.read_csv(input_file, chunksize=10000):
            chunk_end = current_pos + len(df_chunk)
            if chunk_end <= start_idx:
                current_pos = chunk_end
                continue
            if current_pos >= end_idx:
                break

            start = max(0, start_idx - current_pos)
            end = min(len(df_chunk), end_idx - current_pos)
            df_chunk.iloc[start:end].to_csv(
                chunk_file,
                mode="a",
                header=(rows_written == 0),
                index=False,
            )
            rows_written += end - start
            current_pos = chunk_end
            if current_pos >= end_idx:
                break

        logger.info(
            f"Created chunk {self.array_task_id}: {rows_written} molecules ({start_idx}-{end_idx})"
        )

        return chunk_file, rows_written

    def save_chunk_results(
        self, fingerprint_matrix: sparse.csr_matrix, metadata_df: pd.DataFrame, output_dir: Path
    ) -> None:
        """
        Save results for this array task chunk.

        Args:
            fingerprint_matrix: Sparse fingerprint matrix for this chunk
            metadata_df: Metadata DataFrame for this chunk
            output_dir: Output directory for results
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save fingerprint matrix
        fp_file = output_dir / f"morgan_fingerprints_{self.array_task_id}.npz"
        sparse.save_npz(fp_file, fingerprint_matrix)

        # Save metadata
        metadata_file = output_dir / f"fingerprint_metadata_{self.array_task_id}.csv"
        metadata_df.to_csv(metadata_file, index=False)

        # Create completion marker
        marker_file = output_dir / f"chunk_{self.array_task_id}.complete"
        with open(marker_file, "w") as f:
            f.write(
                f"Task {self.array_task_id} completed at {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            )
            f.write(f"Molecules processed: {len(metadata_df)}\n")
            f.write(f"Fingerprint shape: {fingerprint_matrix.shape}\n")

        logger.info(f"Saved chunk {self.array_task_id} results: {fingerprint_matrix.shape}")

    def wait_for_all_chunks(self, output_dir: Path, timeout_minutes: int = 60) -> bool:
        """
        Wait for all array tasks to complete (only for the last task).

        Args:
            output_dir: Output directory to check for completion markers
            timeout_minutes: Maximum time to wait in minutes

        Returns:
            True if all chunks completed, False if timeout
        """
        if self.array_task_id != self.total_tasks:
            logger.info(f"Task {self.array_task_id} finished, not waiting for others")
            return True

        logger.info(f"Final task {self.array_task_id}, waiting for all chunks to complete...")

        output_dir = Path(output_dir)
        start_time = time.time()
        timeout_seconds = timeout_minutes * 60

        while time.time() - start_time < timeout_seconds:
            completed_chunks = 0

            for task_id in range(1, self.total_tasks + 1):
                marker_file = output_dir / f"chunk_{task_id}.complete"
                if marker_file.exists():
                    completed_chunks += 1

            logger.info(f"Completed chunks: {completed_chunks}/{self.total_tasks}")

            if completed_chunks == self.total_tasks:
                logger.info("All chunks completed successfully")
                return True

            time.sleep(30)  # Check every 30 seconds

        logger.error(
            f"Timeout waiting for chunks. Only {completed_chunks}/{self.total_tasks} completed"
        )
        return False

    def merge_chunk_results(self, output_dir: Path) -> bool:
        """
        Merge results from all array task chunks into final files.

        Args:
            output_dir: Directory containing chunk results

        Returns:
            True if merge successful, False otherwise
        """
        if self.array_task_id != self.total_tasks:
            logger.info(f"Task {self.array_task_id} - not responsible for merging")
            return True

        logger.info("🔄 Starting merge of chunk results...")

        output_dir = Path(output_dir)

        try:
            # Collect all chunk files
            fingerprint_files = []
            metadata_files = []

            for task_id in range(1, self.total_tasks + 1):
                fp_file = output_dir / f"morgan_fingerprints_{task_id}.npz"
                metadata_file = output_dir / f"fingerprint_metadata_{task_id}.csv"

                if fp_file.exists() and metadata_file.exists():
                    fingerprint_files.append(fp_file)
                    metadata_files.append(metadata_file)
                else:
                    logger.warning(f"Missing files for chunk {task_id}")

            if len(fingerprint_files) != self.total_tasks:
                logger.error(
                    f"Only found {len(fingerprint_files)}/{self.total_tasks} fingerprint files"
                )
                return False

            # Merge fingerprint matrices
            logger.info("Merging fingerprint matrices...")
            matrices = []
            for fp_file in sorted(fingerprint_files):
                matrix = sparse.load_npz(fp_file)
                matrices.append(matrix)
                logger.debug(f"Loaded {fp_file}: {matrix.shape}")

            merged_matrix = sparse.vstack(matrices, format="csr")

            # Merge metadata
            logger.info("Merging metadata...")
            dataframes = []
            for metadata_file in sorted(metadata_files):
                df = pd.read_csv(metadata_file)
                dataframes.append(df)
                logger.debug(f"Loaded {metadata_file}: {len(df)} rows")

            merged_metadata = pd.concat(dataframes, ignore_index=True)

            # Save merged results
            final_fp_file = output_dir / "morgan_fingerprints.npz"
            final_metadata_file = output_dir / "fingerprint_metadata.csv"

            sparse.save_npz(final_fp_file, merged_matrix)
            merged_metadata.to_csv(final_metadata_file, index=False)

            logger.info(f"Merge completed:")
            logger.info(f"   Final fingerprint matrix: {merged_matrix.shape}")
            logger.info(f"   Final metadata: {len(merged_metadata)} molecules")
            logger.info(f"   Saved to: {final_fp_file}")

            # Clean up chunk files
            self._cleanup_chunk_files(output_dir)

            return True

        except Exception as e:
            logger.error(f"Merge failed: {e}")
            return False

    def _cleanup_chunk_files(self, output_dir: Path) -> None:
        """Clean up temporary chunk files after successful merge."""
        logger.info("🧹 Cleaning up chunk files...")

        for task_id in range(1, self.total_tasks + 1):
            files_to_remove = [
                output_dir / f"morgan_fingerprints_{task_id}.npz",
                output_dir / f"fingerprint_metadata_{task_id}.csv",
                output_dir / f"chunk_{task_id}.complete",
            ]

            for file_path in files_to_remove:
                if file_path.exists():
                    file_path.unlink()
                    logger.debug(f"Removed {file_path}")

        logger.info("Cleanup completed")

    def get_status_info(self) -> dict:
        """Get status information for this array job coordinator."""
        return {
            "job_name": self.job_name,
            "array_task_id": self.array_task_id,
            "total_tasks": self.total_tasks,
            "array_job_id": self.array_job_id,
            "work_dir": str(self.work_dir),
            "temp_dir": str(self.temp_dir),
            "is_final_task": self.array_task_id == self.total_tasks,
        }
