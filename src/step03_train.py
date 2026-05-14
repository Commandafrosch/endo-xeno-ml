"""
Model training for endo/xeno classification.
Uses RandomForest with class_weight='balanced' and scaffold split.
See config.yaml for all paramters.
"""

import argparse
import json
import logging
import warnings
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib


class NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy types."""

    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.bool_):
            return bool(obj)
        return super().default(obj)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, cross_val_predict, cross_val_score
from sklearn.svm import SVC

from utils import CheckpointManager, scaffold_split, setup_logging

logger = logging.getLogger(__name__)

# Suppress sklearn warnings for cleaner output
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")


def load_config(config_path: Path) -> Dict:
    """Load and validate yaml config file."""
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    logger.info(f"Loading configuration from {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Validate required sections
    required_sections = ["training"]
    for section in required_sections:
        if section not in config:
            raise ValueError(f"Required configuration section '{section}' not found")

    # Set defaults for missing optional configurations
    if "visualization" not in config:
        config["visualization"] = {}
    if "plots" not in config["visualization"]:
        config["visualization"]["plots"] = {}

    return config


def validate_data_sources(df: pd.DataFrame) -> None:
    """Validate that data contains expected class lables."""
    logger.info("Validating data sources according to main.pdf requirements...")

    # Expected classes from main.pdf: COCONUT/HMDB (endogenous) and CECscreen (xenobiotic)
    expected_classes = {"endogenous", "xenobiotic"}
    actual_classes = set(df["class"].unique())

    if not actual_classes.issubset(expected_classes):
        invalid_classes = actual_classes - expected_classes
        raise ValueError(
            f"Invalid class labels found: {invalid_classes}. " f"Expected: {expected_classes}"
        )

    # Log data source validation
    class_counts = df["class"].value_counts()
    logger.info("Data source validation passed:")
    for class_name, count in class_counts.items():
        percentage = (count / len(df)) * 100
        logger.info(f"  {class_name.capitalize()}: {count:,} molecules ({percentage:.1f}%)")

    # Validate that we have both classes
    if len(actual_classes) < 2:
        raise ValueError(
            f"Insufficient classes found: {actual_classes}. Need both endogenous and xenobiotic."
        )

    logger.info("Data sources validated according to main.pdf requirements")


def analyze_class_balance(y: np.ndarray, class_names: Dict[int, str] = None) -> Dict[str, Any]:
    """Analyze class distribution and imbalance ratio."""
    if class_names is None:
        class_names = {0: "xenobiotic", 1: "endogenous"}

    # Calculate class distribution
    unique, counts = np.unique(y, return_counts=True)
    # Convert numpy int64 keys to Python ints for JSON serialization
    class_counts = {int(k): int(v) for k, v in zip(unique, counts)}

    # Ensure both classes are represented
    for cls in [0, 1]:
        if cls not in class_counts:
            class_counts[cls] = 0

    total_samples = len(y)
    class_percentages = {int(cls): float((count / total_samples) * 100) for cls, count in class_counts.items()}

    # Calculate imbalance metrics
    majority_class = int(max(class_counts, key=class_counts.get))
    minority_class = int(min(class_counts, key=class_counts.get))

    if class_counts[minority_class] > 0:
        imbalance_ratio = class_counts[majority_class] / class_counts[minority_class]
    else:
        imbalance_ratio = float("inf")

    # Determine if data is balanced
    # Based on He & Garcia (2009) and Japkowicz & Stephen (2002):
    # - Ratios up to 4:1 are "moderate" and handled well by class_weight
    # - Ratios > 10:1 are "severe" and need resampling
    is_balanced = imbalance_ratio <= 4.0

    # Generate recommendations based on imbalance (scientifically grounded)
    recommendations = []
    if imbalance_ratio <= 1.5:
        recommendations.append("Data is well-balanced (ratio <= 1.5:1).")
        recommendations.append("No special handling required [He & Garcia, 2009].")
        recommendations.append("class_weight='balanced' provides minor optimization.")
    elif imbalance_ratio <= 4.0:
        recommendations.append("Moderate imbalance detected (ratio <= 4:1).")
        recommendations.append("According to Japkowicz & Stephen (2002), this level does NOT")
        recommendations.append("  require aggressive resampling techniques.")
        recommendations.append("class_weight='balanced' is sufficient [Chen et al., 2004].")
        recommendations.append("Stratified CV preserves class proportions (currently active).")
    elif imbalance_ratio <= 10.0:
        recommendations.append("Significant imbalance detected (ratio 4:1 to 10:1).")
        recommendations.append("class_weight='balanced' handles this well for Random Forest")
        recommendations.append("  [Chen et al., 2004; Breiman, 2001].")
        recommendations.append("Consider undersampling only if performance is poor.")
    else:
        recommendations.append("Severe imbalance detected (ratio > 10:1)!")
        recommendations.append("Literature recommends resampling at this level [He & Garcia, 2009].")
        recommendations.append("Consider: undersampling, SMOTE, or hybrid approaches.")
        recommendations.append("class_weight alone may be insufficient.")

    return {
        "class_counts": class_counts,
        "class_percentages": class_percentages,
        "imbalance_ratio": imbalance_ratio,
        "is_balanced": is_balanced,
        "majority_class": majority_class,
        "minority_class": minority_class,
        "majority_class_name": class_names[majority_class],
        "minority_class_name": class_names[minority_class],
        "total_samples": total_samples,
        "recommendations": recommendations,
    }


def prepare_training_data(
    X: sparse.csr_matrix,
    y: np.ndarray,
    config: Dict,
) -> Tuple[sparse.csr_matrix, np.ndarray, Dict[str, Any]]:
    """Prepare data for trainig with validation and optional balancing."""
    logger.info("=== Data Preparation for Training ===")

    train_config = config.get("training", {})
    balance_method = train_config.get("balance_method", "class_weight")
    random_state = train_config.get("random_state", 42)

    # Step 1: Analyze class balance
    logger.info("Step 1: Analyzing class distribution...")
    balance_info = analyze_class_balance(y)

    logger.info(f"  Total samples: {balance_info['total_samples']:,}")
    logger.info(
        f"  Endogenous (class 1): {balance_info['class_counts'][1]:,} "
        f"({balance_info['class_percentages'][1]:.1f}%)"
    )
    logger.info(
        f"  Xenobiotic (class 0): {balance_info['class_counts'][0]:,} "
        f"({balance_info['class_percentages'][0]:.1f}%)"
    )
    logger.info(f"  Imbalance ratio: {balance_info['imbalance_ratio']:.2f}:1")
    logger.info(f"  Majority class: {balance_info['majority_class_name']}")
    logger.info(f"  Minority class: {balance_info['minority_class_name']}")

    for rec in balance_info["recommendations"]:
        logger.info(f"  -> {rec}")

    # Step 2: Validate data quality
    logger.info("Step 2: Validating data quality...")

    # Check for invalid values in sparse matrix
    if sparse.issparse(X):
        has_nan = np.any(np.isnan(X.data)) if hasattr(X, "data") else False
        has_inf = np.any(np.isinf(X.data)) if hasattr(X, "data") else False
    else:
        has_nan = np.any(np.isnan(X))
        has_inf = np.any(np.isinf(X))

    if has_nan or has_inf:
        logger.warning("  WARNING: Found NaN or infinite values in features!")
        # For fingerprints, this shouldn't happen, but handle gracefully
        if sparse.issparse(X):
            X.data = np.nan_to_num(X.data, nan=0.0, posinf=1.0, neginf=0.0)
        else:
            X = np.nan_to_num(X, nan=0.0, posinf=1.0, neginf=0.0)
        logger.info("  -> Replaced invalid values with defaults")
    else:
        logger.info("  Feature matrix is clean (no NaN/inf values)")

    # Validate labels
    unique_labels = np.unique(y)
    if not np.array_equal(unique_labels, np.array([0, 1])):
        logger.warning(f"  WARNING: Unexpected labels found: {unique_labels}")
    else:
        logger.info("  Labels are valid (binary: 0, 1)")

    # Check minimum samples per class
    min_samples_per_class = 100
    if balance_info["class_counts"][balance_info["minority_class"]] < min_samples_per_class:
        logger.warning(
            f"  WARNING: Minority class has only "
            f"{balance_info['class_counts'][balance_info['minority_class']]} samples "
            f"(recommended minimum: {min_samples_per_class})"
        )
    else:
        logger.info(
            f"  Sufficient samples in minority class "
            f"({balance_info['class_counts'][balance_info['minority_class']]:,} >= {min_samples_per_class})"
        )

    # Step 3: Apply balance handling
    logger.info(f"Step 3: Applying balance method: '{balance_method}'")
    X_prepared, y_prepared = X, y
    balance_applied = "none"

    if balance_method == "undersample" and balance_info["imbalance_ratio"] > 4.0:
        logger.info("  Performing random undersampling of majority class...")

        # Get indices for each class
        majority_indices = np.where(y == balance_info["majority_class"])[0]
        minority_indices = np.where(y == balance_info["minority_class"])[0]

        # Undersample majority to match minority
        np.random.seed(random_state)
        n_minority = len(minority_indices)
        undersampled_majority = np.random.choice(majority_indices, size=n_minority, replace=False)

        # Combine indices
        balanced_indices = np.concatenate([undersampled_majority, minority_indices])
        np.random.shuffle(balanced_indices)

        X_prepared = X[balanced_indices]
        y_prepared = y[balanced_indices]
        balance_applied = "undersample"

        logger.info(f"  -> Reduced from {len(y):,} to {len(y_prepared):,} samples")
        logger.info(f"  -> New distribution: {np.bincount(y_prepared)}")

    elif balance_method == "class_weight":
        logger.info("  Using class_weight='balanced' in model (no data resampling)")
        logger.info("  -> Model will automatically weight classes inversely to frequency")
        balance_applied = "class_weight"

    else:
        logger.info("  No resampling applied. Relying on class_weight='balanced' in model.")
        balance_applied = "class_weight"

    # Step 4: Compile preparation info
    preparation_info = {
        "original_samples": len(y),
        "prepared_samples": len(y_prepared),
        "balance_analysis": balance_info,
        "balance_method_applied": balance_applied,
        "data_quality": {
            "had_nan": has_nan,
            "had_inf": has_inf,
            "labels_valid": np.array_equal(unique_labels, np.array([0, 1])),
        },
    }

    logger.info("=== Data Preparation Complete ===")
    logger.info(f"  Prepared {len(y_prepared):,} samples for training")
    logger.info(f"  Balance handling: {balance_applied}")

    return X_prepared, y_prepared, preparation_info


def load_data(
    fingerprint_file: Path, metadata_file: Path
) -> Tuple[sparse.csr_matrix, pd.DataFrame, np.ndarray]:
    """Load fingerprints and metadata. Returns (X, df, y)."""
    if not fingerprint_file.exists():
        raise FileNotFoundError(f"Fingerprint file not found: {fingerprint_file}")

    if not metadata_file.exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_file}")

    logger.info("=== Loading and validating data ===")
    logger.info(f"Loading fingerprint data from {fingerprint_file}")
    X = sparse.load_npz(fingerprint_file)

    logger.info(f"Loading metadata from {metadata_file}")
    df = pd.read_csv(metadata_file)

    # Validate data consistency
    if X.shape[0] != len(df):
        raise ValueError(
            f"Fingerprint data ({X.shape[0]} samples) and metadata "
            f"({len(df)} samples) have different lengths"
        )

    # Validate required columns
    required_columns = ["class", "smiles"]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns in metadata: {missing_columns}")

    # Validate data sources according to main.pdf
    validate_data_sources(df)

    # Convert labels to binary (1 for endogenous, 0 for xenobiotic)
    y = df["class"].apply(lambda x: 1 if x == "endogenous" else 0).values

    logger.info(f"Loaded data successfully:")
    logger.info(f"  Samples: {X.shape[0]:,}")
    logger.info(f"  Features: {X.shape[1]:,}")
    logger.info(f"  Sparsity: {1.0 - (X.nnz / (X.shape[0] * X.shape[1])):.1%}")
    logger.info(f"  Class distribution: {np.bincount(y)} (0=xenobiotic, 1=endogenous)")

    return X, df, y


def enhanced_data_split(
    X: sparse.csr_matrix, df: pd.DataFrame, y: np.ndarray, config: Dict
) -> Tuple[sparse.csr_matrix, sparse.csr_matrix, np.ndarray, np.ndarray, dict]:
    """Split data using scaffold or random stratified split."""
    train_config = config.get("training", {})
    test_size = train_config.get("test_size", 0.2)
    random_state = train_config.get("random_state", 42)
    split_method = train_config.get("split_method", "scaffold")

    logger.info(f"Performing {split_method} split with test_size={test_size}")

    if split_method == "scaffold":
        train_df, test_df = scaffold_split(
            df, smiles_col="smiles", test_size=test_size, random_state=random_state
        )
        train_indices = train_df.index.values
        test_indices = test_df.index.values
    else:
        # Random split fallback
        from sklearn.model_selection import train_test_split

        train_indices, test_indices = train_test_split(
            np.arange(len(df)), test_size=test_size, stratify=y, random_state=random_state
        )

    X_train, X_test = X[train_indices], X[test_indices]
    y_train, y_test = y[train_indices], y[test_indices]

    # Validate and log class distributions (ensure both classes are counted)
    train_dist = np.bincount(y_train, minlength=2)  # Ensure at least 2 classes
    test_dist = np.bincount(y_test, minlength=2)  # Ensure at least 2 classes

    logger.info("Data split results:")
    logger.info(f"  Training set: {len(y_train):,} samples")
    logger.info(f"    Xenobiotic: {train_dist[0]:,} ({train_dist[0]/len(y_train)*100:.1f}%)")
    logger.info(f"    Endogenous: {train_dist[1]:,} ({train_dist[1]/len(y_train)*100:.1f}%)")

    logger.info(f"  Test set: {len(y_test):,} samples")
    logger.info(f"    Xenobiotic: {test_dist[0]:,} ({test_dist[0]/len(y_test)*100:.1f}%)")
    logger.info(f"    Endogenous: {test_dist[1]:,} ({test_dist[1]/len(y_test)*100:.1f}%)")

    # Warn if class distributions differ significantly
    train_ratio = train_dist[0] / train_dist.sum()
    test_ratio = test_dist[0] / test_dist.sum()
    if abs(train_ratio - test_ratio) > 0.1:
        logger.warning(
            f"WARNING: Class distribution differs significantly between train ({train_ratio:.1%}) "
            f"and test ({test_ratio:.1%}) sets"
        )
    else:
        logger.info("Class distributions are well-balanced between train and test sets")

    split_info = {
        "method": split_method,
        "test_size": test_size,
        "train_samples": len(y_train),
        "test_samples": len(y_test),
        "train_distribution": train_dist.tolist(),
        "test_distribution": test_dist.tolist(),
        "train_indices": train_indices.tolist(),
        "test_indices": test_indices.tolist(),
    }

    return X_train, X_test, y_train, y_test, split_info


def create_model(model_type: str, model_config: Dict, random_state: int = 42) -> Any:
    """Create model based on config. Supports random_forest and svm."""
    logger.info(f"Creating {model_type} model...")

    if model_type == "random_forest":
        # Avoid double-specifying n_jobs if present in model_config
        safe_config = dict(model_config)
        safe_config.pop("n_jobs", None)
        model = RandomForestClassifier(**safe_config, random_state=random_state, n_jobs=-1)
    elif model_type == "svm":
        model = SVC(
            **model_config,
            random_state=random_state,
            probability=True,  # Enable probability predictions
        )
    else:
        raise ValueError(
            f"Unsupported model type: {model_type}. " f"Supported types: ['random_forest', 'svm']"
        )

    logger.info(f"Model parameters: {model_config}")
    return model


def optimize_threshold(
    model: Any, X_train: sparse.csr_matrix, y_train: np.ndarray, cv_folds: int = 5
) -> float:
    """Find optimal threshold maximizing MCC using CV."""
    logger.info("Optimizing classification threshold (maximizing MCC)...")

    # Get out-of-fold probability predictions
    try:
        y_scores = cross_val_predict(
            model, X_train, y_train, cv=cv_folds, method="predict_proba", n_jobs=-1
        )[:, 1]
    except Exception as e:
        logger.warning(f"Could not perform CV for threshold optimization: {e}. Using default 0.5.")
        return 0.5

    thresholds = np.linspace(0.1, 0.9, 81)  # 0.1 to 0.9 steps of 0.01
    best_mcc = -1
    best_threshold = 0.5

    for thresh in thresholds:
        y_pred_thresh = (y_scores >= thresh).astype(int)
        mcc = matthews_corrcoef(y_train, y_pred_thresh)
        if mcc > best_mcc:
            best_mcc = mcc
            best_threshold = thresh

    logger.info(f"Optimal threshold found: {best_threshold:.4f} (CV MCC: {best_mcc:.4f})")
    return best_threshold


def train_model_with_cv(
    X_train: sparse.csr_matrix, y_train: np.ndarray, config: Dict
) -> Tuple[Any, Dict]:
    """Train model with cross-validation. Returns (model, training_info)."""
    train_config = config.get("training", {})
    model_type = train_config.get("model_type", "random_forest")
    model_config = train_config.get(model_type, {})
    random_state = train_config.get("random_state", 42)

    # Cross-validation configuration
    cv_config = train_config.get("cross_validation", {})
    cv_folds = cv_config.get("cv_folds", 5)
    scoring_metrics = cv_config.get("scoring", ["roc_auc", "precision", "recall", "f1"])

    # Hyperparameter tuning configuration
    hp_config = train_config.get("hyperparameter_tuning", {})
    hp_enabled = hp_config.get("enabled", False)

    logger.info(f"Training {model_type} model...")
    logger.info(f"  Training samples: {X_train.shape[0]:,}")
    logger.info(f"  Features: {X_train.shape[1]:,}")
    logger.info(f"  Cross-validation: {cv_folds}-fold CV")
    logger.info(f"  Hyperparameter tuning: {'enabled' if hp_enabled else 'disabled'}")

    training_info = {
        "model_type": model_type,
        "training_samples": X_train.shape[0],
        "features": X_train.shape[1],
        "cv_folds": cv_folds,
    }

    if hp_enabled and "param_grid" in hp_config:
        # Hyperparameter tuning with GridSearchCV
        logger.info("Performing hyperparameter optimization...")
        param_grid = hp_config["param_grid"]
        hp_cv_folds = min(hp_config.get("cv_folds", 3), 3)  # cap folds locally for speed

        base_model = create_model(model_type, {}, random_state)

        grid_search = GridSearchCV(
            base_model, param_grid, cv=hp_cv_folds, scoring="roc_auc", n_jobs=-1, verbose=1
        )

        grid_search.fit(X_train, y_train)
        model = grid_search.best_estimator_

        logger.info(f"Best hyperparameters: {grid_search.best_params_}")
        logger.info(f"Best CV score: {grid_search.best_score_:.4f}")

        training_info["hyperparameter_tuning"] = {
            "best_params": grid_search.best_params_,
            "best_score": grid_search.best_score_,
            "param_grid": param_grid,
        }
    else:
        # Standard training
        model = create_model(model_type, model_config, random_state)
        model.fit(X_train, y_train)

        training_info["model_params"] = model_config

    # Perform cross-validation
    logger.info("Performing cross-validation...")
    cv_results = {}
    for metric in scoring_metrics:
        if metric in ["roc_auc", "precision", "recall", "f1", "accuracy"]:
            scores = cross_val_score(model, X_train, y_train, cv=cv_folds, scoring=metric)
            cv_results[metric] = {
                "mean": scores.mean(),
                "std": scores.std(),
                "scores": scores.tolist(),
            }
            logger.info(f"  {metric.upper()}: {scores.mean():.4f} ± {scores.std():.4f}")

    training_info["cross_validation"] = cv_results

    # Optimize threshold
    optimal_threshold = optimize_threshold(model, X_train, y_train, cv_folds)
    training_info["optimal_threshold"] = optimal_threshold

    logger.info("Model training completed successfully")
    return model, training_info


def evaluate_model_comprehensive(
    model: Any,
    X_test: sparse.csr_matrix,
    y_test: np.ndarray,
    threshold: float = 0.5,
    X_train: Optional[sparse.csr_matrix] = None,
    skip_ad: bool = False,
) -> Dict[str, Any]:
    """Evaluate model with all metrics (ROC, PR, confusion matrix etc)."""
    logger.info(f"=== Performing comprehensive model evaluation (Threshold: {threshold:.4f}) ===")

    # Predictions
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    # Basic metrics
    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)
    pr_auc = average_precision_score(y_test, y_proba)

    # Classification report with robust handling for single-class edge cases
    unique_classes = np.unique(y_test)
    try:
        if unique_classes.size == 2:
            report = classification_report(
                y_test,
                y_pred,
                labels=[0, 1],
                target_names=["xenobiotic", "endogenous"],
                output_dict=True,
                zero_division=0,
            )
        else:
            # Build dynamic target names and labels for present class(es)
            present_labels = unique_classes.tolist()
            present_names = ["xenobiotic" if lbl == 0 else "endogenous" for lbl in present_labels]
            report = classification_report(
                y_test,
                y_pred,
                labels=present_labels,
                target_names=present_names,
                output_dict=True,
                zero_division=0,
            )
            # Ensure both keys exist for downstream code, fill missing with zeros
            if 0 not in present_labels:
                report["xenobiotic"] = {
                    "precision": 0.0,
                    "recall": 0.0,
                    "f1-score": 0.0,
                    "support": 0,
                }
            if 1 not in present_labels:
                report["endogenous"] = {
                    "precision": 0.0,
                    "recall": 0.0,
                    "f1-score": 0.0,
                    "support": 0,
                }
    except Exception as e:
        logger.warning(f"Classification report generation fallback due to error: {e}")
        # Minimal fallback report
        report = {
            "xenobiotic": {
                "precision": 0.0,
                "recall": 0.0,
                "f1-score": 0.0,
                "support": int((y_test == 0).sum()),
            },
            "endogenous": {
                "precision": 0.0,
                "recall": 0.0,
                "f1-score": 0.0,
                "support": int((y_test == 1).sum()),
            },
            "accuracy": float(accuracy),
        }

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    # Compute MCC early (tp = cm[1,1], etc.)
    try:
        tn, fp, fn, tp = cm.ravel()
        denom = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
        mcc = ((tp * tn) - (fp * fn)) / denom if denom else 0.0
    except Exception:
        mcc = 0.0

    # ROC and PR curves
    fpr, tpr, roc_thresholds = roc_curve(y_test, y_proba)
    precision, recall, pr_thresholds = precision_recall_curve(y_test, y_proba)

    # Feature importances (if available)
    feature_importances = None
    if hasattr(model, "feature_importances_"):
        feature_importances = model.feature_importances_.tolist()

    # Balanced accuracy
    balanced_accuracy = (
        report.get("endogenous", {}).get("recall", 0.0)
        + report.get("xenobiotic", {}).get("recall", 0.0)
    ) / 2
    logger.info(f"  Balanced Accuracy: {balanced_accuracy:.4f}")
    logger.info(f"  MCC: {mcc:.4f}")

    # Attach derived metrics to results before return
    results = {
        "accuracy": accuracy,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "balanced_accuracy": balanced_accuracy,  # added P3
        "mcc": mcc,  # added P3
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "roc_curve": {
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
            "thresholds": roc_thresholds.tolist(),
        },
        "pr_curve": {
            "precision": precision.tolist(),
            "recall": recall.tolist(),
            "thresholds": pr_thresholds.tolist(),
        },
        "feature_importances": feature_importances,
        "test_samples": len(y_test),
        "predictions": y_pred.tolist(),
        "probabilities": y_proba.tolist(),
    }

    # Detailed logging per class (main.pdf format)
    logger.info("Model evaluation results (main.pdf format):")
    logger.info(f"  Overall Accuracy: {accuracy:.4f}")
    logger.info(f"  ROC-AUC: {roc_auc:.4f}")
    logger.info(f"  PR-AUC: {pr_auc:.4f}")

    logger.info("Per-class metrics:")
    logger.info(f"  Endogenous (Class 1):")
    logger.info(f"    Precision: {report['endogenous']['precision']:.4f}")
    logger.info(f"    Recall: {report['endogenous']['recall']:.4f}")
    logger.info(f"    F1-Score: {report['endogenous']['f1-score']:.4f}")

    logger.info(f"  Xenobiotic (Class 0):")
    logger.info(f"    Precision: {report['xenobiotic']['precision']:.4f}")
    logger.info(f"    Recall: {report['xenobiotic']['recall']:.4f}")
    logger.info(f"    F1-Score: {report['xenobiotic']['f1-score']:.4f}")

    logger.info(f"  Balanced Accuracy: {balanced_accuracy:.4f}")
    logger.info(f"  MCC: {mcc:.4f}")

    # Applicability Domain (optional): compute distances to training set and inside/outside accuracies
    # NOTE: Cross-validation and data splitting are STRATIFIED in the current implementation.
    # Scaffold-based splits/CV are planned for future work but are NOT active now.
    if X_train is not None and not skip_ad:
        try:
            # Convert CSR rows to bit vectors
            from rdkit import DataStructs

            def to_bitvect_row(row: np.ndarray):
                bv = DataStructs.ExplicitBitVect(len(row))
                onbits = np.where(row > 0)[0].tolist()
                for idx in onbits:
                    bv.SetBit(int(idx))
                return bv

            train_bvs = [
                to_bitvect_row(X_train[i].toarray().ravel()) for i in range(X_train.shape[0])
            ]
            test_bvs = [to_bitvect_row(X_test[i].toarray().ravel()) for i in range(X_test.shape[0])]
            k = 5
            dists = []
            for tbv in test_bvs:
                sims = [DataStructs.TanimotoSimilarity(tbv, rbv) for rbv in train_bvs]
                topk = sorted(sims, reverse=True)[:k]
                mean_dist = float(np.mean([1.0 - s for s in topk]))
                dists.append(mean_dist)
            dists = np.array(dists)
            d_crit = float(np.percentile(dists, 95))
            inside_mask = dists <= d_crit
            outside_mask = ~inside_mask
            inside_acc = (
                float((y_pred[inside_mask] == y_test[inside_mask]).mean() * 100)
                if inside_mask.any()
                else 0.0
            )
            outside_acc = (
                float((y_pred[outside_mask] == y_test[outside_mask]).mean() * 100)
                if outside_mask.any()
                else 0.0
            )
            results.setdefault("training", {})
            results["training"].setdefault("applicability_domain", {})
            results["training"]["applicability_domain"].update(
                {
                    "d_crit": round(d_crit, 3),
                    "coverage_percent": round(inside_mask.mean() * 100, 1),
                    "inside_accuracy_percent": round(inside_acc, 1),
                    "outside_accuracy_percent": round(outside_acc, 1),
                }
            )
        except Exception as e:
            logger.warning(f"AD computation skipped due to error: {e}")
    return results


def create_visualizations(results: Dict[str, Any], output_dir: Path, config: Dict) -> None:
    """Create ROC, PR, confusion matrix plots."""
    plots_config = config.get("visualization", {}).get("plots", {})
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Set up plotting style
    plt.style.use("seaborn-v0_8-whitegrid")
    sns.set_palette("husl")

    # ROC Curve
    if plots_config.get("roc_curves", {}).get("enabled", True):
        plt.figure(figsize=(8, 6))
        plt.plot(
            results["roc_curve"]["fpr"],
            results["roc_curve"]["tpr"],
            linewidth=2,
            label=f"ROC AUC = {results['roc_auc']:.4f}",
        )
        plt.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Random Classifier")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve - Endogenous vs Xenobiotic Classification")
        plt.legend()
        plt.grid(True, alpha=0.3)

        save_format = plots_config.get("roc_curves", {}).get("save_format", "png")
        roc_path = plots_dir / f"roc_curve.{save_format}"
        plt.savefig(roc_path, dpi=300, bbox_inches="tight")
        plt.close()
        logger.info(f"Saved ROC curve to {roc_path}")

    # Precision-Recall Curve
    if plots_config.get("pr_curves", {}).get("enabled", True):
        plt.figure(figsize=(8, 6))
        plt.plot(
            results["pr_curve"]["recall"],
            results["pr_curve"]["precision"],
            linewidth=2,
            label=f"PR AUC = {results['pr_auc']:.4f}",
        )
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("Precision-Recall Curve - Endogenous vs Xenobiotic Classification")
        plt.legend()
        plt.grid(True, alpha=0.3)

        pr_path = plots_dir / f"precision_recall_curve.png"
        plt.savefig(pr_path, dpi=300, bbox_inches="tight")
        plt.close()
        logger.info(f"Saved PR curve to {pr_path}")

    # Confusion Matrix
    plt.figure(figsize=(8, 6))
    cm = np.array(results["confusion_matrix"])
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Xenobiotic", "Endogenous"],
        yticklabels=["Xenobiotic", "Endogenous"],
    )
    plt.title("Confusion Matrix")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")

    cm_path = plots_dir / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved confusion matrix to {cm_path}")

    # Feature Importances (if available)
    if results["feature_importances"] is not None and plots_config.get(
        "feature_importance", {}
    ).get("enabled", True):

        importances = np.array(results["feature_importances"])
        top_n = plots_config.get("feature_importance", {}).get("top_n", 20)

        # Get top features
        top_indices = np.argsort(importances)[-top_n:]
        top_importances = importances[top_indices]

        plt.figure(figsize=(10, 6))
        plt.barh(range(len(top_importances)), top_importances)
        plt.xlabel("Feature Importance")
        plt.ylabel("Feature Index")
        plt.title(f"Top {top_n} Feature Importances")
        plt.grid(True, alpha=0.3)

        fi_path = plots_dir / "feature_importance.png"
        plt.savefig(fi_path, dpi=300, bbox_inches="tight")
        plt.close()
        logger.info(f"Saved feature importance plot to {fi_path}")


def save_comprehensive_results(
    model: Any,
    results: Dict[str, Any],
    training_info: Dict[str, Any],
    split_info: Dict[str, Any],
    output_dir: Path,
    preparation_info: Dict[str, Any] = None,
) -> None:
    """Save model, results and summary files."""
    results_dir = output_dir / "models"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Save model
    model_path = results_dir / "random_forest_model.pkl"
    joblib.dump(model, model_path)
    logger.info(f"Saved model to {model_path}")

    # Save classification report as CSV
    report_df = pd.DataFrame(results["classification_report"]).transpose()
    report_path = results_dir / "classification_report.csv"
    report_df.to_csv(report_path)
    logger.info(f"Saved classification report to {report_path}")

    # Save confusion matrix
    cm_path = results_dir / "confusion_matrix.npy"
    np.save(cm_path, np.array(results["confusion_matrix"]))
    logger.info(f"Saved confusion matrix to {cm_path}")

    # Save comprehensive results as JSON
    combined_results = {
        "evaluation": results,
        "training": training_info,
        "data_split": split_info,
        "data_preparation": preparation_info if preparation_info else {},
        "model_type": training_info.get("model_type", "random_forest"),
    }
    # Ensure derived metrics present (in case of legacy runs)
    if "balanced_accuracy" not in combined_results["evaluation"]:
        try:
            rep = combined_results["evaluation"]["classification_report"]
            combined_results["evaluation"]["balanced_accuracy"] = (
                rep["endogenous"]["recall"] + rep["xenobiotic"]["recall"]
            ) / 2
        except Exception:
            pass
    if "mcc" not in combined_results["evaluation"]:
        try:
            cm_local = combined_results["evaluation"]["confusion_matrix"]
            tn, fp, fn, tp = cm_local[0][0], cm_local[0][1], cm_local[1][0], cm_local[1][1]
            denom = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
            combined_results["evaluation"]["mcc"] = (
                ((tp * tn) - (fp * fn)) / denom if denom else 0.0
            )
        except Exception:
            pass

    results_path = results_dir / "evaluation_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(combined_results, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)
    logger.info(f"Saved detailed results to {results_path}")

    # Save main.pdf-style summary metrics
    # Extract class balance info if available
    balance_info = {}
    if preparation_info and "balance_analysis" in preparation_info:
        ba = preparation_info["balance_analysis"]
        balance_info = {
            "imbalance_ratio": round(ba.get("imbalance_ratio", 1.0), 2),
            "is_balanced": ba.get("is_balanced", True),
            "endogenous_count": ba.get("class_counts", {}).get(1, 0),
            "xenobiotic_count": ba.get("class_counts", {}).get(0, 0),
            "endogenous_percent": round(ba.get("class_percentages", {}).get(1, 50), 1),
            "xenobiotic_percent": round(ba.get("class_percentages", {}).get(0, 50), 1),
            "balance_method": preparation_info.get("balance_method_applied", "class_weight"),
        }

    summary = {
        "model_performance": {
            "accuracy": results["accuracy"],
            "roc_auc": results["roc_auc"],
            "pr_auc": results["pr_auc"],
            "balanced_accuracy": results.get("balanced_accuracy"),
            "mcc": results.get("mcc"),
        },
        "endogenous_metrics": {
            "precision": results["classification_report"]["endogenous"]["precision"],
            "recall": results["classification_report"]["endogenous"]["recall"],
            "f1_score": results["classification_report"]["endogenous"]["f1-score"],
            "support": results["classification_report"]["endogenous"]["support"],
        },
        "xenobiotic_metrics": {
            "precision": results["classification_report"]["xenobiotic"]["precision"],
            "recall": results["classification_report"]["xenobiotic"]["recall"],
            "f1_score": results["classification_report"]["xenobiotic"]["f1-score"],
            "support": results["classification_report"]["xenobiotic"]["support"],
        },
        "data_info": {
            "training_samples": training_info["training_samples"],
            "test_samples": results["test_samples"],
            "features": training_info["features"],
            "split_method": split_info.get("method", "scaffold"),
        },
        "class_balance": balance_info,
        "model_info": {
            "model_type": training_info["model_type"],
            "cross_validation": training_info.get("cross_validation", {}),
            "hyperparameter_tuning": training_info.get("hyperparameter_tuning", "disabled"),
            "class_weight": "balanced",  # Document that we use balanced weights
        },
    }

    summary_path = results_dir / "model_summary.yaml"
    with open(summary_path, "w", encoding="utf-8") as f:
        yaml.dump(summary, f, indent=2, default_flow_style=False)
    logger.info(f"Saved model summary to {summary_path}")


def validate_checkpoint_data(split_data: Dict) -> bool:
    """Check if checkpoint data is valid and consistent."""
    required_keys = ["X_train", "X_test", "y_train", "y_test"]

    # Check if all required keys exist
    if not all(key in split_data for key in required_keys):
        logger.warning("Checkpoint missing required keys")
        return False

    # Check data consistency
    try:
        X_train, X_test = split_data["X_train"], split_data["X_test"]
        y_train, y_test = split_data["y_train"], split_data["y_test"]

        if X_train.shape[0] != len(y_train):
            logger.warning("Training data shape mismatch in checkpoint")
            return False

        if X_test.shape[0] != len(y_test):
            logger.warning("Test data shape mismatch in checkpoint")
            return False

        if X_train.shape[1] != X_test.shape[1]:
            logger.warning("Feature dimension mismatch in checkpoint")
            return False

        logger.info("Checkpoint data validation passed")
        return True

    except Exception as e:
        logger.warning(f"Checkpoint validation failed: {e}")
        return False


def main(
    fingerprint_file: Path,
    metadata_file: Path,
    output_dir: Path,
    config_path: Path,
    force: bool,
    skip_ad: bool = False,
    recompute_metrics: bool = False,
) -> None:
    """Main training pipline function."""
    try:
        # Load and validate configuration
        config = load_config(config_path)

        # Set up checkpoint management
        checkpoint_dir = output_dir / "checkpoints"
        checkpoint_manager = CheckpointManager(checkpoint_dir)

        if force:
            logger.info("Force flag is set. Clearing all previous checkpoints.")
            checkpoint_manager.clear_checkpoints()

        # --- Stage 1: Load and Validate Data ---
        logger.info("=== Stage 1: Loading and validating data ===")
        X, df, y = load_data(fingerprint_file, metadata_file)

        # --- Stage 1.5: Data Preparation and Balance Analysis ---
        logger.info("=== Stage 1.5: Preparing data for training ===")
        X, y, preparation_info = prepare_training_data(X, y, config)

        # Log balance summary
        balance_info = preparation_info["balance_analysis"]
        logger.info("Class Balance Summary:")
        logger.info(f"  Imbalance ratio: {balance_info['imbalance_ratio']:.2f}:1")
        logger.info(f"  Balance status: {'BALANCED' if balance_info['is_balanced'] else 'IMBALANCED'}")
        logger.info(f"  Handling method: {preparation_info['balance_method_applied']}")

        # --- Stage 2: Enhanced Data Splitting ---
        split_data = checkpoint_manager.load_checkpoint("data_split")

        if split_data is None or not validate_checkpoint_data(split_data):
            logger.info("=== Stage 2: Performing enhanced data split ===")

            X_train, X_test, y_train, y_test, split_info = enhanced_data_split(X, df, y, config)

            split_data = {
                "X_train": X_train,
                "X_test": X_test,
                "y_train": y_train,
                "y_test": y_test,
                "split_info": split_info,
            }
            checkpoint_manager.create_checkpoint("data_split", split_data)
        else:
            logger.info("=== Stage 2: Loaded validated data split from checkpoint ===")
            X_train = split_data["X_train"]
            X_test = split_data["X_test"]
            y_train = split_data["y_train"]
            y_test = split_data["y_test"]
            split_info = split_data.get("split_info", {})

        # --- Stage 3: Enhanced Model Training with CV ---
        model_data = checkpoint_manager.load_checkpoint("trained_model")

        if model_data is None:
            logger.info("=== Stage 3: Training model with cross-validation ===")
            model, training_info = train_model_with_cv(X_train, y_train, config)

            model_data = {"model": model, "training_info": training_info}
            checkpoint_manager.create_checkpoint("trained_model", model_data)
        else:
            logger.info("=== Stage 3: Loaded trained model from checkpoint ===")
            model = model_data["model"]
            training_info = model_data.get("training_info", {})

        # --- Stage 4: Comprehensive Model Evaluation ---
        eval_data = None if recompute_metrics else checkpoint_manager.load_checkpoint("evaluation")

        if eval_data is None:
            logger.info("=== Stage 4: Performing comprehensive evaluation ===")
            if skip_ad:
                logger.info("  (Skipping Applicability Domain calculation - use --recompute-metrics to include)")
            optimal_threshold = training_info.get("optimal_threshold", 0.5)
            results = evaluate_model_comprehensive(
                model, X_test, y_test, threshold=optimal_threshold, X_train=X_train, skip_ad=skip_ad
            )
            checkpoint_manager.create_checkpoint("evaluation", {"results": results})
        else:
            logger.info("=== Stage 4: Loaded evaluation results from checkpoint ===")
            logger.info("  (Use --recompute-metrics to force recalculation)")
            results = eval_data["results"]

        # --- Stage 5: Create Visualizations ---
        logger.info("=== Stage 5: Creating result visualizations ===")
        create_visualizations(results, output_dir, config)

        # --- Stage 6: Save Comprehensive Results ---
        logger.info("=== Stage 6: Saving comprehensive results ===")
        save_comprehensive_results(
            model, results, training_info, split_info, output_dir, preparation_info
        )

        # --- Final Summary ---
        logger.info("=" * 60)
        logger.info("TRAINING PIPELINE SUMMARY (main.pdf format)")
        logger.info("=" * 60)
        logger.info(f"Data Processing:")
        logger.info(f"  Training samples: {X_train.shape[0]:,}")
        logger.info(f"  Test samples: {X_test.shape[0]:,}")
        logger.info(f"  Features: {X_train.shape[1]:,}")
        logger.info(f"  Split method: {split_info.get('method', 'scaffold')}")

        logger.info(f"Model Performance:")
        logger.info(f"  ROC-AUC: {results['roc_auc']:.4f}")
        logger.info(f"  PR-AUC: {results['pr_auc']:.4f}")
        logger.info(f"  Accuracy: {results['accuracy']:.4f}")
        logger.info(
            f"  Balanced Accuracy: {(results['classification_report']['endogenous']['recall'] + results['classification_report']['xenobiotic']['recall']) / 2:.4f}"
        )
        logger.info(f"  MCC: {results.get('mcc', 0.0):.4f}")

        logger.info(f"Files Created:")
        logger.info(f"  Model: results/models/random_forest_model.pkl")
        logger.info(f"  Results: results/models/evaluation_results.json")
        logger.info(f"  Summary: results/models/model_summary.yaml")
        logger.info(f"  Plots: results/plots/ (ROC, PR, confusion matrix)")

        logger.info("Model training pipeline completed successfully!")
        logger.info("Ready for prediction and visualization stages")

    except Exception as e:
        logger.error(f"Training pipeline failed: {e}")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Endo-Xeno Model Training Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  python step03_train.py

  # With custom paths
  python step03_train.py --fingerprint-file data/fingerprints.npz --metadata-file data/metadata.csv

  # Force regeneration
  python step03_train.py --force

  # With custom configuration
  python step03_train.py --config-path config/custom_config.yaml

  # Skip training, only recompute metrics (model loaded from checkpoint)
  python step03_train.py --recompute-metrics

  # Fast run: skip expensive Applicability Domain calculation
  python step03_train.py --skip-ad

  # Resume from checkpoint (default behavior - model and metrics loaded if available)
  python step03_train.py
        """,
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
        "--output-dir",
        type=Path,
        default="results",
        help="Directory to save the trained model and evaluation results",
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
        "--skip-ad",
        action="store_true",
        help="Skip expensive Applicability Domain calculation (speeds up evaluation significantly)",
    )
    parser.add_argument(
        "--recompute-metrics",
        action="store_true",
        help="Force recalculation of evaluation metrics (ignores evaluation checkpoint)",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Set the logging level",
    )

    args = parser.parse_args()

    # Set up logging
    setup_logging(log_level=args.log_level)

    try:
        main(
            args.fingerprint_file,
            args.metadata_file,
            args.output_dir,
            args.config_path,
            args.force,
            args.skip_ad,
            args.recompute_metrics,
        )
    except Exception as e:
        logger.error(f"Training pipeline execution failed: {e}")
        exit(1)
