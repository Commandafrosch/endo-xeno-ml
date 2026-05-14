"""
Visualization toolkit for molecular classification analysis.

This module provides comprehensive visualization functions for analyzing
molecular classification results, including data exploration plots,
model performance visualizations, and chemical space analysis.
"""

import logging
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from rdkit import Chem
from rdkit.Chem import Descriptors
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from utils import setup_logging

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

# Color scheme for consistent plotting
COLOR_SCHEME = {
    "endogenous": "#2E7D32",  # Green for endogenous molecules
    "xenobiotic": "#C62828",  # Red for xenobiotic molecules
    "primary": "#1565C0",  # Blue for primary elements
    "secondary": "#424242",  # Gray for secondary elements
    "accent": "#FF6F00",  # Orange for highlights
    "background": "#F5F5F5",  # Light gray for background
    "correct": "#4CAF50",  # Green for correct predictions
    "incorrect": "#F44336",  # Red for incorrect predictions
    "uncertain": "#FF9800",  # Orange for uncertain predictions
}

# Configure matplotlib for consistent plots
plt.style.use("default")
plt.rcParams.update(
    {
        "figure.figsize": (12, 8),
        "figure.dpi": 100,
        "font.size": 12,
        "axes.labelsize": 12,
        "axes.titlesize": 14,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 11,
        "figure.titlesize": 16,
    }
)


def setup_plotting_style(config: Optional[Dict] = None) -> None:
    """
    Set up consistent plotting style.

    Args:
        config: Optional configuration dictionary.
    """
    if config and "visualization" in config:
        viz_config = config["visualization"]
        plt.rcParams.update(
            {
                "figure.figsize": tuple(viz_config.get("figure_size", [12, 8])),
                "figure.dpi": viz_config.get("dpi", 100),
                "font.size": viz_config.get("font_size", 12),
            }
        )

    logger.info("Plotting style configured")


def plot_class_distribution(
    df: pd.DataFrame, output_path: Optional[Path] = None, title: str = "Class Distribution"
) -> None:
    """
    Plot the distribution of molecular classes.

    Args:
        df: DataFrame with 'class' column.
        output_path: Optional path to save the plot.
        title: Plot title.
    """
    plt.figure(figsize=(10, 6))

    # Count classes
    class_counts = df["class"].value_counts()
    colors = [
        COLOR_SCHEME["endogenous"] if cls == "endogenous" else COLOR_SCHEME["xenobiotic"]
        for cls in class_counts.index
    ]

    # Create bar plot
    bars = plt.bar(class_counts.index, class_counts.values, color=colors, alpha=0.8)

    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + height * 0.01,
            f"{int(height):,}",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    plt.title(title, fontsize=16, fontweight="bold")
    plt.xlabel("Molecular Class", fontsize=12)
    plt.ylabel("Number of Molecules", fontsize=12)
    plt.grid(axis="y", alpha=0.3)

    # Add percentage labels
    total = class_counts.sum()
    for i, (cls, count) in enumerate(class_counts.items()):
        percentage = (count / total) * 100
        plt.text(
            i,
            count / 2,
            f"{percentage:.1f}%",
            ha="center",
            va="center",
            fontweight="bold",
            color="white",
            fontsize=14,
        )

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        logger.info(f"Class distribution plot saved to {output_path}")

    plt.show()


def plot_descriptor_distributions(
    df: pd.DataFrame, descriptors: List[str], output_path: Optional[Path] = None
) -> None:
    """
    Plot distributions of molecular descriptors by class.

    Args:
        df: DataFrame with descriptor columns and 'class' column.
        descriptors: List of descriptor column names to plot.
        output_path: Optional path to save the plot.
    """
    # Filter descriptors that exist in the DataFrame
    available_descriptors = [desc for desc in descriptors if desc in df.columns]

    if not available_descriptors:
        logger.warning("No specified descriptors found in DataFrame")
        return

    n_descriptors = len(available_descriptors)
    n_cols = min(3, n_descriptors)
    n_rows = (n_descriptors + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
    if n_descriptors == 1:
        axes = [axes]
    elif n_rows == 1:
        axes = [axes] if n_cols == 1 else axes
    else:
        axes = axes.flatten()

    for i, descriptor in enumerate(available_descriptors):
        ax = axes[i] if n_descriptors > 1 else axes[0]

        # Plot distributions for each class
        for class_name in df["class"].unique():
            class_data = df[df["class"] == class_name][descriptor].dropna()
            color = COLOR_SCHEME.get(class_name, COLOR_SCHEME["primary"])

            ax.hist(class_data, bins=30, alpha=0.7, label=class_name, color=color, density=True)

        ax.set_xlabel(descriptor)
        ax.set_ylabel("Density")
        ax.set_title(f"Distribution of {descriptor}")
        ax.legend()
        ax.grid(alpha=0.3)

    # Hide extra subplots
    for i in range(n_descriptors, len(axes)):
        axes[i].set_visible(False)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        logger.info(f"Descriptor distributions plot saved to {output_path}")

    plt.show()


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str] = ["Xenobiotic", "Endogenous"],
    output_path: Optional[Path] = None,
) -> None:
    """
    Plot confusion matrix.

    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        class_names: Names of the classes.
        output_path: Optional path to save the plot.
    """
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        square=True,
        cbar_kws={"shrink": 0.8},
    )

    plt.title("Confusion Matrix", fontsize=16, fontweight="bold")
    plt.xlabel("Predicted Label", fontsize=12)
    plt.ylabel("True Label", fontsize=12)

    # Add accuracy information
    accuracy = np.trace(cm) / np.sum(cm)
    plt.figtext(
        0.5, 0.02, f"Overall Accuracy: {accuracy:.3f}", ha="center", fontsize=12, fontweight="bold"
    )

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        logger.info(f"Confusion matrix plot saved to {output_path}")

    plt.show()


def plot_roc_pr_curves(
    y_true: np.ndarray, y_proba: np.ndarray, output_path: Optional[Path] = None
) -> None:
    """
    Plot ROC and Precision-Recall curves.

    Args:
        y_true: True labels.
        y_proba: Predicted probabilities.
        output_path: Optional path to save the plot.
    """
    # Calculate ROC curve
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = np.trapz(tpr, fpr)

    # Calculate PR curve
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    pr_auc = np.trapz(precision, recall)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # ROC Curve
    ax1.plot(
        fpr, tpr, color=COLOR_SCHEME["primary"], linewidth=2, label=f"ROC (AUC = {roc_auc:.3f})"
    )
    ax1.plot([0, 1], [0, 1], "k--", alpha=0.6, linewidth=1)
    ax1.set_xlim([0.0, 1.0])
    ax1.set_ylim([0.0, 1.05])
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.set_title("ROC Curve")
    ax1.legend(loc="lower right")
    ax1.grid(alpha=0.3)

    # Precision-Recall Curve
    ax2.plot(
        recall,
        precision,
        color=COLOR_SCHEME["accent"],
        linewidth=2,
        label=f"PR (AUC = {pr_auc:.3f})",
    )
    ax2.set_xlim([0.0, 1.0])
    ax2.set_ylim([0.0, 1.05])
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title("Precision-Recall Curve")
    ax2.legend(loc="lower left")
    ax2.grid(alpha=0.3)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        logger.info(f"ROC and PR curves saved to {output_path}")

    plt.show()


def plot_feature_importance(
    model,
    feature_names: Optional[List[str]] = None,
    top_n: int = 20,
    output_path: Optional[Path] = None,
) -> None:
    """
    Plot feature importance from a trained model.

    Args:
        model: Trained model with feature_importances_ attribute.
        feature_names: Names of features.
        top_n: Number of top features to plot.
        output_path: Optional path to save the plot.
    """
    if not hasattr(model, "feature_importances_"):
        logger.warning("Model does not have feature_importances_ attribute")
        return

    importances = model.feature_importances_

    if feature_names is None:
        feature_names = [f"Feature_{i}" for i in range(len(importances))]

    # Get top features
    indices = np.argsort(importances)[::-1][:top_n]
    top_importances = importances[indices]
    top_names = [feature_names[i] for i in indices]

    plt.figure(figsize=(12, 8))
    bars = plt.barh(
        range(len(top_importances)), top_importances, color=COLOR_SCHEME["primary"], alpha=0.8
    )

    plt.yticks(range(len(top_importances)), top_names)
    plt.xlabel("Feature Importance")
    plt.title(f"Top {top_n} Feature Importances")
    plt.gca().invert_yaxis()
    plt.grid(axis="x", alpha=0.3)

    # Add value labels
    for i, bar in enumerate(bars):
        width = bar.get_width()
        plt.text(
            width + width * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{width:.4f}",
            ha="left",
            va="center",
        )

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        logger.info(f"Feature importance plot saved to {output_path}")

    plt.show()


def plot_2d_embedding(
    X: np.ndarray, y: np.ndarray, method: str = "PCA", output_path: Optional[Path] = None
) -> None:
    """
    Plot 2D embedding of high-dimensional data.

    Args:
        X: High-dimensional data.
        y: Labels.
        method: Dimensionality reduction method ('PCA', 'TSNE').
        output_path: Optional path to save the plot.
    """
    # Reduce dimensionality
    if method == "PCA":
        reducer = PCA(n_components=2, random_state=42)
        X_2d = reducer.fit_transform(X.toarray() if hasattr(X, "toarray") else X)
        title = f"PCA Embedding (explained variance: {reducer.explained_variance_ratio_.sum():.1%})"
    elif method == "TSNE":
        # For t-SNE, first reduce to 50 dimensions if data is very high-dimensional
        if X.shape[1] > 50:
            pca = PCA(n_components=50, random_state=42)
            X_reduced = pca.fit_transform(X.toarray() if hasattr(X, "toarray") else X)
        else:
            X_reduced = X.toarray() if hasattr(X, "toarray") else X

        reducer = TSNE(n_components=2, random_state=42, perplexity=30)
        X_2d = reducer.fit_transform(X_reduced)
        title = "t-SNE Embedding"
    else:
        raise ValueError(f"Unsupported method: {method}")

    # Create plot
    plt.figure(figsize=(12, 10))

    # Plot each class
    for class_value in np.unique(y):
        mask = y == class_value
        class_name = "endogenous" if class_value == 1 else "xenobiotic"
        color = COLOR_SCHEME[class_name]

        plt.scatter(X_2d[mask, 0], X_2d[mask, 1], c=color, label=class_name, alpha=0.6, s=20)

    plt.xlabel(f"{method} Component 1")
    plt.ylabel(f"{method} Component 2")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        logger.info(f"{method} embedding plot saved to {output_path}")

    plt.show()


def calculate_molecular_properties(smiles_list: List[str]) -> pd.DataFrame:
    """
    Calculate basic molecular properties for a list of SMILES.

    Args:
        smiles_list: List of SMILES strings.

    Returns:
        DataFrame with molecular properties.
    """
    properties = []

    for smiles in smiles_list:
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                props = {
                    "smiles": smiles,
                    "molecular_weight": Descriptors.MolWt(mol),
                    "logp": Descriptors.MolLogP(mol),
                    "tpsa": Descriptors.TPSA(mol),
                    "hbd": Descriptors.NumHDonors(mol),
                    "hba": Descriptors.NumHAcceptors(mol),
                    "rotatable_bonds": Descriptors.NumRotatableBonds(mol),
                    "aromatic_rings": Descriptors.NumAromaticRings(mol),
                }
                properties.append(props)
        except Exception as e:
            logger.debug(f"Failed to calculate properties for {smiles}: {e}")

    return pd.DataFrame(properties)


def create_comprehensive_report(df: pd.DataFrame, model_results: Dict, output_dir: Path) -> None:
    """
    Create a comprehensive visualization report.

    Args:
        df: DataFrame with molecular data.
        model_results: Dictionary with model evaluation results.
        output_dir: Directory to save plots.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Creating comprehensive visualization report...")

    # 1. Class distribution
    plot_class_distribution(df, output_dir / "class_distribution.png")

    # 2. Molecular properties if SMILES column exists
    if "smiles" in df.columns:
        logger.info("Calculating molecular properties...")
        props_df = calculate_molecular_properties(df["smiles"].tolist())

        if not props_df.empty:
            # Merge with original data
            df_with_props = df.merge(props_df, on="smiles", how="inner")

            # Plot property distributions
            property_cols = ["molecular_weight", "logp", "tpsa", "hbd", "hba"]
            plot_descriptor_distributions(
                df_with_props, property_cols, output_dir / "molecular_properties.png"
            )

    # 3. Model performance plots if results provided
    if model_results:
        if "confusion_matrix" in model_results:
            cm = np.array(model_results["confusion_matrix"])
            # Note: This requires actual prediction data for proper plotting
            logger.info("Model results provided but plotting requires actual prediction data")

    logger.info(f"Visualization report saved to {output_dir}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Molecular Classification Visualization")
    parser.add_argument("--data-file", type=Path, required=True, help="Path to data CSV file")
    parser.add_argument("--output-dir", type=Path, default="plots", help="Directory to save plots")
    parser.add_argument("--log-level", default="INFO", help="Logging level")

    args = parser.parse_args()

    setup_logging(log_level=args.log_level)

    try:
        df = pd.read_csv(args.data_file)
        create_comprehensive_report(df, {}, args.output_dir)
    except Exception as e:
        logger.error(f"Visualization failed: {e}")
        exit(1)
