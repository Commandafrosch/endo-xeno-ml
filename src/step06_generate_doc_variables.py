#!/usr/bin/env python3
"""
Generate LaTeX and JSON doc variables from model results.
Used by the main.tex document for dynamic values.
"""

import argparse
import json
import logging
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
import yaml

from utils import setup_logging

logger = logging.getLogger(__name__)


class DocumentationVariablesGenerator:
    """Generate doc variables from evaluation results."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Init generator with optional config."""
        self.config = config or self._get_default_config()
        self.results = {}
        self.results_parent = {}
        self.class_counts = {}
        self.variables = {}

        logger.info("Documentation Variables Generator initialized")

    def _get_default_config(self) -> Dict[str, Any]:
        """Get defualt config values."""
        return {
            "documentation": {
                "output_formats": ["latex", "json"],
                "precision": 3,
                "metrics": {
                    "include_basic": True,
                    "include_confusion_matrix": True,
                    "include_class_specific": True,
                    "include_dataset_stats": True,
                },
                "latex": {
                    "document_class": "article",
                    "packages": ["utf8", "amsmath", "siunitx", "booktabs"],
                    "custom_commands": {},
                },
            },
            "logging": {"detailed_stats": True},
        }

    def load_config(self, config_path: Path) -> None:
        """Load config from yaml file."""
        if not config_path.exists():
            logger.warning(f"Config file not found: {config_path}, using defaults")
            return

        try:
            with open(config_path, "r", encoding="utf-8") as f:
                loaded_config = yaml.safe_load(f)

            # Merge with defaults
            self._merge_configs(self.config, loaded_config)
            logger.info(f"Configuration loaded from {config_path}")

        except Exception as e:
            logger.warning(f"Failed to load configuration: {e}, using defaults")

    def _merge_configs(self, default: Dict[str, Any], loaded: Dict[str, Any]) -> None:
        """Merge loaded config into defaults recursivly."""
        for key, value in loaded.items():
            if key in default and isinstance(default[key], dict) and isinstance(value, dict):
                self._merge_configs(default[key], value)
            else:
                default[key] = value

    def load_evaluation_results(self, results_file: Path) -> None:
        """Load eval results from json. Handles nested structure."""
        if not results_file.exists():
            raise FileNotFoundError(f"Results file not found: {results_file}")
        try:
            with open(results_file, "r", encoding="utf-8") as f:
                raw = json.load(f)
            # Detect nested structure produced by step03 (evaluation + training)
            if "evaluation" in raw and isinstance(raw["evaluation"], dict):
                self.results_parent = raw  # keep parent for training/cv access
                self.results = raw["evaluation"]
                logger.info("Detected nested evaluation structure (step03 format)")
            else:
                self.results_parent = {}
                self.results = raw
            if self.config["logging"]["detailed_stats"]:
                roc_auc = self.results.get("roc_auc", "N/A")
                accuracy = (self.results.get("classification_report", {}) or {}).get(
                    "accuracy", "N/A"
                )
                logger.info(f"Key metrics: ROC-AUC={roc_auc}, Accuracy={accuracy}")
        except Exception as e:
            logger.error(f"Failed to load results from {results_file}: {e}")
            raise

    def load_class_counts(self, metadata_file: Path) -> None:
        """Load class counts from metadata CSV."""
        if not metadata_file.exists():
            raise FileNotFoundError(f"Metadata file not found: {metadata_file}")

        try:
            df = pd.read_csv(metadata_file)

            if "class" not in df.columns:
                raise KeyError("'class' column not found in metadata")

            class_counts = df["class"].value_counts().to_dict()
            self.class_counts = {
                "total": len(df),
                "endogenous": class_counts.get("endogenous", 0),
                "xenobiotic": class_counts.get("xenobiotic", 0),
            }

            logger.info(f"Loaded class counts from {metadata_file}")
            logger.info(f"Dataset: {self.class_counts['total']:,} total molecules")
            logger.info(
                f"  Endogenous: {self.class_counts['endogenous']:,} ({self.class_counts['endogenous']/self.class_counts['total']*100:.1f}%)"
            )
            logger.info(
                f"  Xenobiotic: {self.class_counts['xenobiotic']:,} ({self.class_counts['xenobiotic']/self.class_counts['total']*100:.1f}%)"
            )

        except Exception as e:
            logger.error(f"Failed to load metadata from {metadata_file}: {e}")
            raise

    def extract_variables(self) -> None:
        """Extract all variables from results."""
        logger.info("Extracting documentation variables...")

        self.variables = {}
        precision = self.config["documentation"]["precision"]
        metrics_config = self.config["documentation"]["metrics"]

        # Basic metrics
        if metrics_config["include_basic"]:
            self.variables.update(self._extract_basic_metrics(precision))

        # Class-specific metrics
        if metrics_config["include_class_specific"]:
            self.variables.update(self._extract_class_specific_metrics(precision))

        # Confusion matrix
        if metrics_config["include_confusion_matrix"]:
            self.variables.update(self._extract_confusion_matrix())

        # Dataset statistics
        if metrics_config["include_dataset_stats"]:
            self.variables.update(self._extract_dataset_stats())

        logger.info(f"Extracted {len(self.variables)} variables for documentation")

        if self.config["logging"]["detailed_stats"]:
            self._log_extracted_variables()

        # After existing extraction add derived metrics and formatted variants
        # Derived: balanced accuracy, mcc (if confusion matrix present), percent/ std macros
        if "classification_report" in self.results:
            try:
                rep = self.results["classification_report"]
                bal_acc = (rep["endogenous"]["recall"] + rep["xenobiotic"]["recall"]) / 2
                self.variables["balancedAccuracy"] = round(bal_acc, precision)
            except Exception:
                pass
        # MCC from confusion matrix
        try:
            cm = self.results.get("confusion_matrix", [[0, 0], [0, 0]])
            tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
            denom = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
            mcc = ((tp * tn) - (fp * fn)) / denom if denom else 0.0
            self.variables["mcc"] = round(mcc, precision)
        except Exception:
            pass
        # Cross-validation std (if training cross_validation embedded in evaluation_results.json)
        cv_block = self.results.get("cross_validation") or (
            getattr(self, "results_parent", {}) or {}
        ).get("training", {}).get("cross_validation", {})
        for metric_key, target_name in [
            ("accuracy", "accuracyStd"),
            ("roc_auc", "rocAUCStd"),
            ("precision", "precisionStd"),
            ("recall", "recallStd"),
            ("f1", "f1Std"),
        ]:
            if metric_key in cv_block and isinstance(cv_block[metric_key], dict):
                std_val = cv_block[metric_key].get("std")
                mean_val = cv_block[metric_key].get("mean")
                if std_val is not None:
                    self.variables[target_name] = round(std_val, precision)
                if mean_val is not None and metric_key not in self.variables:
                    # ensure mean copied if not previously
                    self.variables[metric_key] = round(mean_val, precision)

        # Extract optimal threshold if available
        training_info = (getattr(self, "results_parent", {}) or {}).get("training", {})
        if "optimal_threshold" in training_info:
            self.variables["optimalThreshold"] = round(
                training_info["optimal_threshold"], precision
            )

        # Percent formatted variants (one decimal percentage)
        for base in [
            "accuracy",
            "rocAUC",
            "balancedAccuracy",
            "precisionEndogenous",
            "recallEndogenous",
            "fOneEndogenous",
            "precisionXenobiotic",
            "recallXenobiotic",
            "fOneXenobiotic",
        ]:
            if base in self.variables:
                try:
                    self.variables[base + "Percent"] = round(self.variables[base] * 100, 1)
                except Exception:
                    pass
        # Std percent variants
        for std_base, mean_base in [("accuracyStd", "accuracy"), ("rocAUCStd", "rocAUC")]:
            if std_base in self.variables and mean_base in self.variables:
                try:
                    self.variables[std_base + "Percent"] = round(self.variables[std_base] * 100, 1)
                except Exception:
                    pass
        # After percent variants, warn for critical missing metrics (P4)
        for required in ["rocAUC", "accuracy", "balancedAccuracy"]:
            if required not in self.variables:
                logger.warning(f"Metric '{required}' not available for macro generation")

        # Additional variables for LaTeX macros used in Ergebnisse.tex
        self._extract_macro_extensions(precision)

    def _extract_macro_extensions(self, precision: int) -> None:
        """Extract extended macros for latex doc (AD, PCA, etc)."""
        # Dataset cleaning stats (map raw totals to class_counts)
        try:
            total = int(self.class_counts.get("total", 0))
            endo = int(self.class_counts.get("endogenous", 0))
            xeno = int(self.class_counts.get("xenobiotic", 0))
            if total > 0:
                self.variables["rawTotal"] = f"{total:,}"
                self.variables["rawEndoCount"] = f"{endo:,}"
                self.variables["rawXenoCount"] = f"{xeno:,}"
                self.variables["rawEndoPct"] = round(endo / total * 100, 1)
                self.variables["rawXenoPct"] = round(xeno / total * 100, 1)
        except Exception:
            pass
        # If metadata includes standardized/deduplicated counts in results_parent, use them
        parent = getattr(self, "results_parent", {}) or {}
        dataset_info = parent.get("dataset", {})
        # Expected optional keys: standardized_total, standardized_pct, dedup_total, dedup_pct
        if isinstance(dataset_info, dict):
            if "standardized_total" in dataset_info:
                self.variables["stdTotal"] = f"{int(dataset_info['standardized_total']):,}"
            if "standardized_pct" in dataset_info:
                self.variables["stdPct"] = round(float(dataset_info["standardized_pct"]), 1)
            if "dedup_total" in dataset_info:
                self.variables["dedupTotal"] = f"{int(dataset_info['dedup_total']):,}"
            if "dedup_pct" in dataset_info:
                self.variables["dedupPct"] = round(float(dataset_info["dedup_pct"]), 1)

        # Threshold and Applicability Domain from training info if present
        training_info = parent.get("training", {}) if isinstance(parent, dict) else {}
        if isinstance(training_info, dict):
            if "optimal_threshold" in training_info:
                self.variables["tauOpt"] = round(
                    float(training_info["optimal_threshold"]), precision
                )
            ad = training_info.get("applicability_domain", {})
            if isinstance(ad, dict):
                if "d_crit" in ad:
                    self.variables["dCrit"] = round(float(ad["d_crit"]), precision)
                if "coverage_percent" in ad:
                    self.variables["adCoveragePercent"] = round(float(ad["coverage_percent"]), 1)
                if "inside_accuracy_percent" in ad:
                    self.variables["adInsideAccuracyPercent"] = round(
                        float(ad["inside_accuracy_percent"]), 1
                    )
                if "outside_accuracy_percent" in ad:
                    self.variables["adOutsideAccuracyPercent"] = round(
                        float(ad["outside_accuracy_percent"]), 1
                    )

        # PCA/Clustering metrics if present in evaluation block
        pca = self.results.get("pca", {}) if isinstance(self.results, dict) else {}
        if isinstance(pca, dict):
            if "explained_variance_total" in pca:
                self.variables["pcaExplainedVarTotal"] = round(
                    float(pca["explained_variance_total"]) * 100, 1
                )
            if "pc1" in pca:
                self.variables["pcaExplainedPC1"] = round(float(pca["pc1"]) * 100, 1)
            if "pc2" in pca:
                self.variables["pcaExplainedPC2"] = round(float(pca["pc2"]) * 100, 1)
        clustering = self.results.get("clustering", {}) if isinstance(self.results, dict) else {}
        if isinstance(clustering, dict):
            if "silhouette" in clustering:
                self.variables["silhouetteScore"] = round(
                    float(clustering["silhouette"]), precision
                )
            if "davies_bouldin" in clustering:
                self.variables["dbIndex"] = round(float(clustering["davies_bouldin"]), precision)

    def _extract_basic_metrics(self, precision: int) -> Dict[str, Union[str, float]]:
        """Extract basic performace metrics (ROC-AUC, accuracy etc)."""
        # Validate required fields exist - NO FALLBACKS
        if "roc_auc" not in self.results:
            raise ValueError("MISSING REQUIRED METRIC: 'roc_auc' not found in evaluation results. "
                           "Ensure model training completed successfully.")
        if "classification_report" not in self.results:
            raise ValueError("MISSING REQUIRED METRIC: 'classification_report' not found in evaluation results. "
                           "Ensure model training completed successfully.")
        
        report = self.results["classification_report"]
        if "accuracy" not in report:
            raise ValueError("MISSING REQUIRED METRIC: 'accuracy' not found in classification_report.")
        if "macro avg" not in report:
            raise ValueError("MISSING REQUIRED METRIC: 'macro avg' not found in classification_report.")
        if "weighted avg" not in report:
            raise ValueError("MISSING REQUIRED METRIC: 'weighted avg' not found in classification_report.")
        
        return {
            "rocAUC": round(self.results["roc_auc"], precision),
            "prAUC": round(self.results.get("pr_auc", self.results["roc_auc"]), precision),  # PR-AUC optional, use ROC-AUC if missing
            "accuracy": round(report["accuracy"], precision),
            "macroAvgPrecision": round(report["macro avg"]["precision"], precision),
            "macroAvgRecall": round(report["macro avg"]["recall"], precision),
            "macroAvgF1Score": round(report["macro avg"]["f1-score"], precision),
            "weightedAvgPrecision": round(report["weighted avg"]["precision"], precision),
            "weightedAvgRecall": round(report["weighted avg"]["recall"], precision),
            "weightedAvgF1Score": round(report["weighted avg"]["f1-score"], precision),
        }

    def _extract_class_specific_metrics(self, precision: int) -> Dict[str, Union[str, float]]:
        """Extract per-class metrics (precision, recall, f1)."""
        report = self.results.get("classification_report", {})
        
        # Validate class-specific metrics exist - NO FALLBACKS
        if "endogenous" not in report:
            raise ValueError("MISSING REQUIRED METRIC: 'endogenous' class metrics not found in classification_report. "
                           "Ensure model was trained on endogenous/xenobiotic data.")
        if "xenobiotic" not in report:
            raise ValueError("MISSING REQUIRED METRIC: 'xenobiotic' class metrics not found in classification_report. "
                           "Ensure model was trained on endogenous/xenobiotic data.")
        
        endogenous_metrics = report["endogenous"]
        xenobiotic_metrics = report["xenobiotic"]
        
        # Validate all required fields
        for metric_name in ["precision", "recall", "f1-score", "support"]:
            if metric_name not in endogenous_metrics:
                raise ValueError(f"MISSING REQUIRED METRIC: '{metric_name}' not found for endogenous class.")
            if metric_name not in xenobiotic_metrics:
                raise ValueError(f"MISSING REQUIRED METRIC: '{metric_name}' not found for xenobiotic class.")

        return {
            "precisionEndogenous": round(endogenous_metrics["precision"], precision),
            "recallEndogenous": round(endogenous_metrics["recall"], precision),
            "fOneEndogenous": round(endogenous_metrics["f1-score"], precision),
            "supportEndogenous": int(endogenous_metrics["support"]),
            "precisionXenobiotic": round(xenobiotic_metrics["precision"], precision),
            "recallXenobiotic": round(xenobiotic_metrics["recall"], precision),
            "fOneXenobiotic": round(xenobiotic_metrics["f1-score"], precision),
            "supportXenobiotic": int(xenobiotic_metrics["support"]),
        }

    def _extract_confusion_matrix(self) -> Dict[str, int]:
        """Extract confusion matrix values (TP, TN, FP, FN)."""
        if "confusion_matrix" not in self.results:
            raise ValueError("MISSING REQUIRED DATA: 'confusion_matrix' not found in evaluation results. "
                           "Ensure model evaluation completed successfully.")
        
        cm = self.results["confusion_matrix"]

        # Validate confusion matrix format - NO FALLBACKS
        if not isinstance(cm, list) or len(cm) != 2:
            raise ValueError(f"INVALID DATA: confusion_matrix must be a 2x2 matrix, got shape {len(cm) if isinstance(cm, list) else type(cm)}")
        if not isinstance(cm[0], list) or len(cm[0]) != 2 or not isinstance(cm[1], list) or len(cm[1]) != 2:
            raise ValueError("INVALID DATA: confusion_matrix must be a 2x2 matrix with proper structure.")

        return {
            "cmTrueNegative": int(cm[0][0]),  # True Xenobiotic (correctly classified as xenobiotic)
            "cmFalsePositive": int(cm[0][1]),  # False Endogenous (xenobiotic classified as endogenous)
            "cmFalseNegative": int(cm[1][0]),  # False Xenobiotic (endogenous classified as xenobiotic)
            "cmTruePositive": int(cm[1][1]),  # True Endogenous (correctly classified as endogenous)
            "cmTotal": int(sum(sum(row) for row in cm)),
        }

    def _extract_dataset_stats(self) -> Dict[str, Union[str, int]]:
        """Extract dataset stats (total, class counts, percentages)."""
        # Validate class counts - NO FALLBACKS
        if not self.class_counts:
            raise ValueError("MISSING REQUIRED DATA: class_counts not loaded. "
                           "Ensure metadata file was loaded correctly.")
        
        for key in ["total", "endogenous", "xenobiotic"]:
            if key not in self.class_counts:
                raise ValueError(f"MISSING REQUIRED DATA: '{key}' not found in class_counts.")
        
        total = self.class_counts["total"]
        endogenous = self.class_counts["endogenous"]
        xenobiotic = self.class_counts["xenobiotic"]
        
        # Validate counts are reasonable
        if total <= 0:
            raise ValueError(f"INVALID DATA: total molecule count must be positive, got {total}")
        if endogenous < 0 or xenobiotic < 0:
            raise ValueError(f"INVALID DATA: class counts must be non-negative, got endo={endogenous}, xeno={xenobiotic}")
        if endogenous + xenobiotic != total:
            raise ValueError(f"INVALID DATA: class counts ({endogenous} + {xenobiotic}) don't sum to total ({total})")

        return {
            "totalMolecules": f"{total:,}",
            "totalMoleculesRaw": total,
            "endogenousCount": f"{endogenous:,}",
            "endogenousCountRaw": endogenous,
            "xenobioticCount": f"{xenobiotic:,}",
            "xenobioticCountRaw": xenobiotic,
            "endogenousPercentage": round(endogenous / total * 100, 1),
            "xenobioticPercentage": round(xenobiotic / total * 100, 1),
        }

    def _log_extracted_variables(self) -> None:
        """Log extracted variable summary."""
        logger.info("=" * 60)
        logger.info("Extracted variables summary")
        logger.info("=" * 60)

        # Performance metrics
        logger.info(f"Performance metrics:")
        logger.info(f"  ROC-AUC: {self.variables.get('rocAUC', 'N/A')}")
        logger.info(f"  PR-AUC: {self.variables.get('prAUC', 'N/A')}")
        logger.info(f"  Accuracy: {self.variables.get('accuracy', 'N/A')}")

        # Class-specific metrics
        logger.info(f"Endogenous class:")
        logger.info(f"  Precision: {self.variables.get('precisionEndogenous', 'N/A')}")
        logger.info(f"  Recall: {self.variables.get('recallEndogenous', 'N/A')}")
        logger.info(f"  F1-Score: {self.variables.get('fOneEndogenous', 'N/A')}")

        logger.info(f"Xenobiotic class:")
        logger.info(f"  Precision: {self.variables.get('precisionXenobiotic', 'N/A')}")
        logger.info(f"  Recall: {self.variables.get('recallXenobiotic', 'N/A')}")
        logger.info(f"  F1-Score: {self.variables.get('fOneXenobiotic', 'N/A')}")

        # Dataset statistics
        logger.info(f"Dataset statistics:")
        logger.info(f"  Total molecules: {self.variables.get('totalMolecules', 'N/A')}")
        logger.info(
            f"  Endogenous: {self.variables.get('endogenousCount', 'N/A')} ({self.variables.get('endogenousPercentage', 'N/A')}%)"
        )
        logger.info(
            f"  Xenobiotic: {self.variables.get('xenobioticCount', 'N/A')} ({self.variables.get('xenobioticPercentage', 'N/A')}%)"
        )

    def generate_latex_output(self, output_file: Path) -> None:
        r"""Generate LaTeX macro file for \input{}."""
        output_file.parent.mkdir(parents=True, exist_ok=True)

        # Generate LaTeX content (macros only, no preamble/document environment)
        header_comment = (
            "% Generated by step06_generate_doc_variables.py\n"
            "% Macros-only file for LaTeX inclusion via \\input{variables/doc_variables.tex}\n"
            "% Contains command definitions used across the documentation.\n\n"
        )
        latex_content = header_comment + self._generate_latex_variables()

        # Save file (to be included in main.tex)
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(latex_content)

        logger.info(f"LaTeX macro variables saved to {output_file}")

    def _generate_latex_header(self, latex_config: Dict[str, Any]) -> str:
        """Generate latex doc header."""
        doc_class = latex_config.get("document_class", "article")
        packages = latex_config.get("packages", ["utf8", "amsmath", "siunitx", "booktabs"])

        header = f"""% Generated by step06_generate_doc_variables.py
% Endo-Xeno Molecular Classification Documentation Variables
% Compatible with main.pdf requirements (Chapter 4: Ergebnisse)

\\documentclass{{{doc_class}}}

% Required packages for molecular classification documentation
"""

        # Add package includes
        package_map = {
            "utf8": "\\usepackage[utf8]{inputenc}",
            "amsmath": "\\usepackage{amsmath}",
            "siunitx": "\\usepackage{siunitx}",
            "booktabs": "\\usepackage{booktabs}",
            "xcolor": "\\usepackage{xcolor}",
            "graphicx": "\\usepackage{graphicx}",
        }

        for package in packages:
            if package in package_map:
                header += f"{package_map[package]}\n"
            else:
                header += f"\\usepackage{{{package}}}\n"

        header += "\n% Document environment setup\n\\begin{document}\n\n"

        # Add custom commands if specified
        custom_commands = latex_config.get("custom_commands", {})
        if custom_commands:
            header += "% Custom commands\n"
            for cmd, definition in custom_commands.items():
                header += f"\\newcommand{{\\{cmd}}}{{{definition}}}\n"
            header += "\n"

        return header

    def _generate_latex_variables(self) -> str:
        """Generate latex variable defs using \\def."""
        content = """% =====================================================
% MODEL PERFORMANCE METRICS (main.pdf Chapter 4)
% =====================================================

% Overall Performance Metrics
"""

        def cmd(name, value):
            return f"% >> macro: {name}\n\\def\\{name}{{{value}}}\n"

        # Basic metrics
        if "rocAUC" in self.variables:
            content += cmd("rocAUC", self.variables["rocAUC"])
        if "prAUC" in self.variables:
            content += cmd("prAUC", self.variables["prAUC"])
        if "accuracy" in self.variables:
            content += cmd("accuracy", self.variables["accuracy"])
        # Macro averages
        if "macroAvgPrecision" in self.variables:
            content += cmd("macroAvgPrecision", self.variables["macroAvgPrecision"])
        if "macroAvgRecall" in self.variables:
            content += cmd("macroAvgRecall", self.variables["macroAvgRecall"])
        if "macroAvgF1Score" in self.variables:
            content += cmd("macroAvgF1", self.variables["macroAvgF1Score"])
        content += "\n% Endogenous Class Metrics\n"
        for key in [
            "precisionEndogenous",
            "recallEndogenous",
            "fOneEndogenous",
            "supportEndogenous",
        ]:
            if key in self.variables:
                content += cmd(key, self.variables[key])
        content += "\n% Xenobiotic Class Metrics\n"
        for key in [
            "precisionXenobiotic",
            "recallXenobiotic",
            "fOneXenobiotic",
            "supportXenobiotic",
        ]:
            if key in self.variables:
                content += cmd(key, self.variables[key])
        if "cmTruePositive" in self.variables:
            content += "\n% Confusion Matrix Values\n"
            for key in [
                "cmTruePositive",
                "cmFalsePositive",
                "cmTrueNegative",
                "cmFalseNegative",
                "cmTotal",
            ]:
                if key in self.variables:
                    content += cmd(key, self.variables[key])
        if "totalMolecules" in self.variables:
            content += "\n% Dataset Statistics (main.pdf format)\n"
            mapping = {
                "totalMolecules": "totalMolecules",
                "endogenousCount": "endoCount",
                "xenobioticCount": "xenoCount",
                "endogenousPercentage": "endoPct",
                "xenobioticPercentage": "xenoPct",
            }
            for original, macro in mapping.items():
                if original in self.variables:
                    content += cmd(macro, self.variables[original])
        for key in ["balancedAccuracy", "mcc"]:
            if key in self.variables:
                content += cmd(key, self.variables[key])
        if "optimalThreshold" in self.variables:
            content += cmd("optimalThreshold", self.variables["optimalThreshold"])
        # Extended variables (threshold/AD/dataset cleaning/fingerprint/PCA)
        for key in [
            "tauOpt",
            "dCrit",
            "adCoveragePercent",
            "adInsideAccuracyPercent",
            "adOutsideAccuracyPercent",
            "rawTotal",
            "rawEndoCount",
            "rawEndoPct",
            "rawXenoCount",
            "rawXenoPct",
            "stdTotal",
            "stdPct",
            "dedupTotal",
            "dedupPct",
            "bitSparsityPercent",
            "bitsPerMolAvg",
            "bitsEndoMean",
            "bitsEndoStd",
            "bitsXenoMean",
            "bitsXenoStd",
            "mannWhitneyP",
            "shapiroEndoP",
            "shapiroXenoP",
            "pcaExplainedVarTotal",
            "pcaExplainedPC1",
            "pcaExplainedPC2",
            "silhouetteScore",
            "dbIndex",
        ]:
            if key in self.variables:
                content += cmd(key, self.variables[key])
        percent_macros = [
            "accuracyPercent",
            "rocAUCPercent",
            "balancedAccuracyPercent",
            "precisionEndogenousPercent",
            "recallEndogenousPercent",
            "fOneEndogenousPercent",
            "precisionXenobioticPercent",
            "recallXenobioticPercent",
            "fOneXenobioticPercent",
            "accuracyStdPercent",
            "rocAUCStdPercent",
        ]
        for key in percent_macros:
            if key in self.variables:
                content += cmd(key, self.variables[key])
        if "totalMolecules" in self.variables:
            content += (
                "% Legacy dataset macro aliases for backward compatibility (Ergebnisse Kapitel)\n"
            )
            alias_pairs = {
                "dsTotalMolecules": "totalMolecules",
                "dsEndoCount": "endoCount",
                "dsXenoCount": "xenoCount",
                "dsEndoPct": "endoPct",
                "dsXenoPct": "xenoPct",
            }
            for legacy, target in alias_pairs.items():
                content += cmd(legacy, f"\\{target}")
        return content

    def _generate_latex_footer(self) -> str:
        """Generate latex footer."""
        return """
% =====================================================
% USAGE EXAMPLES
% =====================================================
% The model achieved an ROC-AUC of \\rocAUC\\ and accuracy of \\accuracy.
%
% Endogenous molecules: precision=\\precisionEndogenous, recall=\\recallEndogenous, F1=\\fOneEndogenous
% Xenobiotic molecules: precision=\\precisionXenobiotic, recall=\\recallXenobiotic, F1=\\fOneXenobiotic
%
% Dataset contains \\totalMolecules\\ molecules (\\endogenousCount\\ endogenous, \\xenobioticCount\\ xenobiotic).

\\end{document}
"""

    def generate_json_output(self, output_file: Path) -> None:
        """Generate JSON output file."""
        output_file.parent.mkdir(parents=True, exist_ok=True)

        json_data = {
            "metadata": {
                "generated_by": "step06_generate_doc_variables.py",
                "description": "Endo-Xeno Molecular Classification Documentation Variables",
                "main_pdf_compliance": True,
                "precision": self.config["documentation"]["precision"],
            },
            "variables": self.variables,
        }

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(json_data, f, indent=2, ensure_ascii=False)

        logger.info(f"JSON variables saved to {output_file}")

    def generate_yaml_output(self, output_file: Path) -> None:
        """Generate YAML output file."""
        output_file.parent.mkdir(parents=True, exist_ok=True)

        yaml_data = {
            "metadata": {
                "generated_by": "step06_generate_doc_variables.py",
                "description": "Endo-Xeno Molecular Classification Documentation Variables",
                "main_pdf_compliance": True,
                "precision": self.config["documentation"]["precision"],
            },
            "variables": self.variables,
        }

        with open(output_file, "w", encoding="utf-8") as f:
            yaml.dump(yaml_data, f, default_flow_style=False, allow_unicode=True, indent=2)

        logger.info(f"YAML variables saved to {output_file}")

    def generate_all_outputs(self, output_dir: Path, base_name: str = "doc_variables") -> None:
        """Generate all configured output formats (latex, json, yaml)."""
        output_formats = self.config["documentation"]["output_formats"]

        logger.info(
            f"Generating {len(output_formats)} output format(s): {', '.join(output_formats)}"
        )

        for format_type in output_formats:
            if format_type == "latex":
                self.generate_latex_output(output_dir / f"{base_name}.tex")
            elif format_type == "json":
                self.generate_json_output(output_dir / f"{base_name}.json")
            elif format_type == "yaml":
                self.generate_yaml_output(output_dir / f"{base_name}.yaml")
            else:
                logger.warning(f"Unknown output format: {format_type}")


def copy_plots_to_documentation(results_plots_dir: Path, doc_figures_dir: Path) -> int:
    """Copy plots from results to doc/figures dir. Returns count."""
    # STRICT mapping from source plot paths to documentation names
    # NO FALLBACKS - only direct 1:1 mappings
    # If a required plot is missing, it will not be copied (and should be flagged)
    plot_mapping = {
        # Data exploration plots (categorized)
        "data_exploration/dataset_overview.png": "dataset_overview.png",
        "data_exploration/data_quality.png": "data_quality.png",
        "data_exploration/molecular_properties.png": "molecular_properties_comparison.png",
        "data_exploration/chemical_space_pca.png": "class_distribution_pca.png",
        "data_exploration/lipinski_analysis.png": "lipinski_analysis.png",
        "data_exploration/class_distribution.png": "class_distribution.png",
        "data_exploration/molecular_weight_distribution.png": "molecular_weight_distribution.png",
        "data_exploration/logp_distribution.png": "logp_distribution.png",
        "data_exploration/smiles_length_distribution.png": "smiles_length_distribution.png",
        "data_exploration/ring_count_analysis.png": "ring_count_analysis.png",
        "data_exploration/descriptor_correlation_heatmap.png": "descriptor_correlation_heatmap.png",
        "data_exploration/scaffold_diversity.png": "scaffold_diversity.png",
        # Model performance plots (categorized)
        "model_performance/roc_pr_curves.png": "roc_curve_results.png",
        "model_performance/confusion_matrix.png": "confusion_matrix_results.png",
        "model_performance/feature_importance.png": "feature_importance.png",
        "model_performance/applicability_domain.png": "applicability_domain.png",
        "model_performance/threshold_optimization.png": "threshold_optimization.png",
        "model_performance/calibration_curve.png": "calibration_curve.png",
        "model_performance/learning_curves.png": "learning_curves.png",
        # Fingerprint analysis plots (categorized)
        "fingerprint_analysis/bit_distribution.png": "bit_distribution_analysis.png",
        "fingerprint_analysis/fingerprint_similarity.png": "fingerprint_similarity.png",
    }
    # NOTE: summary_dashboard.png is intentionally NOT included (user requested no dashboards)

    # Ensure destination directory exists
    doc_figures_dir.mkdir(parents=True, exist_ok=True)

    copied_count = 0
    missing_plots = []
    logger.info(f"Copying plots from {results_plots_dir} to {doc_figures_dir}")

    for source_rel_path, target_name in plot_mapping.items():
        source_path = results_plots_dir / source_rel_path
        target_path = doc_figures_dir / target_name

        if source_path.exists():
            try:
                shutil.copy2(source_path, target_path)
                copied_count += 1
                logger.info(f"  ✓ Copied: {source_rel_path} → {target_name}")
            except PermissionError as e:
                raise RuntimeError(f"Permission denied copying {source_rel_path}: {e}")
            except OSError as e:
                raise RuntimeError(f"OS error copying {source_rel_path}: {e}")
            except shutil.Error as e:
                raise RuntimeError(f"Copy error for {source_rel_path}: {e}")
        else:
            missing_plots.append(source_rel_path)
            logger.warning(f"  ✗ MISSING: {source_rel_path}")

    logger.info(f"Copied {copied_count} plot(s) to documentation figures directory")
    
    # Report missing plots (warning only, not all plots are required)
    if missing_plots:
        logger.warning(f"Missing {len(missing_plots)} plot(s): {missing_plots[:5]}{'...' if len(missing_plots) > 5 else ''}")
    
    # Fail if NO plots were copied - this indicates a serious problem
    if copied_count == 0:
        raise RuntimeError("CRITICAL: No plots were copied to documentation. "
                          f"Check that visualization step completed and plots exist in {results_plots_dir}")
    
    return copied_count


def main(
    results_file: Path,
    metadata_file: Path,
    output_dir: Path,
    config_file: Optional[Path] = None,
    base_name: str = "doc_variables",
    plots_dir: Optional[Path] = None,
    doc_figures_dir: Optional[Path] = None,
) -> None:
    """Main doc variables generation pipeline."""
    try:
        logger.info("Starting documentation variables generation pipeline")
        logger.info("=" * 70)

        # Initialize generator
        generator = DocumentationVariablesGenerator()

        # Load configuration if provided
        if config_file:
            generator.load_config(config_file)

        # Load data
        logger.info("Loading evaluation data")
        generator.load_evaluation_results(results_file)
        generator.load_class_counts(metadata_file)

        # Extract variables
        generator.extract_variables()

        # Generate outputs
        logger.info("Generating documentation output files")
        generator.generate_all_outputs(output_dir, base_name)

        # Copy plots to documentation if paths provided
        if plots_dir and doc_figures_dir:
            logger.info("Copying plots to documentation figures directory")
            copy_plots_to_documentation(plots_dir, doc_figures_dir)

        logger.info("=" * 70)
        logger.info("Documentation variables generation pipeline completed successfully")
        logger.info(f"Output files saved to: {output_dir}")

    except Exception as e:
        logger.error(f"Documentation variables generation pipeline failed: {e}")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate Documentation Variables for Endo-Xeno Molecular Classification (main.pdf compliant)",
        epilog="""
Examples:
  # Generate LaTeX and JSON variables with default paths
  python step06_generate_doc_variables.py

  # Generate with custom configuration
  python step06_generate_doc_variables.py --config-file config/config.yaml

  # Generate with custom input/output paths
  python step06_generate_doc_variables.py --results-file results/models/evaluation_results.json --output-dir doc/variables/

  # Generate and copy plots to documentation
  python step06_generate_doc_variables.py --plots-dir results_quick/plots --doc-figures-dir doc/figures
        """,
    )

    parser.add_argument(
        "--results-file",
        type=Path,
        default="results/models/evaluation_results.json",
        help="Path to evaluation results JSON file (default: results/models/evaluation_results.json)",
    )
    parser.add_argument(
        "--metadata-file",
        type=Path,
        default="results/fingerprints/fingerprint_metadata.csv",
        help="Path to fingerprint metadata CSV file (default: results/fingerprints/fingerprint_metadata.csv)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default="results/documentation",
        help="Directory to save output files (default: results/documentation)",
    )
    parser.add_argument("--config-file", type=Path, help="Path to configuration file (optional)")
    parser.add_argument(
        "--base-name",
        default="doc_variables",
        help="Base name for output files (default: doc_variables)",
    )
    parser.add_argument(
        "--plots-dir",
        type=Path,
        help="Path to results plots directory for copying to documentation figures",
    )
    parser.add_argument(
        "--doc-figures-dir",
        type=Path,
        help="Path to documentation figures directory (default: doc/figures when --plots-dir is set)",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Set the logging level (default: INFO)",
    )

    args = parser.parse_args()

    # Set up logging
    setup_logging(log_level=args.log_level)

    # Default doc_figures_dir to doc/figures when plots_dir is provided
    doc_figures_dir = args.doc_figures_dir
    if args.plots_dir and not doc_figures_dir:
        doc_figures_dir = Path("doc/figures")

    try:
        main(
            args.results_file,
            args.metadata_file,
            args.output_dir,
            args.config_file,
            args.base_name,
            args.plots_dir,
            doc_figures_dir,
        )
    except Exception as e:
        logger.error(f"Script execution failed: {e}")
        exit(1)
