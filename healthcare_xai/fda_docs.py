"""FDA Documentation Generator — Auto-generate explainability sections for FDA submissions."""

from __future__ import annotations
import json
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd


class FDADocGenerator:
    """Generates explainability documentation aligned with FDA January 2025 guidance.

    Produces feature importance tables, sensitivity analyses, and bias reports
    formatted for FDA AI/ML medical device submissions.

    Example::

        gen = FDADocGenerator(model_name="LungCAD v2.1", intended_use="Lung nodule detection")
        gen.add_shap_analysis(shap_values, feature_names, X_test)
        gen.add_bias_analysis(X_test, predictions, sensitive_cols=["race", "sex", "age_group"])
        gen.generate("fda_explainability_report.md")
    """

    def __init__(self, model_name: str, intended_use: str, model_version: str = "1.0"):
        self.model_name = model_name
        self.intended_use = intended_use
        self.model_version = model_version
        self.sections: list[dict] = []

    def add_shap_analysis(self, shap_values: np.ndarray, feature_names: list[str],
                          X: pd.DataFrame) -> "FDADocGenerator":
        """Add global SHAP feature importance analysis."""
        mean_abs = np.abs(shap_values).mean(axis=0)
        ranked = sorted(zip(feature_names, mean_abs), key=lambda x: x[1], reverse=True)
        total = sum(v for _, v in ranked)

        rows = []
        for feat, val in ranked:
            rows.append({"Feature": feat, "Mean |SHAP|": round(val, 4),
                         "Contribution %": round(val / total * 100, 1) if total else 0})

        self.sections.append({
            "title": "Global Feature Importance (SHAP Analysis)",
            "type": "shap",
            "table": rows,
            "n_samples": len(X),
            "n_features": len(feature_names),
        })
        return self

    def add_bias_analysis(self, X: pd.DataFrame, predictions: np.ndarray,
                          sensitive_cols: list[str]) -> "FDADocGenerator":
        """Add demographic subgroup performance analysis."""
        results = []
        for col in sensitive_cols:
            groups = X[col].unique()
            group_stats = []
            for g in sorted(groups, key=str):
                mask = X[col] == g
                pred_g = predictions[mask]
                group_stats.append({
                    "Subgroup": f"{col}={g}",
                    "N": int(mask.sum()),
                    "Positive Rate": round(pred_g.mean(), 4),
                    "Std Dev": round(pred_g.std(), 4),
                })
            results.extend(group_stats)

        self.sections.append({
            "title": "Demographic Subgroup Analysis (Bias Detection)",
            "type": "bias",
            "table": results,
            "sensitive_columns": sensitive_cols,
        })
        return self

    def add_sensitivity_analysis(self, feature_name: str, values: list,
                                 predictions: list) -> "FDADocGenerator":
        """Add single-feature sensitivity analysis (counterfactual)."""
        rows = [{"Feature Value": v, "Predicted Probability": round(p, 4)}
                for v, p in zip(values, predictions)]
        self.sections.append({
            "title": f"Sensitivity Analysis — {feature_name}",
            "type": "sensitivity",
            "table": rows,
            "feature": feature_name,
        })
        return self

    def generate(self, output_path: str) -> str:
        """Generate the FDA explainability report as Markdown."""
        lines = [
            f"# FDA Explainability Report",
            f"",
            f"**Model:** {self.model_name}  ",
            f"**Version:** {self.model_version}  ",
            f"**Intended Use:** {self.intended_use}  ",
            f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}  ",
            f"**Framework:** healthcare-xai v0.1.0",
            f"",
            f"---",
            f"",
            f"*This report is generated in alignment with FDA Draft Guidance "
            f"\"Artificial Intelligence-Enabled Device Software Functions\" (January 2025) "
            f"and the FDA/Health Canada/MHRA Transparency Guiding Principles (June 2024).*",
            f"",
        ]

        for i, section in enumerate(self.sections, 1):
            lines.append(f"## {i}. {section['title']}")
            lines.append("")

            if section["type"] == "shap":
                lines.append(f"Analysis performed on **{section['n_samples']}** samples "
                             f"across **{section['n_features']}** features.")
                lines.append("")

            if section["type"] == "bias":
                lines.append(f"Sensitive attributes analyzed: **{', '.join(section['sensitive_columns'])}**")
                lines.append("")

            # Render table
            if section.get("table"):
                headers = list(section["table"][0].keys())
                lines.append("| " + " | ".join(headers) + " |")
                lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
                for row in section["table"]:
                    lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
                lines.append("")

        content = "\n".join(lines)
        with open(output_path, "w") as f:
            f.write(content)
        return content

    def generate_json(self, output_path: str) -> dict:
        """Generate structured JSON for programmatic consumption."""
        data = {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "intended_use": self.intended_use,
            "generated": datetime.now().isoformat(),
            "framework": "healthcare-xai v0.1.0",
            "sections": self.sections,
        }
        with open(output_path, "w") as f:
            json.dump(data, f, indent=2, default=str)
        return data
