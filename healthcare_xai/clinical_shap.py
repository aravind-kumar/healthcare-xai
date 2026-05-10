"""Clinical SHAP — SHAP wrapper with healthcare-specific formatting and bias detection."""

from __future__ import annotations
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Any


class ClinicalSHAP:
    """Wraps SHAP to produce clinically interpretable explanations and bias reports.

    Example::

        explainer = ClinicalSHAP(model, X_train)
        report = explainer.explain_patient(patient_row)
        print(report.summary)
        explainer.bias_report(X_test, sensitive_col="race")
    """

    def __init__(self, model: Any, background_data: pd.DataFrame, feature_names: list[str] | None = None):
        self.model = model
        self.feature_names = feature_names or list(background_data.columns)
        self.explainer = shap.Explainer(model, background_data)

    # ------------------------------------------------------------------
    # Single-patient explanation
    # ------------------------------------------------------------------
    def explain_patient(self, patient: pd.Series | pd.DataFrame, top_k: int = 5) -> PatientExplanation:
        """Generate a clinical explanation for one patient."""
        if isinstance(patient, pd.Series):
            patient = patient.to_frame().T
        sv = self.explainer(patient)
        vals = sv.values[0]
        base = sv.base_values[0] if np.ndim(sv.base_values) else sv.base_values
        data = patient.iloc[0]

        ranked = sorted(zip(self.feature_names, vals, data), key=lambda x: abs(x[1]), reverse=True)
        top = ranked[:top_k]
        total = sum(abs(v) for _, v, _ in ranked)

        lines = []
        for feat, val, raw in top:
            pct = abs(val) / total * 100 if total else 0
            direction = "↑ increases" if val > 0 else "↓ decreases"
            lines.append(f"  {feat} = {raw}  ({direction} risk, {pct:.0f}% contribution)")

        summary = "Clinical Explanation — Top Contributing Factors:\n" + "\n".join(lines)
        return PatientExplanation(summary=summary, shap_values=vals, base_value=base,
                                  feature_names=self.feature_names, top_features=top)

    # ------------------------------------------------------------------
    # Cohort-level bias report
    # ------------------------------------------------------------------
    def bias_report(self, X: pd.DataFrame, sensitive_col: str, output_path: str | None = None) -> pd.DataFrame:
        """Detect bias by comparing SHAP feature importance across demographic subgroups.

        Returns a DataFrame of mean |SHAP| per feature per subgroup, and flags
        features where the sensitive attribute's own SHAP contribution exceeds 5 %
        of total — a proxy-variable warning.
        """
        groups = X[sensitive_col].values
        X_numeric = X.drop(columns=[sensitive_col])
        sv = self.explainer(X_numeric)
        vals = pd.DataFrame(sv.values, columns=self.feature_names, index=X_numeric.index)
        vals["_group"] = groups

        grouped = vals.groupby("_group").apply(lambda g: g.select_dtypes(include="number").abs().mean())

        # Flag proxy variables
        total_importance = vals.drop(columns=["_group"]).abs().mean()
        sensitive_pct = total_importance.get(sensitive_col, 0) / total_importance.sum() * 100

        report = {
            "subgroup_importance": grouped,
            "proxy_warning": sensitive_pct > 5,
            "sensitive_feature_pct": round(sensitive_pct, 2),
        }

        if output_path:
            self._save_bias_report(report, grouped, output_path)

        return grouped

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------
    def plot_patient(self, patient: pd.Series | pd.DataFrame, save_path: str | None = None):
        """Waterfall plot for a single patient."""
        if isinstance(patient, pd.Series):
            patient = patient.to_frame().T
        sv = self.explainer(patient)
        fig, ax = plt.subplots(figsize=(10, 6))
        shap.plots.waterfall(sv[0], show=False)
        plt.title("Clinical SHAP — Patient Feature Attribution")
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        return fig

    def plot_cohort(self, X: pd.DataFrame, save_path: str | None = None):
        """Summary beeswarm plot for a patient cohort."""
        sv = self.explainer(X)
        fig, ax = plt.subplots(figsize=(10, 8))
        shap.plots.beeswarm(sv, show=False)
        plt.title("Clinical SHAP — Cohort Feature Importance")
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        return fig

    # ------------------------------------------------------------------
    @staticmethod
    def _save_bias_report(report: dict, grouped: pd.DataFrame, path: str):
        with open(path, "w") as f:
            f.write("HEALTHCARE XAI — BIAS DETECTION REPORT\n")
            f.write("=" * 50 + "\n\n")
            if report["proxy_warning"]:
                f.write(f"⚠️  WARNING: Sensitive feature contributes {report['sensitive_feature_pct']}% "
                        f"of total importance (threshold: 5%)\n")
                f.write("   This may indicate the model uses this attribute as a proxy variable.\n\n")
            f.write("Mean |SHAP| by subgroup:\n")
            f.write(grouped.to_string())
            f.write("\n")


class PatientExplanation:
    """Container for a single-patient SHAP explanation."""

    def __init__(self, summary, shap_values, base_value, feature_names, top_features):
        self.summary = summary
        self.shap_values = shap_values
        self.base_value = base_value
        self.feature_names = feature_names
        self.top_features = top_features

    def __repr__(self):
        return self.summary
