"""Patient LIME — Plain-language explanations for individual clinical predictions."""

from __future__ import annotations
import lime.lime_tabular
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Any, Callable


class PatientLIME:
    """LIME wrapper producing patient-friendly clinical explanations.

    Example::

        explainer = PatientLIME(X_train, feature_names, class_names=["Low Risk", "High Risk"])
        explanation = explainer.explain_patient(model.predict_proba, patient_row)
        print(explanation.plain_language)
    """

    def __init__(self, training_data: pd.DataFrame | np.ndarray,
                 feature_names: list[str],
                 class_names: list[str] | None = None,
                 categorical_features: list[int] | None = None):
        data = training_data.values if isinstance(training_data, pd.DataFrame) else training_data
        self.feature_names = feature_names
        self.class_names = class_names or ["Negative", "Positive"]
        self.explainer = lime.lime_tabular.LimeTabularExplainer(
            data, feature_names=feature_names, class_names=self.class_names,
            categorical_features=categorical_features, mode="classification",
        )

    def explain_patient(self, predict_fn: Callable, patient: pd.Series | np.ndarray,
                        num_features: int = 5, top_labels: int = 1) -> PatientExplanation:
        """Generate a plain-language explanation for one patient."""
        row = patient.values if isinstance(patient, pd.Series) else patient
        exp = self.explainer.explain_instance(row, predict_fn, num_features=num_features, top_labels=top_labels)

        label = exp.available_labels()[0]
        pairs = exp.as_list(label=label)
        prob = exp.predict_proba[label]

        lines = [f"Prediction: {self.class_names[label]} ({prob:.0%} confidence)\n",
                 "Key factors for this patient:"]
        for feat_desc, weight in pairs:
            direction = "supports" if weight > 0 else "opposes"
            lines.append(f"  • {feat_desc}  — {direction} this prediction (weight: {weight:+.3f})")

        plain = "\n".join(lines)
        return PatientExplanation(plain_language=plain, lime_exp=exp, predicted_label=label,
                                  confidence=prob, feature_weights=pairs)

    def explain_cohort(self, predict_fn: Callable, patients: pd.DataFrame,
                       num_features: int = 5) -> list[PatientExplanation]:
        """Explain multiple patients."""
        return [self.explain_patient(predict_fn, patients.iloc[i], num_features) for i in range(len(patients))]


class PatientExplanation:
    """Container for a single-patient LIME explanation."""

    def __init__(self, plain_language, lime_exp, predicted_label, confidence, feature_weights):
        self.plain_language = plain_language
        self.lime_exp = lime_exp
        self.predicted_label = predicted_label
        self.confidence = confidence
        self.feature_weights = feature_weights

    def save_plot(self, path: str):
        """Save the LIME explanation plot."""
        fig = self.lime_exp.as_pyplot_figure()
        fig.suptitle("Patient LIME — Individual Prediction Explanation", fontweight="bold")
        fig.tight_layout()
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    def __repr__(self):
        return self.plain_language
