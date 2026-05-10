"""Example: Breast cancer diagnosis with Clinical SHAP and Patient LIME.

Uses the sklearn breast cancer dataset as a stand-in for clinical tabular data.
Run: python examples/breast_cancer_explainability.py
"""

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
import pandas as pd

from healthcare_xai import ClinicalSHAP, PatientLIME, FDADocGenerator


def main():
    # Load data
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = data.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train model
    model = GradientBoostingClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    print(f"Model accuracy: {model.score(X_test, y_test):.1%}\n")

    # --- Clinical SHAP ---
    print("=" * 60)
    print("CLINICAL SHAP — Patient Explanation")
    print("=" * 60)
    shap_explainer = ClinicalSHAP(model, X_train)
    explanation = shap_explainer.explain_patient(X_test.iloc[0])
    print(explanation)
    print()

    # Bias report (using mean radius as a proxy for a sensitive attribute demo)
    print("=" * 60)
    print("CLINICAL SHAP — Bias Report")
    print("=" * 60)
    X_test_bias = X_test.copy()
    X_test_bias["age_group"] = pd.cut(X_test["mean radius"], bins=3, labels=["young", "middle", "senior"])
    bias = shap_explainer.bias_report(X_test.assign(age_group=X_test_bias["age_group"]), "age_group")
    print(bias.iloc[:, :5])  # Show first 5 features
    print()

    # --- Patient LIME ---
    print("=" * 60)
    print("PATIENT LIME — Individual Explanation")
    print("=" * 60)
    lime_explainer = PatientLIME(X_train, list(X_train.columns), class_names=["Malignant", "Benign"])
    lime_exp = lime_explainer.explain_patient(model.predict_proba, X_test.iloc[0])
    print(lime_exp)
    print()

    # --- FDA Documentation ---
    print("=" * 60)
    print("FDA DOCUMENTATION — Generating Report")
    print("=" * 60)
    import shap
    sv = shap.Explainer(model, X_train)(X_test)

    gen = FDADocGenerator(model_name="BreastCAD v1.0", intended_use="Breast cancer malignancy classification")
    gen.add_shap_analysis(sv.values, list(X_test.columns), X_test)
    gen.add_bias_analysis(X_test.assign(size_group=X_test_bias["age_group"]),
                          model.predict_proba(X_test)[:, 1], sensitive_cols=["size_group"])
    report = gen.generate("fda_report_example.md")
    print("FDA report saved to: fda_report_example.md")
    print(f"Report length: {len(report)} characters")


if __name__ == "__main__":
    main()
