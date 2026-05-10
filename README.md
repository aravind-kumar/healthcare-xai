# healthcare-xai

**Explainable AI toolkit for healthcare** — clinical SHAP, medical Grad-CAM, patient LIME, and FDA documentation generation.

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)

---

## Why This Exists

AI in healthcare faces a critical explainability gap:

- **FDA** formalized explainability as mandatory for AI medical devices (January 2025)
- **Physicians** rank transparency as the #1 factor for trusting AI (56.3%, p<.001)
- **Patients** cannot provide informed consent for AI-driven care they don't understand
- **Bias** in healthcare AI remains undetectable without explainability tools

Generic XAI libraries (SHAP, LIME, Grad-CAM) exist but don't address healthcare-specific needs: clinical terminology, FDA documentation requirements, bias detection across patient demographics, or medical imaging formats.

**healthcare-xai** bridges this gap.

---

## The Problem This Solves

Healthcare AI has a deployment bottleneck — not a capability problem, but a trust and transparency problem:

| Gap | Evidence | What healthcare-xai Addresses |
|-----|----------|-------------------------------|
| **FDA Approval Bottleneck** | Only ~1,250 AI devices authorized despite $36B+ market. FDA's January 2025 guidance now mandates explainability for AI medical devices. | `FDADocGenerator` produces explainability documentation aligned with FDA requirements — feature importance tables, sensitivity analyses, bias reports. |
| **Physician Trust Crisis** | 57% of radiologists don't use AI routinely despite 85% believing it helps. Transparency is the #1 trust factor (56.3%, p<.001). | `ClinicalSHAP` translates model outputs into clinical language physicians understand: "elevated risk driven by troponin (35%), age (25%)." |
| **Diagnostic Accuracy Gap** | Physicians achieve 92.8% accuracy with AI explanations vs. 23.6% without — a 4x difference when AI is wrong. | `MedicalGradCAM` provides visual verification so radiologists can confirm AI focuses on pathology, not imaging artifacts. |
| **Hidden Bias** | A widely-used algorithm systematically disadvantaged Black patients; correcting bias doubled identification of affected patients (17.7% → 46.5%). | `ClinicalSHAP.bias_report()` detects when models rely on race, zip code, or socioeconomic proxies — before deployment, not after patient harm. |
| **Informed Consent Barrier** | Patients cannot meaningfully consent to AI-driven care they don't understand. Legal scholars identify this as a consent-validity challenge. | `PatientLIME` generates plain-language explanations patients and clinicians can discuss during care decisions. |

Generic XAI tools (SHAP, LIME, Grad-CAM) provide the mathematical foundations but leave a critical implementation gap: they output raw numbers and tensors, not clinical explanations, FDA-ready documentation, or demographic bias reports. **healthcare-xai** is the translation layer that makes these methods deployable in real clinical settings.

---

## Installation

```bash
# Core (SHAP + LIME)
pip install healthcare-xai

# With medical imaging support (Grad-CAM)
pip install healthcare-xai[imaging]
```

---

## Features

### 1. Clinical SHAP — Explain a Diagnosis

```python
from healthcare_xai import ClinicalSHAP

explainer = ClinicalSHAP(model, training_data)
explanation = explainer.explain_patient(patient_record)
print(explanation)
```

Output:
```
Clinical Explanation — Top Contributing Factors:
  worst concave points = 0.1015  (↑ increases risk, 19% contribution)
  worst perimeter = 96.05  (↑ increases risk, 15% contribution)
  mean concave points = 0.03821  (↑ increases risk, 14% contribution)
  worst texture = 24.64  (↑ increases risk, 9% contribution)
  worst area = 677.9  (↑ increases risk, 8% contribution)
```

**Patient-level waterfall plot:**

![SHAP Patient Explanation](docs/images/shap_patient.png)

**Cohort-level feature importance:**

![SHAP Cohort Analysis](docs/images/shap_cohort.png)

---

### 2. Bias Detection — Demographic Disparity Analysis

```python
bias_report = explainer.bias_report(test_data, sensitive_col="race")
```

Compares SHAP feature importance across demographic subgroups and flags proxy variables that may introduce discriminatory outcomes.

![Bias Detection](docs/images/bias_comparison.png)

---

### 3. Patient LIME — Plain-Language Explanations

```python
from healthcare_xai import PatientLIME

explainer = PatientLIME(training_data, feature_names, class_names=["Malignant", "Benign"])
explanation = explainer.explain_patient(model.predict_proba, patient_record)
print(explanation.plain_language)
```

Output:
```
Prediction: Benign (99% confidence)

Key factors for this patient:
  • worst concave points <= 0.13  — supports this prediction (weight: +0.322)
  • mean concave points <= 0.05  — supports this prediction (weight: +0.148)
  • worst perimeter <= 104.80  — supports this prediction (weight: +0.089)
```

![LIME Patient Explanation](docs/images/lime_patient.png)

---

### 4. Medical Grad-CAM — Visual Explanations for Imaging AI

```python
from healthcare_xai import MedicalGradCAM

explainer = MedicalGradCAM(model, target_layer=model.features[-1])
result = explainer.explain_image("chest_xray.png", class_idx=1,
                                 label_map={0: "Normal", 1: "Pneumonia"})
result.save("explanation.png")
```

Produces side-by-side visualization: **Original | Heatmap | Overlay** showing which image regions drove the diagnosis. Designed for radiology, pathology, and dermatology imaging modalities.

![Grad-CAM Chest X-ray](docs/images/gradcam_chest_xray.png)

*Example: DenseNet121 attention map on a chest X-ray showing which regions the model focused on for classification. High-attention areas (red/yellow) indicate diagnostically relevant regions.*

---

### 5. FDA Documentation Generator

```python
from healthcare_xai import FDADocGenerator

gen = FDADocGenerator(model_name="LungCAD v2.1", intended_use="Lung nodule detection")
gen.add_shap_analysis(shap_values, feature_names, test_data)
gen.add_bias_analysis(test_data, predictions, sensitive_cols=["race", "sex", "age_group"])
gen.generate("fda_explainability_report.md")
```

Generates a structured report aligned with FDA January 2025 guidance, including:
- Global feature importance tables
- Demographic subgroup performance analysis
- Sensitivity analyses
- Audit-ready Markdown and JSON output

---

## Module Reference

| Module | Purpose | Key Methods |
|--------|---------|-------------|
| `ClinicalSHAP` | Feature attribution with clinical formatting | `explain_patient()`, `bias_report()`, `plot_patient()`, `plot_cohort()` |
| `MedicalGradCAM` | Visual explainability for medical imaging | `explain_image()`, `explain_batch()` |
| `PatientLIME` | Plain-language individual explanations | `explain_patient()`, `explain_cohort()` |
| `FDADocGenerator` | FDA submission documentation | `add_shap_analysis()`, `add_bias_analysis()`, `add_sensitivity_analysis()`, `generate()` |

---

## Regulatory Alignment

This toolkit is designed to support compliance with:

- **FDA** Draft Guidance on AI-Enabled Device Software Functions (January 2025)
- **FDA/Health Canada/MHRA** Transparency Guiding Principles for ML-Enabled Medical Devices (June 2024)
- **VA** Trustworthy AI Framework "Transparent and Explainable" principle
- **EU AI Act** Article 13 transparency requirements for high-risk AI systems
- **AMA** Policy on Explainable Clinical AI Tools (June 2025)

---

## Examples

See the [`examples/`](examples/) directory:

- **`breast_cancer_explainability.py`** — Full pipeline: Clinical SHAP + Patient LIME + FDA report generation using the sklearn breast cancer dataset
- **`chest_xray_gradcam.py`** — Medical imaging: Grad-CAM visual explainability on chest X-rays using DenseNet121

```bash
python examples/breast_cancer_explainability.py
python examples/chest_xray_gradcam.py
```

---

## Citation

If you use this toolkit in your research, please cite:

```bibtex
@software{kalusivalingam2026healthcarexai,
  author = {Kalusivalingam, Aravind Kumar},
  title = {healthcare-xai: Explainable AI Toolkit for Healthcare},
  year = {2026},
  url = {https://github.com/aravindkumar/healthcare-xai}
}
```

### Related Publications

- Kalusivalingam, A.K. "Leveraging SHAP and LIME for Enhanced Explainability in AI-Driven Diagnostic Systems" (IEEE, 2024)
- Kalusivalingam, A.K. "Enhancing Diagnostic Accuracy in Medical Imaging Through CNNs and Transfer Learning" (2024)
- Kalusivalingam, A.K. "Multimodal Deep Learning for Early Detection of Lung, Breast, and Skin Cancer" (ICICET 2025, Best Paper Award)

---

## License

Apache License 2.0 — see [LICENSE](LICENSE) for details.
