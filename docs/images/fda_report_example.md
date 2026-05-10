# FDA Explainability Report

**Model:** BreastCAD v1.0  
**Version:** 1.0  
**Intended Use:** Breast cancer malignancy classification  
**Generated:** 2026-04-22 11:06  
**Framework:** healthcare-xai v0.1.0

---

*This report is generated in alignment with FDA Draft Guidance "Artificial Intelligence-Enabled Device Software Functions" (January 2025) and the FDA/Health Canada/MHRA Transparency Guiding Principles (June 2024).*

## 1. Global Feature Importance (SHAP Analysis)

Analysis performed on **114** samples across **30** features.

| Feature | Mean |SHAP| | Contribution % |
| --- | --- | --- |
| worst concave points | 1.4201 | 17.0 |
| worst radius | 0.9936 | 11.9 |
| mean concave points | 0.8968 | 10.7 |
| worst perimeter | 0.8901 | 10.6 |
| worst concavity | 0.7519 | 9.0 |
| worst texture | 0.6278 | 7.5 |
| worst area | 0.5493 | 6.6 |
| area error | 0.3811 | 4.6 |
| mean texture | 0.334 | 4.0 |
| radius error | 0.3239 | 3.9 |
| mean area | 0.2105 | 2.5 |
| worst smoothness | 0.1865 | 2.2 |
| mean compactness | 0.1622 | 1.9 |
| compactness error | 0.1018 | 1.2 |
| mean perimeter | 0.0926 | 1.1 |
| concave points error | 0.0918 | 1.1 |
| worst symmetry | 0.0731 | 0.9 |
| perimeter error | 0.0576 | 0.7 |
| concavity error | 0.0554 | 0.7 |
| mean concavity | 0.045 | 0.5 |
| mean radius | 0.0172 | 0.2 |
| mean fractal dimension | 0.0162 | 0.2 |
| worst compactness | 0.0151 | 0.2 |
| mean symmetry | 0.0134 | 0.2 |
| mean smoothness | 0.0134 | 0.2 |
| smoothness error | 0.012 | 0.1 |
| fractal dimension error | 0.0086 | 0.1 |
| symmetry error | 0.0079 | 0.1 |
| texture error | 0.0057 | 0.1 |
| worst fractal dimension | 0.0052 | 0.1 |

## 2. Demographic Subgroup Analysis (Bias Detection)

Sensitive attributes analyzed: **demo_group**

| Subgroup | N | Positive Rate | Std Dev |
| --- | --- | --- | --- |
| demo_group=Group_A | 57 | 0.2984 | 0.4442 |
| demo_group=Group_B | 57 | 0.9672 | 0.1582 |
