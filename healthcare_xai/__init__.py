"""Healthcare XAI — Explainable AI toolkit for healthcare applications."""

from healthcare_xai.clinical_shap import ClinicalSHAP
from healthcare_xai.patient_lime import PatientLIME
from healthcare_xai.fda_docs import FDADocGenerator

__version__ = "0.1.0"
__all__ = ["ClinicalSHAP", "PatientLIME", "FDADocGenerator"]

# Imaging module loaded only when dependencies available
try:
    from healthcare_xai.medical_gradcam import MedicalGradCAM
    __all__.append("MedicalGradCAM")
except ImportError:
    pass
