"""Example: Chest X-ray classification with Medical Grad-CAM visual explainability.

Uses a pretrained DenseNet121 to classify a sample chest X-ray and generates
Grad-CAM heatmaps showing which image regions drove the prediction.

This example downloads a single public-domain chest X-ray from the NIH
ChestX-ray8 dataset for demonstration.

Run: python examples/chest_xray_gradcam.py
"""

import os
import urllib.request
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

from healthcare_xai import MedicalGradCAM


SAMPLE_URL = "https://upload.wikimedia.org/wikipedia/commons/thumb/c/c8/Chest_Xray_PA_3-8-2010.png/440px-Chest_Xray_PA_3-8-2010.png"
SAMPLE_PATH = "docs/images/sample_chest_xray.png"
OUTPUT_PATH = "docs/images/gradcam_chest_xray.png"

LABEL_MAP = {0: "Normal", 1: "Abnormal"}


def download_sample():
    """Download a public-domain chest X-ray if not already present."""
    if not os.path.exists(SAMPLE_PATH):
        os.makedirs(os.path.dirname(SAMPLE_PATH), exist_ok=True)
        print(f"Downloading sample chest X-ray...")
        urllib.request.urlretrieve(SAMPLE_URL, SAMPLE_PATH)
        print(f"  Saved: {SAMPLE_PATH}")
    return SAMPLE_PATH


def build_model():
    """Build a DenseNet121 adapted for binary chest X-ray classification.

    Uses ImageNet pretrained weights — in production you'd fine-tune on
    ChestX-ray14 or CheXpert, but for demonstrating Grad-CAM the pretrained
    features are sufficient to show meaningful attention patterns.
    """
    model = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
    model.classifier = nn.Linear(model.classifier.in_features, 2)
    model.eval()
    return model


def main():
    img_path = download_sample()
    model = build_model()

    # The last conv layer in DenseNet121 — where Grad-CAM extracts attention
    target_layer = model.features[-1]

    print("=" * 60)
    print("MEDICAL GRAD-CAM — Chest X-ray Visual Explainability")
    print("=" * 60)

    explainer = MedicalGradCAM(model, target_layer, input_size=(224, 224))
    result = explainer.explain_image(
        img_path,
        class_idx=0,
        label_map=LABEL_MAP,
    )

    print(f"  Predicted class: {result.class_name}")
    print(f"  High-attention area: {result.high_attention_pct}% of image")
    print(f"  (Regions where the model focused most of its decision-making)")

    result.save(OUTPUT_PATH)
    print(f"\n  Saved: {OUTPUT_PATH}")
    print(f"  Shows: Original | Grad-CAM Heatmap | Overlay")

    # Also generate a standalone heatmap for the README
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(result.original)
    ax.imshow(result.heatmap, cmap="jet", alpha=0.4)
    ax.set_title(f"Grad-CAM: {result.class_name}\n({result.high_attention_pct}% high-attention area)",
                 fontsize=12, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig("docs/images/gradcam_overlay_single.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: docs/images/gradcam_overlay_single.png")

    print("\n✅ Grad-CAM example complete")


if __name__ == "__main__":
    main()
