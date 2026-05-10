"""Medical Grad-CAM — Visual explainability for medical imaging AI."""

from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from typing import Any

try:
    import torch
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    from torchvision import transforms
except ImportError:
    raise ImportError("Install imaging dependencies: pip install healthcare-xai[imaging]")


class MedicalGradCAM:
    """Grad-CAM wrapper optimized for medical imaging explainability.

    Example::

        explainer = MedicalGradCAM(model, target_layer=model.features[-1])
        result = explainer.explain_image("chest_xray.png", class_idx=1)
        result.save("explanation.png")
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module,
                 input_size: tuple[int, int] = (224, 224)):
        self.model = model
        self.model.eval()
        self.target_layer = target_layer
        self.input_size = input_size
        self.cam = GradCAM(model=model, target_layers=[target_layer])
        self.transform = transforms.Compose([
            transforms.Resize(input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def explain_image(self, image_path: str, class_idx: int | None = None,
                      label_map: dict[int, str] | None = None) -> ImageExplanation:
        """Generate Grad-CAM heatmap for a medical image."""
        img = Image.open(image_path).convert("RGB")
        img_resized = img.resize(self.input_size)
        img_np = np.array(img_resized) / 255.0

        input_tensor = self.transform(img).unsqueeze(0)
        targets = [ClassifierOutputTarget(class_idx)] if class_idx is not None else None

        heatmap = self.cam(input_tensor=input_tensor, targets=targets)[0]

        overlay = show_cam_on_image(img_np.astype(np.float32), heatmap, use_rgb=True)

        # Compute focus metrics
        high_attention = (heatmap > 0.5).sum() / heatmap.size * 100
        predicted_class = class_idx
        if predicted_class is None:
            with torch.no_grad():
                predicted_class = self.model(input_tensor).argmax(dim=1).item()

        class_name = label_map.get(predicted_class, str(predicted_class)) if label_map else str(predicted_class)

        return ImageExplanation(
            original=img_np, heatmap=heatmap, overlay=overlay,
            predicted_class=predicted_class, class_name=class_name,
            high_attention_pct=round(high_attention, 1),
        )

    def explain_batch(self, image_paths: list[str], class_idx: int | None = None,
                      label_map: dict[int, str] | None = None) -> list[ImageExplanation]:
        """Generate explanations for multiple images."""
        return [self.explain_image(p, class_idx, label_map) for p in image_paths]


class ImageExplanation:
    """Container for a Grad-CAM medical image explanation."""

    def __init__(self, original, heatmap, overlay, predicted_class, class_name, high_attention_pct):
        self.original = original
        self.heatmap = heatmap
        self.overlay = overlay
        self.predicted_class = predicted_class
        self.class_name = class_name
        self.high_attention_pct = high_attention_pct

    def save(self, path: str, dpi: int = 150):
        """Save a side-by-side comparison: original | heatmap | overlay."""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(self.original)
        axes[0].set_title("Original Image")
        axes[0].axis("off")

        axes[1].imshow(self.heatmap, cmap="jet")
        axes[1].set_title(f"Grad-CAM Heatmap\n({self.high_attention_pct}% high-attention area)")
        axes[1].axis("off")

        axes[2].imshow(self.overlay)
        axes[2].set_title(f"Overlay — Predicted: {self.class_name}")
        axes[2].axis("off")

        plt.suptitle("Medical Grad-CAM — Visual Explainability", fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close()

    def __repr__(self):
        return (f"ImageExplanation(class={self.class_name}, "
                f"high_attention={self.high_attention_pct}%)")
