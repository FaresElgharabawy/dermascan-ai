"""Predict one image, and show where the model looked.

Grad-CAM (Selvaraju et al., 2017) weights the last convolutional feature maps by
the gradient of the cancer score. That gives a coarse heat map of the pixels the
prediction leaned on, which we turn into one plain sentence: which part of the
image mattered, and whether the attention was tight or spread out.

A heat map is a check on the model, not a diagnosis: one that sits on a ruler or
a hair is a warning sign, not a finding.

    python -m src.predict --checkpoint models/best.pt --image lesion.jpg
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import data as D
from . import model as M

REGION_NAMES = [
    ["upper-left", "top", "upper-right"],
    ["left", "centre", "right"],
    ["lower-left", "bottom", "lower-right"],
]

DISCLAIMER = ("Educational project, not a medical diagnosis. Only a dermatologist "
              "with a proper examination can rule cancer in or out.")


class GradCAM:
    """Hook-based Grad-CAM for a single-logit classifier."""

    def __init__(self, model: torch.nn.Module, layer: torch.nn.Module):
        self.model = model
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self._handles = [
            layer.register_forward_hook(self._save_activation),
            layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, _module, _inputs, output):
        self.activations = output.detach()

    def _save_gradient(self, _module, _grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()

    def __call__(self, tensor: torch.Tensor) -> np.ndarray:
        """tensor: (1, 3, H, W), already normalised. Returns a 0..1 map."""
        self.model.zero_grad(set_to_none=True)
        score = self.model(tensor)[:, 0].sum()
        score.backward()
        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not fire; wrong layer?")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        weighted = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(weighted)
        if float(cam.max()) <= 0:
            # every weighted channel was negative; the magnitude still shows
            # where the score was sensitive, which beats an empty map
            cam = weighted.abs()
        cam = F.interpolate(cam, size=tensor.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].cpu().numpy()
        cam -= cam.min()
        peak = cam.max()
        return cam / peak if peak > 0 else np.zeros_like(cam)


def overlay(original: Image.Image, cam: np.ndarray, alpha: float = 0.62, floor: float = 0.15) -> Image.Image:
    """Tint the hot part of the image; leave the rest of the photo untouched.

    A plain blend would wash the whole photo out in a flat colour. Here the
    colour is warm and its opacity follows the heat, so only the region the
    model used is marked.
    """
    cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize(original.size, Image.BILINEAR)
    heat = np.asarray(cam_img, dtype=np.float32) / 255.0

    red = np.clip(1.7 * heat - 0.25, 0, 1)
    green = np.clip(1.5 - np.abs(2.0 * heat - 1.0) * 1.7, 0, 1)
    blue = np.clip(0.85 - 1.7 * heat, 0, 1)
    opacity = np.clip((heat - floor) / (1.0 - floor), 0, 1) * alpha

    rgb = (np.stack([red, green, blue], axis=-1) * 255).astype(np.uint8)
    rgba = np.dstack([rgb, (opacity * 255).astype(np.uint8)])
    tint = Image.fromarray(rgba, mode="RGBA")
    return Image.alpha_composite(original.convert("RGBA"), tint).convert("RGB")


def attention_summary(cam: np.ndarray, grid: int = 3) -> Dict[str, object]:
    """Where the heat sits, as a 3x3 region name plus how concentrated it is."""
    if cam.size == 0 or float(np.max(cam)) <= 1e-8:
        return {"region": "no clear focus", "share_in_top_region": None,
                "regions_touched": 0, "pattern": "no clear focus"}

    h, w = cam.shape
    cells = []
    for row in range(grid):
        for col in range(grid):
            block = cam[row * h // grid:(row + 1) * h // grid, col * w // grid:(col + 1) * w // grid]
            cells.append((float(block.mean()), row, col))

    cells.sort(reverse=True)
    total = sum(cell[0] for cell in cells) or 1.0
    top_value, top_row, top_col = cells[0]
    share = top_value / total
    spread = sum(1 for value, _, _ in cells if value > 0.5 * top_value)
    pattern = "concentrated" if share >= 0.35 else ("fairly local" if share >= 0.2
                                                    else "spread across several areas")
    return {"region": REGION_NAMES[top_row][top_col], "share_in_top_region": round(share, 3),
            "regions_touched": spread, "pattern": pattern}


def sentence(summary: Dict[str, object], probability: float, threshold: float) -> str:
    """One plain sentence: the call, where it looked, how sure it is."""
    verdict = "looks like cancer" if probability >= threshold else "does not look like cancer"
    if summary.get("pattern") == "no clear focus":
        return (f"The model says this image {verdict} (score {probability:.2f}, decision line "
                f"{threshold:.2f}). The heat map did not settle on one area, so there is no region "
                "worth pointing at.")
    certainty = ("close to the decision line" if abs(probability - threshold) < 0.15
                 else "clear of the decision line")
    return (f"The model says this image {verdict} (score {probability:.2f}, decision line "
            f"{threshold:.2f}, {certainty}). It paid most attention to the {summary['region']} of "
            f"the image, and the attention was {summary['pattern']}.")


class Predictor:
    """Loads a checkpoint once, then answers image by image."""

    def __init__(self, checkpoint: str | Path, device: str = "auto"):
        self.device = torch.device(device) if device != "auto" else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.meta = M.load_checkpoint(checkpoint, self.device)
        self.arch = str(self.meta.get("arch", "resnet18"))
        self.img_size = int(self.meta.get("img_size", 224))
        self.threshold = float(self.meta.get("threshold", 0.5))
        self._eval_tf = D.make_transforms(self.img_size)[1]
        self._cam: Optional[GradCAM] = None

    def _tensor(self, image: Image.Image) -> torch.Tensor:
        return self._eval_tf(image.convert("RGB")).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def probability(self, image: Image.Image) -> float:
        self.model.eval()
        return float(torch.sigmoid(self.model(self._tensor(image)).float()).cpu().item())

    def predict(self, image: Image.Image) -> Dict[str, object]:
        """Score, label, plain sentence and the heat map for one image."""
        probability = self.probability(image)
        is_cancer = probability >= self.threshold
        result: Dict[str, object] = {
            "probability_cancer": round(probability, 4),
            "label": D.LABEL_NAMES[int(is_cancer)],
            "is_cancer": bool(is_cancer),
            "threshold": self.threshold,
            "confidence": round(max(probability, 1 - probability), 4),
            "model": {"arch": self.arch, "img_size": self.img_size,
                      "trained_on": "HAM10000 (7 diagnoses folded into cancer / not cancer)"},
            "disclaimer": DISCLAIMER,
        }
        try:
            if self._cam is None:
                self._cam = GradCAM(self.model, M.gradcam_layer(self.model, self.arch))
            tensor = self._tensor(image).requires_grad_(True)
            self.model.eval()
            cam = self._cam(tensor)
            summary = attention_summary(cam)
            result["heatmap"] = overlay(image, cam)
            result["explanation"] = {"sentence": sentence(summary, probability, self.threshold),
                                     "attention": summary}
        except Exception as error:  # the heat map is an extra; never lose the prediction over it
            result["explanation"] = {"sentence": sentence({"pattern": "no clear focus"}, probability,
                                                          self.threshold),
                                     "attention": {"region": "unknown", "pattern": "unavailable",
                                                   "error": str(error)}}
        return result


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, object]:
    parser = argparse.ArgumentParser(description="Predict cancer / not cancer for one image.")
    parser.add_argument("--checkpoint", default="models/best.pt")
    parser.add_argument("--image", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--save-heatmap", default="", help="write the Grad-CAM overlay here")
    args = parser.parse_args(argv)

    with Image.open(args.image) as raw:
        image = raw.convert("RGB")
        result = Predictor(args.checkpoint, device=args.device).predict(image)

    heatmap = result.pop("heatmap", None)
    if args.save_heatmap and heatmap is not None:
        Path(args.save_heatmap).parent.mkdir(parents=True, exist_ok=True)
        heatmap.save(args.save_heatmap)
        result["heatmap_path"] = args.save_heatmap

    if args.json:
        print(json.dumps(result, indent=2, default=str))
    else:
        print(f"{args.image}: {result['label']}  (score {result['probability_cancer']:.3f}, "
              f"threshold {result['threshold']:.2f})")
        print(result["explanation"]["sentence"])
        print(result["disclaimer"])
    return result


if __name__ == "__main__":
    main()
