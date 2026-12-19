"""The network, and the checkpoint format shared by training, the API and the CLI."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torchvision import models

SUPPORTED_ARCHS = ("resnet18", "resnet34", "resnet50", "efficientnet_b0")


def build_model(arch: str = "resnet18", pretrained: bool = True, dropout: float = 0.2) -> nn.Module:
    """A pretrained CNN with its last layer replaced by dropout + one logit."""
    if arch not in SUPPORTED_ARCHS:
        raise ValueError(f"arch must be one of {SUPPORTED_ARCHS}, got {arch!r}")
    weights = "IMAGENET1K_V1" if pretrained else None

    if arch.startswith("resnet"):
        model = getattr(models, arch)(weights=weights)
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, 1))
    else:
        model = models.efficientnet_b0(weights=weights)
        model.classifier = nn.Sequential(nn.Dropout(dropout),
                                         nn.Linear(model.classifier[1].in_features, 1))
    return model


def head_parameters(model: nn.Module, arch: str):
    head = model.fc if arch.startswith("resnet") else model.classifier
    return list(head.parameters())


def backbone_parameters(model: nn.Module, arch: str):
    head_ids = {id(p) for p in head_parameters(model, arch)}
    return [p for p in model.parameters() if id(p) not in head_ids]


def set_backbone_trainable(model: nn.Module, arch: str, trainable: bool) -> None:
    for param in backbone_parameters(model, arch):
        param.requires_grad = trainable


def param_groups(model: nn.Module, arch: str, lr_head: float, lr_backbone: float):
    """The new head learns fast, the pretrained body learns slowly."""
    return [
        {"params": head_parameters(model, arch), "lr": lr_head},
        {"params": backbone_parameters(model, arch), "lr": lr_backbone},
    ]


def count_parameters(model: nn.Module) -> Dict[str, int]:
    return {
        "total": int(sum(p.numel() for p in model.parameters())),
        "trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
    }


def gradcam_layer(model: nn.Module, arch: str) -> nn.Module:
    """Last convolutional block: where Grad-CAM reads its activations."""
    return model.layer4[-1] if arch.startswith("resnet") else model.features[-1]


def save_checkpoint(path: str | Path, model: nn.Module, meta: Dict[str, object]) -> Path:
    """Weights plus everything needed to rebuild them, in one file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), "meta": _plain(meta)}, path)
    return path


def load_checkpoint(path: str | Path, device="cpu") -> Tuple[nn.Module, Dict[str, object]]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    try:
        payload = torch.load(path, map_location=device, weights_only=True)
    except Exception:
        payload = torch.load(path, map_location=device, weights_only=False)

    meta = dict(payload["meta"])
    model = build_model(str(meta.get("arch", "resnet18")), pretrained=False,
                        dropout=float(meta.get("dropout", 0.2)))
    model.load_state_dict(payload["model_state"])
    model.to(device).eval()
    return model, meta


def _plain(value):
    """Turn numpy scalars and Paths into plain types so torch.save stays portable."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            return value.item()
        except Exception:
            return str(value)
    return value
