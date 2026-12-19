"""Train, tune the threshold, evaluate.

Two-phase transfer learning:
  phase 1  the pretrained body is frozen and only the new head trains, so random
           head gradients cannot wreck good features early on
  phase 2  the whole network trains, backbone at a 10x smaller learning rate,
           cosine decay

Class imbalance is handled twice: pos_weight in the loss, and a decision
threshold tuned on the validation split instead of assuming 0.5.

    python -m src.train --data-dir data/ham10000 --out-dir runs/resnet18
    python -m src.train --data-dir data/ham10000 --out-dir runs/resnet18 --evaluate test
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)

from . import data as D
from . import model as M


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------- #
# One pass over a loader
# --------------------------------------------------------------------------- #

def _run_epoch(model, loader, criterion, device, optimizer=None, scaler=None) -> Dict[str, float]:
    training = optimizer is not None
    model.train(training)
    use_amp = device.type == "cuda"
    total_loss, seen = 0.0, 0
    probs: List[float] = []
    labels: List[int] = []

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        targets = batch["label"].to(device, non_blocking=True).float().unsqueeze(1)

        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, targets)
            if training:
                optimizer.zero_grad(set_to_none=True)
                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    optimizer.step()

        total_loss += float(loss.detach().cpu()) * images.size(0)
        seen += images.size(0)
        probs += torch.sigmoid(logits.detach().float()).cpu().numpy().ravel().tolist()
        labels += targets.detach().cpu().numpy().ravel().astype(int).tolist()

    y_true, y_prob = np.array(labels), np.array(probs)
    pred = (y_prob >= 0.5).astype(int)
    return {
        "loss": total_loss / max(seen, 1),
        "auc": float(roc_auc_score(y_true, y_prob)) if len(set(labels)) > 1 else float("nan"),
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "accuracy": float((pred == y_true).mean()),
        "n": seen,
    }


def _set_lr(optimizer, base_lrs: Sequence[float], factor: float) -> None:
    for group, base in zip(optimizer.param_groups, base_lrs):
        group["lr"] = base * factor


def collect(model, loader, device) -> tuple:
    """Run the model over a loader and return (labels, probabilities)."""
    model.eval()
    probs: List[float] = []
    labels: List[int] = []
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        with torch.no_grad():
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(images)
        probs += torch.sigmoid(logits.detach().float()).cpu().numpy().ravel().tolist()
        labels += batch["label"].numpy().ravel().astype(int).tolist()
    return np.array(labels), np.array(probs)


# --------------------------------------------------------------------------- #
# Threshold
# --------------------------------------------------------------------------- #

def tune_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """Two cuts, both chosen on the validation split.

    best_f1_threshold    balanced cut; ties go to the lower threshold, which
                         flags more images, the right bias for screening
    screening_threshold  highest cut that still catches >= 90% of cancers
    """
    grid = [round(0.05 + 0.01 * i, 3) for i in range(91)]

    def rates(threshold: float):
        pred = (y_prob >= threshold).astype(int)
        tp = int(((pred == 1) & (y_true == 1)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum())
        tn = int(((pred == 0) & (y_true == 0)).sum())
        fp = int(((pred == 1) & (y_true == 0)).sum())
        return (float(f1_score(y_true, pred, average="macro", zero_division=0)),
                tp / (tp + fn) if (tp + fn) else float("nan"),
                tn / (tn + fp) if (tn + fp) else float("nan"))

    best = {"threshold": 0.5, "macro_f1": -1.0, "sensitivity": float("nan"), "specificity": float("nan")}
    for threshold in grid:
        f1, sens, spec = rates(threshold)
        if f1 > best["macro_f1"]:
            best = {"threshold": threshold, "macro_f1": f1, "sensitivity": sens, "specificity": spec}

    screening = {"threshold": float("nan"), "sensitivity": float("nan"), "specificity": float("nan")}
    for threshold in sorted(grid, reverse=True):
        _, sens, spec = rates(threshold)
        if sens >= 0.90:
            screening = {"threshold": threshold, "sensitivity": sens, "specificity": spec}
            break

    return {
        "best_f1_threshold": best["threshold"],
        "best_f1": best["macro_f1"],
        "best_f1_sensitivity": best["sensitivity"],
        "best_f1_specificity": best["specificity"],
        "screening_threshold": screening["threshold"],
        "screening_sensitivity": screening["sensitivity"],
        "screening_specificity": screening["specificity"],
    }


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #

def train(cfg: argparse.Namespace) -> Dict[str, object]:
    device = pick_device(cfg.device)
    D.set_seed(cfg.seed)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    frame = D.build_index(cfg.data_dir)
    summary = D.dataset_summary(frame)
    train_df, val_df, test_df = D.split_by_lesion(frame, cfg.val_frac, cfg.test_frac, cfg.seed)
    loaders = D.make_loaders(train_df, val_df, cfg.img_size, cfg.batch_size, cfg.num_workers)

    model = M.build_model(cfg.arch, pretrained=not cfg.no_pretrained, dropout=cfg.dropout).to(device)
    pos_weight = 1.0 if cfg.no_pos_weight else float(summary["pos_weight"])
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))
    optimizer = torch.optim.AdamW(M.param_groups(model, cfg.arch, cfg.lr_head, cfg.lr_backbone),
                                  weight_decay=cfg.weight_decay)
    base_lrs = [group["lr"] for group in optimizer.param_groups]
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    config = {**vars(cfg), "device": str(device), "pos_weight_used": pos_weight,
              "parameters": M.count_parameters(model), "dataset_summary": summary,
              "n_train": len(train_df), "n_val": len(val_df), "n_test": len(test_df)}
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, default=str))

    history: List[Dict[str, object]] = []
    best_auc, best_epoch = -1.0, -1
    phase2 = max(1, cfg.epochs - cfg.freeze_epochs)

    for epoch in range(1, cfg.epochs + 1):
        frozen = epoch <= cfg.freeze_epochs
        M.set_backbone_trainable(model, cfg.arch, trainable=not frozen)
        if frozen:
            _set_lr(optimizer, base_lrs, 1.0)
        else:
            progress = (epoch - cfg.freeze_epochs - 1) / phase2
            _set_lr(optimizer, base_lrs, 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0))))

        train_metrics = _run_epoch(model, loaders["train"], criterion, device, optimizer, scaler)
        with torch.no_grad():
            val_metrics = _run_epoch(model, loaders["val"], criterion, device)

        history.append({"epoch": epoch, "phase": "frozen" if frozen else "finetune",
                        "train": train_metrics, "val": val_metrics})
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))

        auc = val_metrics["auc"] if not math.isnan(val_metrics["auc"]) else -1.0
        meta = {"arch": cfg.arch, "img_size": cfg.img_size, "dropout": cfg.dropout,
                "threshold": 0.5, "epoch": epoch, "val_auc": auc,
                "val_macro_f1": val_metrics["macro_f1"], "class_names": D.CLASS_NAMES,
                "malignant_classes": list(D.MALIGNANT_CLASSES), "dataset_summary": summary,
                "config": config}
        M.save_checkpoint(out_dir / "last.pt", model, meta)
        if auc > best_auc:
            best_auc, best_epoch = auc, epoch
            M.save_checkpoint(out_dir / "best.pt", model, meta)
        print(f"epoch {epoch}/{cfg.epochs} [{history[-1]['phase']}] "
              f"train loss {train_metrics['loss']:.4f} | val loss {val_metrics['loss']:.4f} "
              f"auc {val_metrics['auc']:.4f} f1 {val_metrics['macro_f1']:.4f}"
              + ("  <- best" if epoch == best_epoch else ""), flush=True)

    # pick the threshold on validation, then store it inside the checkpoint
    model, meta = M.load_checkpoint(out_dir / "best.pt", device)
    with torch.no_grad():
        val_true, val_prob = collect(model, loaders["val"], device)
    info = tune_threshold(val_true, val_prob)
    meta["threshold"] = info["best_f1_threshold"]
    meta["threshold_info"] = info
    M.save_checkpoint(out_dir / "best.pt", model, meta)
    (out_dir / "threshold.json").write_text(json.dumps(info, indent=2))

    result = {"out_dir": str(out_dir), "best_epoch": best_epoch, "best_val_auc": best_auc,
              "threshold": info, "history": history, "config": config}
    (out_dir / "train_result.json").write_text(json.dumps(result, indent=2, default=str))
    print(json.dumps(info, indent=2), flush=True)
    return result


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #

def metrics_dict(y_true, y_prob, threshold: float) -> Dict[str, object]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    both = len(set(np.asarray(y_true).tolist())) > 1
    return {
        "n": int(len(y_true)),
        "threshold": float(threshold),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "sensitivity": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "specificity": round(float(tn / (tn + fp)) if (tn + fp) else float("nan"), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4) if both else float("nan"),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4) if both else float("nan"),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def recall_by_dx(dx: Sequence[str], y_prob: np.ndarray, threshold: float) -> Dict[str, Dict[str, object]]:
    """How often each original diagnosis code is flagged as cancer."""
    frame = pd.DataFrame({"dx": list(dx), "prob": np.asarray(y_prob, dtype=float)})
    frame["flagged"] = (frame["prob"] >= threshold).astype(int)
    out = {}
    for dx in D.CLASS_NAMES:
        rows = frame[frame["dx"] == dx]
        if rows.empty:
            continue
        out[dx] = {"description": D.CLASS_DESCRIPTIONS[dx], "n": int(len(rows)),
                   "flagged_as_cancer": round(float(rows["flagged"].mean()), 4),
                   "mean_score": round(float(rows["prob"].mean()), 4),
                   "expected": "cancer" if dx in D.MALIGNANT_CLASSES else "not cancer"}
    return out


def evaluate(checkpoint: str | Path, data_dir: str | Path, split: str = "test",
             out_dir: Optional[str | Path] = None, batch_size: int = 32,
             num_workers: int = 2, device: str = "auto") -> Dict[str, object]:
    """Score a checkpoint on the val or test split and write metrics + plots."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    torch_device = pick_device(device)
    model, meta = M.load_checkpoint(checkpoint, torch_device)
    cfg = dict(meta.get("config", {}))
    threshold = float(meta.get("threshold", 0.5))

    frame = D.build_index(data_dir)
    train_df, val_df, test_df = D.split_by_lesion(
        frame, float(cfg.get("val_frac", 0.15)), float(cfg.get("test_frac", 0.15)),
        int(cfg.get("seed", 42)))
    chosen = {"train": train_df, "val": val_df, "test": test_df}[split]

    _, eval_tf = D.make_transforms(int(meta.get("img_size", 224)))
    from torch.utils.data import DataLoader
    loader = DataLoader(D.HAM10000Dataset(chosen, eval_tf), batch_size=batch_size,
                        shuffle=False, num_workers=num_workers)
    y_true, y_prob = collect(model, loader, torch_device)

    result = {
        "checkpoint": str(checkpoint), "split": split,
        "split_sizes": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "metrics": metrics_dict(y_true, y_prob, threshold),
        "metrics_at_0.5": metrics_dict(y_true, y_prob, 0.5),
        "recall_by_dx": recall_by_dx(chosen["dx"].tolist(), y_prob, threshold),
        "threshold_info": meta.get("threshold_info"),
        "model": {"arch": meta.get("arch"), "img_size": meta.get("img_size"),
                  "epoch": meta.get("epoch"), "val_auc": meta.get("val_auc")},
    }

    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"metrics_{split}.json").write_text(json.dumps(result, indent=2, default=str))
        (out / f"metrics_{split}.md").write_text(to_markdown(result))
        np.save(out / f"probs_{split}.npy", y_prob)
        np.save(out / f"labels_{split}.npy", y_true)

        y_pred = (y_prob >= threshold).astype(int)
        matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
        fig, ax = plt.subplots(figsize=(4.6, 4.0), dpi=140)
        image = ax.imshow(matrix, cmap="Blues")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xticks([0, 1], ["not cancer", "cancer"])
        ax.set_yticks([0, 1], ["not cancer", "cancer"])
        ax.set_xlabel("predicted")
        ax.set_ylabel("actual")
        ax.set_title(f"Confusion matrix (threshold {threshold:.2f})")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                        color="white" if matrix[i, j] > matrix.max() / 2 else "black", fontsize=12)
        fig.tight_layout()
        fig.savefig(out / f"confusion_{split}.png")
        plt.close(fig)

        if len(set(y_true.tolist())) > 1:
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            fig, ax = plt.subplots(figsize=(4.6, 4.0), dpi=140)
            ax.plot(fpr, tpr, color="#1f4e79", linewidth=2,
                    label=f"ROC-AUC = {roc_auc_score(y_true, y_prob):.3f}")
            ax.plot([0, 1], [0, 1], "--", color="grey", linewidth=1, label="random")
            ax.set_xlabel("false positive rate")
            ax.set_ylabel("true positive rate (sensitivity)")
            ax.set_title("ROC curve, test split")
            ax.legend(loc="lower right", fontsize=9)
            fig.tight_layout()
            fig.savefig(out / f"roc_{split}.png")
            plt.close(fig)

        result["artifacts"] = sorted(p.name for p in out.iterdir())

    return result


def to_markdown(result: Dict[str, object]) -> str:
    """The results table, ready to paste into the README."""
    m = result["metrics"]
    cm = m["confusion_matrix"]
    lines = [
        f"### {result['split']} split ({m['n']} images, threshold {m['threshold']})",
        "",
        "| metric | value |",
        "| --- | --- |",
        f"| accuracy | {m['accuracy']} |",
        f"| macro F1 | {m['macro_f1']} |",
        f"| sensitivity (cancer recall) | {m['sensitivity']} |",
        f"| specificity | {m['specificity']} |",
        f"| precision | {m['precision']} |",
        f"| ROC-AUC | {m['roc_auc']} |",
        f"| PR-AUC | {m['pr_auc']} |",
        "",
        f"Confusion: TP {cm['tp']}, FN {cm['fn']}, TN {cm['tn']}, FP {cm['fp']}",
        "",
        "| diagnosis | n | flagged as cancer | mean score | expected |",
        "| --- | --- | --- | --- | --- |",
    ]
    for dx, row in result["recall_by_dx"].items():
        lines.append(f"| {dx} | {row['n']} | {row['flagged_as_cancer']} | "
                     f"{row['mean_score']} | {row['expected']} |")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train or evaluate DermaScan-AI on HAM10000.")
    p.add_argument("--data-dir", required=True, help="HAM10000 folder, or a parent of it")
    p.add_argument("--out-dir", default="runs/resnet18")
    p.add_argument("--arch", default="resnet18", choices=list(M.SUPPORTED_ARCHS))
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--freeze-epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr-head", type=float, default=1e-3)
    p.add_argument("--lr-backbone", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--test-frac", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--device", default="auto")
    p.add_argument("--no-pretrained", action="store_true", help="random init (offline / baseline)")
    p.add_argument("--no-pos-weight", action="store_true", help="plain BCE, no class weighting")
    p.add_argument("--evaluate", choices=["val", "test"], default=None,
                   help="skip training and score an existing checkpoint instead")
    return p


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, object]:
    args = build_parser().parse_args(argv)
    if args.evaluate:
        result = evaluate(Path(args.out_dir) / "best.pt", args.data_dir, split=args.evaluate,
                          out_dir=Path(args.out_dir) / "eval", batch_size=args.batch_size,
                          num_workers=args.num_workers, device=args.device)
        print(to_markdown(result))
        return result
    return train(args)


if __name__ == "__main__":
    main()
