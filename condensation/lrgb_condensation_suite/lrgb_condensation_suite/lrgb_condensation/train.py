from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch_geometric.loader import DataLoader

from .models import build_model


def _matrix_y(batch, rows: int) -> torch.Tensor:
    return batch.y.float().view(rows, 10)


def multilabel_metrics(targets: np.ndarray, probabilities: np.ndarray) -> dict:
    finite = np.isfinite(targets)
    per_ap, per_auc = [], []
    for column in range(targets.shape[1]):
        mask = finite[:, column]
        y, p = targets[mask, column], probabilities[mask, column]
        per_ap.append(float(average_precision_score(y, p)) if len(np.unique(y)) > 1 else float("nan"))
        per_auc.append(float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan"))
    predictions = (probabilities >= 0.5).astype(np.int64)
    y_int = np.nan_to_num(targets, nan=0.0).astype(np.int64)
    valid_flat = finite.ravel()
    return {
        "mean_auprc": float(np.nanmean(per_ap)),
        "per_label_auprc": per_ap,
        "mean_auroc": float(np.nanmean(per_auc)),
        "per_label_auroc": per_auc,
        "f1_micro": float(f1_score(y_int.ravel()[valid_flat], predictions.ravel()[valid_flat], average="micro", zero_division=0)),
        "f1_macro": float(f1_score(y_int, predictions, average="macro", zero_division=0)),
        "exact_accuracy": float(np.mean(np.all((predictions == y_int) | ~finite, axis=1))),
        "label_accuracy": float(np.mean((predictions == y_int)[finite])),
    }


@torch.inference_mode()
def evaluate(model, loader, device) -> tuple[float, dict]:
    model.eval()
    all_y, all_p = [], []
    for batch in loader:
        batch = batch.to(device)
        logits = model(batch)
        y = _matrix_y(batch, logits.size(0))
        all_y.append(y.cpu())
        all_p.append(torch.sigmoid(logits).cpu())
    targets = torch.cat(all_y).numpy()
    probabilities = torch.cat(all_p).numpy()
    metrics = multilabel_metrics(targets, probabilities)
    return metrics["mean_auprc"], metrics


def _pos_weight(graphs, device):
    y = torch.stack([g.y.view(-1) for g in graphs]).float()
    positives = y.sum(0).clamp_min(1)
    negatives = y.size(0) - positives
    return (negatives / positives).clamp(0.1, 20).to(device)


def train_one(model_name: str, train_graphs, valid_graphs, test_graphs, args,
              out_dir: Path, device: torch.device) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    model = build_model(model_name, args.hidden, args.layers, args.dropout).to(device)
    train_loader = DataLoader(train_graphs, batch_size=args.batch_size, shuffle=True)
    valid_loader = DataLoader(valid_graphs, batch_size=args.eval_batch_size, shuffle=False)
    test_loader = DataLoader(test_graphs, batch_size=args.eval_batch_size, shuffle=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    pos_weight = _pos_weight(train_graphs, device)
    best_ap, best_epoch, stale = -math.inf, 0, 0
    checkpoint = out_dir / "best_model.pt"
    history = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train(); total_loss = 0.0; samples = 0
        for batch in train_loader:
            batch = batch.to(device)
            logits = model(batch)
            y = _matrix_y(batch, logits.size(0))
            mask = torch.isfinite(y)
            loss_raw = F.binary_cross_entropy_with_logits(logits, torch.nan_to_num(y), pos_weight=pos_weight, reduction="none")
            loss = loss_raw[mask].mean()
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += float(loss.detach()) * logits.size(0); samples += logits.size(0)
        scheduler.step()
        val_ap, _ = evaluate(model, valid_loader, device)
        row = {"epoch": epoch, "loss": total_loss / max(1, samples), "val_mean_auprc": val_ap,
               "lr": optimizer.param_groups[0]["lr"]}
        history.append(row)
        print(f"[{model_name}] Epoch {epoch:03d} | loss {row['loss']:.4f} | val mAP {val_ap:.4f}")
        if val_ap > best_ap + args.min_delta:
            best_ap, best_epoch, stale = val_ap, epoch, 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_mean_auprc": val_ap}, checkpoint)
        else:
            stale += 1
        if stale >= args.patience:
            print(f"[{model_name}] early stop at epoch {epoch}; best epoch {best_epoch}")
            break
    elapsed = time.perf_counter() - started
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(saved["model"])
    _, val_metrics = evaluate(model, valid_loader, device)
    _, test_metrics = evaluate(model, test_loader, device)
    result = {
        "model": model_name, "best_epoch": best_epoch,
        "best_validation_mean_auprc": best_ap, "validation": val_metrics,
        "test": test_metrics, "training_seconds": elapsed,
        "parameters": sum(p.numel() for p in model.parameters()),
        "protocol": {
            "train": "condensed Fold1", "validation": "original Fold2",
            "test": "original Test", "checkpoint_metric": "validation mean AUPRC",
        },
    }
    (out_dir / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (out_dir / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=history[0].keys())
        writer.writeheader(); writer.writerows(history)
    return result
