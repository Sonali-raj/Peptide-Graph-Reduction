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
    return batch.y.float().view(rows, 1)


def multilabel_metrics(targets, probabilities):
    from sklearn.metrics import precision_score, recall_score, matthews_corrcoef, accuracy_score
    y = targets.reshape(-1).astype(int)
    p = probabilities.reshape(-1)
    pred = (p >= 0.5).astype(int)
    return {
        "mean_auprc": float(average_precision_score(y,p)),
        "mean_auroc": float(roc_auc_score(y,p)),
        "f1": float(f1_score(y,pred,zero_division=0)),
        "f1_micro": float(f1_score(y,pred,average="micro",zero_division=0)),
        "f1_macro": float(f1_score(y,pred,average="macro",zero_division=0)),
        "accuracy": float(accuracy_score(y,pred)),
        "precision": float(precision_score(y,pred,zero_division=0)),
        "recall": float(recall_score(y,pred,zero_division=0)),
        "mcc": float(matthews_corrcoef(y,pred)),
        "threshold": 0.5,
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
    return (negatives / positives).to(device)


def train_one(model_name: str, train_graphs, valid_graphs, test_graphs, args,
              out_dir: Path, device: torch.device) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    from options import set_seed
    set_seed(args.seed)
    model = build_model(model_name, args.hidden, args.layers, args.dropout).to(device)
    train_loader = DataLoader(train_graphs, batch_size=args.batch_size, shuffle=True)
    valid_loader = DataLoader(valid_graphs, batch_size=args.eval_batch_size, shuffle=False)
    test_loader = DataLoader(test_graphs, batch_size=args.eval_batch_size, shuffle=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    pos_weight = _pos_weight(torch.load(args.prepared,map_location="cpu",weights_only=False)["train"], device)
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
            optimizer.step()
            total_loss += float(loss.detach()) * logits.size(0); samples += logits.size(0)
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
        "configuration": {"hidden":args.hidden,"layers":args.layers,"dropout":args.dropout,"optimizer":"Adam","lr":args.lr,"weight_decay":args.weight_decay,"batch_size":args.batch_size,"seed":args.seed,"pos_weight":pos_weight.cpu().tolist()},
        "parameters": sum(p.numel() for p in model.parameters()),
        "protocol": {
            "train": "condensed CAMP train", "validation": "original CAMP validation",
            "test": "original CAMP test", "checkpoint_metric": "validation mean AUPRC",
        },
    }
    (out_dir / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (out_dir / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=history[0].keys())
        writer.writeheader(); writer.writerows(history)
    return result
