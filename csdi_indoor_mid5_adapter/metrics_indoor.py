# -*- coding: utf-8 -*-
"""Fair trajectory imputation metrics aligned with FlowField_TrajImpute."""

import csv
import json
import math
import os
from typing import Dict, Tuple

import numpy as np
import torch


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_json(obj, path: str):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def path_length(x: torch.Tensor) -> torch.Tensor:
    # x: [N,L,2]
    if x.shape[1] <= 1:
        return torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
    return torch.norm(x[:, 1:, :] - x[:, :-1, :], dim=-1).sum(dim=-1)


def compute_metrics(pred: torch.Tensor, target: torch.Tensor, miss_thresholds=(0.5, 1.0)) -> Dict:
    """
    pred/target: [N,L,2], L=5 for Indoor mid5.
    Returns keys compatible with the FlowField imputer plus several robust trajectory metrics.
    """
    pred = pred.float()
    target = target.float()
    e = pred - target
    mse = float((e ** 2).mean().item())
    mae = float(e.abs().mean().item())
    rmse = math.sqrt(mse)
    eu = torch.norm(e, dim=-1)  # [N,L]
    ade = float(eu.mean().item())
    fde = float(eu[:, -1].mean().item())
    maxde_per_sample = eu.max(dim=1).values
    maxde = float(maxde_per_sample.mean().item())

    # Same idea as the FlowField imp_loss diff term.
    if pred.shape[1] > 1:
        diff_mse = torch.mean(((pred[:, 1:] - pred[:, :-1]) - (target[:, 1:] - target[:, :-1])) ** 2)
        vel_err = torch.norm((pred[:, 1:] - pred[:, :-1]) - (target[:, 1:] - target[:, :-1]), dim=-1).mean()
    else:
        diff_mse = pred.new_tensor(0.0)
        vel_err = pred.new_tensor(0.0)

    loss_total = mse + 0.5 * mae + 0.1 * float(diff_mse.item())

    # Direction cosine over step vectors.
    if pred.shape[1] > 1:
        pd = pred[:, 1:] - pred[:, :-1]
        td = target[:, 1:] - target[:, :-1]
        denom = torch.norm(pd, dim=-1) * torch.norm(td, dim=-1)
        valid = denom > 1e-8
        if valid.any():
            dir_cos = torch.sum(pd * td, dim=-1)[valid] / denom[valid]
            direction_cosine = float(dir_cos.mean().item())
            direction_error = float((1.0 - dir_cos).mean().item())
        else:
            direction_cosine = float("nan")
            direction_error = float("nan")
    else:
        direction_cosine = float("nan")
        direction_error = float("nan")

    pl_pred = path_length(pred)
    pl_true = path_length(target)
    path_len_err = torch.abs(pl_pred - pl_true)
    path_len_rel_err = path_len_err / (pl_true + 1e-8)

    metrics = {
        "loss_total": float(loss_total),
        "loss_mse": mse,
        "loss_mae": mae,
        "loss_diff": float(diff_mse.item()),
        "loss_flow": 0.0,
        "test_mse": mse,
        "test_mae": mae,
        "test_rmse": rmse,
        "test_ade": ade,
        "test_fde": fde,
        "test_maxde": maxde,
        "test_velocity_error": float(vel_err.item()),
        "test_path_length_error": float(path_len_err.mean().item()),
        "test_relative_path_length_error": float(path_len_rel_err.mean().item()),
        "test_direction_cosine": direction_cosine,
        "test_direction_error": direction_error,
        "step_metrics": [
            {
                "step": int(i),
                "mse": float((e[:, i] ** 2).mean().item()),
                "mae": float(e[:, i].abs().mean().item()),
                "euclidean": float(torch.norm(e[:, i], dim=-1).mean().item()),
            }
            for i in range(pred.shape[1])
        ],
    }

    for th in miss_thresholds:
        metrics[f"MR@{th}"] = float((maxde_per_sample > th).float().mean().item())

    return metrics


def save_per_sample_csv(pred: torch.Tensor, target: torch.Tensor, out_csv: str):
    ensure_dir(os.path.dirname(out_csv))
    e = pred - target
    eu = torch.norm(e, dim=-1).cpu().numpy()
    pred_np = pred.cpu().numpy()
    target_np = target.cpu().numpy()
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        fields = ["sample", "ade", "fde", "maxde"]
        for i in range(pred_np.shape[1]):
            fields += [f"pred_x_{i}", f"pred_y_{i}", f"true_x_{i}", f"true_y_{i}", f"err_{i}"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for n in range(pred_np.shape[0]):
            row = {
                "sample": n,
                "ade": float(eu[n].mean()),
                "fde": float(eu[n, -1]),
                "maxde": float(eu[n].max()),
            }
            for i in range(pred_np.shape[1]):
                row[f"pred_x_{i}"] = float(pred_np[n, i, 0])
                row[f"pred_y_{i}"] = float(pred_np[n, i, 1])
                row[f"true_x_{i}"] = float(target_np[n, i, 0])
                row[f"true_y_{i}"] = float(target_np[n, i, 1])
                row[f"err_{i}"] = float(eu[n, i])
            w.writerow(row)
