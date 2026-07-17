# -*- coding: utf-8 -*-
r"""
exe_indoor_mid5.py

Run the official CSDI architecture on the Indoor mid5 trajectory completion task.
Put this file in the root of the official ermongroup/CSDI repository together with:
  - dataset_indoor_mid5.py
  - main_model_indoor.py
  - metrics_indoor.py
  - config/indoor_mid5.yaml

Example PowerShell command:
  python .\exe_indoor_mid5.py --train_masked_pkl "..\..\Data\Traj_mid5\Norm_Masked_train_data.pkl" --val_masked_pkl "..\..\Data\Traj_mid5\Norm_Masked_val_data.pkl" --test_masked_pkl "..\..\Data\Traj_mid5\Norm_Masked_test_data.pkl" --out_dir ".\save\indoor_mid5_csdi" --device cuda:0 --epochs 200 --batch_size 64 --nsample 20
"""

import argparse
import datetime
import json
import os
import random
from typing import Dict, List

import numpy as np
import torch
import yaml
from tqdm import tqdm

from dataset_indoor_mid5 import get_dataloaders
from main_model_indoor import CSDI_IndoorMid5
from metrics_indoor import compute_metrics, save_json, save_per_sample_csv


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device_of(s: str):
    if s == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(s)


def nparams(model):
    return {
        "total": int(sum(p.numel() for p in model.parameters())),
        "trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
    }


def update_config_from_args(config: Dict, args):
    config["train"]["epochs"] = int(args.epochs)
    config["train"]["batch_size"] = int(args.batch_size)
    config["train"]["lr"] = float(args.lr)
    config["diffusion"]["num_steps"] = int(args.num_steps)
    config["diffusion"]["channels"] = int(args.channels)
    config["diffusion"]["layers"] = int(args.layers)
    config["diffusion"]["nheads"] = int(args.nheads)
    config["model"]["is_unconditional"] = int(args.unconditional)
    config["model"]["target_strategy"] = "fixed_mid5"
    return config


@torch.no_grad()
def eval_loss(model, loader, device):
    model.eval()
    total = 0.0
    n = 0
    for batch in loader:
        loss = model(batch, is_train=0)
        bs = batch["observed_data"].shape[0]
        total += float(loss.item()) * bs
        n += bs
    return total / max(1, n)


def train_model(model, train_loader, val_loader, config, out_dir, patience=30, min_delta=0.0, grad_clip=1.0):
    os.makedirs(out_dir, exist_ok=True)
    opt = torch.optim.Adam(model.parameters(), lr=float(config["train"]["lr"]))
    epochs = int(config["train"]["epochs"])
    best = float("inf")
    best_epoch = -1
    wait = 0
    hist = []

    for ep in range(1, epochs + 1):
        model.train()
        train_sum = 0.0
        n = 0
        pbar = tqdm(train_loader, desc=f"Train CSDI Indoor {ep}/{epochs}", leave=False)
        for batch in pbar:
            loss = model(batch, is_train=1)
            opt.zero_grad()
            loss.backward()
            if grad_clip and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            bs = batch["observed_data"].shape[0]
            train_sum += float(loss.item()) * bs
            n += bs
            pbar.set_postfix(loss=f"{float(loss.item()):.4f}")

        train_loss = train_sum / max(1, n)
        val_loss = eval_loss(model, val_loader, model.device)
        rec = {"epoch": ep, "train_loss": train_loss, "val_loss": val_loss, "lr": opt.param_groups[0]["lr"]}
        hist.append(rec)
        print(f"[CSDI-Indoor] {ep:03d}/{epochs:03d} train_loss={train_loss:.6e} val_loss={val_loss:.6e}")

        torch.save(model.state_dict(), os.path.join(out_dir, "latest_model.pth"))
        if val_loss < best - min_delta:
            best = val_loss
            best_epoch = ep
            wait = 0
            torch.save(model.state_dict(), os.path.join(out_dir, "best_model.pth"))
            print(f"鉁?淇濆瓨鏈€浣?CSDI: epoch={ep}, val_loss={best:.6e}")
        else:
            wait += 1

        if patience and wait >= patience:
            print(f"鈴?Early stopping: best_epoch={best_epoch}, best_val={best:.6e}")
            break

    save_json(hist, os.path.join(out_dir, "train_history.json"))
    return hist


@torch.no_grad()
def evaluate_indoor(model, test_loader, out_dir: str, pred_start: int, pred_end: int, nsample: int, agg: str = "mean"):
    model.eval()
    all_pred = []
    all_target = []
    all_samples = []

    for batch in tqdm(test_loader, desc="Evaluate CSDI Indoor", leave=False):
        samples, observed_data, target_mask, observed_mask, observed_tp = model.evaluate(batch, nsample)
        # samples: [B,S,K,L], observed_data: [B,K,L]
        if agg == "median":
            pred = samples.median(dim=1).values
        else:
            pred = samples.mean(dim=1)

        pred_t = pred.permute(0, 2, 1)[:, pred_start : pred_end + 1, :2].detach().cpu()
        target_t = observed_data.permute(0, 2, 1)[:, pred_start : pred_end + 1, :2].detach().cpu()
        all_pred.append(pred_t)
        all_target.append(target_t)
        # Save compressed sample subset for uncertainty analysis without huge files.
        all_samples.append(samples[:, :, :2, pred_start : pred_end + 1].detach().cpu())

    pred = torch.cat(all_pred, dim=0)
    target = torch.cat(all_target, dim=0)
    sample_tensor = torch.cat(all_samples, dim=0)  # [N,S,2,L]

    metrics = compute_metrics(pred, target)
    metrics.update({"nsample": int(nsample), "aggregation": agg})
    save_json(metrics, os.path.join(out_dir, "test_metrics.json"))
    save_json(metrics, os.path.join(out_dir, "result_summary.json"))
    save_per_sample_csv(pred, target, os.path.join(out_dir, "per_sample_metrics.csv"))
    np.savez_compressed(
        os.path.join(out_dir, "csdi_predictions.npz"),
        pred=pred.numpy(),
        target=target.numpy(),
        samples=sample_tensor.numpy(),
    )
    print("========== CSDI Indoor Test Metrics ==========")
    for k, v in metrics.items():
        if k != "step_metrics":
            print(f"{k}: {v}")
    print("鉁?娴嬭瘯缁撴灉淇濆瓨鍒?", out_dir)
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Official CSDI adapted to Indoor mid5 trajectory imputation")
    parser.add_argument("--config", type=str, default="config/indoor_mid5.yaml")
    parser.add_argument("--train_masked_pkl", type=str, default="../../Data/Traj_mid5/Norm_Masked_train_data.pkl")
    parser.add_argument("--val_masked_pkl", type=str, default="../../Data/Traj_mid5/Norm_Masked_val_data.pkl")
    parser.add_argument("--test_masked_pkl", type=str, default="../../Data/Traj_mid5/Norm_Masked_test_data.pkl")
    parser.add_argument("--out_dir", type=str, default="./save/indoor_mid5_csdi")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seq_len", type=int, default=25)
    parser.add_argument("--pred_start", type=int, default=10)
    parser.add_argument("--pred_end", type=int, default=14)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num_steps", type=int, default=50)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--nheads", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--nsample", type=int, default=20)
    parser.add_argument("--agg", type=str, default="mean", choices=["mean", "median"])
    parser.add_argument("--unconditional", action="store_true")
    parser.add_argument("--eval_only", action="store_true")
    parser.add_argument("--model_path", type=str, default="")
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--min_delta", type=float, default=0.0)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--use_relative_time", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    dev = device_of(args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    config = update_config_from_args(config, args)

    with open(os.path.join(args.out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out_dir, "args.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    train_loader, val_loader, test_loader = get_dataloaders(
        args.train_masked_pkl,
        args.val_masked_pkl,
        args.test_masked_pkl,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        pred_start=args.pred_start,
        pred_end=args.pred_end,
        num_workers=args.num_workers,
        use_relative_time=args.use_relative_time,
    )

    model = CSDI_IndoorMid5(config, dev, target_dim=2).to(dev)
    print("鉁?CSDI_IndoorMid5 params:", nparams(model))

    if args.eval_only:
        model_path = args.model_path or os.path.join(args.out_dir, "best_model.pth")
        model.load_state_dict(torch.load(model_path, map_location=dev))
        print("鉁?Loaded model:", model_path)
    else:
        train_model(
            model,
            train_loader,
            val_loader,
            config,
            args.out_dir,
            patience=args.patience,
            min_delta=args.min_delta,
            grad_clip=args.grad_clip,
        )
        best_path = os.path.join(args.out_dir, "best_model.pth")
        model.load_state_dict(torch.load(best_path, map_location=dev))
        print("鉁?Loaded best model:", best_path)

    evaluate_indoor(model, test_loader, args.out_dir, args.pred_start, args.pred_end, args.nsample, args.agg)


if __name__ == "__main__":
    main()
