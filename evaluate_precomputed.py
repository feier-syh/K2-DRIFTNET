#!/usr/bin/env python3
"""Evaluate a K²-DriftNet checkpoint on precomputed undersampled inputs."""
import argparse
import json

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from model_channel_shuffle import Generator
from utils_2d import PREPROCESS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--dasg", action="store_true")
    ap.add_argument("--grid-size", type=int, default=9)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Generator(use_dasg=args.dasg, kan_grid_size=args.grid_size,
                      kan_spline_order=3, kan_grid_range=(-1.5, 1.5),
                      kan_shared_grid=True, input_size=256).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    target = np.load(args.target)
    inp = np.load(args.input)
    if len(target) != len(inp):
        raise ValueError(f"length mismatch {len(target)} vs {len(inp)}")
    pre = PREPROCESS()
    psnrs, ssims, rmses = [], [], []
    for start in range(0, len(target), args.batch_size):
        good = pre(torch.from_numpy(target[start:start + args.batch_size])).float()
        bad = pre(torch.from_numpy(inp[start:start + args.batch_size])).float()
        good = good.permute(0, 3, 1, 2).to(device)
        bad = bad.permute(0, 3, 1, 2).to(device)
        with torch.no_grad():
            pred = model(bad)
        pred = ((pred + 1) / 2).clamp(0, 1).cpu().numpy()[:, 0]
        true = ((good + 1) / 2).clamp(0, 1).cpu().numpy()[:, 0]
        for p, t in zip(pred, true):
            psnrs.append(float(peak_signal_noise_ratio(t, p, data_range=1.0)))
            ssims.append(float(structural_similarity(t, p, data_range=1.0)))
            rmses.append(float(np.sqrt(np.mean((p - t) ** 2))))
    out = {
        "checkpoint": args.checkpoint, "target": args.target, "input": args.input,
        "count": len(psnrs),
        "psnr_mean": float(np.mean(psnrs)), "psnr_std": float(np.std(psnrs)),
        "ssim_mean": float(np.mean(ssims)), "ssim_std": float(np.std(ssims)),
        "rmse_mean": float(np.mean(rmses)),
        "per_slice_psnr": psnrs, "per_slice_ssim": ssims,
    }
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    p = np.array(psnrs); mse = 10 ** (-p / 10)
    print(json.dumps({
        "count": len(p), "ssim_mean": out["ssim_mean"],
        "mean_psnr": out["psnr_mean"], "pooled_psnr": float(-10 * np.log10(mse.mean())),
        "pooled_rmse": float(np.sqrt(mse.mean())),
    }, indent=2))


if __name__ == "__main__":
    main()
