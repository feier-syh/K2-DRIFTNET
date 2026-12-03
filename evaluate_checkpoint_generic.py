#!/usr/bin/env python3
"""Evaluate a K²-DriftNet checkpoint on an arbitrary pickle test split.

The model and preprocessing match train_essgan_cbam_channelshuffle_2dradial_drift.py:
center crop to 256, radial mask, [-1,1] normalization, per-slice PSNR/SSIM in [0,1].
"""
import argparse
import pickle
from pathlib import Path

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from model_channel_shuffle import Generator
from utils_2d import PREPROCESS, to_bad_img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--mask", default="data/radial2d_10.npy")
    ap.add_argument("--output", required=True)
    ap.add_argument("--dasg", action="store_true")
    ap.add_argument("--grid-size", type=int, default=9)
    ap.add_argument("--shared-grid", action="store_true", default=True)
    ap.add_argument("--max-slices", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grid-alpha", type=float, default=0.0, help="0=DASG grid, 1=uniform grid")
    ap.add_argument("--grid-range", type=float, nargs=2, default=(-1.5, 1.5))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Generator(
        use_dasg=args.dasg,
        kan_grid_size=args.grid_size,
        kan_spline_order=3,
        kan_grid_range=(-1.5, 1.5),
        kan_shared_grid=args.shared_grid,
        input_size=256,
    )
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model = model.to(device).eval()
    if args.grid_alpha > 0:
        from SPARCCONV import KANLinear
        from dasg import extend_base_grid
        with torch.no_grad():
            for m in model.modules():
                if isinstance(m, KANLinear) and getattr(m, "use_dasg", False):
                    base = m.grid[:, m.spline_order:-m.spline_order]
                    uniform = torch.linspace(args.grid_range[0], args.grid_range[1],
                                             base.size(1), device=base.device, dtype=base.dtype)
                    new_base = (1.0 - args.grid_alpha) * base + args.grid_alpha * uniform
                    m.grid.copy_(extend_base_grid(new_base, m.spline_order))
        print(f"grid interpolated alpha={args.grid_alpha}")

    if args.data.endswith(".npy"):
        data = np.load(args.data)
    else:
        with open(args.data, "rb") as f:
            data = pickle.load(f)
    mask = np.fft.fftshift(np.load(args.mask))
    pre = PREPROCESS()
    n = len(data) if not args.max_slices else min(args.max_slices, len(data))
    psnrs, ssims, rmses = [], [], []
    for start in range(0, n, args.batch_size):
        batch = data[start : min(start + args.batch_size, n)]
        good = pre(torch.from_numpy(batch)).float()
        bad = torch.from_numpy(to_bad_img(good.numpy(), mask)).float()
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
        if start % (args.batch_size * 20) == 0:
            print(f"processed {start}/{n}", flush=True)
    out = {
        "checkpoint": args.checkpoint,
        "data": args.data,
        "count": len(psnrs),
        "psnr_mean": float(np.mean(psnrs)),
        "psnr_std": float(np.std(psnrs)),
        "ssim_mean": float(np.mean(ssims)),
        "ssim_std": float(np.std(ssims)),
        "rmse_mean": float(np.mean(rmses)),
        "per_slice_psnr": psnrs,
        "per_slice_ssim": ssims,
    }
    Path(args.output).write_text(__import__("json").dumps(out, indent=2))
    print(__import__("json").dumps({k: v for k, v in out.items() if not k.startswith("per_slice")}, indent=2))


if __name__ == "__main__":
    main()
