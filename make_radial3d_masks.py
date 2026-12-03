#!/usr/bin/env python3
"""Generate 3D radial Cartesian masks for 256 x 256 x 256 volumes.

Spoke directions follow a Fibonacci sphere.  Each spoke is rasterised through
the k-space centre with nearest-neighbour sampling.  The number of spokes is
binary-searched so that the binary mask occupies the requested fraction of the
256^3 grid.
"""
import argparse
import time

import numpy as np


def fibonacci_directions(n):
    i = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * i
    return np.stack([np.sin(phi) * np.cos(theta),
                     np.sin(phi) * np.sin(theta),
                     np.cos(phi)], axis=1).astype(np.float32)


def render(nspokes, size, chunk=2000):
    mask = np.zeros((size, size, size), dtype=bool)
    dirs = fibonacci_directions(nspokes)
    center = size // 2
    radius = int(np.ceil(np.sqrt(3.0) * (size - 1) / 2.0))
    r = np.arange(-radius, radius + 1, dtype=np.float32)
    for start in range(0, nspokes, chunk):
        d = dirs[start:start + chunk]
        pts = center + d[:, None, :] * r[None, :, None]
        idx = np.rint(pts).astype(np.int16)
        ok = np.all((idx >= 0) & (idx < size), axis=2)
        q = idx[ok]
        mask[q[:, 0], q[:, 1], q[:, 2]] = True
    return mask


def make_mask(size, rate, tol=0.002):
    target = rate * size ** 3
    lo, hi = 1, max(256, int(target / 150))
    while render(hi, size).mean() < rate:
        hi *= 2
        if hi > 200000:
            raise RuntimeError("could not reach target rate")
    best = None
    for _ in range(10):
        mid = (lo + hi) // 2
        m = render(mid, size)
        frac = float(m.mean())
        best = (abs(frac - rate), mid, m, frac)
        print(f"  spokes={mid} frac={frac:.5f}", flush=True)
        if abs(frac - rate) <= tol:
            return m, frac
        if frac < rate:
            lo = mid + 1
        else:
            hi = mid - 1
    return best[2], best[3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--rates", type=float, nargs="+", default=[0.10, 0.20, 0.30, 0.50])
    ap.add_argument("--out-dir", default="data")
    args = ap.parse_args()
    for rate in args.rates:
        t = time.time()
        mask, frac = make_mask(args.size, rate)
        path = f"{args.out_dir}/radial3d_{int(round(rate*100))}.npy"
        np.save(path, mask)
        print(f"rate {rate:.2f} -> {path} actual={frac:.5f} time={time.time()-t:.1f}s", flush=True)


if __name__ == "__main__":
    main()
