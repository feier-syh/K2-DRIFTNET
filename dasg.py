"""Drift-Adaptive Spline Grid (DASG) primitives.

The implementation follows the revised Eq. (6) by default:
    q = tanh(Q(v_bar))
    delta_t = gamma * q + delta * sg(h) * q**2,
where h_i = (t_{i+1} - t_{i-1}) / 2 >= 0 is the centered local knot spacing.
Only interior knots are displaced. The candidate grid is used differentiably in
the current forward pass and committed to the knot buffer only after the
optimizer step. Set quadratic_mode="position" only to reproduce the submitted
t_g variant.
"""
import math
import os
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F


def project_capped_gaps(gaps, total, lower, upper):
    """Euclidean projection of spacings onto a box with a fixed sum.

    This is a spacing-space projection, not a knot-space isotonic projection.
    Active-set selection is detached; the solution within that set remains
    differentiable, including the equality-constraint multiplier.
    """
    n = gaps.shape[-1]
    if not 0 < lower < upper or not n * lower < total < n * upper:
        raise ValueError('Infeasible spacing bounds')
    z = gaps
    with torch.no_grad():
        knots = torch.sort(torch.cat([z - upper, z - lower], dim=-1), dim=-1).values
        masses = (z.unsqueeze(-2) - knots.unsqueeze(-1)).clamp(lower, upper).sum(-1)
        idx = (masses <= total).to(torch.int64).argmax(-1, keepdim=True)
        right = knots.gather(-1, idx)
        left = knots.gather(-1, (idx - 1).clamp_min(0))
        middle = (left + right) / 2
        high = z - middle >= upper
        low = z - middle <= lower
        free = ~(high | low)
    count = free.sum(-1, keepdim=True).clamp_min(1)
    multiplier = ((z * free).sum(-1, keepdim=True) +
                  upper * high.sum(-1, keepdim=True) +
                  lower * low.sum(-1, keepdim=True) - total) / count
    return (z - multiplier).clamp(lower, upper)


@torch.no_grad()
def local_importance_grid(grid, values, importance, spline_order, grid_range,
                          mode='local', generator=None):
    """Training-only, activation-aligned weighted quantiles with bounded mixing.

    CPU histograms avoid nondeterministic GPU atomic reductions. Shuffling only
    permutes importance within the same group's observed activation samples.
    """
    import numpy as np
    x = values.detach().float().cpu().reshape(-1)
    w = importance.detach().float().cpu().abs().reshape(-1)
    if not torch.isfinite(x).all() or not torch.isfinite(w).all():
        raise ValueError('Nonfinite local activation/importance')
    if mode == 'shuffled':
        w = w[torch.randperm(w.numel(), generator=generator)]
    elif mode == 'density':
        w = torch.ones_like(w)
    elif mode != 'local':
        raise ValueError(mode)
    lo, hi = grid_range
    valid = (x >= lo) & (x <= hi)
    x = x[valid].numpy(); w = w[valid].numpy().astype(np.float64)
    bins = 64
    edges = np.linspace(lo, hi, bins + 1)
    if len(w):
        weights = 1.0 + np.minimum(w / max(float(w.mean()), 1e-12), 4.0)
        counts, _ = np.histogram(x, bins=edges, weights=weights)
        probability = .5 / bins + .5 * counts / max(float(counts.sum()), 1e-12)
    else:
        probability = np.full(bins, 1.0 / bins)
    cdf = np.r_[0., np.cumsum(probability)]; cdf[-1] = 1.
    base = grid[:, spline_order:-spline_order]
    uniform = torch.linspace(lo, hi, base.shape[1], dtype=grid.dtype, device=grid.device)[None]
    quantiles = np.interp(np.linspace(0, 1, base.shape[1]), cdf, edges)
    target = .75 * uniform + .25 * torch.tensor(quantiles, dtype=grid.dtype, device=grid.device)[None]
    new_base = .9 * base + .1 * target
    new_base[:, 0] = lo; new_base[:, -1] = hi
    displacement = (new_base - base).square().mean().sqrt()
    zero = torch.zeros((), device=grid.device)
    stats = {'crossing': zero, 'displacement_rms': displacement,
             'actual_displacement_rms': displacement, 'min_spacing': new_base.diff().min(),
             'gamma': zero, 'delta': zero, 'q_rms': zero, 'q_saturation_frac': zero,
             'bias_rms': zero, 'wv_rms': zero,
             'importance_rms': importance.detach().square().mean().sqrt(),
             'in_range_fraction': valid.float().mean().to(grid.device)}
    return extend_base_grid(new_base, spline_order), stats


def prepare_local_drift_updates(model, drift_loss, mode, generator):
    layers = [m for m in model.modules() if getattr(m, '_local_grid_input', None) is not None]
    if not layers:
        return
    inputs = [m._local_grid_input for m in layers]
    gradients = torch.autograd.grad(drift_loss, inputs, retain_graph=True, allow_unused=False)
    for layer, x, grad in zip(layers, inputs, gradients):
        candidate, stats = local_importance_grid(layer.grid, x, grad, layer.spline_order,
                                                  layer.grid_range, mode, generator)
        with torch.no_grad():
            probe = x.detach()[:256]
            old_output = layer(probe)
            new_output = layer(probe, grid_override=candidate)
            stats['probe_function_jump_relative_rms'] = (
                (new_output-old_output).square().mean().sqrt() /
                old_output.square().mean().sqrt().clamp_min(1e-8))
        layer._store_pending_grid(candidate, stats)
        layer._local_grid_input = None


def inverse_softplus(value: float) -> float:
    """Return the raw parameter whose softplus equals value."""
    if value <= 0:
        raise ValueError("DASG initial values must be positive")
    return math.log(math.expm1(value))


def local_knot_spacing(base_grid: torch.Tensor) -> torch.Tensor:
    """Centered spacing h_i=(t_{i+1}-t_{i-1})/2 for interior knots.

    Args:
        base_grid: Boundary-inclusive base knots, shape [1, M+2].
    """
    if base_grid.ndim != 2 or base_grid.size(0) != 1 or base_grid.size(1) < 3:
        raise ValueError("DASG expects one shared base grid with at least three knots")
    return (base_grid[:, 2:] - base_grid[:, :-2]) / 2.0


def extend_base_grid(base_grid: torch.Tensor, spline_order: int) -> torch.Tensor:
    """Add spline-order extension knots while preserving autograd."""
    if spline_order < 1:
        return base_grid
    left_step = base_grid[:, 1:2] - base_grid[:, 0:1]
    right_step = base_grid[:, -1:] - base_grid[:, -2:-1]
    left_steps = torch.arange(
        spline_order, 0, -1, device=base_grid.device, dtype=base_grid.dtype
    ).view(1, -1)
    right_steps = torch.arange(
        1, spline_order + 1, device=base_grid.device, dtype=base_grid.dtype
    ).view(1, -1)
    left = base_grid[:, 0:1] - left_step * left_steps
    right = base_grid[:, -1:] + right_step * right_steps
    return torch.cat([left, base_grid, right], dim=1)


def build_dasg_grid(
    grid: torch.Tensor,
    drift_summary: torch.Tensor,
    projection: torch.nn.Module,
    gamma_raw: torch.Tensor,
    delta_raw: torch.Tensor,
    spline_order: int,
    grid_range: Tuple[float, float],
    quadratic_mode: str = "spacing",
    crossing_policy: str = "sort",
    min_gap: float = 0.01,
    eps: float = 1e-4,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Construct a differentiable candidate grid from a detached drift summary.

    Args:
        grid: Shared, extended spline grid buffer with shape [1, K].
        drift_summary: Drift features with shape [D] or [B, D]. Batch entries are
            averaged. The caller must detach this tensor.
        projection: Q_g, mapping D drift features to M interior-knot outputs.
        gamma_raw: Raw softplus parameter for gamma.
        delta_raw: Raw softplus parameter for delta.
        spline_order: B-spline degree/order used by the existing KAN code.
        grid_range: Fixed boundary-knot positions.
        quadratic_mode: "spacing" (default) implements sg(h_g), where h_g is
            centered local knot spacing; "position" is the legacy sg(t_g)
            variant kept only for reproducing the submitted equation.
        eps: Minimum denominator/edge margin used by the KAN implementation.

    Returns:
        candidate_grid: Differentiable extended grid, shape [1, K].
        stats: Detached diagnostics for crossing rate and displacement logging.
    """
    if grid.ndim != 2 or grid.size(0) != 1:
        raise ValueError("DASG requires shared_grid=True (one knot vector per group)")
    if quadratic_mode not in ("position", "spacing", "linear"):
        raise ValueError("quadratic_mode must be 'position', 'spacing', or 'linear'")
    if crossing_policy not in ("sort", "reject"):
        raise ValueError("crossing_policy must be 'sort' or 'reject'")
    if not drift_summary.requires_grad:
        pass
    else:
        raise ValueError("drift_summary must be detached before DASG knot updates")

    if drift_summary.ndim == 2:
        drift_summary = drift_summary.mean(dim=0)
    elif drift_summary.ndim != 1:
        raise ValueError("drift_summary must have shape [D] or [B, D]")
    drift_summary = drift_summary.to(device=grid.device, dtype=grid.dtype)
    if os.environ.get('DASG_SIGNAL_NORM', '0') == '1':
        # Optional scale normalisation: the raw pooled drift summary is small
        # (RMS ~0.1), which keeps tanh(Q(v)) in its near-linear regime and makes
        # the per-step displacement tiny.  Normalising only changes the input
        # scale of the same Q map; it does not change Eq. (6).
        drift_summary = drift_summary / drift_summary.square().mean().sqrt().clamp_min(1e-6)

    base_grid = grid[:, spline_order:-spline_order]
    interior = base_grid[:, 1:-1]
    m = interior.size(1)
    projection_output = projection(drift_summary)
    q = torch.tanh(projection_output).view(1, m)

    gamma = F.softplus(gamma_raw).to(dtype=grid.dtype)
    delta = F.softplus(delta_raw).to(dtype=grid.dtype)
    if quadratic_mode == "position":
        amplitude = interior.detach()
    elif quadratic_mode == "spacing":
        amplitude = local_knot_spacing(base_grid).detach()
    else:
        amplitude = torch.zeros_like(interior)
    displacement = gamma * q + delta * amplitude * q.square()

    lo, hi = float(grid_range[0]), float(grid_range[1])
    if os.environ.get('DASG_RULE', 'legacy') == 'bounded':
        # Bounded target spacings, rather than integrating a persistent force.
        signal = drift_summary / drift_summary.square().mean().sqrt().clamp_min(1e-6)
        projection_output = projection(signal)
        q = torch.tanh(projection_output).view(1, m)
        amplitude_bound = 0.75
        eta = 0.1
        logits = amplitude_bound * torch.cat([q, torch.zeros_like(q[:, :1])], dim=1)
        gaps = min_gap + (hi - lo - (m + 1) * min_gap) * torch.softmax(logits, dim=1)
        new_gaps = (1.0 - eta) * base_grid.diff() + eta * gaps
        new_base = torch.cat([base_grid[:, :1], lo + (new_gaps.cpu().cumsum(dim=1).to(new_gaps.device) if os.environ.get('DASG_CUMSUM_CPU', '0') == '1' else new_gaps.cumsum(dim=1))], dim=1)
        new_base = torch.cat([new_base[:, :-1], base_grid[:, -1:]], dim=1)
        zero = torch.zeros((), device=grid.device)
        return extend_base_grid(new_base, spline_order), {
            'crossing': zero, 'displacement_rms': (new_base-base_grid).detach().square().mean().sqrt(),
            'actual_displacement_rms': (new_base-base_grid).detach().square().mean().sqrt(),
            'min_spacing': new_base.diff().min().detach(), 'q_rms': q.detach().square().mean().sqrt(),
            'q_saturation_frac': (q.detach().abs() >= .95).float().mean(),
            'signal_rms': signal.detach().square().mean().sqrt(),
            'bias_rms': projection.bias.detach().square().mean().sqrt(),
            'wv_rms': (projection_output-projection.bias).detach().square().mean().sqrt(),
            'linear_rms': zero, 'quadratic_rms': zero, 'gamma': zero, 'delta': zero,
        }
    # Optional stabilisers for the cumulative knot update. They are opt-in via
    # environment variables so existing behaviour/tests are unchanged.
    restore_lambda = float(os.environ.get('DASG_RESTORE_LAMBDA', '0'))
    if restore_lambda:
        uniform = torch.linspace(
            lo, hi, m + 2, device=grid.device, dtype=grid.dtype
        )[1:-1]
        displacement = displacement - restore_lambda * (interior - uniform)
    if os.environ.get('DASG_ZERO_MEAN', '0') == '1':
        displacement = displacement - displacement.mean(dim=1, keepdim=True)

    rho = float(os.environ.get('DASG_STEP_GAP_FRACTION', '0'))
    if rho:
        if not 0 < rho < 0.5:
            raise ValueError('DASG_STEP_GAP_FRACTION must lie in (0, .5)')
        gaps = base_grid.diff().detach()
        radius = rho * torch.minimum(gaps[:, :-1], gaps[:, 1:]).clamp_min(0)
        displacement = torch.maximum(torch.minimum(displacement, radius), -radius)

    active_scale = float(os.environ.get('DASG_ACTIVE_SCALE', '1'))
    if os.environ.get('DASG_RULE', 'legacy') == 'relax':
        # Bounded, convergent variant of Eq. (7).  The drift specifies a target
        # offset from the uniform reference grid and the knots relax toward it;
        # integrating a persistent velocity instead saturates clamp+sort into
        # min-gap pairs and halves the number of effective knots (measured on
        # every long run).
        uniform = torch.linspace(
            lo, hi, m + 2, device=grid.device, dtype=grid.dtype
        )[1:-1]
        gain = float(os.environ.get('DASG_RELAX_GAIN', '1'))
        q_relax = torch.tanh(gain * projection_output).view(1, m)
        if os.environ.get('DASG_ZERO_MEAN', '0') == '1':
            q_relax = q_relax - q_relax.mean(dim=1, keepdim=True)
        max_offset = float(os.environ.get('DASG_MAX_OFFSET', '0.12'))
        relax_rate = float(os.environ.get('DASG_RELAX_RATE', '0.10'))
        target = uniform.unsqueeze(0) + max_offset * q_relax
        displaced = interior + active_scale * relax_rate * (target - interior)
        displacement = displaced - interior
    else:
        displaced = interior + active_scale * displacement
    clamped = displaced.clamp(min=lo + eps, max=hi - eps)
    crossing = (clamped[:, 1:] < clamped[:, :-1]).any(dim=1)
    if crossing_policy == "reject":
        sorted_interior = torch.where(crossing.view(-1, 1), interior, clamped)
    else:
        sorted_interior = torch.sort(clamped, dim=1).values

    if min_gap > 0 and not float(os.environ.get('DASG_MAX_GAP', '0')):
        # Bidirectional isotonic projection over the full base grid, including
        # fixed boundaries. This guarantees a minimum gap without later shifts.
        candidate_base = torch.cat([base_grid[:, 0:1], sorted_interior, base_grid[:, -1:]], dim=1)
        projected = [candidate_base[:, 0:1]]
        for i in range(1, candidate_base.size(1) - 1):
            projected.append(torch.maximum(projected[-1] + min_gap, candidate_base[:, i:i + 1]))
        projected.append(candidate_base[:, -1:])
        for i in range(candidate_base.size(1) - 2, 0, -1):
            projected[i] = torch.minimum(projected[i], projected[i + 1] - min_gap)
        sorted_interior = torch.cat(projected, dim=1)[:, 1:-1]
    new_base = torch.cat([base_grid[:, 0:1], sorted_interior, base_grid[:, -1:]], dim=1)
    max_gap = float(os.environ.get('DASG_MAX_GAP', '0'))
    if max_gap:
        # Project the sorted candidate spacings jointly, preserving their sum.
        # Do not first apply the older one-sided minimum-spacing repair.
        if min_gap <= 0:
            raise ValueError('DASG_MAX_GAP requires a positive min_gap')
        raw_base = new_base
        gaps = project_capped_gaps(raw_base.diff(), hi - lo, min_gap, max_gap)
        cum = (gaps.cpu().cumsum(dim=1).to(gaps.device)
               if os.environ.get('DASG_CUMSUM_CPU', '0') == '1' else gaps.cumsum(dim=1))
        new_base = torch.cat([base_grid[:, :1], lo + cum], dim=1)
        new_base = torch.cat([new_base[:, :-1], base_grid[:, -1:]], dim=1)
    candidate = extend_base_grid(new_base, spline_order)

    stats = {
        "crossing": crossing.detach().float().mean(),
        "displacement_rms": displacement.detach().square().mean().sqrt(),
        "min_spacing": new_base.diff().min().detach(),
        "actual_displacement_rms": (new_base - base_grid).detach().square().mean().sqrt(),
        "q_rms": q.detach().square().mean().sqrt(),
        "q_saturation_frac": (q.detach().abs() >= 0.95).float().mean(),
        "signal_rms": drift_summary.detach().square().mean().sqrt(),
        "bias_rms": projection.bias.detach().square().mean().sqrt(),
        "wv_rms": (projection_output - projection.bias).detach().square().mean().sqrt(),
        "linear_rms": (gamma * q).detach().square().mean().sqrt(),
        "quadratic_rms": (delta * amplitude * q.square()).detach().square().mean().sqrt(),
        "gamma": gamma.detach(),
        "delta": delta.detach(),
    }
    return candidate, stats


def grid_from_base_knots(
    base_grid: torch.Tensor, spline_order: int, eps: float = 1e-4
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Sort interior knots, preserve boundaries, and extend a candidate base grid."""
    if base_grid.ndim != 2 or base_grid.size(0) != 1:
        raise ValueError("Expected one base grid with shape [1, M+2]")
    interior = base_grid[:, 1:-1]
    crossing = (interior[:, 1:] < interior[:, :-1]).any(dim=1)
    sorted_interior = torch.sort(interior, dim=1).values
    sorted_base = torch.cat([base_grid[:, 0:1], sorted_interior, base_grid[:, -1:]], dim=1)
    candidate = extend_base_grid(sorted_base, spline_order)
    stats = {
        "crossing": crossing.detach().float().mean(),
        "displacement_rms": (sorted_interior - interior).detach().square().mean().sqrt(),
        "gamma": torch.zeros((), device=base_grid.device),
        "delta": torch.zeros((), device=base_grid.device),
    }
    return candidate, stats


def equidistributed_base_grid(
    base_grid: torch.Tensor, importance: torch.Tensor, spline_order: int, eps: float = 1e-4
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Place interior knots at equal mass positions of 1 + normalized importance."""
    positions = base_grid.detach()[0]
    importance = importance.detach().reshape(-1)
    if importance.numel() != positions.numel() - 2:
        raise ValueError("Importance must have one value per interior knot")
    importance = torch.nan_to_num(importance, nan=0.0, posinf=0.0, neginf=0.0).abs()
    density = torch.ones_like(positions)
    density[1:-1] = 1.0 + importance / importance.mean().clamp_min(eps)
    cdf = torch.cumsum(density, dim=0)
    cdf = (cdf - cdf[0]) / (cdf[-1] - cdf[0]).clamp_min(eps)
    targets = torch.linspace(0, 1, positions.numel(), device=positions.device)
    indices = torch.searchsorted(cdf, targets, right=True).clamp(min=1, max=positions.numel() - 1)
    fraction = (targets - cdf[indices - 1]) / (cdf[indices] - cdf[indices - 1]).clamp_min(eps)
    new_base = (positions[indices - 1] + fraction * (positions[indices] - positions[indices - 1])).view(1, -1)
    new_base[0, 0] = positions[0]
    new_base[0, -1] = positions[-1]
    return grid_from_base_knots(new_base, spline_order=spline_order, eps=eps)


def commit_dasg_updates(module: torch.nn.Module) -> Dict[str, float]:
    """Commit pending candidate grids after optimizer.step() and aggregate logs."""
    crossings = []
    displacements = []
    gammas = []
    deltas = []
    min_spacings = []
    updated = 0
    for child in module.modules():
        commit = getattr(child, "commit_pending_dasg", None)
        if commit is None:
            continue
        stats: Optional[Dict[str, float]] = commit()
        if not stats:
            continue
        updated += 1
        crossings.append(stats["crossing"])
        displacements.append(stats["displacement_rms"])
        gammas.append(stats["gamma"])
        deltas.append(stats["delta"])
        if "min_spacing" in stats:
            min_spacings.append(stats["min_spacing"])
    if not updated:
        return {"updated_layers": 0}
    return {
        "updated_layers": updated,
        "crossing_rate": float(sum(crossings) / len(crossings)),
        "displacement_rms": float(sum(displacements) / len(displacements)),
        "gamma_mean": float(sum(gammas) / len(gammas)),
        "delta_mean": float(sum(deltas) / len(deltas)),
        "min_spacing": float(min(min_spacings)) if min_spacings else None,
    }
