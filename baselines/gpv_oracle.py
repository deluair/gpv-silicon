#!/usr/bin/env python3
"""Independent Python / NumPy / SciPy oracle for Guerre, Perrigne & Vuong (2000).

Provides:
  - Binary wire-format pack/unpack helpers matching `dist/gpv_arm64` and C baselines
  - Independent NumPy/SciPy GPV two-stage estimator + Myerson optimal reserve
    counterfactual + deterministic SplitMix64 auction-clustered bootstrap
"""

from __future__ import annotations

import csv
import math
import pathlib
import struct
import time

import numpy as np
from scipy import integrate

GPV_MAGIC = int.from_bytes(b"GPV1\x00\x00\x00\x00", "little")
GPV_VERSION = 1
IN_HDR_BYTES = 128
OUT_HDR_BYTES = 256
MASK64 = (1 << 64) - 1


def load_usfs_stratum(csv_path: pathlib.Path) -> tuple[np.ndarray, int]:
    """Load USFS timber auction stratum CSV into (L, I) FP64 matrix."""
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    n_bidders = int(rows[0]["n_bidders"])
    bids = np.array(
        [[float(r[f"bid{k + 1}"]) for k in range(n_bidders)] for r in rows],
        dtype=np.float64,
    )
    return bids, n_bidders


def pack_input(
    bids: np.ndarray,
    *,
    n_grid: int = 64,
    n_boot: int = 0,
    kernel_id: int = 0,
    seed: int = 20261224,
    rho: float = 1.0,
    h_G_override: float = 0.0,
    h_f_override: float = 0.0,
    b_grid_lo: float = 0.0,
    b_grid_hi: float = 0.0,
    v_grid_lo: float = 0.0,
    v_grid_hi: float = 0.0,
    flags: int = 0,
) -> bytes:
    """Serialize auction matrix (L, I) and parameters to GPV1 binary input format."""
    arr = np.ascontiguousarray(bids, dtype="<f8")
    L, I = arr.shape
    hdr = struct.pack(
        "<8Q7dQ",
        GPV_MAGIC,
        GPV_VERSION,
        L,
        I,
        n_grid,
        n_boot,
        kernel_id,
        seed,
        rho,
        h_G_override,
        h_f_override,
        b_grid_lo,
        b_grid_hi,
        v_grid_lo,
        v_grid_hi,
        flags,
    )
    return hdr + arr.tobytes()


def unpack_output(raw: bytes) -> dict[str, object]:
    """Deserialize GPV1 binary output into structured dictionary."""
    if len(raw) < OUT_HDR_BYTES:
        raise ValueError(f"Output truncated: {len(raw)} < {OUT_HDR_BYTES}")
    u = struct.unpack("<12Q", raw[:96])
    d = struct.unpack("<20d", raw[96:256])
    magic, version, L, I, N, N_trim, M, B, kernel_id, compute_ticks, cntfrq_hz, _res0 = u
    if magic != GPV_MAGIC or version != GPV_VERSION:
        raise ValueError(f"Invalid output header: magic={hex(magic)} ver={version}")
    expected = OUT_HDR_BYTES + (4 * N + 19 * M) * 8
    if len(raw) != expected:
        raise ValueError(f"Output length mismatch: got {len(raw)}, expected {expected}")

    vals = np.frombuffer(raw, dtype="<f8", offset=OUT_HDR_BYTES)
    off = 0

    def take(count: int) -> np.ndarray:
        nonlocal off
        sl = vals[off : off + count].copy()
        off += count
        return sl

    return {
        "L": L,
        "I": I,
        "N": N,
        "N_trim": N_trim,
        "M": M,
        "B": B,
        "kernel_id": kernel_id,
        "compute_ticks": compute_ticks,
        "cntfrq_hz": cntfrq_hz,
        "compute_ms": (1000.0 * compute_ticks / cntfrq_hz) if cntfrq_hz else 0.0,
        "b_min": d[0],
        "b_max": d[1],
        "h_G": d[2],
        "h_f": d[3],
        "trim_lo": d[4],
        "trim_hi": d[5],
        "mean_bid_trim": d[6],
        "mean_v_trim": d[7],
        "mean_shading": d[8],
        "mean_markup": d[9],
        "shading_ci_lo": d[10],
        "shading_ci_hi": d[11],
        "markup_ci_lo": d[12],
        "markup_ci_hi": d[13],
        "rev_no_reserve": d[14],
        "opt_reserve": d[15],
        "rev_opt_reserve": d[16],
        "sup_t_crit_v": d[17],
        "sup_t_crit_f": d[18],
        "f_cdf_mass": d[19],
        "G_bid": take(N),
        "g_bid": take(N),
        "v_bid": take(N),
        "trim_flag": take(N),
        "b_grid": take(M),
        "G_grid": take(M),
        "g_grid": take(M),
        "v_grid_b": take(M),
        "shade_grid": take(M),
        "v_pt_lo": take(M),
        "v_pt_hi": take(M),
        "v_unif_lo": take(M),
        "v_unif_hi": take(M),
        "v_se": take(M),
        "val_grid": take(M),
        "f_grid": take(M),
        "F_grid": take(M),
        "rev_grid": take(M),
        "f_pt_lo": take(M),
        "f_pt_hi": take(M),
        "f_unif_lo": take(M),
        "f_unif_hi": take(M),
        "f_se": take(M),
    }


def _kernel_eval(u: np.ndarray, kernel_id: int) -> np.ndarray:
    u2 = u * u
    if kernel_id == 0:  # Triweight
        t = np.maximum(0.0, 1.0 - u2)
        return (35.0 / 32.0) * (t * t * t)
    if kernel_id == 1:  # Epanechnikov
        return 0.75 * np.maximum(0.0, 1.0 - u2)
    if kernel_id == 2:  # Gaussian
        z = -0.5 * u2
        out = np.zeros_like(z)
        mask = z >= -708.0
        out[mask] = np.exp(z[mask]) / math.sqrt(2.0 * math.pi)
        return out
    raise ValueError(f"Invalid kernel_id={kernel_id}")


def _silverman_bw(x: np.ndarray, kernel_id: int) -> float:
    sd = float(np.std(x, ddof=1))
    q25, q75 = np.quantile(x, [0.25, 0.75], method="linear")
    iqr_sd = float((q75 - q25) / 1.3489795003921634)
    scale = min(sd, iqr_sd) if iqr_sd > 0.0 else sd
    ck = {0: 1.06 * 2.978, 1: 1.06 * 2.214, 2: 1.06}[kernel_id]
    return ck * scale * (x.size ** (-0.2))


def _splitmix64_weights(L: int, B: int, seed: int) -> np.ndarray:
    """Generate exact (B, L) auction weight matrix matching ARM64/C SplitMix64."""
    weights = np.zeros((B, L), dtype=np.float64)
    state = seed & MASK64
    for r in range(B):
        for _ in range(L):
            state = (state + 0x9E3779B97F4A7C15) & MASK64
            z = state
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
            z = (z ^ (z >> 31)) & MASK64
            weights[r, z % L] += 1.0
    return weights


def run_gpv_oracle(
    bids: np.ndarray,
    *,
    n_grid: int = 64,
    n_boot: int = 0,
    kernel_id: int = 0,
    seed: int = 20261224,
    rho: float = 1.0,
    h_G_override: float = 0.0,
    h_f_override: float = 0.0,
    b_grid_lo: float = 0.0,
    b_grid_hi: float = 0.0,
    v_grid_lo: float = 0.0,
    v_grid_hi: float = 0.0,
) -> dict[str, object]:
    """Independent NumPy/SciPy reference implementation of GPV (2000) + bootstrap."""
    bids_2d = np.ascontiguousarray(bids, dtype=np.float64)
    if bids_2d.ndim != 2:
        raise ValueError(f"bids must be a 2D (L, I) matrix, got shape {bids_2d.shape}")
    L, I = bids_2d.shape
    M = int(n_grid)
    B = int(n_boot)
    if L < 2 or L > 1_000_000 or I < 2 or I > 100 or M < 4 or M > 4096 or kernel_id not in (0, 1, 2):
        raise ValueError(f"Invalid dimensions/kernel: L={L}, I={I}, M={M}, kernel_id={kernel_id}")
    if B != 0 and (B < 2 or B > 100_000):
        raise ValueError(f"Invalid n_boot={B}: must be 0 or in [2, 100000]")
    for pname, pval in (
        ("rho", rho),
        ("h_G_override", h_G_override),
        ("h_f_override", h_f_override),
        ("b_grid_lo", b_grid_lo),
        ("b_grid_hi", b_grid_hi),
        ("v_grid_lo", v_grid_lo),
        ("v_grid_hi", v_grid_hi),
    ):
        if not math.isfinite(pval) or pval < 0.0:
            raise ValueError(f"Header parameter {pname}={pval} must be finite and non-negative")
    if b_grid_hi > 0.0 and b_grid_hi <= b_grid_lo:
        raise ValueError(f"Invalid bid grid bounds: b_grid_hi={b_grid_hi} <= b_grid_lo={b_grid_lo}")
    if v_grid_hi > 0.0 and v_grid_hi <= v_grid_lo:
        raise ValueError(f"Invalid valuation grid bounds: v_grid_hi={v_grid_hi} <= v_grid_lo={v_grid_lo}")
    if not np.all(np.isfinite(bids_2d)) or np.any(bids_2d < 0.0):
        raise ValueError("Bids must be finite and non-negative")
    flat = bids_2d.ravel()
    N = flat.size
    if N > 10_000:
        raise ValueError(f"N={N} exceeds Stage-1 O(N^2) safety cap (10,000)")
    if B >= 2 and (L * N > 100_000_000 or M * B > 100_000_000):
        raise ValueError(f"Bootstrap workspace cap exceeded: L*N={L * N}, M*B={M * B}")

    t0 = time.perf_counter()

    h_G = h_G_override if h_G_override > 0.0 else _silverman_bw(flat, kernel_id)
    if not math.isfinite(h_G) or h_G <= 1e-15:
        raise ValueError(f"Degenerate or non-finite Stage-1 bandwidth h_G={h_G}")
    b_min = float(flat.min())
    b_max = float(flat.max())
    if b_max <= b_min:
        raise ValueError(f"Degenerate bid support: b_min={b_min}, b_max={b_max}")
    trim_lo = b_min + rho * h_G
    trim_hi = b_max - rho * h_G
    if trim_hi <= trim_lo:
        raise ValueError(f"Degenerate trimming interval: [{trim_lo}, {trim_hi}]")

    # Stage 1: Empirical CDF & Kernel PDF at every observed bid
    u_all = (flat[:, None] - flat[None, :]) / h_G
    G_bid = (flat[None, :] <= flat[:, None]).mean(axis=1)
    g_bid = _kernel_eval(u_all, kernel_id).sum(axis=1) / (N * h_G)

    trim_mask = (flat >= trim_lo) & (flat <= trim_hi)
    if np.any(g_bid[trim_mask] <= 1e-15):
        raise ValueError("Degenerate Stage-1 density g_bid <= 1e-15 on trimmed interior")
    trim_flag = trim_mask.astype(np.float64)
    v_bid = np.zeros(N, dtype=np.float64)
    v_bid[trim_mask] = flat[trim_mask] + G_bid[trim_mask] / ((I - 1) * g_bid[trim_mask])
    if not np.all(np.isfinite(v_bid[trim_mask])):
        raise ValueError("Non-finite Stage-1 pseudo-valuations")

    trim_idx = np.flatnonzero(trim_mask)
    trim_auc = trim_idx // I
    trim_b = flat[trim_mask]
    trim_v = v_bid[trim_mask]
    N_trim = int(trim_b.size)
    if N_trim < 4:
        raise ValueError(f"Insufficient trimmed bids: N_trim={N_trim} < 4")

    mean_bid_trim = float(trim_b.mean())
    mean_v_trim = float(trim_v.mean())
    mean_shading = float(np.where(trim_v > 1e-15, (trim_v - trim_b) / trim_v, 0.0).mean())
    mean_markup = float(np.where(trim_b > 1e-15, (trim_v - trim_b) / trim_b, 0.0).mean())

    # Bid evaluation grid
    if b_grid_hi <= 0.0:
        b_grid_lo = float(np.quantile(trim_b, 0.05, method="linear"))
        b_grid_hi = float(np.quantile(trim_b, 0.95, method="linear"))
    if b_grid_hi <= b_grid_lo or not math.isfinite((b_grid_hi - b_grid_lo) / (M - 1)):
        raise ValueError(f"Degenerate bid grid: [{b_grid_lo}, {b_grid_hi}]")
    b_grid = np.linspace(b_grid_lo, b_grid_hi, M, dtype=np.float64)
    G_grid = (flat[None, :] <= b_grid[:, None]).mean(axis=1)
    g_grid = _kernel_eval((b_grid[:, None] - flat[None, :]) / h_G, kernel_id).sum(axis=1) / (N * h_G)
    if np.any(g_grid <= 1e-15):
        raise ValueError("Degenerate Stage-1 density g_grid <= 1e-15 on bid grid")
    v_grid_b = b_grid + G_grid / ((I - 1) * g_grid)
    if not np.all(np.isfinite(v_grid_b)):
        raise ValueError("Non-finite Stage-1 inverse bid values on bid grid")
    shade_grid = np.where(v_grid_b > 1e-15, (v_grid_b - b_grid) / v_grid_b, 0.0)

    # Stage 2: Valuation density f_hat(v) & Myerson optimal reserve
    h_f = h_f_override if h_f_override > 0.0 else _silverman_bw(trim_v, kernel_id)
    if not math.isfinite(h_f) or h_f <= 1e-15:
        raise ValueError(f"Degenerate or non-finite Stage-2 bandwidth h_f={h_f}")
    if v_grid_hi <= 0.0:
        v_grid_lo = 0.0
        v_grid_hi = float(np.quantile(trim_v, 0.92, method="linear"))
    if v_grid_hi <= v_grid_lo or not math.isfinite((v_grid_hi - v_grid_lo) / (M - 1)):
        raise ValueError(f"Degenerate valuation grid: [{v_grid_lo}, {v_grid_hi}]")
    val_grid = np.linspace(v_grid_lo, v_grid_hi, M, dtype=np.float64)
    f_grid = _kernel_eval((val_grid[:, None] - trim_v[None, :]) / h_f, kernel_id).sum(axis=1) / (N_trim * h_f)

    F_raw = integrate.cumulative_trapezoid(f_grid, val_grid, initial=0.0)
    f_cdf_mass = float(F_raw[-1])
    if not math.isfinite(f_cdf_mass) or f_cdf_mass <= 1e-15:
        raise ValueError(f"Degenerate or non-finite valuation CDF mass: {f_cdf_mass}")
    F_grid = F_raw / f_cdf_mass
    f_norm = f_grid / f_cdf_mass

    integ = I * (I - 1) * val_grid * (F_grid ** (I - 2)) * (1.0 - F_grid) * f_norm
    dv = val_grid[1] - val_grid[0]
    if not math.isfinite(dv) or not np.all(np.isfinite(integ)):
        raise ValueError("Non-finite Myerson revenue integrand")
    tail = np.zeros(M, dtype=np.float64)
    for m in range(M - 2, -1, -1):
        tail[m] = tail[m + 1] + 0.5 * dv * (integ[m] + integ[m + 1])
    rev_grid = I * val_grid * (F_grid ** (I - 1)) * (1.0 - F_grid) + tail
    if not np.all(np.isfinite(rev_grid)):
        raise ValueError("Non-finite Myerson revenue curve")
    best_m = int(np.argmax(rev_grid))
    rev_no_reserve = float(rev_grid[0])
    opt_reserve = float(val_grid[best_m])
    rev_opt_reserve = float(rev_grid[best_m])

    # Bootstrap
    if B == 0:
        v_pt_lo = v_pt_hi = v_unif_lo = v_unif_hi = v_grid_b.copy()
        f_pt_lo = f_pt_hi = f_unif_lo = f_unif_hi = f_grid.copy()
        v_se = np.zeros(M, dtype=np.float64)
        f_se = np.zeros(M, dtype=np.float64)
        shading_ci_lo = shading_ci_hi = mean_shading
        markup_ci_lo = markup_ci_hi = mean_markup
        sup_t_crit_v = sup_t_crit_f = 0.0
    else:
        # Auction contribution matrices (L, M) and (L, N_trim)
        A_G_grid = np.zeros((L, M), dtype=np.float64)
        A_g_grid = np.zeros((L, M), dtype=np.float64)
        A_G_trim = np.zeros((L, N_trim), dtype=np.float64)
        A_g_trim = np.zeros((L, N_trim), dtype=np.float64)
        for l_idx in range(L):
            ab = bids_2d[l_idx]
            A_G_grid[l_idx] = (ab[None, :] <= b_grid[:, None]).sum(axis=1) / N
            A_g_grid[l_idx] = _kernel_eval((b_grid[:, None] - ab[None, :]) / h_G, kernel_id).sum(axis=1) / (N * h_G)
            A_G_trim[l_idx] = (ab[None, :] <= trim_b[:, None]).sum(axis=1) / N
            A_g_trim[l_idx] = _kernel_eval((trim_b[:, None] - ab[None, :]) / h_G, kernel_id).sum(axis=1) / (N * h_G)

        W = _splitmix64_weights(L, B, seed)  # (B, L)
        G_r_grid = W @ A_G_grid  # (B, M)
        g_r_grid = W @ A_g_grid
        v_boot = np.where(g_r_grid > 1e-15, b_grid[None, :] + G_r_grid / ((I - 1) * g_r_grid), v_grid_b[None, :])

        G_r_trim = W @ A_G_trim  # (B, N_trim)
        g_r_trim = W @ A_g_trim
        W_trim = W[:, trim_auc]  # (B, N_trim)

        f_boot = np.zeros((B, M), dtype=np.float64)
        shade_boot = np.zeros(B, dtype=np.float64)
        markup_boot = np.zeros(B, dtype=np.float64)

        for r in range(B):
            act = (W_trim[r] > 0.0) & (g_r_trim[r] > 1e-15)
            if not np.any(act):
                shade_boot[r] = mean_shading
                markup_boot[r] = mean_markup
                f_boot[r] = f_grid
                continue
            w_a = W_trim[r, act]
            b_a = trim_b[act]
            diff_a = G_r_trim[r, act] / ((I - 1) * g_r_trim[r, act])
            v_a = b_a + diff_a
            W_T = float(w_a.sum())
            shade_boot[r] = float((w_a * np.where(v_a > 1e-15, diff_a / v_a, 0.0)).sum() / W_T)
            markup_boot[r] = float((w_a * np.where(b_a > 1e-15, diff_a / b_a, 0.0)).sum() / W_T)
            K_a = _kernel_eval((val_grid[:, None] - v_a[None, :]) / h_f, kernel_id)
            f_boot[r] = (K_a @ w_a) / (W_T * h_f)

        v_se = np.std(v_boot, axis=0, ddof=1)
        f_se = np.std(f_boot, axis=0, ddof=1)

        sup_t_v = np.zeros(B, dtype=np.float64)
        for m in range(M):
            if v_se[m] > 1e-12:
                sup_t_v = np.maximum(sup_t_v, np.abs(v_boot[:, m] - v_grid_b[m]) / v_se[m])
        sup_t_f = np.zeros(B, dtype=np.float64)
        for m in range(M):
            if f_se[m] > 1e-12:
                sup_t_f = np.maximum(sup_t_f, np.abs(f_boot[:, m] - f_grid[m]) / f_se[m])

        sup_t_crit_v = float(np.quantile(sup_t_v, 0.95, method="linear"))
        sup_t_crit_f = float(np.quantile(sup_t_f, 0.95, method="linear"))

        v_pt_lo = np.quantile(v_boot, 0.025, axis=0, method="linear")
        v_pt_hi = np.quantile(v_boot, 0.975, axis=0, method="linear")
        v_unif_lo = v_grid_b - sup_t_crit_v * v_se
        v_unif_hi = v_grid_b + sup_t_crit_v * v_se

        f_pt_lo = np.quantile(f_boot, 0.025, axis=0, method="linear")
        f_pt_hi = np.quantile(f_boot, 0.975, axis=0, method="linear")
        f_unif_lo = np.maximum(0.0, f_grid - sup_t_crit_f * f_se)
        f_unif_hi = f_grid + sup_t_crit_f * f_se

        shading_ci_lo, shading_ci_hi = map(float, np.quantile(shade_boot, [0.025, 0.975], method="linear"))
        markup_ci_lo, markup_ci_hi = map(float, np.quantile(markup_boot, [0.025, 0.975], method="linear"))

    elapsed_ms = 1000.0 * (time.perf_counter() - t0)

    return {
        "L": L,
        "I": I,
        "N": N,
        "N_trim": N_trim,
        "M": M,
        "B": B,
        "kernel_id": kernel_id,
        "compute_ms": elapsed_ms,
        "b_min": b_min,
        "b_max": b_max,
        "h_G": h_G,
        "h_f": h_f,
        "trim_lo": trim_lo,
        "trim_hi": trim_hi,
        "mean_bid_trim": mean_bid_trim,
        "mean_v_trim": mean_v_trim,
        "mean_shading": mean_shading,
        "mean_markup": mean_markup,
        "shading_ci_lo": shading_ci_lo,
        "shading_ci_hi": shading_ci_hi,
        "markup_ci_lo": markup_ci_lo,
        "markup_ci_hi": markup_ci_hi,
        "rev_no_reserve": rev_no_reserve,
        "opt_reserve": opt_reserve,
        "rev_opt_reserve": rev_opt_reserve,
        "sup_t_crit_v": sup_t_crit_v,
        "sup_t_crit_f": sup_t_crit_f,
        "f_cdf_mass": f_cdf_mass,
        "G_bid": G_bid,
        "g_bid": g_bid,
        "v_bid": v_bid,
        "trim_flag": trim_flag,
        "b_grid": b_grid,
        "G_grid": G_grid,
        "g_grid": g_grid,
        "v_grid_b": v_grid_b,
        "shade_grid": shade_grid,
        "v_pt_lo": v_pt_lo,
        "v_pt_hi": v_pt_hi,
        "v_unif_lo": v_unif_lo,
        "v_unif_hi": v_unif_hi,
        "v_se": v_se,
        "val_grid": val_grid,
        "f_grid": f_grid,
        "F_grid": F_grid,
        "rev_grid": rev_grid,
        "f_pt_lo": f_pt_lo,
        "f_pt_hi": f_pt_hi,
        "f_unif_lo": f_unif_lo,
        "f_unif_hi": f_unif_hi,
        "f_se": f_se,
    }
