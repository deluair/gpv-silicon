#!/usr/bin/env python3
"""Interleaved matched-workload benchmark & parity verification for gpv-silicon.

Writes `data/benchmark_results.json` with:
  - Machine, compiler & per-engine CNTFRQ_EL0 timer specs
  - Binary metadata & measured disassembly opcode counts
  - Direct binary transcendental ULP measurements on `dist/gpv_arm64` PLUS
    exhaustive fused-FMA verification across all N in [2, 1_000_000] & z in [-708, 0]
  - Dynamically computed true relative & absolute FP64 parity errors (fails loudly on FAIL/NaN)
  - Interleaved equal-rep compute-only timings across ARM64 NEON, NEON-C, Scalar-C, Python
  - Full USFS n2 & n3 empirical GPV estimates (B=5,000), inverse-bid monotonicity
    diagnostics, Myerson right-truncation cutoff sensitivity (q92/q95/q98/q100 at M=64 & M=256),
    and auction-clustered bootstrap SEs/95% percentile CIs for Myerson reserve counterfactuals.
"""

from __future__ import annotations

import json
import math
import os
import pathlib
import platform
import re
import struct
import subprocess
import sys
import tempfile

# Force single-threaded BLAS/Accelerate so Python/NumPy matches single-threaded ARM64/C
# and avoids multithreaded spinlock jitter under concurrent host load.
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
from scipy import integrate

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.gpv_oracle import (
    _kernel_eval,
    _silverman_bw,
    _splitmix64_weights,
    load_usfs_stratum,
    pack_input,
    run_gpv_oracle,
    unpack_output,
)

ARM64_BIN = ROOT / "dist" / "gpv_arm64"
NEON_C_BIN = ROOT / "build" / "gpv_c_simd"
SCALAR_C_BIN = ROOT / "build" / "gpv_c"
OUT_JSON = ROOT / "data" / "benchmark_results.json"
REL_ZERO_THRESH = 1e-12

ARRAY_KEYS = (
    "G_bid",
    "g_bid",
    "v_bid",
    "trim_flag",
    "b_grid",
    "G_grid",
    "g_grid",
    "v_grid_b",
    "shade_grid",
    "v_pt_lo",
    "v_pt_hi",
    "v_unif_lo",
    "v_unif_hi",
    "v_se",
    "val_grid",
    "f_grid",
    "F_grid",
    "rev_grid",
    "f_pt_lo",
    "f_pt_hi",
    "f_unif_lo",
    "f_unif_hi",
    "f_se",
)

SCALAR_KEYS = (
    "b_min",
    "b_max",
    "h_G",
    "h_f",
    "trim_lo",
    "trim_hi",
    "mean_bid_trim",
    "mean_v_trim",
    "mean_shading",
    "mean_markup",
    "shading_ci_lo",
    "shading_ci_hi",
    "markup_ci_lo",
    "markup_ci_hi",
    "rev_no_reserve",
    "opt_reserve",
    "rev_opt_reserve",
    "sup_t_crit_v",
    "sup_t_crit_f",
    "f_cdf_mass",
)


def _sysctl(key: str) -> str:
    res = subprocess.run(["sysctl", "-n", key], check=False, capture_output=True, text=True)
    return res.stdout.strip() if res.returncode == 0 else "unknown"


def _ulp_distance(a: float, b: float) -> int:
    ba = struct.unpack("<Q", struct.pack("<d", float(a)))[0]
    bb = struct.unpack("<Q", struct.pack("<d", float(b)))[0]
    return abs(ba - bb)


def _run_compiled(bin_path: pathlib.Path, in_p: pathlib.Path, out_p: pathlib.Path) -> dict[str, object]:
    subprocess.run([str(bin_path), str(in_p), str(out_p)], check=True, capture_output=True)
    return unpack_output(out_p.read_bytes())


def _measure_transcendental_ulps() -> dict[str, object]:
    """Measure ULP bounds directly on `dist/gpv_arm64` AND exhaustively via fused-FMA C."""
    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)

        # 1. Direct binary measurement of N^(-1/5) via h_G(dist/gpv_arm64) vs h_G(gpv_c libm pow)
        direct_n_cases = [8, 81, 214, 324, 1586, 1708, 2213, 4096]
        binary_pow_max_ulp = 0
        binary_pow_worst_n = 0
        for n_val in direct_n_cases:
            I_val = 3 if (n_val % 3 == 0) else 2
            L_val = n_val // I_val
            # Deterministic non-degenerate positive bids
            arr = np.linspace(10.0, 110.0, L_val * I_val, dtype=np.float64).reshape(L_val, I_val)
            inp = tdp / f"pow_{n_val}.in"
            out_a = tdp / f"pow_{n_val}.arm.out"
            out_c = tdp / f"pow_{n_val}.c.out"
            inp.write_bytes(pack_input(arr, n_grid=8, n_boot=0, kernel_id=2, rho=0.5))
            ra = _run_compiled(ARM64_BIN, inp, out_a)
            rc = _run_compiled(SCALAR_C_BIN, inp, out_c)
            u = _ulp_distance(float(ra["h_G"]), float(rc["h_G"]))
            if u >= binary_pow_max_ulp:
                binary_pow_max_ulp = u
                binary_pow_worst_n = n_val

        # 2. Direct binary measurement of NEON exp(z) via Stage-2 Gaussian f_grid on dist/gpv_arm64 vs gpv_c libm exp
        # Two bids at 0.0 and two at 100.0 (L=2, I=2, N=4, h_G=1, rho=0):
        # trim_v has 2 entries at v0 = sqrt(2*pi) ~ 2.5066 and 2 entries at v1 ~ 105.013.
        # On val_grid in [v0, v0 + 38.0], the v1 cluster is >= 64.5 away (z < -2080 -> exact 0.0),
        # so f_grid[m] = 0.5 / sqrt(2*pi) * exp(-0.5 * (val - v0)^2) spans z in [-722.0, 0.0]!
        exp_bids = np.array([[0.0, 0.0], [100.0, 100.0]], dtype=np.float64)
        v0 = math.sqrt(2.0 * math.pi)
        inp_e = tdp / "exp.in"
        out_ea = tdp / "exp.arm.out"
        out_ec = tdp / "exp.c.out"
        inp_e.write_bytes(
            pack_input(
                exp_bids,
                n_grid=2048,
                n_boot=0,
                kernel_id=2,
                rho=0.0,
                h_G_override=1.0,
                h_f_override=1.0,
                b_grid_lo=0.0,
                b_grid_hi=1.0,
                v_grid_lo=v0,
                v_grid_hi=v0 + 38.0,
            )
        )
        rea = _run_compiled(ARM64_BIN, inp_e, out_ea)
        rec = _run_compiled(SCALAR_C_BIN, inp_e, out_ec)
        val_g = np.asarray(rea["val_grid"], dtype=np.float64)
        fa = np.asarray(rea["f_grid"], dtype=np.float64)
        fc = np.asarray(rec["f_grid"], dtype=np.float64)
        z_vals = -0.5 * ((val_g - v0) ** 2)
        in_dom = z_vals >= -708.0
        below_dom = z_vals < -708.0
        assert np.all(fa[below_dom] == 0.0), "exp(z < -708) did not mask to exact 0.0 in dist/gpv_arm64"
        binary_exp_max_ulp = 0
        binary_exp_max_rel = 0.0
        for a_val, c_val in zip(fa[in_dom], fc[in_dom]):
            u = _ulp_distance(float(a_val), float(c_val))
            binary_exp_max_ulp = max(binary_exp_max_ulp, u)
            if c_val > 0.0:
                binary_exp_max_rel = max(binary_exp_max_rel, abs(float(a_val) - float(c_val)) / float(c_val))

        # 3. Exhaustive fused-FMA C scan across ALL 999,999 integers N in [2, 1_000_000]
        #    and 200,000 samples across z in [-708.0, 0.0] (no silent ref <= 1e-307 exclusion)
        c_src = tdp / "ulp_scan.c"
        c_bin = tdp / "ulp_scan"
        c_src.write_text(
            r"""
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static uint64_t f64_bits(double x) { uint64_t u; memcpy(&u, &x, 8); return u; }
static double bits_f64(uint64_t u) { double x; memcpy(&x, &u, 8); return x; }

static double pow_neg_fifth_emitted(uint64_t n) {
    double fn = (double)n;
    uint64_t b = f64_bits(fn);
    uint64_t exp2 = ((b >> 52) & 0x7FF) - 1023;
    uint64_t k0 = exp2 / 5;
    double y = bits_f64((1023 - k0) << 52);
    for (int i = 0; i < 12; ++i) {
        double y2 = y * y;
        double y4 = y2 * y2;
        double diff = (1.0 / (fn * y4)) - y;
        y = fma(0.2, diff, y);
    }
    return y;
}

static double exp_neon_emitted(double z) {
    if (z < -708.0) return 0.0;
    double z_safe = fmax(z, -708.0);
    double inv_ln2 = 1.44269504088896340736;
    double ln2_hi = bits_f64(0x3FE62E42FEE00000ULL);
    double ln2_lo = bits_f64(0x3DEA39EF35793C76ULL);
    double k = rint(z_safe * inv_ln2);
    double r = fma(-k, ln2_hi, z_safe);
    r = fma(-k, ln2_lo, r);
    static const double c[13] = {
        1.0/6227020800.0, 1.0/479001600.0, 1.0/39916800.0, 1.0/3628800.0,
        1.0/362880.0, 1.0/40320.0, 1.0/5040.0, 1.0/720.0,
        1.0/120.0, 1.0/24.0, 1.0/6.0, 1.0/2.0, 1.0
    };
    double p = c[0];
    for (int i = 1; i < 13; ++i) p = fma(p, r, c[i]);
    p = fma(p, r, 1.0);
    int64_t ki = (int64_t)k;
    double scale = bits_f64((uint64_t)(ki + 1023) << 52);
    return p * scale;
}

int main(void) {
    uint64_t max_up = 0, worst_n = 0;
    for (uint64_t n = 2; n <= 1000000; ++n) {
        double ref = pow((double)n, -0.2);
        uint64_t br = f64_bits(ref), bg = f64_bits(pow_neg_fifth_emitted(n));
        uint64_t u = bg > br ? bg - br : br - bg;
        if (u > max_up) { max_up = u; worst_n = n; }
    }
    uint64_t max_ue = 0;
    double max_rel_e = 0.0;
    for (int i = 0; i <= 200000; ++i) {
        double z = -708.0 + 708.0 * ((double)i / 200000.0);
        double got = exp_neon_emitted(z);
        double ref = exp(z);
        uint64_t bg = f64_bits(got), br = f64_bits(ref);
        uint64_t u = bg > br ? bg - br : br - bg;
        if (u > max_ue) max_ue = u;
        if (ref > 0.0) {
            double rel = fabs(got - ref) / ref;
            if (rel > max_rel_e) max_rel_e = rel;
        }
    }
    printf("{\"pow_max_ulp\": %llu, \"pow_worst_n\": %llu, \"exp_max_ulp\": %llu, \"exp_max_rel\": %.17g}\n",
           (unsigned long long)max_up, (unsigned long long)worst_n,
           (unsigned long long)max_ue, max_rel_e);
    return 0;
}
""",
            encoding="utf-8",
        )
        subprocess.run(["clang", "-O3", "-mcpu=native", "-fno-fast-math", str(c_src), "-o", str(c_bin), "-lm"], check=True)
        scan = json.loads(subprocess.run([str(c_bin)], check=True, capture_output=True, text=True).stdout)

    return {
        "pow_neg_fifth_binary_max_ulp": int(binary_pow_max_ulp),
        "pow_neg_fifth_binary_worst_n": int(binary_pow_worst_n),
        "pow_neg_fifth_binary_tested_ns": direct_n_cases,
        "pow_neg_fifth_exhaustive_max_ulp": int(scan["pow_max_ulp"]),
        "pow_neg_fifth_exhaustive_worst_n": int(scan["pow_worst_n"]),
        "pow_neg_fifth_domain": "all 999,999 integers N in [2, 1_000_000] (fused FMA recurrence + direct dist/gpv_arm64 checks)",
        "exp_binary_max_ulp": int(binary_exp_max_ulp),
        "exp_binary_max_rel_err": float(binary_exp_max_rel),
        "exp_binary_grid_points": int(in_dom.sum()),
        "exp_exhaustive_max_ulp": int(scan["exp_max_ulp"]),
        "exp_exhaustive_max_rel_err": float(scan["exp_max_rel"]),
        "exp_domain": "z in [-708.0, 0.0] (200,001 fused-FMA samples + direct dist/gpv_arm64 Stage-2 Gaussian grid); z < -708.0 masked to exact 0.0",
    }


DENSITY_SE_KEYS = (
    "g_bid",
    "g_grid",
    "f_grid",
    "F_grid",
    "v_se",
    "f_se",
)


def _compute_errors(got: dict[str, object], ref: dict[str, object], n_boot: int) -> dict[str, object]:
    """Compute NaN-proof max absolute error, true relative error (|ref| > 1e-12), and density/SE true relative error."""
    max_abs = 0.0
    max_rel = 0.0
    max_density_se_rel = 0.0
    max_abs_near_zero = 0.0
    worst_rel_field = ""

    for key in ARRAY_KEYS:
        a = np.asarray(got[key], dtype=np.float64)
        b = np.asarray(ref[key], dtype=np.float64)
        if a.shape != b.shape or not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            return {
                "max_abs_err": float("inf"),
                "max_rel_err": float("inf"),
                "max_density_se_rel_err": float("inf"),
                "max_abs_near_zero": float("inf"),
                "worst_rel_field": key,
                "parity_class": "FAIL",
                "non_finite": True,
            }
        diff = np.abs(a - b)
        max_abs = max(max_abs, float(diff.max()))
        nz = np.abs(b) > REL_ZERO_THRESH
        if np.any(nz):
            cur_rel = float((diff[nz] / np.abs(b[nz])).max())
            if cur_rel > max_rel:
                max_rel = cur_rel
                worst_rel_field = key
            if key in DENSITY_SE_KEYS:
                max_density_se_rel = max(max_density_se_rel, cur_rel)
        if np.any(~nz):
            max_abs_near_zero = max(max_abs_near_zero, float(diff[~nz].max()))

    for skey in SCALAR_KEYS:
        va, vb = float(got[skey]), float(ref[skey])
        if not (math.isfinite(va) and math.isfinite(vb)):
            return {
                "max_abs_err": float("inf"),
                "max_rel_err": float("inf"),
                "max_density_se_rel_err": float("inf"),
                "max_abs_near_zero": float("inf"),
                "worst_rel_field": skey,
                "parity_class": "FAIL",
                "non_finite": True,
            }
        diff = abs(va - vb)
        max_abs = max(max_abs, diff)
        if abs(vb) > REL_ZERO_THRESH:
            cur_rel = diff / abs(vb)
            if cur_rel > max_rel:
                max_rel = cur_rel
                worst_rel_field = skey
        else:
            max_abs_near_zero = max(max_abs_near_zero, diff)

    if n_boot == 0:
        if max_rel < 1e-12 and max_density_se_rel < 1e-12 and max_abs_near_zero < 1e-12:
            pclass = "A"
        elif max_rel < 1e-9 and max_density_se_rel < 1e-9 and max_abs_near_zero < 1e-9:
            pclass = "B"
        else:
            pclass = "FAIL"
    else:
        # Strict <1e-11 true rel err on small densities/SEs, <1e-8 overall (accounts for
        # zero-crossing cancellation in v_unif_lo = v_hat - crit*se when abs_err < 1e-10)
        if max_rel < 1e-8 and max_density_se_rel < 1e-11 and max_abs < 1e-10 and max_abs_near_zero < 1e-10:
            pclass = "C"
        else:
            pclass = "FAIL"

    return {
        "max_abs_err": max_abs,
        "max_rel_err": max_rel,
        "max_density_se_rel_err": max_density_se_rel,
        "max_abs_near_zero": max_abs_near_zero,
        "worst_rel_field": worst_rel_field,
        "rel_zero_threshold": REL_ZERO_THRESH,
        "parity_class": pclass,
    }


def _monotonicity_diagnostic(b_grid: np.ndarray, v_grid_b: np.ndarray) -> dict[str, object]:
    """Automated GPV rationalizability diagnostic checking strict monotonicity v'(b) > 0."""
    dv = np.diff(v_grid_b)
    neg_idx = np.where(dv < 0.0)[0]
    intervals = [
        {
            "step": int(i),
            "b_from": round(float(b_grid[i]), 6),
            "b_to": round(float(b_grid[i + 1]), 6),
            "v_from": round(float(v_grid_b[i]), 6),
            "v_to": round(float(v_grid_b[i + 1]), 6),
            "dv": round(float(dv[i]), 6),
        }
        for i in neg_idx
    ]
    if len(neg_idx) > 0:
        first_i = int(neg_idx[0])
        last_i = int(neg_idx[-1])
        peak_v = float(v_grid_b[first_i])
        trough_v = float(v_grid_b[last_i + 1])
        total_drop = peak_v - trough_v
    else:
        first_i = last_i = -1
        peak_v = trough_v = total_drop = 0.0
    return {
        "n_grid_steps": len(dv),
        "n_decreasing_steps": len(neg_idx),
        "is_strictly_increasing": len(neg_idx) == 0,
        "b_grid_min": round(float(b_grid[0]), 6),
        "b_grid_max": round(float(b_grid[-1]), 6),
        "first_violation_b": round(float(b_grid[first_i]), 6) if first_i >= 0 else None,
        "last_violation_b": round(float(b_grid[last_i + 1]), 6) if last_i >= 0 else None,
        "peak_v_before_decline": round(peak_v, 6) if first_i >= 0 else None,
        "trough_v_after_decline": round(trough_v, 6) if last_i >= 0 else None,
        "total_decline_usd": round(total_drop, 6),
        "decreasing_intervals": intervals,
    }


def _myerson_cutoff_sensitivity(bids: np.ndarray, kernel_id: int = 0) -> list[dict[str, object]]:
    """Run dist/gpv_arm64 across right-truncation cutoffs (q92, q95, q98, q100) and grid resolutions (M=64, 256)."""
    base = run_gpv_oracle(bids, n_grid=64, n_boot=0, kernel_id=kernel_id, rho=1.0)
    trim_v = np.asarray(base["v_bid"])[np.asarray(base["trim_flag"]) > 0.5]
    rows: list[dict[str, object]] = []
    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        for M in (64, 256):
            for q in (0.92, 0.95, 0.98, 1.00):
                v_hi = float(np.quantile(trim_v, q, method="linear"))
                inp = tdp / f"sens_m{M}_q{int(q * 100)}.in"
                outp = tdp / f"sens_m{M}_q{int(q * 100)}.out"
                inp.write_bytes(
                    pack_input(bids, n_grid=M, n_boot=0, kernel_id=kernel_id, rho=1.0, v_grid_lo=0.0, v_grid_hi=v_hi)
                )
                res = _run_compiled(ARM64_BIN, inp, outp)
                r0 = float(res["rev_no_reserve"])
                rs = float(res["opt_reserve"])
                rr = float(res["rev_opt_reserve"])
                mass = float(res["f_cdf_mass"])
                vg = np.asarray(res["val_grid"], dtype=np.float64)
                rows.append(
                    {
                        "M": M,
                        "quantile_cutoff": q,
                        "label": "q100 (full trimmed)" if q == 1.0 else f"q{round(q * 100)}",
                        "v_grid_hi": round(v_hi, 6),
                        "grid_step_dv": round(float(vg[1] - vg[0]), 6),
                        "f_cdf_mass": round(mass, 6),
                        "excluded_tail_mass_pct": round(100.0 * (1.0 - mass), 4),
                        "rev_no_reserve": round(r0, 6),
                        "opt_reserve": round(rs, 6),
                        "rev_opt_reserve": round(rr, 6),
                        "rev_gain_usd": round(rr - r0, 6),
                        "rev_gain_pct": round(100.0 * (rr - r0) / r0, 6),
                    }
                )
    return rows


def _myerson_bootstrap_uncertainty(
    bids: np.ndarray, *, n_grid: int = 64, n_boot: int = 5000, kernel_id: int = 0, seed: int = 20261224
) -> dict[str, object]:
    """Compute auction-clustered bootstrap SEs & 95% percentile CIs for Myerson reserve outputs + fallback counts."""
    L, I = bids.shape
    flat = bids.ravel()
    N = flat.size
    h_G = _silverman_bw(flat, kernel_id)
    trim_lo, trim_hi = float(flat.min()) + h_G, float(flat.max()) - h_G
    u_all = (flat[:, None] - flat[None, :]) / h_G
    G_bid = (flat[None, :] <= flat[:, None]).mean(axis=1)
    g_bid = _kernel_eval(u_all, kernel_id).sum(axis=1) / (N * h_G)
    trim_mask = (flat >= trim_lo) & (flat <= trim_hi)
    trim_idx = np.flatnonzero(trim_mask)
    trim_auc = trim_idx // I
    trim_b = flat[trim_mask]
    trim_v = trim_b + G_bid[trim_mask] / ((I - 1) * g_bid[trim_mask])
    N_trim = trim_b.size

    b_grid = np.linspace(float(np.quantile(trim_b, 0.05)), float(np.quantile(trim_b, 0.95)), n_grid)
    h_f = _silverman_bw(trim_v, kernel_id)
    val_grid = np.linspace(0.0, float(np.quantile(trim_v, 0.92)), n_grid)
    dv = float(val_grid[1] - val_grid[0])

    A_g_grid = np.zeros((L, n_grid), dtype=np.float64)
    A_G_trim = np.zeros((L, N_trim), dtype=np.float64)
    A_g_trim = np.zeros((L, N_trim), dtype=np.float64)
    for l_idx in range(L):
        ab = bids[l_idx]
        A_g_grid[l_idx] = _kernel_eval((b_grid[:, None] - ab[None, :]) / h_G, kernel_id).sum(axis=1) / (N * h_G)
        A_G_trim[l_idx] = (ab[None, :] <= trim_b[:, None]).sum(axis=1) / N
        A_g_trim[l_idx] = _kernel_eval((trim_b[:, None] - ab[None, :]) / h_G, kernel_id).sum(axis=1) / (N * h_G)

    W = _splitmix64_weights(L, n_boot, seed)
    grid_sparse_fallbacks = int(((W @ A_g_grid) <= 1e-15).sum())
    G_r_trim = W @ A_G_trim
    g_r_trim = W @ A_g_trim
    W_trim = W[:, trim_auc]

    def _myerson_summary(f_vals: np.ndarray) -> tuple[float, float, float, float] | None:
        F_raw = integrate.cumulative_trapezoid(f_vals, val_grid, initial=0.0)
        mass = float(F_raw[-1])
        if not math.isfinite(mass) or mass <= 1e-15:
            return None
        F_r = F_raw / mass
        fn_r = f_vals / mass
        integ = I * (I - 1) * val_grid * (F_r ** (I - 2)) * (1.0 - F_r) * fn_r
        tail = np.zeros(n_grid, dtype=np.float64)
        for m in range(n_grid - 2, -1, -1):
            tail[m] = tail[m + 1] + 0.5 * dv * (integ[m] + integ[m + 1])
        rev = I * val_grid * (F_r ** (I - 1)) * (1.0 - F_r) + tail
        if not np.all(np.isfinite(rev)) or rev[0] <= 0.0:
            return None
        bm = int(np.argmax(rev))
        return float(rev[0]), float(val_grid[bm]), float(rev[bm]), float(100.0 * (rev[bm] - rev[0]) / rev[0])

    f_full = _kernel_eval((val_grid[:, None] - trim_v[None, :]) / h_f, kernel_id).sum(axis=1) / (N_trim * h_f)
    full_point = _myerson_summary(f_full)
    if full_point is None:
        raise ValueError("Degenerate full-sample Myerson revenue curve")
    r0_full, rs_full, rr_full, dg_full = full_point

    empty_trim_draws = 0
    r0_b = np.zeros(n_boot, dtype=np.float64)
    rs_b = np.zeros(n_boot, dtype=np.float64)
    rr_b = np.zeros(n_boot, dtype=np.float64)
    dg_b = np.zeros(n_boot, dtype=np.float64)

    for r in range(n_boot):
        act = (W_trim[r] > 0.0) & (g_r_trim[r] > 1e-15)
        if not np.any(act):
            empty_trim_draws += 1
            r0_b[r], rs_b[r], rr_b[r], dg_b[r] = r0_full, rs_full, rr_full, dg_full
            continue
        w_a = W_trim[r, act]
        b_a = trim_b[act]
        v_a = b_a + G_r_trim[r, act] / ((I - 1) * g_r_trim[r, act])
        W_T = float(w_a.sum())
        f_r = (_kernel_eval((val_grid[:, None] - v_a[None, :]) / h_f, kernel_id) @ w_a) / (W_T * h_f)
        draw_point = _myerson_summary(f_r)
        if draw_point is None:
            empty_trim_draws += 1
            r0_b[r], rs_b[r], rr_b[r], dg_b[r] = r0_full, rs_full, rr_full, dg_full
            continue
        r0_b[r], rs_b[r], rr_b[r], dg_b[r] = draw_point

    def _summ(arr: np.ndarray) -> dict[str, float]:
        lo, hi = np.quantile(arr, [0.025, 0.975], method="linear")
        return {
            "se": round(float(np.std(arr, ddof=1)), 6),
            "ci_lo_95": round(float(lo), 6),
            "ci_hi_95": round(float(hi), 6),
        }

    return {
        "n_boot": n_boot,
        "seed": seed,
        "grid_step_dv": round(dv, 6),
        "seller_valuation_v0": 0.0,
        "support_truncation_quantile": 0.92,
        "sparse_grid_fallback_cells": grid_sparse_fallbacks,
        "total_grid_bootstrap_cells": int(n_boot * n_grid),
        "empty_trim_fallback_draws": empty_trim_draws,
        "rev_no_reserve": _summ(r0_b),
        "opt_reserve": _summ(rs_b),
        "rev_opt_reserve": _summ(rr_b),
        "rev_gain_pct": _summ(dg_b),
    }


def _interleaved_benchmark(
    bids: np.ndarray,
    *,
    stratum: str,
    kernel_name: str,
    kernel_id: int,
    n_grid: int,
    n_boot: int,
    seed: int,
    n_trials: int,
) -> tuple[dict[str, object], dict[str, object], dict[str, int]]:
    """Run 1 warmup + n_trials interleaved equal-rep trials across all 4 engines."""
    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        in_p = tdp / "in.bin"
        out_p = tdp / "out.bin"
        in_p.write_bytes(pack_input(bids, n_grid=n_grid, n_boot=n_boot, kernel_id=kernel_id, seed=seed, rho=1.0))

        # Reference oracle run + warmup for compiled binaries
        ref = run_gpv_oracle(bids, n_grid=n_grid, n_boot=n_boot, kernel_id=kernel_id, seed=seed, rho=1.0)
        arm_ref = _run_compiled(ARM64_BIN, in_p, out_p)
        neon_ref = _run_compiled(NEON_C_BIN, in_p, out_p)
        scal_ref = _run_compiled(SCALAR_C_BIN, in_p, out_p)

        cntfrqs = {
            "arm64": int(arm_ref["cntfrq_hz"]),
            "neon_c": int(neon_ref["cntfrq_hz"]),
            "scalar_c": int(scal_ref["cntfrq_hz"]),
        }

        parity = {
            "arm64_vs_oracle": _compute_errors(arm_ref, ref, n_boot),
            "neon_c_vs_oracle": _compute_errors(neon_ref, ref, n_boot),
            "scalar_c_vs_oracle": _compute_errors(scal_ref, ref, n_boot),
        }
        for pname, pval in parity.items():
            if pval["parity_class"] == "FAIL":
                raise RuntimeError(f"Parity FAIL on {stratum}/{kernel_name}/B={n_boot} ({pname}): {pval}")

        engines = ["arm64", "neon_c", "scalar_c", "python"]
        samples: dict[str, list[float]] = {e: [] for e in engines}

        for trial in range(n_trials):
            # Rotate order across trials to eliminate thermal/cache drift bias
            order = engines[trial % len(engines) :] + engines[: trial % len(engines)]
            for eng in order:
                if eng == "arm64":
                    r = _run_compiled(ARM64_BIN, in_p, out_p)
                    samples[eng].append(float(r["compute_ms"]))
                elif eng == "neon_c":
                    r = _run_compiled(NEON_C_BIN, in_p, out_p)
                    samples[eng].append(float(r["compute_ms"]))
                elif eng == "scalar_c":
                    r = _run_compiled(SCALAR_C_BIN, in_p, out_p)
                    samples[eng].append(float(r["compute_ms"]))
                else:
                    r = run_gpv_oracle(bids, n_grid=n_grid, n_boot=n_boot, kernel_id=kernel_id, seed=seed, rho=1.0)
                    samples[eng].append(float(r["compute_ms"]))

    stats: dict[str, dict[str, float]] = {}
    for eng, vals in samples.items():
        arr = np.array(vals, dtype=np.float64)
        med = float(np.median(arr))
        stats[eng] = {
            "median_ms": med,
            "p25_ms": float(np.percentile(arr, 25)),
            "p75_ms": float(np.percentile(arr, 75)),
            "min_ms": float(arr.min()),
            "max_ms": float(arr.max()),
            "reps_per_sec": (n_boot / (med / 1000.0)) if n_boot > 0 and med > 0 else 0.0,
        }

    med_arm = stats["arm64"]["median_ms"]
    speedups = {
        "arm64_vs_neon_c": stats["neon_c"]["median_ms"] / med_arm,
        "arm64_vs_scalar_c": stats["scalar_c"]["median_ms"] / med_arm,
        "arm64_vs_python": stats["python"]["median_ms"] / med_arm,
    }

    bench_entry = {
        "stratum": stratum,
        "L": int(bids.shape[0]),
        "I": int(bids.shape[1]),
        "N": int(bids.size),
        "M": n_grid,
        "B": n_boot,
        "kernel": kernel_name,
        "kernel_id": kernel_id,
        "seed": seed,
        "n_trials": n_trials,
        "cntfrq_hz_by_engine": cntfrqs,
        "timings": stats,
        "speedups": speedups,
        "parity": parity,
    }
    return bench_entry, arm_ref, cntfrqs


def _serialize_empirical(res: dict[str, object]) -> dict[str, object]:
    out: dict[str, object] = {}
    for k, v in res.items():
        if isinstance(v, np.ndarray):
            out[k] = [round(float(x), 8) for x in v]
        else:
            out[k] = v
    return out


def main() -> int:
    dis = subprocess.run(["otool", "-tvj", str(ARM64_BIN)], check=True, capture_output=True, text=True).stdout
    neon_count = sum(1 for ln in dis.splitlines() if re.search(r"\.2d\b", ln))
    svc_count = sum(1 for ln in dis.splitlines() if re.search(r"\bsvc\s+#0x80\b", ln))
    instr_count = sum(1 for ln in dis.splitlines() if re.match(r"^[0-9a-f]{16}\s+", ln))
    clang_ver = subprocess.run(["clang", "--version"], check=True, capture_output=True, text=True).stdout.splitlines()[0]

    b2, _ = load_usfs_stratum(ROOT / "data" / "usfs_timber_n2.csv")
    b3, _ = load_usfs_stratum(ROOT / "data" / "usfs_timber_n3.csv")

    workloads = [
        ("n3_triweight_b0", b3, "n3", "triweight", 0, 64, 0, 7),
        ("n2_triweight_b0", b2, "n2", "triweight", 0, 64, 0, 7),
        ("n3_epanech_b0", b3, "n3", "epanechnikov", 1, 64, 0, 7),
        ("n3_gaussian_b0", b3, "n3", "gaussian", 2, 64, 0, 7),
        ("n3_triweight_b5000", b3, "n3", "triweight", 0, 64, 5000, 7),
        ("n2_triweight_b5000", b2, "n2", "triweight", 0, 64, 5000, 7),
        ("n3_epanech_b5000", b3, "n3", "epanechnikov", 1, 64, 5000, 7),
        ("n3_gaussian_b5000", b3, "n3", "gaussian", 2, 64, 5000, 7),
        ("n3_triweight_b10000", b3, "n3", "triweight", 0, 64, 10000, 5),
    ]

    benchmarks: dict[str, object] = {}
    empirical: dict[str, object] = {}
    recorded_cntfrqs: dict[str, int] = {}

    for key, bids, stratum, kname, kid, M, B, n_trials in workloads:
        entry, arm_out, cntfrqs = _interleaved_benchmark(
            bids,
            stratum=stratum,
            kernel_name=kname,
            kernel_id=kid,
            n_grid=M,
            n_boot=B,
            seed=20261224,
            n_trials=n_trials,
        )
        recorded_cntfrqs = cntfrqs
        benchmarks[key] = entry
        if key in ("n2_triweight_b5000", "n3_triweight_b5000"):
            emp = _serialize_empirical(arm_out)
            emp["monotonicity_diagnostic"] = _monotonicity_diagnostic(
                np.asarray(arm_out["b_grid"], dtype=np.float64),
                np.asarray(arm_out["v_grid_b"], dtype=np.float64),
            )
            emp["myerson_support_sensitivity"] = _myerson_cutoff_sensitivity(bids, kernel_id=0)
            emp["myerson_bootstrap_ci"] = _myerson_bootstrap_uncertainty(
                bids, n_grid=M, n_boot=B, kernel_id=0, seed=20261224
            )
            empirical[stratum] = emp
        t = entry["timings"]
        sp = entry["speedups"]
        p = entry["parity"]["arm64_vs_oracle"]
        print(
            f"{key:22s} | arm64={t['arm64']['median_ms']:6.2f}ms "
            f"neon_c={t['neon_c']['median_ms']:6.2f}ms "
            f"scalar_c={t['scalar_c']['median_ms']:6.2f}ms "
            f"py={t['python']['median_ms']:7.2f}ms | "
            f"vs neon_c={sp['arm64_vs_neon_c']:.2f}x vs scalar_c={sp['arm64_vs_scalar_c']:.2f}x "
            f"vs py={sp['arm64_vs_python']:.1f}x | true_rel={p['max_rel_err']:.2e} abs={p['max_abs_err']:.2e} (Class {p['parity_class']})"
        )

    ulp_bounds = _measure_transcendental_ulps()
    print(f"ULP bounds: {json.dumps(ulp_bounds)}")

    payload = {
        "system": {
            "cpu_brand": _sysctl("machdep.cpu.brand_string"),
            "ncpu": int(_sysctl("hw.ncpu") or 0),
            "arch": platform.machine(),
            "os": platform.platform(),
            "clang_version": clang_ver,
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "cntfrq_hz_by_engine": recorded_cntfrqs,
            "cntvct_resolution_ns_by_engine": {
                eng: round(1e9 / hz, 3) for eng, hz in recorded_cntfrqs.items()
            },
        },
        "binary": {
            "path": "dist/gpv_arm64",
            "total_bytes": ARM64_BIN.stat().st_size,
            "instruction_count": instr_count,
            "neon_2d_opcodes": neon_count,
            "svc_syscalls": svc_count,
        },
        "transcendental_ulp_bounds": ulp_bounds,
        "benchmarks": benchmarks,
        "empirical_usfs": empirical,
    }

    with OUT_JSON.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    print(f"Wrote {OUT_JSON} ({OUT_JSON.stat().st_size} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
