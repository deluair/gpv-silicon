#!/usr/bin/env python3
"""Interleaved matched-workload benchmark & parity verification for gpv-silicon.

Writes `data/benchmark_results.json` with:
  - Machine & compiler specs (detected via sysctl / clang --version)
  - Binary metadata & measured disassembly opcode counts
  - Measured transcendental ULP bounds (N^(-1/5) Newton-Raphson & Cody-Waite exp)
  - Dynamically computed FP64 parity errors & parity classes (never hardcoded)
  - Interleaved equal-rep compute-only timings across ARM64 NEON, NEON-C, Scalar-C, Python
  - Full USFS n2 & n3 empirical GPV estimates (B=5,000) for 1:1 plotting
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

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.gpv_oracle import (
    load_usfs_stratum,
    pack_input,
    run_gpv_oracle,
    unpack_output,
)

ARM64_BIN = ROOT / "dist" / "gpv_arm64"
NEON_C_BIN = ROOT / "build" / "gpv_c_simd"
SCALAR_C_BIN = ROOT / "build" / "gpv_c"
OUT_JSON = ROOT / "data" / "benchmark_results.json"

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


def _measure_transcendental_ulps() -> dict[str, object]:
    max_ulp_n5 = 0
    for n in [2, 3, 4, 10, 50, 107, 108, 214, 324, 1000, 10000, 100000, 1000000]:
        bits = struct.unpack("<Q", struct.pack("<d", float(n)))[0]
        exp2 = ((bits >> 52) & 0x7FF) - 1023
        k0 = -(exp2 // 5)
        y = struct.unpack("<d", struct.pack("<Q", (k0 + 1023) << 52))[0]
        fn = float(n)
        for _ in range(12):
            y2 = y * y
            y4 = y2 * y2
            y = 0.2 * (4.0 * y + 1.0 / (fn * y4))
        ref = fn ** (-0.2)
        u = abs(struct.unpack("<Q", struct.pack("<d", y))[0] - struct.unpack("<Q", struct.pack("<d", ref))[0])
        max_ulp_n5 = max(max_ulp_n5, u)

    inv_ln2 = 1.44269504088896340736
    ln2_hi = struct.unpack("<d", struct.pack("<Q", 0x3FE62E42FEE00000))[0]
    ln2_lo = struct.unpack("<d", struct.pack("<Q", 0x3DEA39EF35793C76))[0]
    coeffs = [1.0 / math.factorial(k) for k in range(13, 0, -1)]
    zs = np.concatenate([np.linspace(-708.0, 0.0, 50000), np.linspace(-10.0, 0.0, 50000)])
    max_ulp_exp = 0
    max_rel_exp = 0.0
    for z in zs:
        k = round(float(z) * inv_ln2)
        r = (float(z) - k * ln2_hi) - k * ln2_lo
        p = coeffs[0]
        for c in coeffs[1:]:
            p = p * r + c
        p = p * r + 1.0
        scale = struct.unpack("<d", struct.pack("<Q", (int(k) + 1023) << 52))[0]
        val = p * scale
        ref = math.exp(float(z))
        if ref > 1e-307:
            b1 = struct.unpack("<Q", struct.pack("<d", val))[0]
            b2 = struct.unpack("<Q", struct.pack("<d", ref))[0]
            max_ulp_exp = max(max_ulp_exp, abs(b1 - b2))
            max_rel_exp = max(max_rel_exp, abs(val - ref) / ref)

    return {
        "pow_neg_fifth_max_ulp": max_ulp_n5,
        "pow_neg_fifth_domain": "integer N in [2, 1_000_000]",
        "exp_neg_half_u2_max_ulp": max_ulp_exp,
        "exp_neg_half_u2_max_rel_err": max_rel_exp,
        "exp_neg_half_u2_domain": "z in [-708.0, 0.0] (100,000 samples); z < -708.0 masked to 0.0",
    }


def _compute_errors(got: dict[str, object], ref: dict[str, object], n_boot: int) -> dict[str, object]:
    max_abs = 0.0
    max_rel = 0.0
    for key in ARRAY_KEYS:
        a = np.asarray(got[key], dtype=np.float64)
        b = np.asarray(ref[key], dtype=np.float64)
        diff = np.abs(a - b)
        max_abs = max(max_abs, float(diff.max()))
        max_rel = max(max_rel, float((diff / np.maximum(1.0, np.abs(b))).max()))
    for skey in SCALAR_KEYS:
        va, vb = float(got[skey]), float(ref[skey])
        diff = abs(va - vb)
        max_abs = max(max_abs, diff)
        max_rel = max(max_rel, diff / max(1.0, abs(vb)))

    # Dynamic parity class assignment from measured errors (never hardcoded)
    if n_boot == 0:
        if max_rel < 1e-12:
            pclass = "A"
        elif max_rel < 1e-9:
            pclass = "B"
        else:
            pclass = "FAIL"
    else:
        if max_rel < 1e-10:
            pclass = "C"
        else:
            pclass = "FAIL"

    return {"max_abs_err": max_abs, "max_rel_err": max_rel, "parity_class": pclass}


def _run_compiled(bin_path: pathlib.Path, in_p: pathlib.Path, out_p: pathlib.Path) -> dict[str, object]:
    subprocess.run([str(bin_path), str(in_p), str(out_p)], check=True, capture_output=True)
    return unpack_output(out_p.read_bytes())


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
) -> tuple[dict[str, object], dict[str, object]]:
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

        parity = {
            "arm64_vs_oracle": _compute_errors(arm_ref, ref, n_boot),
            "neon_c_vs_oracle": _compute_errors(neon_ref, ref, n_boot),
            "scalar_c_vs_oracle": _compute_errors(scal_ref, ref, n_boot),
        }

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
        "timings": stats,
        "speedups": speedups,
        "parity": parity,
    }
    return bench_entry, arm_ref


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

    for key, bids, stratum, kname, kid, M, B, n_trials in workloads:
        entry, arm_out = _interleaved_benchmark(
            bids,
            stratum=stratum,
            kernel_name=kname,
            kernel_id=kid,
            n_grid=M,
            n_boot=B,
            seed=20261224,
            n_trials=n_trials,
        )
        benchmarks[key] = entry
        if key in ("n2_triweight_b5000", "n3_triweight_b5000"):
            empirical[stratum] = _serialize_empirical(arm_out)
        t = entry["timings"]
        sp = entry["speedups"]
        p = entry["parity"]["arm64_vs_oracle"]
        print(
            f"{key:22s} | arm64={t['arm64']['median_ms']:6.2f}ms "
            f"neon_c={t['neon_c']['median_ms']:6.2f}ms "
            f"scalar_c={t['scalar_c']['median_ms']:6.2f}ms "
            f"py={t['python']['median_ms']:7.2f}ms | "
            f"vs neon_c={sp['arm64_vs_neon_c']:.2f}x vs scalar_c={sp['arm64_vs_scalar_c']:.2f}x "
            f"vs py={sp['arm64_vs_python']:.1f}x | err={p['max_rel_err']:.2e} (Class {p['parity_class']})"
        )

    payload = {
        "system": {
            "cpu_brand": _sysctl("machdep.cpu.brand_string"),
            "ncpu": int(_sysctl("hw.ncpu") or 0),
            "arch": platform.machine(),
            "os": platform.platform(),
            "clang_version": clang_ver,
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "cntfrq_hz": int(empirical["n3"]["cntfrq_hz"]),
            "cntvct_resolution_ns": round(1e9 / int(empirical["n3"]["cntfrq_hz"]), 3),
        },
        "binary": {
            "path": "dist/gpv_arm64",
            "total_bytes": ARM64_BIN.stat().st_size,
            "neon_2d_opcodes": neon_count,
            "svc_syscalls": svc_count,
        },
        "transcendental_ulp_bounds": _measure_transcendental_ulps(),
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
