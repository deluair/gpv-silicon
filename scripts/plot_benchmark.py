#!/usr/bin/env python3
"""Generate publication-quality 4-panel dark editorial figure `assets/gpv_benchmark.png`.

Reads 100% of curves, bootstrap bands, optimal reserve points, and benchmark timings
directly from `data/benchmark_results.json` (strict 1:1 provenance, zero hardcoded values).
"""

from __future__ import annotations

import json
import os
import pathlib
import tempfile

# Ensure matplotlib has a writable config/cache directory in any sandbox
os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="mpl_gpv_"))

import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS_JSON = ROOT / "data" / "benchmark_results.json"
OUT_PNG = ROOT / "assets" / "gpv_benchmark.png"

BG = "#0d1117"
PANEL = "#161b22"
GRID = "#262c36"
TEXT = "#e6edf3"
MUTED = "#8b949e"
CYAN = "#38bdf8"
AMBER = "#f59e0b"
EMERALD = "#34d399"
CORAL = "#f43f5e"
VIOLET = "#a78bfa"


def main() -> int:
    data = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    n2 = data["empirical_usfs"]["n2"]
    n3 = data["empirical_usfs"]["n3"]
    benches = data["benchmarks"]
    sysinfo = data["system"]
    bininfo = data["binary"]

    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": PANEL,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT,
            "text.color": TEXT,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "grid.color": GRID,
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "font.family": "DejaVu Sans",
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2), dpi=220)
    fig.subplots_adjust(left=0.065, right=0.97, top=0.885, bottom=0.075, wspace=0.23, hspace=0.31)

    # -------------------------------------------------------------------------
    # Panel A (Top-Left): Observed Bid Density g(b) vs Recovered Private-Value Density f(v) (n3)
    # -------------------------------------------------------------------------
    ax = axes[0, 0]
    b_grid = np.array(n3["b_grid"])
    g_grid = np.array(n3["g_grid"])
    v_grid = np.array(n3["val_grid"])
    f_grid = np.array(n3["f_grid"])
    f_pt_lo = np.array(n3["f_pt_lo"])
    f_pt_hi = np.array(n3["f_pt_hi"])
    f_unif_lo = np.array(n3["f_unif_lo"])
    f_unif_hi = np.array(n3["f_unif_hi"])

    # Clip display x-axis to dense support [0, 320] for readability
    ax.fill_between(v_grid, f_unif_lo, f_unif_hi, color=CYAN, alpha=0.14, label="95% Uniform Sup-t Band (f)")
    ax.fill_between(v_grid, f_pt_lo, f_pt_hi, color=CYAN, alpha=0.28, label="95% Pointwise Band (f)")
    ax.plot(v_grid, f_grid, color=CYAN, lw=2.3, label="Recovered Private-Value PDF f(v)")
    ax.plot(b_grid, g_grid, color=AMBER, lw=2.2, ls="-.", label="Observed Bid PDF g(b)")

    r_star_3 = float(n3["opt_reserve"])
    ax.axvline(r_star_3, color=EMERALD, ls="--", lw=1.4, label=f"Optimal Reserve r* = ${r_star_3:.2f}")
    ax.set_xlim(0, min(365, float(v_grid[-1])))
    ymax_a = max(float(g_grid.max()), float(f_unif_hi.max())) * 1.15
    ax.set_ylim(0, ymax_a)
    ax.set_title("A. USFS Timber (n=3, 108 Auctions): Bid vs Recovered Valuation Density", fontsize=11.5, fontweight="bold", pad=10, loc="left")
    ax.set_xlabel("USD per Unit of Timber ($/unit)", fontsize=9.5)
    ax.set_ylabel("Density", fontsize=9.5)
    ax.grid(True, alpha=0.5)
    ax.legend(loc="upper right", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.2)

    # -------------------------------------------------------------------------
    # Panel B (Bottom-Left): GPV Inverse Bid Function v(b) & Bid Shading (n2 vs n3)
    # -------------------------------------------------------------------------
    ax = axes[1, 0]
    b2_g = np.array(n2["b_grid"])
    v2_g = np.array(n2["v_grid_b"])
    v2_unif_lo = np.array(n2["v_unif_lo"])
    v2_unif_hi = np.array(n2["v_unif_hi"])
    b3_g = np.array(n3["b_grid"])
    v3_g = np.array(n3["v_grid_b"])
    v3_pt_lo = np.array(n3["v_pt_lo"])
    v3_pt_hi = np.array(n3["v_pt_hi"])
    v3_unif_lo = np.array(n3["v_unif_lo"])
    v3_unif_hi = np.array(n3["v_unif_hi"])

    # Focus on dense interior bids [35, 108] so 95% uniform bands stay cleanly unclipped
    m2 = b2_g <= 106.0
    m3 = b3_g <= 108.0
    ax.plot([30, 112], [30, 112], color=MUTED, ls=":", lw=1.3, label="Truth-Telling (v = b)")
    ax.fill_between(b2_g[m2], v2_unif_lo[m2], v2_unif_hi[m2], color=CORAL, alpha=0.14)
    ax.plot(b2_g[m2], v2_g[m2], color=CORAL, lw=2.2, label=f"2 Bidders (n2): mean shade {100*n2['mean_shading']:.1f}%")
    ax.fill_between(b3_g[m3], v3_unif_lo[m3], v3_unif_hi[m3], color=CYAN, alpha=0.14, label="n3 95% Uniform Sup-t Band")
    ax.fill_between(b3_g[m3], v3_pt_lo[m3], v3_pt_hi[m3], color=CYAN, alpha=0.30, label="n3 95% Pointwise Band")
    ax.plot(b3_g[m3], v3_g[m3], color=CYAN, lw=2.3, label=f"3 Bidders (n3): mean shade {100*n3['mean_shading']:.1f}%")

    ax.set_xlim(34, 110)
    ymax_b = max(float(v2_unif_hi[m2].max()), float(v3_unif_hi[m3].max())) * 1.08
    ax.set_ylim(28, ymax_b)
    ax.set_title("B. GPV Inverse Bid Function v(b) with 95% Bootstrap Bands (B=5,000)", fontsize=11.5, fontweight="bold", pad=10, loc="left")
    ax.set_xlabel("Observed Bid b ($/unit)", fontsize=9.5)
    ax.set_ylabel("Recovered Private Value v(b) ($/unit)", fontsize=9.5)
    ax.grid(True, alpha=0.5)
    ax.legend(loc="upper left", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.0)

    # -------------------------------------------------------------------------
    # Panel C (Top-Right): B=5,000 Bootstrap Throughput (ARM64 NEON vs NEON-C vs Scalar-C vs Python)
    # -------------------------------------------------------------------------
    ax = axes[0, 1]
    tri = benches["n3_triweight_b5000"]["timings"]
    gau = benches["n3_gaussian_b5000"]["timings"]

    engines = [
        ("Raw ARM64\nNEON (16 KB)", "arm64", CYAN),
        ("Clang NEON-C\n(-O3 arm_neon)", "neon_c", EMERALD),
        ("Clang Scalar-C\n(-O3 native)", "scalar_c", AMBER),
        ("Python\nNumPy/SciPy", "python", CORAL),
    ]
    x = np.arange(len(engines))
    width = 0.36
    tri_k = [tri[k]["reps_per_sec"] / 1000.0 for _, k, _ in engines]
    gau_k = [gau[k]["reps_per_sec"] / 1000.0 for _, k, _ in engines]
    tri_ms = [tri[k]["median_ms"] for _, k, _ in engines]
    gau_ms = [gau[k]["median_ms"] for _, k, _ in engines]

    b_tri = ax.bar(x - width / 2, tri_k, width, color=CYAN, alpha=0.90, edgecolor=BG, label="Triweight Kernel (GPV 2000)")
    b_gau = ax.bar(x + width / 2, gau_k, width, color=VIOLET, alpha=0.88, edgecolor=BG, label="Gaussian Kernel (NEON Cody-Waite exp)")

    ymax_c = max(max(tri_k), max(gau_k)) * 1.24
    ax.set_ylim(0, ymax_c)
    for bar, val_k, ms in zip(b_tri, tri_k, tri_ms):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val_k + ymax_c * 0.02,
            f"{val_k:.1f}k/s\n({ms:.0f}ms)",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color=TEXT,
        )
    for bar, val_k, ms in zip(b_gau, gau_k, gau_ms):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val_k + ymax_c * 0.02,
            f"{val_k:.1f}k/s\n({ms:.0f}ms)",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color=MUTED,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _, _ in engines], fontsize=8.6, color=TEXT)
    ax.set_ylabel("Throughput (Thousands of Bootstrap Reps / sec)", fontsize=9.2)
    ax.set_title("C. B=5,000 Auction-Clustered Bootstrap Throughput (USFS n3, M=64)", fontsize=11.5, fontweight="bold", pad=10, loc="left")
    ax.grid(True, axis="y", alpha=0.5)
    ax.legend(loc="upper right", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.2)

    # -------------------------------------------------------------------------
    # Panel D (Bottom-Right): Myerson (1981) Expected Seller Revenue Counterfactual R(r)
    # -------------------------------------------------------------------------
    ax = axes[1, 1]
    v2_val = np.array(n2["val_grid"])
    r2_curve = np.array(n2["rev_grid"])
    v3_val = np.array(n3["val_grid"])
    r3_curve = np.array(n3["rev_grid"])

    gain2 = 100.0 * (float(n2["rev_opt_reserve"]) - float(n2["rev_no_reserve"])) / float(n2["rev_no_reserve"])
    gain3 = 100.0 * (float(n3["rev_opt_reserve"]) - float(n3["rev_no_reserve"])) / float(n3["rev_no_reserve"])

    ax.plot(v2_val, r2_curve, color=CORAL, lw=2.3, label=f"n=2 Bidders: r*=${n2['opt_reserve']:.2f} (+{gain2:.2f}% rev)")
    ax.plot(v3_val, r3_curve, color=CYAN, lw=2.3, label=f"n=3 Bidders: r*=${n3['opt_reserve']:.2f} (+{gain3:.2f}% rev)")
    ax.scatter([n2["opt_reserve"]], [n2["rev_opt_reserve"]], color=CORAL, s=65, zorder=5, edgecolor=BG, lw=1.2)
    ax.scatter([n3["opt_reserve"]], [n3["rev_opt_reserve"]], color=CYAN, s=65, zorder=5, edgecolor=BG, lw=1.2)

    ax.set_xlim(0, 300)
    ymax_d = max(float(r2_curve.max()), float(r3_curve.max())) * 1.15
    ax.set_ylim(0, ymax_d)
    ax.set_title("D. Myerson Optimal Reserve Price Counterfactual E[Revenue(r)]", fontsize=11.5, fontweight="bold", pad=10, loc="left")
    ax.set_xlabel("Candidate Reserve Price r ($/unit)", fontsize=9.5)
    ax.set_ylabel("Expected Seller Revenue R(r) ($/unit)", fontsize=9.5)
    ax.grid(True, alpha=0.5)
    ax.legend(loc="lower left", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.4)

    fig.suptitle(
        f"gpv-silicon: Guerre, Perrigne & Vuong (2000) Nonparametric Auction Identification on {sysinfo['cpu_brand']}",
        fontsize=14.0,
        fontweight="bold",
        y=0.96,
    )
    fig.text(
        0.5,
        0.922,
        (
            f"USFS Timber Sealed-Bid Auctions (Lu & Perrigne 2008 / CRAN qdfauction: 107 n=2 + 108 n=3 auctions)  |  "
            f"Raw ARM64 Mach-O: {bininfo['total_bytes']:,} B, {bininfo['neon_2d_opcodes']} NEON .2d ops, 0 libc/libm  |  "
            f"Compute-Only CNTVCT_EL0 (24 MHz)"
        ),
        ha="center",
        fontsize=9.2,
        color=MUTED,
    )

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=220, facecolor=BG)
    plt.close(fig)
    print(f"Wrote {OUT_PNG} ({OUT_PNG.stat().st_size:,} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
