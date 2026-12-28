"""Exact FP64 parity, monotonicity diagnostics, direct ULP checks, and safety tests."""

from __future__ import annotations

import math
import pathlib
import platform
import struct
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.gpv_oracle import (
    GPV_MAGIC,
    GPV_VERSION,
    OUT_HDR_BYTES,
    load_usfs_stratum,
    pack_input,
    run_gpv_oracle,
    unpack_output,
)
from scripts.benchmark import _myerson_bootstrap_uncertainty

ARM64_BIN = ROOT / "dist" / "gpv_arm64"
NEON_C_BIN = ROOT / "build" / "gpv_c_simd"
SCALAR_C_BIN = ROOT / "build" / "gpv_c"
REL_ZERO_THRESH = 1e-12
IS_MACOS_ARM64 = sys.platform == "darwin" and platform.machine() == "arm64"
ACTIVE_ENGINES: list[tuple[str, pathlib.Path]] = (
    [("arm64", ARM64_BIN), ("neon_c", NEON_C_BIN), ("scalar_c", SCALAR_C_BIN)]
    if IS_MACOS_ARM64
    else [("scalar_c", SCALAR_C_BIN)]
)
ACTIVE_BINS: list[pathlib.Path] = [p for _, p in ACTIVE_ENGINES]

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


def _ulp_distance(a: float, b: float) -> int:
    ba = struct.unpack("<Q", struct.pack("<d", float(a)))[0]
    bb = struct.unpack("<Q", struct.pack("<d", float(b)))[0]
    return abs(ba - bb)


def _run_bin(bin_path: pathlib.Path, payload: bytes, tmp_path: pathlib.Path, tag: str) -> tuple[dict[str, object], int]:
    in_p = tmp_path / f"{tag}.in.bin"
    out_p = tmp_path / f"{tag}.out.bin"
    in_p.write_bytes(payload)
    res = subprocess.run([str(bin_path), str(in_p), str(out_p)], check=False, capture_output=True, text=True, timeout=15)
    assert res.returncode == 0, f"{bin_path.name} failed rc={res.returncode}: {res.stdout} {res.stderr}"
    raw = out_p.read_bytes()
    return unpack_output(raw), len(raw)


def _measure_errors(got: dict[str, object], ref: dict[str, object]) -> tuple[float, float, float]:
    """Return (max_true_rel_err, max_abs_err, max_abs_near_zero) with strict finiteness checks."""
    max_rel = 0.0
    max_abs = 0.0
    max_near0 = 0.0
    for key in ARRAY_KEYS:
        a = np.asarray(got[key], dtype=np.float64)
        b = np.asarray(ref[key], dtype=np.float64)
        assert a.shape == b.shape and np.all(np.isfinite(a)) and np.all(np.isfinite(b)), f"Non-finite in {key}"
        diff = np.abs(a - b)
        max_abs = max(max_abs, float(diff.max()))
        nz = np.abs(b) > REL_ZERO_THRESH
        if np.any(nz):
            max_rel = max(max_rel, float((diff[nz] / np.abs(b[nz])).max()))
        if np.any(~nz):
            max_near0 = max(max_near0, float(diff[~nz].max()))
    for skey in SCALAR_KEYS:
        va = float(got[skey])
        vb = float(ref[skey])
        assert math.isfinite(va) and math.isfinite(vb), f"Non-finite scalar {skey}"
        diff = abs(va - vb)
        max_abs = max(max_abs, diff)
        if abs(vb) > REL_ZERO_THRESH:
            max_rel = max(max_rel, diff / abs(vb))
        else:
            max_near0 = max(max_near0, diff)
    return max_rel, max_abs, max_near0


@pytest.mark.parametrize("stratum", ["n2", "n3"])
@pytest.mark.parametrize("kernel_id", [0, 1, 2])
def test_stage1_stage2_exact_fp64_parity(stratum: str, kernel_id: int, tmp_path: pathlib.Path) -> None:
    bids, _ = load_usfs_stratum(ROOT / "data" / f"usfs_timber_{stratum}.csv")
    ref = run_gpv_oracle(bids, n_grid=64, n_boot=0, kernel_id=kernel_id, rho=1.0)
    payload = pack_input(bids, n_grid=64, n_boot=0, kernel_id=kernel_id, rho=1.0)

    for ename, bpath in ACTIVE_ENGINES:
        got, _ = _run_bin(bpath, payload, tmp_path, f"{stratum}_k{kernel_id}_{ename}")
        assert got["N_trim"] == ref["N_trim"] and got["N"] == ref["N"] and got["M"] == ref["M"]
        rel_err, abs_err, near0_err = _measure_errors(got, ref)
        assert rel_err < 1e-12 and near0_err < 1e-12 and abs_err < 1e-10, (
            f"{stratum} k={kernel_id} {ename} true_rel={rel_err:.3e} abs={abs_err:.3e} near0={near0_err:.3e}"
        )


@pytest.mark.parametrize("stratum", ["n2", "n3"])
@pytest.mark.parametrize("kernel_id", [0, 1, 2])
def test_seeded_bootstrap_parity_and_invariants(stratum: str, kernel_id: int, tmp_path: pathlib.Path) -> None:
    bids, _ = load_usfs_stratum(ROOT / "data" / f"usfs_timber_{stratum}.csv")
    ref = run_gpv_oracle(bids, n_grid=64, n_boot=500, kernel_id=kernel_id, seed=20261224, rho=1.0)
    payload = pack_input(bids, n_grid=64, n_boot=500, kernel_id=kernel_id, seed=20261224, rho=1.0)

    for ename, bpath in ACTIVE_ENGINES:
        got, _ = _run_bin(bpath, payload, tmp_path, f"{stratum}_boot_k{kernel_id}_{ename}")
        rel_err, abs_err, near0_err = _measure_errors(got, ref)
        assert rel_err < 1e-10 and near0_err < 1e-10 and abs_err < 1e-10, (
            f"{stratum} boot k={kernel_id} {ename} true_rel={rel_err:.3e} abs={abs_err:.3e} near0={near0_err:.3e}"
        )

        # Econometric & statistical invariants (strict `and`)
        v_grid = np.asarray(got["v_grid_b"])
        b_grid = np.asarray(got["b_grid"])
        val_grid = np.asarray(got["val_grid"])
        rev_grid = np.asarray(got["rev_grid"])
        v_pt_lo = np.asarray(got["v_pt_lo"])
        v_pt_hi = np.asarray(got["v_pt_hi"])
        v_unif_lo = np.asarray(got["v_unif_lo"])
        v_unif_hi = np.asarray(got["v_unif_hi"])
        f_unif_lo = np.asarray(got["f_unif_lo"])
        best_idx = int(np.argmax(rev_grid))
        assert np.all(v_grid > b_grid) and np.all(v_pt_hi >= v_pt_lo)
        assert np.all(v_unif_hi >= v_unif_lo) and np.all(f_unif_lo >= 0.0)
        assert float(got["sup_t_crit_v"]) > 1.96 and float(got["sup_t_crit_f"]) > 1.96
        assert float(got["rev_opt_reserve"]) == pytest.approx(float(rev_grid[best_idx]), rel=0.0, abs=1e-12)
        assert float(got["opt_reserve"]) == pytest.approx(float(val_grid[best_idx]), rel=0.0, abs=1e-12)
        assert float(got["rev_opt_reserve"]) > float(got["rev_no_reserve"])
        assert float(got["shading_ci_lo"]) < float(got["mean_shading"]) < float(got["shading_ci_hi"])


def test_odd_grid_size_parity_all_engines(tmp_path: pathlib.Path) -> None:
    """Verify odd M=37 across all 3 binaries with exact byte-size and boundary checks (zero OOB overrun)."""
    bids, _ = load_usfs_stratum(ROOT / "data" / "usfs_timber_n3.csv")
    M = 37
    ref = run_gpv_oracle(bids, n_grid=M, n_boot=200, kernel_id=0, seed=77, rho=1.0)
    payload = pack_input(bids, n_grid=M, n_boot=200, kernel_id=0, seed=77, rho=1.0)
    expected_bytes = OUT_HDR_BYTES + (4 * bids.size + 19 * M) * 8

    for ename, bpath in ACTIVE_ENGINES:
        got, nbytes = _run_bin(bpath, payload, tmp_path, f"odd_m37_{ename}")
        rel_err, _, near0_err = _measure_errors(got, ref)
        # Verify exact output length & that adjacent packed arrays right after odd-M boundary (v_se -> val_grid) stay exact
        assert nbytes == expected_bytes and got["M"] == M
        assert float(got["val_grid"][0]) == 0.0 and float(got["v_se"][M - 1]) == pytest.approx(float(ref["v_se"][M - 1]), rel=1e-12)
        assert rel_err < 1e-10 and near0_err < 1e-10


def test_inverse_bid_monotonicity_diagnostic(tmp_path: pathlib.Path) -> None:
    """Automated GPV rationalizability diagnostic: detect n2 sparse upper-tail violation & verify n3 monotonicity."""
    b2, _ = load_usfs_stratum(ROOT / "data" / "usfs_timber_n2.csv")
    b3, _ = load_usfs_stratum(ROOT / "data" / "usfs_timber_n3.csv")
    p2 = pack_input(b2, n_grid=64, n_boot=0, kernel_id=0, rho=1.0)
    p3 = pack_input(b3, n_grid=64, n_boot=0, kernel_id=0, rho=1.0)

    for ename, bpath in ACTIVE_ENGINES:
        r2, _ = _run_bin(bpath, p2, tmp_path, f"mono_n2_{ename}")
        r3, _ = _run_bin(bpath, p3, tmp_path, f"mono_n3_{ename}")
        dv2 = np.diff(np.asarray(r2["v_grid_b"], dtype=np.float64))
        dv3 = np.diff(np.asarray(r3["v_grid_b"], dtype=np.float64))
        neg2 = np.where(dv2 < 0.0)[0]
        neg3 = np.where(dv3 < 0.0)[0]
        # n2 has 8 consecutive finite-sample sparse-tail declines on steps 45..52 (b in [115.63, 127.20])
        assert len(neg2) == 8 and list(neg2) == list(range(45, 53))
        # n3 is strictly increasing across the entire bid grid
        assert len(neg3) == 0


@pytest.mark.skipif(not IS_MACOS_ARM64, reason="requires macOS Apple Silicon to execute dist/gpv_arm64")
def test_direct_binary_transcendental_ulp_bounds(tmp_path: pathlib.Path) -> None:
    """Directly measure N^(-1/5) and NEON exp(z) ULP bounds on the compiled dist/gpv_arm64 binary."""
    # 1. N^(-1/5) via h_G(dist/gpv_arm64) vs h_G(gpv_c libm pow) including N=81 and worst-case N=2213
    for n_val in (81, 214, 324, 1586, 1708, 2213):
        I_val = 3 if (n_val % 3 == 0) else 2
        L_val = n_val // I_val
        arr = np.linspace(10.0, 110.0, L_val * I_val, dtype=np.float64).reshape(L_val, I_val)
        payload = pack_input(arr, n_grid=8, n_boot=0, kernel_id=2, rho=0.5)
        ra, _ = _run_bin(ARM64_BIN, payload, tmp_path, f"ulp_pow_arm_{n_val}")
        rc, _ = _run_bin(SCALAR_C_BIN, payload, tmp_path, f"ulp_pow_c_{n_val}")
        assert _ulp_distance(float(ra["h_G"]), float(rc["h_G"])) <= 2

    # 2. 2-wide NEON exp(z) via Stage-2 Gaussian f_grid across z in [-722.0, 0.0]
    exp_bids = np.array([[0.0, 0.0], [100.0, 100.0]], dtype=np.float64)
    v0 = math.sqrt(2.0 * math.pi)
    payload = pack_input(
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
    ra, _ = _run_bin(ARM64_BIN, payload, tmp_path, "ulp_exp_arm")
    rc, _ = _run_bin(SCALAR_C_BIN, payload, tmp_path, "ulp_exp_c")
    val_g = np.asarray(ra["val_grid"], dtype=np.float64)
    fa = np.asarray(ra["f_grid"], dtype=np.float64)
    fc = np.asarray(rc["f_grid"], dtype=np.float64)
    z_vals = -0.5 * ((val_g - v0) ** 2)
    assert np.all(fa[z_vals < -708.0] == 0.0)
    max_u = max(_ulp_distance(float(a), float(c)) for a, c in zip(fa[z_vals >= -708.0], fc[z_vals >= -708.0]))
    assert max_u <= 2


def test_descriptive_shading_across_usfs_strata(tmp_path: pathlib.Path) -> None:
    """Descriptive check: 3-bidder USFS stratum exhibits lower mean bid shading than 2-bidder stratum."""
    b2, _ = load_usfs_stratum(ROOT / "data" / "usfs_timber_n2.csv")
    b3, _ = load_usfs_stratum(ROOT / "data" / "usfs_timber_n3.csv")
    primary_bin = ARM64_BIN if IS_MACOS_ARM64 else SCALAR_C_BIN
    r2, _ = _run_bin(primary_bin, pack_input(b2, n_grid=64, n_boot=0, kernel_id=0), tmp_path, "comp_n2")
    r3, _ = _run_bin(primary_bin, pack_input(b3, n_grid=64, n_boot=0, kernel_id=0), tmp_path, "comp_n3")
    assert float(r2["mean_shading"]) > float(r3["mean_shading"]) and float(r3["mean_shading"]) > 0.15


def test_odd_m_odd_b_page_boundary_regression(tmp_path: pathlib.Path) -> None:
    """Regression test for P0 odd-M x odd-B 16 KiB mmap boundary overrun (L=2, I=2, M=21, B=247)."""
    bids = np.array([[20.0, 40.0], [60.0, 80.0]], dtype=np.float64)
    M, B = 21, 247
    ref = run_gpv_oracle(bids, n_grid=M, n_boot=B, kernel_id=0, seed=1337, rho=0.0)
    payload = pack_input(bids, n_grid=M, n_boot=B, kernel_id=0, seed=1337, rho=0.0)
    expected_bytes = OUT_HDR_BYTES + (4 * bids.size + 19 * M) * 8

    for ename, bpath in ACTIVE_ENGINES:
        got, nbytes = _run_bin(bpath, payload, tmp_path, f"odd_mb_{ename}")
        rel_err, abs_err, near0_err = _measure_errors(got, ref)
        assert nbytes == expected_bytes and got["M"] == M and got["B"] == B
        assert rel_err < 1e-10 and abs_err < 1e-10 and near0_err < 1e-10


@pytest.mark.parametrize("n_boot", [0, 200])
def test_higher_bidder_count_i5_parity(n_boot: int, tmp_path: pathlib.Path) -> None:
    """Exercise I=5 (F^(I-2) loop with I-2=3 >= 3) across B=0 and seeded bootstrap."""
    rng = np.random.default_rng(20261227)
    bids = rng.uniform(15.0, 140.0, size=(24, 5)).astype(np.float64)
    ref = run_gpv_oracle(bids, n_grid=32, n_boot=n_boot, kernel_id=0, seed=4242, rho=0.5)
    payload = pack_input(bids, n_grid=32, n_boot=n_boot, kernel_id=0, seed=4242, rho=0.5)

    for ename, bpath in ACTIVE_ENGINES:
        got, _ = _run_bin(bpath, payload, tmp_path, f"i5_b{n_boot}_{ename}")
        rel_err, abs_err, near0_err = _measure_errors(got, ref)
        assert got["I"] == 5 and got["L"] == 24
        assert rel_err < 1e-10 and abs_err < 1e-10 and near0_err < 1e-10


def test_custom_grid_and_bandwidth_overrides_parity(tmp_path: pathlib.Path) -> None:
    """Exercise explicit positive b_grid_lo/hi, v_grid_lo/hi, h_G_override, and h_f_override."""
    bids, _ = load_usfs_stratum(ROOT / "data" / "usfs_timber_n3.csv")
    kwargs = {
        "n_grid": 25,
        "n_boot": 101,
        "kernel_id": 1,
        "seed": 9001,
        "rho": 0.8,
        "h_G_override": 28.0,
        "h_f_override": 50.0,
        "b_grid_lo": 45.0,
        "b_grid_hi": 135.0,
        "v_grid_lo": 25.0,
        "v_grid_hi": 320.0,
    }
    ref = run_gpv_oracle(bids, **kwargs)
    payload = pack_input(bids, **kwargs)

    for ename, bpath in ACTIVE_ENGINES:
        got, _ = _run_bin(bpath, payload, tmp_path, f"custom_ovr_{ename}")
        rel_err, abs_err, near0_err = _measure_errors(got, ref)
        assert float(got["b_grid"][0]) == pytest.approx(45.0, rel=0.0, abs=1e-12)
        assert float(got["val_grid"][0]) == pytest.approx(25.0, rel=0.0, abs=1e-12)
        assert float(got["h_G"]) == pytest.approx(28.0, rel=0.0, abs=1e-12)
        assert float(got["h_f"]) == pytest.approx(50.0, rel=0.0, abs=1e-12)
        assert rel_err < 1e-10 and abs_err < 1e-10 and near0_err < 1e-10


def test_oracle_input_validation_matches_binary_contract() -> None:
    """Verify run_gpv_oracle rejects the same invalid/degenerate inputs as compiled binaries."""
    bids_ok = np.linspace(10.0, 100.0, 40).reshape(20, 2)

    with pytest.raises(ValueError):
        run_gpv_oracle(bids_ok.ravel())  # 1D
    with pytest.raises(ValueError):
        run_gpv_oracle(bids_ok, n_boot=1)
    with pytest.raises(ValueError):
        run_gpv_oracle(bids_ok, kernel_id=3)
    with pytest.raises(ValueError):
        run_gpv_oracle(bids_ok, n_grid=3)
    with pytest.raises(ValueError):
        run_gpv_oracle(bids_ok, rho=-0.1)
    with pytest.raises(ValueError):
        run_gpv_oracle(bids_ok, rho=float("nan"))
    with pytest.raises(ValueError):
        run_gpv_oracle(bids_ok, b_grid_lo=50.0, b_grid_hi=40.0)
    with pytest.raises(ValueError):
        run_gpv_oracle(bids_ok, v_grid_lo=-1.0, v_grid_hi=50.0)
    with pytest.raises(ValueError):
        run_gpv_oracle(np.full((20, 2), 50.0))  # constant bids
    with pytest.raises(ValueError):
        run_gpv_oracle(bids_ok, rho=100.0)  # N_trim < 4
    with pytest.raises(ValueError):
        run_gpv_oracle(np.linspace(10.0, 100.0, 12000).reshape(6000, 2))  # N > 10_000
    with pytest.raises(ValueError):
        run_gpv_oracle(bids_ok, n_grid=2000, n_boot=60000)  # M * B > 100_000_000


def test_myerson_bootstrap_empty_trim_fallback_uses_point_estimate() -> None:
    """When bootstrap draws have empty trimmed sets, substitute point estimate instead of zeros."""
    # Only auction 1 lies inside [b_min + h_G, b_max - h_G]; ~(2/3)^3 of bootstrap draws omit it
    bids_small = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [500.0, 505.0, 510.0, 515.0],
            [1000.0, 1000.0, 1000.0, 1000.0],
        ],
        dtype=np.float64,
    )
    out = _myerson_bootstrap_uncertainty(bids_small, n_grid=16, n_boot=64, kernel_id=2, seed=7)
    assert out["empty_trim_fallback_draws"] > 0
    assert out["rev_no_reserve"]["ci_lo_95"] > 0.0
    assert out["rev_opt_reserve"]["ci_lo_95"] > 0.0
    assert math.isfinite(out["rev_gain_pct"]["se"])


@pytest.mark.parametrize("bin_path", ACTIVE_BINS)
def test_malformed_and_adversarial_inputs_fail_safely(bin_path: pathlib.Path, tmp_path: pathlib.Path) -> None:
    """Verify clean non-zero exits with timeout=5 on truncated, NaN, overflow, negative, and degenerate inputs."""
    out_p = tmp_path / f"bad_{bin_path.name}.out.bin"

    # 1. Missing CLI args
    res = subprocess.run([str(bin_path)], check=False, capture_output=True, timeout=5)
    assert res.returncode == 1

    # 2. Missing input file
    res = subprocess.run([str(bin_path), str(tmp_path / "nope.bin"), str(out_p)], check=False, capture_output=True, timeout=5)
    assert res.returncode == 2

    # 3. Truncated header (< 128 B)
    trunc = tmp_path / "trunc_hdr.bin"
    trunc.write_bytes(b"GPV1" + b"\x00" * 32)
    res = subprocess.run([str(bin_path), str(trunc), str(out_p)], check=False, capture_output=True, timeout=5)
    assert res.returncode == 2

    # 4. Bad magic
    bad_magic = tmp_path / "bad_magic.bin"
    bad_magic.write_bytes(struct.pack("<8Q7dQ", 0xDEADBEEF, 1, 10, 2, 16, 0, 0, 1, 1.0, 0, 0, 0, 0, 0, 0, 0) + b"\x00" * 160)
    res = subprocess.run([str(bin_path), str(bad_magic), str(out_p)], check=False, capture_output=True, timeout=5)
    assert res.returncode == 3

    # 5. Truncated payload (header claims 100*2 bids, only 8 bytes present)
    trunc_pay = tmp_path / "trunc_pay.bin"
    trunc_pay.write_bytes(struct.pack("<8Q7dQ", GPV_MAGIC, GPV_VERSION, 100, 2, 16, 0, 0, 1, 1.0, 0, 0, 0, 0, 0, 0, 0) + b"\x00" * 8)
    res = subprocess.run([str(bin_path), str(trunc_pay), str(out_p)], check=False, capture_output=True, timeout=5)
    assert res.returncode == 3

    # 6. B == 1 (invalid for SE denominator B - 1)
    b1 = tmp_path / "b1.bin"
    bids_ok = np.linspace(10.0, 100.0, 40).reshape(20, 2)
    b1.write_bytes(pack_input(bids_ok, n_grid=16, n_boot=1, kernel_id=0))
    res = subprocess.run([str(bin_path), str(b1), str(out_p)], check=False, capture_output=True, timeout=5)
    assert res.returncode == 3

    # 7. NaN, Inf, and negative bids
    for bad_val, tag in [(float("nan"), "nan"), (float("inf"), "pinf"), (float("-inf"), "ninf"), (-1.0, "neg")]:
        bad_bids = bids_ok.copy()
        bad_bids[3, 1] = bad_val
        p = tmp_path / f"bid_{tag}.bin"
        p.write_bytes(pack_input(bad_bids, n_grid=16, n_boot=0, kernel_id=0))
        res = subprocess.run([str(bin_path), str(p), str(out_p)], check=False, capture_output=True, timeout=5)
        assert res.returncode == 3

    # 8. NaN rho, negative rho, and negative grid lower bounds
    for kwargs, tag in [
        ({"rho": float("nan")}, "nan_rho"),
        ({"rho": -0.5}, "neg_rho"),
        ({"b_grid_lo": -5.0, "b_grid_hi": 50.0}, "neg_bglo"),
        ({"v_grid_lo": -5.0, "v_grid_hi": 50.0}, "neg_vglo"),
    ]:
        p = tmp_path / f"{tag}.bin"
        p.write_bytes(pack_input(bids_ok, n_grid=16, n_boot=0, kernel_id=0, **kwargs))
        res = subprocess.run([str(bin_path), str(p), str(out_p)], check=False, capture_output=True, timeout=5)
        assert res.returncode == 3

    # 9. Constant degenerate bids (b_min == b_max)
    const_bids = np.full((20, 2), 50.0, dtype=np.float64)
    p = tmp_path / "const_bids.bin"
    p.write_bytes(pack_input(const_bids, n_grid=16, n_boot=0, kernel_id=0))
    res = subprocess.run([str(bin_path), str(p), str(out_p)], check=False, capture_output=True, timeout=5)
    assert res.returncode == 7

    # 10. Over-trimmed sample (rho = 100.0 -> N_trim == 0)
    p = tmp_path / "over_trim.bin"
    p.write_bytes(pack_input(bids_ok, n_grid=16, n_boot=0, kernel_id=0, rho=100.0))
    res = subprocess.run([str(bin_path), str(p), str(out_p)], check=False, capture_output=True, timeout=5)
    assert res.returncode == 7

    # 11. Infinite integrated mass / NaN overflow guard (M=4, h_f=1e-12, v_grid_hi=1.7e308)
    b2, _ = load_usfs_stratum(ROOT / "data" / "usfs_timber_n2.csv")
    base2 = run_gpv_oracle(b2, n_grid=64, n_boot=0, kernel_id=0)
    tv0 = float(base2["v_bid"][base2["trim_flag"] > 0.5][0])
    p_inf = tmp_path / "inf_mass.bin"
    p_inf.write_bytes(
        pack_input(b2, n_grid=4, n_boot=0, kernel_id=0, h_f_override=1e-12, v_grid_lo=tv0, v_grid_hi=1.7e308)
    )
    res = subprocess.run([str(bin_path), str(p_inf), str(out_p)], check=False, capture_output=True, timeout=5)
    assert res.returncode == 7

    # 12. Unconditional O(N^2) Stage-1 work cap even when B == 0 (N = 12,000 > 10,000)
    big_bids = np.linspace(10.0, 100.0, 12000).reshape(6000, 2)
    p_big = tmp_path / "big_b0.bin"
    p_big.write_bytes(pack_input(big_bids, n_grid=16, n_boot=0, kernel_id=0))
    res = subprocess.run([str(bin_path), str(p_big), str(out_p)], check=False, capture_output=True, timeout=5)
    assert res.returncode == 6
