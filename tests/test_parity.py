"""Exact FP64 parity, econometric invariants, and malformed-input safety tests."""

from __future__ import annotations

import pathlib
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
    load_usfs_stratum,
    pack_input,
    run_gpv_oracle,
    unpack_output,
)

ARM64_BIN = ROOT / "dist" / "gpv_arm64"
NEON_C_BIN = ROOT / "build" / "gpv_c_simd"
SCALAR_C_BIN = ROOT / "build" / "gpv_c"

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


def _run_bin(bin_path: pathlib.Path, payload: bytes, tmp_path: pathlib.Path, tag: str) -> dict[str, object]:
    in_p = tmp_path / f"{tag}.in.bin"
    out_p = tmp_path / f"{tag}.out.bin"
    in_p.write_bytes(payload)
    res = subprocess.run([str(bin_path), str(in_p), str(out_p)], check=False, capture_output=True, text=True, timeout=15)
    assert res.returncode == 0, f"{bin_path.name} failed rc={res.returncode}: {res.stdout} {res.stderr}"
    return unpack_output(out_p.read_bytes())


def _max_rel_error(got: dict[str, object], ref: dict[str, object]) -> float:
    max_rel = 0.0
    for key in ARRAY_KEYS:
        a = np.asarray(got[key], dtype=np.float64)
        b = np.asarray(ref[key], dtype=np.float64)
        assert a.shape == b.shape and np.all(np.isfinite(a)) and np.all(np.isfinite(b))
        rel = np.max(np.abs(a - b) / np.maximum(1.0, np.abs(b)))
        max_rel = max(max_rel, float(rel))
    for skey in SCALAR_KEYS:
        va = float(got[skey])
        vb = float(ref[skey])
        assert np.isfinite(va) and np.isfinite(vb)
        max_rel = max(max_rel, abs(va - vb) / max(1.0, abs(vb)))
    return max_rel


@pytest.mark.parametrize("stratum", ["n2", "n3"])
@pytest.mark.parametrize("kernel_id", [0, 1, 2])
def test_stage1_stage2_exact_fp64_parity(stratum: str, kernel_id: int, tmp_path: pathlib.Path) -> None:
    bids, _ = load_usfs_stratum(ROOT / "data" / f"usfs_timber_{stratum}.csv")
    ref = run_gpv_oracle(bids, n_grid=64, n_boot=0, kernel_id=kernel_id, rho=1.0)
    payload = pack_input(bids, n_grid=64, n_boot=0, kernel_id=kernel_id, rho=1.0)

    for ename, bpath in [("arm64", ARM64_BIN), ("neon_c", NEON_C_BIN), ("scalar_c", SCALAR_C_BIN)]:
        got = _run_bin(bpath, payload, tmp_path, f"{stratum}_k{kernel_id}_{ename}")
        assert got["N_trim"] == ref["N_trim"] and got["N"] == ref["N"] and got["M"] == ref["M"]
        err = _max_rel_error(got, ref)
        assert err < 1e-12, f"{stratum} k={kernel_id} {ename} max_rel={err:.3e} >= 1e-12"


@pytest.mark.parametrize("stratum", ["n2", "n3"])
@pytest.mark.parametrize("kernel_id", [0, 1, 2])
def test_seeded_bootstrap_parity_and_invariants(stratum: str, kernel_id: int, tmp_path: pathlib.Path) -> None:
    bids, _ = load_usfs_stratum(ROOT / "data" / f"usfs_timber_{stratum}.csv")
    ref = run_gpv_oracle(bids, n_grid=64, n_boot=500, kernel_id=kernel_id, seed=20261224, rho=1.0)
    payload = pack_input(bids, n_grid=64, n_boot=500, kernel_id=kernel_id, seed=20261224, rho=1.0)

    for ename, bpath in [("arm64", ARM64_BIN), ("neon_c", NEON_C_BIN), ("scalar_c", SCALAR_C_BIN)]:
        got = _run_bin(bpath, payload, tmp_path, f"{stratum}_boot_k{kernel_id}_{ename}")
        err = _max_rel_error(got, ref)
        assert err < 1e-11, f"{stratum} boot k={kernel_id} {ename} max_rel={err:.3e} >= 1e-11"

        # Econometric & statistical invariants (strict `and`)
        v_grid = np.asarray(got["v_grid_b"])
        b_grid = np.asarray(got["b_grid"])
        v_pt_lo = np.asarray(got["v_pt_lo"])
        v_pt_hi = np.asarray(got["v_pt_hi"])
        v_unif_lo = np.asarray(got["v_unif_lo"])
        v_unif_hi = np.asarray(got["v_unif_hi"])
        f_unif_lo = np.asarray(got["f_unif_lo"])
        assert np.all(v_grid > b_grid) and np.all(v_pt_hi >= v_pt_lo)
        assert np.all(v_unif_hi >= v_unif_lo) and np.all(f_unif_lo >= 0.0)
        assert float(got["sup_t_crit_v"]) > 1.96 and float(got["sup_t_crit_f"]) > 1.96
        assert float(got["rev_opt_reserve"]) >= float(got["rev_no_reserve"])
        assert float(got["shading_ci_lo"]) < float(got["mean_shading"]) < float(got["shading_ci_hi"])


def test_odd_grid_size_parity(tmp_path: pathlib.Path) -> None:
    """Verify odd M (e.g. M=37) exercises the exact scalar tail with zero out-of-bounds writes."""
    bids, _ = load_usfs_stratum(ROOT / "data" / "usfs_timber_n3.csv")
    ref = run_gpv_oracle(bids, n_grid=37, n_boot=200, kernel_id=0, seed=77, rho=1.0)
    payload = pack_input(bids, n_grid=37, n_boot=200, kernel_id=0, seed=77, rho=1.0)
    got = _run_bin(ARM64_BIN, payload, tmp_path, "odd_m37")
    err = _max_rel_error(got, ref)
    assert got["M"] == 37 and err < 1e-11


def test_competition_reduces_bid_shading(tmp_path: pathlib.Path) -> None:
    """Core IPV auction theory check: 3-bidder USFS auctions exhibit lower shading than 2-bidder auctions."""
    b2, _ = load_usfs_stratum(ROOT / "data" / "usfs_timber_n2.csv")
    b3, _ = load_usfs_stratum(ROOT / "data" / "usfs_timber_n3.csv")
    r2 = _run_bin(ARM64_BIN, pack_input(b2, n_grid=64, n_boot=0, kernel_id=0), tmp_path, "comp_n2")
    r3 = _run_bin(ARM64_BIN, pack_input(b3, n_grid=64, n_boot=0, kernel_id=0), tmp_path, "comp_n3")
    assert float(r2["mean_shading"]) > float(r3["mean_shading"]) and float(r3["mean_shading"]) > 0.15


@pytest.mark.parametrize("bin_path", [ARM64_BIN, NEON_C_BIN, SCALAR_C_BIN])
def test_malformed_and_adversarial_inputs_fail_safely(bin_path: pathlib.Path, tmp_path: pathlib.Path) -> None:
    """Verify clean non-zero exits with timeout=5 on truncated, NaN, overflow, and degenerate inputs."""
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

    # 7. NaN and Inf bids
    for bad_val, tag in [(float("nan"), "nan"), (float("inf"), "pinf"), (float("-inf"), "ninf")]:
        bad_bids = bids_ok.copy()
        bad_bids[3, 1] = bad_val
        p = tmp_path / f"bid_{tag}.bin"
        p.write_bytes(pack_input(bad_bids, n_grid=16, n_boot=0, kernel_id=0))
        res = subprocess.run([str(bin_path), str(p), str(out_p)], check=False, capture_output=True, timeout=5)
        assert res.returncode == 3

    # 8. NaN rho & negative rho
    for bad_rho, tag in [(float("nan"), "nan_rho"), (-0.5, "neg_rho")]:
        p = tmp_path / f"{tag}.bin"
        p.write_bytes(pack_input(bids_ok, n_grid=16, n_boot=0, kernel_id=0, rho=bad_rho))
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
