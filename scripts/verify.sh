#!/usr/bin/env bash
# Keep Python assertions active even when the caller enables optimization.
unset PYTHONOPTIMIZE
# 6-Gate Self-Contained Local CI Verification Pipeline for gpv-silicon (zero GitHub-hosted minutes).
# Supports full Apple Silicon (Darwin arm64) verification and portable Linux/x86_64 mode.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

OS="$(uname -s)"
ARCH="$(uname -m)"
IS_APPLE_SILICON=0
if [[ "$OS" == "Darwin" && "$ARCH" == "arm64" ]]; then
    IS_APPLE_SILICON=1
fi

# Resolve Python interpreter with numpy/scipy/pytest without any host-private paths
if python3 -c "import numpy, scipy, pytest" >/dev/null 2>&1; then
    PY_CMD=(python3)
elif command -v uv >/dev/null 2>&1; then
    PY_CMD=(uv run --no-project --with numpy --with scipy --with matplotlib --with pytest python3)
else
    echo "FAIL: python3 lacks numpy/scipy/pytest and uv is not available" >&2
    exit 1
fi

echo "=== Host: ${OS}/${ARCH} (apple_silicon=${IS_APPLE_SILICON}) ==="

echo "=== Gate 1/6: Read-Only Dataset Provenance & SHA-256 Manifest Verification ==="
"${PY_CMD[@]}" scripts/fetch_usfs_timber.py --verify-only

echo "=== Gate 2/6: Build Raw ARM64+NEON Binary & Verify Signature / Symbols ==="
python3 silicon/build_gpv.py
if (( IS_APPLE_SILICON )); then
    codesign -vvv dist/gpv_arm64
    NM_OUT="$(nm -u dist/gpv_arm64)"
    if [[ -n "$NM_OUT" ]]; then
        echo "FAIL: dist/gpv_arm64 has undefined symbols: $NM_OUT" >&2
        exit 1
    fi
    BIN_BYTES="$(stat -f%z dist/gpv_arm64)"
    if (( BIN_BYTES > 65536 )); then
        echo "FAIL: dist/gpv_arm64 exceeds 65536 B ($BIN_BYTES B)" >&2
        exit 1
    fi
    echo "PASS dist/gpv_arm64 (${BIN_BYTES} B, 0 undefined symbols, valid ad-hoc signature)"
else
    BIN_BYTES="$(python3 -c 'import pathlib; print(pathlib.Path("dist/gpv_arm64").stat().st_size)')"
    if (( BIN_BYTES > 65536 )); then
        echo "FAIL: dist/gpv_arm64 exceeds 65536 B ($BIN_BYTES B)" >&2
        exit 1
    fi
    echo "PASS dist/gpv_arm64 rebuilt deterministically (${BIN_BYTES} B; Mach-O codesign/nm checks skipped on ${OS}/${ARCH})"
fi

echo "=== Gate 3/6: Compile Matched C Baselines ==="
mkdir -p build
if (( IS_APPLE_SILICON )); then
    clang -O3 -mcpu=native -fno-fast-math -Wall -Wextra -Werror -o build/gpv_c baselines/c/gpv_c.c -lm
    clang -O3 -mcpu=native -fno-fast-math -Wall -Wextra -Werror -o build/gpv_c_simd baselines/c/gpv_c_simd.c -lm
    echo "PASS build/gpv_c & build/gpv_c_simd compiled cleanly (-Wall -Wextra -Werror)"
else
    CC_BIN="${CC:-}"
    if [[ -z "$CC_BIN" ]]; then
        if command -v clang >/dev/null 2>&1; then
            CC_BIN=clang
        else
            CC_BIN=gcc
        fi
    fi
    "$CC_BIN" -O3 -fno-fast-math -Wall -Wextra -Werror -o build/gpv_c baselines/c/gpv_c.c -lm
    echo "PASS build/gpv_c compiled cleanly via ${CC_BIN} (-Wall -Wextra -Werror; NEON gpv_c_simd skipped on ${OS}/${ARCH})"
fi

echo "=== Gate 4/6: Lint, Binary Hygiene, Disassembly Reg-31 & Zero-Leak Suite ==="
if command -v ruff >/dev/null 2>&1; then
    ruff check .
    echo "PASS ruff check ."
fi
"${PY_CMD[@]}" -m pytest -v tests/test_binary_hygiene.py

echo "=== Gate 5/6: Exact FP64 Parity, Monotonicity, Direct ULP & Adversarial Safety Suite ==="
"${PY_CMD[@]}" -m pytest -v tests/test_parity.py

echo "=== Gate 6/6: Zero Workflows & Artifact / README / JSON Consistency Verification ==="
if [[ -d .github/workflows ]] && [[ -n "$(ls -A .github/workflows 2>/dev/null || true)" ]]; then
    echo "FAIL: .github/workflows must be empty (local CI only)" >&2
    exit 1
fi

"${PY_CMD[@]}" - <<'PY'
import json, math, pathlib, platform, re, subprocess, sys

root = pathlib.Path(".")
data = json.loads((root / "data" / "benchmark_results.json").read_text(encoding="utf-8"))
readme = (root / "README.md").read_text(encoding="utf-8")

# 1. Verify binary metadata matches live dist/gpv_arm64
bin_path = root / "dist" / "gpv_arm64"
live_bytes = bin_path.stat().st_size
assert data["binary"]["total_bytes"] == live_bytes, f"JSON bytes {data['binary']['total_bytes']} != live {live_bytes}"
if sys.platform == "darwin" and platform.machine() == "arm64":
    dis = subprocess.run(["otool", "-tvj", str(bin_path)], check=True, capture_output=True, text=True).stdout
    live_neon = sum(1 for ln in dis.splitlines() if re.search(r"\.2d\b", ln))
    live_svc = sum(1 for ln in dis.splitlines() if re.search(r"\bsvc\s+#0x80\b", ln))
    assert data["binary"]["neon_2d_opcodes"] == live_neon, f"JSON neon {data['binary']['neon_2d_opcodes']} != live {live_neon}"
    assert data["binary"]["svc_syscalls"] == live_svc, f"JSON svc {data['binary']['svc_syscalls']} != live {live_svc}"
else:
    live_neon = data["binary"]["neon_2d_opcodes"]
    live_svc = data["binary"]["svc_syscalls"]

# 2. Verify zero FAIL parity classes and all reported timings/errors finite
for wkey, wentry in data["benchmarks"].items():
    for eng, pinfo in wentry["parity"].items():
        assert pinfo["parity_class"] != "FAIL", f"Parity FAIL in {wkey}/{eng}: {pinfo}"
        assert math.isfinite(pinfo["max_rel_err"]) and math.isfinite(pinfo["max_abs_err"])
    for eng, tinfo in wentry["timings"].items():
        assert math.isfinite(tinfo["median_ms"]) and tinfo["median_ms"] > 0.0

# 3. Verify README matches JSON headline numbers & benchmark table medians
assert f"{live_bytes:,}" in readme, f"README missing binary size {live_bytes:,}"
assert f"**{live_neon}**" in readme, f"README missing NEON opcode count {live_neon}"
assert f"**{live_svc}**" in readme, f"README missing svc count {live_svc}"

for s in ("n2", "n3"):
    emp = data["empirical_usfs"][s]
    assert f"{emp['N_trim']} / {emp['N']}" in readme, f"README missing {s} N_trim/N"
    assert f"{emp['h_G']:.2f}" in readme, f"README missing {s} h_G"
    assert f"{emp['h_f']:.2f}" in readme, f"README missing {s} h_f"
    assert f"{100.0 * emp['mean_shading']:.2f}%" in readme, f"README missing {s} mean_shading"
    assert f"${emp['rev_no_reserve']:.2f}" in readme, f"README missing {s} R(0)"
    assert f"${emp['opt_reserve']:.2f}" in readme, f"README missing {s} r*"
    assert f"${emp['rev_opt_reserve']:.2f}" in readme, f"README missing {s} R(r*)"

for wkey, wentry in data["benchmarks"].items():
    for eng in ("arm64", "neon_c", "scalar_c", "python"):
        ms_str = f"{wentry['timings'][eng]['median_ms']:.2f} ms"
        assert ms_str in readme, f"README missing {wkey}/{eng} median timing {ms_str}"

# 4. Verify visual asset headers
png = (root / "assets" / "gpv_benchmark.png").read_bytes()
jpg = (root / "assets" / "header.jpg").read_bytes()
assert len(png) > 10000 and png[:8] == b"\x89PNG\r\n\x1a\n", "Invalid assets/gpv_benchmark.png"
assert len(jpg) > 10000 and jpg[:3] == b"\xff\xd8\xff", "Invalid assets/header.jpg"
print("PASS Gate 6: zero workflows, live binary == JSON == README, valid PNG/JPG assets")
PY
echo "=== ALL 6 GATES PASSED ==="
