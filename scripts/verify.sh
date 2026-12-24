#!/usr/bin/env bash
# 6-Gate Local CI Verification Pipeline for gpv-silicon (zero GitHub-hosted minutes).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=== Gate 1/6: Read-Only Dataset Provenance & SHA-256 Manifest Verification ==="
python3 scripts/fetch_usfs_timber.py --verify-only

echo "=== Gate 2/6: Build Raw ARM64+NEON Binary & Verify Signature / Symbols ==="
python3 silicon/build_gpv.py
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

echo "=== Gate 3/6: Compile Matched Scalar-C & NEON-Intrinsics C Baselines ==="
mkdir -p build
clang -O3 -mcpu=native -fno-fast-math -Wall -Wextra -Werror -o build/gpv_c baselines/c/gpv_c.c -lm
clang -O3 -mcpu=native -fno-fast-math -Wall -Wextra -Werror -o build/gpv_c_simd baselines/c/gpv_c_simd.c -lm
echo "PASS build/gpv_c & build/gpv_c_simd compiled cleanly (-Wall -Wextra -Werror)"

echo "=== Gate 4/6: Binary Hygiene, Disassembly Reg-31 & Zero-Leak Suite ==="
python3 -m pytest -v tests/test_binary_hygiene.py

echo "=== Gate 5/6: Exact FP64 Parity, Bootstrap & Adversarial Safety Suite ==="
python3 -m pytest -v tests/test_parity.py

echo "=== Gate 6/6: Local-CI Guard, Zero Workflows & Artifact Consistency ==="
if [[ -d .github/workflows ]] && [[ -n "$(ls -A .github/workflows 2>/dev/null || true)" ]]; then
    echo "FAIL: .github/workflows must be empty (local CI only)" >&2
    exit 1
fi
if [[ -x "${HOME}/dotfiles/bin/gh-actions-cost-guard" ]]; then
    if command -v gh >/dev/null 2>&1 && gh auth status >/dev/null 2>&1; then
        "${HOME}/dotfiles/bin/gh-actions-cost-guard" .
    else
        echo "INFO: gh not authenticated in current environment; verified zero .github/workflows locally"
    fi
fi
test -s data/benchmark_results.json
test -s assets/gpv_benchmark.png
test -s assets/header.jpg
echo "=== ALL 6 GATES PASSED ==="
