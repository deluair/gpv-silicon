![gpv-silicon header](assets/header.jpg)

# `gpv-silicon`

**Guerre, Perrigne & Vuong (2000) Nonparametric First-Price Sealed-Bid Auction Identification, Myerson (1981) Optimal Reserve Counterfactual & Auction-Clustered Bootstrap Confidence Bands in Raw Hand-Emitted ARM64 + NEON Machine Code.**

Zero C compiler, zero assembler, zero linker, zero `libc`/`libm` calls: `silicon/build_gpv.py` writes raw 32-bit little-endian AArch64 + 128-bit FP64 NEON `.2d` instruction words directly into a signed 16,630-byte macOS Mach-O executable (`dist/gpv_arm64`) using direct XNU kernel traps (`svc #0x80`).

---

## Key Results on Canonical USFS Timber Auctions

![USFS Timber Auctions GPV Estimation & ARM64 NEON Bootstrap Benchmark](assets/gpv_benchmark.png)

### Primary-Source Dataset Provenance

- **Dataset:** U.S. Forest Service (USFS) Timber First-Price Sealed-Bid Auctions (homogenised per-unit bids in USD/unit, removing lot appraisal and timber-volume heterogeneity within each bidder-count stratum).
- **Source URL:** `https://raw.githubusercontent.com/cran/qdfauction/master/data/timber.rda` (CRAN package `qdfauction` v0.3.0; documentation `man/timber.Rd`).
- **SHA-256 (`data/timber_raw.rda`):** `c2f7dff414402a61a751d0fa4365562ce849dde4d1ab1952c4753d6793d38598` (4,212 B). All extracted CSVs are pinned in `data/manifest.json` and verified read-only by `scripts/fetch_usfs_timber.py --verify-only`.
- **Sample Size:** **215 sealed-bid auctions / 538 bids** split into two strata:
  - **`n2`:** 107 auctions × 2 bidders = 214 bids (`[$19.91, $363.39]`, mean `$78.91/unit`).
  - **`n3`:** 108 auctions × 3 bidders = 324 bids (`[$6.95, $475.23]`, mean `$77.20/unit`).
- **Citations:**
  - Guerre, E., Perrigne, I., & Vuong, Q. (2000). *Optimal Nonparametric Estimation of First-Price Auctions.* Econometrica, 68(3), 525–574.
  - Lu, J., & Perrigne, I. (2008). *Estimating risk aversion from ascending and sealed-bid auctions: the case of timber auction data.* Journal of Applied Econometrics, 23(7), 871–896. DOI: `10.1002/jae.1032`; Data Archive DOI: `10.15456/jae.2022319.0720356598`.
  - Haile, P. A., Hong, H., & Shum, M. (2003). *Nonparametric Tests for Common Values in First-Price Sealed-Bid Auctions.* Cowles Foundation Discussion Paper 1445.
  - Myerson, R. B. (1981). *Optimal Auction Design.* Mathematics of Operations Research, 6(1), 58–73.

### Empirical GPV Estimates (`dist/gpv_arm64`, Triweight Kernel, `B = 5,000` Auction-Clustered Bootstrap)

| Stratum | Auctions ($L$) | Bidders ($I$) | Trimmed Bids ($N_{\text{trim}}/N$) | $h_G$ ($/unit) | $h_f$ ($/unit) | Mean Bid Shading $(v-b)/v$ [95% CI] | No-Reserve $R(0)$ | Optimal Reserve $r^*$ | Maximized $R(r^*)$ ($\Delta\%$) | Sup-$t$ $c_{0.95}$ ($v$, $f$) |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **`n2`** | 107 | 2 | 190 / 214 | 25.65 | 79.28 | **38.97%** [35.21%, 42.43%] | $86.64 | **$83.75** | **$92.29 (+6.53%)** | 3.461, 3.598 |
| **`n3`** | 108 | 3 | 304 / 324 | 25.25 | 46.82 | **29.14%** [25.89%, 31.53%] | $89.21 | **$63.64** | **$89.65 (+0.50%)** | 3.641, 3.698 |

Moving from 2-bidder (`n2`) to 3-bidder (`n3`) USFS auctions reduces average bid shading by **9.83 percentage points** (`38.97%` -> `29.14%`) and shrinks the marginal expected-revenue gain from an optimal Myerson reserve from **+6.53%** down to **+0.50%** — the classic Bulow–Klemperer competition effect recovered directly from primary-source USFS timber bids.

---

## Estimator & Vectorized Architecture

1. **Stage 1 (Bid Distribution & Inverse Bid Function):**
   - Empirical bid CDF $\hat{G}(b) = \frac{1}{N}\sum_{k=1}^N \mathbf{1}(b_k \le b)$ and kernel PDF $\hat{g}(b) = \frac{1}{N h_G}\sum_{k=1}^N K\!\left(\frac{b - b_k}{h_G}\right)$ supporting **Triweight** ($K(u)=\frac{35}{32}(1-u^2)^3\mathbf{1}(|u|\le 1)$), **Epanechnikov** ($K(u)=\frac{3}{4}(1-u^2)\mathbf{1}(|u|\le 1)$), and **Gaussian** ($K(u)=\frac{1}{\sqrt{2\pi}}e^{-u^2/2}$).
   - Silverman/GPV rule-of-thumb bandwidth $h = c_K \min(\hat{\sigma}, \text{IQR}/1.3489795)\,N^{-1/5}$ (with explicit header overrides) and boundary trimming $b \in [b_{\min} + \rho h_G, b_{\max} - \rho h_G]$.
   - Exact GPV (2000) pseudo-private values $\hat{v}_i = b_i + \frac{\hat{G}(b_i)}{(I-1)\hat{g}(b_i)}$ and bid shading $(\hat{v}_i - b_i)/\hat{v}_i$.
2. **Stage 2 (Valuation Density & Myerson Reserve Counterfactual):**
   - Second-stage KDE $\hat{f}(v)$ on trimmed pseudo-values with cumulative trapezoidal CDF $\hat{F}(v)$ and exact Myerson expected seller revenue $R(r) = I r \hat{F}(r)^{I-1}(1-\hat{F}(r)) + \int_r^{\bar{v}} I(I-1) v \hat{F}(v)^{I-2}(1-\hat{F}(v)) \hat{f}(v)\,dv$.
3. **High-Throughput Auction-Clustered Bootstrap:**
   - Precomputes per-auction contribution matrices $A_G, A_g$ once, then resamples $L$ whole auctions with replacement via deterministic 64-bit `SplitMix64` across $B \in [2, 100\,000]$ replications.
   - Stage 1 aggregates active auctions ($w_l > 0$) using 4×-unrolled 8-wide FP64 NEON `fmla.2d` AXPY; Stage 2 evaluates $\hat{f}^{(r)}(v_m)$ via an 8-wide register-tiled FP64 NEON loop holding 4 coordinate vectors (`v20..v23`) and 4 accumulators (`v16..v19`) in registers with zero accumulator memory traffic.
   - Computes both **pointwise 95% percentile bands** (in-place iterative $O(B\log B)$ Heapsort, zero recursion) and **uniform 95% studentized sup-$t$ bands** (vectorized 2-wide NEON `fsub.2d` / `fabs.2d` / `fmax.2d`) for $\hat{v}(b)$, $\hat{f}(v)$, mean shading, and mean markup in a single native pass.

### Binary & Mach-O Properties (`dist/gpv_arm64`)

- **Size:** **16,630 bytes** (`9,200` B `__text` = `2,300` AArch64 instructions, `615` B `__const` rodata, inline SHA-256 ad-hoc `LC_CODE_SIGNATURE`) — fits inside a single 16 KiB Apple Silicon VM page (`<= 65,536` B budget).
- **NEON & Syscalls:** **168** genuine 128-bit FP64 NEON `.2d` instructions and **35** direct XNU `svc #0x80` kernel traps (`open`, `lseek`, `mmap`, `write`, `close`, `exit`).
- **Dynamic Linking Qualification:** The Mach-O header includes `LC_LOAD_DYLIB /usr/lib/libSystem.B.dylib` strictly because macOS `dyld` requires it for main executables on modern Darwin kernels; `nm -u dist/gpv_arm64` exits 0 with **empty output** (zero symbols imported, zero `libc`/`libm` functions called, zero `__stubs`).
- **Measured Transcendental ULP Bounds (Zero `libm`):**
  - `N^(-1/5)` (exponent seed + 12 Newton-Raphson iterations): **≤ 1 ULP** across integer $N \in [2, 1\,000\,000]$.
  - 2-wide NEON `exp(z)` for Gaussian kernel (Cody–Waite split $\ln 2$ range reduction + degree-13 Horner polynomial + `shl.2d #52` IEEE-754 exponent scaling): **≤ 1 ULP** (max relative error `2.208e-16`) across 100,000 samples in $z \in [-708.0, 0.0]$; $z < -708.0$ masked to exact `0.0`.

### Exact Disassembly Proof (`otool -tvj dist/gpv_arm64`)

| Address | Machine Word | Assembly | Kernel Role |
|---|---|---|---|
| `0x100002e74` | `6e7ee404` | `fcmge.2d v4, v0, v30` | Branchless `1 - u^2 >= 0` support mask (lanes 0–1) |
| `0x100002e84` | `4e241c00` | `and.16b v0, v0, v4` | Zero outside compact support `[-1, 1]` |
| `0x100002e94` | `6e60dc04` | `fmul.2d v4, v0, v0` | Triweight `(1 - u^2)^2` (4-way unrolled `v0..v3`) |
| `0x100002ea4` | `6e60dc80` | `fmul.2d v0, v4, v0` | Triweight `(1 - u^2)^3` |
| `0x100002eb4` | `4e7ccc10` | `fmla.2d v16, v0, v28` | Register-tiled FMA into `v16..v19` accumulators |
| `0x100003048` | `4e7ff422` | `fmax.2d v2, v1, v31` | NaN-propagating clamp `z_safe = max(z, -708.0)` |
| `0x100003054` | `4e618863` | `frintn.2d v3, v3` | Cody–Waite integer multiple $k = \text{rint}(z / \ln 2)$ |
| `0x10000305c` | `4ee4cc62` | `fmls.2d v2, v3, v4` | Exact range reduction $r = (z - k\ln 2_{\text{hi}}) - k\ln 2_{\text{lo}}$ |
| `0x100003070` | `4e62cc04` | `fmla.2d v4, v0, v2` | Degree-13 Horner polynomial step (`<= 1 ULP`) |
| `0x100003330` | `4e70cc80` | `fmla.2d v0, v4, v16` | Weighted bootstrap AXPY accumulation |

---

## Verified Parity & Matched-Workload Benchmarks

- **Host:** Apple M4 (`arm64`, 10-core, `Apple clang version 21.0.0`, Python `3.9.6`, NumPy `1.26.4`, single-threaded BLAS pinned via `VECLIB_MAXIMUM_THREADS=1`).
- **Timer Boundary:** Identical compute-only `CNTVCT_EL0` hardware counter (`CNTFRQ_EL0 = 24,000,000 Hz`, ~**41.67 ns** tick resolution, serialized with `ISB`) across `dist/gpv_arm64`, `build/gpv_c_simd` (`-O3 -mcpu=native -fno-fast-math` with `<arm_neon.h>`), and `build/gpv_c` (`-O3 -mcpu=native -fno-fast-math`). File I/O, input validation, and memory allocation (`SYS_mmap` / `malloc`) occur strictly **outside** the timer.
- **Methodology:** 1 warmup + 7 interleaved trials (5 for `B = 10,000`) with rotated engine order per trial; medians reported below. Parity class is computed dynamically from actual max relative error against the independent Python/SciPy oracle (`Class A`: deterministic `< 1e-12`; `Class C`: seeded bootstrap `< 1e-10`).

| Workload (USFS, $M=64$) | Raw ARM64 NEON (`dist/gpv_arm64`) | Clang NEON-C (`gpv_c_simd`) | Clang Scalar-C (`gpv_c`) | Python NumPy/SciPy | ARM64 vs NEON-C | ARM64 vs Scalar-C | ARM64 vs Python | Max Rel Err vs Oracle | Parity Class |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `n3` Triweight, `B=0` | **0.10 ms** | 0.10 ms | 0.16 ms | 0.88 ms | 1.03× | 1.60× | 8.7× | `1.21e-13` | **A** |
| `n2` Triweight, `B=0` | **0.05 ms** | 0.05 ms | 0.08 ms | 0.59 ms | 1.03× | 1.50× | 11.3× | `1.99e-14` | **A** |
| `n3` Epanechnikov, `B=0` | 0.09 ms | **0.09 ms** | 0.15 ms | 0.78 ms | 0.92× | 1.61× | 8.3× | `1.66e-14` | **A** |
| `n3` Gaussian, `B=0` | **0.23 ms** | 0.40 ms | 0.34 ms | 1.28 ms | **1.69×** | **1.43×** | 5.5× | `4.74e-15` | **A** |
| `n3` Triweight, `B=5,000` | 92.64 ms (54.0k/s) | **87.88 ms (56.9k/s)** | 101.26 ms (49.4k/s) | 460.73 ms (10.9k/s) | 0.95× | 1.09× | 5.0× | `6.05e-13` | **C** |
| `n2` Triweight, `B=5,000` | 73.60 ms (67.9k/s) | **70.15 ms (71.3k/s)** | 77.97 ms (64.1k/s) | 406.94 ms (12.3k/s) | 0.95× | 1.06× | 5.5× | `4.32e-12` | **C** |
| `n3` Epanechnikov, `B=5,000` | 89.26 ms (56.0k/s) | **85.02 ms (58.8k/s)** | 97.98 ms (51.0k/s) | 435.18 ms (11.5k/s) | 0.95× | 1.10× | 4.9× | `2.98e-13` | **C** |
| `n3` Gaussian, `B=5,000` | **172.50 ms (29.0k/s)** | 236.88 ms (21.1k/s) | 227.94 ms (21.9k/s) | 642.30 ms (7.8k/s) | **1.37×** | **1.32×** | 3.7× | `4.24e-12` | **C** |
| `n3` Triweight, `B=10,000` | 190.42 ms (52.5k/s) | **182.94 ms (54.7k/s)** | 208.80 ms (47.9k/s) | 918.76 ms (10.9k/s) | 0.96× | 1.10× | 4.8× | `5.44e-13` | **C** |

---

## Scope, Limitations & Where We Lose

- **Where Clang NEON-C beats raw ARM64 (~4–5% on Triweight & Epanechnikov bootstrap):** On compact-support polynomial kernels (`B = 5,000` / `10,000`), Apple Clang 21's `-O3 -mcpu=native` NEON-intrinsics binary (`gpv_c_simd`) finishes in `87.88 ms` vs `92.64 ms` (`0.95×`) on `n3` Triweight. While both implementations run the same 4×-unrolled AXPY and 8-wide register-tiled KDE, Clang's backend performs tighter instruction scheduling across the 132 post-bootstrap `B`-element Heapsorts, fuses scalar pointer indexing in the active-bid compaction pass, and eliminates subroutine call overhead on the 4-array auction accumulation loop.
- **Where raw ARM64 NEON wins decisively (1.37×–1.69× on Gaussian):** Because `dist/gpv_arm64` inlines a vectorized 2-wide FP64 Cody–Waite + degree-13 Horner `exp(z)` directly in NEON registers (`<= 1 ULP`), it beats both Clang NEON-C (`1.37×`) and Clang Scalar-C (`1.32×`) at `B = 5,000` (`1.69×` at `B = 0`), where Clang falls back to scalar `libm` `exp()` calls.
- **Econometric Assumptions & Scope:** Implements symmetric Independent Private Values (IPV) with risk-neutral bidders and non-binding reserve prices within each homogeneous bidder-count stratum (`I` fixed). It does not estimate risk aversion (Lu & Perrigne 2008), affiliated/common values (Haile, Hong & Shum 2003), or endogenous entry; observed lot heterogeneity is assumed already homogenised (as in CRAN `qdfauction`'s `timber` object).
- **Fixed-Bandwidth Bootstrap & Tail Variance:** Bootstrap replications hold $(h_G, h_f)$ and the trimming window $[b_{\min}+\rho h_G, b_{\max}-\rho h_G]$ fixed at full-sample values (so the auction-contribution matrices $A_G, A_g$ are invariant across draws). In the sparse upper tail of right-skewed timber bids ($b > \$120$), small $\hat{g}(b)$ naturally widens the GPV inverse-bid confidence bands; boundary-corrected kernels (Hickman & Hubbard 2015) or quantile-based estimators (Marmer & Shneyerov 2012) are outside this kernel's scope.
- **Platform:** `dist/gpv_arm64` is a macOS Apple Silicon (AArch64 Darwin) Mach-O binary using XNU `svc #0x80` syscalls; Linux/Windows users can compile `baselines/c/gpv_c.c` or run `baselines/gpv_oracle.py`.

---

## Reproducing All 6 Verification Gates

```bash
./scripts/verify.sh
```

`scripts/verify.sh` runs all 6 local CI gates (zero GitHub-hosted minutes):
1. Read-only SHA-256 verification of `data/manifest.json` (`scripts/fetch_usfs_timber.py --verify-only`)
2. Clean rebuild of `dist/gpv_arm64` + `codesign -vvv` + `nm -u` (0 undefined symbols, `<= 65,536` B)
3. Compilation of matched Scalar-C (`build/gpv_c`) and NEON-intrinsics C (`build/gpv_c_simd`) with `-Wall -Wextra -Werror`
4. Binary hygiene, full `otool -tvj` reg-31 & NaN-unsafe opcode scan, zero workflows, zero leak check (`tests/test_binary_hygiene.py`)
5. Exact FP64 parity across `n2`/`n3`, all 3 kernels, seeded bootstrap, odd grid tails, and malformed/NaN/Inf/truncated/degenerate safety tests (`tests/test_parity.py`)
6. Local-CI guard and artifact integrity checks (`data/benchmark_results.json`, `assets/gpv_benchmark.png`, `assets/header.jpg`)

To re-run the full interleaved benchmark and regenerate `assets/gpv_benchmark.png`:

```bash
python3 scripts/benchmark.py && python3 scripts/plot_benchmark.py
```

## License

MIT — see [LICENSE](LICENSE).
