![gpv-silicon header](assets/header.jpg)

# `gpv-silicon`

**Guerre, Perrigne & Vuong (2000) Nonparametric First-Price Sealed-Bid Auction Identification, Right-Truncated Myerson (1981) Optimal Reserve Counterfactual & Auction-Clustered Bootstrap Confidence Bands in Raw Hand-Emitted ARM64 + NEON Machine Code.**

Zero C compiler, zero assembler, zero linker, zero `libc`/`libm` calls: `silicon/build_gpv.py` writes raw 32-bit little-endian AArch64 + 128-bit FP64 NEON `.2d` instruction words directly into a signed 16,630-byte macOS Mach-O executable (`dist/gpv_arm64`) using direct XNU kernel traps (`svc #0x80`).

---

## Key Results on Canonical USFS Timber Auctions

![USFS Timber Auctions GPV Estimation & ARM64 NEON Bootstrap Benchmark](assets/gpv_benchmark.png)

### Primary-Source Dataset Provenance

- **Dataset:** U.S. Forest Service (USFS) Timber First-Price Sealed-Bid Auctions (homogenised per-unit bids in USD/unit, removing lot appraisal and timber-volume heterogeneity within each bidder-count stratum).
- **Source URL:** `https://raw.githubusercontent.com/cran/qdfauction/master/data/timber.rda` (CRAN package `qdfauction` v0.3.0; documentation `man/timber.Rd`).
- **SHA-256 (`data/timber_raw.rda`):** `c2f7dff414402a61a751d0fa4365562ce849dde4d1ab1952c4753d6793d38598` (4,212 B). All extracted CSVs are pinned in `data/manifest.json` and strictly enforced on fetch and `--verify-only` by `scripts/fetch_usfs_timber.py`.
- **Sample Size:** **215 sealed-bid auctions / 538 bids** split into two separate bidder-count strata:
  - **`n2`:** 107 auctions × 2 bidders = 214 bids (`[$19.91, $363.39]`, mean `$78.91/unit`).
  - **`n3`:** 108 auctions × 3 bidders = 324 bids (`[$6.95, $475.23]`, mean `$77.20/unit`).
- **Citations:**
  - Guerre, E., Perrigne, I., & Vuong, Q. (2000). *Optimal Nonparametric Estimation of First-Price Auctions.* Econometrica, 68(3), 525–574.
  - Lu, J., & Perrigne, I. (2008). *Estimating risk aversion from ascending and sealed-bid auctions: the case of timber auction data.* Journal of Applied Econometrics, 23(7), 871–896. DOI: `10.1002/jae.1032`; Data Archive DOI: `10.15456/jae.2022319.0720356598`.
  - Haile, P. A., Hong, H., & Shum, M. (2003). *Nonparametric Tests for Common Values in First-Price Sealed-Bid Auctions.* Cowles Foundation Discussion Paper 1445.
  - Myerson, R. B. (1981). *Optimal Auction Design.* Mathematics of Operations Research, 6(1), 58–73.

### Empirical GPV Estimates (`dist/gpv_arm64`, Triweight Kernel, `B = 5,000` Auction-Clustered Bootstrap)

All reserve counterfactuals in the default table evaluate a **discretized, right-truncated valuation distribution** on $[0, \hat{q}_{0.92}(\hat{v})]$ ($M=64$ grid points, rescaled by raw integrated mass $\hat{F}_{\text{raw}}(\hat{q}_{0.92})$ so $\tilde{F}(\hat{q}_{0.92}) = 1$, assuming seller's own valuation $v_0 = 0$). Bracketed intervals on scalar summaries are **95% auction-clustered percentile bootstrap CIs** (`B = 5,000`, `0 / 320,000` sparse grid fallbacks and `0 / 5,000` empty-trim fallbacks in both strata): shading/markup CIs and uniform sup-$t$ critical values $c_{0.95}$ (for the functional curves $\hat{v}(b)$ and $\hat{f}(v)$) are computed directly inside `dist/gpv_arm64`, while the Myerson counterfactual CIs ($R(0)$, $r^*$, $R(r^*)$, $\Delta\%$) are computed in Python by `scripts/benchmark.py::_myerson_bootstrap_uncertainty` using the identical `SplitMix64` auction weights.

| Stratum | Auctions ($L$) | Bidders ($I$) | Trimmed Bids ($N_{\text{trim}}/N$) | $h_G$, $h_f$ ($/unit) | Mean Bid Shading $(v-b)/v$ [95% CI] | Raw Mass on $[0, \hat{q}_{0.92}]$ (Excl. Tail) | Truncated $R(0)$ [95% CI] | Truncated $r^*$ [95% CI] ($\Delta v$) | Truncated $R(r^*)$ ($\Delta\%$ [95% CI]) | Sup-$t$ $c_{0.95}$ ($v$, $f$) |
|---|---:|---:|---:|---:|---|---:|---|---|---|---:|
| **`n2`** | 107 | 2 | 190 / 214 | 25.65, 79.28 | **38.97%** [35.21%, 42.43%] | 0.9077 (9.23%) | $86.64 [$79.42, $98.69] | **$83.75** [$75.38, $92.13] ($8.38) | **$92.29** (+6.53% [+5.54%, +7.36%]) | 3.461, 3.598 |
| **`n3`** | 108 | 3 | 304 / 324 | 25.25, 46.82 | **29.14%** [25.89%, 31.53%] | 0.9153 (8.47%) | $89.21 [$81.71, $98.49] | **$63.64** [$57.86, $69.43] ($5.79) | **$89.65** (+0.50% [+0.32%, +0.68%]) | 3.641, 3.698 |

Descriptively, the 3-bidder stratum (`n3`) exhibits **9.83 percentage points** lower mean bid shading (`29.14%` vs `38.97%`) and a smaller relative reserve gain on the right-truncated support (`+0.50%` / `+$0.44` vs `+6.53%` / `+$5.66`) than the 2-bidder stratum (`n2`). Because `n2` and `n3` are separate bidder-count strata rather than a ceteris paribus addition of a bidder from an identical valuation distribution, this is **not** a causal Bulow–Klemperer test (indeed, `n3` no-reserve revenue `$89.21` is below `n2` truncated-support optimal-reserve revenue `$92.29`).

### Disclosure 1: Upper-Tail Non-Monotonicity in `n2` (`v'(b) < 0`)

GPV (2000) IPV rationalizability requires the inverse bid function $v(b) = b + \frac{G(b)}{(I-1)g(b)}$ to be strictly increasing. An automated monotonicity check across the full `[q05, q95]` trimmed bid grid (`tests/test_parity.py::test_inverse_bid_monotonicity_diagnostic`, Panel B above) shows:
- **`n3` (`b` in `[$36.42, $146.00]`):** **0** decreasing steps across all 63 grid intervals (strictly increasing).
- **`n2` (`b` in `[$50.55, $141.66]`):** **8 consecutive decreasing steps** in the sparse upper tail (`b` from `$115.63` to `$127.20`), where $\hat{v}(b)$ falls by `$70.04` from `$568.23` down to `$498.20` before rising again. This finite-sample failure arises from noisy denominator density estimates $\hat{g}(b)$ in the sparse right tail of 2-bidder auctions (only a handful of bids lie above `$115`). Panel B plots the **entire** bid grid with the violation shaded rather than cropping it out.

### Disclosure 2: Sensitivity of Myerson Reserve Counterfactual to Right-Truncation Cutoff & Grid Resolution

By default (`v_grid_hi = 0`), the binary evaluates $\hat{f}(v)$ and $R(r)$ on $[0, \hat{q}_{0.92}(\hat{v})]$ and rescales by raw mass `f_cdf_mass` (`0.9077` for `n2`, `0.9153` for `n3`), excluding `9.23%` (`n2`) and `8.47%` (`n3`) of upper-tail density mass. Because trimmed GPV pseudo-values have extreme sparse-tail outliers (`max = $3,457.07` in `n2`, `$4,097.58` in `n3`), the table below reports sensitivity across `q92`, `q95`, `q98`, and `q100` (full trimmed support) at both `M = 64` and `M = 256` directly from `dist/gpv_arm64`:

| Stratum | Grid ($M$) | Support Cutoff | $\bar{v}_{\text{grid}}$ ($/unit) | Step $\Delta v$ ($/unit) | Raw Mass $\hat{F}_{\text{raw}}$ | Excl. Tail | $R(0)$ | $r^*$ | $R(r^*)$ | Gain ($\Delta\$$, $\Delta\%$) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`n2`** | 64 | `q92` (default) | $527.65 | $8.38 | 0.9077 | 9.23% | $86.64 | $83.75 | $92.29 | +$5.66 (+6.53%) |
| **`n2`** | 64 | `q95` | $649.27 | $10.31 | 0.9460 | 5.40% | $90.87 | $82.45 | $96.62 | +$5.74 (+6.32%) |
| **`n2`** | 64 | `q98` | $1,499.40 | $23.80 | 0.9756 | 2.44% | $95.31 | $95.20 | $101.19 | +$5.89 (+6.18%) |
| **`n2`** | 64 | `q100` (full trimmed) | $3,457.07 | $54.87 | 0.9965 | 0.35% | $100.49 | $438.99 | $108.46 | +$7.97 (+7.93%) |
| **`n2`** | 256 | `q92` | $527.65 | $2.07 | 0.9078 | 9.22% | $86.60 | $84.84 | $92.25 | +$5.65 (+6.52%) |
| **`n2`** | 256 | `q95` | $649.27 | $2.55 | 0.9461 | 5.39% | $90.81 | $86.57 | $96.64 | +$5.83 (+6.42%) |
| **`n2`** | 256 | `q98` | $1,499.40 | $5.88 | 0.9762 | 2.38% | $94.99 | $88.20 | $100.97 | +$5.97 (+6.29%) |
| **`n2`** | 256 | `q100` (full trimmed) | $3,457.07 | $13.56 | 0.9957 | 0.43% | $98.86 | $474.50 | $111.77 | +$12.91 (+13.06%) |
| **`n3`** | 64 | `q92` (default) | $364.49 | $5.79 | 0.9153 | 8.47% | $89.21 | $63.64 | $89.65 | +$0.44 (+0.50%) |
| **`n3`** | 64 | `q95` | $585.77 | $9.30 | 0.9476 | 5.24% | $94.51 | $65.09 | $94.77 | +$0.26 (+0.27%) |
| **`n3`** | 64 | `q98` | $1,519.06 | $24.11 | 0.9769 | 2.31% | $103.24 | $0.00 | $103.24 | +$0.00 (+0.00%) |
| **`n3`** | 64 | `q100` (full trimmed) | $4,097.58 | $65.04 | 1.0616 | -6.16% | $114.40 | $3,772.37 | $165.44 | +$51.05 (+44.62%) |
| **`n3`** | 256 | `q92` | $364.49 | $1.43 | 0.9154 | 8.46% | $89.14 | $62.89 | $89.72 | +$0.57 (+0.64%) |
| **`n3`** | 256 | `q95` | $585.77 | $2.30 | 0.9477 | 5.23% | $94.35 | $64.32 | $94.93 | +$0.58 (+0.62%) |
| **`n3`** | 256 | `q98` | $1,519.06 | $5.96 | 0.9774 | 2.26% | $102.29 | $65.53 | $102.77 | +$0.49 (+0.48%) |
| **`n3`** | 256 | `q100` (full trimmed) | $4,097.58 | $16.07 | 0.9981 | 0.19% | $112.54 | $1,173.03 | $161.92 | +$49.38 (+43.87%) |

Two practical takeaways emerge: (1) across interior truncations `q92`–`q98` with a fine grid (`M=256`), the interior optimal reserve is stable (`$84.84–$88.20` for `n2` with `+6.29%–6.52%` gain; `$62.89–$65.53` for `n3` with `+0.48%–0.64%` gain), while $R(0)$ rises substantially as upper-tail valuation mass enters; (2) on the full trimmed support (`q100`), isolated extreme pseudo-values create a spurious upper-tail mode (`r* = $474.50` for `n2`, `$1,173.03` for `n3`, and coarse trapezoidal quadrature at `M=64` overshoots unit mass to `1.0616` when $\Delta v > h_f$).

---

## Estimator & Vectorized Architecture

1. **Stage 1 (Bid Distribution & Inverse Bid Function):**
   - Empirical bid CDF $\hat{G}(b) = \frac{1}{N}\sum_{k=1}^N \mathbf{1}(b_k \le b)$ and kernel PDF $\hat{g}(b) = \frac{1}{N h_G}\sum_{k=1}^N K\!\left(\frac{b - b_k}{h_G}\right)$ supporting **Triweight** ($K(u)=\frac{35}{32}(1-u^2)^3\mathbf{1}(|u|\le 1)$), **Epanechnikov** ($K(u)=\frac{3}{4}(1-u^2)\mathbf{1}(|u|\le 1)$), and **Gaussian** ($K(u)=\frac{1}{\sqrt{2\pi}}e^{-u^2/2}$).
   - Robust, kernel-adjusted rule-of-thumb bandwidth $h = c_K \min(\hat{\sigma}, \text{IQR}/1.3489795)\,N^{-1/5}$ (a Silverman-style robust scale with kernel constants $c_K$, distinct from GPV's Monte Carlo specification, with explicit header overrides) and boundary trimming $b \in [b_{\min} + \rho h_G, b_{\max} - \rho h_G]$.
   - GPV (2000) pseudo-private values $\hat{v}_i = b_i + \frac{\hat{G}(b_i)}{(I-1)\hat{g}(b_i)}$ and bid shading $(\hat{v}_i - b_i)/\hat{v}_i$.
2. **Stage 2 (Valuation Density & Right-Truncated Discretized Myerson Counterfactual):**
   - Second-stage KDE $\hat{f}(v)$ on trimmed pseudo-values over $[v_{\text{lo}}, v_{\text{hi}}]$ (default $[0, \hat{q}_{0.92}(\hat{v})]$) with cumulative trapezoidal CDF $\tilde{F}(v) = \hat{F}_{\text{raw}}(v) / \hat{F}_{\text{raw}}(v_{\text{hi}})$ and discretized expected seller revenue (assuming seller's own valuation $v_0 = 0$):
     $$R(r) = I r \tilde{F}(r)^{I-1}(1-\tilde{F}(r)) + \int_r^{v_{\text{hi}}} I(I-1) v \tilde{F}(v)^{I-2}(1-\tilde{F}(v)) \tilde{f}(v)\,dv.$$
   - Note: `rev_no_reserve` (`rev_grid[0]`) is expected seller revenue with no binding reserve on the truncated support $[v_{\text{lo}}, v_{\text{hi}}]$ (under $\tilde{F}(v_{\text{lo}})=0$, $R(v_{\text{lo}})$ equals the truncated-support no-reserve revenue when $v_{\text{lo}} = 0$, and equals the lower-endpoint reserve revenue if a positive `v_grid_lo` override is supplied).
3. **High-Throughput Auction-Clustered Bootstrap:**
   - Precomputes per-auction contribution matrices $A_G, A_g$ once, then resamples $L$ whole auctions with replacement via deterministic 64-bit `SplitMix64` across $B \in [2, 100\,000]$ replications.
   - Stage 1 aggregates active auctions ($w_l > 0$) using 4×-unrolled 8-wide FP64 NEON `fmla.2d` AXPY; Stage 2 evaluates $\hat{f}^{(r)}(v_m)$ via an 8-wide register-tiled FP64 NEON loop holding 4 coordinate vectors (`v20..v23`) and 4 accumulators (`v16..v19`) in registers.
   - Computes **pointwise 95% percentile bands** (in-place iterative $O(B\log B)$ Heapsort, zero recursion) and **uniform 95% studentized sup-$t$ bands** (vectorized 2-wide NEON `fsub.2d` / `fabs.2d` / `fmax.2d`) for the functional curves $\hat{v}(b)$ and $\hat{f}(v)$, plus **95% percentile intervals** for scalar mean shading and mean markup.

### Binary & Mach-O Properties (`dist/gpv_arm64`)

- **Size:** **16,630 bytes** total signed Mach-O file (`10,208` B `__text` = `2,552` AArch64 instructions, `615` B `__const` rodata, inline SHA-256 ad-hoc `LC_CODE_SIGNATURE`). The `__TEXT` code+rodata payload (`10,823` B) fits inside a single 16 KiB Apple Silicon VM page, and the total signed executable (`16,630` B) is well within the `65,536` B budget.
- **NEON & Syscalls:** **272** genuine 128-bit FP64 NEON `.2d` instructions (`454` total NEON/Q ops) and **35** direct XNU `svc #0x80` kernel traps (`open`, `lseek`, `mmap`, `write`, `close`, `exit`).
- **Dynamic Linking Qualification:** The Mach-O header includes `LC_LOAD_DYLIB /usr/lib/libSystem.B.dylib` strictly because macOS `dyld` requires it for main executables on modern Darwin kernels; `nm -u dist/gpv_arm64` exits 0 with **empty output** (zero symbols imported, zero `libc`/`libm` functions called, zero `__stubs`).
- **Measured Transcendental ULP Bounds (Zero `libm`, Direct Binary + Exhaustive Verification):**
  - `N^(-1/5)` (exponent seed + 12 residual Newton-Raphson `fmadd` iterations): **≤ 2 ULP** across **all 999,999 integers** $N \in [2, 1\,000\,000]$ (worst-case `N = 2,213`; `0 ULP` at `N = 81`) via fused-FMA exhaustive scan, and **≤ 2 ULP** measured directly on `dist/gpv_arm64` `h_G` vs `gpv_c` (`libm pow`) across `N ∈ {8, 81, 214, 324, 1586, 1708, 2213, 4096}`.
  - 2-wide NEON `exp(z)` for Gaussian kernel (Cody–Waite split $\ln 2$ range reduction + degree-13 Horner polynomial + `shl.2d #52` IEEE-754 exponent scaling): **≤ 1 ULP** (`max_rel = 2.21e-16`) across 200,001 fused-FMA samples in $z \in [-708.0, 0.0]$; **≤ 2 ULP** (`max_rel = 2.62e-16`) measured directly on `dist/gpv_arm64` Stage-2 Gaussian `f_grid` across `2,028` grid points in $z \in [-708.0, 0.0]$; $z < -708.0$ verified masked to exact `0.0` in `tests/test_parity.py`.

### Exact Disassembly Proof (`otool -tvj dist/gpv_arm64`)

| Address | Machine Word | Assembly | Kernel Role |
|---|---|---|---|
| `0x100002c14` | `1e63cc20` | `fcsel d0, d1, d3, gt` | Branchless heapsort child selection (`_heapsort_f64`) |
| `0x100002ef0` | `4ddfcd9b` | `ld1r.2d { v27 }, [x12], #8` | Fused load-and-broadcast `data[j]` in 8-wide KDE |
| `0x100002f3c` | `6ee0c804` | `fcmge.2d v4, v0, #0.0` | Branchless `1 - u^2 >= 0` support mask (lanes 0–1) |
| `0x100002f40` | `4e241c00` | `and.16b v0, v0, v4` | Zero outside compact support `[-1, 1]` |
| `0x100002f5c` | `6e60dc04` | `fmul.2d v4, v0, v0` | Triweight `(1 - u^2)^2` (4-way unrolled `v0..v3`) |
| `0x100002f60` | `6e60dc80` | `fmul.2d v0, v4, v0` | Triweight `(1 - u^2)^3` |
| `0x100002f7c` | `4fdc1010` | `fmla.2d v16, v0, v28[0]` | Register-tiled indexed-lane FMA into `v16..v19` accumulators |
| `0x100003214` | `4e69f401` | `fmax.2d v1, v0, v9` | NaN-propagating clamp `z_safe = max(z, -708.0)` (hoisted `v9`) |
| `0x10000321c` | `4e618842` | `frintn.2d v2, v2` | Cody–Waite integer multiple $k = \text{rint}(z / \ln 2)$ |
| `0x100003220` | `4eebcc41` | `fmls.2d v1, v2, v11` | Exact range reduction $r = (z - k\ln 2_{\text{hi}}) - k\ln 2_{\text{lo}}$ |
| `0x10000322c` | `4e61cda3` | `fmla.2d v3, v13, v1` | Degree-13 Horner step (`<= 1 ULP`, 18 hoisted constants in `v8..v25`) |
| `0x1000036f0` | `4e70cc80` | `fmla.2d v0, v4, v16` | Weighted bootstrap AXPY accumulation |

---

## Verified Parity & Matched-Workload Benchmarks

- **Host:** Apple M5 Max (`arm64`, 18-core, `Apple clang version 21.0.0`, Python `3.13.18`, NumPy `2.5.5`, single-threaded BLAS pinned via `VECLIB_MAXIMUM_THREADS=1`).
- **Timer Boundary & Live `CNTFRQ_EL0`:** Identical compute-only `ISB` + `CNTVCT_EL0` timing boundary across `dist/gpv_arm64`, `build/gpv_c_simd` (`-O3 -mcpu=native -fno-fast-math` with `<arm_neon.h>` **and the identical vectorized 2-wide Cody–Waite polynomial `exp_neon_2d`** for apples-to-apples Gaussian comparison), and `build/gpv_c` (`-O3 -mcpu=native -fno-fast-math` with `libm exp()`). File I/O, input validation, and memory allocation (`SYS_mmap` / `malloc`) occur strictly **outside** the timer. Each binary reads its own live `CNTFRQ_EL0` for tick-to-ms conversion: macOS XNU exposes `24,000,000 Hz` (`41.67 ns`/tick) to `dist/gpv_arm64` (`LC_BUILD_VERSION 14.0` for broad macOS 14+ compatibility) and native `1,000,000,000 Hz` (`1.0 ns`/tick) to the Clang binaries (host SDK `27.3`); both frequencies are logged in `data/benchmark_results.json`.
- **Methodology & True Relative Error:** 1 warmup + 7 interleaved trials (5 for `B = 10,000`) with rotated engine order per trial; medians reported below. **True Max Rel Err** is $\max_{|b|>10^{-12}} |a-b|/|b|$ (no `max(1, |b|)` floor), reported alongside **Density/SE Rel Err** (on small densities/SEs `g_bid, g_grid, f_grid, F_grid, v_se, f_se`) and **Max Abs Err**. Parity classes are computed dynamically (`Class A`: `B=0` true rel `< 1e-12`; `Class C`: seeded bootstrap density/SE rel `< 1e-11`, abs `< 1e-10`, overall rel `< 1e-8`; `benchmark.py` aborts on any `FAIL` or non-finite value).

| Workload (USFS, $M=64$) | Raw ARM64 NEON (`dist/gpv_arm64`) | Clang NEON-C (`gpv_c_simd`, SIMD `exp`) | Clang Scalar-C (`gpv_c`, `libm exp`) | Python NumPy/SciPy | ARM64 vs NEON-C | ARM64 vs Scalar-C | ARM64 vs Python | True Max Rel Err (Density/SE; Abs) | Parity Class |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `n3` Triweight, `B=0` | **0.08 ms** | 0.10 ms | 0.16 ms | 0.80 ms | 1.14× | 1.91× | 9.6× | `3.70e-14` (`2.71e-14`; `1.50e-11`) | **A** |
| `n2` Triweight, `B=0` | **0.04 ms** | 0.05 ms | 0.08 ms | 0.57 ms | 1.13× | 1.71× | 12.9× | `3.30e-14` (`3.30e-14`; `1.86e-11`) | **A** |
| `n3` Epanechnikov, `B=0` | **0.08 ms** | 0.09 ms | 0.15 ms | 0.76 ms | 1.18× | 1.84× | 9.5× | `2.23e-14` (`2.23e-14`; `1.64e-11`) | **A** |
| `n3` Gaussian, `B=0` | 0.21 ms | **0.20 ms** | 0.27 ms | 1.21 ms | 0.97× | 1.33× | 5.9× | `9.76e-15` (`9.76e-15`; `1.46e-11`) | **A** |
| `n3` Triweight, `B=5,000` | 70.46 ms (71.0k/s) | **69.10 ms (72.4k/s)** | 89.68 ms (55.8k/s) | 360.39 ms (13.9k/s) | 0.98× | 1.27× | 5.1× | `6.05e-13` (`2.71e-14`; `1.50e-11`) | **C** |
| `n2` Triweight, `B=5,000` | 55.44 ms (90.2k/s) | **55.17 ms (90.6k/s)** | 71.67 ms (69.8k/s) | 296.58 ms (16.9k/s) | 1.00× | 1.29× | 5.3× | `8.39e-10`\* (`3.30e-14`; `1.86e-11`) | **C** |
| `n3` Epanechnikov, `B=5,000` | 69.26 ms (72.2k/s) | **69.07 ms (72.4k/s)** | 90.25 ms (55.4k/s) | 314.60 ms (15.9k/s) | 1.00× | 1.30× | 4.5× | `1.14e-11` (`2.23e-14`; `1.64e-11`) | **C** |
| `n3` Gaussian, `B=5,000` | **121.77 ms (41.1k/s)** | 124.10 ms (40.3k/s) | 202.00 ms (24.8k/s) | 483.44 ms (10.3k/s) | 1.02× | 1.66× | 4.0× | `4.24e-12` (`1.26e-14`; `1.46e-11`) | **C** |
| `n3` Triweight, `B=10,000` | 146.93 ms (68.1k/s) | **146.66 ms (68.2k/s)** | 191.20 ms (52.3k/s) | 688.60 ms (14.5k/s) | 1.00× | 1.30× | 4.7× | `5.44e-13` (`2.71e-14`; `1.50e-11`) | **C** |

\*On `n2` Triweight `B=5,000`, `v_unif_lo = v_hat - c_{0.95} * se` crosses zero at grid index 47 (`554.197 - 554.192 = +0.00515`), amplifying a `4.32e-12` FP64 rounding difference into `8.39e-10` true relative error (identical `8.37e-10` in both Clang C binaries); true relative error on all densities and SEs is `3.30e-14`.

### Lower-Tail Two-Sided Audit Receipt (Apple M5 Max, Dec 25, 2026)

To close the one-sided audit caveat on lower-tail (`<0.95×`) repos, both `dist/gpv_arm64` and `build/gpv_c_simd` (`-O3 -mcpu=native -fno-fast-math`) were phase-profiled and disassembled side-by-side live on Apple M5 Max:

- **Pre-fix live M5 Max baseline (`n3` Triweight, `B=5,000`):** `arm64_ms = 90.74 ms`, `fair_c_ms = 85.44 ms`, `prior_ratio = 0.9416×` (matching published `0.9412×`); `n3` Gaussian `B=5,000`: `164.38 ms` vs `149.30 ms` (`0.9083×`).
- **`c_ffast_math_check`:** `CLEAN` — `build/gpv_c_simd` is compiled with `-O3 -mcpu=native -fno-fast-math`; disassembly (`otool -tvj`) confirms zero `-ffast-math`, zero approximate reciprocal (`frecpe`/`frsqrte`), and exact wall-clock agreement with live `CNTFRQ_EL0` (`24 MHz` vs `1,000 MHz`).
- **`asm_handicap_found`:** `YES (Case B — symmetric codegen handicaps removed on both sides, 0.000e+00 bit-exact FP64 parity preserved)`:
  1. **ARM64 `_heapsort_f64` (`+4.17 ms` at `B=5,000`, >100% of Triweight/Epanechnikov gap):** Hand-emitted assembly used two unpredictable 50/50 data-dependent `b.le` branches per sift-down step plus a redundant `a[cur]` reload, whereas Clang automatically if-converted both into `csel`. Converting `_heapsort_f64` to branchless `csel`/`fcsel` with register-kept `a[cur]` revealed a mirror C-side handicap (`gpv_c_simd.c` indexed `a[best]` without a scalar `best_val`, emitting 3 dependent reloads per sift step). Keeping `cur_val`/`best_val` in registers on both sides speeds up both engines by ~15% and brings Triweight/Epanechnikov to exact parity.
  2. **ARM64 Gaussian `_emit_neon_exp_2d_inline` (`+4.27 ms` on Gaussian `B=5,000`):** Hand-emitted assembly reloaded all 19 128-bit constants via PC-relative `ldr q` + 13 redundant `mov.16b` + 3 loop-invariant branches inside every `j` iteration; hoisting all 18 constants into `v8..v25` outside the loop removed the handicap and exposed a mirror C-side handicap where Clang if-converted `if (out_cdf)` into 9 dead instructions (including a stack reload) inside the `out_cdf == NULL` Gaussian loop. Hoisting `!out_cdf && kid == 2` in both removes ~20–40 ms across both engines.
  3. **ARM64 8-wide KDE (`+0.39–0.47 ms`):** Specialized Epanechnikov weighted/unweighted 8-wide loops (zero inner-loop branches) and replaced `ldr d + dup.2d` with `ld1r.2d` + indexed-lane `fmul.2d`/`fmla.2d` + `fcmge.2d #0.0`.
- **Post-fix live M5 Max parity (`n3` Triweight, `B=5,000`):** `arm64_ms = 70.46 ms`, `fair_c_ms = 69.10 ms`, `live_ratio = 0.9807×` (`0.98×`); across all five `B >= 5,000` bootstrap workloads, `live_ratio` spans **`0.98×–1.02×`** (`n2` Triweight `1.00×`, `n3` Epanechnikov `1.00×`, `n3` Gaussian `1.02×`, `n3` Triweight `B=10,000` `1.00×`).
- **`verdict`:** `PARITY_TIE` — once both assembly-side and mirror C-side codegen handicaps are eliminated under strict IEEE-754 `-fno-fast-math`, hand-emitted ARM64+NEON and Clang NEON-C tie within ±2% across every bootstrap workload (`0.98×–1.02×`).

---

## Scope, Limitations & Where We Lose

- **Matched ARM64+NEON vs Clang NEON-C (~±2% parity across all bootstrap workloads):** After removing both assembly-side handicaps (branching heapsort, unhoisted Gaussian `exp` literal loads, unspecialized Epanechnikov 8-wide loop) and mirror C-side handicaps (memory-reloading `a[best]` in heapsort, dead `out_cdf` work inside Gaussian KDE), `dist/gpv_arm64` and Apple Clang 21 (`-O3 -mcpu=native -fno-fast-math`) achieve strict parity (`0.98×–1.02×`) across all five `B >= 5,000` bootstrap benchmarks and `0.97×` on Gaussian `B=0`, while raw ARM64 leads `1.13×–1.18×` on sub-millisecond `B=0` compact-kernel passes. Against Clang Scalar-C (`-O3 -mcpu=native` with `libm exp`), raw ARM64 wins across all 9 workloads (`1.27×–1.91×`, including `1.66×` on Gaussian `B=5,000`), and against single-threaded Python NumPy/SciPy by `4.0×–12.9×`.
- **Econometric Assumptions & Scope:** Implements symmetric Independent Private Values (IPV) with risk-neutral bidders, non-negative bids (`bids >= 0` enforced), seller's own valuation $v_0 = 0$, and non-binding reserve prices within each homogeneous bidder-count stratum (`I` fixed). It does not estimate risk aversion (Lu & Perrigne 2008), affiliated/common values (Haile, Hong & Shum 2003), or endogenous entry; observed lot heterogeneity is assumed already homogenised (as in CRAN `qdfauction`'s `timber` object).
- **Bootstrap Inference Caveats:**
  - Bootstrap replications hold $(h_G, h_f)$ and the trimming window $[b_{\min}+\rho h_G, b_{\max}-\rho h_G]$ fixed at full-sample values (so the auction-contribution matrices $A_G, A_g$ are invariant across draws).
  - **Uniform vs Percentile:** Studentized uniform 95% sup-$t$ bands are computed for $\hat{v}(b)$ and $\hat{f}(v)$ only; scalar summaries (`mean_shading`, `mean_markup`, and Myerson counterfactuals) use 95% percentile intervals.
  - **Smoothing Bias:** Nonparametric KDE bootstrap bands quantify sampling variance around the smoothed estimator and do **not** establish nominal frequentist coverage in the presence of finite-sample KDE smoothing bias (undersmoothing or explicit bias correction is outside this kernel's scope).
  - **Sparse-Draw Fallback:** If a bootstrap draw produces $\hat{g}^{(r)} \le 10^{-15}$ at a grid point or zero active trimmed bids, the engine substitutes the full-sample point estimate to avoid division by zero (which could attenuate extreme-tail variance on tiny samples; on USFS `n2` and `n3` at `B=5,000`, `0 / 320,000` grid cells and `0 / 5,000` draws triggered fallback).
- **Safety & Input Bounds:** All three binaries reject negative bids, negative grid lower bounds, non-finite inputs, `N > 10,000` (unconditional Stage-1 $O(N^2)$ work cap even at `B=0`), and any non-finite or infinite integrated density mass / Myerson revenue (`rc=7`).
- **Platform:** `dist/gpv_arm64` is a macOS Apple Silicon (AArch64 Darwin) Mach-O binary using XNU `svc #0x80` syscalls; Linux/Windows users can compile `baselines/c/gpv_c.c` or run `baselines/gpv_oracle.py`.

---

## Reproducing All 6 Verification Gates

```bash
./scripts/verify.sh
```

`scripts/verify.sh` is 100% self-contained (zero private host paths, zero GitHub-hosted minutes) and runs all 6 local CI gates:
1. Read-only SHA-256 verification of `data/manifest.json` (`scripts/fetch_usfs_timber.py --verify-only`)
2. Clean rebuild of `dist/gpv_arm64` + `codesign -vvv` + `nm -u` (0 undefined symbols, `<= 65,536` B)
3. Compilation of matched Scalar-C (`build/gpv_c`) and NEON-intrinsics C (`build/gpv_c_simd`) with `-Wall -Wextra -Werror`
4. Binary hygiene, full instruction-by-instruction `otool -tvj` reg-31/SP/stub/NaN-opcode audit, zero workflows, and relative-path zero-leak check across code/JSON/CSV files (`tests/test_binary_hygiene.py`)
5. Exact FP64 parity (true relative + density/SE + absolute error) across `n2`/`n3`, all 3 kernels, seeded bootstrap, odd `M=37` across all 3 binaries, automated monotonicity diagnostic, direct binary ULP bounds, and adversarial safety tests (`tests/test_parity.py`)
6. Zero workflows and end-to-end live-binary / `data/benchmark_results.json` / `README.md` / PNG+JPG artifact consistency verification

To re-run the full interleaved benchmark and regenerate `assets/gpv_benchmark.png`:

```bash
python3 scripts/benchmark.py && python3 scripts/plot_benchmark.py
```

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (gpv-silicon):** **No — Rust / C (LLVM) with explicit NEON intrinsics matches raw ARM64+NEON (`0.98×` on `n3` Triweight `B=5,000`; `0.98×–1.02×` across all 5 bootstrap workloads) with full portability.** Raw ARM64 leads `1.14×` on `B=0` single pass (`0.08` vs `0.10 ms`) and ties matched NEON-C on `B=5,000` bootstrap (`70.46` vs `69.10 ms`, `0.98×`; `121.77` vs `124.10 ms`, `1.02×` on Gaussian). Because Rust (`rustc -C opt-level=3 -C target-cpu=native` + `std::arch::aarch64`) shares the same LLVM AArch64 backend as Clang `-O3 -mcpu=native`, Rust/C delivers equal speed, compile-time safety, `x86_64`/Linux portability, and easy multi-core scaling without raw assembly maintenance.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched NEON-C / LLVM (`-O3 -mcpu=native`) | Scalar-C (`-O3` no-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`USFS Timber Auctions n3 Triweight (B=5,000; B=0: 1.14×)`) | **`70.46 ms`** (`1.00×`) | `69.10 ms` (**`0.98×`**) | `89.68 ms` (`1.27×`) | 360.39 ms (`5.1×` vs Python NumPy/SciPy; `9.6×` at B=0) |
| **Binary Footprint & Imports** | **`16,630 B`**, `454` NEON/Q ops (`272` `.2d`), **`0` libc/libm imports** | `50,680 B` (`clang`/LLVM; same backend as `rustc`) | ~`34–51 KiB` (`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.

## License

MIT — see [LICENSE](LICENSE).
