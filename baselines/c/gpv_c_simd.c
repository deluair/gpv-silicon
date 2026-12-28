/*
 * Matched NEON-Intrinsics (<arm_neon.h>) C baseline for Guerre, Perrigne & Vuong (2000)
 * Nonparametric First-Price Auction Identification + Myerson Reserve Counterfactual +
 * Auction-Clustered Bootstrap (Pointwise & Uniform Sup-t 95% Bands).
 *
 * Uses equally-blocked 4x-unrolled 8-wide FP64 NEON (`float64x2_t`) AXPY,
 * register-tiled 8-wide Stage-2 KDE, matched 2-wide NEON Cody-Waite + degree-13
 * Horner `exp(z)` for Gaussian kernels, and 2-wide NEON sup-t updates, with identical
 * input/output wire format and identical compute-only CNTVCT_EL0 timer boundaries.
 * Compile: clang -O3 -mcpu=native -fno-fast-math -o build/gpv_c_simd baselines/c/gpv_c_simd.c -lm
 */

#include <arm_neon.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define GPV_MAGIC 0x0000000031565047ULL
#define GPV_VERSION 1ULL
#define IN_HDR_BYTES 128
#define OUT_HDR_BYTES 256

static inline uint64_t read_cntvct(void) {
    uint64_t v;
    __asm__ volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(v) :: "memory");
    return v;
}

static inline uint64_t read_cntfrq(void) {
    uint64_t v;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(v));
    return v;
}

static void heapsort_f64(double *a, uint64_t n) {
    if (n < 2) return;
    for (uint64_t i = n / 2; i > 0; --i) {
        uint64_t cur = i - 1;
        double cur_val = a[cur];
        for (;;) {
            uint64_t left = (cur << 1) + 1;
            if (left >= n) break;
            uint64_t best = cur;
            double best_val = cur_val;
            double lv = a[left];
            if (lv > best_val) {
                best = left;
                best_val = lv;
            }
            uint64_t right = left + 1;
            if (right < n) {
                double rv = a[right];
                if (rv > best_val) {
                    best = right;
                    best_val = rv;
                }
            }
            if (best == cur) break;
            a[cur] = best_val;
            a[best] = cur_val;
            cur = best;
        }
    }
    for (uint64_t end = n - 1; end > 0; --end) {
        double cur_val = a[end];
        a[end] = a[0];
        a[0] = cur_val;
        uint64_t cur = 0;
        for (;;) {
            uint64_t left = (cur << 1) + 1;
            if (left >= end) break;
            uint64_t best = cur;
            double best_val = cur_val;
            double lv = a[left];
            if (lv > best_val) {
                best = left;
                best_val = lv;
            }
            uint64_t right = left + 1;
            if (right < end) {
                double rv = a[right];
                if (rv > best_val) {
                    best = right;
                    best_val = rv;
                }
            }
            if (best == cur) break;
            a[cur] = best_val;
            a[best] = cur_val;
            cur = best;
        }
    }
}

static double quantile_sorted(const double *a, uint64_t n, double p) {
    double pos = p * (double)(n - 1);
    uint64_t lo = (uint64_t)floor(pos);
    uint64_t hi = (lo + 1 < n) ? (lo + 1) : (n - 1);
    double frac = pos - (double)lo;
    return a[lo] + frac * (a[hi] - a[lo]);
}

static double sample_se(const double *a, uint64_t n) {
    double sum = 0.0;
    for (uint64_t i = 0; i < n; ++i) sum += a[i];
    double mu = sum / (double)n;
    double ss = 0.0;
    for (uint64_t i = 0; i < n; ++i) {
        double d = a[i] - mu;
        ss += d * d;
    }
    return sqrt(ss / (double)(n - 1));
}

static double silverman_bw(const double *arr, uint64_t n, uint64_t kid, double *sort_tmp) {
    memcpy(sort_tmp, arr, n * sizeof(double));
    double sd = sample_se(arr, n);
    heapsort_f64(sort_tmp, n);
    double q25 = quantile_sorted(sort_tmp, n, 0.25);
    double q75 = quantile_sorted(sort_tmp, n, 0.75);
    double iqr_sd = (q75 - q25) / 1.3489795003921634;
    double scale = (iqr_sd > 0.0 && iqr_sd < sd) ? iqr_sd : sd;
    double ck = (kid == 0) ? (1.06 * 2.978) : (kid == 1 ? (1.06 * 2.214) : 1.06);
    return ck * scale * pow((double)n, -0.2);
}

static inline float64x2_t exp_neon_2d(float64x2_t v_z) {
    /* Exact 2-wide FP64 NEON Cody-Waite + degree-13 Horner exp(z) matching dist/gpv_arm64 (<= 1 ULP). */
    const float64x2_t v_neg708 = vdupq_n_f64(-708.0);
    const float64x2_t v_inv_ln2 = vdupq_n_f64(1.44269504088896340736);
    const float64x2_t v_ln2_hi = vreinterpretq_f64_u64(vdupq_n_u64(0x3FE62E42FEE00000ULL));
    const float64x2_t v_ln2_lo = vreinterpretq_f64_u64(vdupq_n_u64(0x3DEA39EF35793C76ULL));
    const float64x2_t v_one = vdupq_n_f64(1.0);
    const int64x2_t v_bias = vdupq_n_s64(1023);

    float64x2_t z_safe = vmaxq_f64(v_z, v_neg708);
    float64x2_t k_f = vrndnq_f64(vmulq_f64(z_safe, v_inv_ln2));
    float64x2_t r = vfmsq_f64(z_safe, k_f, v_ln2_hi);
    r = vfmsq_f64(r, k_f, v_ln2_lo);

    float64x2_t p = vdupq_n_f64(1.0 / 6227020800.0);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 479001600.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 39916800.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 3628800.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 362880.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 40320.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 5040.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 720.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 120.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 24.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 6.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 2.0), p, r);
    p = vfmaq_f64(v_one, p, r);
    p = vfmaq_f64(v_one, p, r);

    int64x2_t k_i = vaddq_s64(vcvtq_s64_f64(k_f), v_bias);
    float64x2_t scale = vreinterpretq_f64_s64(vshlq_n_s64(k_i, 52));
    float64x2_t out = vmulq_f64(p, scale);
    uint64x2_t mask = vcgeq_f64(v_z, v_neg708);
    return vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(out), mask));
}

static inline void axpy_neon_4x(double *dst, const double *src, uint64_t n_pad, double alpha) {
    float64x2_t va = vdupq_n_f64(alpha);
    uint64_t i = 0;
    for (; i + 8 <= n_pad; i += 8) {
        float64x2_t d0 = vld1q_f64(dst + i);
        float64x2_t d1 = vld1q_f64(dst + i + 2);
        float64x2_t d2 = vld1q_f64(dst + i + 4);
        float64x2_t d3 = vld1q_f64(dst + i + 6);
        d0 = vfmaq_f64(d0, vld1q_f64(src + i), va);
        d1 = vfmaq_f64(d1, vld1q_f64(src + i + 2), va);
        d2 = vfmaq_f64(d2, vld1q_f64(src + i + 4), va);
        d3 = vfmaq_f64(d3, vld1q_f64(src + i + 6), va);
        vst1q_f64(dst + i, d0);
        vst1q_f64(dst + i + 2, d1);
        vst1q_f64(dst + i + 4, d2);
        vst1q_f64(dst + i + 6, d3);
    }
    for (; i < n_pad; i += 2) {
        float64x2_t d0 = vld1q_f64(dst + i);
        d0 = vfmaq_f64(d0, vld1q_f64(src + i), va);
        vst1q_f64(dst + i, d0);
    }
}

static void kde_eval_neon(
    const double *eval_pts,
    uint64_t m_eval,
    const double *data,
    uint64_t n_data,
    const double *weights,
    double *out_pdf,
    double *out_cdf,
    uint64_t kid,
    double inv_h,
    double norm_scale,
    double cdf_scale
) {
    const double k_const = (kid == 0) ? (35.0 / 32.0) : (kid == 1 ? 0.75 : (1.0 / sqrt(2.0 * M_PI)));
    const double pdf_scale = norm_scale * k_const;
    const float64x2_t v_invh = vdupq_n_f64(inv_h);
    const float64x2_t v_ps = vdupq_n_f64(pdf_scale);
    const float64x2_t v_cs = vdupq_n_f64(cdf_scale);
    const float64x2_t v_one = vdupq_n_f64(1.0);
    const float64x2_t v_zero = vdupq_n_f64(0.0);

    uint64_t m = 0;
    if (!out_cdf && kid < 2) {
        for (; m + 8 <= m_eval; m += 8) {
            float64x2_t e0 = vld1q_f64(eval_pts + m);
            float64x2_t e1 = vld1q_f64(eval_pts + m + 2);
            float64x2_t e2 = vld1q_f64(eval_pts + m + 4);
            float64x2_t e3 = vld1q_f64(eval_pts + m + 6);
            float64x2_t a0 = v_zero, a1 = v_zero, a2 = v_zero, a3 = v_zero;
            for (uint64_t j = 0; j < n_data; ++j) {
                float64x2_t xj = vdupq_n_f64(data[j]);
                float64x2_t wj = weights ? vmulq_f64(vdupq_n_f64(weights[j]), v_ps) : v_ps;
                float64x2_t u0 = vmulq_f64(vsubq_f64(e0, xj), v_invh);
                float64x2_t u1 = vmulq_f64(vsubq_f64(e1, xj), v_invh);
                float64x2_t u2 = vmulq_f64(vsubq_f64(e2, xj), v_invh);
                float64x2_t u3 = vmulq_f64(vsubq_f64(e3, xj), v_invh);
                float64x2_t t0 = vsubq_f64(v_one, vmulq_f64(u0, u0));
                float64x2_t t1 = vsubq_f64(v_one, vmulq_f64(u1, u1));
                float64x2_t t2 = vsubq_f64(v_one, vmulq_f64(u2, u2));
                float64x2_t t3 = vsubq_f64(v_one, vmulq_f64(u3, u3));
                t0 = vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(t0), vcgeq_f64(t0, v_zero)));
                t1 = vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(t1), vcgeq_f64(t1, v_zero)));
                t2 = vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(t2), vcgeq_f64(t2, v_zero)));
                t3 = vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(t3), vcgeq_f64(t3, v_zero)));
                if (kid == 0) {
                    t0 = vmulq_f64(vmulq_f64(t0, t0), t0);
                    t1 = vmulq_f64(vmulq_f64(t1, t1), t1);
                    t2 = vmulq_f64(vmulq_f64(t2, t2), t2);
                    t3 = vmulq_f64(vmulq_f64(t3, t3), t3);
                }
                a0 = vfmaq_f64(a0, t0, wj);
                a1 = vfmaq_f64(a1, t1, wj);
                a2 = vfmaq_f64(a2, t2, wj);
                a3 = vfmaq_f64(a3, t3, wj);
            }
            vst1q_f64(out_pdf + m, a0);
            vst1q_f64(out_pdf + m + 2, a1);
            vst1q_f64(out_pdf + m + 4, a2);
            vst1q_f64(out_pdf + m + 6, a3);
        }
    }

    if (!out_cdf && kid == 2) {
        const float64x2_t v_nhalf = vdupq_n_f64(-0.5);
        for (; m + 2 <= m_eval; m += 2) {
            float64x2_t e0 = vld1q_f64(eval_pts + m);
            float64x2_t acc_p = v_zero;
            for (uint64_t j = 0; j < n_data; ++j) {
                float64x2_t xj = vdupq_n_f64(data[j]);
                float64x2_t wp = weights ? vmulq_f64(vdupq_n_f64(weights[j]), v_ps) : v_ps;
                float64x2_t u = vmulq_f64(vsubq_f64(e0, xj), v_invh);
                float64x2_t kv = exp_neon_2d(vmulq_f64(v_nhalf, vmulq_f64(u, u)));
                acc_p = vfmaq_f64(acc_p, kv, wp);
            }
            vst1q_f64(out_pdf + m, acc_p);
        }
    }

    for (; m + 2 <= m_eval; m += 2) {
        float64x2_t e0 = vld1q_f64(eval_pts + m);
        float64x2_t acc_p = v_zero;
        float64x2_t acc_c = v_zero;
        for (uint64_t j = 0; j < n_data; ++j) {
            float64x2_t xj = vdupq_n_f64(data[j]);
            float64x2_t wj = weights ? vdupq_n_f64(weights[j]) : v_one;
            float64x2_t wp = vmulq_f64(wj, v_ps);
            if (out_cdf) {
                uint64x2_t mask = vcgeq_f64(e0, xj);
                float64x2_t wc = vmulq_f64(wj, v_cs);
                acc_c = vaddq_f64(acc_c, vreinterpretq_f64_u64(vandq_u64(mask, vreinterpretq_u64_f64(wc))));
            }
            float64x2_t u = vmulq_f64(vsubq_f64(e0, xj), v_invh);
            float64x2_t u2 = vmulq_f64(u, u);
            float64x2_t kv;
            if (kid < 2) {
                float64x2_t t = vsubq_f64(v_one, u2);
                t = vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(t), vcgeq_f64(t, v_zero)));
                kv = (kid == 0) ? vmulq_f64(vmulq_f64(t, t), t) : t;
            } else {
                kv = exp_neon_2d(vmulq_f64(vdupq_n_f64(-0.5), u2));
            }
            acc_p = vfmaq_f64(acc_p, kv, wp);
        }
        vst1q_f64(out_pdf + m, acc_p);
        if (out_cdf) vst1q_f64(out_cdf + m, acc_c);
    }

    for (; m < m_eval; ++m) {
        double e = eval_pts[m];
        double acc_p = 0.0, acc_c = 0.0;
        for (uint64_t j = 0; j < n_data; ++j) {
            double x = data[j];
            double w = weights ? weights[j] : 1.0;
            if (out_cdf && x <= e) acc_c += w * cdf_scale;
            double u = (e - x) * inv_h;
            double u2 = u * u;
            double kv = 0.0;
            if (kid == 0) { double t = 1.0 - u2; if (t > 0.0) kv = t * t * t; }
            else if (kid == 1) { double t = 1.0 - u2; if (t > 0.0) kv = t; }
            else { double z = -0.5 * u2; kv = (z >= -708.0) ? exp(z) : 0.0; }
            acc_p += kv * (w * pdf_scale);
        }
        out_pdf[m] = acc_p;
        if (out_cdf) out_cdf[m] = acc_c;
    }
}

int main(int argc, char **argv) {
    if (argc < 3) return 1;
    FILE *fin = fopen(argv[1], "rb");
    if (!fin) return 2;
    if (fseek(fin, 0, SEEK_END) != 0) { fclose(fin); return 2; }
    long fsz = ftell(fin);
    if (fsz < IN_HDR_BYTES) { fclose(fin); return 2; }
    rewind(fin);
    uint8_t *raw_in = (uint8_t *)malloc((size_t)fsz);
    if (!raw_in) { fclose(fin); return 6; }
    if (fread(raw_in, 1, (size_t)fsz, fin) != (size_t)fsz) { free(raw_in); fclose(fin); return 2; }
    fclose(fin);

    uint64_t u_hdr[8];
    double d_hdr[7];
    uint64_t flags = 0;
    memcpy(u_hdr, raw_in, 64);
    memcpy(d_hdr, raw_in + 64, 56);
    memcpy(&flags, raw_in + 120, 8);

    uint64_t magic = u_hdr[0], ver = u_hdr[1], L = u_hdr[2], I = u_hdr[3];
    uint64_t M = u_hdr[4], B = u_hdr[5], kid = u_hdr[6], seed = u_hdr[7];
    double rho = d_hdr[0], h_G_ovr = d_hdr[1], h_f_ovr = d_hdr[2];
    double b_grid_lo = d_hdr[3], b_grid_hi = d_hdr[4];
    double v_grid_lo = d_hdr[5], v_grid_hi = d_hdr[6];

    if (magic != GPV_MAGIC || ver != GPV_VERSION || flags != 0) { free(raw_in); return 3; }
    if (L < 2 || L > 1000000 || I < 2 || I > 100 || M < 4 || M > 4096 || kid > 2) { free(raw_in); return 3; }
    if (B != 0 && (B < 2 || B > 100000)) { free(raw_in); return 3; }
    uint64_t N = L * I;
    if ((uint64_t)fsz < (uint64_t)IN_HDR_BYTES + N * sizeof(double)) { free(raw_in); return 3; }
    for (int k = 0; k < 7; ++k) {
        if (!isfinite(d_hdr[k])) { free(raw_in); return 3; }
    }
    if (rho < 0.0 || h_G_ovr < 0.0 || h_f_ovr < 0.0 || b_grid_lo < 0.0 || b_grid_hi < 0.0 || v_grid_lo < 0.0 || v_grid_hi < 0.0) { free(raw_in); return 3; }
    if (b_grid_hi > 0.0 && b_grid_hi <= b_grid_lo) { free(raw_in); return 3; }
    if (v_grid_hi > 0.0 && v_grid_hi <= v_grid_lo) { free(raw_in); return 3; }

    const double *bids = (const double *)(raw_in + IN_HDR_BYTES);
    for (uint64_t j = 0; j < N; ++j) {
        if (!isfinite(bids[j]) || bids[j] < 0.0) { free(raw_in); return 3; }
    }
    if (N > 10000ULL) { free(raw_in); return 6; }
    if (B >= 2 && (L * N > 100000000ULL || M * B > 100000000ULL)) { free(raw_in); return 6; }

    /* Allocations OUTSIDE compute timer */
    uint64_t M_pad = (M + 1) & ~1ULL;
    uint64_t N_pad = (N + 1) & ~1ULL;
    size_t out_bytes = OUT_HDR_BYTES + (size_t)(4 * N + 19 * M) * sizeof(double);
    uint8_t *out_buf = (uint8_t *)calloc(1, out_bytes);
    uint64_t sort_cap = (N_pad > B ? N_pad : B) + 2;
    double *sort_tmp = (double *)malloc(sort_cap * sizeof(double));
    uint64_t *trim_auc = (uint64_t *)malloc(N_pad * sizeof(uint64_t));
    double *trim_b = (double *)malloc(N_pad * sizeof(double));
    double *trim_v = (double *)malloc(N_pad * sizeof(double));
    double *v_act = (double *)malloc(N_pad * sizeof(double));
    double *w_act = (double *)malloc(N_pad * sizeof(double));
    double *integ = (double *)malloc(M_pad * sizeof(double));

    double *A_G_grid = NULL, *A_g_grid = NULL, *A_G_trim = NULL, *A_g_trim = NULL;
    uint64_t *w_auc = NULL;
    double *G_r_grid = NULL, *g_r_grid = NULL, *G_r_trim = NULL, *g_r_trim = NULL, *f_r_grid = NULL;
    double *v_boot = NULL, *f_boot = NULL, *shade_boot = NULL, *markup_boot = NULL;
    double *sup_t_v = NULL, *sup_t_f = NULL;

    if (!out_buf || !sort_tmp || !trim_auc || !trim_b || !trim_v || !v_act || !w_act || !integ) return 6;
    if (B >= 2) {
        A_G_grid = (double *)calloc((size_t)(L * M_pad), sizeof(double));
        A_g_grid = (double *)calloc((size_t)(L * M_pad), sizeof(double));
        A_G_trim = (double *)calloc((size_t)(L * N_pad), sizeof(double));
        A_g_trim = (double *)calloc((size_t)(L * N_pad), sizeof(double));
        w_auc = (uint64_t *)malloc((size_t)L * sizeof(uint64_t));
        G_r_grid = (double *)malloc((size_t)M_pad * sizeof(double));
        g_r_grid = (double *)malloc((size_t)M_pad * sizeof(double));
        G_r_trim = (double *)malloc((size_t)N_pad * sizeof(double));
        g_r_trim = (double *)malloc((size_t)N_pad * sizeof(double));
        f_r_grid = (double *)malloc((size_t)M_pad * sizeof(double));
        v_boot = (double *)malloc((size_t)(M * B) * sizeof(double));
        f_boot = (double *)malloc((size_t)(M * B) * sizeof(double));
        shade_boot = (double *)malloc((size_t)B * sizeof(double));
        markup_boot = (double *)malloc((size_t)B * sizeof(double));
        sup_t_v = (double *)malloc((size_t)((B + 1) & ~1ULL) * sizeof(double));
        sup_t_f = (double *)malloc((size_t)((B + 1) & ~1ULL) * sizeof(double));
        if (!A_G_grid || !A_g_grid || !A_G_trim || !A_g_trim || !w_auc || !G_r_grid || !g_r_grid ||
            !G_r_trim || !g_r_trim || !f_r_grid || !v_boot || !f_boot || !shade_boot || !markup_boot ||
            !sup_t_v || !sup_t_f) return 6;
    }

    double *p = (double *)(out_buf + OUT_HDR_BYTES);
    double *G_bid = p; p += N;
    double *g_bid = p; p += N;
    double *v_bid = p; p += N;
    double *trim_flag = p; p += N;
    double *b_grid = p; p += M;
    double *G_grid = p; p += M;
    double *g_grid = p; p += M;
    double *v_grid_b = p; p += M;
    double *shade_grid = p; p += M;
    double *v_pt_lo = p; p += M;
    double *v_pt_hi = p; p += M;
    double *v_unif_lo = p; p += M;
    double *v_unif_hi = p; p += M;
    double *v_se = p; p += M;
    double *val_grid = p; p += M;
    double *f_grid = p; p += M;
    double *F_grid = p; p += M;
    double *rev_grid = p; p += M;
    double *f_pt_lo = p; p += M;
    double *f_pt_hi = p; p += M;
    double *f_unif_lo = p; p += M;
    double *f_unif_hi = p; p += M;
    double *f_se = p; p += M;

    /* ---------------- START COMPUTE-ONLY TIMER ---------------- */
    uint64_t t0 = read_cntvct();

    const double inv_Im1 = 1.0 / (double)(I - 1);
    double h_G = silverman_bw(bids, N, kid, sort_tmp);
    if (h_G_ovr > 0.0) h_G = h_G_ovr;
    if (!isfinite(h_G) || h_G <= 1e-15) return 7;
    double inv_h_G = 1.0 / h_G;
    double b_min = sort_tmp[0];
    double b_max = sort_tmp[N - 1];
    if (b_max <= b_min) return 7;
    double trim_lo = b_min + rho * h_G;
    double trim_hi = b_max - rho * h_G;
    if (trim_hi <= trim_lo) return 7;

    kde_eval_neon(bids, N, bids, N, NULL, g_bid, G_bid, kid, inv_h_G, inv_h_G / (double)N, 1.0 / (double)N);

    uint64_t N_trim = 0;
    double sum_b = 0.0, sum_v = 0.0, sum_sh = 0.0, sum_mk = 0.0;
    for (uint64_t j = 0; j < N; ++j) {
        double bj = bids[j];
        if (bj >= trim_lo && bj <= trim_hi) {
            if (g_bid[j] <= 1e-15) return 7;
            double diff = G_bid[j] * inv_Im1 / g_bid[j];
            double vj = bj + diff;
            if (!isfinite(vj)) return 7;
            v_bid[j] = vj;
            trim_flag[j] = 1.0;
            trim_auc[N_trim] = j / I;
            trim_b[N_trim] = bj;
            trim_v[N_trim] = vj;
            sum_b += bj;
            sum_v += vj;
            if (vj > 1e-15) sum_sh += diff / vj;
            if (bj > 1e-15) sum_mk += diff / bj;
            N_trim++;
        } else {
            v_bid[j] = 0.0;
            trim_flag[j] = 0.0;
        }
    }
    if (N_trim < 4) return 7;
    uint64_t N_trim_pad = (N_trim + 1) & ~1ULL;
    double mean_bid_trim = sum_b / (double)N_trim;
    double mean_v_trim = sum_v / (double)N_trim;
    double mean_shading = sum_sh / (double)N_trim;
    double mean_markup = sum_mk / (double)N_trim;

    if (b_grid_hi <= 0.0) {
        memcpy(sort_tmp, trim_b, N_trim * sizeof(double));
        heapsort_f64(sort_tmp, N_trim);
        b_grid_lo = quantile_sorted(sort_tmp, N_trim, 0.05);
        b_grid_hi = quantile_sorted(sort_tmp, N_trim, 0.95);
    }
    if (b_grid_hi <= b_grid_lo) return 7;
    double db = (b_grid_hi - b_grid_lo) / (double)(M - 1);
    if (!isfinite(db)) return 7;
    for (uint64_t m = 0; m < M; ++m) b_grid[m] = b_grid_lo + (double)m * db;

    kde_eval_neon(b_grid, M, bids, N, NULL, g_grid, G_grid, kid, inv_h_G, inv_h_G / (double)N, 1.0 / (double)N);
    for (uint64_t m = 0; m < M; ++m) {
        if (g_grid[m] <= 1e-15) return 7;
        double diff = G_grid[m] * inv_Im1 / g_grid[m];
        v_grid_b[m] = b_grid[m] + diff;
        if (!isfinite(v_grid_b[m])) return 7;
        shade_grid[m] = (v_grid_b[m] > 1e-15) ? (diff / v_grid_b[m]) : 0.0;
    }

    double h_f = silverman_bw(trim_v, N_trim, kid, sort_tmp);
    if (h_f_ovr > 0.0) h_f = h_f_ovr;
    if (!isfinite(h_f) || h_f <= 1e-15) return 7;
    double inv_h_f = 1.0 / h_f;
    if (v_grid_hi <= 0.0) {
        v_grid_lo = 0.0;
        v_grid_hi = quantile_sorted(sort_tmp, N_trim, 0.92);
    }
    if (v_grid_hi <= v_grid_lo) return 7;
    double dv = (v_grid_hi - v_grid_lo) / (double)(M - 1);
    if (!isfinite(dv)) return 7;
    for (uint64_t m = 0; m < M; ++m) val_grid[m] = v_grid_lo + (double)m * dv;

    kde_eval_neon(val_grid, M, trim_v, N_trim, NULL, f_grid, NULL, kid, inv_h_f, inv_h_f / (double)N_trim, 0.0);

    F_grid[0] = 0.0;
    for (uint64_t m = 1; m < M; ++m) F_grid[m] = F_grid[m - 1] + 0.5 * dv * (f_grid[m - 1] + f_grid[m]);
    double f_mass = F_grid[M - 1];
    if (!isfinite(f_mass) || f_mass <= 1e-15) return 7;
    double inv_mass = 1.0 / f_mass;
    for (uint64_t m = 0; m < M; ++m) {
        F_grid[m] *= inv_mass;
        if (!isfinite(F_grid[m])) return 7;
    }

    for (uint64_t m = 0; m < M; ++m) {
        double f_norm = f_grid[m] * inv_mass;
        double Fpow = 1.0;
        for (uint64_t k = 0; k < I - 2; ++k) Fpow *= F_grid[m];
        integ[m] = (double)(I * (I - 1)) * val_grid[m] * Fpow * (1.0 - F_grid[m]) * f_norm;
        if (!isfinite(integ[m])) return 7;
    }
    double tail = 0.0, best_rev = 0.0;
    uint64_t best_m = M - 1;
    for (uint64_t idx = 0; idx < M; ++idx) {
        uint64_t m = M - 1 - idx;
        double Fpow = 1.0;
        for (uint64_t k = 0; k < I - 1; ++k) Fpow *= F_grid[m];
        double R = (double)I * val_grid[m] * Fpow * (1.0 - F_grid[m]) + tail;
        if (!isfinite(R)) return 7;
        rev_grid[m] = R;
        if (R >= best_rev) { best_rev = R; best_m = m; }
        if (m > 0) tail += 0.5 * dv * (integ[m - 1] + integ[m]);
    }
    double rev_no_res = rev_grid[0], opt_res = val_grid[best_m], rev_opt = best_rev;

    double shade_lo = mean_shading, shade_hi = mean_shading;
    double markup_lo = mean_markup, markup_hi = mean_markup;
    double sup_crit_v = 0.0, sup_crit_f = 0.0;

    if (B == 0) {
        for (uint64_t m = 0; m < M; ++m) {
            v_pt_lo[m] = v_pt_hi[m] = v_unif_lo[m] = v_unif_hi[m] = v_grid_b[m];
            f_pt_lo[m] = f_pt_hi[m] = f_unif_lo[m] = f_unif_hi[m] = f_grid[m];
            v_se[m] = 0.0;
            f_se[m] = 0.0;
        }
    } else {
        for (uint64_t l = 0; l < L; ++l) {
            const double *ab = bids + l * I;
            kde_eval_neon(b_grid, M, ab, I, NULL, A_g_grid + l * M_pad, A_G_grid + l * M_pad,
                          kid, inv_h_G, inv_h_G / (double)N, 1.0 / (double)N);
            kde_eval_neon(trim_b, N_trim, ab, I, NULL, A_g_trim + l * N_trim_pad, A_G_trim + l * N_trim_pad,
                          kid, inv_h_G, inv_h_G / (double)N, 1.0 / (double)N);
        }

        uint64_t rng = seed;
        for (uint64_t r = 0; r < B; ++r) {
            memset(w_auc, 0, L * sizeof(uint64_t));
            for (uint64_t k = 0; k < L; ++k) {
                rng += 0x9E3779B97F4A7C15ULL;
                uint64_t z = rng;
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
                z = z ^ (z >> 31);
                w_auc[z % L]++;
            }
            memset(G_r_grid, 0, M_pad * sizeof(double));
            memset(g_r_grid, 0, M_pad * sizeof(double));
            memset(G_r_trim, 0, N_trim_pad * sizeof(double));
            memset(g_r_trim, 0, N_trim_pad * sizeof(double));
            for (uint64_t l = 0; l < L; ++l) {
                if (!w_auc[l]) continue;
                double wl = (double)w_auc[l];
                axpy_neon_4x(G_r_grid, A_G_grid + l * M_pad, M_pad, wl);
                axpy_neon_4x(g_r_grid, A_g_grid + l * M_pad, M_pad, wl);
                axpy_neon_4x(G_r_trim, A_G_trim + l * N_trim_pad, N_trim_pad, wl);
                axpy_neon_4x(g_r_trim, A_g_trim + l * N_trim_pad, N_trim_pad, wl);
            }
            for (uint64_t m = 0; m < M; ++m) {
                v_boot[m * B + r] = (g_r_grid[m] > 1e-15)
                    ? (b_grid[m] + G_r_grid[m] * inv_Im1 / g_r_grid[m])
                    : v_grid_b[m];
            }
            uint64_t n_act = 0;
            double W_T = 0.0, s_sh = 0.0, s_mk = 0.0;
            for (uint64_t j = 0; j < N_trim; ++j) {
                uint64_t w = w_auc[trim_auc[j]];
                if (!w || g_r_trim[j] <= 1e-15) continue;
                double dw = (double)w;
                double diff = G_r_trim[j] * inv_Im1 / g_r_trim[j];
                double vj = trim_b[j] + diff;
                v_act[n_act] = vj;
                w_act[n_act] = dw;
                n_act++;
                W_T += dw;
                if (vj > 1e-15) s_sh += dw * (diff / vj);
                if (trim_b[j] > 1e-15) s_mk += dw * (diff / trim_b[j]);
            }
            if (n_act > 0) {
                shade_boot[r] = s_sh / W_T;
                markup_boot[r] = s_mk / W_T;
                kde_eval_neon(val_grid, M, v_act, n_act, w_act, f_r_grid, NULL, kid, inv_h_f, inv_h_f / W_T, 0.0);
                for (uint64_t m = 0; m < M; ++m) f_boot[m * B + r] = f_r_grid[m];
            } else {
                shade_boot[r] = mean_shading;
                markup_boot[r] = mean_markup;
                for (uint64_t m = 0; m < M; ++m) f_boot[m * B + r] = f_grid[m];
            }
        }

        memset(sup_t_v, 0, B * sizeof(double));
        memset(sup_t_f, 0, B * sizeof(double));
        for (uint64_t m = 0; m < M; ++m) {
            double *vb = v_boot + m * B;
            v_se[m] = sample_se(vb, B);
            if (v_se[m] > 1e-12) {
                float64x2_t v_inv = vdupq_n_f64(1.0 / v_se[m]);
                float64x2_t v_hat = vdupq_n_f64(v_grid_b[m]);
                uint64_t r = 0;
                for (; r + 2 <= B; r += 2) {
                    float64x2_t t = vmulq_f64(vabsq_f64(vsubq_f64(vld1q_f64(vb + r), v_hat)), v_inv);
                    vst1q_f64(sup_t_v + r, vmaxq_f64(vld1q_f64(sup_t_v + r), t));
                }
                for (; r < B; ++r) {
                    double t = fabs(vb[r] - v_grid_b[m]) / v_se[m];
                    if (t > sup_t_v[r]) sup_t_v[r] = t;
                }
            }
            double *fb = f_boot + m * B;
            f_se[m] = sample_se(fb, B);
            if (f_se[m] > 1e-12) {
                float64x2_t v_inv = vdupq_n_f64(1.0 / f_se[m]);
                float64x2_t v_hat = vdupq_n_f64(f_grid[m]);
                uint64_t r = 0;
                for (; r + 2 <= B; r += 2) {
                    float64x2_t t = vmulq_f64(vabsq_f64(vsubq_f64(vld1q_f64(fb + r), v_hat)), v_inv);
                    vst1q_f64(sup_t_f + r, vmaxq_f64(vld1q_f64(sup_t_f + r), t));
                }
                for (; r < B; ++r) {
                    double t = fabs(fb[r] - f_grid[m]) / f_se[m];
                    if (t > sup_t_f[r]) sup_t_f[r] = t;
                }
            }
        }
        heapsort_f64(sup_t_v, B);
        sup_crit_v = quantile_sorted(sup_t_v, B, 0.95);
        heapsort_f64(sup_t_f, B);
        sup_crit_f = quantile_sorted(sup_t_f, B, 0.95);
        heapsort_f64(shade_boot, B);
        shade_lo = quantile_sorted(shade_boot, B, 0.025);
        shade_hi = quantile_sorted(shade_boot, B, 0.975);
        heapsort_f64(markup_boot, B);
        markup_lo = quantile_sorted(markup_boot, B, 0.025);
        markup_hi = quantile_sorted(markup_boot, B, 0.975);

        for (uint64_t m = 0; m < M; ++m) {
            v_unif_lo[m] = v_grid_b[m] - sup_crit_v * v_se[m];
            v_unif_hi[m] = v_grid_b[m] + sup_crit_v * v_se[m];
            double flo = f_grid[m] - sup_crit_f * f_se[m];
            f_unif_lo[m] = (flo > 0.0) ? flo : 0.0;
            f_unif_hi[m] = f_grid[m] + sup_crit_f * f_se[m];
            double *vb = v_boot + m * B;
            heapsort_f64(vb, B);
            v_pt_lo[m] = quantile_sorted(vb, B, 0.025);
            v_pt_hi[m] = quantile_sorted(vb, B, 0.975);
            double *fb = f_boot + m * B;
            heapsort_f64(fb, B);
            f_pt_lo[m] = quantile_sorted(fb, B, 0.025);
            f_pt_hi[m] = quantile_sorted(fb, B, 0.975);
        }
    }

    uint64_t t1 = read_cntvct();
    /* ---------------- STOP COMPUTE-ONLY TIMER ---------------- */

    uint64_t out_u[12] = {
        GPV_MAGIC, GPV_VERSION, L, I, N, N_trim, M, B, kid, t1 - t0, read_cntfrq(), 0ULL
    };
    double out_d[20] = {
        b_min, b_max, h_G, h_f, trim_lo, trim_hi, mean_bid_trim, mean_v_trim,
        mean_shading, mean_markup, shade_lo, shade_hi, markup_lo, markup_hi,
        rev_no_res, opt_res, rev_opt, sup_crit_v, sup_crit_f, f_mass
    };
    memcpy(out_buf, out_u, sizeof(out_u));
    memcpy(out_buf + 96, out_d, sizeof(out_d));

    FILE *fout = fopen(argv[2], "wb");
    if (!fout) return 4;
    if (fwrite(out_buf, 1, out_bytes, fout) != out_bytes) { fclose(fout); return 5; }
    fclose(fout);

    printf("gpv_c_simd ok n_trim=%llu mean_shade=%.9f opt_reserve=%.9f ticks=%llu\n",
           (unsigned long long)N_trim, mean_shading, opt_res, (unsigned long long)(t1 - t0));

    free(raw_in);
    free(out_buf);
    free(sort_tmp);
    free(trim_auc);
    free(trim_b);
    free(trim_v);
    free(v_act);
    free(w_act);
    free(integ);
    free(A_G_grid);
    free(A_g_grid);
    free(A_G_trim);
    free(A_g_trim);
    free(w_auc);
    free(G_r_grid);
    free(g_r_grid);
    free(G_r_trim);
    free(g_r_trim);
    free(f_r_grid);
    free(v_boot);
    free(f_boot);
    free(shade_boot);
    free(markup_boot);
    free(sup_t_v);
    free(sup_t_f);
    return 0;
}
