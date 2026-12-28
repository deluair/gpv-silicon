#!/usr/bin/env python3
"""Emit standalone raw ARM64+NEON macOS Mach-O executable `dist/gpv_arm64`.

Implements Guerre, Perrigne & Vuong (2000, Econometrica) two-stage nonparametric
first-price sealed-bid auction identification + Myerson (1981) optimal reserve
price counterfactual + high-throughput auction-clustered bootstrap (pointwise &
uniform sup-t 95% confidence bands) in raw AArch64 + 128-bit FP64 NEON SIMD
machine code with ZERO compiler, ZERO assembler, ZERO linker, ZERO libc/libm calls.
"""

from __future__ import annotations

import json
import math
import pathlib
import struct
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from silicon.arm64 import FP, LR, SP, Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.runtime_helpers import (
    emit_exit,
    emit_mmap_anon,
    emit_open_lseek_mmap_ro_subroutine,
    emit_print_f64_subroutine,
    emit_print_u64_subroutine,
    emit_write_file_subroutine,
    emit_write_literal,
)

# Binary magic: "GPV1\0\0\0\0" little-endian
GPV_MAGIC = int.from_bytes(b"GPV1\x00\x00\x00\x00", "little")
GPV_VERSION = 1
IN_HDR_BYTES = 128
OUT_HDR_BYTES = 256

# Stack state offsets (x19 points to 800-byte aligned frame on stack; STATE_SIZE = 0x320)
S_IN_PTR = 0x00
S_IN_SIZE = 0x08
S_OUT_PATH = 0x10
S_BIDS_PTR = 0x18
S_L = 0x20
S_I = 0x28
S_N = 0x30
S_M = 0x38
S_B = 0x40
S_KERNEL = 0x48
S_SEED = 0x50
S_M_PAD = 0x58
S_N_PAD = 0x60
S_N_TRIM = 0x68
S_N_TRIM_PAD = 0x70
S_T0 = 0x78
S_T1 = 0x80
S_WS_PTR = 0x88
S_OUT_PTR = 0x90
S_OUT_BYTES = 0x98
S_SORT_TMP = 0xA0
S_TRIM_IDX = 0xA8
S_TRIM_AUC = 0xB0
S_TRIM_B = 0xB8
S_TRIM_V = 0xC0
S_AG_GRID = 0xC8
S_Ag_GRID = 0xD0
S_AG_TRIM = 0xD8
S_Ag_TRIM = 0xE0
S_W_AUC = 0xE8
S_GR_GRID = 0xF0
S_gr_GRID = 0xF8
S_GR_TRIM = 0x100
S_gr_TRIM = 0x108
S_V_ACT = 0x110
S_W_ACT = 0x118
S_V_BOOT = 0x120
S_F_BOOT = 0x128
S_SHADE_BOOT = 0x130
S_MARKUP_BOOT = 0x138
S_SUP_T_V = 0x140
S_SUP_T_F = 0x148
S_FR_GRID = 0x150
S_RHO = 0x158
S_HG_OVR = 0x160
S_HF_OVR = 0x168
S_BGLO = 0x170
S_BGHI = 0x178
S_VGLO = 0x180
S_VGHI = 0x188
S_B_MIN = 0x190
S_B_MAX = 0x198
S_H_G = 0x1A0
S_H_F = 0x1A8
S_INV_HG = 0x1B0
S_INV_HF = 0x1B8
S_INV_IM1 = 0x1C0
S_TRIM_LO = 0x1C8
S_TRIM_HI = 0x1D0
S_MEAN_BID_T = 0x1D8
S_MEAN_V_T = 0x1E0
S_MEAN_SHADE = 0x1E8
S_MEAN_MARKUP = 0x1F0
S_REV_NO_RES = 0x1F8
S_OPT_RES = 0x200
S_REV_OPT = 0x208
S_SUP_CRIT_V = 0x210
S_SUP_CRIT_F = 0x218
S_F_MASS = 0x220
S_SHADE_LO = 0x228
S_SHADE_HI = 0x230
S_MARKUP_LO = 0x238
S_MARKUP_HI = 0x240
S_P_G_BID = 0x248
S_P_g_BID = 0x250
S_P_V_BID = 0x258
S_P_TFLAG = 0x260
S_P_B_GRID = 0x268
S_P_G_GRID = 0x270
S_P_g_GRID = 0x278
S_P_V_GRID_B = 0x280
S_P_SHADE_GRID = 0x288
S_P_V_PT_LO = 0x290
S_P_V_PT_HI = 0x298
S_P_V_UNIF_LO = 0x2A0
S_P_V_UNIF_HI = 0x2A8
S_P_V_SE = 0x2B0
S_P_VAL_GRID = 0x2B8
S_P_F_GRID = 0x2C0
S_P_CDF_GRID = 0x2C8
S_P_REV_GRID = 0x2D0
S_P_F_PT_LO = 0x2D8
S_P_F_PT_HI = 0x2E0
S_P_F_UNIF_LO = 0x2E8
S_P_F_UNIF_HI = 0x2F0
S_P_F_SE = 0x2F8
S_WORK_EVAL_PAD = 0x300  # temporary padded eval/out buffer of size M_pad * 8
STATE_SIZE = 0x320  # 800 bytes (16-byte aligned)


def _add_constants(asm: Arm64Asm) -> None:
    asm.add_f64_const("c_zero", 0.0)
    asm.add_f64_const("c_one", 1.0)
    asm.add_f64_const("c_half", 0.5)
    asm.add_f64_const("c_neg_half", -0.5)
    asm.add_f64_const("c_eps", 1e-15)
    asm.add_f64_const("c_se_eps", 1e-12)
    asm.add_f64_const("c_02", 0.2)
    asm.add_f64_const("c_40", 4.0)
    asm.add_f64_const("c_iqr_div", 1.3489795003921634)
    asm.add_f64_const("c_ck_tri", 1.06 * 2.978)
    asm.add_f64_const("c_ck_epa", 1.06 * 2.214)
    asm.add_f64_const("c_ck_gau", 1.06)
    asm.add_f64_const("c_k_tri", 35.0 / 32.0)
    asm.add_f64_const("c_k_epa", 0.75)
    asm.add_f64_const("c_k_gau", 1.0 / math.sqrt(2.0 * math.pi))
    asm.add_f64_const("c_q025", 0.025)
    asm.add_f64_const("c_q05", 0.05)
    asm.add_f64_const("c_q25", 0.25)
    asm.add_f64_const("c_q75", 0.75)
    asm.add_f64_const("c_q92", 0.92)
    asm.add_f64_const("c_q95", 0.95)
    asm.add_f64_const("c_q975", 0.975)

    # 128-bit NEON constants for kernels & Cody-Waite exp(z)
    asm.add_f64x2_const("v_one", 1.0)
    asm.add_f64x2_const("v_zero", 0.0)
    asm.add_f64x2_const("v_neg_half", -0.5)
    asm.add_f64x2_const("v_neg708", -708.0)
    asm.add_f64x2_const("v_inv_ln2", 1.44269504088896340736)
    ln2_hi = struct.unpack("<d", struct.pack("<Q", 0x3FE62E42FEE00000))[0]
    ln2_lo = struct.unpack("<d", struct.pack("<Q", 0x3DEA39EF35793C76))[0]
    asm.add_f64x2_const("v_ln2_hi", ln2_hi)
    asm.add_f64x2_const("v_ln2_lo", ln2_lo)
    asm.add_rodata("v_bias1023", struct.pack("<QQ", 1023, 1023), align=16)
    for deg in range(13, 0, -1):
        asm.add_f64x2_const(f"v_exp_c{deg}", 1.0 / math.factorial(deg))


def _emit_check_finite_d(
    asm: Arm64Asm,
    dreg: int,
    fail_lbl: str,
    scratch: tuple[int, int, int] = (10, 11, 12),
) -> None:
    """Branch to fail_lbl if dreg is NaN or +/-Inf. Clobbers scratch registers."""
    r0, r1, r2 = scratch
    asm.fmov_x_d(r0, dreg)
    asm.ubfx(r1, r0, 52, 11)
    asm.movz(r2, 0x7FF)
    asm.cmp(r1, r2)
    asm.b_cond("eq", fail_lbl)


def _emit_heapsort_subroutine(asm: Arm64Asm) -> None:
    """In-place iterative O(n log n) heapsort of FP64 array: x0=ptr, x1=n.

    Uses branchless csel/fcsel for the two 50/50 child comparisons per sift-down step
    and keeps a[cur] in d3 across the swap (zero redundant reloads). Exact same binary
    max-heap algorithm and swap sequence as gpv_c_simd.c.
    Preserves x19-x28, FP, LR. Clobbers x0-x15, d0-d3.
    """
    asm.label("_heapsort_f64")
    asm.cmp_imm(1, 2)
    asm.b_cond("lo", "_hs_ret")

    # Build max-heap: start = (n >> 1) - 1 down to 0
    asm.lsr_imm(2, 1, 1)  # x2 = n // 2
    asm.label("_hs_build_loop")
    asm.cbz(2, "_hs_extract_init")
    asm.sub_imm(2, 2, 1)  # x2 = root
    asm.mov(3, 2)  # x3 = cur
    asm.ldr_d_reg_lsl3(3, 0, 3)  # d3 = a[cur]
    asm.label("_hs_b_sift")
    asm.lsl_imm(4, 3, 1)
    asm.add_imm(4, 4, 1)  # x4 = left = 2*cur + 1
    asm.cmp(4, 1)
    asm.b_cond("hs", "_hs_build_loop")
    asm.ldr_d_reg_lsl3(1, 0, 4)  # d1 = a[left]
    asm.fcmp_d(1, 3)
    asm.csel(5, 4, 3, "gt")  # x5 = best = (a[left] > a[cur]) ? left : cur
    asm.fcsel_d(0, 1, 3, "gt")  # d0 = a[best]
    asm.add_imm(6, 4, 1)  # x6 = right = left + 1
    asm.cmp(6, 1)
    asm.b_cond("hs", "_hs_b_swap_chk")
    asm.ldr_d_reg_lsl3(2, 0, 6)  # d2 = a[right]
    asm.fcmp_d(2, 0)
    asm.csel(5, 6, 5, "gt")  # best = (a[right] > a[best]) ? right : best
    asm.fcsel_d(0, 2, 0, "gt")  # d0 = a[best]
    asm.label("_hs_b_swap_chk")
    asm.cmp(5, 3)
    asm.b_cond("eq", "_hs_build_loop")
    asm.str_d_reg_lsl3(0, 0, 3)  # a[cur] = a[best]
    asm.str_d_reg_lsl3(3, 0, 5)  # a[best] = old a[cur]
    asm.mov(3, 5)
    asm.b("_hs_b_sift")

    # Extraction phase: end = n - 1 down to 1
    asm.label("_hs_extract_init")
    asm.sub_imm(7, 1, 1)  # x7 = end
    asm.label("_hs_ext_loop")
    asm.cbz(7, "_hs_ret")
    # Swap a[0] and a[end], keeping sifted value a[end] in d3
    asm.ldr_d(0, 0, 0)
    asm.ldr_d_reg_lsl3(3, 0, 7)
    asm.str_d(3, 0, 0)
    asm.str_d_reg_lsl3(0, 0, 7)
    # Sift down 0 in heap of size x7
    asm.movz(3, 0)  # cur = 0
    asm.label("_hs_e_sift")
    asm.lsl_imm(4, 3, 1)
    asm.add_imm(4, 4, 1)  # left = 2*cur + 1
    asm.cmp(4, 7)
    asm.b_cond("hs", "_hs_ext_next")
    asm.ldr_d_reg_lsl3(1, 0, 4)  # d1 = a[left]
    asm.fcmp_d(1, 3)
    asm.csel(5, 4, 3, "gt")
    asm.fcsel_d(0, 1, 3, "gt")
    asm.add_imm(6, 4, 1)
    asm.cmp(6, 7)
    asm.b_cond("hs", "_hs_e_swap_chk")
    asm.ldr_d_reg_lsl3(2, 0, 6)  # d2 = a[right]
    asm.fcmp_d(2, 0)
    asm.csel(5, 6, 5, "gt")
    asm.fcsel_d(0, 2, 0, "gt")
    asm.label("_hs_e_swap_chk")
    asm.cmp(5, 3)
    asm.b_cond("eq", "_hs_ext_next")
    asm.str_d_reg_lsl3(0, 0, 3)
    asm.str_d_reg_lsl3(3, 0, 5)
    asm.mov(3, 5)
    asm.b("_hs_e_sift")

    asm.label("_hs_ext_next")
    asm.sub_imm(7, 7, 1)
    asm.b("_hs_ext_loop")

    asm.label("_hs_ret")
    asm.ret()


def _emit_quantile_sorted_subroutine(asm: Arm64Asm) -> None:
    """Linear-interpolated empirical quantile matching np.quantile(arr, p, method='linear').

    Input: x0 = sorted FP64 ptr, x1 = n (>= 1), d0 = p in [0, 1]
    Output: d0 = quantile
    Preserves x19-x28, FP, LR. Clobbers x2-x5, d0-d4.
    """
    asm.label("_quantile_sorted")
    asm.sub_imm(2, 1, 1)  # x2 = n - 1
    asm.ucvtf_d_x(1, 2)  # d1 = (double)(n - 1)
    asm.fmul_d(2, 0, 1)  # d2 = pos = p * (n - 1)
    asm.fcvtms_x_d(3, 2)  # x3 = lo = floor(pos)
    asm.scvtf_d_x(3, 3)  # d3 = (double)lo
    asm.fsub_d(2, 2, 3)  # d2 = frac = pos - lo
    asm.add_imm(4, 3, 1)  # x4 = lo + 1
    asm.cmp(4, 2)  # compare lo+1 with n-1
    asm.csel(4, 4, 2, "ls")  # hi = min(lo + 1, n - 1)
    asm.ldr_d_reg_lsl3(0, 0, 3)  # d0 = a[lo]
    asm.ldr_d_reg_lsl3(4, 0, 4)  # d4 = a[hi]
    asm.fsub_d(4, 4, 0)  # d4 = a[hi] - a[lo]
    asm.fmadd_d(0, 2, 4, 0)  # d0 = a[lo] + frac * (a[hi] - a[lo])
    asm.ret()


def _emit_pow_neg_fifth_subroutine(asm: Arm64Asm) -> None:
    """Compute x0^(-1/5) to <= 2 ULP using exponent seed + 12 residual Newton-Raphson iterations.

    Input: x0 = integer n (>= 1)
    Output: d0 = n^(-0.2)
    Preserves x19-x28, FP, LR. Clobbers x1-x5, d0-d5.
    """
    asm.label("_pow_neg_fifth")
    asm.ucvtf_d_x(1, 0)  # d1 = fn = (double)n
    asm.fmov_x_d(2, 1)
    asm.ubfx(2, 2, 52, 11)  # x2 = biased exp
    asm.sub_imm(2, 2, 1023)  # x2 = exp2 (>= 0)
    asm.movz(3, 5)
    asm.udiv(4, 2, 3)  # x4 = exp2 // 5
    asm.movz(5, 1023)
    asm.sub(5, 5, 4)  # x5 = 1023 - (exp2 // 5)
    asm.lsl_imm(5, 5, 52)
    asm.fmov_d_x(0, 5)  # d0 = y = 2^(-(exp2 // 5))

    asm.ldr_d_lit(2, "c_02")
    asm.ldr_d_lit(4, "c_one")
    asm.movz(5, 12)
    asm.label("_pnf_loop")
    asm.fmul_d(5, 0, 0)  # y^2
    asm.fmul_d(5, 5, 5)  # y^4
    asm.fmul_d(5, 5, 1)  # n * y^4
    asm.fdiv_d(5, 4, 5)  # 1 / (n * y^4)
    asm.fsub_d(5, 5, 0)  # diff = 1/(n*y^4) - y
    asm.fmadd_d(0, 2, 5, 0)  # y <- y + 0.2 * diff
    asm.subs_imm(5, 5, 1)
    asm.b_cond("ne", "_pnf_loop")
    asm.ret()


def _emit_silverman_bw_subroutine(asm: Arm64Asm) -> None:
    """Compute Silverman/GPV rule-of-thumb bandwidth h = c_K * min(sd, IQR/1.3489795) * n^(-1/5).

    Input: x0 = arr_ptr, x1 = n (>= 2), x2 = kernel_id (0,1,2), x3 = sort_tmp_ptr
    Output: d0 = h (also leaves sorted array in sort_tmp_ptr!)
    Preserves x19-x28, FP, LR. Clobbers x0-x15, d0-d7.
    """
    asm.label("_silverman_bw")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(20, 21, SP, -16)
    asm.stp_pre(22, 23, SP, -16)
    asm.mov(20, 0)  # x20 = arr_ptr
    asm.mov(21, 1)  # x21 = n
    asm.mov(22, 2)  # x22 = kernel_id
    asm.mov(23, 3)  # x23 = sort_tmp

    # Copy arr -> sort_tmp and compute sum
    asm.ldr_d_lit(4, "c_zero")  # d4 = sum
    asm.movz(4, 0)
    asm.label("_sbw_copy")
    asm.cmp(4, 21)
    asm.b_cond("hs", "_sbw_copy_done")
    asm.ldr_d_reg_lsl3(0, 20, 4)
    asm.str_d_reg_lsl3(0, 23, 4)
    asm.fadd_d(4, 4, 0)
    asm.add_imm(4, 4, 1)
    asm.b("_sbw_copy")
    asm.label("_sbw_copy_done")

    # mean = sum / n
    asm.ucvtf_d_x(5, 21)
    asm.fdiv_d(5, 4, 5)  # d5 = mean

    # 2-pass variance: sum((x - mean)^2) / (n - 1)
    asm.ldr_d_lit(6, "c_zero")  # d6 = ss
    asm.movz(4, 0)
    asm.label("_sbw_var")
    asm.cmp(4, 21)
    asm.b_cond("hs", "_sbw_var_done")
    asm.ldr_d_reg_lsl3(0, 20, 4)
    asm.fsub_d(0, 0, 5)
    asm.fmadd_d(6, 0, 0, 6)
    asm.add_imm(4, 4, 1)
    asm.b("_sbw_var")
    asm.label("_sbw_var_done")
    asm.sub_imm(4, 21, 1)
    asm.ucvtf_d_x(7, 4)
    asm.fdiv_d(6, 6, 7)
    asm.fsqrt_d(6, 6)  # d6 = sd
    # Preserve sd on stack
    asm.sub_imm(SP, SP, 32)
    asm.str_d(6, SP, 0)

    # Sort sort_tmp
    asm.mov(0, 23)
    asm.mov(1, 21)
    asm.bl("_heapsort_f64")

    # q25
    asm.mov(0, 23)
    asm.mov(1, 21)
    asm.ldr_d_lit(0, "c_q25")
    asm.bl("_quantile_sorted")
    asm.str_d(0, SP, 8)  # save q25

    # q75
    asm.mov(0, 23)
    asm.mov(1, 21)
    asm.ldr_d_lit(0, "c_q75")
    asm.bl("_quantile_sorted")
    asm.ldr_d(1, SP, 8)  # q25
    asm.fsub_d(0, 0, 1)  # iqr = q75 - q25
    asm.ldr_d_lit(2, "c_iqr_div")
    asm.fdiv_d(0, 0, 2)  # d0 = iqr_sd
    asm.ldr_d(6, SP, 0)  # d6 = sd

    # scale = min(sd, iqr_sd) if iqr_sd > 0 else sd
    asm.fcmp_d_zero(0)
    asm.b_cond("le", "_sbw_use_sd")
    asm.fmin_d(6, 6, 0)
    asm.label("_sbw_use_sd")
    asm.str_d(6, SP, 0)

    # n^(-1/5)
    asm.mov(0, 21)
    asm.bl("_pow_neg_fifth")  # d0 = n^(-1/5)
    asm.ldr_d(6, SP, 0)  # d6 = scale
    asm.fmul_d(0, 0, 6)  # scale * n^(-1/5)

    # Multiply by c_K(kernel_id)
    asm.ldr_d_lit(1, "c_ck_tri")
    asm.cbz(22, "_sbw_mul_ck")
    asm.ldr_d_lit(1, "c_ck_epa")
    asm.cmp_imm(22, 1)
    asm.b_cond("eq", "_sbw_mul_ck")
    asm.ldr_d_lit(1, "c_ck_gau")
    asm.label("_sbw_mul_ck")
    asm.fmul_d(0, 0, 1)

    asm.add_imm(SP, SP, 32)
    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_neon_exp_2d_inline(asm: Arm64Asm, v_z: int, v_out: int, t0: int, t1: int, t2: int) -> None:
    """Inline 2-wide FP64 NEON exp(v_z) for v_z <= 0 (<= 1 ULP across [-708, 0]).

    Inputs:
      v_z: input vector (<= 0)
      v_out: destination register (must differ from v_z, t0, t1, t2)
      t0, t1, t2: scratch NEON registers
    Clobbers: v_out, t0, t1, t2, v31.
    """
    # Clamp z_safe = fmax(v_z, -708.0) so exponent k + 1023 never underflows
    asm.ldr_q_lit(31, "v_neg708")
    asm.fmax_2d(t0, v_z, 31)  # t0 = z_safe
    # k_f = frintn(z_safe * INV_LN2)
    asm.ldr_q_lit(t1, "v_inv_ln2")
    asm.fmul_2d(t1, t0, t1)
    asm.frintn_2d(t1, t1)  # t1 = k (FP64 integer)
    # Cody-Waite reduction: r = (z_safe - k*LN2_HI) - k*LN2_LO
    asm.ldr_q_lit(t2, "v_ln2_hi")
    asm.fmls_2d(t0, t1, t2)  # t0 = z_safe - k*LN2_HI
    asm.ldr_q_lit(t2, "v_ln2_lo")
    asm.fmls_2d(t0, t1, t2)  # t0 = r
    # Degree-13 Horner polynomial P(r) = 1 + r*(1 + r*(1/2 + ... + r*(1/13!)))
    asm.ldr_q_lit(v_out, "v_exp_c13")
    for deg in range(12, 0, -1):
        asm.ldr_q_lit(t2, f"v_exp_c{deg}")
        asm.fmla_2d(t2, v_out, t0)
        asm.orr_v16b(v_out, t2, t2)
    asm.ldr_q_lit(t2, "v_one")
    asm.fmla_2d(t2, v_out, t0)
    asm.orr_v16b(v_out, t2, t2)  # v_out = P(r)
    # 2^k = ((int64(k) + 1023) << 52)
    asm.fcvtzs_2d(t1, t1)
    asm.ldr_q_lit(t2, "v_bias1023")
    asm.add_2d(t1, t1, t2)
    asm.shl_2d(t1, t1, 52)
    asm.fmul_2d(v_out, v_out, t1)  # P(r) * 2^k
    # Zero lanes where original v_z < -708.0
    asm.fcmge_2d(t0, v_z, 31)  # mask = (v_z >= -708.0)
    asm.and_v16b(v_out, v_out, t0)


def _emit_kde_grid8_subroutine(asm: Arm64Asm) -> None:
    """Register-tiled 128-bit NEON FP64 KDE (and optional empirical CDF) evaluator.

    Computes for m = 0..M_eval-1:
      out_pdf[m] = norm_scale * sum_{j=0..N_data-1} w[j] * K((eval[m] - data[j]) * inv_h)
      if out_cdf != 0:
        out_cdf[m] = cdf_scale * sum_{j=0..N_data-1} w[j] * 1(data[j] <= eval[m])

    Note: `eval_ptr`, `out_pdf`, and `out_cdf` (if non-zero) may have any length M_eval >= 1.
    Main loop processes 8 FP64 grid points per tile (4 NEON `.2d` vectors held in registers
    v16..v19 for PDF accumulators and v20..v23 for eval coords!), followed by 2-wide NEON
    cleanup and exact 1-element scalar tail if M_eval is odd!

    Inputs:
      x0 = eval_ptr (f64[M_eval])
      x1 = M_eval
      x2 = data_ptr (f64[N_data])
      x3 = N_data
      x4 = weights_ptr (f64[N_data], or 0 for unit weights)
      x5 = out_pdf_ptr (f64[M_eval])
      x6 = out_cdf_ptr (f64[M_eval], or 0 to skip CDF)
      x7 = kernel_id (0=Triweight, 1=Epanechnikov, 2=Gaussian)
      d0 = inv_h (1.0 / h)
      d1 = norm_scale (e.g. 1.0 / (N * h), kernel constant multiplied internally!)
      d2 = cdf_scale (e.g. 1.0 / N, only used if x6 != 0)

    Preserves x19-x28, FP, LR, d8-d15. Uses only caller-saved x0-x17, v0-v7, v16-v31.
    """
    asm.label("_kde_grid_neon")
    # Multiply d1 by kernel constant C_0 (35/32, 3/4, or 1/sqrt(2*pi))
    asm.ldr_d_lit(3, "c_k_tri")
    asm.cbz(7, "_kgn_got_kconst")
    asm.ldr_d_lit(3, "c_k_epa")
    asm.cmp_imm(7, 1)
    asm.b_cond("eq", "_kgn_got_kconst")
    asm.ldr_d_lit(3, "c_k_gau")
    asm.label("_kgn_got_kconst")
    asm.fmul_d(1, 1, 3)  # d1 = total_pdf_scale = norm_scale * K_const

    # Broadcast invariant scalars into NEON v24..v26
    asm.dup_2d_elem0(24, 0)  # v24 = inv_h
    asm.dup_2d_elem0(25, 1)  # v25 = total_pdf_scale
    asm.dup_2d_elem0(26, 2)  # v26 = cdf_scale
    asm.ldr_q_lit(29, "v_one")
    asm.ldr_q_lit(30, "v_zero")

    asm.movz(9, 0)  # x9 = m index

    # Fast paths when out_cdf == 0:
    #   - kernel_id in {0, 1}: 8-wide (4x NEON .2d) register-tiled Triweight/Epanechnikov
    #   - kernel_id == 2: hoisted-constant 2-wide Gaussian (all 18 exp constants in v8..v25)
    asm.cbnz(6, "_kgn_loop2")
    asm.cmp_imm(7, 2)
    asm.b_cond("eq", "_kgn_gau_fast")

    # ---------------- 8-wide (4x NEON .2d) Register-Tiled Loop for Triweight/Epanechnikov ----------------
    # Specializes all 4 combinations (Triweight/Epanechnikov x weighted/unit) with ld1r.2d + indexed lane ops.
    asm.label("_kgn_loop8")
    asm.add_imm(10, 9, 8)
    asm.cmp(10, 1)
    asm.b_cond("hi", "_kgn_loop2")

    # Load 8 eval coordinates into v20..v23
    asm.add(11, 0, 9, shift_lsl=3)
    asm.ldp_q(20, 21, 11, 0)
    asm.ldp_q(22, 23, 11, 32)
    # Zero 4 PDF accumulators v16..v19
    asm.eor_v16b(16, 16, 16)
    asm.eor_v16b(17, 17, 17)
    asm.eor_v16b(18, 18, 18)
    asm.eor_v16b(19, 19, 19)
    asm.cbz(3, "_kgn8_store")

    asm.cbz(4, "_kgn8_unit_dispatch")
    asm.mov(12, 2)  # ptr_x = data_ptr
    asm.mov(13, 4)  # ptr_w = weights_ptr
    asm.mov(14, 3)  # rem = N_data
    asm.cbnz(7, "_kgn8_epa_w_j")

    # Weighted Triweight (41 instructions, zero inner-loop branches)
    asm.label("_kgn8_tri_w_j")
    asm.ld1r_2d_post(27, 12)
    asm.ldr_d_post(28, 13, 8)
    asm.fmul_d(28, 28, 25)
    for vi, ei in [(0, 20), (1, 21), (2, 22), (3, 23)]:
        asm.fsub_2d(vi, ei, 27)
        asm.fmul_2d_elem0(vi, vi, 24)
    for vi in (0, 1, 2, 3):
        asm.fmul_2d(vi, vi, vi)
        asm.fsub_2d(vi, 29, vi)
    for vi, mi in [(0, 4), (1, 5), (2, 6), (3, 7)]:
        asm.fcmge_2d_zero(mi, vi)
        asm.and_v16b(vi, vi, mi)
    for vi, mi in [(0, 4), (1, 5), (2, 6), (3, 7)]:
        asm.fmul_2d(mi, vi, vi)
        asm.fmul_2d(vi, mi, vi)
    for ai, vi in [(16, 0), (17, 1), (18, 2), (19, 3)]:
        asm.fmla_2d_elem0(ai, vi, 28)
    asm.subs_imm(14, 14, 1)
    asm.b_cond("ne", "_kgn8_tri_w_j")
    asm.b("_kgn8_store")

    # Weighted Epanechnikov (33 instructions, zero inner-loop branches)
    asm.label("_kgn8_epa_w_j")
    asm.ld1r_2d_post(27, 12)
    asm.ldr_d_post(28, 13, 8)
    asm.fmul_d(28, 28, 25)
    for vi, ei in [(0, 20), (1, 21), (2, 22), (3, 23)]:
        asm.fsub_2d(vi, ei, 27)
        asm.fmul_2d_elem0(vi, vi, 24)
    for vi in (0, 1, 2, 3):
        asm.fmul_2d(vi, vi, vi)
        asm.fsub_2d(vi, 29, vi)
    for vi, mi in [(0, 4), (1, 5), (2, 6), (3, 7)]:
        asm.fcmge_2d_zero(mi, vi)
        asm.and_v16b(vi, vi, mi)
    for ai, vi in [(16, 0), (17, 1), (18, 2), (19, 3)]:
        asm.fmla_2d_elem0(ai, vi, 28)
    asm.subs_imm(14, 14, 1)
    asm.b_cond("ne", "_kgn8_epa_w_j")
    asm.b("_kgn8_store")

    # Unit-weight dispatch (B=0 Stage-2 Triweight & Epanechnikov)
    asm.label("_kgn8_unit_dispatch")
    asm.mov(12, 2)
    asm.mov(14, 3)
    asm.cbnz(7, "_kgn8_epa_u_j")

    asm.label("_kgn8_tri_u_j")
    asm.ld1r_2d_post(27, 12)
    for vi, ei in [(0, 20), (1, 21), (2, 22), (3, 23)]:
        asm.fsub_2d(vi, ei, 27)
        asm.fmul_2d_elem0(vi, vi, 24)
    for vi in (0, 1, 2, 3):
        asm.fmul_2d(vi, vi, vi)
        asm.fsub_2d(vi, 29, vi)
    for vi, mi in [(0, 4), (1, 5), (2, 6), (3, 7)]:
        asm.fcmge_2d_zero(mi, vi)
        asm.and_v16b(vi, vi, mi)
    for vi, mi in [(0, 4), (1, 5), (2, 6), (3, 7)]:
        asm.fmul_2d(mi, vi, vi)
        asm.fmul_2d(vi, mi, vi)
    for ai, vi in [(16, 0), (17, 1), (18, 2), (19, 3)]:
        asm.fmla_2d_elem0(ai, vi, 25)
    asm.subs_imm(14, 14, 1)
    asm.b_cond("ne", "_kgn8_tri_u_j")
    asm.b("_kgn8_store")

    asm.label("_kgn8_epa_u_j")
    asm.ld1r_2d_post(27, 12)
    for vi, ei in [(0, 20), (1, 21), (2, 22), (3, 23)]:
        asm.fsub_2d(vi, ei, 27)
        asm.fmul_2d_elem0(vi, vi, 24)
    for vi in (0, 1, 2, 3):
        asm.fmul_2d(vi, vi, vi)
        asm.fsub_2d(vi, 29, vi)
    for vi, mi in [(0, 4), (1, 5), (2, 6), (3, 7)]:
        asm.fcmge_2d_zero(mi, vi)
        asm.and_v16b(vi, vi, mi)
    for ai, vi in [(16, 0), (17, 1), (18, 2), (19, 3)]:
        asm.fmla_2d_elem0(ai, vi, 25)
    asm.subs_imm(14, 14, 1)
    asm.b_cond("ne", "_kgn8_epa_u_j")

    asm.label("_kgn8_store")
    asm.add(11, 5, 9, shift_lsl=3)
    asm.stp_q(16, 17, 11, 0)
    asm.stp_q(18, 19, 11, 32)
    asm.add_imm(9, 9, 8)
    asm.b("_kgn_loop8")

    # ---------------- Fast Hoisted-Constant 2-Wide Gaussian KDE (out_cdf == 0) ----------------
    # Saves callee-saved d8..d15 on stack, hoists all 18 Cody-Waite + Horner constants into v8..v25 once!
    asm.label("_kgn_gau_fast")
    asm.add_imm(10, 9, 2)
    asm.cmp(10, 1)
    asm.b_cond("hi", "_kgn_tail1")
    asm.sub_imm(SP, SP, 64)
    asm.stp_d(8, 9, SP, 0)
    asm.stp_d(10, 11, SP, 16)
    asm.stp_d(12, 13, SP, 32)
    asm.stp_d(14, 15, SP, 48)
    asm.orr_v16b(27, 24, 24)  # v27 = inv_h
    asm.orr_v16b(28, 25, 25)  # v28 = total_pdf_scale
    for reg, cname in [
        (8, "v_neg_half"),
        (9, "v_neg708"),
        (10, "v_inv_ln2"),
        (11, "v_ln2_hi"),
        (12, "v_ln2_lo"),
        (13, "v_exp_c13"),
        (14, "v_exp_c12"),
        (15, "v_exp_c11"),
        (16, "v_exp_c10"),
        (17, "v_exp_c9"),
        (18, "v_exp_c8"),
        (19, "v_exp_c7"),
        (20, "v_exp_c6"),
        (21, "v_exp_c5"),
        (22, "v_exp_c4"),
        (23, "v_exp_c3"),
        (24, "v_exp_c2"),
        (25, "v_one"),  # 1.0 == (1023 << 52) in IEEE-754 bits!
    ]:
        asm.ldr_q_lit(reg, cname)

    asm.label("_kgau_m_loop")
    asm.add_imm(10, 9, 2)
    asm.cmp(10, 1)
    asm.b_cond("hi", "_kgau_done")
    asm.add(11, 0, 9, shift_lsl=3)
    asm.ldr_q(29, 11, 0)  # v29 = eval[m..m+1]
    asm.eor_v16b(30, 30, 30)  # v30 = pdf_acc
    asm.cbz(3, "_kgau_store")
    asm.mov(12, 2)  # ptr_x
    asm.mov(13, 4)  # ptr_w
    asm.mov(14, 3)  # rem = N_data
    asm.cbz(4, "_kgau_u_j")

    # Weighted Gaussian inner loop (zero branches, zero rodata literal loads!)
    asm.label("_kgau_w_j")
    asm.ld1r_2d_post(31, 12)
    asm.ldr_d_post(7, 13, 8)
    asm.fmul_d(7, 7, 28)  # d7 = w_j * total_pdf_scale
    asm.fsub_2d(0, 29, 31)
    asm.fmul_2d_elem0(0, 0, 27)
    asm.fmul_2d(0, 0, 0)
    asm.fmul_2d(0, 0, 8)  # v0 = z = -0.5 * u^2
    asm.fmax_2d(1, 0, 9)  # v1 = z_safe = max(z, -708.0)
    asm.fmul_2d(2, 1, 10)
    asm.frintn_2d(2, 2)  # v2 = k
    asm.fmls_2d(1, 2, 11)  # r = z_safe - k * ln2_hi
    asm.fmls_2d(1, 2, 12)  # r -= k * ln2_lo
    asm.orr_v16b(3, 14, 14)
    asm.fmla_2d(3, 13, 1)  # v3 = c12 + c13 * r
    for idx, reg in enumerate([15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 25]):
        dst = 4 if (idx % 2 == 0) else 3
        prev = 3 if (idx % 2 == 0) else 4
        asm.orr_v16b(dst, reg, reg)
        asm.fmla_2d(dst, prev, 1)
    # Final P(r) is in v3 (idx=11 -> dst=3); 2^k = (int64(k) << 52) + bits(1.0)
    asm.fcvtzs_2d(2, 2)
    asm.shl_2d(2, 2, 52)
    asm.add_2d(2, 2, 25)
    asm.fmul_2d(3, 3, 2)
    asm.fcmge_2d(5, 0, 9)
    asm.and_v16b(3, 3, 5)
    asm.fmla_2d_elem0(30, 3, 7)
    asm.subs_imm(14, 14, 1)
    asm.b_cond("ne", "_kgau_w_j")
    asm.b("_kgau_store")

    # Unit-weight Gaussian inner loop (B=0 Stage-2)
    asm.label("_kgau_u_j")
    asm.ld1r_2d_post(31, 12)
    asm.fsub_2d(0, 29, 31)
    asm.fmul_2d_elem0(0, 0, 27)
    asm.fmul_2d(0, 0, 0)
    asm.fmul_2d(0, 0, 8)
    asm.fmax_2d(1, 0, 9)
    asm.fmul_2d(2, 1, 10)
    asm.frintn_2d(2, 2)
    asm.fmls_2d(1, 2, 11)
    asm.fmls_2d(1, 2, 12)
    asm.orr_v16b(3, 14, 14)
    asm.fmla_2d(3, 13, 1)
    for idx, reg in enumerate([15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 25]):
        dst = 4 if (idx % 2 == 0) else 3
        prev = 3 if (idx % 2 == 0) else 4
        asm.orr_v16b(dst, reg, reg)
        asm.fmla_2d(dst, prev, 1)
    asm.fcvtzs_2d(2, 2)
    asm.shl_2d(2, 2, 52)
    asm.add_2d(2, 2, 25)
    asm.fmul_2d(3, 3, 2)
    asm.fcmge_2d(5, 0, 9)
    asm.and_v16b(3, 3, 5)
    asm.fmla_2d_elem0(30, 3, 28)
    asm.subs_imm(14, 14, 1)
    asm.b_cond("ne", "_kgau_u_j")

    asm.label("_kgau_store")
    asm.add(11, 5, 9, shift_lsl=3)
    asm.str_q(30, 11, 0)
    asm.add_imm(9, 9, 2)
    asm.b("_kgau_m_loop")

    asm.label("_kgau_done")
    asm.orr_v16b(24, 27, 27)
    asm.orr_v16b(25, 28, 28)
    asm.ldr_q_lit(29, "v_one")
    asm.ldr_q_lit(30, "v_zero")
    asm.ldp_d(8, 9, SP, 0)
    asm.ldp_d(10, 11, SP, 16)
    asm.ldp_d(12, 13, SP, 32)
    asm.ldp_d(14, 15, SP, 48)
    asm.add_imm(SP, SP, 64)
    asm.b("_kgn_tail1")

    # ---------------- General 2-wide NEON Loop (all 3 kernels + optional CDF) ----------------
    asm.label("_kgn_loop2")
    asm.add_imm(10, 9, 2)
    asm.cmp(10, 1)
    asm.b_cond("hi", "_kgn_tail1")

    asm.add(11, 0, 9, shift_lsl=3)
    asm.ldr_q(20, 11, 0)  # v20 = eval[m..m+1]
    asm.eor_v16b(16, 16, 16)  # v16 = pdf_acc
    asm.eor_v16b(17, 17, 17)  # v17 = cdf_acc

    asm.movz(12, 0)
    asm.label("_kgn2_j")
    asm.cmp(12, 3)
    asm.b_cond("hs", "_kgn2_store")
    asm.ldr_d_reg_lsl3(27, 2, 12)
    asm.dup_2d_elem0(27, 27)  # v27 = data[j]

    asm.cbz(4, "_kgn2_unit_w")
    asm.ldr_d_reg_lsl3(28, 4, 12)
    asm.dup_2d_elem0(28, 28)
    asm.fmul_2d(22, 28, 25)  # v22 = w_j * pdf_scale
    asm.fmul_2d(23, 28, 26)  # v23 = w_j * cdf_scale
    asm.b("_kgn2_have_w")
    asm.label("_kgn2_unit_w")
    asm.orr_v16b(22, 25, 25)
    asm.orr_v16b(23, 26, 26)
    asm.label("_kgn2_have_w")

    # Optional CDF update: 1(data[j] <= eval[m]) <=> fcmge(eval, data[j])
    asm.cbz(6, "_kgn2_no_cdf")
    asm.fcmge_2d(0, 20, 27)
    asm.and_v16b(0, 0, 23)
    asm.fadd_2d(17, 17, 0)
    asm.label("_kgn2_no_cdf")

    # u = (eval - data[j]) * inv_h, u^2
    asm.fsub_2d(0, 20, 27)
    asm.fmul_2d(0, 0, 24)
    asm.fmul_2d(0, 0, 0)  # v0 = u^2

    asm.cmp_imm(7, 2)
    asm.b_cond("eq", "_kgn2_gau")

    # Triweight or Epanechnikov
    asm.fsub_2d(0, 29, 0)  # 1 - u^2
    asm.fcmge_2d(1, 0, 30)
    asm.and_v16b(0, 0, 1)
    asm.cbnz(7, "_kgn2_fma")
    asm.fmul_2d(1, 0, 0)
    asm.fmul_2d(0, 1, 0)
    asm.b("_kgn2_fma")

    asm.label("_kgn2_gau")
    asm.ldr_q_lit(1, "v_neg_half")
    asm.fmul_2d(1, 0, 1)  # v1 = -0.5 * u^2
    _emit_neon_exp_2d_inline(asm, v_z=1, v_out=0, t0=2, t1=3, t2=4)

    asm.label("_kgn2_fma")
    asm.fmla_2d(16, 0, 22)
    asm.add_imm(12, 12, 1)
    asm.b("_kgn2_j")

    asm.label("_kgn2_store")
    asm.add(11, 5, 9, shift_lsl=3)
    asm.str_q(16, 11, 0)
    asm.cbz(6, "_kgn2_next")
    asm.add(11, 6, 9, shift_lsl=3)
    asm.str_q(17, 11, 0)
    asm.label("_kgn2_next")
    asm.add_imm(9, 9, 2)
    asm.b("_kgn_loop2")

    # ---------------- Odd Tail (1 element, if M_eval is odd) ----------------
    asm.label("_kgn_tail1")
    asm.cmp(9, 1)
    asm.b_cond("hs", "_kgn_ret")

    # Re-use lane 0 of NEON vector registers (safe, zero out-of-bounds write!)
    asm.ldr_d_reg_lsl3(20, 0, 9)
    asm.dup_2d_elem0(20, 20)
    asm.eor_v16b(16, 16, 16)
    asm.eor_v16b(17, 17, 17)

    asm.movz(12, 0)
    asm.label("_kgn1_j")
    asm.cmp(12, 3)
    asm.b_cond("hs", "_kgn1_store")
    asm.ldr_d_reg_lsl3(27, 2, 12)
    asm.dup_2d_elem0(27, 27)
    asm.cbz(4, "_kgn1_unit_w")
    asm.ldr_d_reg_lsl3(28, 4, 12)
    asm.dup_2d_elem0(28, 28)
    asm.fmul_2d(22, 28, 25)
    asm.fmul_2d(23, 28, 26)
    asm.b("_kgn1_have_w")
    asm.label("_kgn1_unit_w")
    asm.orr_v16b(22, 25, 25)
    asm.orr_v16b(23, 26, 26)
    asm.label("_kgn1_have_w")

    asm.cbz(6, "_kgn1_no_cdf")
    asm.fcmge_2d(0, 20, 27)
    asm.and_v16b(0, 0, 23)
    asm.fadd_2d(17, 17, 0)
    asm.label("_kgn1_no_cdf")

    asm.fsub_2d(0, 20, 27)
    asm.fmul_2d(0, 0, 24)
    asm.fmul_2d(0, 0, 0)
    asm.cmp_imm(7, 2)
    asm.b_cond("eq", "_kgn1_gau")
    asm.fsub_2d(0, 29, 0)
    asm.fcmge_2d(1, 0, 30)
    asm.and_v16b(0, 0, 1)
    asm.cbnz(7, "_kgn1_fma")
    asm.fmul_2d(1, 0, 0)
    asm.fmul_2d(0, 1, 0)
    asm.b("_kgn1_fma")

    asm.label("_kgn1_gau")
    asm.ldr_q_lit(1, "v_neg_half")
    asm.fmul_2d(1, 0, 1)
    _emit_neon_exp_2d_inline(asm, v_z=1, v_out=0, t0=2, t1=3, t2=4)

    asm.label("_kgn1_fma")
    asm.fmla_2d(16, 0, 22)
    asm.add_imm(12, 12, 1)
    asm.b("_kgn1_j")

    asm.label("_kgn1_store")
    asm.str_d_reg_lsl3(16, 5, 9)
    asm.cbz(6, "_kgn_ret")
    asm.str_d_reg_lsl3(17, 6, 9)

    asm.label("_kgn_ret")
    asm.ret()


def _emit_axpy_neon_subroutine(asm: Arm64Asm) -> None:
    """4x-unrolled 8-wide FP64 NEON AXPY: dst[0..n_pad-1] += alpha * src[0..n_pad-1].

    Inputs: x0 = dst (16B aligned), x1 = src (16B aligned), x2 = n_pad (even >= 0), d0 = alpha.
    Preserves x19-x28, FP, LR. Clobbers x0-x4, v0-v7, v16.
    """
    asm.label("_axpy_neon")
    asm.dup_2d_elem0(16, 0)  # v16 = alpha
    asm.lsr_imm(3, 2, 3)  # x3 = n_pad // 8
    asm.cbz(3, "_axpy_tail_init")
    asm.label("_axpy_loop8")
    asm.ldp_q(0, 1, 0, 0)
    asm.ldp_q(2, 3, 0, 32)
    asm.ldp_q_post(4, 5, 1, 32)
    asm.ldp_q_post(6, 7, 1, 32)
    asm.fmla_2d(0, 4, 16)
    asm.fmla_2d(1, 5, 16)
    asm.fmla_2d(2, 6, 16)
    asm.fmla_2d(3, 7, 16)
    asm.stp_q_post(0, 1, 0, 32)
    asm.stp_q_post(2, 3, 0, 32)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", "_axpy_loop8")

    asm.label("_axpy_tail_init")
    asm.movz(4, 7)
    asm.and_reg(3, 2, 4)  # rem = n_pad & 7 (even: 0, 2, 4, 6)
    asm.lsr_imm(3, 3, 1)  # pairs = rem // 2
    asm.cbz(3, "_axpy_ret")
    asm.label("_axpy_loop2")
    asm.ldr_q(0, 0, 0)
    asm.ldr_q_post(4, 1, 16)
    asm.fmla_2d(0, 4, 16)
    asm.str_q_post(0, 0, 16)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", "_axpy_loop2")

    asm.label("_axpy_ret")
    asm.ret()


def _emit_zero_neon_subroutine(asm: Arm64Asm) -> None:
    """Zero `n_pad` (even) FP64 elements at x0 using 128-bit NEON stp_q/str_q.

    Inputs: x0 = ptr (16B aligned), x1 = n_pad (even).
    """
    asm.label("_zero_neon")
    asm.eor_v16b(0, 0, 0)
    asm.movz(2, 0)
    asm.label("_zn_loop4")
    asm.add_imm(3, 2, 4)
    asm.cmp(3, 1)
    asm.b_cond("hi", "_zn_loop2")
    asm.add(4, 0, 2, shift_lsl=3)
    asm.stp_q(0, 0, 4, 0)
    asm.add_imm(2, 2, 4)
    asm.b("_zn_loop4")
    asm.label("_zn_loop2")
    asm.cmp(2, 1)
    asm.b_cond("hs", "_zn_ret")
    asm.add(4, 0, 2, shift_lsl=3)
    asm.str_q(0, 4, 0)
    asm.add_imm(2, 2, 2)
    asm.b("_zn_loop2")
    asm.label("_zn_ret")
    asm.ret()


def _emit_bootstrap_se_subroutine(asm: Arm64Asm) -> None:
    """Compute sample SD across x1 (>=2) FP64 elements at x0 (2-pass). Returns d0 = se."""
    asm.label("_sample_se")
    asm.ldr_d_lit(1, "c_zero")
    asm.movz(2, 0)
    asm.label("_sse_sum")
    asm.cmp(2, 1)
    asm.b_cond("hs", "_sse_sum_done")
    asm.ldr_d_reg_lsl3(0, 0, 2)
    asm.fadd_d(1, 1, 0)
    asm.add_imm(2, 2, 1)
    asm.b("_sse_sum")
    asm.label("_sse_sum_done")
    asm.ucvtf_d_x(2, 1)
    asm.fdiv_d(1, 1, 2)  # d1 = mean

    asm.ldr_d_lit(3, "c_zero")
    asm.movz(2, 0)
    asm.label("_sse_ss")
    asm.cmp(2, 1)
    asm.b_cond("hs", "_sse_ss_done")
    asm.ldr_d_reg_lsl3(0, 0, 2)
    asm.fsub_d(0, 0, 1)
    asm.fmadd_d(3, 0, 0, 3)
    asm.add_imm(2, 2, 1)
    asm.b("_sse_ss")
    asm.label("_sse_ss_done")
    asm.sub_imm(3, 1, 1)
    asm.ucvtf_d_x(4, 3)
    asm.fdiv_d(0, 3, 4)
    asm.fsqrt_d(0, 0)
    asm.ret()


def build_gpv_binary(out_path: pathlib.Path) -> dict:
    asm = Arm64Asm()
    _add_constants(asm)

    # =========================================================================
    # ENTRY POINT: _start(x0=argc, x1=argv)
    # =========================================================================
    asm.label("_start")
    asm.sub_imm(SP, SP, STATE_SIZE)
    asm.add_imm(19, SP, 0)  # x19 = STATE base (NEVER mov(19, SP) without add_imm!)

    # Require argc >= 3: argv[1]=in.bin, argv[2]=out.bin
    asm.cmp_imm(0, 3)
    asm.b_cond("ge", "_argc_ok")
    emit_exit(asm, 1)
    asm.label("_argc_ok")
    asm.ldr(20, 1, 8)  # x20 = argv[1] (in_path)
    asm.ldr(21, 1, 16)  # x21 = argv[2] (out_path)
    asm.str(21, 19, S_OUT_PATH)

    # Open & mmap input file (min_size = 128)
    asm.mov(0, 20)
    asm.movz(1, IN_HDR_BYTES)
    asm.bl("_open_mmap_ro")  # x0 = in_ptr, x1 = in_size
    asm.str(0, 19, S_IN_PTR)
    asm.str(1, 19, S_IN_SIZE)
    asm.mov(20, 0)  # x20 = in_ptr
    asm.mov(21, 1)  # x21 = in_size

    # ---------------- Validate Header ----------------
    asm.ldr(0, 20, 0x00)
    asm.mov_imm64(1, GPV_MAGIC)
    asm.cmp(0, 1)
    asm.b_cond("ne", "_err_bad_input")

    asm.ldr(0, 20, 0x08)
    asm.cmp_imm(0, GPV_VERSION)
    asm.b_cond("ne", "_err_bad_input")

    # L in [2, 1_000_000]
    asm.ldr(22, 20, 0x10)
    asm.cmp_imm(22, 2)
    asm.b_cond("lo", "_err_bad_input")
    asm.mov_imm64(1, 1_000_000)
    asm.cmp(22, 1)
    asm.b_cond("hi", "_err_bad_input")
    asm.str(22, 19, S_L)

    # I in [2, 100]
    asm.ldr(23, 20, 0x18)
    asm.cmp_imm(23, 2)
    asm.b_cond("lo", "_err_bad_input")
    asm.cmp_imm(23, 100)
    asm.b_cond("hi", "_err_bad_input")
    asm.str(23, 19, S_I)

    # N = L * I (safe: <= 1e8)
    asm.mul(24, 22, 23)
    asm.str(24, 19, S_N)

    # M in [4, 4096]
    asm.ldr(25, 20, 0x20)
    asm.cmp_imm(25, 4)
    asm.b_cond("lo", "_err_bad_input")
    asm.movz(1, 4096)
    asm.cmp(25, 1)
    asm.b_cond("hi", "_err_bad_input")
    asm.str(25, 19, S_M)

    # B == 0 or 2 <= B <= 100_000
    asm.ldr(26, 20, 0x28)
    asm.cbz(26, "_b_ok")
    asm.cmp_imm(26, 2)
    asm.b_cond("lo", "_err_bad_input")
    asm.mov_imm64(1, 100_000)
    asm.cmp(26, 1)
    asm.b_cond("hi", "_err_bad_input")
    asm.label("_b_ok")
    asm.str(26, 19, S_B)

    # kernel_id in {0, 1, 2}
    asm.ldr(27, 20, 0x30)
    asm.cmp_imm(27, 2)
    asm.b_cond("hi", "_err_bad_input")
    asm.str(27, 19, S_KERNEL)

    # seed
    asm.ldr(0, 20, 0x38)
    asm.str(0, 19, S_SEED)

    # flags must be 0
    asm.ldr(0, 20, 0x78)
    asm.cbnz(0, "_err_bad_input")

    # Validate file size >= 128 + N * 8
    asm.lsl_imm(0, 24, 3)
    asm.add_imm(0, 0, IN_HDR_BYTES)
    asm.cmp(21, 0)
    asm.b_cond("lo", "_err_bad_input")

    # Validate header FP64 fields: rho, h_G_ovr, h_f_ovr, b_grid_lo/hi, v_grid_lo/hi
    for hdr_off, st_off in [
        (0x40, S_RHO),
        (0x48, S_HG_OVR),
        (0x50, S_HF_OVR),
        (0x58, S_BGLO),
        (0x60, S_BGHI),
        (0x68, S_VGLO),
        (0x70, S_VGHI),
    ]:
        asm.ldr_d(0, 20, hdr_off)
        _emit_check_finite_d(asm, 0, "_err_bad_input")
        asm.str_d(0, 19, st_off)

    # rho >= 0, h_G_ovr >= 0, h_f_ovr >= 0, b_grid_lo >= 0, v_grid_lo >= 0
    for st_off in (S_RHO, S_HG_OVR, S_HF_OVR, S_BGLO, S_VGLO):
        asm.ldr_d(0, 19, st_off)
        asm.fcmp_d_zero(0)
        asm.b_cond("mi", "_err_bad_input")

    # If b_grid_hi > 0, require b_grid_hi > b_grid_lo (and b_grid_hi >= 0)
    asm.ldr_d(0, 19, S_BGHI)
    asm.fcmp_d_zero(0)
    asm.b_cond("mi", "_err_bad_input")
    asm.b_cond("eq", "_bg_chk_ok")
    asm.ldr_d(1, 19, S_BGLO)
    asm.fcmp_d(0, 1)
    asm.b_cond("le", "_err_bad_input")
    asm.label("_bg_chk_ok")

    asm.ldr_d(0, 19, S_VGHI)
    asm.fcmp_d_zero(0)
    asm.b_cond("mi", "_err_bad_input")
    asm.b_cond("eq", "_vg_chk_ok")
    asm.ldr_d(1, 19, S_VGLO)
    asm.fcmp_d(0, 1)
    asm.b_cond("le", "_err_bad_input")
    asm.label("_vg_chk_ok")

    # Scan ALL N bids for finiteness and non-negativity (bids >= 0)
    asm.add_imm(0, 20, IN_HDR_BYTES)
    asm.str(0, 19, S_BIDS_PTR)
    asm.movz(1, 0)
    asm.label("_chk_bids_loop")
    asm.cmp(1, 24)
    asm.b_cond("hs", "_chk_bids_ok")
    asm.ldr_d_reg_lsl3(0, 0, 1)
    _emit_check_finite_d(asm, 0, "_err_bad_input")
    asm.fcmp_d_zero(0)
    asm.b_cond("mi", "_err_bad_input")
    asm.add_imm(1, 1, 1)
    asm.b("_chk_bids_loop")
    asm.label("_chk_bids_ok")

    # ---------------- Workspace Allocation (OUTSIDE Compute Timer!) ----------------
    # Compute M_pad = (M + 1) & ~1, N_pad = (N + 1) & ~1
    asm.add_imm(0, 25, 1)
    asm.movn(1, 1)  # ~1 = 0xFFFFFFFFFFFFFFFE
    asm.and_reg(0, 0, 1)
    asm.str(0, 19, S_M_PAD)  # M_pad

    asm.add_imm(2, 24, 1)
    asm.and_reg(2, 2, 1)
    asm.str(2, 19, S_N_PAD)  # N_pad

    # Unconditional O(N^2) Stage-1 work cap (N <= 10,000 => N^2 <= 1e8 even when B == 0)
    asm.movz(3, 10_000)
    asm.cmp(24, 3)
    asm.b_cond("hi", "_err_oom")

    # Safety cap on bootstrap workspace when B >= 2: L*N <= 100_000_000 and M*B <= 100_000_000
    asm.cbz(26, "_ws_caps_ok")
    asm.mov_imm64(3, 100_000_000)
    asm.mul(4, 22, 24)  # L * N
    asm.cmp(4, 3)
    asm.b_cond("hi", "_err_oom")
    asm.mul(4, 25, 26)  # M * B
    asm.cmp(4, 3)
    asm.b_cond("hi", "_err_oom")
    asm.label("_ws_caps_ok")

    # Compute exact output bytes = 256 + (4*N + 19*M) * 8
    asm.lsl_imm(3, 24, 2)  # 4 * N
    asm.movz(4, 19)
    asm.madd(3, 25, 4, 3)  # 4*N + 19*M
    asm.lsl_imm(3, 3, 3)  # * 8
    asm.add_imm(3, 3, OUT_HDR_BYTES)
    asm.str(3, 19, S_OUT_BYTES)

    # Helper to bump-allocate inside workspace (x28 = cursor offset from ws_ptr)
    # First pass computes total bytes in x28!
    asm.movz(28, 0)

    def _bump_size(bytes_reg: int) -> None:
        # Align bytes_reg up to 16 bytes, add to x28
        asm.add_imm(bytes_reg, bytes_reg, 15)
        asm.movn(14, 15)
        asm.and_reg(bytes_reg, bytes_reg, 14)
        asm.add(28, 28, bytes_reg)

    # 1. out_buf: S_OUT_BYTES
    asm.ldr(10, 19, S_OUT_BYTES)
    _bump_size(10)
    # 2. sort_tmp: max(N_pad, B_pad) * 8
    asm.ldr(10, 19, S_N_PAD)
    asm.add_imm(11, 26, 1)
    asm.movn(14, 1)
    asm.and_reg(11, 11, 14)
    asm.cmp(10, 11)
    asm.csel(10, 10, 11, "hs")
    asm.lsl_imm(10, 10, 3)
    _bump_size(10)
    # 3. trim_idx, trim_auc, trim_b, trim_v, v_act, w_act: 6 * N_pad * 8
    asm.ldr(10, 19, S_N_PAD)
    asm.movz(11, 48)
    asm.mul(10, 10, 11)
    _bump_size(10)
    # 4. work_eval_pad: M_pad * 8
    asm.ldr(10, 19, S_M_PAD)
    asm.lsl_imm(10, 10, 3)
    _bump_size(10)

    # 5. Bootstrap buffers (only if B >= 2)
    asm.cbz(26, "_ws_no_boot_sz")
    # A_G_grid, A_g_grid: 2 * L * M_pad * 8
    asm.ldr(10, 19, S_M_PAD)
    asm.mul(10, 10, 22)
    asm.lsl_imm(10, 10, 4)  # * 16
    _bump_size(10)
    # A_G_trim, A_g_trim: 2 * L * N_pad * 8
    asm.ldr(10, 19, S_N_PAD)
    asm.mul(10, 10, 22)
    asm.lsl_imm(10, 10, 4)  # * 16
    _bump_size(10)
    # w_auc: L_pad * 8
    asm.add_imm(10, 22, 1)
    asm.movn(14, 1)
    asm.and_reg(10, 10, 14)
    asm.lsl_imm(10, 10, 3)
    _bump_size(10)
    # G_r_grid, g_r_grid, f_r_grid: 3 * M_pad * 8
    asm.ldr(10, 19, S_M_PAD)
    asm.movz(11, 24)
    asm.mul(10, 10, 11)
    _bump_size(10)
    # G_r_trim, g_r_trim: 2 * N_pad * 8
    asm.ldr(10, 19, S_N_PAD)
    asm.lsl_imm(10, 10, 4)
    _bump_size(10)
    # v_boot, f_boot: 2 separate 16-byte aligned allocations of M * B * 8 (matches Pass 2 for odd M * odd B)
    asm.mul(10, 25, 26)
    asm.lsl_imm(10, 10, 3)
    _bump_size(10)
    asm.add(28, 28, 10)
    # shade_boot, markup_boot, sup_t_v, sup_t_f: 4 * B_pad * 8
    asm.add_imm(10, 26, 1)
    asm.movn(14, 1)
    asm.and_reg(10, 10, 14)
    asm.lsl_imm(10, 10, 5)  # * 32
    _bump_size(10)
    asm.label("_ws_no_boot_sz")

    # Round total workspace up to 16 KiB page
    asm.movz(14, 0x3FFF)
    asm.add(28, 28, 14)
    asm.mov_imm64(14, ~0x3FFF)
    asm.and_reg(28, 28, 14)

    # SYS_mmap anonymous RW
    emit_mmap_anon(asm, size_reg=28, dst_reg=20, err_code=6)
    asm.str(20, 19, S_WS_PTR)

    # Second pass: assign aligned sub-pointers from x20 (cursor)
    def _assign_buf(st_off: int, bytes_reg: int) -> None:
        asm.str(20, 19, st_off)
        asm.add_imm(bytes_reg, bytes_reg, 15)
        asm.movn(14, 15)
        asm.and_reg(bytes_reg, bytes_reg, 14)
        asm.add(20, 20, bytes_reg)

    asm.ldr(10, 19, S_OUT_BYTES)
    _assign_buf(S_OUT_PTR, 10)

    asm.ldr(10, 19, S_N_PAD)
    asm.add_imm(11, 26, 1)
    asm.movn(14, 1)
    asm.and_reg(11, 11, 14)
    asm.cmp(10, 11)
    asm.csel(10, 10, 11, "hs")
    asm.lsl_imm(10, 10, 3)
    _assign_buf(S_SORT_TMP, 10)

    for st_off in (S_TRIM_IDX, S_TRIM_AUC, S_TRIM_B, S_TRIM_V, S_V_ACT, S_W_ACT):
        asm.ldr(10, 19, S_N_PAD)
        asm.lsl_imm(10, 10, 3)
        _assign_buf(st_off, 10)

    asm.ldr(10, 19, S_M_PAD)
    asm.lsl_imm(10, 10, 3)
    _assign_buf(S_WORK_EVAL_PAD, 10)

    asm.cbz(26, "_ws_assign_done")
    for st_off in (S_AG_GRID, S_Ag_GRID):
        asm.ldr(10, 19, S_M_PAD)
        asm.mul(10, 10, 22)
        asm.lsl_imm(10, 10, 3)
        _assign_buf(st_off, 10)
    for st_off in (S_AG_TRIM, S_Ag_TRIM):
        asm.ldr(10, 19, S_N_PAD)
        asm.mul(10, 10, 22)
        asm.lsl_imm(10, 10, 3)
        _assign_buf(st_off, 10)
    asm.add_imm(10, 22, 1)
    asm.movn(14, 1)
    asm.and_reg(10, 10, 14)
    asm.lsl_imm(10, 10, 3)
    _assign_buf(S_W_AUC, 10)
    for st_off in (S_GR_GRID, S_gr_GRID, S_FR_GRID):
        asm.ldr(10, 19, S_M_PAD)
        asm.lsl_imm(10, 10, 3)
        _assign_buf(st_off, 10)
    for st_off in (S_GR_TRIM, S_gr_TRIM):
        asm.ldr(10, 19, S_N_PAD)
        asm.lsl_imm(10, 10, 3)
        _assign_buf(st_off, 10)
    for st_off in (S_V_BOOT, S_F_BOOT):
        asm.mul(10, 25, 26)
        asm.lsl_imm(10, 10, 3)
        _assign_buf(st_off, 10)
    for st_off in (S_SHADE_BOOT, S_MARKUP_BOOT, S_SUP_T_V, S_SUP_T_F):
        asm.add_imm(10, 26, 1)
        asm.movn(14, 1)
        asm.and_reg(10, 10, 14)
        asm.lsl_imm(10, 10, 3)
        _assign_buf(st_off, 10)
    asm.label("_ws_assign_done")

    # Cache packed output sub-array pointers inside out_ptr + 256
    asm.ldr(20, 19, S_OUT_PTR)
    asm.add_imm(20, 20, OUT_HDR_BYTES)
    asm.lsl_imm(10, 24, 3)  # N * 8
    for st_off in (S_P_G_BID, S_P_g_BID, S_P_V_BID, S_P_TFLAG):
        asm.str(20, 19, st_off)
        asm.add(20, 20, 10)
    asm.lsl_imm(10, 25, 3)  # M * 8
    for st_off in (
        S_P_B_GRID,
        S_P_G_GRID,
        S_P_g_GRID,
        S_P_V_GRID_B,
        S_P_SHADE_GRID,
        S_P_V_PT_LO,
        S_P_V_PT_HI,
        S_P_V_UNIF_LO,
        S_P_V_UNIF_HI,
        S_P_V_SE,
        S_P_VAL_GRID,
        S_P_F_GRID,
        S_P_CDF_GRID,
        S_P_REV_GRID,
        S_P_F_PT_LO,
        S_P_F_PT_HI,
        S_P_F_UNIF_LO,
        S_P_F_UNIF_HI,
        S_P_F_SE,
    ):
        asm.str(20, 19, st_off)
        asm.add(20, 20, 10)

    # =========================================================================
    # START COMPUTE-ONLY TIMER (CNTVCT_EL0)
    # =========================================================================
    asm.isb()
    asm.mrs_cntvct_el0(0)
    asm.str(0, 19, S_T0)

    # Compute inv_Im1 = 1.0 / (I - 1)
    asm.sub_imm(0, 23, 1)
    asm.ucvtf_d_x(0, 0)
    asm.ldr_d_lit(1, "c_one")
    asm.fdiv_d(0, 1, 0)
    asm.str_d(0, 19, S_INV_IM1)

    # ---------------- STAGE 1: Bandwidth h_G, Trimming, G_hat, g_hat, v_hat ----------------
    # Always call _silverman_bw so sort_tmp has sorted bids -> b_min = sort_tmp[0], b_max = sort_tmp[N-1]
    asm.ldr(0, 19, S_BIDS_PTR)
    asm.mov(1, 24)
    asm.mov(2, 27)
    asm.ldr(3, 19, S_SORT_TMP)
    asm.bl("_silverman_bw")  # d0 = auto h_G
    asm.ldr_d(1, 19, S_HG_OVR)
    asm.fcmp_d_zero(1)
    asm.b_cond("le", "_use_auto_hg")
    asm.fmov_d(0, 1)
    asm.label("_use_auto_hg")
    # Guard finite and h_G > 1e-15
    _emit_check_finite_d(asm, 0, "_err_degen")
    asm.ldr_d_lit(2, "c_eps")
    asm.fcmp_d(0, 2)
    asm.b_cond("le", "_err_degen")
    asm.str_d(0, 19, S_H_G)
    asm.ldr_d_lit(3, "c_one")
    asm.fdiv_d(3, 3, 0)
    asm.str_d(3, 19, S_INV_HG)

    # Read b_min, b_max from sorted bids in sort_tmp
    asm.ldr(10, 19, S_SORT_TMP)
    asm.ldr_d(4, 10, 0)  # b_min
    asm.sub_imm(11, 24, 1)
    asm.ldr_d_reg_lsl3(5, 10, 11)  # b_max
    asm.fcmp_d(5, 4)
    asm.b_cond("le", "_err_degen")
    asm.str_d(4, 19, S_B_MIN)
    asm.str_d(5, 19, S_B_MAX)

    # trim_lo = b_min + rho * h_G, trim_hi = b_max - rho * h_G
    asm.ldr_d(6, 19, S_RHO)
    asm.fmul_d(6, 6, 0)  # delta = rho * h_G
    asm.fadd_d(4, 4, 6)  # trim_lo
    asm.fsub_d(5, 5, 6)  # trim_hi
    asm.fcmp_d(5, 4)
    asm.b_cond("le", "_err_degen")
    asm.str_d(4, 19, S_TRIM_LO)
    asm.str_d(5, 19, S_TRIM_HI)

    # Evaluate G_bid[0..N-1] and g_bid[0..N-1] using NEON KDE
    asm.ldr(0, 19, S_BIDS_PTR)
    asm.mov(1, 24)
    asm.mov(2, 0)
    asm.mov(3, 24)
    asm.movz(4, 0)  # unit weights
    asm.ldr(5, 19, S_P_g_BID)
    asm.ldr(6, 19, S_P_G_BID)
    asm.mov(7, 27)
    asm.ldr_d(0, 19, S_INV_HG)
    asm.ucvtf_d_x(2, 24)  # N
    asm.ldr_d_lit(1, "c_one")
    asm.fdiv_d(2, 1, 2)  # cdf_scale = 1/N
    asm.fmul_d(1, 2, 0)  # pdf_scale = 1/(N*h_G)
    asm.bl("_kde_grid_neon")

    # Apply boundary trimming, compute v_bid[j], collect trim_idx/trim_auc/trim_b/trim_v & means
    asm.ldr(10, 19, S_BIDS_PTR)
    asm.ldr(11, 19, S_P_G_BID)
    asm.ldr(12, 19, S_P_g_BID)
    asm.ldr(13, 19, S_P_V_BID)
    asm.ldr(14, 19, S_P_TFLAG)
    asm.ldr(15, 19, S_TRIM_IDX)
    asm.ldr(16, 19, S_TRIM_AUC)
    asm.ldr(17, 19, S_TRIM_B)
    asm.ldr(20, 19, S_TRIM_V)

    asm.ldr_d(8, 19, S_TRIM_LO)
    asm.ldr_d(9, 19, S_TRIM_HI)
    asm.ldr_d(10, 19, S_INV_IM1)
    asm.ldr_d_lit(11, "c_eps")
    asm.ldr_d_lit(12, "c_zero")  # sum_b
    asm.ldr_d_lit(13, "c_zero")  # sum_v
    asm.ldr_d_lit(14, "c_zero")  # sum_shade
    asm.ldr_d_lit(15, "c_zero")  # sum_markup

    asm.movz(0, 0)  # j = 0
    asm.movz(1, 0)  # n_trim = 0
    asm.movz(2, 0)  # cur_auc = 0
    asm.movz(3, 0)  # bidder_in_auc = 0
    asm.ldr_d_lit(6, "c_zero")
    asm.ldr_d_lit(7, "c_one")

    asm.label("_trim_loop")
    asm.cmp(0, 24)
    asm.b_cond("hs", "_trim_done")
    asm.ldr_d_reg_lsl3(0, 10, 0)  # d0 = b_j
    # Check trim_lo <= b_j <= trim_hi
    asm.fcmp_d(0, 8)
    asm.b_cond("mi", "_trim_out")
    asm.fcmp_d(0, 9)
    asm.b_cond("gt", "_trim_out")

    # Trimmed interior!
    asm.ldr_d_reg_lsl3(1, 11, 0)  # G_j
    asm.ldr_d_reg_lsl3(2, 12, 0)  # g_j
    asm.fcmp_d(2, 11)
    asm.b_cond("le", "_err_degen")
    asm.fmul_d(3, 1, 10)  # G_j / (I - 1)
    asm.fdiv_d(3, 3, 2)  # markup_abs = G_j / ((I - 1) * g_j)
    asm.fadd_d(4, 0, 3)  # v_j = b_j + markup_abs
    _emit_check_finite_d(asm, 4, "_err_degen", scratch=(4, 5, 6))
    asm.str_d_reg_lsl3(4, 13, 0)  # v_bid[j] = v_j
    asm.str_d_reg_lsl3(7, 14, 0)  # trim_flag[j] = 1.0

    # Record trimmed arrays
    asm.str_reg_lsl3(0, 15, 1)  # trim_idx[n_trim] = j
    asm.str_reg_lsl3(2, 16, 1)  # trim_auc[n_trim] = cur_auc
    asm.str_d_reg_lsl3(0, 17, 1)  # trim_b[n_trim] = b_j
    asm.str_d_reg_lsl3(4, 20, 1)  # trim_v[n_trim] = v_j

    asm.fadd_d(12, 12, 0)  # sum_b += b_j
    asm.fadd_d(13, 13, 4)  # sum_v += v_j
    # shading = (v_j - b_j) / v_j if v_j > 1e-15
    asm.fcmp_d(4, 11)
    asm.b_cond("le", "_trim_skip_sh")
    asm.fdiv_d(5, 3, 4)
    asm.fadd_d(14, 14, 5)
    asm.label("_trim_skip_sh")
    # markup = (v_j - b_j) / b_j if b_j > 1e-15
    asm.fcmp_d(0, 11)
    asm.b_cond("le", "_trim_skip_mk")
    asm.fdiv_d(5, 3, 0)
    asm.fadd_d(15, 15, 5)
    asm.label("_trim_skip_mk")
    asm.add_imm(1, 1, 1)  # n_trim++
    asm.b("_trim_next")

    asm.label("_trim_out")
    asm.str_d_reg_lsl3(6, 13, 0)  # v_bid[j] = 0.0
    asm.str_d_reg_lsl3(6, 14, 0)  # trim_flag[j] = 0.0

    asm.label("_trim_next")
    asm.add_imm(0, 0, 1)
    asm.add_imm(3, 3, 1)
    asm.cmp(3, 23)  # bidder_in_auc == I?
    asm.b_cond("lo", "_trim_loop")
    asm.movz(3, 0)
    asm.add_imm(2, 2, 1)
    asm.b("_trim_loop")

    asm.label("_trim_done")
    asm.cmp_imm(1, 4)
    asm.b_cond("lo", "_err_degen")
    asm.str(1, 19, S_N_TRIM)
    asm.add_imm(2, 1, 1)
    asm.movn(3, 1)
    asm.and_reg(2, 2, 3)
    asm.str(2, 19, S_N_TRIM_PAD)

    # Save means over trimmed sample
    asm.ucvtf_d_x(0, 1)
    asm.fdiv_d(12, 12, 0)
    asm.fdiv_d(13, 13, 0)
    asm.fdiv_d(14, 14, 0)
    asm.fdiv_d(15, 15, 0)
    asm.str_d(12, 19, S_MEAN_BID_T)
    asm.str_d(13, 19, S_MEAN_V_T)
    asm.str_d(14, 19, S_MEAN_SHADE)
    asm.str_d(15, 19, S_MEAN_MARKUP)

    # ---------------- Build Bid Evaluation Grid b_grid[0..M-1] ----------------
    asm.ldr_d(0, 19, S_BGHI)
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_bg_use_hdr")
    # Auto b_grid = [q05(trim_b), q95(trim_b)]
    asm.ldr(10, 19, S_TRIM_B)
    asm.ldr(11, 19, S_SORT_TMP)
    asm.ldr(12, 19, S_N_TRIM)
    asm.movz(4, 0)
    asm.label("_cp_tb")
    asm.cmp(4, 12)
    asm.b_cond("hs", "_cp_tb_done")
    asm.ldr_d_reg_lsl3(0, 10, 4)
    asm.str_d_reg_lsl3(0, 11, 4)
    asm.add_imm(4, 4, 1)
    asm.b("_cp_tb")
    asm.label("_cp_tb_done")
    asm.mov(0, 11)
    asm.mov(1, 12)
    asm.bl("_heapsort_f64")
    asm.ldr(0, 19, S_SORT_TMP)
    asm.ldr(1, 19, S_N_TRIM)
    asm.ldr_d_lit(0, "c_q05")
    asm.bl("_quantile_sorted")
    asm.str_d(0, 19, S_BGLO)
    asm.ldr(0, 19, S_SORT_TMP)
    asm.ldr(1, 19, S_N_TRIM)
    asm.ldr_d_lit(0, "c_q95")
    asm.bl("_quantile_sorted")
    asm.str_d(0, 19, S_BGHI)

    asm.label("_bg_use_hdr")
    asm.ldr_d(0, 19, S_BGLO)
    asm.ldr_d(1, 19, S_BGHI)
    asm.fcmp_d(1, 0)
    asm.b_cond("le", "_err_degen")
    asm.fsub_d(2, 1, 0)
    asm.sub_imm(3, 25, 1)
    asm.ucvtf_d_x(3, 3)
    asm.fdiv_d(2, 2, 3)  # step = (hi - lo) / (M - 1)
    _emit_check_finite_d(asm, 2, "_err_degen")
    asm.ldr(10, 19, S_P_B_GRID)
    asm.movz(4, 0)
    asm.label("_fill_bgrid")
    asm.cmp(4, 25)
    asm.b_cond("hs", "_fill_bgrid_done")
    asm.ucvtf_d_x(4, 4)
    asm.fmadd_d(5, 4, 2, 0)
    asm.str_d_reg_lsl3(5, 10, 4)
    asm.add_imm(4, 4, 1)
    asm.b("_fill_bgrid")
    asm.label("_fill_bgrid_done")

    # Evaluate G_grid, g_grid on b_grid[0..M-1]
    asm.ldr(0, 19, S_P_B_GRID)
    asm.mov(1, 25)
    asm.ldr(2, 19, S_BIDS_PTR)
    asm.mov(3, 24)
    asm.movz(4, 0)
    asm.ldr(5, 19, S_P_g_GRID)
    asm.ldr(6, 19, S_P_G_GRID)
    asm.mov(7, 27)
    asm.ldr_d(0, 19, S_INV_HG)
    asm.ucvtf_d_x(2, 24)
    asm.ldr_d_lit(1, "c_one")
    asm.fdiv_d(2, 1, 2)
    asm.fmul_d(1, 2, 0)
    asm.bl("_kde_grid_neon")

    # Compute v_grid_b[m] and shade_grid[m]
    asm.ldr(10, 19, S_P_B_GRID)
    asm.ldr(11, 19, S_P_G_GRID)
    asm.ldr(12, 19, S_P_g_GRID)
    asm.ldr(13, 19, S_P_V_GRID_B)
    asm.ldr(14, 19, S_P_SHADE_GRID)
    asm.ldr_d(8, 19, S_INV_IM1)
    asm.ldr_d_lit(9, "c_eps")
    asm.ldr_d_lit(10, "c_zero")
    asm.movz(0, 0)
    asm.label("_vgrid_loop")
    asm.cmp(0, 25)
    asm.b_cond("hs", "_vgrid_done")
    asm.ldr_d_reg_lsl3(0, 10, 0)  # b_m
    asm.ldr_d_reg_lsl3(1, 11, 0)  # G_m
    asm.ldr_d_reg_lsl3(2, 12, 0)  # g_m
    asm.fcmp_d(2, 9)
    asm.b_cond("le", "_err_degen")
    asm.fmul_d(3, 1, 8)
    asm.fdiv_d(3, 3, 2)  # v_m - b_m
    asm.fadd_d(4, 0, 3)  # v_m
    _emit_check_finite_d(asm, 4, "_err_degen", scratch=(4, 5, 6))
    asm.str_d_reg_lsl3(4, 13, 0)
    asm.fcmp_d(4, 9)
    asm.b_cond("le", "_vgrid_sh0")
    asm.fdiv_d(5, 3, 4)
    asm.b("_vgrid_sh_st")
    asm.label("_vgrid_sh0")
    asm.fmov_d(5, 10)
    asm.label("_vgrid_sh_st")
    asm.str_d_reg_lsl3(5, 14, 0)
    asm.add_imm(0, 0, 1)
    asm.b("_vgrid_loop")
    asm.label("_vgrid_done")

    # ---------------- STAGE 2: Valuation Density f_hat(v) & Myerson Optimal Reserve ----------------
    asm.ldr(0, 19, S_TRIM_V)
    asm.ldr(1, 19, S_N_TRIM)
    asm.mov(2, 27)
    asm.ldr(3, 19, S_SORT_TMP)
    asm.bl("_silverman_bw")  # d0 = auto h_f (also sorts trim_v in sort_tmp!)
    asm.ldr_d(1, 19, S_HF_OVR)
    asm.fcmp_d_zero(1)
    asm.b_cond("le", "_use_auto_hf")
    asm.fmov_d(0, 1)
    asm.label("_use_auto_hf")
    _emit_check_finite_d(asm, 0, "_err_degen")
    asm.ldr_d_lit(2, "c_eps")
    asm.fcmp_d(0, 2)
    asm.b_cond("le", "_err_degen")
    asm.str_d(0, 19, S_H_F)
    asm.ldr_d_lit(3, "c_one")
    asm.fdiv_d(3, 3, 0)
    asm.str_d(3, 19, S_INV_HF)

    # Auto val_grid = [0.0, q92(trim_v)] if v_grid_hi == 0
    asm.ldr_d(0, 19, S_VGHI)
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_vg_use_hdr")
    asm.ldr_d_lit(0, "c_zero")
    asm.str_d(0, 19, S_VGLO)
    asm.ldr(0, 19, S_SORT_TMP)
    asm.ldr(1, 19, S_N_TRIM)
    asm.ldr_d_lit(0, "c_q92")
    asm.bl("_quantile_sorted")
    asm.str_d(0, 19, S_VGHI)

    asm.label("_vg_use_hdr")
    asm.ldr_d(0, 19, S_VGLO)
    asm.ldr_d(1, 19, S_VGHI)
    asm.fcmp_d(1, 0)
    asm.b_cond("le", "_err_degen")
    asm.fsub_d(2, 1, 0)
    asm.sub_imm(3, 25, 1)
    asm.ucvtf_d_x(3, 3)
    asm.fdiv_d(2, 2, 3)  # dv
    _emit_check_finite_d(asm, 2, "_err_degen")
    asm.ldr(10, 19, S_P_VAL_GRID)
    asm.movz(4, 0)
    asm.label("_fill_vgrid")
    asm.cmp(4, 25)
    asm.b_cond("hs", "_fill_vgrid_done")
    asm.ucvtf_d_x(4, 4)
    asm.fmadd_d(5, 4, 2, 0)
    asm.str_d_reg_lsl3(5, 10, 4)
    asm.add_imm(4, 4, 1)
    asm.b("_fill_vgrid")
    asm.label("_fill_vgrid_done")

    # Stage-2 KDE f_grid[0..M-1] on val_grid from trim_v[0..N_trim-1]
    asm.ldr(0, 19, S_P_VAL_GRID)
    asm.mov(1, 25)
    asm.ldr(2, 19, S_TRIM_V)
    asm.ldr(3, 19, S_N_TRIM)
    asm.movz(4, 0)
    asm.ldr(5, 19, S_P_F_GRID)
    asm.movz(6, 0)  # skip CDF here, integrate f_grid via trapezoidal rule
    asm.mov(7, 27)
    asm.ldr_d(0, 19, S_INV_HF)
    asm.ucvtf_d_x(2, 3)  # N_trim
    asm.ldr_d_lit(1, "c_one")
    asm.fdiv_d(1, 1, 2)
    asm.fmul_d(1, 1, 0)  # 1 / (N_trim * h_f)
    asm.ldr_d_lit(2, "c_zero")
    asm.bl("_kde_grid_neon")

    # Cumulative trapezoidal integration of f_grid -> F_grid (normalized) + Myerson Revenue R(r)
    asm.ldr(10, 19, S_P_VAL_GRID)
    asm.ldr(11, 19, S_P_F_GRID)
    asm.ldr(12, 19, S_P_CDF_GRID)
    asm.ldr(13, 19, S_P_REV_GRID)
    # dv = val_grid[1] - val_grid[0]
    asm.ldr_d(0, 10, 0)
    asm.ldr_d(1, 10, 8)
    asm.fsub_d(8, 1, 0)  # d8 = dv
    asm.ldr_d_lit(9, "c_half")
    asm.fmul_d(9, 8, 9)  # d9 = 0.5 * dv
    asm.ldr_d_lit(10, "c_zero")
    asm.str_d(10, 12, 0)  # F[0] = 0.0
    asm.movz(0, 1)
    asm.label("_cdf_trap")
    asm.cmp(0, 25)
    asm.b_cond("hs", "_cdf_trap_done")
    asm.sub_imm(1, 0, 1)
    asm.ldr_d_reg_lsl3(2, 11, 1)  # f[m-1]
    asm.ldr_d_reg_lsl3(3, 11, 0)  # f[m]
    asm.fadd_d(2, 2, 3)
    asm.fmadd_d(10, 2, 9, 10)  # F_raw[m]
    asm.str_d_reg_lsl3(10, 12, 0)
    asm.add_imm(0, 0, 1)
    asm.b("_cdf_trap")
    asm.label("_cdf_trap_done")

    # Guard F_mass finite AND > 1e-15 (rejects +Inf overflow on extreme grids!)
    _emit_check_finite_d(asm, 10, "_err_degen", scratch=(4, 5, 6))
    asm.ldr_d_lit(11, "c_eps")
    asm.fcmp_d(10, 11)
    asm.b_cond("le", "_err_degen")
    asm.str_d(10, 19, S_F_MASS)
    asm.ldr_d_lit(11, "c_one")
    asm.fdiv_d(11, 11, 10)  # d11 = inv_mass = 1 / F_raw[M-1]

    # Normalize F_grid[m] /= F_mass
    asm.movz(0, 0)
    asm.label("_cdf_norm")
    asm.cmp(0, 25)
    asm.b_cond("hs", "_cdf_norm_done")
    asm.ldr_d_reg_lsl3(2, 12, 0)
    asm.fmul_d(2, 2, 11)
    _emit_check_finite_d(asm, 2, "_err_degen", scratch=(4, 5, 6))
    asm.str_d_reg_lsl3(2, 12, 0)
    asm.add_imm(0, 0, 1)
    asm.b("_cdf_norm")
    asm.label("_cdf_norm_done")

    # Expected Seller Revenue R(r_m) for r_m = val_grid[m]:
    # R(r_m) = I * r_m * F(r_m)^(I-1) * (1 - F(r_m))
    #        + integral_{r_m}^{v_max} I*(I-1) * v * F(v)^(I-2) * (1 - F(v)) * (f(v)/F_mass) dv
    # First store integrand[m] temporarily in work_eval_pad (M_pad * 8), then backward trapezoid!
    asm.ldr(14, 19, S_WORK_EVAL_PAD)
    asm.ucvtf_d_x(12, 23)  # d12 = I
    asm.sub_imm(1, 23, 1)
    asm.ucvtf_d_x(13, 1)  # d13 = I - 1
    asm.fmul_d(14, 12, 13)  # d14 = I * (I - 1)
    asm.ldr_d_lit(15, "c_one")
    asm.movz(0, 0)
    asm.label("_rev_integ")
    asm.cmp(0, 25)
    asm.b_cond("hs", "_rev_integ_done")
    asm.ldr_d_reg_lsl3(0, 10, 0)  # v
    asm.ldr_d_reg_lsl3(1, 12, 0)  # F
    asm.ldr_d_reg_lsl3(2, 11, 0)  # f
    asm.fmul_d(2, 2, 11)  # f_norm = f / F_mass
    asm.fsub_d(3, 15, 1)  # 1 - F
    # Compute F^(I-2) by simple loop (I <= 100)
    asm.fmov_d(4, 15)  # pow = 1.0
    asm.sub_imm(2, 23, 2)  # cnt = I - 2
    asm.label("_rev_pow")
    asm.cbz(2, "_rev_pow_done")
    asm.fmul_d(4, 4, 1)
    asm.sub_imm(2, 2, 1)
    asm.b("_rev_pow")
    asm.label("_rev_pow_done")
    asm.fmul_d(5, 14, 0)  # I*(I-1)*v
    asm.fmul_d(5, 5, 4)  # * F^(I-2)
    asm.fmul_d(5, 5, 3)  # * (1 - F)
    asm.fmul_d(5, 5, 2)  # * f_norm
    _emit_check_finite_d(asm, 5, "_err_degen", scratch=(4, 5, 6))
    asm.str_d_reg_lsl3(5, 14, 0)
    asm.add_imm(0, 0, 1)
    asm.b("_rev_integ")
    asm.label("_rev_integ_done")

    # Backward trapezoidal sum + term1 -> rev_grid[m], tracking argmax
    asm.sub_imm(0, 25, 1)  # m = M - 1 down to 0
    asm.ldr_d_lit(6, "c_zero")  # d6 = tail_integral
    asm.ldr_d_lit(7, "c_zero")  # d7 = best_rev (initialized at M-1)
    asm.mov(5, 0)  # x5 = best_m
    asm.label("_rev_back")
    asm.ldr_d_reg_lsl3(1, 10, 0)  # r = val_grid[m]
    asm.ldr_d_reg_lsl3(2, 12, 0)  # F(r)
    asm.fsub_d(3, 15, 2)  # 1 - F(r)
    # F(r)^(I-1)
    asm.fmov_d(4, 15)
    asm.sub_imm(2, 23, 1)
    asm.label("_rev_pow2")
    asm.cbz(2, "_rev_pow2_done")
    asm.fmul_d(4, 4, 2)
    asm.sub_imm(2, 2, 1)
    asm.b("_rev_pow2")
    asm.label("_rev_pow2_done")
    asm.fmul_d(5, 12, 1)  # I * r
    asm.fmul_d(5, 5, 4)  # * F^(I-1)
    asm.fmul_d(5, 5, 3)  # * (1 - F)
    asm.fadd_d(5, 5, 6)  # R(r_m) = term1 + tail
    _emit_check_finite_d(asm, 5, "_err_degen", scratch=(3, 4, 6))
    asm.str_d_reg_lsl3(5, 13, 0)

    # Track max R(r_m) (strictly ordered comparison; prefer lowest r on exact tie)
    asm.fcmp_d(5, 7)
    asm.b_cond("mi", "_rev_not_best")
    asm.fmov_d(7, 5)
    asm.mov(5, 0)
    asm.label("_rev_not_best")

    asm.cbz(0, "_rev_back_done")
    # Update tail += 0.5 * dv * (integ[m-1] + integ[m])
    asm.sub_imm(1, 0, 1)
    asm.ldr_d_reg_lsl3(2, 14, 0)
    asm.ldr_d_reg_lsl3(3, 14, 1)
    asm.fadd_d(2, 2, 3)
    asm.fmadd_d(6, 2, 9, 6)
    asm.mov(0, 1)
    asm.b("_rev_back")
    asm.label("_rev_back_done")

    asm.ldr_d(0, 13, 0)  # rev_no_reserve = rev_grid[0]
    asm.str_d(0, 19, S_REV_NO_RES)
    asm.ldr_d_reg_lsl3(1, 10, 5)  # opt_reserve = val_grid[best_m]
    asm.str_d(1, 19, S_OPT_RES)
    asm.str_d(7, 19, S_REV_OPT)

    # =========================================================================
    # AUCTION-CLUSTERED BOOTSTRAP (B == 0 skips; B >= 2 executes full NEON pass)
    # =========================================================================
    asm.cbnz(26, "_boot_start")

    # B == 0: copy point estimates into CI arrays and zero SE/sup_t
    asm.ldr_d(0, 19, S_MEAN_SHADE)
    asm.str_d(0, 19, S_SHADE_LO)
    asm.str_d(0, 19, S_SHADE_HI)
    asm.ldr_d(0, 19, S_MEAN_MARKUP)
    asm.str_d(0, 19, S_MARKUP_LO)
    asm.str_d(0, 19, S_MARKUP_HI)
    asm.ldr_d_lit(0, "c_zero")
    asm.str_d(0, 19, S_SUP_CRIT_V)
    asm.str_d(0, 19, S_SUP_CRIT_F)
    asm.ldr(10, 19, S_P_V_GRID_B)
    asm.ldr(11, 19, S_P_F_GRID)
    asm.movz(1, 0)
    asm.label("_noboot_cp")
    asm.cmp(1, 25)
    asm.b_cond("hs", "_compute_done")
    asm.ldr_d_reg_lsl3(2, 10, 1)
    asm.ldr_d_reg_lsl3(3, 11, 1)
    for st_off in (S_P_V_PT_LO, S_P_V_PT_HI, S_P_V_UNIF_LO, S_P_V_UNIF_HI):
        asm.ldr(12, 19, st_off)
        asm.str_d_reg_lsl3(2, 12, 1)
    for st_off in (S_P_F_PT_LO, S_P_F_PT_HI, S_P_F_UNIF_LO, S_P_F_UNIF_HI):
        asm.ldr(12, 19, st_off)
        asm.str_d_reg_lsl3(3, 12, 1)
    asm.ldr(12, 19, S_P_V_SE)
    asm.str_d_reg_lsl3(0, 12, 1)
    asm.ldr(12, 19, S_P_F_SE)
    asm.str_d_reg_lsl3(0, 12, 1)
    asm.add_imm(1, 1, 1)
    asm.b("_noboot_cp")

    # ---------------- Precompute Auction Contribution Matrices A_G, A_g ----------------
    asm.label("_boot_start")
    # For each auction l = 0..L-1:
    #   A_G_grid[l, 0..M-1], A_g_grid[l, 0..M-1] from bids[l*I .. (l+1)*I-1]
    #   A_G_trim[l, 0..N_trim-1], A_g_trim[l, 0..N_trim-1] from bids[l*I .. (l+1)*I-1]
    # (Zero trailing pad element if M or N_trim is odd so 16B NEON AXPY stays clean!)
    asm.movz(20, 0)  # l = 0
    asm.label("_precomp_auc")
    asm.cmp(20, 22)
    asm.b_cond("hs", "_precomp_done")

    # auc_bids_ptr = bids_ptr + l * I * 8 -> x21
    asm.mul(21, 20, 23)
    asm.lsl_imm(21, 21, 3)
    asm.ldr(0, 19, S_BIDS_PTR)
    asm.add(21, 0, 21)

    # Row pointers for grid: A_G_grid + l * M_pad * 8, A_g_grid + l * M_pad * 8
    asm.ldr(10, 19, S_M_PAD)
    asm.mul(11, 20, 10)
    asm.lsl_imm(11, 11, 3)
    asm.ldr(5, 19, S_Ag_GRID)
    asm.add(5, 5, 11)
    asm.ldr(6, 19, S_AG_GRID)
    asm.add(6, 6, 11)
    # Zero last slot of padded row if M != M_pad
    asm.ldr_d_lit(0, "c_zero")
    asm.sub_imm(12, 10, 1)
    asm.str_d_reg_lsl3(0, 5, 12)
    asm.str_d_reg_lsl3(0, 6, 12)

    asm.ldr(0, 19, S_P_B_GRID)
    asm.mov(1, 25)
    asm.mov(2, 21)
    asm.mov(3, 23)  # I bids in auction l
    asm.movz(4, 0)
    asm.mov(7, 27)
    asm.ldr_d(0, 19, S_INV_HG)
    asm.ucvtf_d_x(2, 24)  # N
    asm.ldr_d_lit(1, "c_one")
    asm.fdiv_d(2, 1, 2)  # cdf_scale = 1/N
    asm.fmul_d(1, 2, 0)  # pdf_scale = 1/(N*h_G)
    asm.bl("_kde_grid_neon")

    # Row pointers for trimmed bids: A_G_trim + l * N_trim_pad * 8, A_g_trim + l * N_trim_pad * 8
    asm.ldr(10, 19, S_N_TRIM_PAD)
    asm.mul(11, 20, 10)
    asm.lsl_imm(11, 11, 3)
    asm.ldr(5, 19, S_Ag_TRIM)
    asm.add(5, 5, 11)
    asm.ldr(6, 19, S_AG_TRIM)
    asm.add(6, 6, 11)
    asm.ldr_d_lit(0, "c_zero")
    asm.sub_imm(12, 10, 1)
    asm.str_d_reg_lsl3(0, 5, 12)
    asm.str_d_reg_lsl3(0, 6, 12)

    asm.ldr(0, 19, S_TRIM_B)
    asm.ldr(1, 19, S_N_TRIM)
    asm.mov(2, 21)
    asm.mov(3, 23)
    asm.movz(4, 0)
    asm.mov(7, 27)
    asm.ldr_d(0, 19, S_INV_HG)
    asm.ucvtf_d_x(2, 24)
    asm.ldr_d_lit(1, "c_one")
    asm.fdiv_d(2, 1, 2)
    asm.fmul_d(1, 2, 0)
    asm.bl("_kde_grid_neon")

    asm.add_imm(20, 20, 1)
    asm.b("_precomp_auc")
    asm.label("_precomp_done")

    # ---------------- Main Bootstrap Loop r = 0..B-1 ----------------
    # Keep PRNG state in x28, replication index r in x20!
    asm.ldr(28, 19, S_SEED)
    asm.movz(20, 0)
    asm.label("_boot_rep")
    asm.cmp(20, 26)
    asm.b_cond("hs", "_boot_reps_done")

    # Zero w_auc[0..L-1]
    asm.ldr(10, 19, S_W_AUC)
    asm.movz(0, 0)
    asm.movz(1, 0)
    asm.label("_zero_w")
    asm.cmp(0, 22)
    asm.b_cond("hs", "_zero_w_done")
    asm.str_reg_lsl3(1, 10, 0)
    asm.add_imm(0, 0, 1)
    asm.b("_zero_w")
    asm.label("_zero_w_done")

    # Draw L auctions with replacement via SplitMix64
    asm.mov_imm64(11, 0x9E3779B97F4A7C15)
    asm.mov_imm64(12, 0xBF58476D1CE4E5B9)
    asm.mov_imm64(13, 0x94D049BB133111EB)
    asm.movz(0, 0)
    asm.label("_draw_auc")
    asm.cmp(0, 22)
    asm.b_cond("hs", "_draw_auc_done")
    asm.add(28, 28, 11)
    asm.mov(1, 28)
    asm.eor_reg_lsr(1, 1, 1, 30)
    asm.mul(1, 1, 12)
    asm.eor_reg_lsr(1, 1, 1, 27)
    asm.mul(1, 1, 13)
    asm.eor_reg_lsr(1, 1, 1, 31)
    # idx = z % L
    asm.udiv(2, 1, 22)
    asm.msub(3, 2, 22, 1)
    asm.ldr_reg_lsl3(4, 10, 3)
    asm.add_imm(4, 4, 1)
    asm.str_reg_lsl3(4, 10, 3)
    asm.add_imm(0, 0, 1)
    asm.b("_draw_auc")
    asm.label("_draw_auc_done")

    # Zero G_r_grid, g_r_grid, G_r_trim, g_r_trim using NEON
    asm.ldr(0, 19, S_GR_GRID)
    asm.ldr(1, 19, S_M_PAD)
    asm.bl("_zero_neon")
    asm.ldr(0, 19, S_gr_GRID)
    asm.ldr(1, 19, S_M_PAD)
    asm.bl("_zero_neon")
    asm.ldr(0, 19, S_GR_TRIM)
    asm.ldr(1, 19, S_N_TRIM_PAD)
    asm.bl("_zero_neon")
    asm.ldr(0, 19, S_gr_TRIM)
    asm.ldr(1, 19, S_N_TRIM_PAD)
    asm.bl("_zero_neon")

    # Weighted NEON AXPY accumulation across active auctions l = 0..L-1
    asm.movz(21, 0)  # l = 0
    asm.label("_boot_axpy_auc")
    asm.cmp(21, 22)
    asm.b_cond("hs", "_boot_axpy_done")
    asm.ldr(10, 19, S_W_AUC)
    asm.ldr_reg_lsl3(11, 10, 21)
    asm.cbz(11, "_boot_axpy_next")
    asm.ucvtf_d_x(8, 11)  # d8 = (double)w_l

    # Grid rows
    asm.ldr(2, 19, S_M_PAD)
    asm.mul(12, 21, 2)
    asm.lsl_imm(12, 12, 3)
    asm.ldr(0, 19, S_GR_GRID)
    asm.ldr(1, 19, S_AG_GRID)
    asm.add(1, 1, 12)
    asm.fmov_d(0, 8)
    asm.bl("_axpy_neon")

    asm.ldr(2, 19, S_M_PAD)
    asm.mul(12, 21, 2)
    asm.lsl_imm(12, 12, 3)
    asm.ldr(0, 19, S_gr_GRID)
    asm.ldr(1, 19, S_Ag_GRID)
    asm.add(1, 1, 12)
    asm.fmov_d(0, 8)
    asm.bl("_axpy_neon")

    # Trimmed bid rows
    asm.ldr(2, 19, S_N_TRIM_PAD)
    asm.mul(12, 21, 2)
    asm.lsl_imm(12, 12, 3)
    asm.ldr(0, 19, S_GR_TRIM)
    asm.ldr(1, 19, S_AG_TRIM)
    asm.add(1, 1, 12)
    asm.fmov_d(0, 8)
    asm.bl("_axpy_neon")

    asm.ldr(2, 19, S_N_TRIM_PAD)
    asm.mul(12, 21, 2)
    asm.lsl_imm(12, 12, 3)
    asm.ldr(0, 19, S_gr_TRIM)
    asm.ldr(1, 19, S_Ag_TRIM)
    asm.add(1, 1, 12)
    asm.fmov_d(0, 8)
    asm.bl("_axpy_neon")

    asm.label("_boot_axpy_next")
    asm.add_imm(21, 21, 1)
    asm.b("_boot_axpy_auc")
    asm.label("_boot_axpy_done")

    # Compute v_r_grid[m] -> v_boot[m * B + r]
    asm.ldr(10, 19, S_P_B_GRID)
    asm.ldr(11, 19, S_GR_GRID)
    asm.ldr(12, 19, S_gr_GRID)
    asm.ldr(13, 19, S_P_V_GRID_B)
    asm.ldr(14, 19, S_V_BOOT)
    asm.ldr_d(8, 19, S_INV_IM1)
    asm.ldr_d_lit(9, "c_eps")
    asm.movz(0, 0)  # m = 0
    asm.label("_boot_vg_loop")
    asm.cmp(0, 25)
    asm.b_cond("hs", "_boot_vg_done")
    asm.ldr_d_reg_lsl3(2, 12, 0)  # g_r
    asm.fcmp_d(2, 9)
    asm.b_cond("le", "_boot_vg_fb")
    asm.ldr_d_reg_lsl3(0, 10, 0)  # b_m
    asm.ldr_d_reg_lsl3(1, 11, 0)  # G_r
    asm.fmul_d(1, 1, 8)
    asm.fdiv_d(1, 1, 2)
    asm.fadd_d(0, 0, 1)
    asm.b("_boot_vg_st")
    asm.label("_boot_vg_fb")
    asm.ldr_d_reg_lsl3(0, 13, 0)  # fallback to point estimate if sparse draw has g_r <= 1e-15
    asm.label("_boot_vg_st")
    asm.madd(1, 0, 26, 20)  # idx = m * B + r
    asm.str_d_reg_lsl3(0, 14, 1)
    asm.add_imm(0, 0, 1)
    asm.b("_boot_vg_loop")
    asm.label("_boot_vg_done")

    # Compact active trimmed pseudo-values into (v_act, w_act) + compute mean_shade_r, mean_markup_r
    asm.ldr(10, 19, S_TRIM_B)
    asm.ldr(11, 19, S_TRIM_AUC)
    asm.ldr(12, 19, S_W_AUC)
    asm.ldr(13, 19, S_GR_TRIM)
    asm.ldr(14, 19, S_gr_TRIM)
    asm.ldr(15, 19, S_V_ACT)
    asm.ldr(16, 19, S_W_ACT)
    asm.ldr(17, 19, S_N_TRIM)

    asm.ldr_d(8, 19, S_INV_IM1)
    asm.ldr_d_lit(9, "c_eps")
    asm.ldr_d_lit(10, "c_zero")  # W_T (total active trimmed weight)
    asm.ldr_d_lit(11, "c_zero")  # sum_shade
    asm.ldr_d_lit(12, "c_zero")  # sum_markup

    asm.movz(0, 0)  # j = 0
    asm.movz(1, 0)  # n_act = 0
    asm.label("_boot_trim_loop")
    asm.cmp(0, 17)
    asm.b_cond("hs", "_boot_trim_done")
    asm.ldr_reg_lsl3(2, 11, 0)  # auc_l = trim_auc[j]
    asm.ldr_reg_lsl3(3, 12, 2)  # w = w_auc[auc_l]
    asm.cbz(3, "_boot_trim_next")
    asm.ldr_d_reg_lsl3(2, 14, 0)  # g_r
    asm.fcmp_d(2, 9)
    asm.b_cond("le", "_boot_trim_next")
    asm.ldr_d_reg_lsl3(0, 10, 0)  # b_j
    asm.ldr_d_reg_lsl3(1, 13, 0)  # G_r
    asm.fmul_d(3, 1, 8)
    asm.fdiv_d(3, 3, 2)  # v - b
    asm.fadd_d(4, 0, 3)  # v_j
    asm.ucvtf_d_x(5, 3)  # d5 = (double)w
    asm.str_d_reg_lsl3(4, 15, 1)  # v_act[n_act] = v_j
    asm.str_d_reg_lsl3(5, 16, 1)  # w_act[n_act] = w
    asm.add_imm(1, 1, 1)
    asm.fadd_d(10, 10, 5)  # W_T += w
    asm.fcmp_d(4, 9)
    asm.b_cond("le", "_bt_skip_sh")
    asm.fdiv_d(6, 3, 4)
    asm.fmadd_d(11, 5, 6, 11)
    asm.label("_bt_skip_sh")
    asm.fcmp_d(0, 9)
    asm.b_cond("le", "_boot_trim_next")
    asm.fdiv_d(6, 3, 0)
    asm.fmadd_d(12, 5, 6, 12)
    asm.label("_boot_trim_next")
    asm.add_imm(0, 0, 1)
    asm.b("_boot_trim_loop")
    asm.label("_boot_trim_done")

    # Save shade_boot[r] and markup_boot[r], and run Stage-2 NEON KDE
    asm.cbz(1, "_boot_f_fallback")
    asm.fdiv_d(11, 11, 10)
    asm.fdiv_d(12, 12, 10)
    asm.ldr(10, 19, S_SHADE_BOOT)
    asm.str_d_reg_lsl3(11, 10, 20)
    asm.ldr(10, 19, S_MARKUP_BOOT)
    asm.str_d_reg_lsl3(12, 10, 20)

    # Stage-2 8-wide register-tiled NEON KDE: val_grid -> f_r_grid
    asm.ldr(0, 19, S_P_VAL_GRID)
    asm.mov(3, 1)  # N_data = n_act (save before clobbering x1!)
    asm.mov(1, 25)  # M_eval = M
    asm.ldr(2, 19, S_V_ACT)
    asm.ldr(4, 19, S_W_ACT)
    asm.ldr(5, 19, S_FR_GRID)
    asm.movz(6, 0)  # no CDF -> unlocks 8-wide register-tiled NEON!
    asm.mov(7, 27)
    asm.ldr_d(0, 19, S_INV_HF)
    asm.fdiv_d(1, 0, 10)  # norm_scale = inv_h_f / W_T
    asm.ldr_d_lit(2, "c_zero")
    asm.bl("_kde_grid_neon")

    # Scatter f_r_grid[m] -> f_boot[m * B + r]
    asm.ldr(10, 19, S_FR_GRID)
    asm.ldr(11, 19, S_F_BOOT)
    asm.movz(0, 0)
    asm.label("_boot_fg_sc")
    asm.cmp(0, 25)
    asm.b_cond("hs", "_boot_rep_next")
    asm.ldr_d_reg_lsl3(0, 10, 0)
    asm.madd(1, 0, 26, 20)
    asm.str_d_reg_lsl3(0, 11, 1)
    asm.add_imm(0, 0, 1)
    asm.b("_boot_fg_sc")

    asm.label("_boot_f_fallback")
    asm.ldr_d(0, 19, S_MEAN_SHADE)
    asm.ldr(10, 19, S_SHADE_BOOT)
    asm.str_d_reg_lsl3(0, 10, 20)
    asm.ldr_d(0, 19, S_MEAN_MARKUP)
    asm.ldr(10, 19, S_MARKUP_BOOT)
    asm.str_d_reg_lsl3(0, 10, 20)
    asm.ldr(10, 19, S_P_F_GRID)
    asm.ldr(11, 19, S_F_BOOT)
    asm.movz(0, 0)
    asm.label("_boot_fg_fb")
    asm.cmp(0, 25)
    asm.b_cond("hs", "_boot_rep_next")
    asm.ldr_d_reg_lsl3(0, 10, 0)
    asm.madd(1, 0, 26, 20)
    asm.str_d_reg_lsl3(0, 11, 1)
    asm.add_imm(0, 0, 1)
    asm.b("_boot_fg_fb")

    asm.label("_boot_rep_next")
    asm.add_imm(20, 20, 1)
    asm.b("_boot_rep")
    asm.label("_boot_reps_done")

    # ---------------- Post-Bootstrap SE, Sup-t Uniform & Pointwise 95% Bands ----------------
    # Zero sup_t_v[0..B_pad-1], sup_t_f[0..B_pad-1]
    asm.add_imm(21, 26, 1)
    asm.movn(14, 1)
    asm.and_reg(21, 21, 14)  # x21 = B_pad
    asm.ldr(0, 19, S_SUP_T_V)
    asm.mov(1, 21)
    asm.bl("_zero_neon")
    asm.ldr(0, 19, S_SUP_T_F)
    asm.mov(1, 21)
    asm.bl("_zero_neon")

    # Pass 1: for each grid point m = 0..M-1, compute v_se[m], f_se[m], update sup_t_v[r], sup_t_f[r]
    asm.movz(20, 0)  # m = 0
    asm.label("_post_se_loop")
    asm.cmp(20, 25)
    asm.b_cond("hs", "_post_se_done")

    # v_se[m]
    asm.mul(10, 20, 26)
    asm.lsl_imm(10, 10, 3)
    asm.ldr(0, 19, S_V_BOOT)
    asm.add(0, 0, 10)  # x0 = &v_boot[m * B]
    asm.mov(1, 26)
    asm.bl("_sample_se")  # d0 = v_se[m]
    asm.ldr(11, 19, S_P_V_SE)
    asm.str_d_reg_lsl3(0, 11, 20)

    # Update sup_t_v[0..B-1] if v_se[m] > 1e-12 (vectorized 2-wide NEON + tail!)
    asm.ldr_d_lit(1, "c_se_eps")
    asm.fcmp_d(0, 1)
    asm.b_cond("le", "_post_f_se")
    asm.ldr_d_lit(2, "c_one")
    asm.fdiv_d(2, 2, 0)  # d2 = inv_se
    asm.dup_2d_elem0(2, 2)  # v2 = inv_se
    asm.ldr(11, 19, S_P_V_GRID_B)
    asm.ldr_d_reg_lsl3(3, 11, 20)
    asm.dup_2d_elem0(3, 3)  # v3 = v_hat[m]
    asm.ldr(12, 19, S_V_BOOT)
    asm.add(12, 12, 10)  # &v_boot[m * B]
    asm.ldr(13, 19, S_SUP_T_V)
    asm.movz(4, 0)
    asm.label("_supt_v_vec")
    asm.add_imm(5, 4, 2)
    asm.cmp(5, 26)
    asm.b_cond("hi", "_supt_v_tail")
    asm.add(6, 12, 4, shift_lsl=3)
    asm.add(7, 13, 4, shift_lsl=3)
    asm.ldr_q(0, 6, 0)
    asm.ldr_q(1, 7, 0)
    asm.fsub_2d(0, 0, 3)
    asm.fabs_2d(0, 0)
    asm.fmul_2d(0, 0, 2)
    asm.fmax_2d(1, 1, 0)  # NaN-propagating fmax.2d!
    asm.str_q(1, 7, 0)
    asm.add_imm(4, 4, 2)
    asm.b("_supt_v_vec")
    asm.label("_supt_v_tail")
    asm.cmp(4, 26)
    asm.b_cond("hs", "_post_f_se")
    asm.ldr_d_reg_lsl3(0, 12, 4)
    asm.ldr_d_reg_lsl3(1, 13, 4)
    asm.fsub_d(0, 0, 3)
    asm.fabs_d(0, 0)
    asm.fmul_d(0, 0, 2)
    asm.fmax_d(1, 1, 0)
    asm.str_d_reg_lsl3(1, 13, 4)

    asm.label("_post_f_se")
    asm.mul(10, 20, 26)
    asm.lsl_imm(10, 10, 3)
    asm.ldr(0, 19, S_F_BOOT)
    asm.add(0, 0, 10)
    asm.mov(1, 26)
    asm.bl("_sample_se")
    asm.ldr(11, 19, S_P_F_SE)
    asm.str_d_reg_lsl3(0, 11, 20)

    asm.ldr_d_lit(1, "c_se_eps")
    asm.fcmp_d(0, 1)
    asm.b_cond("le", "_post_se_next")
    asm.ldr_d_lit(2, "c_one")
    asm.fdiv_d(2, 2, 0)
    asm.dup_2d_elem0(2, 2)
    asm.ldr(11, 19, S_P_F_GRID)
    asm.ldr_d_reg_lsl3(3, 11, 20)
    asm.dup_2d_elem0(3, 3)
    asm.ldr(12, 19, S_F_BOOT)
    asm.add(12, 12, 10)
    asm.ldr(13, 19, S_SUP_T_F)
    asm.movz(4, 0)
    asm.label("_supt_f_vec")
    asm.add_imm(5, 4, 2)
    asm.cmp(5, 26)
    asm.b_cond("hi", "_supt_f_tail")
    asm.add(6, 12, 4, shift_lsl=3)
    asm.add(7, 13, 4, shift_lsl=3)
    asm.ldr_q(0, 6, 0)
    asm.ldr_q(1, 7, 0)
    asm.fsub_2d(0, 0, 3)
    asm.fabs_2d(0, 0)
    asm.fmul_2d(0, 0, 2)
    asm.fmax_2d(1, 1, 0)
    asm.str_q(1, 7, 0)
    asm.add_imm(4, 4, 2)
    asm.b("_supt_f_vec")
    asm.label("_supt_f_tail")
    asm.cmp(4, 26)
    asm.b_cond("hs", "_post_se_next")
    asm.ldr_d_reg_lsl3(0, 12, 4)
    asm.ldr_d_reg_lsl3(1, 13, 4)
    asm.fsub_d(0, 0, 3)
    asm.fabs_d(0, 0)
    asm.fmul_d(0, 0, 2)
    asm.fmax_d(1, 1, 0)
    asm.str_d_reg_lsl3(1, 13, 4)

    asm.label("_post_se_next")
    asm.add_imm(20, 20, 1)
    asm.b("_post_se_loop")
    asm.label("_post_se_done")

    # Sort sup_t_v, sup_t_f -> 0.95 critical values
    asm.ldr(0, 19, S_SUP_T_V)
    asm.mov(1, 26)
    asm.bl("_heapsort_f64")
    asm.ldr(0, 19, S_SUP_T_V)
    asm.mov(1, 26)
    asm.ldr_d_lit(0, "c_q95")
    asm.bl("_quantile_sorted")
    asm.str_d(0, 19, S_SUP_CRIT_V)

    asm.ldr(0, 19, S_SUP_T_F)
    asm.mov(1, 26)
    asm.bl("_heapsort_f64")
    asm.ldr(0, 19, S_SUP_T_F)
    asm.mov(1, 26)
    asm.ldr_d_lit(0, "c_q95")
    asm.bl("_quantile_sorted")
    asm.str_d(0, 19, S_SUP_CRIT_F)

    # Sort shade_boot and markup_boot -> 0.025 and 0.975 CIs
    asm.ldr(0, 19, S_SHADE_BOOT)
    asm.mov(1, 26)
    asm.bl("_heapsort_f64")
    asm.ldr(0, 19, S_SHADE_BOOT)
    asm.mov(1, 26)
    asm.ldr_d_lit(0, "c_q025")
    asm.bl("_quantile_sorted")
    asm.str_d(0, 19, S_SHADE_LO)
    asm.ldr(0, 19, S_SHADE_BOOT)
    asm.mov(1, 26)
    asm.ldr_d_lit(0, "c_q975")
    asm.bl("_quantile_sorted")
    asm.str_d(0, 19, S_SHADE_HI)

    asm.ldr(0, 19, S_MARKUP_BOOT)
    asm.mov(1, 26)
    asm.bl("_heapsort_f64")
    asm.ldr(0, 19, S_MARKUP_BOOT)
    asm.mov(1, 26)
    asm.ldr_d_lit(0, "c_q025")
    asm.bl("_quantile_sorted")
    asm.str_d(0, 19, S_MARKUP_LO)
    asm.ldr(0, 19, S_MARKUP_BOOT)
    asm.mov(1, 26)
    asm.ldr_d_lit(0, "c_q975")
    asm.bl("_quantile_sorted")
    asm.str_d(0, 19, S_MARKUP_HI)

    # Pass 2: Uniform bands + in-place sort of each grid row for Pointwise 95% bands
    asm.movz(20, 0)
    asm.label("_post_q_loop")
    asm.cmp(20, 25)
    asm.b_cond("hs", "_compute_done")

    # Uniform v band: v_hat[m] +/- crit_v * v_se[m]
    asm.ldr(10, 19, S_P_V_GRID_B)
    asm.ldr_d_reg_lsl3(0, 10, 20)
    asm.ldr(10, 19, S_P_V_SE)
    asm.ldr_d_reg_lsl3(1, 10, 20)
    asm.ldr_d(2, 19, S_SUP_CRIT_V)
    asm.fmul_d(1, 1, 2)
    asm.fsub_d(3, 0, 1)
    asm.fadd_d(4, 0, 1)
    asm.ldr(10, 19, S_P_V_UNIF_LO)
    asm.str_d_reg_lsl3(3, 10, 20)
    asm.ldr(10, 19, S_P_V_UNIF_HI)
    asm.str_d_reg_lsl3(4, 10, 20)

    # Uniform f band: max(0, f_hat[m] - crit_f * f_se[m]) .. f_hat[m] + crit_f * f_se[m]
    asm.ldr(10, 19, S_P_F_GRID)
    asm.ldr_d_reg_lsl3(0, 10, 20)
    asm.ldr(10, 19, S_P_F_SE)
    asm.ldr_d_reg_lsl3(1, 10, 20)
    asm.ldr_d(2, 19, S_SUP_CRIT_F)
    asm.fmul_d(1, 1, 2)
    asm.fsub_d(3, 0, 1)
    asm.ldr_d_lit(5, "c_zero")
    asm.fmax_d(3, 3, 5)
    asm.fadd_d(4, 0, 1)
    asm.ldr(10, 19, S_P_F_UNIF_LO)
    asm.str_d_reg_lsl3(3, 10, 20)
    asm.ldr(10, 19, S_P_F_UNIF_HI)
    asm.str_d_reg_lsl3(4, 10, 20)

    # Pointwise v_boot[m*B .. (m+1)*B-1]
    asm.mul(21, 20, 26)
    asm.lsl_imm(21, 21, 3)
    asm.ldr(0, 19, S_V_BOOT)
    asm.add(0, 0, 21)
    asm.mov(1, 26)
    asm.bl("_heapsort_f64")
    asm.ldr(0, 19, S_V_BOOT)
    asm.add(0, 0, 21)
    asm.mov(1, 26)
    asm.ldr_d_lit(0, "c_q025")
    asm.bl("_quantile_sorted")
    asm.ldr(10, 19, S_P_V_PT_LO)
    asm.str_d_reg_lsl3(0, 10, 20)
    asm.ldr(0, 19, S_V_BOOT)
    asm.add(0, 0, 21)
    asm.mov(1, 26)
    asm.ldr_d_lit(0, "c_q975")
    asm.bl("_quantile_sorted")
    asm.ldr(10, 19, S_P_V_PT_HI)
    asm.str_d_reg_lsl3(0, 10, 20)

    # Pointwise f_boot[m*B .. (m+1)*B-1]
    asm.ldr(0, 19, S_F_BOOT)
    asm.add(0, 0, 21)
    asm.mov(1, 26)
    asm.bl("_heapsort_f64")
    asm.ldr(0, 19, S_F_BOOT)
    asm.add(0, 0, 21)
    asm.mov(1, 26)
    asm.ldr_d_lit(0, "c_q025")
    asm.bl("_quantile_sorted")
    asm.ldr(10, 19, S_P_F_PT_LO)
    asm.str_d_reg_lsl3(0, 10, 20)
    asm.ldr(0, 19, S_F_BOOT)
    asm.add(0, 0, 21)
    asm.mov(1, 26)
    asm.ldr_d_lit(0, "c_q975")
    asm.bl("_quantile_sorted")
    asm.ldr(10, 19, S_P_F_PT_HI)
    asm.str_d_reg_lsl3(0, 10, 20)

    asm.add_imm(20, 20, 1)
    asm.b("_post_q_loop")

    # =========================================================================
    # STOP COMPUTE-ONLY TIMER (CNTVCT_EL0)
    # =========================================================================
    asm.label("_compute_done")
    asm.isb()
    asm.mrs_cntvct_el0(0)
    asm.str(0, 19, S_T1)

    # ---------------- Populate 256-byte Output Header ----------------
    asm.ldr(20, 19, S_OUT_PTR)
    asm.mov_imm64(0, GPV_MAGIC)
    asm.str(0, 20, 0x00)
    asm.movz(0, GPV_VERSION)
    asm.str(0, 20, 0x08)
    asm.str(22, 20, 0x10)  # L
    asm.str(23, 20, 0x18)  # I
    asm.str(24, 20, 0x20)  # N
    asm.ldr(0, 19, S_N_TRIM)
    asm.str(0, 20, 0x28)
    asm.str(25, 20, 0x30)  # M
    asm.str(26, 20, 0x38)  # B
    asm.str(27, 20, 0x40)  # kernel_id
    asm.ldr(0, 19, S_T1)
    asm.ldr(1, 19, S_T0)
    asm.sub(0, 0, 1)
    asm.str(0, 20, 0x48)  # compute_ticks
    asm.mrs_cntfrq_el0(1)
    asm.str(1, 20, 0x50)  # cntfrq_hz
    asm.movz(1, 0)
    asm.str(1, 20, 0x58)  # reserved0

    for out_off, st_off in [
        (0x60, S_B_MIN),
        (0x68, S_B_MAX),
        (0x70, S_H_G),
        (0x78, S_H_F),
        (0x80, S_TRIM_LO),
        (0x88, S_TRIM_HI),
        (0x90, S_MEAN_BID_T),
        (0x98, S_MEAN_V_T),
        (0xA0, S_MEAN_SHADE),
        (0xA8, S_MEAN_MARKUP),
        (0xB0, S_SHADE_LO),
        (0xB8, S_SHADE_HI),
        (0xC0, S_MARKUP_LO),
        (0xC8, S_MARKUP_HI),
        (0xD0, S_REV_NO_RES),
        (0xD8, S_OPT_RES),
        (0xE0, S_REV_OPT),
        (0xE8, S_SUP_CRIT_V),
        (0xF0, S_SUP_CRIT_F),
        (0xF8, S_F_MASS),
    ]:
        asm.ldr_d(0, 19, st_off)
        asm.str_d(0, 20, out_off)

    # Write output file
    asm.ldr(0, 19, S_OUT_PATH)
    asm.mov(1, 20)
    asm.ldr(2, 19, S_OUT_BYTES)
    asm.bl("_write_file")

    # Print concise stdout summary using hardened NaN/Inf-safe _print_f64 & _print_u64
    emit_write_literal(asm, "s_hdr", b"gpv_arm64 ok n_trim=")
    asm.ldr(0, 19, S_N_TRIM)
    asm.bl("_print_u64")
    emit_write_literal(asm, "s_sh", b" mean_shade=")
    asm.ldr_d(0, 19, S_MEAN_SHADE)
    asm.bl("_print_f64")
    emit_write_literal(asm, "s_rs", b" opt_reserve=")
    asm.ldr_d(0, 19, S_OPT_RES)
    asm.bl("_print_f64")
    emit_write_literal(asm, "s_tk", b" ticks=")
    asm.ldr(0, 19, S_T1)
    asm.ldr(1, 19, S_T0)
    asm.sub(0, 0, 1)
    asm.bl("_print_u64")
    emit_write_literal(asm, "s_nl", b"\n")
    emit_exit(asm, 0)

    # ---------------- Error Exits ----------------
    asm.label("_err_bad_input")
    emit_exit(asm, 3)
    asm.label("_err_oom")
    emit_exit(asm, 6)
    asm.label("_err_degen")
    emit_exit(asm, 7)

    # ---------------- Subroutines ----------------
    emit_open_lseek_mmap_ro_subroutine(asm)
    emit_write_file_subroutine(asm)
    emit_print_f64_subroutine(asm)
    emit_print_u64_subroutine(asm)
    _emit_heapsort_subroutine(asm)
    _emit_quantile_sorted_subroutine(asm)
    _emit_pow_neg_fifth_subroutine(asm)
    _emit_silverman_bw_subroutine(asm)
    _emit_kde_grid8_subroutine(asm)
    _emit_axpy_neon_subroutine(asm)
    _emit_zero_neon_subroutine(asm)
    _emit_bootstrap_se_subroutine(asm)

    machine_bytes, code_len = asm.assemble()
    meta = emit_macho_arm64(machine_bytes, code_len, out_path, identifier="gpv_arm64")
    return meta


def main() -> int:
    out_path = ROOT / "dist" / "gpv_arm64"
    meta = build_gpv_binary(out_path)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
