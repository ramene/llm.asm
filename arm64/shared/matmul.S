// ============================================================================
// matmul.S — Q8_0 matmul kernels, AArch64 + NEON (FEAT_DotProd), Apple-chip macOS
// Port of shared/matmul.asm (x86-64 AVX2 + FMA + F16C). Zero libc.
//
// Weight layout (per-row split Q8_0, block size = 32, int8 in [-127, 127]):
//   v2 (FP16 scales, HDR_FLAG_FP16_SCALES):
//     row_stride = K + (K / 32) * 2 = K + (K >> 4) bytes
//     [row + 0 .. row + K - 1]         : K int8 weights
//     [row + K .. row + row_stride - 1]: K/32 IEEE-754 fp16 block scales
//   v1 (FP32 scales, legacy):
//     row_stride = K + (K / 32) * 4 = K + (K >> 3) bytes
//     [row + 0 .. row + K - 1]         : K int8 weights
//     [row + K .. row + row_stride - 1]: K/32 fp32 block scales
//
// Mode: ONLY the FAST_Q8=1 path is ported (Q8_0 x Q8_0 INT8xINT8, SDOT).
//   The x86 FAST_Q8=0 legacy path (4-row unrolled Q8_0 x FP32 activations,
//   shared/matmul.asm lines 442-709) is NOT ported (arm64/CONVENTIONS.md).
//
// Functions (AAPCS64, args mapped from the x86 SysV order):
//   _matmul_set_fp16   : (uint64 is_fp16)                                x0
//   _quantize_x_q8_0   : (const float *x, uint64 K)                      x0, x1
//   _dequant_row_q8_0  : (const void *row_ptr, float *out, uint64 K)     x0, x1, x2
//   _matmul_q8_0_range : (const void *W, const float *x, float *out,
//                         uint64 K, uint64 r0, uint64 r1)                x0..x5
//   _dot_f32_neon      : (const float *a, const float *b, uint64 n) -> s0
//   _saxpy_f32_neon    : (float *dst, const float *src, uint64 n, float alpha=s0)
//
// All functions are leaves: they use only x0-x17 and v0-v7, v16-v31, so no
// callee-saved register (x19-x28, d8-d15) is touched and no stack frame is built.
//
// Bit-exactness with x86: every x86 256-bit accumulator (8 fp32 lanes) is kept as
// TWO q registers (lanes 0-3 "lo", lanes 4-7 "hi"), every fused multiply-add is a
// fused fmla on the same operands, and every horizontal reduction reproduces the
// x86 vaddps/vhaddps/vextractf128 order. The INT8 lane sums are exact integers in
// both versions (SDOT lane i = bytes 4i..4i+3, the same grouping as
// vpmaddubsw+vpmaddwd), so outputs match x86 bit for bit (finite inputs).
// ============================================================================

#define Q8_MAX_K 16384

// Assemble the SDOT instructions regardless of the default -mcpu.
        .arch_extension dotprod

        .text

        .globl _matmul_set_fp16
        .globl _quantize_x_q8_0
        .globl _dequant_row_q8_0
        .globl _matmul_q8_0_range
        .globl _dot_f32_neon
        .globl _saxpy_f32_neon

// Test builds only (-DMATMUL_TEST_EXPORTS): expose the activation buffers so a C
// driver can check the int8 values and scales directly. x86 keeps them local.
#ifdef MATMUL_TEST_EXPORTS
        .globl _q8_xq
        .globl _q8_xs
#endif

// ----------------------------------------------------------------------------
// void matmul_set_fp16(uint64 is_fp16)
// x0 = 0 for v1 FP32 scales, non-zero for v2 FP16 scales
// ----------------------------------------------------------------------------
        .p2align 4
_matmul_set_fp16:
        cmp     x0, #0
        cset    w1, ne
        adrp    x2, _g_fp16_scales@PAGE
        str     w1, [x2, _g_fp16_scales@PAGEOFF]
        ret

// ----------------------------------------------------------------------------
// void dequant_row_q8_0(const void *row_ptr, float *out, uint64 K)
// x0 = row_ptr, x1 = out, x2 = K (multiple of 32)
// Auto-detects v1 FP32 vs v2 FP16 scales via g_fp16_scales.
// out[32b + i] = float(q[32b + i]) * scale[b]   (one rounding, as vmulps)
// ----------------------------------------------------------------------------
        .p2align 4
_dequant_row_q8_0:
        add     x4, x0, x2                      // scales_ptr = row_ptr + K
        lsr     x3, x2, #5                      // nb = K / 32
        adrp    x5, _g_fp16_scales@PAGE
        ldr     w5, [x5, _g_fp16_scales@PAGEOFF]
        cbz     x3, Ldq_done
        .p2align 4
Ldq_lp:
        cbnz    w5, Ldq_sc_f16
        ldr     s16, [x4], #4                   // v1 fp32 scale[b]
        b       Ldq_sc_ok
Ldq_sc_f16:
        ldr     h16, [x4], #2                   // v2 fp16 scale[b]
        fcvt    s16, h16                        // exact (as vcvtph2ps)
Ldq_sc_ok:
        ldp     q0, q1, [x0], #32               // 32 int8
        sxtl    v2.8h, v0.8b                    // int8 -> int16 (vpmovsxbd stage 1)
        sxtl2   v3.8h, v0.16b
        sxtl    v4.8h, v1.8b
        sxtl2   v5.8h, v1.16b
        sxtl    v20.4s, v2.4h                   // int16 -> int32 (stage 2)
        sxtl2   v21.4s, v2.8h
        sxtl    v22.4s, v3.4h
        sxtl2   v23.4s, v3.8h
        sxtl    v24.4s, v4.4h
        sxtl2   v25.4s, v4.8h
        sxtl    v26.4s, v5.4h
        sxtl2   v27.4s, v5.8h
        scvtf   v20.4s, v20.4s
        scvtf   v21.4s, v21.4s
        scvtf   v22.4s, v22.4s
        scvtf   v23.4s, v23.4s
        scvtf   v24.4s, v24.4s
        scvtf   v25.4s, v25.4s
        scvtf   v26.4s, v26.4s
        scvtf   v27.4s, v27.4s
        fmul    v20.4s, v20.4s, v16.s[0]
        fmul    v21.4s, v21.4s, v16.s[0]
        fmul    v22.4s, v22.4s, v16.s[0]
        fmul    v23.4s, v23.4s, v16.s[0]
        fmul    v24.4s, v24.4s, v16.s[0]
        fmul    v25.4s, v25.4s, v16.s[0]
        fmul    v26.4s, v26.4s, v16.s[0]
        fmul    v27.4s, v27.4s, v16.s[0]
        st1     {v20.4s, v21.4s, v22.4s, v23.4s}, [x1], #64
        st1     {v24.4s, v25.4s, v26.4s, v27.4s}, [x1], #64
        subs    x3, x3, #1
        b.ne    Ldq_lp
Ldq_done:
        ret

// ----------------------------------------------------------------------------
// void quantize_x_q8_0(const float *x, uint64 K)
// x0 = x (f32), x1 = K (multiple of 32, <= Q8_MAX_K)
// Quantizes x into Q8_0 blocks of 32 ONCE before matmul dispatch:
//   q8_xq[0..K-1]  : int8 in [-127, 127]
//   q8_xs[0..K/32] : float32 scale = max_abs * (1/127.0f)   (a multiply, as x86)
//   q[i] = clamp_-127(sat8(sat16(round_nearest_even(x[i] * (127.0f / max_abs)))))
// fcvtns = vcvtps2dq under default MXCSR (RNE); sqxtn/sqxtn2 = vpackssdw/vpacksswb
// saturation, but linear, so the x86 vpermd q8_pack_perm fix-up is gone.
// ----------------------------------------------------------------------------
        .p2align 4
_quantize_x_q8_0:
        lsr     x1, x1, #5                      // nb = K / 32
        cbz     x1, Lq_done
        adrp    x9, _q8_xq@PAGE
        add     x9, x9, _q8_xq@PAGEOFF
        adrp    x10, _q8_xs@PAGE
        add     x10, x10, _q8_xs@PAGEOFF
        adrp    x11, _q8_f127@PAGE
        add     x11, x11, _q8_f127@PAGEOFF
        ldp     s29, s30, [x11]                 // s29 = 127.0f, s30 = 1/127.0f
        movi    v31.16b, #0x81                  // 16x int8(-127)
        .p2align 4
Lq_lp:
        ld1     {v0.4s, v1.4s, v2.4s, v3.4s}, [x0], #64
        ld1     {v4.4s, v5.4s, v6.4s, v7.4s}, [x0], #64

        fabs    v16.4s, v0.4s
        fabs    v17.4s, v1.4s
        fabs    v18.4s, v2.4s
        fabs    v19.4s, v3.4s
        fabs    v20.4s, v4.4s
        fabs    v21.4s, v5.4s
        fabs    v22.4s, v6.4s
        fabs    v23.4s, v7.4s
        fmax    v16.4s, v16.4s, v17.4s
        fmax    v18.4s, v18.4s, v19.4s
        fmax    v20.4s, v20.4s, v21.4s
        fmax    v22.4s, v22.4s, v23.4s
        fmax    v16.4s, v16.4s, v18.4s
        fmax    v20.4s, v20.4s, v22.4s
        fmax    v16.4s, v16.4s, v20.4s
        fmaxv   s16, v16.4s                     // s16 = max_abs (max is exact: order-free)

        fmul    s17, s16, s30                   // scale_x = max_abs * (1/127.0f)
        str     s17, [x10], #4

        movi    d18, #0                         // inv_scale = 0.0f if max_abs == 0
        fcmp    s16, #0.0
        b.le    Lq_inv_ok                       // x86 jbe: <= 0 or unordered; le is taken on NaN too
        fdiv    s18, s29, s16                   // inv_scale = 127.0f / max_abs
Lq_inv_ok:
        fmul    v0.4s, v0.4s, v18.s[0]
        fmul    v1.4s, v1.4s, v18.s[0]
        fmul    v2.4s, v2.4s, v18.s[0]
        fmul    v3.4s, v3.4s, v18.s[0]
        fmul    v4.4s, v4.4s, v18.s[0]
        fmul    v5.4s, v5.4s, v18.s[0]
        fmul    v6.4s, v6.4s, v18.s[0]
        fmul    v7.4s, v7.4s, v18.s[0]

        fcvtns  v0.4s, v0.4s                    // round to nearest even (never fcvtzs)
        fcvtns  v1.4s, v1.4s
        fcvtns  v2.4s, v2.4s
        fcvtns  v3.4s, v3.4s
        fcvtns  v4.4s, v4.4s
        fcvtns  v5.4s, v5.4s
        fcvtns  v6.4s, v6.4s
        fcvtns  v7.4s, v7.4s

        sqxtn   v0.4h, v0.4s                    // int32 -> int16, saturating, linear
        sqxtn2  v0.8h, v1.4s
        sqxtn   v2.4h, v2.4s
        sqxtn2  v2.8h, v3.4s
        sqxtn   v4.4h, v4.4s
        sqxtn2  v4.8h, v5.4s
        sqxtn   v6.4h, v6.4s
        sqxtn2  v6.8h, v7.4s
        sqxtn   v0.8b, v0.8h                    // int16 -> int8, saturating, linear
        sqxtn2  v0.16b, v2.8h                   // v0 = q[0..15]
        sqxtn   v4.8b, v4.8h
        sqxtn2  v4.16b, v6.8h                   // v4 = q[16..31]
        smax    v0.16b, v0.16b, v31.16b         // clamp >= -127 (prevents -128 overflow)
        smax    v4.16b, v4.16b, v31.16b

        stp     q0, q4, [x9], #32               // q8_xq[b*32 .. b*32+31]
        subs    x1, x1, #1
        b.ne    Lq_lp
Lq_done:
        ret

// ----------------------------------------------------------------------------
// Matmul register map (all caller-saved; leaf function, no stack):
//   x2  = out_ptr (advances 4 bytes per row)   x3  = K
//   x6  = rows_left                            x7  = K_128 = K & ~127
//   x8  = row_stride                           x9  = w_cur (row base)
//   x10 = s_cur = w_cur + K (row scales = end of row weights)
//   x11 = q8_xq                                x12 = q8_xs
//   x13 = w walk ptr   x14 = xq walk ptr   x15 = w-scale walk ptr   x16 = xs walk ptr
//   x17 = w_cur + K_128 (end of the 4-block part)
//   v16..v23 = x86 accumulators ymm0..ymm3 as (lo, hi) pairs:
//              acc0 = v16/v17, acc1 = v18/v19, acc2 = v20/v21, acc3 = v22/v23
//   v24 = [s0*xs0, s1*xs1, s2*xs2, s3*xs3]  (x86 ymm12)
//   v0..v7 = activation / weight bytes, v26..v29 = int32 SDOT temps
// ----------------------------------------------------------------------------

// One 32-byte block: x86 ymm lane i (0..7) = sum of bytes 4i..4i+3 (vpmaddubsw +
// vpmaddwd). SDOT lane i of each 16-byte half is the same group of 4 bytes, so
// tlo = x86 lanes 0..3, thi = x86 lanes 4..7, exactly (|sum| <= 4*127*127 < 2^24,
// so scvtf is exact too). Then acc += float(int) * scale, fused, per lane.
//   xa/xb = activation halves, wa/wb = weight halves, tlo/thi = int temps,
//   alo/ahi = accumulator pair, lane = scale lane in v24
.macro Q8_BLOCK xa, xb, wa, wb, tlo, thi, alo, ahi, lane
        movi    \tlo\().4s, #0
        movi    \thi\().4s, #0
        sdot    \tlo\().4s, \wa\().16b, \xa\().16b
        sdot    \thi\().4s, \wb\().16b, \xb\().16b
        scvtf   \tlo\().4s, \tlo\().4s
        scvtf   \thi\().4s, \thi\().4s
        fmla    \alo\().4s, \tlo\().4s, v24.s[\lane]
        fmla    \ahi\().4s, \thi\().4s, v24.s[\lane]
.endm

// 1-row x 4-block (128 bytes = one Apple M cache line) INT8xINT8 body.
// x86 prefetched [w + K + off] and [+64] (two 64-byte lines) each step: the stream
// K bytes ahead covers the current row's scales and then the next row. On Apple
// the line is 128 bytes, so one prfm per 128-byte step covers the same stream.
.macro INT8_1ROW_4BLK
        prfm    pldl1keep, [x13, x3]
        ldp     q0, q1, [x14], #32              // xq block 0
        ldp     q2, q3, [x13], #32              // w  block 0
        ldp     q4, q5, [x14], #32              // xq block 1
        ldp     q6, q7, [x13], #32              // w  block 1
        Q8_BLOCK v0, v1, v2, v3, v26, v27, v16, v17, 0
        Q8_BLOCK v4, v5, v6, v7, v28, v29, v18, v19, 1
        ldp     q0, q1, [x14], #32              // xq block 2
        ldp     q2, q3, [x13], #32              // w  block 2
        ldp     q4, q5, [x14], #32              // xq block 3
        ldp     q6, q7, [x13], #32              // w  block 3
        Q8_BLOCK v0, v1, v2, v3, v26, v27, v20, v21, 2
        Q8_BLOCK v4, v5, v6, v7, v28, v29, v22, v23, 3
.endm

.macro ZERO_ACC
        movi    v16.16b, #0
        movi    v17.16b, #0
        movi    v18.16b, #0
        movi    v19.16b, #0
        movi    v20.16b, #0
        movi    v21.16b, #0
        movi    v22.16b, #0
        movi    v23.16b, #0
.endm

// x86: ymm0 = (acc0 + acc1) + (acc2 + acc3); vhaddps x2; lo128 + hi128.
//      = ((v0+v1)+(v2+v3)) + ((v4+v5)+(v6+v7)) over the 8 lanes v of ymm0.
// NEON: same lane sums on lo/hi, faddp [l0+l1, l2+l3, h0+h1, h2+h3],
//       faddp [(l0+l1)+(l2+l3), (h0+h1)+(h2+h3)], faddp scalar -> identical order.
.macro REDUCE_STORE
        fadd    v16.4s, v16.4s, v18.4s          // acc0 + acc1 (lo)
        fadd    v17.4s, v17.4s, v19.4s          // acc0 + acc1 (hi)
        fadd    v20.4s, v20.4s, v22.4s          // acc2 + acc3 (lo)
        fadd    v21.4s, v21.4s, v23.4s          // acc2 + acc3 (hi)
        fadd    v16.4s, v16.4s, v20.4s          // lo
        fadd    v17.4s, v17.4s, v21.4s          // hi
        faddp   v16.4s, v16.4s, v17.4s
        faddp   v16.4s, v16.4s, v16.4s
        faddp   s16, v16.2s
        str     s16, [x2], #4
.endm

// One tail block (K not a multiple of 128): always accumulates into acc0, as x86.
.macro Q8_TAIL_BLOCK
        ldp     q0, q1, [x14], #32
        ldp     q2, q3, [x13], #32
        Q8_BLOCK v0, v1, v2, v3, v26, v27, v16, v17, 0
.endm

// ----------------------------------------------------------------------------
// void matmul_q8_0_range(const void *W, const float *x, float *out,
//                        uint64 K, uint64 r0, uint64 r1)
// x0 = W, x1 = x (unused: FAST_Q8 reads q8_xq/q8_xs from quantize_x_q8_0),
// x2 = out, x3 = K, x4 = r0, x5 = r1.   out[r] for r in [r0, r1).
// FAST_Q8=1: 1-row sequential 4-block (128B) unrolled NEON SDOT INT8xINT8
// kernel with monotonic next-row software prefetch.
//   - Linear row-by-row memory traversal maximizes DRAM/L2 streaming BW
//   - Zero stack accesses; reentrant: writes only out[r0..r1), reads only the
//     shared q8_xq/q8_xs/g_fp16_scales, so worker threads with disjoint row
//     ranges may run it concurrently.
//   - 100% bit-for-bit identical per row for ANY partitioning (1T..64T)
// ----------------------------------------------------------------------------
        .p2align 4
_matmul_q8_0_range:
        subs    x6, x5, x4                      // rows_left = r1 - r0
        b.le    Lmm_exit                        // x86 jle (signed)

        add     x2, x2, x4, lsl #2              // out_ptr = out + r0 * 4
        adrp    x11, _q8_xq@PAGE
        add     x11, x11, _q8_xq@PAGEOFF
        adrp    x12, _q8_xs@PAGE
        add     x12, x12, _q8_xs@PAGEOFF
        and     x7, x3, #0xffffffffffffff80     // K_128 = K & ~127

        adrp    x9, _g_fp16_scales@PAGE
        ldr     w9, [x9, _g_fp16_scales@PAGEOFF]
        cbnz    w9, Lmm_fast_fp16

        // ====================================================================
        // FAST_Q8=1, v1 FP32 scales: row_stride = K + (K >> 3)
        // ====================================================================
        add     x8, x3, x3, lsr #3              // row_stride
        madd    x9, x4, x8, x0                  // w_cur = W + r0 * row_stride

        .p2align 4
Lmm_row_f32:
        add     x10, x9, x3                     // s_cur (fp32) = w_cur + K
        add     x17, x9, x7                     // end of the 4-block part
        mov     x13, x9
        mov     x14, x11
        mov     x15, x10
        mov     x16, x12
        ZERO_ACC
        cmp     x13, x17
        b.hs    Lmm_tail_f32

        .p2align 4
Lmm_blk4_f32:
        ldr     q24, [x15], #16                 // 4x fp32 scale_w
        ldr     q25, [x16], #16                 // 4x fp32 scale_x
        fmul    v24.4s, v24.4s, v25.4s          // per-block scale products
        INT8_1ROW_4BLK
        cmp     x13, x17
        b.lo    Lmm_blk4_f32

Lmm_tail_f32:
        cmp     x13, x10
        b.hs    Lmm_red_f32
        ldr     s24, [x15], #4                  // fp32 scale_w
        ldr     s25, [x16], #4                  // fp32 scale_x
        fmul    s24, s24, s25
        Q8_TAIL_BLOCK
        b       Lmm_tail_f32

Lmm_red_f32:
        REDUCE_STORE
        add     x9, x9, x8                      // w_cur = w_next
        subs    x6, x6, #1
        b.ne    Lmm_row_f32
        ret

        // ====================================================================
        // FAST_Q8=1, v2 FP16 scales: row_stride = K + (K >> 4)
        // ====================================================================
Lmm_fast_fp16:
        add     x8, x3, x3, lsr #4              // row_stride
        madd    x9, x4, x8, x0                  // w_cur = W + r0 * row_stride

        .p2align 4
Lmm_row_f16:
        add     x10, x9, x3                     // s_cur (fp16) = w_cur + K
        add     x17, x9, x7
        mov     x13, x9
        mov     x14, x11
        mov     x15, x10
        mov     x16, x12
        ZERO_ACC
        cmp     x13, x17
        b.hs    Lmm_tail_f16

        .p2align 4
Lmm_blk4_f16:
        ldr     d24, [x15], #8                  // 4x fp16 scale_w
        fcvtl   v24.4s, v24.4h                  // -> 4x fp32 (exact, as vcvtph2ps)
        ldr     q25, [x16], #16                 // 4x fp32 scale_x
        fmul    v24.4s, v24.4s, v25.4s
        INT8_1ROW_4BLK
        cmp     x13, x17
        b.lo    Lmm_blk4_f16

Lmm_tail_f16:
        cmp     x13, x10
        b.hs    Lmm_red_f16
        ldr     h24, [x15], #2                  // fp16 scale_w
        fcvt    s24, h24
        ldr     s25, [x16], #4                  // fp32 scale_x
        fmul    s24, s24, s25
        Q8_TAIL_BLOCK
        b       Lmm_tail_f16

Lmm_red_f16:
        REDUCE_STORE
        add     x9, x9, x8
        subs    x6, x6, #1
        b.ne    Lmm_row_f16
Lmm_exit:
        ret

// ----------------------------------------------------------------------------
// float dot_f32_neon(const float *a, const float *b, uint64 n) -> s0
// x0 = a, x1 = b, x2 = n (multiple of 32, e.g. head_dim = 128)
// x86 order: 4 x 8-lane accumulators over 32-float chunks (acc_j gets floats
// 8j..8j+7), then (acc0+acc1)+(acc2+acc3), lo128+hi128, vhaddps x2.
// Here acc_j = (v[16+2j] lo, v[17+2j] hi); the reduction repeats that order.
// ----------------------------------------------------------------------------
        .p2align 4
_dot_f32_neon:
        movi    v16.16b, #0
        movi    v17.16b, #0
        movi    v18.16b, #0
        movi    v19.16b, #0
        movi    v20.16b, #0
        movi    v21.16b, #0
        movi    v22.16b, #0
        movi    v23.16b, #0
        add     x3, x0, x2, lsl #2              // end of a
        .p2align 4
Ldot_lp:
        cmp     x0, x3
        b.hs    Ldot_red
        ld1     {v0.4s, v1.4s, v2.4s, v3.4s}, [x0], #64
        ld1     {v4.4s, v5.4s, v6.4s, v7.4s}, [x0], #64
        ld1     {v24.4s, v25.4s, v26.4s, v27.4s}, [x1], #64
        ld1     {v28.4s, v29.4s, v30.4s, v31.4s}, [x1], #64
        fmla    v16.4s, v0.4s, v24.4s
        fmla    v17.4s, v1.4s, v25.4s
        fmla    v18.4s, v2.4s, v26.4s
        fmla    v19.4s, v3.4s, v27.4s
        fmla    v20.4s, v4.4s, v28.4s
        fmla    v21.4s, v5.4s, v29.4s
        fmla    v22.4s, v6.4s, v30.4s
        fmla    v23.4s, v7.4s, v31.4s
        b       Ldot_lp
Ldot_red:
        fadd    v16.4s, v16.4s, v18.4s          // acc0 + acc1 (lo)
        fadd    v17.4s, v17.4s, v19.4s          // acc0 + acc1 (hi)
        fadd    v20.4s, v20.4s, v22.4s          // acc2 + acc3 (lo)
        fadd    v21.4s, v21.4s, v23.4s          // acc2 + acc3 (hi)
        fadd    v16.4s, v16.4s, v20.4s
        fadd    v17.4s, v17.4s, v21.4s
        fadd    v16.4s, v16.4s, v17.4s          // vextractf128 + vaddps: w[l] = v[l] + v[l+4]
        faddp   v16.4s, v16.4s, v16.4s          // vhaddps: [w0+w1, w2+w3, ..]
        faddp   s0, v16.2s                      // vhaddps: (w0+w1) + (w2+w3)
        ret

// ----------------------------------------------------------------------------
// void saxpy_f32_neon(float *dst, const float *src, uint64 n, float alpha)
// x0 = dst, x1 = src, x2 = n (multiple of 32, e.g. head_dim = 128), s0 = alpha
// dst[i] += alpha * src[i]   (fused, as vfmadd231ps)
// ----------------------------------------------------------------------------
        .p2align 4
_saxpy_f32_neon:
        add     x3, x0, x2, lsl #2              // end of dst
        .p2align 4
Lsaxpy_lp:
        cmp     x0, x3
        b.hs    Lsaxpy_done
        ldp     q16, q17, [x0]
        ldp     q18, q19, [x0, #32]
        ldp     q20, q21, [x0, #64]
        ldp     q22, q23, [x0, #96]
        ld1     {v24.4s, v25.4s, v26.4s, v27.4s}, [x1], #64
        ld1     {v28.4s, v29.4s, v30.4s, v31.4s}, [x1], #64
        fmla    v16.4s, v24.4s, v0.s[0]
        fmla    v17.4s, v25.4s, v0.s[0]
        fmla    v18.4s, v26.4s, v0.s[0]
        fmla    v19.4s, v27.4s, v0.s[0]
        fmla    v20.4s, v28.4s, v0.s[0]
        fmla    v21.4s, v29.4s, v0.s[0]
        fmla    v22.4s, v30.4s, v0.s[0]
        fmla    v23.4s, v31.4s, v0.s[0]
        stp     q16, q17, [x0]
        stp     q18, q19, [x0, #32]
        stp     q20, q21, [x0, #64]
        stp     q22, q23, [x0, #96]
        add     x0, x0, #128
        b       Lsaxpy_lp
Lsaxpy_done:
        ret

// ----------------------------------------------------------------------------
// Read-only data. q8_pack_perm (x86 vpermd fix-up), q8_one16 (vpmaddwd ones) and
// q8_min_i8 (now a movi immediate) are not needed on NEON.
// ----------------------------------------------------------------------------
        .section __TEXT,__const
        .p2align 3
_q8_f127:       .float 127.0
_q8_inv_127:    .float 0.007874015748031496     // 1.0f / 127.0f (must follow _q8_f127: ldp)

// ----------------------------------------------------------------------------
// Zeroed data (128-byte aligned: Apple M cache line).
// ----------------------------------------------------------------------------
        .zerofill __DATA,__bss,_g_fp16_scales,4,7
        .zerofill __DATA,__bss,_q8_xq,Q8_MAX_K,7
        .zerofill __DATA,__bss,_q8_xs,(Q8_MAX_K / 32) * 4,7
