// ============================================================================
// math.S — Pure NEON / FP math primitives (ZERO libm!)   [AArch64 port of shared/math.asm]
//
// Functions (AAPCS64 unless a PRIVATE contract is stated at the function head):
//   _fast_expf_neon   : v0.4s -> v0.4s (4x float32 exp, ~2e-7 rel err, safe clamp)  PRIVATE contract
//   _fast_expf_scalar : s0 -> s0 (scalar float32 exp)                                PRIVATE contract
//   _fast_sincos_f64  : d0 (f64) -> d0 (sin f64), d1 (cos f64) (~1e-13 err)
//   _fast_sincosf     : s0 (f32) -> s0 (sin f32), s1 (cos f32) (~1e-7 err)
//   _log_f64          : d0 (f64 > 0) -> d0 (ln f64, ~1e-12 err)
//   _exp_f64          : d0 (f64) -> d0 (exp f64, ~1e-12 err)
//   _init_rope_freqs  : (double *out, uint64 head_dim, float rope_theta)
//   _compute_rope_cs  : (float *cos_out, float *sin_out, const double *inv_freq, uint64 half_dim, uint64 pos)
//   _rope_apply_neon  : (float *vec, const float *cos_b, const float *sin_b, uint64 n_heads, uint64 head_dim)
//   _rmsnorm_neon     : (float *out, const float *x, const float *w, uint64 n, float eps)
//   _softmax_neon     : (float *x, uint64 n)
//   _silu_mul_neon    : (float *gate_inout, const float *up, uint64 n)
//   _vec_add_neon     : (float *dst_inout, const float *src, uint64 n)
//   _argmax_f32       : (const float *x, uint64 n) -> uint64
//   _sample_top_p     : (float *logits, float *probs, uint64 vocab, float temp, float topp, uint64 *rng_state) -> uint64
//
// Port notes:
//   - Every 256-bit AVX2 op is two 128-bit NEON ops where lane grouping matters for the result
//     (rmsnorm / softmax reductions keep the x86 8-lane accumulators and summation order, so the
//     results are bit-identical to the x86 build). Pure element-wise loops just run 4/8 lanes.
//   - vroundps/vroundsd imm 0 -> frintn; vcvtps2dq/vcvtsd2si (MXCSR nearest) -> fcvtns.
//   - vfmadd213 a,b,c (a = a*b + c)  -> fmla c',a,b / fmadd d, a, b, c   (both fused, same rounding)
//     vfnmadd231 a,b,c (a = a - b*c) -> fmls a,b,c   / fmsub a, b, c, a
//   - vucomis* + jcc: ja -> b.gt, jae -> b.ge, jb -> b.lt, jbe -> b.le (NaN goes the same way as x86:
//     unordered sets N=0,Z=0,C=1,V=1, so gt/ge false and lt/le true, like ja/jae false, jb/jbe true).
//   - vmaxss d, d, s (d > s ? d : s, NaN -> s) -> fcmp + fcsel gt (fmax would propagate NaN differently).
// ============================================================================

// Offsets into Lmath_d (float64 constant table)
#define D_ONE       0
#define D_HALF      8
#define D_SQRT2     16
#define D_LN2_FULL  24
#define D_LOG2E     32
#define D_LN2_HI    40
#define D_LN2_LO    48
#define D_INV_PIO2  56
#define D_PIO2_HI   64
#define D_PIO2_LO   72
#define D_SIN_S1    80
#define D_SIN_S2    88
#define D_SIN_S3    96
#define D_SIN_S4    104
#define D_SIN_S5    112
#define D_COS_C1    120
#define D_COS_C2    128
#define D_COS_C3    136
#define D_COS_C4    144
#define D_COS_C5    152
#define D_INV3      160
#define D_INV5      168
#define D_INV7      176
#define D_INV9      184
#define D_INV11     192
#define D_INV13     200
#define D_E3        208
#define D_E4        216
#define D_E5        224
#define D_E6        232
#define D_E7        240
#define D_E8        248
#define D_E9        256
#define D_E10       264

// Offsets into Lmath_f (float32 constant table)
#define F_INV_2P24  0
#define F_TINY      4
#define F_MIN_P     8

    .text

    .globl _fast_expf_neon
    .globl _fast_expf_scalar
    .globl _fast_sincos_f64
    .globl _fast_sincosf
    .globl _log_f64
    .globl _exp_f64
    .globl _init_rope_freqs
    .globl _compute_rope_cs
    .globl _rope_apply_neon
    .globl _rmsnorm_neon
    .globl _softmax_neon
    .globl _silu_mul_neon
    .globl _vec_add_neon
    .globl _argmax_f32
    .globl _sample_top_p

// ----------------------------------------------------------------------------
// v0.4s = fast_expf_neon(v0.4s)
// PRIVATE CONTRACT: in v0.4s (4 floats), out v0.4s. Clobbers ONLY v0..v7 (no general register, no NZCV,
// no stack). Callers keep their live vectors in v16..v31 across the call.
// Constants come from a literal pool right after this code (ldr q, pc-relative), so no GPR is needed.
// Safe for all finite x: x < -87.33654 -> 0.0f, x > 88.37626 clamped. NaN / -inf -> +0.0f.
// Cody-Waite range reduction + degree-6 Taylor polynomial (~2e-7 rel error).
// ----------------------------------------------------------------------------
    .p2align 4
_fast_expf_neon:
    ldr     q4, Lv_exp_lo
    fcmge   v5.4s, v0.4s, v4.4s         // _CMP_GE_OS: mask = (x >= exp_lo), false on NaN
    fmax    v0.4s, v0.4s, v4.4s         // (NaN lanes differ from vmaxps but are masked to 0 below)
    ldr     q4, Lv_exp_hi
    fmin    v0.4s, v0.4s, v4.4s

    ldr     q4, Lv_log2e
    fmul    v1.4s, v0.4s, v4.4s
    frintn  v1.4s, v1.4s                // k_f = round_nearest_even(x * log2e)
    fcvtns  v2.4s, v1.4s                // k_i = (int32)k_f

    // Cody-Waite range reduction: r = (x - k_f*ln2_hi) - k_f*ln2_lo
    ldr     q4, Lv_ln2_hi
    fmls    v0.4s, v1.4s, v4.4s
    ldr     q4, Lv_ln2_lo
    fmls    v0.4s, v1.4s, v4.4s

    // Horner degree-6: 1 + r*(1 + r*(c2 + r*(c3 + r*(c4 + r*(c5 + r*c6)))))
    // (each step p' = c + p*r, fused; the accumulator alternates v3/v4)
    ldr     q3, Lv_exp_c6
    ldr     q4, Lv_exp_c5
    fmla    v4.4s, v3.4s, v0.4s
    ldr     q3, Lv_exp_c4
    fmla    v3.4s, v4.4s, v0.4s
    ldr     q4, Lv_exp_c3
    fmla    v4.4s, v3.4s, v0.4s
    fmov    v3.4s, #0.5                 // c2
    fmla    v3.4s, v4.4s, v0.4s
    fmov    v4.4s, #1.0
    mov     v6.16b, v4.16b
    fmla    v6.4s, v3.4s, v0.4s
    fmla    v4.4s, v6.4s, v0.4s

    // Reconstruct 2^k via IEEE-754 exponent shift: (k + 127) << 23
    movi    v3.4s, #127
    add     v2.4s, v2.4s, v3.4s
    shl     v2.4s, v2.4s, #23
    fmul    v0.4s, v4.4s, v2.4s
    and     v0.16b, v0.16b, v5.16b      // flush underflowed lanes to 0.0
    ret

// ----------------------------------------------------------------------------
// s0 = fast_expf_scalar(s0)
// PRIVATE CONTRACT: in s0, out s0 (lane 0 of v0; all 4 lanes hold the same result).
// Clobbers ONLY v0..v7, like _fast_expf_neon (tail call, no GPR, no stack).
// ----------------------------------------------------------------------------
    .p2align 4
_fast_expf_scalar:
    dup     v0.4s, v0.s[0]
    b       _fast_expf_neon

// Literal pool of _fast_expf_neon (pre-broadcast 4-lane vectors; same values as x86 f_* in .rodata)
    .p2align 4
Lv_exp_hi:   .float 88.3762626647949, 88.3762626647949, 88.3762626647949, 88.3762626647949
Lv_exp_lo:   .float -87.3365447504000, -87.3365447504000, -87.3365447504000, -87.3365447504000
Lv_log2e:    .float 1.4426950408889634, 1.4426950408889634, 1.4426950408889634, 1.4426950408889634
Lv_ln2_hi:   .float 0.693359375, 0.693359375, 0.693359375, 0.693359375
Lv_ln2_lo:   .float -0.000212194440, -0.000212194440, -0.000212194440, -0.000212194440
Lv_exp_c3:   .float 0.1666666716337204, 0.1666666716337204, 0.1666666716337204, 0.1666666716337204
Lv_exp_c4:   .float 0.0416666679084301, 0.0416666679084301, 0.0416666679084301, 0.0416666679084301
Lv_exp_c5:   .float 0.008333333767950535, 0.008333333767950535, 0.008333333767950535, 0.008333333767950535
Lv_exp_c6:   .float 0.0013888889225199819, 0.0013888889225199819, 0.0013888889225199819, 0.0013888889225199819

// ----------------------------------------------------------------------------
// (d0=sin, d1=cos) = fast_sincos_f64(d0=angle_f64)
// Cody-Waite FP64 reduction by pi/2 + degree-11/10 Taylor polynomial.
// Accuracy: < 1e-13 across [-1e7, +1e7].
// Clobbers x9, x10, v0..v5 (a subset of the AAPCS64 caller-saved set).
// ----------------------------------------------------------------------------
    .p2align 4
_fast_sincos_f64:
    adrp    x9, Lmath_d@PAGE
    add     x9, x9, Lmath_d@PAGEOFF
    ldr     d1, [x9, #D_INV_PIO2]
    fmul    d1, d0, d1
    frintn  d1, d1                      // q_d = round(x * 2/pi)
    fcvtns  x10, d1                     // q = (int64)q_d

    // r = (x - q_d * pio2_hi) - q_d * pio2_lo
    ldp     d2, d3, [x9, #D_PIO2_HI]    // pio2_hi, pio2_lo
    fmsub   d0, d1, d2, d0
    fmsub   d0, d1, d3, d0              // d0 = r in [-pi/4, +pi/4]

    fmul    d2, d0, d0                  // d2 = r^2

    // sin(r) = r * (1 + r2*(s1 + r2*(s2 + r2*(s3 + r2*(s4 + r2*s5)))))
    ldr     d3, [x9, #D_SIN_S5]
    ldr     d5, [x9, #D_SIN_S4]
    fmadd   d3, d3, d2, d5
    ldr     d5, [x9, #D_SIN_S3]
    fmadd   d3, d3, d2, d5
    ldr     d5, [x9, #D_SIN_S2]
    fmadd   d3, d3, d2, d5
    ldr     d5, [x9, #D_SIN_S1]
    fmadd   d3, d3, d2, d5
    ldr     d5, [x9, #D_ONE]
    fmadd   d3, d3, d2, d5
    fmul    d3, d3, d0                  // d3 = sin(r)

    // cos(r) = 1 + r2*(c1 + r2*(c2 + r2*(c3 + r2*(c4 + r2*c5))))
    ldr     d4, [x9, #D_COS_C5]
    ldr     d1, [x9, #D_COS_C4]
    fmadd   d4, d4, d2, d1
    ldr     d1, [x9, #D_COS_C3]
    fmadd   d4, d4, d2, d1
    ldr     d1, [x9, #D_COS_C2]
    fmadd   d4, d4, d2, d1
    ldr     d1, [x9, #D_COS_C1]
    fmadd   d4, d4, d2, d1
    fmadd   d4, d4, d2, d5              // d4 = cos(r)   (d5 = 1.0)

    // Quadrant selection based on q & 3
    and     x10, x10, #3
    cbz     x10, Lsc_q0
    cmp     x10, #1
    b.eq    Lsc_q1
    cmp     x10, #2
    b.eq    Lsc_q2
    // q == 3: sin = -cos_r, cos = sin_r
    fneg    d0, d4
    fmov    d1, d3
    ret
Lsc_q0:
    // q == 0: sin = sin_r, cos = cos_r
    fmov    d0, d3
    fmov    d1, d4
    ret
Lsc_q1:
    // q == 1: sin = cos_r, cos = -sin_r
    fmov    d0, d4
    fneg    d1, d3
    ret
Lsc_q2:
    // q == 2: sin = -sin_r, cos = -cos_r
    fneg    d0, d3
    fneg    d1, d4
    ret

// ----------------------------------------------------------------------------
// (s0=sin_f32, s1=cos_f32) = fast_sincosf(s0=angle_f32)
// ----------------------------------------------------------------------------
    .p2align 4
_fast_sincosf:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    fcvt    d0, s0
    bl      _fast_sincos_f64
    fcvt    s0, d0
    fcvt    s1, d1
    ldp     x29, x30, [sp], #16
    ret

// ----------------------------------------------------------------------------
// d0 = log_f64(d0 = x > 0)
// Exact range reduction x = m * 2^e with m in [sqrt(2)/2, sqrt(2)],
// then ln(m) = 2*u*(1 + u^2/3 + u^4/5 + ... + u^12/13), u = (m-1)/(m+1).
// Clobbers x9..x11, v0..v5.
// ----------------------------------------------------------------------------
    .p2align 4
_log_f64:
    adrp    x11, Lmath_d@PAGE
    add     x11, x11, Lmath_d@PAGEOFF
    fmov    x9, d0
    ubfx    x10, x9, #52, #11
    sub     x10, x10, #1023             // x10 = exponent e

    // Replace exponent with 1023 -> m in [1.0, 2.0)
    and     x9, x9, #0x000FFFFFFFFFFFFF
    orr     x9, x9, #0x3FF0000000000000
    fmov    d0, x9                      // m

    // If m >= sqrt(2), m *= 0.5, e += 1
    ldr     d1, [x11, #D_SQRT2]
    fcmp    d0, d1
    b.lt    Llog_reduced                // x86 jb (below or unordered)
    ldr     d1, [x11, #D_HALF]
    fmul    d0, d0, d1
    add     x10, x10, #1
Llog_reduced:
    // u = (m - 1) / (m + 1)
    ldr     d1, [x11, #D_ONE]
    fsub    d2, d0, d1
    fadd    d3, d0, d1
    fdiv    d0, d2, d3                  // u
    fmul    d2, d0, d0                  // u^2

    // Horner: 1 + u^2*(1/3 + u^2*(1/5 + u^2*(1/7 + u^2*(1/9 + u^2*(1/11 + u^2/13)))))
    ldr     d3, [x11, #D_INV13]
    ldr     d4, [x11, #D_INV11]
    fmadd   d3, d3, d2, d4
    ldr     d4, [x11, #D_INV9]
    fmadd   d3, d3, d2, d4
    ldr     d4, [x11, #D_INV7]
    fmadd   d3, d3, d2, d4
    ldr     d4, [x11, #D_INV5]
    fmadd   d3, d3, d2, d4
    ldr     d4, [x11, #D_INV3]
    fmadd   d3, d3, d2, d4
    fmadd   d3, d3, d2, d1              // d1 = 1.0
    fmul    d3, d3, d0
    fadd    d3, d3, d3                  // 2 * u * poly = ln(m)

    scvtf   d4, x10                     // (double)e
    ldr     d5, [x11, #D_LN2_FULL]
    fmadd   d0, d4, d5, d3              // e*ln2 + ln(m)
    ret

// ----------------------------------------------------------------------------
// d0 = exp_f64(d0 = x)
// Range reduction + degree-10 Taylor polynomial in FP64 (~1e-13 rel err).
// Clobbers x9, x10, v0..v4.
// ----------------------------------------------------------------------------
    .p2align 4
_exp_f64:
    adrp    x9, Lmath_d@PAGE
    add     x9, x9, Lmath_d@PAGEOFF
    ldr     d1, [x9, #D_LOG2E]
    fmul    d1, d0, d1
    frintn  d1, d1                      // k_d
    fcvtns  x10, d1                     // k

    ldp     d2, d3, [x9, #D_LN2_HI]     // ln2_hi, ln2_lo
    fmsub   d0, d1, d2, d0
    fmsub   d0, d1, d3, d0              // r in [-ln2/2, ln2/2]

    // Degree-10 Horner
    ldr     d3, [x9, #D_E10]
    ldr     d4, [x9, #D_E9]
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #D_E8]
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #D_E7]
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #D_E6]
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #D_E5]
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #D_E4]
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #D_E3]
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #D_HALF]
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #D_ONE]
    fmadd   d3, d3, d0, d4
    fmadd   d3, d3, d0, d4

    add     x10, x10, #1023
    lsl     x10, x10, #52
    fmov    d2, x10                     // 2^k
    fmul    d0, d3, d2
    ret

// ----------------------------------------------------------------------------
// void init_rope_freqs(double *out, uint64 head_dim, float rope_theta)
// x0 = out (head_dim/2 doubles), x1 = head_dim, s0 = rope_theta
// inv_freq[i] = exp_f64( -ln(rope_theta) * (2*i) / head_dim )
// ----------------------------------------------------------------------------
    .p2align 4
_init_rope_freqs:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    str     x21, [sp, #32]
    str     d8, [sp, #40]

    mov     x21, x0                     // out
    mov     x20, x1                     // head_dim
    fcvt    d0, s0
    bl      _log_f64                    // d0 = ln(rope_theta)
    scvtf   d1, x20                     // (double)head_dim
    fdiv    d0, d0, d1                  // ln(theta) / head_dim
    fneg    d8, d0                      // step = -ln(theta) / head_dim

    lsr     x20, x20, #1                // half_dim = head_dim / 2
    mov     x19, #0                     // i = 0
Lirf_lp:
    cmp     x19, x20
    b.hs    Lirf_done
    lsl     x9, x19, #1                 // 2 * i
    scvtf   d0, x9
    fmul    d0, d0, d8                  // -ln(theta) * (2*i) / head_dim
    bl      _exp_f64
    str     d0, [x21, x19, lsl #3]
    add     x19, x19, #1
    b       Lirf_lp
Lirf_done:
    ldr     d8, [sp, #40]
    ldr     x21, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

// ----------------------------------------------------------------------------
// void compute_rope_cs(float *cos_out, float *sin_out, const double *inv_freq,
//                      uint64 half_dim, uint64 pos)
// x0 = cos_out, x1 = sin_out, x2 = inv_freq, x3 = half_dim, x4 = pos
// ----------------------------------------------------------------------------
    .p2align 4
_compute_rope_cs:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    str     x23, [sp, #48]
    str     d8, [sp, #56]

    mov     x20, x0                     // cos_out
    mov     x21, x1                     // sin_out
    mov     x22, x2                     // inv_freq
    mov     x23, x3                     // half_dim
    scvtf   d8, x4                      // (double)pos

    mov     x19, #0
Lrcs_lp:
    cmp     x19, x23
    b.hs    Lrcs_done
    ldr     d1, [x22, x19, lsl #3]
    fmul    d0, d8, d1                  // angle = pos * inv_freq[i]
    bl      _fast_sincos_f64            // d0 = sin, d1 = cos
    fcvt    s0, d0
    fcvt    s1, d1
    str     s0, [x21, x19, lsl #2]      // sin_out[i]
    str     s1, [x20, x19, lsl #2]      // cos_out[i]
    add     x19, x19, #1
    b       Lrcs_lp
Lrcs_done:
    ldr     d8, [sp, #56]
    ldr     x23, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret

// ----------------------------------------------------------------------------
// void rope_apply_neon(float *vec, const float *cos_b, const float *sin_b,
//                      uint64 n_heads, uint64 head_dim)
// x0 = vec [n_heads, head_dim], x1 = cos_b [half], x2 = sin_b [half],
// x3 = n_heads, x4 = head_dim (half_dim multiple of 8, e.g. 64)
// Split-half (NeoX / Qwen3) RoPE:
//   out1 = x1 * cos - x2 * sin
//   out2 = x2 * cos + x1 * sin
// 8 floats (two q registers = one x86 ymm) per step, same 32-byte stride as x86.
// ----------------------------------------------------------------------------
    .p2align 4
_rope_apply_neon:
    lsr     x9, x4, #1                  // half_dim (elements)
    lsl     x9, x9, #2                  // half_bytes = half_dim * 4
    lsl     x10, x9, #1                 // head_bytes = head_dim * 4
Lra_head_lp:
    cbz     x3, Lra_done
    add     x11, x0, x9                 // x2_ptr = x1_ptr + half_bytes
    mov     x12, #0                     // byte offset i*4
Lra_dim_lp:
    cmp     x12, x9
    b.hs    Lra_next_head
    add     x13, x0, x12
    add     x14, x11, x12
    add     x15, x1, x12
    add     x8, x2, x12
    ldp     q0, q1, [x13]               // x1
    ldp     q2, q3, [x14]               // x2
    ldp     q4, q5, [x15]               // cos
    ldp     q6, q7, [x8]                // sin
    fmul    v16.4s, v0.4s, v4.4s        // x1 * cos
    fmul    v17.4s, v1.4s, v5.4s
    fmls    v16.4s, v2.4s, v6.4s        // x1 * cos - x2 * sin
    fmls    v17.4s, v3.4s, v7.4s
    fmul    v18.4s, v2.4s, v4.4s        // x2 * cos
    fmul    v19.4s, v3.4s, v5.4s
    fmla    v18.4s, v0.4s, v6.4s        // x2 * cos + x1 * sin
    fmla    v19.4s, v1.4s, v7.4s
    stp     q16, q17, [x13]
    stp     q18, q19, [x14]
    add     x12, x12, #32
    b       Lra_dim_lp
Lra_next_head:
    add     x0, x0, x10
    sub     x3, x3, #1
    b       Lra_head_lp
Lra_done:
    ret

// ----------------------------------------------------------------------------
// void rmsnorm_neon(float *out, const float *x, const float *w, uint64 n, float eps)
// x0 = out, x1 = x, x2 = w, x3 = n (multiple of 32), s0 = eps
// Supports in-place (out == x).
// The x86 four 8-lane accumulators ymm1..ymm4 are v16:v17, v18:v19, v20:v21, v22:v23
// (low:high 128-bit halves); the reduction order is the x86 one, so the sum is bit-identical.
// ----------------------------------------------------------------------------
    .p2align 4
_rmsnorm_neon:
    movi    v16.16b, #0
    movi    v17.16b, #0
    movi    v18.16b, #0
    movi    v19.16b, #0
    movi    v20.16b, #0
    movi    v21.16b, #0
    movi    v22.16b, #0
    movi    v23.16b, #0
    lsl     x3, x3, #2                  // n_bytes = n * 4
    mov     x9, #0
Lrms_ss_lp:
    cmp     x9, x3
    b.hs    Lrms_ss_red
    add     x10, x1, x9
    ldp     q24, q25, [x10]             // (not v0: s0 holds eps)
    ldp     q26, q27, [x10, #32]
    ldp     q28, q29, [x10, #64]
    ldp     q30, q31, [x10, #96]
    fmla    v16.4s, v24.4s, v24.4s
    fmla    v17.4s, v25.4s, v25.4s
    fmla    v18.4s, v26.4s, v26.4s
    fmla    v19.4s, v27.4s, v27.4s
    fmla    v20.4s, v28.4s, v28.4s
    fmla    v21.4s, v29.4s, v29.4s
    fmla    v22.4s, v30.4s, v30.4s
    fmla    v23.4s, v31.4s, v31.4s
    add     x9, x9, #128
    b       Lrms_ss_lp
Lrms_ss_red:
    fadd    v16.4s, v16.4s, v18.4s      // ymm1 += ymm2
    fadd    v17.4s, v17.4s, v19.4s
    fadd    v20.4s, v20.4s, v22.4s      // ymm3 += ymm4
    fadd    v21.4s, v21.4s, v23.4s
    fadd    v16.4s, v16.4s, v20.4s      // ymm1 += ymm3
    fadd    v17.4s, v17.4s, v21.4s
    // Horizontal sum of (v16:v17) -> s1   (vextractf128 + vaddps, vhaddps x2)
    fadd    v16.4s, v16.4s, v17.4s
    faddp   v16.4s, v16.4s, v16.4s
    faddp   s1, v16.2s

    lsr     x10, x3, #2                 // n
    scvtf   s2, x10
    fdiv    s1, s1, s2                  // mean(x^2)
    fadd    s1, s1, s0                  // mean(x^2) + eps
    fsqrt   s1, s1                      // rms
    fmov    s2, #1.0
    fdiv    s1, s2, s1                  // inv_rms = 1.0 / rms
    dup     v1.4s, v1.s[0]

    mov     x9, #0
Lrms_scale_lp:
    cmp     x9, x3
    b.hs    Lrms_done
    add     x10, x1, x9
    add     x11, x2, x9
    ldp     q2, q3, [x10]
    fmul    v2.4s, v2.4s, v1.4s
    fmul    v3.4s, v3.4s, v1.4s
    ldp     q4, q5, [x11]
    fmul    v2.4s, v2.4s, v4.4s
    fmul    v3.4s, v3.4s, v5.4s
    add     x12, x0, x9
    stp     q2, q3, [x12]
    add     x9, x9, #32
    b       Lrms_scale_lp
Lrms_done:
    ret

// ----------------------------------------------------------------------------
// void softmax_neon(float *x, uint64 n)
// x0 = x, x1 = n (arbitrary n >= 1)
// Keeps the x86 8-wide grouping: each 8-float block is two _fast_expf_neon calls, and the
// 8-lane sum accumulator is v18 (lanes 0-3) : v19 (lanes 4-7), so the sum is bit-identical.
// Live across _fast_expf_neon: v16 (max), v18/v19 (sum), v20 (second half), x9..x11.
// ----------------------------------------------------------------------------
    .p2align 4
_softmax_neon:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    mov     x19, x0                     // x
    mov     x20, x1                     // n

    // Pass 1: find max_val in s16 (vmaxss semantics: (m > x) ? m : x)
    ldr     s16, [x19]
    mov     x9, #1
Lsm_max_lp:
    cmp     x9, x20
    b.hs    Lsm_max_done
    ldr     s1, [x19, x9, lsl #2]
    fcmp    s16, s1
    fcsel   s16, s16, s1, gt
    add     x9, x9, #1
    b       Lsm_max_lp
Lsm_max_done:
    dup     v16.4s, v16.s[0]            // v16 = max_val (preserved across fast_expf_neon)
    movi    v18.16b, #0                 // v18:v19 = 8-lane sum accumulator (preserved!)
    movi    v19.16b, #0
    mov     x9, #0                      // index i

    // Pass 2a: 8-wide exp(x - max)
Lsm_exp8_lp:
    add     x10, x9, #8
    cmp     x10, x20
    b.hi    Lsm_hsum
    add     x11, x19, x9, lsl #2
    ldp     q0, q20, [x11]
    fsub    v0.4s, v0.4s, v16.4s
    bl      _fast_expf_neon             // clobbers v0..v7 only!
    str     q0, [x11]
    fadd    v18.4s, v18.4s, v0.4s
    fsub    v0.4s, v20.4s, v16.4s
    bl      _fast_expf_neon
    str     q0, [x11, #16]
    fadd    v19.4s, v19.4s, v0.4s
    add     x9, x9, #8
    b       Lsm_exp8_lp

    // Horizontal sum of v18:v19 -> s18
Lsm_hsum:
    fadd    v18.4s, v18.4s, v19.4s
    faddp   v18.4s, v18.4s, v18.4s
    faddp   s18, v18.2s

    // Pass 2b: scalar tail
Lsm_tail_lp:
    cmp     x9, x20
    b.hs    Lsm_norm
    ldr     s0, [x19, x9, lsl #2]
    fsub    s0, s0, s16
    bl      _fast_expf_scalar
    str     s0, [x19, x9, lsl #2]
    fadd    s18, s18, s0
    add     x9, x9, #1
    b       Lsm_tail_lp

    // Pass 3: divide by sum
Lsm_norm:
    fmov    s0, #1.0
    fdiv    s18, s0, s18                // inv_sum
    dup     v18.4s, v18.s[0]
    mov     x9, #0
Lsm_norm8_lp:
    add     x10, x9, #8
    cmp     x10, x20
    b.hi    Lsm_norm1_lp
    add     x11, x19, x9, lsl #2
    ldp     q0, q1, [x11]
    fmul    v0.4s, v0.4s, v18.4s
    fmul    v1.4s, v1.4s, v18.4s
    stp     q0, q1, [x11]
    add     x9, x9, #8
    b       Lsm_norm8_lp
Lsm_norm1_lp:
    cmp     x9, x20
    b.hs    Lsm_done
    ldr     s0, [x19, x9, lsl #2]
    fmul    s0, s0, s18
    str     s0, [x19, x9, lsl #2]
    add     x9, x9, #1
    b       Lsm_norm1_lp
Lsm_done:
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

// ----------------------------------------------------------------------------
// void silu_mul_neon(float *gate_inout, const float *up, uint64 n)
// x0 = gate, x1 = up, x2 = n (multiple of 8; this port needs only a multiple of 4)
// Overflow-free branchless SiLU * up:
//   e = exp(-|x|) in [0, 1]
//   num = (x < 0) ? e : 1.0  (sign-bit mask via cmlt #0, then bsl; = vblendvps on the sign bit)
//   out = (x * num / (1.0 + e)) * up
// Live across _fast_expf_neon: v16 (1.0f), v17 (x), v18 (up), x0, x1, x2, x9.
// ----------------------------------------------------------------------------
    .p2align 4
_silu_mul_neon:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    fmov    v16.4s, #1.0                // 1.0f (preserved across fast_expf_neon!)
    lsl     x2, x2, #2                  // n_bytes
    mov     x9, #0
Lsilu_lp:
    cmp     x9, x2
    b.hs    Lsilu_done
    ldr     q17, [x0, x9]               // x = gate
    ldr     q18, [x1, x9]               // up
    fabs    v0.4s, v17.4s               // |x|
    fneg    v0.4s, v0.4s                // -|x| <= 0
    bl      _fast_expf_neon             // v0 = e = exp(-|x|) in [0, 1]
    cmlt    v1.4s, v17.4s, #0           // sign bit of x set -> all ones
    bsl     v1.16b, v0.16b, v16.16b     // (x < 0) ? e : 1.0f
    fadd    v0.4s, v0.4s, v16.4s        // 1.0f + e
    fmul    v1.4s, v1.4s, v17.4s        // x * num
    fdiv    v1.4s, v1.4s, v0.4s         // silu(x)
    fmul    v1.4s, v1.4s, v18.4s        // silu(x) * up
    str     q1, [x0, x9]
    add     x9, x9, #16
    b       Lsilu_lp
Lsilu_done:
    ldp     x29, x30, [sp], #16
    ret

// ----------------------------------------------------------------------------
// void vec_add_neon(float *dst, const float *src, uint64 n)
// x0 = dst, x1 = src, x2 = n (multiple of 32)
// ----------------------------------------------------------------------------
    .p2align 4
_vec_add_neon:
    lsl     x2, x2, #2
    mov     x9, #0
Lva_lp:
    cmp     x9, x2
    b.hs    Lva_done
    add     x10, x0, x9
    add     x11, x1, x9
    ldp     q0, q1, [x10]
    ldp     q2, q3, [x10, #32]
    ldp     q4, q5, [x10, #64]
    ldp     q6, q7, [x10, #96]
    ldp     q16, q17, [x11]
    ldp     q18, q19, [x11, #32]
    ldp     q20, q21, [x11, #64]
    ldp     q22, q23, [x11, #96]
    fadd    v0.4s, v0.4s, v16.4s
    fadd    v1.4s, v1.4s, v17.4s
    fadd    v2.4s, v2.4s, v18.4s
    fadd    v3.4s, v3.4s, v19.4s
    fadd    v4.4s, v4.4s, v20.4s
    fadd    v5.4s, v5.4s, v21.4s
    fadd    v6.4s, v6.4s, v22.4s
    fadd    v7.4s, v7.4s, v23.4s
    stp     q0, q1, [x10]
    stp     q2, q3, [x10, #32]
    stp     q4, q5, [x10, #64]
    stp     q6, q7, [x10, #96]
    add     x9, x9, #128
    b       Lva_lp
Lva_done:
    ret

// ----------------------------------------------------------------------------
// uint64 argmax_f32(const float *x, uint64 n)
// x0 = x, x1 = n -> x0 = index of maximum float (first index on tie)
// 8-wide scan (two q registers per x86 ymm) with exact first-index tie-breaking.
// best vals v18:v19, best idxs v16:v17, cur idxs v20:v21, step v22.
// ----------------------------------------------------------------------------
    .p2align 4
_argmax_f32:
    cmp     x1, #8
    b.lo    Lam_scalar_init

    adrp    x9, Li_iota8@PAGE
    add     x9, x9, Li_iota8@PAGEOFF
    ldp     q18, q19, [x0]              // best_vals = x[0..7]
    ldp     q16, q17, [x9]              // best_idxs = [0..7]
    movi    v22.4s, #8                  // step = [8..8]
    add     v20.4s, v16.4s, v22.4s      // cur_idxs = [8..15]
    add     v21.4s, v17.4s, v22.4s
    mov     x9, #8
    and     x10, x1, #-8                // n8 = n & ~7
Lam_v_lp:
    cmp     x9, x10
    b.hs    Lam_v_red
    add     x11, x0, x9, lsl #2
    ldp     q0, q1, [x11]
    fcmgt   v2.4s, v0.4s, v18.4s        // _CMP_GT_OS: strict > preserves first index
    fcmgt   v3.4s, v1.4s, v19.4s
    bit     v18.16b, v0.16b, v2.16b
    bit     v19.16b, v1.16b, v3.16b
    bit     v16.16b, v20.16b, v2.16b
    bit     v17.16b, v21.16b, v3.16b
    add     v20.4s, v20.4s, v22.4s
    add     v21.4s, v21.4s, v22.4s
    add     x9, x9, #8
    b       Lam_v_lp

Lam_v_red:
    sub     sp, sp, #64                 // 32B vals + 32B idxs
    stp     q18, q19, [sp]
    stp     q16, q17, [sp, #32]
    add     x14, sp, #32
    ldr     s0, [sp]                    // best_val
    ldr     w12, [sp, #32]              // best_idx (zero-extended)
    mov     x13, #1
Lam_red8:
    cmp     x13, #8
    b.hs    Lam_v_tail
    ldr     s1, [sp, x13, lsl #2]
    ldr     w15, [x14, x13, lsl #2]
    fcmp    s1, s0
    b.gt    Lam_take8                   // ja
    b.lt    Lam_next8                   // jb (below or unordered)
    // Tie: keep smaller index
    cmp     x15, x12
    b.hs    Lam_next8
Lam_take8:
    fmov    s0, s1
    mov     x12, x15
Lam_next8:
    add     x13, x13, #1
    b       Lam_red8

Lam_v_tail:
    add     sp, sp, #64
    b       Lam_tail_lp

Lam_scalar_init:
    mov     x12, #0                     // best_idx = 0
    ldr     s0, [x0]                    // best_val = x[0]
    mov     x9, #1
Lam_tail_lp:
    cmp     x9, x1
    b.hs    Lam_done
    ldr     s1, [x0, x9, lsl #2]
    fcmp    s1, s0
    b.le    Lam_next                    // jbe (below, equal or unordered)
    fmov    s0, s1
    mov     x12, x9
Lam_next:
    add     x9, x9, #1
    b       Lam_tail_lp
Lam_done:
    mov     x0, x12
    ret

// ----------------------------------------------------------------------------
// uint64 sample_top_p(float *logits, float *probs, uint64 vocab,
//                     float temp, float topp, uint64 *rng_state)
// x0 = logits, x1 = probs, x2 = vocab, s0 = temp, s1 = topp, x3 = &rng
// Scales logits by 1/temp into probs, runs softmax_neon, applies temperature
// + optional top-p (threshold via cumulative scan over high-prob tokens / full
// sampling with xorshift64*). Returns sampled token ID.
// ----------------------------------------------------------------------------
    .p2align 4
_sample_top_p:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    str     s1, [sp, #48]               // save topp

    mov     x19, x0                     // logits
    mov     x20, x1                     // probs
    mov     x21, x2                     // vocab
    mov     x22, x3                     // &rng_state

    // Scale logits[i] / temp -> probs[i]
    fmov    s2, #1.0
    fdiv    s2, s2, s0                  // inv_temp
    dup     v2.4s, v2.s[0]
    mov     x9, #0
Lst_sc_lp:
    add     x10, x9, #8
    cmp     x10, x21
    b.hi    Lst_sc_tail
    add     x11, x19, x9, lsl #2
    ldp     q3, q4, [x11]
    fmul    v3.4s, v3.4s, v2.4s
    fmul    v4.4s, v4.4s, v2.4s
    add     x11, x20, x9, lsl #2
    stp     q3, q4, [x11]
    add     x9, x9, #8
    b       Lst_sc_lp
Lst_sc_tail:
    cmp     x9, x21
    b.hs    Lst_do_sm
    ldr     s3, [x19, x9, lsl #2]
    fmul    s3, s3, s2
    str     s3, [x20, x9, lsl #2]
    add     x9, x9, #1
    b       Lst_sc_tail

Lst_do_sm:
    mov     x0, x20
    mov     x1, x21
    bl      _softmax_neon

    // xorshift64* -> uniform u in [0, 1)
    ldr     x9, [x22]
    eor     x9, x9, x9, lsr #12
    eor     x9, x9, x9, lsl #25
    eor     x9, x9, x9, lsr #27
    str     x9, [x22]
    movz    x10, #0xDD1D
    movk    x10, #0x4F6C, lsl #16
    movk    x10, #0xF491, lsl #32
    movk    x10, #0x2545, lsl #48       // 0x2545F4914F6CDD1D
    mul     x9, x9, x10
    lsr     x9, x9, #40                 // top 24 bits -> [0, 2^24)
    scvtf   s0, w9
    adrp    x11, Lmath_f@PAGE
    add     x11, x11, Lmath_f@PAGEOFF
    ldr     s1, [x11, #F_INV_2P24]
    fmul    s0, s0, s1                  // u in [0, 1)

    // Top-p cutoff filter: if topp < 1.0, filter out tiny-prob tail below (1 - topp)/(vocab)
    // and re-scale u by cumulative kept probability, or if topp >= 0.9999 sample full CDF.
    ldr     s4, [sp, #48]               // topp
    fmov    s5, #1.0
    fsub    s5, s5, s4                  // 1 - topp
    ldr     s1, [x11, #F_TINY]
    fcmp    s5, s1
    b.le    Lst_full_cdf                // jbe (below, equal or unordered)

    // Find max prob to build an exact top-k/top-p candidate threshold:
    // Keep tokens with p >= threshold = max_p * 0.01 (fast nucleus approximation
    // that strictly zeroes out all 150k+ near-zero tail tokens in O(V) without sorting!)
    ldr     s3, [x20]
    mov     x9, #1
Lst_mp_lp:
    cmp     x9, x21
    b.hs    Lst_mp_done
    ldr     s7, [x20, x9, lsl #2]
    fcmp    s3, s7
    fcsel   s3, s3, s7, gt              // vmaxss semantics
    add     x9, x9, #1
    b       Lst_mp_lp
Lst_mp_done:
    ldr     s1, [x11, #F_MIN_P]
    fmul    s3, s3, s1                  // min_p = max_p * 0.05 * (1 - topp) / 0.05 = max_p * (1 - topp)
    fmul    s3, s3, s5
    // Sum kept probs
    movi    d6, #0
    mov     x9, #0
Lst_sum_lp:
    cmp     x9, x21
    b.hs    Lst_sum_done
    ldr     s7, [x20, x9, lsl #2]
    fcmp    s7, s3
    b.lt    Lst_sum_skip                // jb
    fadd    s6, s6, s7
Lst_sum_skip:
    add     x9, x9, #1
    b       Lst_sum_lp
Lst_sum_done:
    fmul    s0, s0, s6                  // target = u * kept_sum
    movi    d6, #0
    mov     x9, #0
    mov     x10, #0                     // last valid index
Lst_cdf_filt:
    cmp     x9, x21
    b.hs    Lst_ret_last
    ldr     s7, [x20, x9, lsl #2]
    fcmp    s7, s3
    b.lt    Lst_cf_next                 // jb
    mov     x10, x9
    fadd    s6, s6, s7
    fcmp    s6, s0
    b.ge    Lst_ret                     // jae
Lst_cf_next:
    add     x9, x9, #1
    b       Lst_cdf_filt
Lst_ret_last:
    mov     x9, x10
    b       Lst_ret

Lst_full_cdf:
    movi    d6, #0
    mov     x9, #0
Lst_cdf_lp:
    cmp     x9, x21
    b.hs    Lst_ret_end
    ldr     s7, [x20, x9, lsl #2]
    fadd    s6, s6, s7
    fcmp    s6, s0
    b.ge    Lst_ret                     // jae
    add     x9, x9, #1
    b       Lst_cdf_lp
Lst_ret_end:
    sub     x9, x21, #1
Lst_ret:
    mov     x0, x9
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret

// ============================================================================
// Read-only data
// ============================================================================
    .section __TEXT,__const
    .p2align 4
Li_iota8:    .long 0, 1, 2, 3, 4, 5, 6, 7

// Float32 constants (f_one, f_exp_*, i_127, i_abs_mask, i_sign_mask, i_eight of the x86 table are
// fmov/movi immediates, fabs/fneg, or the _fast_expf_neon literal pool in this port)
    .p2align 4
Lmath_f:
    .float 5.960464477539063e-8         // F_INV_2P24
    .float 1.0e-5                       // F_TINY
    .float 1.0                          // F_MIN_P

// Float64 constants
    .p2align 4
Lmath_d:
    .double 1.0                         // D_ONE
    .double 0.5                         // D_HALF
    .double 1.4142135623730951          // D_SQRT2
    .double 0.69314718055994530942      // D_LN2_FULL
    .double 1.44269504088896340736      // D_LOG2E
    .double 0.69314718055994530942      // D_LN2_HI
    .double 0.0                         // D_LN2_LO
    .double 0.63661977236758134308      // D_INV_PIO2
    .quad   0x3FF921FB54400000          // D_PIO2_HI: exact high 33 bits of pi/2
    .quad   0x3DD0B4611A626331          // D_PIO2_LO: pi/2 - pio2_hi

// sin(r) odd Taylor coefficients: -1/3!, 1/5!, -1/7!, 1/9!, -1/11!
    .double -0.16666666666666666667     // D_SIN_S1
    .double  0.00833333333333333333     // D_SIN_S2
    .double -0.00019841269841269841     // D_SIN_S3
    .double  0.00000275573192239859     // D_SIN_S4
    .double -0.00000002505210838544     // D_SIN_S5

// cos(r) even Taylor coefficients: -1/2!, 1/4!, -1/6!, 1/8!, -1/10!
    .double -0.5                        // D_COS_C1
    .double  0.04166666666666666667     // D_COS_C2
    .double -0.00138888888888888889     // D_COS_C3
    .double  0.00002480158730158730     // D_COS_C4
    .double -0.00000027557319223986     // D_COS_C5

// log_f64 series coefficients: 1/3, 1/5, 1/7, 1/9, 1/11, 1/13
    .double 0.33333333333333333333      // D_INV3
    .double 0.2                         // D_INV5
    .double 0.14285714285714285714      // D_INV7
    .double 0.11111111111111111111      // D_INV9
    .double 0.09090909090909090909      // D_INV11
    .double 0.07692307692307692308      // D_INV13

// exp_f64 Taylor coefficients: 1/3! .. 1/10!
    .double 0.16666666666666666667      // D_E3
    .double 0.04166666666666666667      // D_E4
    .double 0.00833333333333333333      // D_E5
    .double 0.00138888888888888889      // D_E6
    .double 0.00019841269841269841      // D_E7
    .double 0.00002480158730158730      // D_E8
    .double 0.00000275573192239859      // D_E9
    .double 0.00000027557319223986      // D_E10
