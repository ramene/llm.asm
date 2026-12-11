// ============================================================================
// test_math.S -- Standalone binary to unit-test the AArch64/NEON math
// primitives (fast_expf_neon, fast_sincosf, init_rope_freqs, rmsnorm_neon,
// silu_mul_neon, quantize_x_q8_0, matmul_q8_0_range) against Python.
// Port of 01-qwen3-inference/test_math.asm; driven by scripts/test_math.py.
//
// Protocol: reads raw float32 inputs from stdin, writes raw float32 outputs
// to stdout:
//   stdin : [64 floats for exp] [64 floats for sincos] [128 floats x + 128 floats w for rmsnorm]
//           [64 floats gate + 64 floats up for silu_mul]
//           [64 floats x_vec + 8x64 Q8_0 v1 fp32-scale rows (8*72=576B)
//            + 8x64 Q8_0 v2 fp16-scale rows (8*68=544B)]
//   stdout: [64 exp_out] [64 sin_out] [64 cos_out] [64 rope_inv_freq f64 (512B)]
//           [128 rmsnorm_out] [64 silu_out] [8 matmul_v1_out] [8 matmul_v2_out]
// Only the FAST_Q8=1 (Q8_0 x Q8_0) matmul path exists on arm64.
// ============================================================================

#include "constants.h"

#define IN_TOTAL_BYTES (2304 + 576 + 544)

// Offsets inside the contiguous input block (read in one read_all)
#define IN_EXP      0       // 64 f32
#define IN_SC       256     // 64 f32
#define IN_RMS_X    512     // 128 f32
#define IN_RMS_W    1024    // 128 f32
#define IN_GATE     1536    // 64 f32
#define IN_UP       1792    // 64 f32
#define IN_MM_X     2048    // 64 f32
#define IN_MM_W     2304    // 8 * (64 + 8) v1 fp32 scales
#define IN_MM_W16   2880    // 8 * (64 + 4) v2 fp16 scales

// Offsets inside the output block
#define OUT_EXP     0       // 64 f32
#define OUT_SIN     256     // 64 f32
#define OUT_COS     512     // 64 f32
#define OUT_ROPE    768     // 64 f64
#define OUT_RMS     1280    // 128 f32
#define OUT_MM      1792    // 8 f32
#define OUT_MM16    1824    // 8 f32
#define OUT_TOTAL   1856

    .text

// ----------------------------------------------------------------------------
// read_all(buf=x0, len=x1) from fd 0; raw read, EINTR retried, stops on
// EOF or error (same as x86).
// ----------------------------------------------------------------------------
    .p2align 4
read_all:
    mov     x9, x0              // cursor (kernel keeps all but x0/x1)
    mov     x10, x1             // remaining
1:  cbz     x10, 3f
    mov     x0, #0              // stdin
    mov     x1, x9
    mov     x2, x10
    mov     x16, #SYS_read
    svc     #0x80
    b.cc    2f
    cmp     x0, #EINTR          // carry set: x0 = positive errno
    b.eq    1b
    b       3f
2:  cbz     x0, 3f              // EOF
    add     x9, x9, x0
    sub     x10, x10, x0
    b       1b
3:  ret

// ----------------------------------------------------------------------------
// int main(void)
// x19 = loop offset, x20 = input block, x21 = output block
// ----------------------------------------------------------------------------
    .globl _main
    .p2align 4
_main:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]

    adrp    x20, tm_in@PAGE
    add     x20, x20, tm_in@PAGEOFF
    adrp    x21, tm_out@PAGE
    add     x21, x21, tm_out@PAGEOFF

    // Read all test inputs in one chunk
    mov     x0, x20
    mov     x1, #IN_TOTAL_BYTES
    bl      read_all

    // 1. fast_expf_neon on 64 floats (16 iterations of 4 floats; x86 did 8 x 8).
    //    Private contract: v0.4s in/out, clobbers only v0-v7.
    mov     x19, #0
Lexp_lp:
    cmp     x19, #256
    b.hs    Ldo_sincos
    add     x9, x20, #IN_EXP
    ldr     q0, [x9, x19]
    bl      _fast_expf_neon
    add     x9, x21, #OUT_EXP
    str     q0, [x9, x19]
    add     x19, x19, #16
    b       Lexp_lp

    // 2. fast_sincosf on 64 floats: s0 -> s0 = sin, s1 = cos
Ldo_sincos:
    mov     x19, #0
Lsc_lp:
    cmp     x19, #64
    b.hs    Ldo_rope
    add     x9, x20, #IN_SC
    ldr     s0, [x9, x19, lsl #2]
    bl      _fast_sincosf
    add     x9, x21, #OUT_SIN
    str     s0, [x9, x19, lsl #2]
    add     x9, x21, #OUT_COS
    str     s1, [x9, x19, lsl #2]
    add     x19, x19, #1
    b       Lsc_lp

    // 3. init_rope_freqs(out_rope, 128, 1000000.0f)
Ldo_rope:
    add     x0, x21, #OUT_ROPE
    mov     x1, #128
    adrp    x9, tm_f_theta@PAGE
    ldr     s0, [x9, tm_f_theta@PAGEOFF]
    bl      _init_rope_freqs

    // 4. rmsnorm_neon(out_rms, in_rms_x, in_rms_w, 128, 1e-6f)
    add     x0, x21, #OUT_RMS
    add     x1, x20, #IN_RMS_X
    add     x2, x20, #IN_RMS_W
    mov     x3, #128
    adrp    x9, tm_f_eps@PAGE
    ldr     s0, [x9, tm_f_eps@PAGEOFF]
    bl      _rmsnorm_neon

    // 5. silu_mul_neon(in_gate, in_up, 64) -> result in place in in_gate
    add     x0, x20, #IN_GATE
    add     x1, x20, #IN_UP
    mov     x2, #64
    bl      _silu_mul_neon

    // 6. matmul_q8_0_range (8 rows x 64 cols): v1 fp32 scales + v2 fp16 scales
    add     x0, x20, #IN_MM_X
    mov     x1, #64
    bl      _quantize_x_q8_0

    mov     x0, #0
    bl      _matmul_set_fp16
    add     x0, x20, #IN_MM_W
    add     x1, x20, #IN_MM_X
    add     x2, x21, #OUT_MM
    mov     x3, #64             // K
    mov     x4, #0              // r0 = 0
    mov     x5, #8              // r1 = 8
    bl      _matmul_q8_0_range

    mov     x0, #1
    bl      _matmul_set_fp16
    add     x0, x20, #IN_MM_W16
    add     x1, x20, #IN_MM_X
    add     x2, x21, #OUT_MM16
    mov     x3, #64             // K
    mov     x4, #0              // r0 = 0
    mov     x5, #8              // r1 = 8
    bl      _matmul_q8_0_range

    // Write all outputs to stdout (same order as x86)
    mov     x0, #1
    add     x1, x21, #OUT_EXP
    mov     x2, #256            // 64 f32
    bl      _sys_write_all

    mov     x0, #1
    add     x1, x21, #OUT_SIN
    mov     x2, #256            // 64 f32
    bl      _sys_write_all

    mov     x0, #1
    add     x1, x21, #OUT_COS
    mov     x2, #256            // 64 f32
    bl      _sys_write_all

    mov     x0, #1
    add     x1, x21, #OUT_ROPE
    mov     x2, #512            // 64 f64
    bl      _sys_write_all

    mov     x0, #1
    add     x1, x21, #OUT_RMS
    mov     x2, #512            // 128 f32
    bl      _sys_write_all

    mov     x0, #1
    add     x1, x20, #IN_GATE
    mov     x2, #256            // 64 f32 (silu_mul output, in place)
    bl      _sys_write_all

    mov     x0, #1
    add     x1, x21, #OUT_MM
    mov     x2, #32             // 8 f32 (v1 fp32 scales)
    bl      _sys_write_all

    mov     x0, #1
    add     x1, x21, #OUT_MM16
    mov     x2, #32             // 8 f32 (v2 fp16 scales)
    bl      _sys_write_all

    mov     x0, #0
    bl      _sys_exit_group     // does not return

    .section __TEXT,__const
    .p2align 2
tm_f_theta: .float 1000000.0
tm_f_eps:   .float 1.0e-6

// Contiguous zeroed blocks, 64-byte aligned (x86: alignb 64 in .bss)
    .zerofill __DATA,__bss,tm_in,IN_TOTAL_BYTES,6
    .zerofill __DATA,__bss,tm_out,OUT_TOTAL,6
