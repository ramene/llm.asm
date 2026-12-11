// Test shims for the PRIVATE-contract functions _fast_expf_neon / _fast_expf_scalar.
// void expf_shim(const float *in4, float *out4, uint64_t *before, uint64_t *after)
// void expf_scalar_shim(const float *in1, float *out4, uint64_t *before, uint64_t *after)
// Fills x4..x17, x19..x28 and v8..v31 with patterns, dumps x0..x29 + NZCV + q8..q31 (640 B)
// before and after the call, so C can check the "clobbers only v0..v7, no GPR" contract.

.macro DUMP base
    stp     x0, x1, [\base, #0]
    stp     x2, x3, [\base, #16]
    stp     x4, x5, [\base, #32]
    stp     x6, x7, [\base, #48]
    stp     x8, x9, [\base, #64]
    stp     x10, x11, [\base, #80]
    stp     x12, x13, [\base, #96]
    stp     x14, x15, [\base, #112]
    stp     x16, x17, [\base, #128]
    stp     x18, x19, [\base, #144]
    stp     x20, x21, [\base, #160]
    stp     x22, x23, [\base, #176]
    stp     x24, x25, [\base, #192]
    stp     x26, x27, [\base, #208]
    stp     x28, x29, [\base, #224]
    mrs     x30, nzcv
    str     x30, [\base, #240]
    stp     q8, q9, [\base, #256]
    stp     q10, q11, [\base, #288]
    stp     q12, q13, [\base, #320]
    stp     q14, q15, [\base, #352]
    stp     q16, q17, [\base, #384]
    stp     q18, q19, [\base, #416]
    stp     q20, q21, [\base, #448]
    stp     q22, q23, [\base, #480]
    stp     q24, q25, [\base, #512]
    stp     q26, q27, [\base, #544]
    stp     q28, q29, [\base, #576]
    stp     q30, q31, [\base, #608]
.endm

.macro FILL
    movz    x9, #4360
    movk    x9, #0xBEEF, lsl #32
    movk    x9, #3848, lsl #48
    dup     v8.2d, x9
    movz    x9, #4361
    movk    x9, #0xBEEF, lsl #32
    movk    x9, #3849, lsl #48
    dup     v9.2d, x9
    movz    x9, #4362
    movk    x9, #0xBEEF, lsl #32
    movk    x9, #3850, lsl #48
    dup     v10.2d, x9
    movz    x9, #4363
    movk    x9, #0xBEEF, lsl #32
    movk    x9, #3851, lsl #48
    dup     v11.2d, x9
    movz    x9, #4364
    movk    x9, #0xBEEF, lsl #32
    movk    x9, #3852, lsl #48
    dup     v12.2d, x9
    movz    x9, #4365
    movk    x9, #0xBEEF, lsl #32
    movk    x9, #3853, lsl #48
    dup     v13.2d, x9
    movz    x9, #4366
    movk    x9, #0xBEEF, lsl #32
    movk    x9, #3854, lsl #48
    dup     v14.2d, x9
    movz    x9, #4367
    movk    x9, #0xBEEF, lsl #32
    movk    x9, #3855, lsl #48
    dup     v15.2d, x9
    movz    x9, #4368
    movk    x9, #0xBEEF, lsl #32
    movk    x9, #3856, lsl #48
    dup     v16.2d, x9
    movz    x9, #4369
    movk    x9, #0xBEEF, lsl #32
    movk    x9, #3857, lsl #48
    dup     v17.2d, x9
    movz    x9, #4370
    movk    x9, #0xBEEF, lsl #32
    movk    x9, #3858, lsl #48
    dup     v18.2d, x9
    movz    x9, #4371
    movk    x9, #0xBEEF, lsl #32
    movk    x9, #3859, lsl #48
    dup     v19.2d, x9
    movz    x9, #4372
    movk    x9, #0xBEEF, lsl #32
    movk    x9, #3860, lsl #48
    dup     v20.2d, x9
    movz    x9, #4373
    movk    x9, #0xBEEF, lsl #32
    movk    x9, #3861, lsl #48
    dup     v21.2d, x9
    movz    x9, #4374
    movk    x9, #0xBEEF, lsl #32
    movk    x9, #3862, lsl #48
    dup     v22.2d, x9
    movz    x9, #4375
    movk    x9, #0xBEEF, lsl #32
    movk    x9, #3863, lsl #48
    dup     v23.2d, x9
    movz    x9, #4376
    movk    x9, #0xBEEF, lsl #32
    movk    x9, #3864, lsl #48
    dup     v24.2d, x9
    movz    x9, #4377
    movk    x9, #0xBEEF, lsl #32
    movk    x9, #3865, lsl #48
    dup     v25.2d, x9
    movz    x9, #4378
    movk    x9, #0xBEEF, lsl #32
    movk    x9, #3866, lsl #48
    dup     v26.2d, x9
    movz    x9, #4379
    movk    x9, #0xBEEF, lsl #32
    movk    x9, #3867, lsl #48
    dup     v27.2d, x9
    movz    x9, #4380
    movk    x9, #0xBEEF, lsl #32
    movk    x9, #3868, lsl #48
    dup     v28.2d, x9
    movz    x9, #4381
    movk    x9, #0xBEEF, lsl #32
    movk    x9, #3869, lsl #48
    dup     v29.2d, x9
    movz    x9, #4382
    movk    x9, #0xBEEF, lsl #32
    movk    x9, #3870, lsl #48
    dup     v30.2d, x9
    movz    x9, #4383
    movk    x9, #0xBEEF, lsl #32
    movk    x9, #3871, lsl #48
    dup     v31.2d, x9
    movz    x4, #40964
    movk    x4, #0x5A5A, lsl #32
    movz    x5, #40965
    movk    x5, #0x5A5A, lsl #32
    movz    x6, #40966
    movk    x6, #0x5A5A, lsl #32
    movz    x7, #40967
    movk    x7, #0x5A5A, lsl #32
    movz    x8, #40968
    movk    x8, #0x5A5A, lsl #32
    movz    x9, #40969
    movk    x9, #0x5A5A, lsl #32
    movz    x10, #40970
    movk    x10, #0x5A5A, lsl #32
    movz    x11, #40971
    movk    x11, #0x5A5A, lsl #32
    movz    x12, #40972
    movk    x12, #0x5A5A, lsl #32
    movz    x13, #40973
    movk    x13, #0x5A5A, lsl #32
    movz    x14, #40974
    movk    x14, #0x5A5A, lsl #32
    movz    x15, #40975
    movk    x15, #0x5A5A, lsl #32
    movz    x16, #40976
    movk    x16, #0x5A5A, lsl #32
    movz    x17, #40977
    movk    x17, #0x5A5A, lsl #32
    movz    x19, #40979
    movk    x19, #0x5A5A, lsl #32
    movz    x20, #40980
    movk    x20, #0x5A5A, lsl #32
    movz    x21, #40981
    movk    x21, #0x5A5A, lsl #32
    movz    x22, #40982
    movk    x22, #0x5A5A, lsl #32
    movz    x23, #40983
    movk    x23, #0x5A5A, lsl #32
    movz    x24, #40984
    movk    x24, #0x5A5A, lsl #32
    movz    x25, #40985
    movk    x25, #0x5A5A, lsl #32
    movz    x26, #40986
    movk    x26, #0x5A5A, lsl #32
    movz    x27, #40987
    movk    x27, #0x5A5A, lsl #32
    movz    x28, #40988
    movk    x28, #0x5A5A, lsl #32
    mov     x29, #0x77
    cmp     x4, x5                      // some NZCV state
.endm

.macro SHIM name, target, ldins
    .globl \name
    .p2align 4
\name:
    stp     x29, x30, [sp, #-160]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    stp     d8, d9, [sp, #96]
    stp     d10, d11, [sp, #112]
    stp     d12, d13, [sp, #128]
    stp     d14, d15, [sp, #144]
    str     x29, [sp, #-16]!            // keep our frame pointer (x29 gets a pattern)
    FILL
    \ldins
    DUMP    x2
    bl      \target
    DUMP    x3
    str     q0, [x1]
    ldr     x29, [sp], #16
    ldp     d14, d15, [sp, #144]
    ldp     d12, d13, [sp, #128]
    ldp     d10, d11, [sp, #112]
    ldp     d8, d9, [sp, #96]
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #160
    ret
.endm

    .text
SHIM _expf_shim, _fast_expf_neon, "ldr q0, [x0]"
SHIM _expf_scalar_shim, _fast_expf_scalar, "ldr s0, [x0]"
