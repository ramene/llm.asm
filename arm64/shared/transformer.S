// ============================================================================
// transformer.S -- Full Qwen3-0.6B Transformer Forward Pass & Model Loader
// AArch64 (Apple-chip macOS) port of shared/transformer.asm.
//
// Implements exact Qwen3 architecture:
//   - Q8_0 tied embeddings + LM head
//   - 28 layers: RMSNorm -> Q/K/V (shared Q8_0 activation quant) -> per-head
//     QK-Norm -> split-half NeoX RoPE -> KV-cache -> GQA Attention (16Q/8KV)
//     -> O-proj + residual -> RMSNorm -> SwiGLU MLP + residual
//   - Final RMSNorm -> tied LM head logits
//
// Port notes:
//   - Only the FAST_Q8=1 path is ported (CONVENTIONS.md): head-major KV cache
//     + parallel GQA via _tp_gqa_attn / _gqa_attn_range. The x86 FAST_Q8=0
//     legacy serial-attention block (transformer.asm 628-753) is not ported.
//   - The BARE_METAL model_init variant (base, size, override) is not ported;
//     this file is the macOS path (open + fstat + mmap).
//   - Syscall wrappers return -errno (Linux convention), so x86 `js` maps to
//     `tbnz x0, #63`.
//   - Register map used throughout (x86 -> AArch64):
//       rbx -> x19 (&g_ctx), rbp -> x20, r12 -> x21, r13 -> x22, r14 -> x23,
//       r15 -> x24; scratch rax/rcx/rdx/... -> x9-x15 (never live across a bl).
// ============================================================================

#include "constants.h"

#ifndef FAST_Q8
#define FAST_Q8 1
#endif

#if !FAST_Q8
#error "arm64 port: only FAST_Q8=1 is ported (see CONVENTIONS.md)"
#endif

    .globl  _g_ctx
    .globl  _model_init
    .globl  _model_free
    .globl  _transformer_forward
    .globl  _gqa_attn_range

// Helper macro: align reg up to 64 bytes (x86 ALIGN64; the on-disk .asmbin
// layout is 64-byte aligned, so this stays 64 even though Apple lines are 128).
.macro ALIGN64_UP reg
    add     \reg, \reg, #63
    and     \reg, \reg, #-64
.endm

// ALLOC_BUF ctx_off, size_reg: x20 = running arena offset, x19 = &g_ctx
.macro ALLOC_BUF off, size
    ALIGN64_UP x20
    str     x20, [x19, #\off]
    add     x20, x20, \size
.endm

    .text

// ----------------------------------------------------------------------------
// int64 model_init(const char *path, uint64 max_seq_override)
// x0 = path, x1 = max_seq_override (0 = use header max_seq_len)
// Returns 0 on success, negative error code on failure:
//   -1 open/fstat failed, -2 mmap of the file failed, -3 bad header magic or
//   version, -4 arena mmap failed.
//
// Frame (208 bytes, SP 16B-aligned):
//   [sp +   0] x29, x30
//   [sp +  16] x19, x20
//   [sp +  32] x21, x22
//   [sp +  48] x23, x24
//   [sp +  64] struct stat (STAT_SIZE = 144 bytes; st_size at +96 on Darwin)
// Registers: x19 = &g_ctx, x20 = running arena offset (rbp),
//            x21 = max_seq_override (r12), x22 = fd (r13),
//            x23 = file size (r14), x24 = mmap base (r15)
// ----------------------------------------------------------------------------
#define MI_STAT     64
#define MI_FRAME    (MI_STAT + STAT_SIZE)

    .p2align 4
_model_init:
    stp     x29, x30, [sp, #-MI_FRAME]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]

    adrp    x19, _g_ctx@PAGE
    add     x19, x19, _g_ctx@PAGEOFF
    mov     x21, x1                     // max_seq_override

    // Open .asmbin read-only (x0 = path already)
    bl      _sys_openat_ro
    tbnz    x0, #63, Lmi_err
    mov     x22, x0                     // fd

    // fstat to get file size
    mov     x0, x22
    add     x1, sp, #MI_STAT
    bl      _sys_fstat
    tbnz    x0, #63, Lmi_err_close
    ldr     x23, [sp, #(MI_STAT + STAT_ST_SIZE)]   // file size (Darwin offset 96)

    // mmap entire .asmbin read-only (no MAP_POPULATE on Darwin; the x86
    // wrapper did not use it either)
    mov     x0, x23
    mov     x1, x22
    bl      _sys_mmap_file
    mov     x24, x0                     // mmap_base (or -errno)

    // Close fd (mmap keeps mapping alive)
    mov     x0, x22
    bl      _sys_close

    tbnz    x24, #63, Lmi_err_mmap

    // Verify header magic and version (v1 fp32 scales or v2 fp16 scales)
    ldr     w9, [x24, #HDR_MAGIC]
    movz    w10, #(ASMBIN_MAGIC & 0xFFFF)
    movk    w10, #((ASMBIN_MAGIC >> 16) & 0xFFFF), lsl #16
    cmp     w9, w10
    b.ne    Lmi_err_bad_hdr
    ldr     w9, [x24, #HDR_VERSION]
    cmp     w9, #ASMBIN_VERSION
    b.eq    Lmi_ver_ok
    cmp     w9, #ASMBIN_VERSION_V2
    b.ne    Lmi_err_bad_hdr
Lmi_ver_ok:
    ldr     w10, [x24, #HDR_FLAGS]
    tst     w10, #HDR_FLAG_FP16_SCALES
    cset    w11, ne                     // fp16 = (flags & FP16_SCALES) != 0
    cmp     w9, #ASMBIN_VERSION_V2
    b.lo    Lmi_store_scale_mode        // x86 jb (unsigned)
    mov     w11, #1                     // v2 always fp16 scales
Lmi_store_scale_mode:
    str     w11, [x19, #CTX_FP16_SCALES]
    add     w12, w11, #3                // 3 for fp32 (K>>3), 4 for fp16 (K>>4)
    str     w12, [x19, #CTX_SCALE_SHIFT]
    mov     w0, w11                     // zero-extends into x0 (x86 mov edi, ecx)
    bl      _matmul_set_fp16

    str     x24, [x19, #CTX_MMAP_BASE]
    str     x23, [x19, #CTX_MMAP_SIZE]

    // Load scalar dimensions from header (u32 -> zero-extended u64 ctx fields)
    ldr     w9, [x24, #HDR_DIM]
    str     x9, [x19, #CTX_DIM]
    ldr     w9, [x24, #HDR_HIDDEN_DIM]
    str     x9, [x19, #CTX_HIDDEN_DIM]
    ldr     w9, [x24, #HDR_N_LAYERS]
    str     x9, [x19, #CTX_N_LAYERS]
    ldr     w9, [x24, #HDR_N_HEADS]
    str     x9, [x19, #CTX_N_HEADS]
    ldr     w9, [x24, #HDR_N_KV_HEADS]
    str     x9, [x19, #CTX_N_KV_HEADS]
    ldr     w9, [x24, #HDR_HEAD_DIM]
    str     x9, [x19, #CTX_HEAD_DIM]

    // q_dim = n_heads * head_dim; kv_dim = n_kv_heads * head_dim
    ldr     x9, [x19, #CTX_N_HEADS]
    ldr     x10, [x19, #CTX_HEAD_DIM]
    mul     x9, x9, x10
    str     x9, [x19, #CTX_Q_DIM]
    ldr     x9, [x19, #CTX_N_KV_HEADS]
    mul     x9, x9, x10
    str     x9, [x19, #CTX_KV_DIM]

    ldr     w9, [x24, #HDR_VOCAB_SIZE]
    str     x9, [x19, #CTX_VOCAB_SIZE]
    ldr     w9, [x24, #HDR_MAX_SEQ_LEN]
    cbz     x21, Lmi_use_hdr_seq        // override == 0 -> header value
    cmp     x21, x9
    b.hi    Lmi_use_hdr_seq             // override > header -> header value (x86 ja)
    mov     x9, x21
Lmi_use_hdr_seq:
    str     x9, [x19, #CTX_MAX_SEQ]

    ldr     x9, [x24, #HDR_LAYER_STRIDE]
    str     x9, [x19, #CTX_LAYER_STRIDE]
    ldr     w9, [x24, #HDR_HT_MASK]
    str     x9, [x19, #CTX_HT_MASK]
    ldr     w9, [x24, #HDR_EOS_1]
    str     x9, [x19, #CTX_EOS_1]
    ldr     w9, [x24, #HDR_EOS_2]
    str     x9, [x19, #CTX_EOS_2]
    ldr     w9, [x24, #HDR_RMS_EPS]
    str     w9, [x19, #CTX_RMS_EPS]
    ldr     w9, [x24, #HDR_ROPE_THETA]
    str     w9, [x19, #CTX_ROPE_THETA]

    // Resolve pointers into mmap'd .asmbin
    ldr     x9, [x24, #HDR_OFF_TOKENIZER]
    add     x9, x9, x24                 // tok_base
    ldr     x10, [x9, #TOKH_OFF_B2T]
    add     x10, x10, x9
    str     x10, [x19, #CTX_B2T_PTR]
    ldr     x10, [x9, #TOKH_OFF_OFFSETS]
    add     x10, x10, x9
    str     x10, [x19, #CTX_TOK_OFFS_PTR]
    ldr     x10, [x9, #TOKH_OFF_BYTES]
    add     x10, x10, x9
    str     x10, [x19, #CTX_TOK_BYTES_PTR]
    ldr     x10, [x9, #TOKH_OFF_HT]
    add     x10, x10, x9
    str     x10, [x19, #CTX_HT_PTR]

    ldr     x9, [x24, #HDR_OFF_EMBED]
    add     x9, x9, x24
    str     x9, [x19, #CTX_EMB_PTR]
    ldr     x9, [x24, #HDR_OFF_LAYERS]
    add     x9, x9, x24
    str     x9, [x19, #CTX_LAYERS_PTR]
    ldr     x9, [x24, #HDR_OFF_FINAL_NORM]
    add     x9, x9, x24
    str     x9, [x19, #CTX_FINAL_NORM_PTR]

    // Compute single anonymous mmap arena size for all activation buffers + KV cache
    // First pass: compute exact aligned offsets (stored temporarily as relative offsets!)
    mov     x20, #0                     // running offset = 0

    ldr     x9, [x19, #CTX_DIM]
    lsl     x9, x9, #2                  // dim * 4
    ALLOC_BUF CTX_BUF_X, x9
    ALLOC_BUF CTX_BUF_XB, x9

    // Place buf_q, buf_k, buf_v CONTIGUOUSLY so Q+K+V execute in ONE fused matmul!
    ldr     x9, [x19, #CTX_Q_DIM]
    lsl     x9, x9, #2                  // q_dim * 4
    ALLOC_BUF CTX_BUF_Q, x9
    ldr     x9, [x19, #CTX_KV_DIM]
    lsl     x9, x9, #2                  // kv_dim * 4
    ALLOC_BUF CTX_BUF_K, x9
    ALLOC_BUF CTX_BUF_V, x9

    ldr     x9, [x19, #CTX_Q_DIM]
    lsl     x9, x9, #2                  // q_dim * 4
    ALLOC_BUF CTX_BUF_ATT_OUT, x9

    ldr     x9, [x19, #CTX_N_HEADS]
    ldr     x10, [x19, #CTX_MAX_SEQ]
    mul     x9, x9, x10
    lsl     x9, x9, #2                  // n_heads * max_seq * 4 (private per-head scores)
    ALLOC_BUF CTX_BUF_ATT_SCR, x9

    // Place buf_gate and buf_up CONTIGUOUSLY so gate+up execute in ONE fused matmul!
    ldr     x9, [x19, #CTX_HIDDEN_DIM]
    lsl     x9, x9, #2                  // hidden_dim * 4
    ALLOC_BUF CTX_BUF_GATE, x9
    ALLOC_BUF CTX_BUF_UP, x9

    ldr     x9, [x19, #CTX_VOCAB_SIZE]
    lsl     x9, x9, #2                  // vocab_size * 4
    ALLOC_BUF CTX_BUF_LOGITS, x9
    ALLOC_BUF CTX_BUF_PROBS, x9

    // Activation Q8_0 buffers (max K = max(hidden_dim, q_dim))
    ldr     x9, [x19, #CTX_HIDDEN_DIM]
    ldr     x10, [x19, #CTX_Q_DIM]
    cmp     x9, x10
    csel    x9, x9, x10, hs             // x86: jae keeps hidden_dim, else q_dim
    ALLOC_BUF CTX_BUF_XQ, x9            // max_K int8
    lsr     x10, x9, #3                 // (max_K / 32) * 4
    ALLOC_BUF CTX_BUF_XS, x10

    // RoPE buffers: inv_freq (head_dim/2 * 8), cos (head_dim/2 * 4), sin (head_dim/2 * 4)
    ldr     x9, [x19, #CTX_HEAD_DIM]
    lsl     x9, x9, #2                  // (head_dim/2) * 8 = head_dim * 4
    ALLOC_BUF CTX_BUF_INV_FREQ, x9
    lsr     x9, x9, #1                  // (head_dim/2) * 4
    ALLOC_BUF CTX_BUF_COS, x9
    ALLOC_BUF CTX_BUF_SIN, x9

    // Prompt & gen token buffers
    mov     x9, #(MAX_PROMPT_TOKENS * 4)
    ALLOC_BUF CTX_BUF_PROMPT, x9
    mov     x9, #(MAX_GEN_TOKENS * 4)
    ALLOC_BUF CTX_BUF_GEN, x9

    // KV-cache: each is n_layers * max_seq * kv_dim * 4 bytes
    ldr     x9, [x19, #CTX_N_LAYERS]
    ldr     x10, [x19, #CTX_MAX_SEQ]
    mul     x9, x9, x10
    ldr     x10, [x19, #CTX_KV_DIM]
    mul     x9, x9, x10
    lsl     x9, x9, #2
    ALLOC_BUF CTX_BUF_K_CACHE, x9
    ALLOC_BUF CTX_BUF_V_CACHE, x9

    ALIGN64_UP x20
    str     x20, [x19, #CTX_ARENA_SIZE]

    // Allocate arena via anonymous mmap (zero-filled)
    mov     x0, x20
    bl      _sys_mmap_anon
    tbnz    x0, #63, Lmi_err_arena
    str     x0, [x19, #CTX_ARENA_BASE]

    // Relocate all 20 CTX_BUF_* offsets (CTX_BUF_X .. CTX_BUF_PROBS) -> absolute pointers
    add     x9, x19, #CTX_BUF_X
    mov     w10, #20
Lmi_reloc_lp:
    ldr     x11, [x9]
    add     x11, x11, x0
    str     x11, [x9], #8
    subs    w10, w10, #1
    b.ne    Lmi_reloc_lp

    // Precompute exact FP64 RoPE inverse frequencies
    ldr     x0, [x19, #CTX_BUF_INV_FREQ]
    ldr     x1, [x19, #CTX_HEAD_DIM]
    ldr     s0, [x19, #CTX_ROPE_THETA]
    bl      _init_rope_freqs

    mov     x0, #0                      // success!
    b       Lmi_ret

Lmi_err_arena:
    mov     x0, x24
    mov     x1, x23
    bl      _sys_munmap
    mov     x0, #-4
    b       Lmi_ret
Lmi_err_bad_hdr:
    mov     x0, x24
    mov     x1, x23
    bl      _sys_munmap
    mov     x0, #-3
    b       Lmi_ret
Lmi_err_mmap:
    mov     x0, #-2
    b       Lmi_ret
Lmi_err_close:
    mov     x0, x22
    bl      _sys_close
Lmi_err:
    mov     x0, #-1
Lmi_ret:
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #MI_FRAME
    ret

// ----------------------------------------------------------------------------
// void model_free(void)
// Unmaps arena and .asmbin file cleanly.
// Frame (32 bytes): [sp+0] x29,x30  [sp+16] x19, pad
// ----------------------------------------------------------------------------
    .p2align 4
_model_free:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x19, [sp, #16]
    adrp    x19, _g_ctx@PAGE
    add     x19, x19, _g_ctx@PAGEOFF
    ldr     x0, [x19, #CTX_ARENA_BASE]
    cbz     x0, Lmf_unmap_model
    ldr     x1, [x19, #CTX_ARENA_SIZE]
    bl      _sys_munmap
Lmf_unmap_model:
    ldr     x0, [x19, #CTX_MMAP_BASE]
    cbz     x0, Lmf_done
    ldr     x1, [x19, #CTX_MMAP_SIZE]
    bl      _sys_munmap
Lmf_done:
    ldr     x19, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

// ----------------------------------------------------------------------------
// void transformer_forward(uint32 token_id, uint64 pos, int compute_logits)
// x0 = token_id, x1 = pos, x2 = compute_logits (0 during non-final prefill)
//
// Frame (224 bytes, SP 16B-aligned). Locals keep the x86 [rsp + N] layout,
// shifted by TF_LOC = 96:
//   [sp +   0] x29, x30
//   [sp +  16] x19, x20      [sp + 32] x21, x22
//   [sp +  48] x23, x24      [sp + 64] x25, x26 (saved for symmetry, unused)
//   [sp +  80] x27, x28 (saved for symmetry, unused)
//   [sp +  96] pos                 (x86 [rsp + 0])
//   [sp + 104] compute_logits      (x86 [rsp + 8])
//   [sp + 112] layer_idx l         (x86 [rsp + 16])
//   [sp + 120] p_in_norm           ... through
//   [sp + 200] p_down_proj         (x86 [rsp + 104])
//   [sp + 208] att_scale (f32)     (x86 [rsp + 112])
//   [sp + 212] gqa_ratio (u32)     (x86 [rsp + 116])
//   [sp + 216] layer_kv_base_bytes (x86 [rsp + 120])
// ----------------------------------------------------------------------------
#define TF_LOC          96
#define TF_POS          (TF_LOC + 0)
#define TF_CLOGITS      (TF_LOC + 8)
#define TF_L            (TF_LOC + 16)
#define TF_IN_NORM      (TF_LOC + 24)
#define TF_Q_NORM       (TF_LOC + 32)
#define TF_K_NORM       (TF_LOC + 40)
#define TF_POST_NORM    (TF_LOC + 48)
#define TF_Q_PROJ       (TF_LOC + 56)
#define TF_K_PROJ       (TF_LOC + 64)
#define TF_V_PROJ       (TF_LOC + 72)
#define TF_O_PROJ       (TF_LOC + 80)
#define TF_GATE_PROJ    (TF_LOC + 88)
#define TF_UP_PROJ      (TF_LOC + 96)
#define TF_DOWN_PROJ    (TF_LOC + 104)
#define TF_ATT_SCALE    (TF_LOC + 112)
#define TF_GQA_RATIO    (TF_LOC + 116)
#define TF_KV_BASE      (TF_LOC + 120)
#define TF_FRAME        (TF_LOC + 128)

    .p2align 4
_transformer_forward:
    stp     x29, x30, [sp, #-TF_FRAME]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]

    str     x1, [sp, #TF_POS]           // pos
    str     x2, [sp, #TF_CLOGITS]       // compute_logits
    mov     w12, w0                     // token_id (uint32, zero-extended)
    adrp    x19, _g_ctx@PAGE
    add     x19, x19, _g_ctx@PAGEOFF

    // Precompute att_scale = 1.0f / sqrt(head_dim) and gqa_ratio = n_heads / n_kv_heads
    ldr     x9, [x19, #CTX_HEAD_DIM]
    scvtf   s0, x9                      // x86 vcvtsi2ss (signed, round-nearest)
    fsqrt   s0, s0
    fmov    s1, #1.0                    // x86 t_one (exact)
    fdiv    s1, s1, s0
    str     s1, [sp, #TF_ATT_SCALE]

    ldr     x9, [x19, #CTX_N_HEADS]
    ldr     x10, [x19, #CTX_N_KV_HEADS]
    udiv    x9, x9, x10                 // x86 div qword (n_kv_heads==0: x86 #DE, here 0)
    str     w9, [sp, #TF_GQA_RATIO]

    // 1. Embedding lookup: dequantize row token_id of embed_tokens into buf_x
    ldr     x9, [x19, #CTX_DIM]
    ldr     w10, [x19, #CTX_SCALE_SHIFT]
    lsr     x11, x9, x10
    add     x11, x11, x9                // emb_row_stride = dim + (dim >> scale_shift)
    mul     x0, x12, x11
    ldr     x10, [x19, #CTX_EMB_PTR]
    add     x0, x0, x10
    ldr     x1, [x19, #CTX_BUF_X]
    mov     x2, x9                      // dim
    bl      _dequant_row_q8_0

    // 2. Compute RoPE cos/sin tables ONCE for this position (reused by all 28 layers!)
    ldr     x0, [x19, #CTX_BUF_COS]
    ldr     x1, [x19, #CTX_BUF_SIN]
    ldr     x2, [x19, #CTX_BUF_INV_FREQ]
    ldr     x3, [x19, #CTX_HEAD_DIM]
    lsr     x3, x3, #1                  // half_dim
    ldr     x4, [sp, #TF_POS]           // pos
    bl      _compute_rope_cs

    // 3. Transformer Layer Loop (l = 0 .. n_layers - 1)
    str     xzr, [sp, #TF_L]

Ltf_layer_lp:
    ldr     x9, [sp, #TF_L]
    ldr     x10, [x19, #CTX_N_LAYERS]
    cmp     x9, x10
    b.hs    Ltf_layers_done

    // Compute all 11 tensor pointers for layer l (matching export_weights.py layout)
    ldr     x10, [x19, #CTX_LAYER_STRIDE]
    mul     x9, x9, x10
    ldr     x10, [x19, #CTX_LAYERS_PTR]
    add     x9, x9, x10

    str     x9, [sp, #TF_IN_NORM]       // in_norm
    ldr     x10, [x19, #CTX_DIM]
    lsl     x10, x10, #2
    add     x9, x9, x10
    str     x9, [sp, #TF_Q_NORM]        // q_norm
    ldr     x10, [x19, #CTX_HEAD_DIM]
    lsl     x10, x10, #2
    add     x9, x9, x10
    str     x9, [sp, #TF_K_NORM]        // k_norm
    add     x9, x9, x10
    str     x9, [sp, #TF_POST_NORM]     // post_norm
    ldr     x10, [x19, #CTX_DIM]
    lsl     x10, x10, #2
    add     x9, x9, x10

    // Helper: row_stride(K) = K + (K >> scale_shift) [3 for v1 fp32, 4 for v2 fp16]
    ldr     w14, [x19, #CTX_SCALE_SHIFT]
    ldr     x12, [x19, #CTX_DIM]
    lsr     x13, x12, x14
    add     x12, x12, x13               // x12 = dim_stride (1152 v1 / 1088 v2)

    ALIGN64_UP x9
    str     x9, [sp, #TF_Q_PROJ]        // q_proj [q_dim, dim]
    ldr     x10, [x19, #CTX_Q_DIM]
    mul     x10, x10, x12
    add     x9, x9, x10

    ALIGN64_UP x9
    str     x9, [sp, #TF_K_PROJ]        // k_proj [kv_dim, dim]
    ldr     x10, [x19, #CTX_KV_DIM]
    mul     x10, x10, x12
    add     x9, x9, x10

    ALIGN64_UP x9
    str     x9, [sp, #TF_V_PROJ]        // v_proj [kv_dim, dim]
    add     x9, x9, x10

    ALIGN64_UP x9
    str     x9, [sp, #TF_O_PROJ]        // o_proj [dim, q_dim]
    ldr     x13, [x19, #CTX_Q_DIM]
    lsr     x11, x13, x14
    add     x13, x13, x11               // q_dim_stride (2304 v1 / 2176 v2)
    ldr     x11, [x19, #CTX_DIM]
    mul     x13, x13, x11
    add     x9, x9, x13

    ALIGN64_UP x9
    str     x9, [sp, #TF_GATE_PROJ]     // gate_proj [hidden_dim, dim]
    ldr     x10, [x19, #CTX_HIDDEN_DIM]
    mul     x10, x10, x12
    add     x9, x9, x10

    ALIGN64_UP x9
    str     x9, [sp, #TF_UP_PROJ]       // up_proj [hidden_dim, dim]
    add     x9, x9, x10

    ALIGN64_UP x9
    str     x9, [sp, #TF_DOWN_PROJ]     // down_proj [dim, hidden_dim]

    // --- 3a. Input RMSNorm: buf_xb = rmsnorm(buf_x, in_norm) ---
    ldr     x0, [x19, #CTX_BUF_XB]
    ldr     x1, [x19, #CTX_BUF_X]
    ldr     x2, [sp, #TF_IN_NORM]
    ldr     x3, [x19, #CTX_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      _rmsnorm_neon

    // --- 3b. Fused Q + K + V projection in ONE parallel matmul (zero padding between q/k/v!) ---
    ldr     x0, [sp, #TF_Q_PROJ]        // q_proj (contiguous with k_proj, v_proj)
    ldr     x1, [x19, #CTX_BUF_XB]
    ldr     x2, [x19, #CTX_BUF_Q]       // buf_q (contiguous with buf_k, buf_v)
    ldr     x3, [x19, #CTX_Q_DIM]
    ldr     x9, [x19, #CTX_KV_DIM]
    add     x3, x3, x9
    add     x3, x3, x9                  // M = q_dim + 2*kv_dim (4096)
    ldr     x4, [x19, #CTX_DIM]         // K = dim (1024)
    bl      _tp_matmul_q8_0

    // --- 3c. Qwen3 QK-Norm (RMSNorm per head over head_dim, in-place) ---
    ldr     x21, [x19, #CTX_BUF_Q]
    ldr     x22, [x19, #CTX_N_HEADS]
    ldr     x23, [x19, #CTX_HEAD_DIM]
    lsl     x23, x23, #2                // head_bytes
Ltf_qnorm_lp:
    mov     x0, x21
    mov     x1, x21
    ldr     x2, [sp, #TF_Q_NORM]        // q_norm
    ldr     x3, [x19, #CTX_HEAD_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      _rmsnorm_neon
    add     x21, x21, x23
    subs    x22, x22, #1
    b.ne    Ltf_qnorm_lp

    ldr     x21, [x19, #CTX_BUF_K]
    ldr     x22, [x19, #CTX_N_KV_HEADS]
Ltf_knorm_lp:
    mov     x0, x21
    mov     x1, x21
    ldr     x2, [sp, #TF_K_NORM]        // k_norm
    ldr     x3, [x19, #CTX_HEAD_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      _rmsnorm_neon
    add     x21, x21, x23
    subs    x22, x22, #1
    b.ne    Ltf_knorm_lp

    // --- 3d. Split-half RoPE on Q and K ---
    ldr     x0, [x19, #CTX_BUF_Q]
    ldr     x1, [x19, #CTX_BUF_COS]
    ldr     x2, [x19, #CTX_BUF_SIN]
    ldr     x3, [x19, #CTX_N_HEADS]
    ldr     x4, [x19, #CTX_HEAD_DIM]
    bl      _rope_apply_neon

    ldr     x0, [x19, #CTX_BUF_K]
    ldr     x1, [x19, #CTX_BUF_COS]
    ldr     x2, [x19, #CTX_BUF_SIN]
    ldr     x3, [x19, #CTX_N_KV_HEADS]
    ldr     x4, [x19, #CTX_HEAD_DIM]
    bl      _rope_apply_neon

    // --- 3e. Store K, V at contiguous cache[l, kv_h, pos, head_dim] ---
    // layer_kv_base_bytes = l * max_seq * kv_dim * 4
    ldr     x9, [sp, #TF_L]             // l
    ldr     x10, [x19, #CTX_MAX_SEQ]
    mul     x9, x9, x10
    ldr     x10, [x19, #CTX_KV_DIM]
    mul     x9, x9, x10
    lsl     x9, x9, #2
    str     x9, [sp, #TF_KV_BASE]

    // Head-major contiguous KV layout: cache[l, kv_h, pos, head_dim]
    // Eliminates 4KB L1D set aliasing & TLB thrashing across timesteps!
    // No call in this block: scratch registers only.
    ldr     x14, [x19, #CTX_HEAD_DIM]
    lsl     x14, x14, #2                // head_bytes (512)
    ldr     x15, [x19, #CTX_MAX_SEQ]
    mul     x15, x15, x14               // kv_head_stride = max_seq * head_bytes
    ldr     x10, [sp, #TF_POS]          // pos
    mul     x10, x10, x14               // pos_off = pos * head_bytes
    add     x9, x9, x10                 // layer_kv_base + pos_off

    ldr     x0, [x19, #CTX_BUF_K_CACHE]
    add     x0, x0, x9                  // k dst (x86 rdi)
    ldr     x2, [x19, #CTX_BUF_V_CACHE]
    add     x2, x2, x9                  // v dst (x86 rdx)
    ldr     x1, [x19, #CTX_BUF_K]       // k src (x86 rsi)
    ldr     x8, [x19, #CTX_BUF_V]       // v src (x86 r8)
    ldr     x12, [x19, #CTX_N_KV_HEADS] // (x86 r12)
Ltf_kv_head_lp:
    mov     x9, #0                      // byte offset (x86 r9)
Ltf_kv_copy_lp:
    cmp     x9, x14
    b.hs    Ltf_kv_head_next
    // 32 bytes of K and 32 bytes of V per step (x86: one ymm each);
    // assumes head_bytes is a multiple of 32, as on x86.
    add     x3, x1, x9
    ldp     q0, q1, [x3]
    add     x4, x8, x9
    ldp     q2, q3, [x4]
    add     x3, x0, x9
    stp     q0, q1, [x3]
    add     x4, x2, x9
    stp     q2, q3, [x4]
    add     x9, x9, #32
    b       Ltf_kv_copy_lp
Ltf_kv_head_next:
    add     x1, x1, x14
    add     x8, x8, x14
    add     x0, x0, x15
    add     x2, x2, x15
    subs    x12, x12, #1
    b.ne    Ltf_kv_head_lp

    // --- 3f. Parallel GQA Attention over heads h = 0 .. n_heads - 1 ---
    ldr     x0, [sp, #TF_KV_BASE]       // layer_kv_base
    ldr     x1, [sp, #TF_POS]           // pos
    ldr     w2, [sp, #TF_GQA_RATIO]     // gqa_ratio (upper 32 bits)
    ldr     w9, [sp, #TF_ATT_SCALE]     // att_scale float32 bits (lower 32 bits), plain ldr w
    orr     x2, x9, x2, lsl #32         // (gqa_ratio << 32) | att_scale_bits
    ldr     x3, [x19, #CTX_N_HEADS]
    bl      _tp_gqa_attn

    // --- 3g. Output projection + residual: buf_x += o_proj @ buf_att_out ---
    ldr     x0, [sp, #TF_O_PROJ]        // o_proj
    ldr     x1, [x19, #CTX_BUF_ATT_OUT]
    ldr     x2, [x19, #CTX_BUF_XB]
    ldr     x3, [x19, #CTX_DIM]
    ldr     x4, [x19, #CTX_Q_DIM]
    bl      _tp_matmul_q8_0

    ldr     x0, [x19, #CTX_BUF_X]
    ldr     x1, [x19, #CTX_BUF_XB]
    ldr     x2, [x19, #CTX_DIM]
    bl      _vec_add_neon

    // --- 3h. Post-attention RMSNorm + SwiGLU MLP + residual ---
    ldr     x0, [x19, #CTX_BUF_XB]
    ldr     x1, [x19, #CTX_BUF_X]
    ldr     x2, [sp, #TF_POST_NORM]     // post_norm
    ldr     x3, [x19, #CTX_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      _rmsnorm_neon

    // Fused gate_proj + up_proj in ONE parallel matmul (contiguous in weights & arena!)
    ldr     x0, [sp, #TF_GATE_PROJ]     // gate_proj (contiguous with up_proj)
    ldr     x1, [x19, #CTX_BUF_XB]
    ldr     x2, [x19, #CTX_BUF_GATE]    // buf_gate (contiguous with buf_up)
    ldr     x3, [x19, #CTX_HIDDEN_DIM]
    add     x3, x3, x3                  // M = 2 * hidden_dim (6144)
    ldr     x4, [x19, #CTX_DIM]         // K = dim (1024)
    bl      _tp_matmul_q8_0

    // SwiGLU: buf_gate = silu(buf_gate) * buf_up
    ldr     x0, [x19, #CTX_BUF_GATE]
    ldr     x1, [x19, #CTX_BUF_UP]
    ldr     x2, [x19, #CTX_HIDDEN_DIM]
    bl      _silu_mul_neon

    // down_proj + residual
    ldr     x0, [sp, #TF_DOWN_PROJ]     // down_proj
    ldr     x1, [x19, #CTX_BUF_GATE]
    ldr     x2, [x19, #CTX_BUF_XB]
    ldr     x3, [x19, #CTX_DIM]
    ldr     x4, [x19, #CTX_HIDDEN_DIM]
    bl      _tp_matmul_q8_0

    ldr     x0, [x19, #CTX_BUF_X]
    ldr     x1, [x19, #CTX_BUF_XB]
    ldr     x2, [x19, #CTX_DIM]
    bl      _vec_add_neon

    ldr     x9, [sp, #TF_L]
    add     x9, x9, #1
    str     x9, [sp, #TF_L]
    b       Ltf_layer_lp

Ltf_layers_done:
    ldr     w9, [sp, #TF_CLOGITS]       // int compute_logits: test the low 32 bits
    cbz     w9, Ltf_done

    // 4. Final RMSNorm + tied LM-head projection -> buf_logits
    ldr     x0, [x19, #CTX_BUF_X]
    ldr     x1, [x19, #CTX_BUF_X]
    ldr     x2, [x19, #CTX_FINAL_NORM_PTR]
    ldr     x3, [x19, #CTX_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      _rmsnorm_neon

    ldr     x0, [x19, #CTX_EMB_PTR]     // tied embeddings!
    ldr     x1, [x19, #CTX_BUF_X]
    ldr     x2, [x19, #CTX_BUF_LOGITS]
    ldr     x3, [x19, #CTX_VOCAB_SIZE]
    ldr     x4, [x19, #CTX_DIM]
    bl      _tp_matmul_q8_0

Ltf_done:
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #TF_FRAME
    ret

// ----------------------------------------------------------------------------
// void gqa_attn_range(uint64 layer_kv_base, uint64 pos, uint64 scale_gqa_packed,
//                     uint64 h0, uint64 h1)
// x0 = layer_kv_base, x1 = pos, x2 = (gqa_ratio << 32) | att_scale_bits,
// x3 = h0, x4 = h1
// Thread-safe parallel GQA attention over contiguous cache[l, kv_h, pos, hd].
// Called by _tp_gqa_attn (main thread slice, single-thread tail call) and by
// the pool workers. Standard AAPCS64 contract.
//
// Frame (144 bytes, SP 16B-aligned):
//   [sp +   0] x29, x30
//   [sp +  16] x19, x20      [sp + 32] x21, x22
//   [sp +  48] x23, x24      [sp + 64] x25, x26
//   [sp +  80] x27, x28      [sp + 96] d8, pad
//   [sp + 112] layer_kv_base       (x86 [rsp + 0])
//   [sp + 120] gqa_ratio (u32)     (x86 [rsp + 20]), pad
//   [sp + 128] kv_head_stride      (x86 [rsp + 32]), pad
// Registers live across calls (replace the x86 push rcx/r11 pairs):
//   x19 = &g_ctx (rbx), x20 = head_bytes (rbp), x21 = h (r12),
//   x22 = kv offset for this head (r13), x23 = q_head / att_head (r14),
//   x24 = k/v pointer (r15), x25 = t (rcx), x26 = scr_h (r11),
//   x27 = pos (x86 [rsp + 8]), x28 = h1 (x86 [rsp + 24]),
//   s8 = att_scale (x86 [rsp + 16]; d8 is callee-saved, so it survives bl).
// ----------------------------------------------------------------------------
#define GA_KVBASE   112
#define GA_GQA      120
#define GA_KVSTRIDE 128
#define GA_FRAME    144

    .p2align 4
_gqa_attn_range:
    stp     x29, x30, [sp, #-GA_FRAME]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    str     d8, [sp, #96]

    str     x0, [sp, #GA_KVBASE]        // layer_kv_base
    mov     x27, x1                     // pos
    fmov    s8, w2                      // att_scale bits (low 32)
    lsr     x9, x2, #32
    str     w9, [sp, #GA_GQA]           // gqa_ratio
    mov     x28, x4                     // h1

    adrp    x19, _g_ctx@PAGE
    add     x19, x19, _g_ctx@PAGEOFF
    ldr     x20, [x19, #CTX_HEAD_DIM]
    lsl     x20, x20, #2                // x20 = head_bytes (step per t = 512B contiguous!)
    ldr     x9, [x19, #CTX_MAX_SEQ]
    mul     x9, x9, x20
    str     x9, [sp, #GA_KVSTRIDE]      // kv_head_stride

    mov     x21, x3                     // h = h0
Lga_h_lp:
    cmp     x21, x28
    b.hs    Lga_h_done

    // kv_h = h / gqa_ratio (x86: 32-bit div of r12d); x22 = layer_kv_base + kv_h * kv_head_stride
    ldr     w10, [sp, #GA_GQA]
    udiv    w9, w21, w10                // gqa_ratio==0: x86 #DE, here kv_h = 0
    ldr     x10, [sp, #GA_KVSTRIDE]
    mul     x9, x9, x10                 // w9 write zero-extended x9
    ldr     x10, [sp, #GA_KVBASE]
    add     x22, x9, x10

    // q_head = buf_q + h * head_bytes
    mul     x9, x21, x20
    ldr     x23, [x19, #CTX_BUF_Q]
    add     x23, x23, x9

    // Private score buffer scr_h = buf_att_scr + h * max_seq * 4
    ldr     x9, [x19, #CTX_MAX_SEQ]
    mul     x26, x21, x9
    lsl     x26, x26, #2
    ldr     x9, [x19, #CTX_BUF_ATT_SCR]
    add     x26, x26, x9

    // Scores[0..pos]: dot(q_head, k_cache[l, kv_h, t]) * att_scale
    ldr     x24, [x19, #CTX_BUF_K_CACHE]
    add     x24, x24, x22
    mov     x25, #0
Lga_sc_lp:
    cmp     x25, x27
    b.hi    Lga_sc_done                 // t > pos (x86 ja)
    mov     x0, x23
    mov     x1, x24
    ldr     x2, [x19, #CTX_HEAD_DIM]
    bl      _dot_f32_neon               // s0 = dot
    fmul    s0, s0, s8                  // * att_scale
    str     s0, [x26, x25, lsl #2]
    add     x24, x24, x20               // contiguous +512B!
    add     x25, x25, #1
    b       Lga_sc_lp

Lga_sc_done:
    // Softmax scores[0..pos] (length = pos + 1)
    mov     x0, x26
    add     x1, x27, #1
    bl      _softmax_neon

    // Zero att_head = buf_att_out + h * head_bytes (32 bytes per step, as x86)
    mul     x9, x21, x20
    ldr     x23, [x19, #CTX_BUF_ATT_OUT]
    add     x23, x23, x9
    movi    v0.16b, #0
    mov     x9, #0
Lga_z_lp:
    cmp     x9, x20
    b.hs    Lga_v_acc
    add     x10, x23, x9
    stp     q0, q0, [x10]
    add     x9, x9, #32
    b       Lga_z_lp

Lga_v_acc:
    // Weighted sum of V vectors: att_head += probs[t] * v_cache[l, kv_h, t]
    ldr     x24, [x19, #CTX_BUF_V_CACHE]
    add     x24, x24, x22
    mov     x25, #0
Lga_v_lp:
    cmp     x25, x27
    b.hi    Lga_h_next
    ldr     s0, [x26, x25, lsl #2]      // prob[t]
    mov     x0, x23
    mov     x1, x24
    ldr     x2, [x19, #CTX_HEAD_DIM]
    bl      _saxpy_f32_neon
    add     x24, x24, x20               // contiguous +512B!
    add     x25, x25, #1
    b       Lga_v_lp

Lga_h_next:
    add     x21, x21, #1
    b       Lga_h_lp

Lga_h_done:
    ldr     d8, [sp, #96]
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #GA_FRAME
    ret

// ----------------------------------------------------------------------------
// g_ctx: the runtime context (CTX_SIZE = 384 bytes), zero-filled, 64B aligned
// (x86 t_one in .rodata is replaced by `fmov s1, #1.0`, bit-identical.)
// ----------------------------------------------------------------------------
.zerofill __DATA,__bss,_g_ctx,CTX_SIZE,6
