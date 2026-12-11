// ============================================================================
// tokenizer.S -- Darwin AArch64 port of shared/tokenizer.asm
// BPE Encoder, token byte writer & Qwen3 Chat Template
//
// Uses the pre-built Fibonacci-hashed open-addressing merge table directly
// from the mmap'd .asmbin file (zero heap allocations). Entry layout is the
// on-disk one: 16 bytes { uint64 key, uint32 merged_id, uint32 rank }.
// ============================================================================

#include "constants.h"

// Load a 32-bit constant (> 16 bits) with movz/movk
.macro MOV32 rd, imm
    movz    \rd, #((\imm) & 0xFFFF)
    movk    \rd, #(((\imm) >> 16) & 0xFFFF), lsl #16
.endm

    .text

    .globl  _tok_encode_bpe
    .globl  _tok_build_chat_prompt
    .globl  _tok_write_stdout

// ----------------------------------------------------------------------------
// uint64 tok_encode_bpe(const uint8 *text, uint64 len, uint32 *out_toks, uint64 max_toks)
// x0 = text, x1 = len, x2 = out_toks, x3 = max_toks -> x0 = n_tokens
// Leaf: uses only x0-x17 (no frame).
//   x1 = n, x2 = out_toks, x4 = byte_to_tok, x5 = ht, x6 = ht_mask, x7 = FIB,
//   w8 = best_rank, x9 = best_idx, w10 = best_merged, x11 = limit, x12 = i,
//   x13 = key, x14 = slot, x15 = entry ptr, x16/x17 = temps
// ----------------------------------------------------------------------------
    .p2align 4
_tok_encode_bpe:
    cmp     x1, x3
    b.ls    Lenc_len_ok
    mov     x1, x3                      // len = min(len, max_toks) (unsigned)
Lenc_len_ok:
    cbz     x1, Lenc_ret_zero

    adrp    x9, _g_ctx@PAGE
    add     x9, x9, _g_ctx@PAGEOFF
    ldr     x4, [x9, #CTX_B2T_PTR]      // uint32 byte_to_tok[256]
    ldr     x5, [x9, #CTX_HT_PTR]       // MergeEntry[524288]
    ldr     x6, [x9, #CTX_HT_MASK]      // 524287

    // Step 1: map each raw UTF-8 byte -> single-byte base token ID
    mov     x12, #0
Lenc_map_lp:
    cmp     x12, x1
    b.hs    Lenc_map_done
    ldrb    w16, [x0, x12]
    ldr     w16, [x4, x16, lsl #2]
    str     w16, [x2, x12, lsl #2]
    add     x12, x12, #1
    b       Lenc_map_lp
Lenc_map_done:

    // Fibonacci multiplier 0x9E3779B97F4A7C15
    movz    x7, #FIB_MULT_64_H0
    movk    x7, #FIB_MULT_64_H1, lsl #16
    movk    x7, #FIB_MULT_64_H2, lsl #32
    movk    x7, #FIB_MULT_64_H3, lsl #48

    // Step 2: Greedy lowest-rank BPE merge loop
Lenc_bpe_loop:
    cmp     x1, #2
    b.lo    Lenc_done

    mov     w8, #HT_EMPTY_RANK          // best_rank = 0xFFFFFFFF (movn alias)
    mov     x9, #-1                     // best_idx = -1
    mov     w10, #0                     // best_merged = 0
    sub     x11, x1, #1                 // limit = n - 1
    mov     x12, #0                     // i = 0
Lenc_scan_lp:
    cmp     x12, x11
    b.hs    Lenc_scan_done

    // key = ((uint64)toks[i] << 32) | toks[i + 1]
    add     x15, x2, x12, lsl #2
    ldp     w13, w16, [x15]
    orr     x13, x16, x13, lsl #32      // x13 = key

    // slot = (key * FIB_MULT_64) >> 45  (low 64 bits of the product, as imul)
    mul     x14, x13, x7
    lsr     x14, x14, #HT_SHIFT

Lenc_probe_lp:
    add     x15, x5, x14, lsl #4        // slot * 16 bytes
    ldr     w16, [x15, #HT_RANK]
    cmn     w16, #1                     // rank == HT_EMPTY_RANK?
    b.eq    Lenc_scan_next              // empty slot -> pair not in merge table
    ldr     x17, [x15, #HT_KEY]
    cmp     x17, x13
    b.eq    Lenc_found_pair
    add     x14, x14, #1
    and     x14, x14, x6                // (slot + 1) & ht_mask
    b       Lenc_probe_lp

Lenc_found_pair:
    cmp     w16, w8                     // rank < best_rank? (unsigned)
    b.hs    Lenc_scan_next
    mov     w8, w16
    mov     x9, x12
    ldr     w10, [x15, #HT_MERGED]

Lenc_scan_next:
    add     x12, x12, #1
    b       Lenc_scan_lp

Lenc_scan_done:
    tbnz    x9, #63, Lenc_done          // no mergeable pair found!

    // Apply best merge: toks[best_idx] = best_merged, shift tail left by 1
    str     w10, [x2, x9, lsl #2]
    add     x12, x9, #1
    sub     x11, x1, #1
Lenc_shift_lp:
    cmp     x12, x11
    b.hs    Lenc_shift_done
    add     x15, x2, x12, lsl #2
    ldr     w16, [x15, #4]
    str     w16, [x15]
    add     x12, x12, #1
    b       Lenc_shift_lp
Lenc_shift_done:
    sub     x1, x1, #1
    b       Lenc_bpe_loop

Lenc_ret_zero:
    mov     x0, #0
    ret
Lenc_done:
    mov     x0, x1
    ret

// ----------------------------------------------------------------------------
// uint64 tok_build_chat_prompt(const char *prompt, uint32 *out_toks,
//                              uint64 max_toks, int raw_mode, int think_mode)
// x0 = prompt, x1 = out_toks, x2 = max_toks, w3 = raw_mode, w4 = think_mode
// Returns total number of tokens written to out_toks.
// Chat mode reserves 16 slots (12 template tokens + 4 spare): the user
// message gets max_toks - 16. FIX vs x86: if max_toks < 16 the x86
// `lea rcx,[r14-16]` wrapped to a huge budget; here chat mode returns 0 and
// writes nothing. (Raw mode passes max_toks through unchanged.)
// ----------------------------------------------------------------------------
    .p2align 4
_tok_build_chat_prompt:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    str     x23, [sp, #-16]!            // 5th callee-saved reg, keeps sp 16B-aligned

    mov     x19, x0                     // prompt
    mov     x20, x1                     // out_toks
    mov     x21, x2                     // max_toks
    mov     w22, w3                     // raw_mode (int: test the low 32 bits)
    mov     w23, w4                     // think_mode (int)

    bl      _str_len                    // x0 = prompt byte length (x0 = prompt)

    cbz     w22, Lchat_mode

    // Raw mode: encode prompt directly without chat tags
    mov     x1, x0                      // len
    mov     x0, x19                     // text
    mov     x2, x20                     // out_toks
    mov     x3, x21                     // max_toks
    bl      _tok_encode_bpe
    b       Lchat_done

Lchat_mode:
    cmp     x21, #16
    b.hs    Lchat_budget_ok
    mov     x0, #0                      // guard: no room for the template
    b       Lchat_done
Lchat_budget_ok:
    // Prefix: <|im_start|> user \n  (3 tokens)
    MOV32   w9, TOK_IM_START
    mov     w10, #TOK_USER
    mov     w11, #TOK_NL
    stp     w9, w10, [x20, #0]
    str     w11, [x20, #8]

    // Encode user message into out_toks + 3
    mov     x1, x0                      // len
    mov     x0, x19                     // text
    add     x2, x20, #12
    sub     x3, x21, #16                // max_toks - 16 (>= 0 by the guard)
    bl      _tok_encode_bpe
    add     x9, x0, #3                  // current count

    // Suffix: <|im_end|> \n <|im_start|> assistant \n (5 tokens)
    add     x12, x20, x9, lsl #2
    MOV32   w10, TOK_IM_END
    mov     w11, #TOK_NL
    stp     w10, w11, [x12, #0]
    MOV32   w10, TOK_IM_START
    MOV32   w11, TOK_ASSISTANT
    stp     w10, w11, [x12, #8]
    mov     w10, #TOK_NL
    str     w10, [x12, #16]
    add     x9, x9, #5

    // If think_mode == 0, append empty think block: <think>\n\n</think>\n\n (4 tokens)
    cbnz    w23, Lchat_ret_cnt
    add     x12, x20, x9, lsl #2
    MOV32   w10, TOK_THINK_START
    mov     w11, #TOK_NL2
    stp     w10, w11, [x12, #0]
    MOV32   w10, TOK_THINK_END
    stp     w10, w11, [x12, #8]
    add     x9, x9, #4

Lchat_ret_cnt:
    mov     x0, x9
Lchat_done:
    ldr     x23, [sp], #16
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

// ----------------------------------------------------------------------------
// void tok_write_stdout(uint32 token_id)
// w0 = token_id -> writes raw UTF-8 token bytes directly to stdout (fd=1).
// ----------------------------------------------------------------------------
    .p2align 4
_tok_write_stdout:
    mov     w0, w0                      // uint32 arg: clear the undefined high half
    adrp    x9, _g_ctx@PAGE
    add     x9, x9, _g_ctx@PAGEOFF
    ldr     x10, [x9, #CTX_VOCAB_SIZE]
    cmp     x0, x10
    b.hs    Lwr_ret
    ldr     x11, [x9, #CTX_TOK_OFFS_PTR]
    add     x11, x11, x0, lsl #2
    ldp     w12, w13, [x11]             // start offset, end offset
    subs    x13, x13, x12               // byte length
    b.eq    Lwr_ret
    ldr     x1, [x9, #CTX_TOK_BYTES_PTR]
    add     x1, x1, x12                 // buf ptr
    mov     x0, #1                      // stdout
    mov     x2, x13                     // len
    b       _sys_write_all              // tail call: sys_write_all(fd, buf, len)
Lwr_ret:
    ret
