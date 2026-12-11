// ============================================================================
// main.S — Apple-chip macOS AArch64 entrypoint (_main), CLI & Generation Loop
//
// Port of 01-qwen3-inference/main.asm (x86-64 Linux ELF, _start) to AArch64
// Mach-O. Conventions: arm64/CONVENTIONS.md (AAPCS64, x86 SysV arg order mapped
// rdi,rsi,rdx,rcx,r8,r9 -> x0..x5 and xmm0,xmm1 -> s0/d0, s1).
//
// libSystem is linked only because Darwin requires it for process start-up;
// this file calls no libc function. The stdin read is a raw Darwin syscall
// (read = 3 via x16 + svc #0x80, carry flag -> -errno, EINTR = 4 retried).
// Build: clang -arch arm64 -c -I arm64/shared main.S
// ============================================================================

#include "constants.h"

// Fallbacks only if constants.h does not provide them (Darwin arm64 values).
#ifndef SYS_read
#define SYS_read 3
#endif

// Address / load / store of a file-local data symbol (one image, no GOT).
// On Darwin arm64 ';' starts a COMMENT; the statement separator is '%%'.
#define LADDR(r, s)      adrp r, s@PAGE %% add r, r, s@PAGEOFF
#define LDRV(r, s, t)    adrp t, s@PAGE %% ldr r, [t, s@PAGEOFF]
#define STRV(r, s, t)    adrp t, s@PAGE %% str r, [t, s@PAGEOFF]
// 32-bit immediate in two halves (for values movz alone cannot encode)
#define MOV32(r, v)      movz r, #((v) & 0xFFFF) %% movk r, #(((v) >> 16) & 0xFFFF), lsl #16

    .text

// ============================================================================
// int main(int argc in x0, char **argv in x1)
// Never returns: every exit goes through _sys_exit_group, as in the x86 code.
// Register map (x86 -> arm64):
//   r12 argc -> x19, r13 argv -> x20, rbx argi -> x21, r14 arg -> x22,
//   rbp &g_ctx -> x23, r12 (n_prompt / chat line ptr) -> x24
// ============================================================================
    .globl  _main
    .p2align 4
_main:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]

    mov     x19, x0                     // argc
    mov     x20, x1                     // argv (argv[0] = program)

    // Initialize default CLI options
    STRV(xzr, opt_model, x9)
    LADDR(x10, def_prompt)
    STRV(x10, opt_prompt, x9)
    mov     x10, #128
    STRV(x10, opt_max_tok, x9)
    mov     x10, #32
    STRV(x10, opt_threads, x9)
    mov     x10, #2048
    STRV(x10, opt_ctx_len, x9)
    STRV(wzr, opt_think, x9)
    STRV(wzr, opt_raw, x9)
    STRV(wzr, opt_chat, x9)
    STRV(wzr, opt_has_prompt, x9)
    STRV(wzr, opt_print_toks, x9)
    STRV(xzr, g_chat_pos, x9)
    STRV(xzr, opt_tokens_csv, x9)
    STRV(xzr, opt_dump_logits, x9)
    STRV(wzr, opt_temp, x9)             // 0.0f = greedy argmax
    MOV32(w10, 0x3F733333)              // 0.95f
    STRV(w10, opt_topp, x9)
    mov     x10, #42
    STRV(x10, opt_rng, x9)

    // Parse argv[1 .. argc-1]
    mov     x21, #1
Larg_lp:
    cmp     x21, x19
    b.hs    Largs_done

    ldr     x22, [x20, x21, lsl #3]     // arg = argv[x21]

    // -m <model_path>
    mov     x0, x22
    LADDR(x1, flg_m)
    bl      _str_eq
    cbz     w0, Lchk_p
    add     x21, x21, #1
    cmp     x21, x19
    b.hs    Lusage
    ldr     x10, [x20, x21, lsl #3]
    STRV(x10, opt_model, x9)
    b       Larg_next

Lchk_p:
    mov     x0, x22
    LADDR(x1, flg_p)
    bl      _str_eq
    cbz     w0, Lchk_n
    add     x21, x21, #1
    cmp     x21, x19
    b.hs    Lusage
    ldr     x10, [x20, x21, lsl #3]
    STRV(x10, opt_prompt, x9)
    mov     w10, #1
    STRV(w10, opt_has_prompt, x9)
    b       Larg_next

Lchk_n:
    mov     x0, x22
    LADDR(x1, flg_n)
    bl      _str_eq
    cbz     w0, Lchk_t
    add     x21, x21, #1
    cmp     x21, x19
    b.hs    Lusage
    ldr     x0, [x20, x21, lsl #3]
    bl      _parse_u64
    STRV(x0, opt_max_tok, x9)
    b       Larg_next

Lchk_t:
    mov     x0, x22
    LADDR(x1, flg_t)
    bl      _str_eq
    cbz     w0, Lchk_c
    add     x21, x21, #1
    cmp     x21, x19
    b.hs    Lusage
    ldr     x0, [x20, x21, lsl #3]
    bl      _parse_u64
    STRV(x0, opt_threads, x9)
    b       Larg_next

Lchk_c:
    mov     x0, x22
    LADDR(x1, flg_c)
    bl      _str_eq
    cbz     w0, Lchk_think
    add     x21, x21, #1
    cmp     x21, x19
    b.hs    Lusage
    ldr     x0, [x20, x21, lsl #3]
    bl      _parse_u64
    STRV(x0, opt_ctx_len, x9)
    b       Larg_next

Lchk_think:
    mov     x0, x22
    LADDR(x1, flg_think)
    bl      _str_eq
    cbz     w0, Lchk_raw
    mov     w10, #1
    STRV(w10, opt_think, x9)
    b       Larg_next

Lchk_raw:
    mov     x0, x22
    LADDR(x1, flg_raw)
    bl      _str_eq
    cbz     w0, Lchk_tokens
    mov     w10, #1
    STRV(w10, opt_raw, x9)
    b       Larg_next

Lchk_tokens:
    mov     x0, x22
    LADDR(x1, flg_tokens)
    bl      _str_eq
    cbz     w0, Lchk_temp
    add     x21, x21, #1
    cmp     x21, x19
    b.hs    Lusage
    ldr     x10, [x20, x21, lsl #3]
    STRV(x10, opt_tokens_csv, x9)
    b       Larg_next

Lchk_temp:
    mov     x0, x22
    LADDR(x1, flg_temp)
    bl      _str_eq
    cbz     w0, Lchk_topp
    add     x21, x21, #1
    cmp     x21, x19
    b.hs    Lusage
    ldr     x0, [x20, x21, lsl #3]
    bl      _parse_f32                  // -> s0
    STRV(s0, opt_temp, x9)
    b       Larg_next

Lchk_topp:
    mov     x0, x22
    LADDR(x1, flg_topp)
    bl      _str_eq
    cbz     w0, Lchk_seed
    add     x21, x21, #1
    cmp     x21, x19
    b.hs    Lusage
    ldr     x0, [x20, x21, lsl #3]
    bl      _parse_f32                  // -> s0
    STRV(s0, opt_topp, x9)
    b       Larg_next

Lchk_seed:
    mov     x0, x22
    LADDR(x1, flg_seed)
    bl      _str_eq
    cbz     w0, Lchk_dump
    add     x21, x21, #1
    cmp     x21, x19
    b.hs    Lusage
    ldr     x0, [x20, x21, lsl #3]
    bl      _parse_u64
    cbnz    x0, Lstore_seed
    mov     x0, #1                      // xorshift64* state must be non-zero
Lstore_seed:
    STRV(x0, opt_rng, x9)
    b       Larg_next

Lchk_dump:
    mov     x0, x22
    LADDR(x1, flg_dump)
    bl      _str_eq
    cbz     w0, Lchk_ptoks
    add     x21, x21, #1
    cmp     x21, x19
    b.hs    Lusage
    ldr     x10, [x20, x21, lsl #3]
    STRV(x10, opt_dump_logits, x9)
    b       Larg_next

Lchk_ptoks:
    mov     x0, x22
    LADDR(x1, flg_ptoks)
    bl      _str_eq
    cbz     w0, Lchk_chat
    mov     w10, #1
    STRV(w10, opt_print_toks, x9)
    b       Larg_next

Lchk_chat:
    mov     x0, x22
    LADDR(x1, flg_chat)
    bl      _str_eq
    cbz     w0, Lchk_help
    mov     w10, #1
    STRV(w10, opt_chat, x9)
    b       Larg_next

Lchk_help:
    mov     x0, x22
    LADDR(x1, flg_h)
    bl      _str_eq
    cbnz    w0, Lusage
    mov     x0, x22
    LADDR(x1, flg_help)
    bl      _str_eq
    cbnz    w0, Lusage
    // any other argument is ignored (as in the x86 code)

Larg_next:
    add     x21, x21, #1
    b       Larg_lp

Largs_done:
    LDRV(x0, opt_model, x9)
    cbz     x0, Lusage

    // Load & mmap model
    LDRV(x1, opt_ctx_len, x9)
    bl      _model_init
    tbnz    x0, #63, Lerr_model         // js

    // Start thread pool
    LDRV(x0, opt_threads, x9)
    bl      _tp_init

    LADDR(x23, _g_ctx)
    LDRV(w10, opt_chat, x9)
    cbnz    w10, Lenter_chat

    // ========================================================================
    // SINGLE-SHOT MODE (100% identical to original behavior)
    // ========================================================================
    LDRV(x10, opt_tokens_csv, x9)
    cbnz    x10, Lparse_csv_toks

    LDRV(x0, opt_prompt, x9)
    ldr     x1, [x23, #CTX_BUF_PROMPT]
    mov     x2, #MAX_PROMPT_TOKENS
    LDRV(w3, opt_raw, x9)
    LDRV(w4, opt_think, x9)
    bl      _tok_build_chat_prompt
    mov     x24, x0                     // x24 = n_prompt
    b       Lhave_prompt

Lparse_csv_toks:
    // x10 = csv string ptr, x11 = out toks, x24 = count (no calls in this loop)
    ldr     x11, [x23, #CTX_BUF_PROMPT]
    mov     x24, #0
    mov     x12, #MAX_PROMPT_TOKENS
    mov     x15, #10
Lcsv_lp:
    ldrb    w13, [x10]
    cbz     w13, Lhave_prompt
    cmp     x24, x12
    b.hs    Lhave_prompt
    mov     x14, #0                     // value accumulator
Lcsv_num:
    ldrb    w13, [x10]
    sub     w13, w13, #'0'
    cmp     w13, #9
    b.hi    Lcsv_sep                    // unsigned: non-digit
    madd    x14, x14, x15, x13          // val = val*10 + digit
    add     x10, x10, #1
    b       Lcsv_num
Lcsv_sep:
    str     w14, [x11, x24, lsl #2]
    add     x24, x24, #1
    ldrb    w13, [x10]
    cmp     w13, #','
    b.ne    Lcsv_chk_end
    add     x10, x10, #1
    b       Lcsv_lp
Lcsv_chk_end:
    cbz     w13, Lhave_prompt
    add     x10, x10, #1
    b       Lcsv_lp

Lhave_prompt:
    cbz     x24, Lerr_prompt
    mov     x0, x24
    bl      run_tokens
    b       Lshutdown

    // ========================================================================
    // INTERACTIVE MULTI-TURN CHAT MODE (--chat, raw stdin/stdout)
    // ========================================================================
Lenter_chat:
    mov     w0, #2
    LADDR(x1, msg_chat_help)
    bl      _write_cstr

    // If user also passed -p "...", run it as Turn 1 and keep its KV-cache
    LDRV(w10, opt_has_prompt, x9)
    cbz     w10, Lchat_loop
    LDRV(x0, opt_prompt, x9)
    ldr     x1, [x23, #CTX_BUF_PROMPT]
    mov     x2, #MAX_PROMPT_TOKENS
    LDRV(w3, opt_raw, x9)
    LDRV(w4, opt_think, x9)
    bl      _tok_build_chat_prompt
    cbz     x0, Lchat_loop
    bl      run_tokens                  // x0 = n_prompt

Lchat_loop:
    mov     w0, #2
    LADDR(x1, msg_chat_prompt)
    bl      _write_cstr

    LADDR(x0, g_line_buf)
    mov     x1, #4096
    bl      read_stdin_line
    tbnz    x0, #63, Lshutdown          // EOF / Ctrl-D

    // Trim leading spaces/tabs (x24 = line ptr)
    LADDR(x24, g_line_buf)
Ltrim_lead:
    ldrb    w10, [x24]
    cmp     w10, #' '
    b.eq    Ladv_lead
    cmp     w10, #9
    b.eq    Ladv_lead
    b       Ltrim_tail
Ladv_lead:
    add     x24, x24, #1
    b       Ltrim_lead

Ltrim_tail:
    mov     x0, x24
    bl      _str_len
    cbz     x0, Lchat_loop              // empty line
    add     x10, x24, x0
    sub     x10, x10, #1                // last char
Ltt_lp:
    cmp     x10, x24
    b.lo    Lchk_chat_cmd
    ldrb    w11, [x10]
    cmp     w11, #' '
    b.eq    Ltt_chop
    cmp     w11, #9
    b.eq    Ltt_chop
    b       Lchk_chat_cmd
Ltt_chop:
    strb    wzr, [x10]
    sub     x10, x10, #1
    b       Ltt_lp

Lchk_chat_cmd:
    // /quit, /exit, exit
    mov     x0, x24
    LADDR(x1, cmd_quit)
    bl      _str_eq
    cbnz    w0, Lshutdown

    mov     x0, x24
    LADDR(x1, cmd_exit_slash)
    bl      _str_eq
    cbnz    w0, Lshutdown

    mov     x0, x24
    LADDR(x1, cmd_exit)
    bl      _str_eq
    cbnz    w0, Lshutdown

    // /clear, /new, /reset
    mov     x0, x24
    LADDR(x1, cmd_clear)
    bl      _str_eq
    cbnz    w0, Ldo_clear

    mov     x0, x24
    LADDR(x1, cmd_new)
    bl      _str_eq
    cbnz    w0, Ldo_clear

    mov     x0, x24
    LADDR(x1, cmd_reset)
    bl      _str_eq
    cbnz    w0, Ldo_clear

    // /think
    mov     x0, x24
    LADDR(x1, cmd_think)
    bl      _str_eq
    cbz     w0, Lchk_cmd_nothink
    mov     w10, #1
    STRV(w10, opt_think, x9)
    mov     w0, #2
    LADDR(x1, msg_think_on)
    bl      _write_cstr
    b       Lchat_loop

Lchk_cmd_nothink:
    mov     x0, x24
    LADDR(x1, cmd_nothink)
    bl      _str_eq
    cbz     w0, Lchat_infer
    STRV(wzr, opt_think, x9)
    mov     w0, #2
    LADDR(x1, msg_think_off)
    bl      _write_cstr
    b       Lchat_loop

Ldo_clear:
    STRV(xzr, g_chat_pos, x9)
    mov     w0, #2
    LADDR(x1, msg_chat_cleared)
    bl      _write_cstr
    mov     w0, #2
    ldr     x1, [x23, #CTX_MAX_SEQ]
    bl      _write_u64
    mov     w0, #2
    LADDR(x1, msg_close_nl)
    bl      _write_cstr
    b       Lchat_loop

Lchat_infer:
    mov     x0, x24
    ldr     x1, [x23, #CTX_BUF_PROMPT]
    mov     x2, #MAX_PROMPT_TOKENS
    LDRV(w3, opt_raw, x9)
    LDRV(w4, opt_think, x9)
    bl      _tok_build_chat_prompt
    cbz     x0, Lchat_loop
    bl      run_tokens                  // x0 = n_prompt
    b       Lchat_loop

Lshutdown:
    bl      _tp_shutdown
    bl      _model_free
    mov     w0, #0
    bl      _sys_exit_group
    brk     #0                          // not reached

Lusage:
    mov     w0, #2
    LADDR(x1, msg_usage)
    bl      _write_cstr
    mov     w0, #1
    bl      _sys_exit_group
    brk     #0

Lerr_model:
    mov     w0, #2
    LADDR(x1, msg_err_model)
    bl      _write_cstr
    mov     w0, #2
    bl      _sys_exit_group
    brk     #0

Lerr_prompt:
    mov     w0, #2
    LADDR(x1, msg_err_prompt)
    bl      _write_cstr
    mov     w0, #3
    bl      _sys_exit_group
    brk     #0

// ============================================================================
// void run_tokens(uint64 n_prompt in x0)
// Runs prefill (from g_chat_pos) + streaming decode + optional KV-cache close
// Register map (x86 -> arm64):
//   r12 n_prompt -> x19, rbp &g_ctx -> x20, rbx (i / max_tok) -> x21,
//   r13 pos -> x22, r14 (prompt buf / next_tok) -> x23, r15 (dump fd / n_gen) -> x24
// Frame (80 bytes): [sp+0] fp/lr, [sp+16..63] x19-x24,
//   [sp+64] = local last_tok_unfed (uint32, the x86 [rsp] slot), [sp+68..79] pad
// ============================================================================
#define LAST_TOK_UNFED 64
    .p2align 4
run_tokens:
    stp     x29, x30, [sp, #-80]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]

    mov     x19, x0                     // x19 = n_prompt
    LADDR(x20, _g_ctx)

    // Multi-turn KV-cache bounds check (chat mode only)
    LDRV(w10, opt_chat, x9)
    cbz     w10, Lctx_room_ok
    LDRV(x10, g_chat_pos, x9)
    cbz     x10, Lctx_room_ok
    add     x11, x10, x19
    add     x11, x11, #64
    ldr     x12, [x20, #CTX_MAX_SEQ]
    cmp     x11, x12
    b.lo    Lctx_room_ok
    STRV(xzr, g_chat_pos, x9)
    mov     w0, #2
    LADDR(x1, msg_ctx_full)
    bl      _write_cstr
Lctx_room_ok:
    ldr     x10, [x20, #CTX_MAX_SEQ]
    cmp     x19, x10
    b.ls    Lprompt_len_ok
    mov     x19, x10
Lprompt_len_ok:

    // Print PROMPT_TOKENS if requested
    LDRV(w10, opt_print_toks, x9)
    cbz     w10, Ldo_prefill
    mov     w0, #2
    LADDR(x1, msg_ptoks)
    bl      _write_cstr
    ldr     x0, [x20, #CTX_BUF_PROMPT]
    mov     x1, x19
    bl      write_tok_csv_stderr

    // ========================================================================
    // PREFILL PHASE
    // ========================================================================
Ldo_prefill:
    bl      _sys_clock_ns
    STRV(x0, tm_prefill_start, x9)

    LDRV(x22, g_chat_pos, x9)           // pos = g_chat_pos
    mov     x21, #0                     // i = 0
    ldr     x23, [x20, #CTX_BUF_PROMPT]
Lprefill_lp:
    cmp     x21, x19
    b.hs    Lprefill_done
    ldr     w0, [x23, x21, lsl #2]      // token_id
    mov     x1, x22                     // pos
    add     x10, x21, #1
    cmp     x10, x19
    cset    w2, eq                      // compute_logits = (i == n_prompt - 1)
    bl      _transformer_forward
    add     x21, x21, #1
    add     x22, x22, #1
    b       Lprefill_lp

Lprefill_done:
    bl      _sys_clock_ns
    STRV(x0, tm_prefill_end, x9)

    // Optional: dump raw float32 logits after prefill for exact verification
    LDRV(x0, opt_dump_logits, x9)
    cbz     x0, Lsample_first
    bl      _sys_openat_wr
    tbnz    x0, #63, Lsample_first      // js
    mov     x24, x0                     // dump fd
    mov     w0, w24
    ldr     x1, [x20, #CTX_BUF_LOGITS]
    ldr     x2, [x20, #CTX_VOCAB_SIZE]
    lsl     x2, x2, #2
    bl      _sys_write_all
    mov     x0, x24
    bl      _sys_close

    // Sample first generated token from prefill logits
Lsample_first:
    bl      pick_next_token
    mov     x23, x0                     // x23 = next_tok

    // ========================================================================
    // DECODE PHASE
    // ========================================================================
    bl      _sys_clock_ns
    STRV(x0, tm_decode_start, x9)

    str     wzr, [sp, #LAST_TOK_UNFED]  // last_tok_unfed = 0
    mov     x24, #0                     // n_gen = 0
    LDRV(x21, opt_max_tok, x9)
Ldecode_lp:
    cmp     x24, x21
    b.hs    Ldecode_done
    // Stop on EOS (<|im_end|> or <|endoftext|>)
    ldr     x10, [x20, #CTX_EOS_1]
    cmp     x23, x10
    b.eq    Ldecode_done
    ldr     x10, [x20, #CTX_EOS_2]
    cmp     x23, x10
    b.eq    Ldecode_done

    // Record & stream token to stdout immediately
    ldr     x10, [x20, #CTX_BUF_GEN]
    str     w23, [x10, x24, lsl #2]
    add     x24, x24, #1

    mov     x0, x23
    bl      _tok_write_stdout

    // Check if we reached max_tok or max_seq
    cmp     x24, x21
    b.hs    Ldecode_done_unfed
    ldr     x10, [x20, #CTX_MAX_SEQ]
    cmp     x22, x10
    b.hs    Ldecode_done

    // Forward pass for generated token at position x22
    mov     x0, x23
    mov     x1, x22
    mov     w2, #1                      // compute_logits = 1
    bl      _transformer_forward
    add     x22, x22, #1

    bl      pick_next_token
    mov     x23, x0
    b       Ldecode_lp

Ldecode_done_unfed:
    mov     w10, #1
    str     w10, [sp, #LAST_TOK_UNFED]
Ldecode_done:
    bl      _sys_clock_ns
    STRV(x0, tm_decode_end, x9)

    // Trailing newline on stdout (msg_nl has no NUL: explicit length 1)
    mov     w0, #1
    LADDR(x1, msg_nl)
    mov     x2, #1
    bl      _sys_write_all

    // In --chat mode, close assistant turn in KV-cache with <|im_end|> + \n
    LDRV(w10, opt_chat, x9)
    cbz     w10, Lafter_kv_close

    ldr     w10, [sp, #LAST_TOK_UNFED]
    cbz     w10, Lclose_eot
    ldr     x10, [x20, #CTX_MAX_SEQ]
    cmp     x22, x10
    b.hs    Lsave_chat_pos
    mov     x0, x23
    mov     x1, x22
    mov     w2, #0
    bl      _transformer_forward
    add     x22, x22, #1

Lclose_eot:
    LDRV(w10, opt_raw, x9)
    cbnz    w10, Lsave_chat_pos
    add     x10, x22, #2
    ldr     x11, [x20, #CTX_MAX_SEQ]
    cmp     x10, x11
    b.hs    Lsave_chat_pos
    MOV32(w0, TOK_IM_END)
    mov     x1, x22
    mov     w2, #0
    bl      _transformer_forward
    add     x22, x22, #1
    mov     w0, #TOK_NL
    mov     x1, x22
    mov     w2, #0
    bl      _transformer_forward
    add     x22, x22, #1
Lsave_chat_pos:
    STRV(x22, g_chat_pos, x9)
Lafter_kv_close:

    // Print GEN_TOKENS if requested
    LDRV(w10, opt_print_toks, x9)
    cbz     w10, Lprint_stats
    mov     w0, #2
    LADDR(x1, msg_gtoks)
    bl      _write_cstr
    ldr     x0, [x20, #CTX_BUF_GEN]
    mov     x1, x24
    bl      write_tok_csv_stderr

    // Print performance summary to stderr
Lprint_stats:
    // Prefill stats
    mov     w0, #2
    LADDR(x1, msg_prefill)
    bl      _write_cstr
    mov     w0, #2
    mov     x1, x19
    bl      _write_u64
    mov     w0, #2
    LADDR(x1, msg_in)
    bl      _write_cstr

    LDRV(x10, tm_prefill_end, x9)
    LDRV(x11, tm_prefill_start, x9)
    subs    x10, x10, x11
    b.ne    Lpf_nz
    mov     x10, #1
Lpf_nz:
    scvtf   d0, x10                     // dt_ns (signed convert, as vcvtsi2sd)
    LDRV(d1, d_1e6, x9)
    fdiv    d1, d0, d1                  // ms
    STRV(d0, tm_tmp, x9)
    mov     w0, #2
    fmov    d0, d1
    bl      _write_f64_2dp
    mov     w0, #2
    LADDR(x1, msg_ms_open)
    bl      _write_cstr
    scvtf   d0, x19
    LDRV(d1, d_1e9, x9)
    fmul    d0, d0, d1
    LDRV(d1, tm_tmp, x9)
    fdiv    d0, d0, d1                  // tok/s
    mov     w0, #2
    bl      _write_f64_2dp
    mov     w0, #2
    LADDR(x1, msg_tps_end)
    bl      _write_cstr

    // Decode stats
    mov     w0, #2
    LADDR(x1, msg_decode)
    bl      _write_cstr
    mov     w0, #2
    mov     x1, x24
    bl      _write_u64
    mov     w0, #2
    LADDR(x1, msg_in)
    bl      _write_cstr

    LDRV(x10, tm_decode_end, x9)
    LDRV(x11, tm_decode_start, x9)
    subs    x10, x10, x11
    b.ne    Ldec_nz
    mov     x10, #1
Ldec_nz:
    scvtf   d0, x10                     // dt_ns
    STRV(d0, tm_tmp, x9)
    LDRV(d1, d_1e6, x9)
    fdiv    d0, d0, d1                  // ms
    mov     w0, #2
    bl      _write_f64_2dp
    mov     w0, #2
    LADDR(x1, msg_ms_open)
    bl      _write_cstr
    mov     x10, x24
    cmp     x10, #1
    b.ls    Ldec_cnt_ok
    sub     x10, x10, #1                // exact number of decode forward passes
Ldec_cnt_ok:
    scvtf   d0, x10
    LDRV(d1, d_1e9, x9)
    fmul    d0, d0, d1
    LDRV(d1, tm_tmp, x9)
    fdiv    d0, d0, d1
    mov     w0, #2
    bl      _write_f64_2dp
    mov     w0, #2
    LADDR(x1, msg_tps_thr)
    bl      _write_cstr
    mov     w0, #2
    LDRV(x1, opt_threads, x9)
    bl      _write_u64

    LDRV(w10, opt_chat, x9)
    cbz     w10, Lstats_close_single
    mov     w0, #2
    LADDR(x1, msg_ctx_lbl)
    bl      _write_cstr
    mov     w0, #2
    mov     x1, x22
    bl      _write_u64
    mov     w0, #2
    LADDR(x1, msg_slash)
    bl      _write_cstr
    mov     w0, #2
    ldr     x1, [x20, #CTX_MAX_SEQ]
    bl      _write_u64
    mov     w0, #2
    LADDR(x1, msg_nl)
    mov     x2, #1
    bl      _sys_write_all
    b       Lrt_done

Lstats_close_single:
    mov     w0, #2
    LADDR(x1, msg_close_nl)
    bl      _write_cstr

Lrt_done:
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #80
    ret

// ----------------------------------------------------------------------------
// int64 read_stdin_line(char *buf in x0, uint64 max_len in x1)
// Raw Darwin read(0, ...) line reader (x16 = SYS_read = 3, svc #0x80; carry
// set -> x0 = positive errno, normalized to -errno; EINTR (-4) retried).
// Returns len >= 0, or -1 on EOF (or read error with nothing buffered).
// Frame (48 bytes): fp/lr, x19-x21, [sp+40] = 1-byte read buffer.
// ----------------------------------------------------------------------------
    .p2align 4
read_stdin_line:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    str     x21, [sp, #32]
    mov     x19, x0                     // buf
    sub     x20, x1, #1                 // max_len - 1
    mov     x21, #0                     // len
Lrd_lp:
    mov     x0, #0                      // fd = 0 (stdin)
    add     x1, sp, #40
    mov     x2, #1
    mov     x16, #SYS_read
    svc     #0x80
    b.cc    1f
    neg     x0, x0                      // carry set: -errno
1:
    cmn     x0, #4                      // EINTR
    b.eq    Lrd_lp
    cmp     x0, #0
    b.le    Lrd_eof
    ldrb    w10, [sp, #40]
    cmp     w10, #10                    // '\n'
    b.eq    Lrd_done
    cmp     w10, #13                    // '\r'
    b.eq    Lrd_lp
    cmp     x21, x20
    b.hs    Lrd_lp
    strb    w10, [x19, x21]
    add     x21, x21, #1
    b       Lrd_lp
Lrd_eof:
    cbnz    x21, Lrd_done
    mov     x0, #-1
    b       Lrd_ret
Lrd_done:
    strb    wzr, [x19, x21]
    mov     x0, x21
Lrd_ret:
    ldr     x21, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

// ----------------------------------------------------------------------------
// uint64 pick_next_token(void) -> x0
// Greedy argmax when opt_temp <= 0.0f (or NaN), else temperature + top-p
// sampling. Leaf with tail branches (lr untouched).
// x86 `vucomiss; ja` is false on unordered; AArch64 `b.gt` is false on
// unordered too (b.hi would be TRUE on unordered, so it is not used here).
// ----------------------------------------------------------------------------
    .p2align 4
pick_next_token:
    LADDR(x9, _g_ctx)
    LDRV(s0, opt_temp, x10)
    fcmp    s0, #0.0
    b.gt    Lsample
    ldr     x0, [x9, #CTX_BUF_LOGITS]
    ldr     x1, [x9, #CTX_VOCAB_SIZE]
    b       _argmax_f32
Lsample:
    ldr     x0, [x9, #CTX_BUF_LOGITS]
    ldr     x1, [x9, #CTX_BUF_PROBS]
    ldr     x2, [x9, #CTX_VOCAB_SIZE]
    LDRV(s1, opt_topp, x10)             // s0 = temp (already loaded)
    LADDR(x3, opt_rng)
    b       _sample_top_p

// ----------------------------------------------------------------------------
// void write_tok_csv_stderr(const uint32 *toks in x0, uint64 count in x1)
// ----------------------------------------------------------------------------
    .p2align 4
write_tok_csv_stderr:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    str     x21, [sp, #32]
    mov     x19, x0
    mov     x20, x1
    mov     x21, #0
Lwc_lp:
    cmp     x21, x20
    b.hs    Lwc_done
    cbz     x21, Lwc_num
    mov     w0, #2
    LADDR(x1, msg_comma)                // no NUL: explicit length 1
    mov     x2, #1
    bl      _sys_write_all
Lwc_num:
    mov     w0, #2
    ldr     w1, [x19, x21, lsl #2]      // zero-extends (x86 mov esi)
    bl      _write_u64
    add     x21, x21, #1
    b       Lwc_lp
Lwc_done:
    mov     w0, #2
    LADDR(x1, msg_nl)
    mov     x2, #1
    bl      _sys_write_all
    ldr     x21, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

// ============================================================================
// Read-only data
// ============================================================================
    .section __TEXT,__const
    .p2align 3
d_1e6:          .double 1000000.0
d_1e9:          .double 1000000000.0

flg_m:          .asciz "-m"
flg_p:          .asciz "-p"
flg_n:          .asciz "-n"
flg_t:          .asciz "-t"
flg_c:          .asciz "-c"
flg_think:      .asciz "--think"
flg_raw:        .asciz "--raw"
flg_tokens:     .asciz "--tokens"
flg_temp:       .asciz "--temp"
flg_topp:       .asciz "--topp"
flg_seed:       .asciz "--seed"
flg_dump:       .asciz "--dump-logits"
flg_ptoks:      .asciz "--print-tokens"
flg_chat:       .asciz "--chat"
flg_h:          .asciz "-h"
flg_help:       .asciz "--help"

cmd_quit:       .asciz "/quit"
cmd_exit_slash: .asciz "/exit"
cmd_exit:       .asciz "exit"
cmd_clear:      .asciz "/clear"
cmd_new:        .asciz "/new"
cmd_reset:      .asciz "/reset"
cmd_think:      .asciz "/think"
cmd_nothink:    .asciz "/nothink"

def_prompt:     .asciz "Hello!"
msg_nl:         .byte 10                // no NUL: always written with length 1
msg_comma:      .ascii ","              // no NUL: always written with length 1
msg_slash:      .asciz "/"
msg_ptoks:      .asciz "PROMPT_TOKENS:"
msg_gtoks:      .asciz "GEN_TOKENS:"
msg_prefill:    .asciz "[asm-llm] prefill: "
msg_decode:     .asciz "[asm-llm] decode : "
msg_in:         .asciz " tok in "
msg_ms_open:    .asciz " ms ("
msg_tps_end:    .asciz " tok/s)\n"
msg_tps_thr:    .asciz " tok/s, threads="
msg_ctx_lbl:    .asciz ") ctx="
msg_close_nl:   .asciz ")\n"
msg_chat_help:  .asciz "Interactive Multi-Turn Chat (/clear, /think, /nothink, /quit)\n"
msg_chat_prompt: .asciz "\nasm-llm> "
msg_chat_cleared: .asciz "[chat] history cleared (ctx=0/"
msg_ctx_full:   .asciz "[chat] context full, resetting KV-cache\n"
msg_think_on:   .asciz "[mode] think=1\n"
msg_think_off:  .asciz "[mode] think=0\n"
msg_err_model:  .asciz "error: failed to load .asmbin model\n"
msg_err_prompt: .asciz "error: empty prompt\n"
msg_usage:
    .ascii "asm-llm (pure AArch64 NEON Qwen3-0.6B Q8_0, Apple-chip macOS)\n"
    .ascii "Usage: asm-llm -m <model.asmbin> [options]\n"
    .ascii "  -m <path>            Path to .asmbin model (required)\n"
    .ascii "  -p <prompt>          Prompt text (default: Hello!)\n"
    .ascii "  -n <max_tokens>      Max generated tokens (default: 128)\n"
    .ascii "  -t <threads>         Thread count (default: 32)\n"
    .ascii "  -c <ctx_len>         Max context / KV cache length (default: 2048)\n"
    .ascii "  --chat               Interactive multi-turn chat (preserves KV-cache)\n"
    .ascii "  --think              Enable Qwen3 <think> reasoning mode\n"
    .ascii "  --raw                Do not wrap prompt in Qwen3 chat template\n"
    .ascii "  --tokens <csv>       Pass exact comma-separated token IDs\n"
    .ascii "  --temp <float>       Temperature (0.0 = greedy, default: 0.0)\n"
    .ascii "  --topp <float>       Top-p threshold when temp > 0 (default: 0.95)\n"
    .ascii "  --seed <uint>        PRNG seed for sampling (default: 42)\n"
    .ascii "  --dump-logits <path> Dump float32 prefill logits to file\n"
    .asciz "  --print-tokens       Print prompt & generated token IDs to stderr\n"

// ============================================================================
// Zeroed data (file-local)
// ============================================================================
    .section __DATA,__bss
    .p2align 3
opt_model:        .space 8
opt_prompt:       .space 8
opt_max_tok:      .space 8
opt_threads:      .space 8
opt_ctx_len:      .space 8
opt_tokens_csv:   .space 8
opt_dump_logits:  .space 8
opt_rng:          .space 8
g_chat_pos:       .space 8
opt_temp:         .space 4
opt_topp:         .space 4
opt_think:        .space 4
opt_raw:          .space 4
opt_chat:         .space 4
opt_has_prompt:   .space 4
opt_print_toks:   .space 4
                  .space 4              // pad: keep the 8-byte slots aligned
tm_prefill_start: .space 8
tm_prefill_end:   .space 8
tm_decode_start:  .space 8
tm_decode_end:    .space 8
tm_tmp:           .space 8
g_line_buf:       .space 4096
