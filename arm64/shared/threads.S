// ============================================================================
// threads.S -- Darwin AArch64 port of shared/threads.asm
// pthread + __ulock thread pool for matmul_q8_0 (FAST_Q8=1 path only)
//
// Architecture (same as x86):
//   - Spawns (n_threads - 1) workers. x86 used raw SYS_clone with private mmap
//     stacks; Darwin has no clone, so workers come from libSystem
//     pthread_create (default attrs, default stack) and the start routine gets
//     its tid as the argument. tp_shutdown joins them with pthread_join.
//   - Lock-free cache-line-isolated completion array (tp_done_arr[tid * 128]):
//     each worker signals completion with a release store (stlr) to its own
//     128-byte cache line (Apple M line size; x86 used 64).
//   - Hybrid spin-then-sleep wakeup with a Dekker fence: zero kernel calls
//     during active generation, zero idle CPU burn when paused. The futex
//     becomes the raw Darwin __ulock_wait / __ulock_wake syscalls
//     (svc #0x80, x16 = 515 / 516, op UL_COMPARE_AND_WAIT = 1 on the 32-bit
//     tp_gen word, ULF_WAKE_ALL = 0x100 for wake-all).
//   - Deterministic ceiling-balanced static partitioning: outputs are
//     BIT-FOR-BIT identical across 1T..64T.
//
// Memory order (x86 TSO made explicit):
//   - Producer (dispatch): job params are plain str, then
//     `ldaddal tp_gen` (release: params are visible before the new gen),
//     then `dmb ish` (store->load fence for Dekker), then load tp_waiters.
//   - Worker spin: `ldar tp_gen` (acquire: params read after it are fresh).
//   - Worker sleep: `ldaddal tp_waiters, +1`, `dmb ish`, `ldar tp_gen`,
//     then __ulock_wait(tp_gen, my_gen); the kernel re-checks the value, so a
//     gen bump between our check and the syscall returns at once.
//     With seq_cst on both sides, either the producer sees waiters != 0 and
//     wakes, or the worker sees the new gen: no lost wakeup.
//   - Completion: worker `stlr my_gen` to its slot (release: its output rows
//     are visible first); main `ldar` on each slot, then `dmb ishld` (x86
//     lfence) before returning.
//   - `lock inc/dec/xadd` -> `ldaddal`; `pause` -> `yield`.
// ============================================================================

#include "constants.h"

#ifndef SPIN_LIMIT                      // overridable for stress tests only
#define SPIN_LIMIT  200000              // 0x30D40
#endif

// Control block layout (one 128-byte line, like the x86 .bss group)
#define TPC_GEN     0                   // uint32 generation (ulock word)
#define TPC_STOP    4                   // uint32 stop flag
#define TPC_NTHR    8                   // uint64 n_threads
#define TPC_W       16
#define TPC_X       24
#define TPC_OUT     32
#define TPC_M       40
#define TPC_K       48                  // K == 0 -> gqa_attn_range job

// Load the address of a local symbol: adrp + add
.macro ADDR rd, sym
    adrp    \rd, \sym@PAGE
    add     \rd, \rd, \sym@PAGEOFF
.endm

    .text

    .globl  _tp_init
    .globl  _tp_shutdown
    .globl  _tp_matmul_q8_0
    .globl  _tp_gqa_attn

// ----------------------------------------------------------------------------
// void tp_init(uint64 n_threads)
// x0 = requested total thread count (clamped to [1, MAX_THREADS], signed)
// ----------------------------------------------------------------------------
    .p2align 4
_tp_init:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]

    cmp     x0, #1
    b.ge    Linit_chk_max
    mov     x0, #1
Linit_chk_max:
    cmp     x0, #MAX_THREADS
    b.le    Linit_store_n
    mov     x0, #MAX_THREADS
Linit_store_n:
    ADDR    x21, _tp_ctl
    str     x0, [x21, #TPC_NTHR]
    str     wzr, [x21, #TPC_GEN]
    str     wzr, [x21, #TPC_STOP]
    ADDR    x9, _tp_waiters
    str     wzr, [x9]

    // Clear per-worker completion slots
    ADDR    x9, _tp_done_arr
    mov     x10, #0
Linit_clr_lp:
    cmp     x10, #MAX_THREADS
    b.hs    Linit_clr_done
    add     x11, x9, x10, lsl #TP_SLOT_SHIFT     // tid * 128 bytes
    str     wzr, [x11]
    add     x10, x10, #1
    b       Linit_clr_lp
Linit_clr_done:

    cmp     x0, #1
    b.le    Linit_done

    mov     x20, x0                     // total threads
    mov     x19, #1                     // worker tid = 1 .. n_threads - 1
    ADDR    x22, _tp_threads
Linit_spawn_lp:
    cmp     x19, x20
    b.hs    Linit_done

    // pthread_create(&tp_threads[tid], NULL, tp_worker, (void *)tid)
    add     x0, x22, x19, lsl #3
    mov     x1, #0
    ADDR    x2, _tp_worker
    mov     x3, x19                     // pass tid as the start-routine argument
    bl      _pthread_create
    cbnz    w0, Linit_spawn_fail        // returns 0 or a positive errno

    add     x19, x19, #1
    b       Linit_spawn_lp

Linit_spawn_fail:
    // Only tids 1 .. x19-1 exist: shrink the pool. Workers read n_threads only
    // after an acquire of a later gen bump (a release), so this plain store is
    // seen in time.
    str     x19, [x21, #TPC_NTHR]
Linit_done:
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

// ----------------------------------------------------------------------------
// void *tp_worker(void *tid)  -- pthread start routine (x86: .worker_entry)
// x0 = worker tid (1 .. n_threads-1). Returns NULL when tp_stop is seen.
// x19 = tid, x20 = my_gen, x21 = r0, x22 = r1, x23 = spin count, x24 = &ctl
// ----------------------------------------------------------------------------
    .p2align 4
_tp_worker:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]

    mov     x19, x0                     // tid
    mov     w20, #0                     // my_gen = 0
    ADDR    x24, _tp_ctl                // tp_gen is at offset 0 (ldar needs [xN])

Lw_wait:
    movz    w23, #(SPIN_LIMIT & 0xFFFF)
    movk    w23, #(SPIN_LIMIT >> 16), lsl #16
Lw_spin:
    ldar    w8, [x24]                   // acquire load of tp_gen
    cmp     w8, w20
    b.ne    Lw_got_job
    yield
    subs    w23, w23, #1
    b.ne    Lw_spin

    // Dekker: announce ourselves as a waiter (seq_cst), then re-check gen.
    ADDR    x9, _tp_waiters
    mov     w10, #1
    ldaddal w10, w11, [x9]              // x86: lock inc dword [tp_waiters]
    dmb     ish
    ldar    w8, [x24]
    cmp     w8, w20
    b.ne    Lw_unwait

    // __ulock_wait(UL_COMPARE_AND_WAIT, &tp_gen, my_gen, timeout = 0 (none))
    // Sleeps only while *tp_gen == my_gen. Errors (EINTR, spurious) are fine:
    // we always loop back and re-check.
    mov     w0, #UL_COMPARE_AND_WAIT
    mov     x1, x24
    mov     w2, w20                     // zero-extended into x2
    mov     w3, #0
    mov     x16, #SYS_ulock_wait
    svc     #0x80

Lw_unwait:
    ADDR    x9, _tp_waiters
    mov     w10, #-1
    ldaddal w10, w11, [x9]              // x86: lock dec dword [tp_waiters]
    b       Lw_wait

Lw_got_job:
    // The ldar of tp_gen above orders these plain loads after it.
    ldr     w9, [x24, #TPC_STOP]
    cbnz    w9, Lw_exit
    mov     w20, w8                     // latch new generation

    // Ceiling-balanced partitioning: r0 = (tid*M + N - 1) / N,
    // r1 = ((tid+1)*M + N - 1) / N (r1 = M for the last tid).
    // Guarantees tid=0 always gets work first and 1-row/1-head balance across 1..64T.
    ldr     x10, [x24, #TPC_M]          // M
    ldr     x11, [x24, #TPC_NTHR]       // N
    sub     x12, x11, #1                // N - 1
    mul     x13, x10, x19
    add     x13, x13, x12
    udiv    x21, x13, x11               // r0

    add     x13, x19, #1
    cmp     x13, x11
    b.eq    Lw_last_slice
    mul     x13, x13, x10
    add     x13, x13, x12
    udiv    x22, x13, x11               // r1
    b       Lw_run_slice
Lw_last_slice:
    mov     x22, x10                    // r1 = M

Lw_run_slice:
    cmp     x22, x21
    b.le    Lw_job_done

    ldr     x0, [x24, #TPC_W]
    ldr     x1, [x24, #TPC_X]
    ldr     x2, [x24, #TPC_OUT]
    ldr     x3, [x24, #TPC_K]
    cbz     x3, Lw_run_attn
    mov     x4, x21                     // r0
    mov     x5, x22                     // r1
    bl      _matmul_q8_0_range          // (W, x, out, K, r0, r1)
    b       Lw_job_done
Lw_run_attn:
    mov     x3, x21                     // h0
    mov     x4, x22                     // h1
    bl      _gqa_attn_range             // (layer_kv_base, pos, scale_gqa_packed, h0, h1)

Lw_job_done:
    // Release store to the worker's private 128B cache line.
    ADDR    x9, _tp_done_arr
    add     x9, x9, x19, lsl #TP_SLOT_SHIFT
    stlr    w20, [x9]
    b       Lw_wait

Lw_exit:
    mov     x0, #0                      // return NULL (x86: SYS_exit + hlt)
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret

// ----------------------------------------------------------------------------
// void tp_shutdown(void)
// Sets stop, bumps gen, wakes all, then joins every worker. Afterwards
// n_threads = 1 (so a stray tp_* call runs single-threaded instead of
// spinning on workers that no longer exist); tp_init may be called again.
// ----------------------------------------------------------------------------
    .p2align 4
_tp_shutdown:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]

    ADDR    x21, _tp_ctl
    ldr     x20, [x21, #TPC_NTHR]
    cmp     x20, #1
    b.le    Lsd_ret

    mov     w9, #1
    str     w9, [x21, #TPC_STOP]
    mov     w9, #1
    ldaddal w9, w10, [x21]              // x86: lock inc dword [tp_gen] (release)
    dmb     ish

    // __ulock_wake(UL_COMPARE_AND_WAIT | ULF_WAKE_ALL, &tp_gen, 0)
    mov     w0, #(UL_COMPARE_AND_WAIT | ULF_WAKE_ALL)
    mov     x1, x21
    mov     x2, #0
    mov     x16, #SYS_ulock_wake
    svc     #0x80                       // ENOENT (no waiter) is fine

    // pthread_join(tp_threads[tid], NULL) for tid = 1 .. n_threads-1
    ADDR    x22, _tp_threads
    mov     x19, #1
Lsd_join_lp:
    cmp     x19, x20
    b.hs    Lsd_joined
    ldr     x0, [x22, x19, lsl #3]
    mov     x1, #0
    bl      _pthread_join
    add     x19, x19, #1
    b       Lsd_join_lp
Lsd_joined:
    mov     x9, #1
    str     x9, [x21, #TPC_NTHR]
Lsd_ret:
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

// ----------------------------------------------------------------------------
// void tp_matmul_q8_0(const void *W, const float *x, float *out, uint64 M, uint64 K)
// x0 = W, x1 = x (f32), x2 = out (f32), x3 = M, x4 = K
//
// Shared frame for tp_matmul_q8_0 / tp_gqa_attn (64 bytes):
//   [sp+0] fp, lr  [sp+16] x19,x20  [sp+32] x21,x22  [sp+48] x23,x24
// In Ltp_dispatch: x19 = &ctl, x20 = new_gen, x21 = r1(tid 0), x22 = &done,
// x23 = tid loop, x24 = n_threads.
// ----------------------------------------------------------------------------
    .p2align 4
_tp_matmul_q8_0:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    mov     x19, x0                     // W
    mov     x20, x1                     // x
    mov     x21, x2                     // out
    mov     x22, x3                     // M
    mov     x23, x4                     // K

    // Quantize input vector x[0..K-1] to Q8_0 ONCE for all worker threads
    mov     x0, x20                     // x
    mov     x1, x23                     // K
    bl      _quantize_x_q8_0

    ADDR    x9, _tp_ctl
    ldr     x24, [x9, #TPC_NTHR]
    cmp     x24, #1
    b.le    Lmm_single_thread

    str     x19, [x9, #TPC_W]
    str     x20, [x9, #TPC_X]
    str     x21, [x9, #TPC_OUT]
    str     x22, [x9, #TPC_M]
    str     x23, [x9, #TPC_K]
    b       Ltp_dispatch

Lmm_single_thread:
    // Tail call matmul_q8_0_range(W, x, out, K, 0, M)
    mov     x0, x19
    mov     x1, x20
    mov     x2, x21
    mov     x3, x23                     // K
    mov     x4, #0                      // r0 = 0
    mov     x5, x22                     // r1 = M
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    b       _matmul_q8_0_range

// ----------------------------------------------------------------------------
// void tp_gqa_attn(uint64 layer_kv_base, uint64 pos, uint64 scale_gqa_packed,
//                  uint64 n_heads)
// x0 = layer_kv_base, x1 = pos, x2 = scale_gqa_packed, x3 = n_heads
// Dispatches GQA attention across the thread pool (tp_K = 0 signals attn job).
// ----------------------------------------------------------------------------
    .p2align 4
_tp_gqa_attn:
    ADDR    x9, _tp_ctl
    ldr     x10, [x9, #TPC_NTHR]
    cmp     x10, #1
    b.le    Lattn_single

    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    mov     x24, x10                    // n_threads

    str     x0, [x9, #TPC_W]
    str     x1, [x9, #TPC_X]
    str     x2, [x9, #TPC_OUT]
    str     x3, [x9, #TPC_M]
    str     xzr, [x9, #TPC_K]           // K == 0 -> gqa_attn_range job
    b       Ltp_dispatch

Lattn_single:
    mov     x4, x3                      // h1 = n_heads
    mov     x3, #0                      // h0 = 0
    b       _gqa_attn_range

// ----------------------------------------------------------------------------
// Common dispatch (frame of tp_matmul_q8_0 active, x24 = n_threads > 1,
// job params already stored in the control block).
// ----------------------------------------------------------------------------
Ltp_dispatch:
    ADDR    x19, _tp_ctl

    // Release barrier: atomically increment generation, capture new gen.
    mov     w9, #1
    ldaddal w9, w20, [x19]              // x86: lock xadd dword [tp_gen]
    add     w20, w20, #1                // w20 = new_gen
    dmb     ish                         // Dekker: gen store before waiters load

    ADDR    x9, _tp_waiters
    ldr     w10, [x9]
    cbz     w10, Ltp_run_main_slice
    // __ulock_wake(UL_COMPARE_AND_WAIT | ULF_WAKE_ALL, &tp_gen, 0)
    mov     w0, #(UL_COMPARE_AND_WAIT | ULF_WAKE_ALL)
    mov     x1, x19
    mov     x2, #0
    mov     x16, #SYS_ulock_wake
    svc     #0x80

Ltp_run_main_slice:
    ldr     x10, [x19, #TPC_M]
    add     x10, x10, x24
    sub     x10, x10, #1
    udiv    x21, x10, x24               // r1 for tid = 0: ceil(M / N)
    cbz     x21, Ltp_wait_workers

    ldr     x0, [x19, #TPC_W]
    ldr     x1, [x19, #TPC_X]
    ldr     x2, [x19, #TPC_OUT]
    ldr     x3, [x19, #TPC_K]
    cbz     x3, Ltp_main_attn
    mov     x4, #0                      // r0 = 0
    mov     x5, x21                     // r1
    bl      _matmul_q8_0_range
    b       Ltp_wait_workers
Ltp_main_attn:
    mov     x3, #0                      // h0 = 0
    mov     x4, x21                     // h1
    bl      _gqa_attn_range

Ltp_wait_workers:
    // Wait for each worker tid = 1 .. n_threads-1 to store new_gen in its line
    ADDR    x22, _tp_done_arr
    mov     x23, #1
Ltp_wait_tid:
    cmp     x23, x24
    b.hs    Ltp_all_done
    add     x9, x22, x23, lsl #TP_SLOT_SHIFT
Ltp_spin_tid:
    ldar    w10, [x9]
    cmp     w10, w20
    b.eq    Ltp_next_tid
    yield
    b       Ltp_spin_tid
Ltp_next_tid:
    add     x23, x23, #1
    b       Ltp_wait_tid

Ltp_all_done:
    dmb     ishld                       // x86: lfence
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret

// ----------------------------------------------------------------------------
// Zeroed data. Each group on its own 128-byte (Apple M) cache line.
// ----------------------------------------------------------------------------
// gen, stop, n_threads, W, x, out, M, K (see TPC_* offsets)
.zerofill __DATA,__bss,_tp_ctl,128,7
// Dekker waiter count, isolated line
.zerofill __DATA,__bss,_tp_waiters,128,7
// 128-byte isolated completion slot per worker (MAX_THREADS * 128 = 8192 bytes)
.zerofill __DATA,__bss,_tp_done_arr,MAX_THREADS*TP_SLOT_STRIDE,7
// pthread_t per worker (index = tid)
.zerofill __DATA,__bss,_tp_threads,MAX_THREADS*8,3
