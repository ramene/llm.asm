// ============================================================================
// syscalls.S -- Raw Darwin arm64 syscall wrappers & tiny formatting helpers
// Port of shared/syscalls.asm (x86-64 Linux). No libc calls.
//
// Darwin syscall ABI: number in x16, args x0-x5, `svc #0x80`. On error the
// carry flag is set and x0 holds the POSITIVE errno; the kernel changes only
// x0/x1 (and the flags). Every wrapper here normalizes to the Linux convention
// the callers expect: success -> result in x0, error -> -errno in x0.
// ============================================================================

#include "constants.h"

    .text

    .globl _sys_openat_ro
    .globl _sys_openat_wr
    .globl _sys_close
    .globl _sys_fstat
    .globl _sys_mmap_file
    .globl _sys_mmap_anon
    .globl _sys_munmap
    .globl _sys_write_all
    .globl _sys_clock_ns
    .globl _sys_exit_group
    .globl _str_len
    .globl _str_eq
    .globl _parse_u64
    .globl _parse_f32
    .globl _write_cstr
    .globl _write_u64
    .globl _write_f64_2dp

// ----------------------------------------------------------------------------
// int64 sys_openat_ro(const char *path)
// x0 = path -> x0 = fd (or negative errno)
// ----------------------------------------------------------------------------
    .p2align 4
_sys_openat_ro:
    mov     x1, x0
    mov     x0, #AT_FDCWD
    mov     x2, #O_RDONLY
    mov     x3, #0
    mov     x16, #SYS_openat
    svc     #0x80
    b.cc    1f
    neg     x0, x0
1:  ret

// ----------------------------------------------------------------------------
// int64 sys_openat_wr(const char *path)
// x0 = path -> x0 = fd (or negative errno); O_WRONLY|O_CREAT|O_TRUNC, 0644
// ----------------------------------------------------------------------------
    .p2align 4
_sys_openat_wr:
    mov     x1, x0
    mov     x0, #AT_FDCWD
    mov     x2, #O_WRONLY_CREAT_TR
    mov     x3, #MODE_0644
    mov     x16, #SYS_openat
    svc     #0x80
    b.cc    1f
    neg     x0, x0
1:  ret

// ----------------------------------------------------------------------------
// int64 sys_close(int fd)
// ----------------------------------------------------------------------------
    .p2align 4
_sys_close:
    mov     x16, #SYS_close
    svc     #0x80
    b.cc    1f
    neg     x0, x0
1:  ret

// ----------------------------------------------------------------------------
// int64 sys_fstat(int fd, void *statbuf)
// statbuf: STAT_SIZE (144) bytes, st_size at STAT_ST_SIZE (96). fstat64.
// ----------------------------------------------------------------------------
    .p2align 4
_sys_fstat:
    mov     x16, #SYS_fstat64
    svc     #0x80
    b.cc    1f
    neg     x0, x0
1:  ret

// ----------------------------------------------------------------------------
// void *sys_mmap_file(uint64 size, int fd)
// x0 = size, x1 = fd -> x0 = mapped addr (or negative errno)
// size 0 -> -EINVAL (as Linux and libSystem's mmap(); the raw Darwin syscall
// would return 0 with no error).
// ----------------------------------------------------------------------------
    .p2align 4
_sys_mmap_file:
    cbz     x0, Lmmap_einval
    mov     x4, x1              // fd
    mov     x1, x0              // length
    mov     x0, #0              // addr = NULL
    mov     x2, #PROT_READ
    mov     x3, #MAP_PRIVATE
    mov     x5, #0              // offset = 0
    mov     x16, #SYS_mmap
    svc     #0x80
    b.cc    1f
    neg     x0, x0
1:  ret

// ----------------------------------------------------------------------------
// void *sys_mmap_anon(uint64 size)
// x0 = size -> x0 = mapped addr (zeroed, page-aligned) or negative errno
// size 0 -> -EINVAL (see sys_mmap_file).
// ----------------------------------------------------------------------------
    .p2align 4
_sys_mmap_anon:
    cbz     x0, Lmmap_einval
    mov     x1, x0              // length
    mov     x0, #0              // addr = NULL
    mov     x2, #PROT_RW
    mov     x3, #MAP_PRIV_ANON
    mov     x4, #-1             // fd = -1
    mov     x5, #0              // offset = 0
    mov     x16, #SYS_mmap
    svc     #0x80
    b.cc    1f
    neg     x0, x0
1:  ret
Lmmap_einval:
    mov     x0, #-EINVAL
    ret

// ----------------------------------------------------------------------------
// int64 sys_munmap(void *addr, uint64 size)
// ----------------------------------------------------------------------------
    .p2align 4
_sys_munmap:
    mov     x16, #SYS_munmap
    svc     #0x80
    b.cc    1f
    neg     x0, x0
1:  ret

// ----------------------------------------------------------------------------
// int64 sys_write_all(int fd, const void *buf, uint64 len)
// Handles partial writes reliably. Returns 0 on success, <=0 on error
// (-errno, or 0 if write() returned 0 -- same as the x86 code).
// Leaf: state lives in x9-x11 (the kernel preserves all but x0/x1).
// ----------------------------------------------------------------------------
    .p2align 4
_sys_write_all:
    mov     w9, w0              // fd
    mov     x10, x1             // buf
    mov     x11, x2             // remaining
Lwa_loop:
    cbz     x11, Lwa_done
    mov     w0, w9
    mov     x1, x10
    mov     x2, x11
    mov     x16, #SYS_write
    svc     #0x80
    b.cc    1f
    neg     x0, x0              // -errno
1:  cmn     x0, #EINTR          // x0 == -EINTR ?
    b.eq    Lwa_loop
    cmp     x0, #0
    b.le    Lwa_err
    add     x10, x10, x0
    sub     x11, x11, x0
    b       Lwa_loop
Lwa_done:
    mov     x0, #0
Lwa_err:
    ret

// ----------------------------------------------------------------------------
// uint64 sys_clock_ns(void)
// Monotonic time in nanoseconds from the generic timer (no syscall):
//   ns = ticks * 1e9 / freq, computed as (ticks / freq) * 1e9
//        + ((ticks % freq) * 1e9) / freq so nothing overflows 64 bits.
// ----------------------------------------------------------------------------
    .p2align 4
_sys_clock_ns:
    isb
    mrs     x1, cntvct_el0      // ticks
    mrs     x2, cntfrq_el0      // ticks per second
    udiv    x3, x1, x2          // whole seconds
    msub    x4, x3, x2, x1      // remainder ticks
    movz    x5, #0xCA00         // 1000000000 = 0x3B9ACA00
    movk    x5, #0x3B9A, lsl #16
    mul     x0, x3, x5
    mul     x4, x4, x5
    udiv    x4, x4, x2
    add     x0, x0, x4
    ret

// ----------------------------------------------------------------------------
// void sys_exit_group(int code)
// Darwin has no exit_group: SYS_exit ends the whole process.
// ----------------------------------------------------------------------------
    .p2align 4
_sys_exit_group:
    mov     x16, #SYS_exit
    svc     #0x80
    brk     #0

// ----------------------------------------------------------------------------
// uint64 str_len(const char *s)
// ----------------------------------------------------------------------------
    .p2align 4
_str_len:
    mov     x1, x0
    mov     x0, #0
1:  ldrb    w2, [x1, x0]
    cbz     w2, 2f
    add     x0, x0, #1
    b       1b
2:  ret

// ----------------------------------------------------------------------------
// int str_eq(const char *a, const char *b) -> 1 if equal, 0 otherwise
// ----------------------------------------------------------------------------
    .p2align 4
_str_eq:
1:  ldrb    w2, [x0], #1
    ldrb    w3, [x1], #1
    cmp     w2, w3
    b.ne    3f
    cbz     w2, 2f
    b       1b
2:  mov     x0, #1
    ret
3:  mov     x0, #0
    ret

// ----------------------------------------------------------------------------
// uint64 parse_u64(const char *s)
// Parses unsigned decimal integer until non-digit.
// ----------------------------------------------------------------------------
    .p2align 4
_parse_u64:
    mov     x1, x0
    mov     x0, #0
    mov     x3, #10
1:  ldrb    w2, [x1], #1
    sub     w2, w2, #'0'
    cmp     w2, #9
    b.hi    2f                  // unsigned: non-digit
    mul     x0, x0, x3
    add     x0, x0, x2
    b       1b
2:  ret

// ----------------------------------------------------------------------------
// float parse_f32(const char *s) -> s0
// Parses simple decimal float like "0.0", "0.6", "0.95", "1.25", "-2.5".
// Accumulates in double (separate mul / add, no fma, as on x86), then rounds.
// ----------------------------------------------------------------------------
    .p2align 4
_parse_f32:
    movi    d0, #0              // integer + frac accumulator (double)
    adrp    x9, sc_d_ten@PAGE
    add     x9, x9, sc_d_ten@PAGEOFF
    ldr     d1, [x9]            // 10.0
    ldr     d4, [x9, #8]        // 0.1 (sc_d_tenth)
    mov     w3, #0              // sign flag
    ldrb    w2, [x0]
    cmp     w2, #'-'
    b.ne    Lpf_int
    mov     w3, #1
    add     x0, x0, #1
Lpf_int:
    ldrb    w2, [x0]
    sub     w2, w2, #'0'
    cmp     w2, #9
    b.hi    Lpf_dot
    fmul    d0, d0, d1
    scvtf   d2, w2
    fadd    d0, d0, d2
    add     x0, x0, #1
    b       Lpf_int
Lpf_dot:
    ldrb    w2, [x0]
    cmp     w2, #'.'
    b.ne    Lpf_finish
    add     x0, x0, #1
    fmov    d3, d4              // weight = 0.1
Lpf_frac:
    ldrb    w2, [x0]
    sub     w2, w2, #'0'
    cmp     w2, #9
    b.hi    Lpf_finish
    scvtf   d2, w2
    fmul    d2, d2, d3
    fadd    d0, d0, d2
    fmul    d3, d3, d4
    add     x0, x0, #1
    b       Lpf_frac
Lpf_finish:
    cbz     w3, 1f
    fneg    d0, d0              // flip the sign bit (x86: xor d_signbit)
1:  fcvt    s0, d0
    ret

// ----------------------------------------------------------------------------
// void write_cstr(int fd, const char *s)
// ----------------------------------------------------------------------------
    .p2align 4
_write_cstr:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    mov     w19, w0
    mov     x20, x1
    mov     x0, x1
    bl      _str_len
    mov     x2, x0
    mov     w0, w19
    mov     x1, x20
    bl      _sys_write_all
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

// ----------------------------------------------------------------------------
// void write_u64(int fd, uint64 val)
// Frame: [sp+16 .. sp+47] digit buffer (written backwards from sp+48).
// ----------------------------------------------------------------------------
    .p2align 4
_write_u64:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    add     x2, sp, #48         // end ptr (exclusive)
    mov     x3, x2              // write cursor
    mov     x4, #10
    cbnz    x1, 1f
    mov     w5, #'0'
    strb    w5, [x3, #-1]!
    b       2f
1:  udiv    x5, x1, x4          // q = val / 10
    msub    x6, x5, x4, x1      // digit = val - q*10
    add     w6, w6, #'0'
    strb    w6, [x3, #-1]!
    mov     x1, x5
    cbnz    x1, 1b
2:  sub     x2, x2, x3          // len
    mov     x1, x3              // buf
    bl      _sys_write_all      // w0 = fd still
    ldp     x29, x30, [sp], #64
    ret

// ----------------------------------------------------------------------------
// void write_f64_2dp(int fd, double val)
// Formats non-negative double with 2 decimal places (e.g., "123.45").
// scaled = trunc(val*100 + 0.5); x86 vcvttsd2si gives INT64_MIN on NaN or
// overflow, which then clamps to 0. fcvtzs saturates instead (NaN -> 0,
// +big -> INT64_MAX); INT64_MAX is never an exact result, so map it to 0 too.
// Frame: [sp+16] x19/x20, [sp+32] ".XX" buffer.
// ----------------------------------------------------------------------------
    .p2align 4
_write_f64_2dp:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    mov     w19, w0
    adrp    x9, sc_d_100@PAGE
    add     x9, x9, sc_d_100@PAGEOFF
    ldp     d1, d2, [x9]        // 100.0, 0.5
    fmul    d0, d0, d1
    fadd    d0, d0, d2
    fcvtzs  x1, d0              // scaled integer (val * 100)
    mov     x9, #0x7FFFFFFFFFFFFFFF
    cmp     x1, x9
    csel    x1, xzr, x1, eq     // saturated +overflow -> 0 (x86 behaviour)
    cmp     x1, #0
    csel    x1, xzr, x1, lt     // negative -> 0
    mov     x2, #100
    udiv    x3, x1, x2          // int part
    msub    x20, x3, x2, x1     // frac (0..99)
    mov     w0, w19
    mov     x1, x3
    bl      _write_u64
    // Write ".XX"
    mov     w4, #'.'
    strb    w4, [sp, #32]
    mov     x2, #10
    udiv    x3, x20, x2         // tens
    msub    x4, x3, x2, x20     // ones
    add     w3, w3, #'0'
    add     w4, w4, #'0'
    strb    w3, [sp, #33]
    strb    w4, [sp, #34]
    mov     w0, w19
    add     x1, sp, #32
    mov     x2, #3
    bl      _sys_write_all
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

    .section __TEXT,__const
    .p2align 4
sc_d_ten:   .double 10.0
sc_d_tenth: .double 0.1
sc_d_100:   .double 100.0
sc_d_half:  .double 0.5
