# llm.asm on Apple-chip macOS (AArch64 + NEON): port conventions

Target (B) of PORT-ARM64.md. Every ported file follows this page, so the pieces link and agree.
The x86 sources stay as they are; the port lives under `arm64/`, mirroring the tree:

    arm64/shared/constants.h        (from shared/constants.inc: #define, Darwin values)
    arm64/shared/syscalls.S         (from shared/syscalls.asm)
    arm64/shared/math.S             (from shared/math.asm)
    arm64/shared/matmul.S           (from shared/matmul.asm, FAST_Q8=1 path only)
    arm64/shared/threads.S          (from shared/threads.asm)
    arm64/shared/tokenizer.S        (from shared/tokenizer.asm)
    arm64/shared/transformer.S      (from shared/transformer.asm)
    arm64/01-qwen3-inference/main.S       (from 01-qwen3-inference/main.asm)
    arm64/01-qwen3-inference/test_math.S  (from 01-qwen3-inference/test_math.asm)
    arm64/Makefile                  (builds into build-arm64/)

Machine: Apple M4 Max (10 P + 4 E cores). FEAT_DotProd, FEAT_I8MM, FEAT_LSE, FP16 are all present.

## Assembler, files, link

- Files are `.S` (C preprocessor runs first), assembled by the system clang: `clang -arch arm64 -c file.S -o file.o`.
  Constants come from `#include "constants.h"` (`#define NAME value`). No NASM. Install nothing.
- Link with `clang -arch arm64 -o build-arm64/<prog> <objs>` (libSystem is linked; the entry is `_main`).
- Comments: `//` or `/* */`. CORRECTION (from the main.S port): on Darwin arm64 `;` STARTS A COMMENT, it is not a
  statement separator: anything after `;` on a line is silently dropped. The statement separator is `%%` (use it in
  one-line macros). Never write two instructions on one line with `;`.
- FAST_Q8=1 (the default INT8xINT8 path) is the only matmul path ported. FAST_Q8=0 (legacy FP32 activations) is NOT.

## Symbols and sections

- Every global symbol gets a leading underscore in the source: `.globl _rmsnorm_neon` / `_rmsnorm_neon:`.
- Names: the x86 `_avx2` suffix becomes `_neon` (`rmsnorm_avx2` -> `_rmsnorm_neon`, `dot_f32_avx2` -> `_dot_f32_neon`,
  `fast_expf_avx2` -> `_fast_expf_neon`, `rope_apply_avx2` -> `_rope_apply_neon`, `softmax_avx2` -> `_softmax_neon`,
  `silu_mul_avx2` -> `_silu_mul_neon`, `vec_add_avx2` -> `_vec_add_neon`, `saxpy_f32_avx2` -> `_saxpy_f32_neon`).
  Every other name keeps its x86 name with the underscore (`_matmul_q8_0_range`, `_sys_write_all`, `_g_ctx`, ...).
  `_start` becomes `_main`.
- Code: `.text`, `.p2align 4` before functions and hot loops.
- Read-only data: `.section __TEXT,__const` with `.p2align` as needed (`.p2align 6` for 64-byte alignment).
- Zeroed data: `.zerofill __DATA,__bss,_name,size,align_log2` (or `.section __DATA,__bss` + `.p2align` + `.space`).
- Writable initialized data: `.section __DATA,__data`.
- Addresses: `adrp xN, _sym@PAGE` + `add xN, xN, _sym@PAGEOFF` (or `ldr xN, [xN, _sym@PAGEOFF]`). Symbols across our own
  objects are in one image: @PAGE/@PAGEOFF works, no GOT. libSystem functions are called with `bl _pthread_create` etc.
- 64-bit immediates: `movz`/`movk` (or a literal in __const).

## Calling convention: AAPCS64, mapped from the x86 SysV order

- Integer/pointer arguments in the x86 order rdi, rsi, rdx, rcx, r8, r9 go to x0, x1, x2, x3, x4, x5.
- Float arguments in the x86 order xmm0, xmm1 go to s0, s1 (doubles: d0, d1). Integer and float arguments are numbered
  separately, as in SysV. Example: `sample_top_p(logits, probs, vocab, temp, topp, rng_state)` = x0, x1, x2, s0, s1, x3.
- Returns: x0 (integer/pointer), s0 (float), d0 (double). `fast_sincos_f64` returns d0 = sin, d1 = cos;
  `fast_sincosf` returns s0 = sin, s1 = cos.
- Callee-saved: x19-x28, x29 (fp), x30 (lr) and the LOW 64 bits of v8-v15 (d8-d15). Everything else is the callee's.
  x18 is reserved by Darwin: never touch it. x16/x17 may be clobbered by any call (veneers) and are the syscall number.
- SP is 16-byte aligned at all times. Frames: `stp x29, x30, [sp, #-N]!` / `mov x29, sp` ... `ldp x29, x30, [sp], #N`.
  Save x19-x28 / d8-d15 with stp/ldp when used. No red zone below sp.
- Functions that are only ever called from our own code may keep a PRIVATE contract when the x86 code had one, but it
  must be written in a comment at the function head. Fixed private contracts:
  - `_fast_expf_neon`: in v0.4s (4 floats), out v0.4s; clobbers ONLY v0-v7 and no general register; callers keep their
    live vectors in v16-v31 across the call (no save needed: the callee does not touch them).
  - `_fast_expf_scalar`: in s0, out s0; same clobber set as `_fast_expf_neon`.

## Errors and syscalls

- Raw Darwin syscalls: number in x16, args x0-x5, `svc #0x80`. On error the carry flag is set and x0 is the POSITIVE errno.
  Every wrapper in syscalls.S normalizes to the Linux convention the callers expect: on error return `-errno` in x0
  (`b.cc 1f; neg x0, x0; 1:`). So callers port one-for-one (`tbnz x0, #63, err` for `js`).
- Darwin numbers (arm64, from <sys/syscall.h>): exit 1, read 3, write 4, close 6, munmap 73, mmap 197, fstat64 339,
  openat 463, ulock_wait 515, ulock_wake 516. Values: AT_FDCWD -2, O_RDONLY 0, O_WRONLY|O_CREAT|O_TRUNC 0x601,
  PROT_READ 1, PROT_READ|WRITE 3, MAP_PRIVATE 2, MAP_PRIVATE|MAP_ANON 0x1002, struct stat 144 bytes, st_size at 96.
  EINTR is 4 (retry on -4, as the x86 code does).
- Monotonic clock: `mrs x0, cntvct_el0` and `mrs x1, cntfrq_el0`, ns = ticks * 1e9 / freq (no syscall).
- Threads (threads.S): `pthread_create` / `pthread_join` from libSystem (Darwin has no clone). The futex becomes
  `__ulock_wait` / `__ulock_wake` (raw svc 515/516, op UL_COMPARE_AND_WAIT = 1, wake-all flag ULF_WAKE_ALL = 0x100).
  Memory order: x86 relies on TSO, so plain x86 stores that publish become `stlr`, the loads that observe them `ldar`,
  `lock xadd/inc/dec` become `ldaddal`, and `lfence` becomes `dmb ishld`. The spin-then-sleep handshake needs seq_cst on
  both sides (`ldaddal` plus `dmb ish`). `pause` becomes `yield`. Per-thread completion slots use a 128-byte stride.

## Numerics (keep bit-exact with x86 where x86 was exact)

- `vcvtps2dq` and `vroundps imm 0` round to nearest even: use `fcvtns` / `frintn`. Never `fcvtzs` where x86 rounded.
  `vcvttsd2si` (truncation) is `fcvtzs`.
- `vucomiss` + ja/jb/... : x86 unordered sets ZF=PF=CF=1. Map each branch so that NaN goes the same way as on x86
  (after `fcmp`, unordered sets C and V (NZCV = 0011). CORRECTION: `b.hi` (C=1 and Z=0) is TRUE on NaN; `b.gt`,
  `b.ge`, `b.lo` (= `b.cc`), `b.mi`, `b.eq` are FALSE on NaN. x86 `ja` after `ucomiss` (false on NaN) maps to `b.gt`;
  x86 `jb` (TRUE on NaN) maps to `b.lt` (N!=V: true on NaN) or `b.cs`/`b.hs` inverted as needed; check every site).
- INT8 dot products: `sdot vD.4s, vA.16b, vB.16b` (signed x signed); no abs/sign trick. FP16 scales: `ldr h` + `fcvt`,
  or `ldr d` + `fcvtl v.4s, v.4h`.
- Horizontal sums: `faddp` / `faddv` (and `addv` for integers). Keep the x86 summation ORDER where the test or the
  bit-exactness across thread counts depends on it; otherwise document the order you use.
- Cache line on Apple M is 128 bytes: prefetch with `prfm pldl1keep, [x, #dist]`.

## Rules for every port

- Translate the x86 file's behaviour exactly (same functions, same arguments, same outputs); keep the x86 comments that
  explain the math, as `//` comments.
- Assemble your file with `clang -arch arm64 -c` until it has no error. Test your functions with a small C driver
  compiled by the system clang, in `arm64/scratch-<yourfile>/` (scratch only; never delete anything).
- Do not commit, do not push, do not install, do not delete files, open no window. Do not edit the x86 sources.
