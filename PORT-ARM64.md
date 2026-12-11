# PORT-ARM64.md: port inventory for macOS (Intel and Apple chip)

This file counts, line by line, what must change to run llm.asm on macOS.
Every source line is in exactly one class:

- **blank/comment**: no code. Carries over as-is.
- **data/directive**: labels, `db`/`dd`/`resb`, `%define`, `%macro` heads, `extern`/`global`. Carries over (only the syntax changes when the assembler changes).
- **scalar x86 (mechanical)**: GPR integer code and control flow. On ARM64 each line is rewritten, but one-for-one (or one-to-few), with no redesign.
- **SIMD x86 (NEON redesign)**: AVX2/FMA/F16C/SSE vector or scalar-float code. On ARM64 this needs a NEON redesign (256-bit to 2x128-bit, new reduction and dot-product idioms).
- **OS syscall (Darwin change)**: Linux syscall numbers, flags, struct offsets, `syscall` sites.
- **ABI/format**: entry point, stack frame idioms, ELF sections, RIP-relative addressing, custom register contracts.

## 1. Line counts per file

| File | total | blank/comment | data/directive | scalar x86 (mechanical) | SIMD x86 (NEON redesign) | OS syscall (Darwin change) | ABI/format |
|---|---:|---:|---:|---:|---:|---:|---:|
| shared/matmul.asm | 793 | 182 | 90 | 197 | 291 | 0 | 33 |
| shared/math.asm | 876 | 201 | 144 | 196 | 266 | 0 | 69 |
| shared/transformer.asm | 985 | 219 | 128 | 543 | 29 | 1 | 65 |
| shared/threads.asm | 439 | 94 | 83 | 187 | 0 | 47 | 28 |
| shared/syscalls.asm | 371 | 87 | 62 | 131 | 15 | 50 | 26 |
| shared/constants.inc | 157 | 29 | 106 | 0 | 0 | 22 | 0 |
| shared/tokenizer.asm | 236 | 61 | 29 | 146 | 0 | 0 | 0 |
| 01-qwen3-inference/main.asm | 1029 | 149 | 187 | 664 | 19 | 3 | 7 |
| 01-qwen3-inference/test_math.asm | 222 | 52 | 45 | 113 | 7 | 4 | 1 |
| **TOTAL** | **5108** | **1074** | **874** | **2177** | **627** | **127** | **229** |

Each row sums to its total (checked by script).

## 2. Share that must change

- Lines that must change (scalar + SIMD + OS + ABI): 2177 + 627 + 127 + 229 = **3160 of 5108 = 61.86 %**.
- SIMD alone (the NEON redesign): **627 of 5108 = 12.27 %**.
- Lines that carry over unchanged (blank/comment + data/directive): 1074 + 874 = **1948 lines (38.14 %)**. The data lines keep their meaning; on a GNU-as/clang port their spelling changes (`db` to `.byte`, etc.).

## 3. Two targets

### (A) Intel Mac, x86_64 macOS

Keep all scalar and SIMD code (AVX2/FMA/F16C run on Haswell-and-later Intel Macs). Change only:

- **OS syscall lines: 127.** Darwin syscall numbers (0x2000000 class prefix), BSD flag values, positive errno + carry flag, `st_size` at offset 96, no `clone`/`futex`/`exit_group`/`clock_gettime` syscall (pthreads + `__ulock_*`, `mach_absolute_time`/`clock_gettime_nsec_np`). In practice: link libSystem.
- **ABI/format lines: 229.** Mach-O sections (`__TEXT,__const`, `__DATA,__bss`), leading underscore on symbols, `_main` instead of `_start`, `default rel` stays valid (Mach-O x86_64 is RIP-relative already). NASM `-f macho64` works.

**Target A touches 127 + 229 = 356 lines (6.97 % of 5108).** The threads.asm rewrite (clone to pthread) is the largest single item inside those 356.

### (B) Apple-chip ARM64 macOS

Full rewrite of the instruction lines:

- scalar x86 to AArch64: **2177** lines (mechanical, one-to-few).
- SIMD x86 to NEON: **627** lines (redesign: SDOT/UDOT, or SMMLA with i8mm on M2+, for the INT8 dot products; FCVTL / `ldr h` + `fcvt` for FP16 to FP32 scales; `fcvtns` for round-to-nearest-even; `faddp`/`faddv` for reductions; `sqxtn`/`sqxtn2` for packing).
- Darwin syscalls: **127** lines (libSystem calls, or raw `svc #0x80` with the number in `x16` and errors via the carry flag; raw syscalls are not a supported ABI on Darwin).
- ABI/Mach-O: **229** lines (AAPCS64, `adrp`+`add` with `@PAGE`/`@PAGEOFF`, 16-byte SP alignment at all times, `stp`/`ldp` frames of fp/lr and x19-x28, only the low 64 bits of v8-v15 callee-saved, no red-zone assumptions, x18 reserved by Darwin).

**Target B touches 2177 + 627 + 127 + 229 = 3160 lines (61.86 % of 5108).** Also: the assembler changes from NASM to clang/`as`, so the 874 data/directive lines change spelling.

## 4. Hard spots, grouped by kind

### 4.1 INT8 dot product and quantization (NEON redesign)

- shared/matmul.asm:212 - `INT8_1ROW_4BLK` macro (212-255): `vpabsb`/`vpsignb`/`vpmaddubsw`/`vpmaddwd` INT8xINT8 dot product (219-228, 239-248) must be rebuilt around NEON SDOT (FEAT_DotProd, all Apple M) or SMMLA (i8mm, M2+). The sign trick and the ymm15 int16 ones vector (280) go away. 4 x 256-bit accumulators become 8 q registers.
- shared/matmul.asm:331 - tail paths repeat the abs/sign/maddubs/maddwd pattern (330-335 FP32 scales, 402-407 FP16 scales); same SDOT redesign.
- shared/matmul.asm:182 - `vcvtps2dq` (182-185) uses MXCSR round-to-nearest-even. NEON `fcvtzs` truncates: use `fcvtns` to stay bit-exact.
- shared/matmul.asm:187 - `vpackssdw`/`vpacksswb` + `vpermd q8_pack_perm` (187-190) undo the AVX2 in-lane pack interleave. NEON `sqxtn`/`sqxtn2` is linear: drop the permute and the `q8_pack_perm` table (777).
- shared/matmul.asm:97 - `vpmovsxbd` int8 to int32 (97-100, legacy 530-660) becomes `sxtl`/`sxtl2` two-stage widening (8 lanes = 2 q registers).
- 01-qwen3-inference/main.asm:589 - `transformer_forward` (589, 655, 685, 697, 702) reaches the external AVX2/FMA Q8_0 kernels; they need the NEON SDOT/i8mm + FCVTL redesign.
- 01-qwen3-inference/test_math.asm:131 - `quantize_x_q8_0` under `%if FAST_Q8` (128-132) and `matmul_q8_0_range` (141, 151) are the same external INT8 kernels.

### 4.2 FP16 scales

- shared/matmul.asm:89 - `vcvtph2ps` (89, 388, 411, 566, 570, 613, 617, 676). Scalar sites load through `movzx`+`vmovd`; 387 loads 4 halves with `vmovq`. ARM64: `ldr h` + `fcvt`, or `ldr d` + `fcvtl` for 4 lanes.
- 01-qwen3-inference/test_math.asm:143 - `matmul_set_fp16(1)` (143-144), fp16-scale rows through 151. FCVTL or native fp16 replaces F16C.

### 4.3 Lane layout, broadcasts, horizontal reductions

- shared/matmul.asm:231 - `vpermilps` 0x00/0x55/0xAA/0xFF (231, 232, 251, 252) broadcasts per-block scales from ymm12, built by `vinsertf128` lane duplication (318, 390). Redesign as `dup v.4s, v.s[i]` or FMLA by element.
- shared/matmul.asm:349 - `vhaddps` reductions (349-352, 423-426, 629-633, 687-690, 741-742) have AVX 128-bit-lane semantics; the legacy 4-row reduction (629-633, stored at 636) packs 4 row sums into one xmm. Use `faddp`/`faddv`.
- shared/math.asm:405 - `vhaddps` (405-406, 476-477) and `vextractf128` (403, 474) become `faddp`/`faddv`.

### 4.4 Math kernels (exp, compares, masks, rounding)

- shared/math.asm:45 - custom convention: `fast_expf_avx2` clobbers only ymm0-ymm5; `softmax_avx2` (455-466) and `silu_mul_avx2` (536-548) keep ymm6-ymm10 live across the call. AAPCS64 keeps only the low 64 bits of v8-v15, so keep a private register contract or inline exp. Each 256-bit value becomes 2 q registers.
- shared/math.asm:93 - `fast_expf_scalar` broadcasts into ymm0 and calls the 8-wide kernel (93-95), used by the softmax tail (485). NEON: 4-lane call or separate scalar path.
- shared/math.asm:59 - `vcvtps2dq` (59) and `vcvtsd2si` (106, 225) rely on MXCSR round-to-nearest: use `fcvtns`, not `fcvtzs`. `vroundps`/`vroundsd` imm 0 (58, 105, 224) map to `frintn`.
- shared/math.asm:51 - `vcmpps` predicates 13 (_CMP_GE_OS, 51) and 14 (_CMP_GT_OS, 611) feed `vandps` (86) and `vblendvps` (612-613). Map to `fcmge`/`fcmgt` + `and`/`bsl`.
- shared/math.asm:549 - `vblendvps` keyed on the sign bit (549): build the mask with `cmlt #0` or `sshr #31`, then `bsl`/`bit`.
- shared/math.asm:82 - 2^k reconstruction by integer add+shift into the exponent (82-85 f32; 245-247 f64 via GPR+`vmovq`). Portable as `shl v.4s`/`fmov`, mixing integer and float domains on one register.
- shared/math.asm:599 - `argmax_f32` spills best vals/idxs to a 64-byte stack buffer (599-643) and reduces with scalar `ucomiss` and ja/jb/unordered logic (629-634). Use `fmaxv` + index masks, or keep the spill with 16-byte SP alignment. NaN branch semantics differ from AArch64 `b.gt`/`b.mi`.
- shared/math.asm:190 - `vucomiss`/`vucomisd` + jb/ja/jbe/jae (190-191, 629-631, 654-655, 736-737, 760-761, 775-776, 779-780, 795-796; plus matmul 171-172) depend on the x86 unordered = CF/ZF/PF mapping. Check each against AArch64 `fcmp` NZCV conditions (lo/hi/ls/hs vs mi/gt/le/ge).
- shared/math.asm:118 - AArch64 has no load-op form: every SIMD op with a memory operand becomes `ldr` + op. `[rel const]` operands (adrp+ldr+op): 104, 118-122, 127-131, 141, 152, 156-157, 190, 192, 204-209, 214, 223, 234-243, 268, 729, 736, 751; keep constants in registers across the Horner loops. 426-427, 451, 577-580, 747 (and matmul 665-668, 729-732, 761-764) are register-based operands: plain `ldr`, no adrp.
- shared/math.asm:725 - 64-bit immediate xorshift64* multiplier (725-726) and `log_f64` bit masks (183-186) need movz/movk sequences (up to 4 instructions). `vmovq` GPR<->XMM (176, 187, 247) becomes `fmov d, x`.
- shared/syscalls.asm:230 - `parse_f32`/`write_f64_2dp` VEX scalar double ops: `vxorps` 230, `vmovsd` 231/251, `vmulsd`, `vcvtsi2sd` 243/257, `vxorpd` 266, `vcvtsd2ss` 268, `vcvttsd2si` 334. Map to `fmov`, `scvtf`, `fcvt`, `fcvtzs`, `fneg` (15 SIMD lines).
- 01-qwen3-inference/main.asm:737 - scalar AVX double math (737-748, 772-774, 785-787; 15 lines) plus `vmovss` 186, 200 and 885-887, 896 (19 SIMD lines): `scvtf`/`fdiv`/`fmul` on d registers, constants via adrp+ldr.
- 01-qwen3-inference/main.asm:885 - `pick_next_token`: loads `opt_temp` 885, `vucomiss` 887, `ja` 888; tail-calls `argmax_f32` (891) and `sample_top_p` (898), top_p in xmm1 (896). AArch64: s0/s1, `fcmp`, `b.gt`.
- 01-qwen3-inference/test_math.asm:83 - `fast_expf_avx2` takes/returns 8 floats in ymm0 (`vmovups` 83, 86), 32-byte stride (87); `fast_sincosf` returns xmm0 and xmm1 (98-102). The NEON contract must be redesigned.

### 4.5 Memory copies, zeroing, alignment, cache-line tuning

- shared/transformer.asm:605 - KV-cache copy (605-608, legacy 647-650) with 32-byte ymm `vmovups`. Use `ldp`/`stp` q-pairs; assumes head_bytes/kv_bytes multiple of 32.
- shared/transformer.asm:718 - zeroes `att_head` with `vxorps ymm` + 32B `vmovups` loop (718/723; 935/940). Use `movi v.16b` + `stp q`, or `dc zva`.
- shared/transformer.asm:59 - `ALIGN64` (59-62) and `ALLOC_BUF` assume 64-byte lines; Apple M uses 128-byte lines (tuning).
- shared/matmul.asm:213 - `Q8_PREFETCH` = `prefetcht0` (41, 213-214) maps to `prfm pldl1keep`; re-tune the distance for Apple.
- shared/matmul.asm:193 - aligned `vmovdqa` to `q8_xq` (193, 217-218, 237-238, 330, 402) depends on 32/64-byte BSS alignment (786-792 `alignb 64`); Mach-O needs `.zerofill`/`.p2align`. `align 16` loop alignment (300, 314, 371, 385) to re-evaluate.
- shared/threads.asm:72 - completion slots use a 64B stride (`shl 6` at 72, 232, 355; `resb MAX_THREADS*64` 439; `alignb 64` 423, 433, 437; `resb 60` pad 435). Use 128 on Apple.
- shared/constants.inc:98 - `MAX_THREADS 64` with 64B slots; a 128B stride doubles `tp_done_arr` to 8192 bytes.
- 01-qwen3-inference/test_math.asm:203 - `alignb 64` (203, 215); the input block (205-213) must stay contiguous for the single read of `IN_TOTAL_BYTES` = 3424.

### 4.6 Threads, atomics, memory ordering

- shared/threads.asm:95 - raw `SYS_clone` with `CLONE_THREAD_FLAGS` and a hand-mmapped stack (87-104; syscall 99-100). Darwin has no clone: `bsdthread_create` or `pthread_create` via libSystem.
- shared/threads.asm:103 - child returns from the syscall, `jz .worker_entry`, pops its tid off the new stack (92-93, 120-122). The worker must become a start routine taking tid as an argument.
- shared/threads.asm:146 - `FUTEX_WAIT_PRIVATE` on `tp_gen` (140-147): `__ulock_wait`, `os_sync_wait_on_address` (14.4+) or a condvar.
- shared/threads.asm:256 - `FUTEX_WAKE_PRIVATE` wake-all (250-257; 304-311; 406-413): `__ulock_wake` with `ULF_WAKE_ALL` or `os_sync_wake_by_address_all`.
- shared/threads.asm:233 - completion signal is a plain store relying on x86 TSO: on arm64 use `stlr`, and `ldar` for the loads at 128, 136, 357.
- shared/threads.asm:135 - Dekker spin-then-sleep (`lock inc tp_waiters` then reload `tp_gen`, 135-136; producer `xadd` 299 then load `tp_waiters` 302). Needs seq_cst on both sides (`ldaddal` + `dmb ish`), else wakeups are lost.
- shared/threads.asm:366 - `lfence` as acquire barrier: `dmb ishld` or `ldar`.
- shared/threads.asm:131 - `pause` (131, 359): `yield`, or `wfe`/`sev`.
- shared/threads.asm:238 - `SYS_exit` then privileged `hlt` (237-240): `bsdthread_terminate`/`pthread_exit`, `brk`/`udf` instead of `hlt`.
- shared/threads.asm:299 - `lock xadd` (299, 401), `lock inc` (249), `lock dec` (150): `ldaddal` (LSE) or `ldaxr`/`stlxr` loop.
- shared/constants.inc:32 - `CLONE_THREAD_FLAGS 0x00010F00` has no Darwin counterpart.
- shared/constants.inc:33 - `FUTEX_WAIT_PRIVATE`, `FUTEX_WAKE_PRIVATE`, `FUTEX_WAKE_ALL` (33-35) become `__ulock` op codes or `os_sync` calls.
- 01-qwen3-inference/main.asm:281 - `tp_init` (281) and `tp_shutdown` (498) drive the clone+futex pool; Darwin needs pthreads with `__ulock`/`os_unfair_lock`/dispatch.

### 4.7 Syscalls, OS constants, struct layout

- shared/syscalls.asm:41 - every wrapper uses the Linux syscall ABI (eax, rdi/rsi/rdx/r10/r8/r9, `syscall`). Darwin arm64: x16, x0-x5, `svc #0x80`, unsupported as a stable ABI; link libSystem.
- shared/syscalls.asm:130 - `cmp rax,-4` for EINTR then test/jle (130-133) assumes negative-errno returns. Darwin returns positive errno with carry set (`b.cs`). Callers in transformer.asm (`js` 89, 97, 111, 294) and threads.asm (90, 104) assume negative errors unless the wrapper normalizes.
- shared/syscalls.asm:157 - `clock_gettime(CLOCK_MONOTONIC)` (155-158): use `cntvct_el0`/`cntfrq_el0` or `clock_gettime_nsec_np`.
- shared/syscalls.asm:96 - `MAP_PRIV_ANON 0x22` is Linux; Darwin `MAP_PRIVATE|MAP_ANON` = 0x1002, mmap = 197.
- shared/syscalls.asm:37 - `openat`, `AT_FDCWD -100`, flags 0x241 (37-54). Darwin: -2, 0x601, openat 463.
- shared/syscalls.asm:69 - fstat: Darwin `fstat64` = 339, `st_size` at 96; struct size 144 is the same.
- shared/syscalls.asm:169 - no `exit_group` on Darwin (use exit, 1); `hlt` at 171 is privileged: `brk #0`.
- shared/syscalls.asm:307 - `div r9`/`div rcx` (307, 341, 351) use implicit rdx:rax: `udiv` + `msub`.
- shared/constants.inc:7 - Linux x86-64 syscall numbers (7-18) are invalid on Darwin; clone, futex, clock_gettime, exit_group have no direct equivalent.
- shared/constants.inc:21 - Linux-only values: `AT_FDCWD -100` (21), `O_WRONLY_CREAT_TR 0x241` (23), `MAP_PRIV_ANON 0x22` (28), `CLOCK_MONOTONIC 1` (29). Darwin: -2, 0x601, 0x1002, 6. `O_RDONLY`, `MODE_0644`, `PROT_READ`, `PROT_RW`, `MAP_PRIVATE` (22, 24-27) are identical on Darwin.
- shared/constants.inc:38 - `STAT_SIZE 144` is correct for Darwin arm64; only `STAT_ST_SIZE 48` (39) becomes 96.
- shared/transformer.asm:98 - reads `st_size` at Linux offset 48; Darwin arm64 offset 96. The only OS-layout line in the file.
- shared/transformer.asm:664 - `div dword [rsp+116]` (664, non-FAST_Q8), `div qword [mem]` (415), `div dword [rsp+20]` (882): `ldr` + `udiv`.
- shared/tokenizer.asm:234 - tail call `jmp sys_write_all` to the Linux write wrapper: libSystem `write()`, or x16=4 + `svc #0x80` with carry-flag errno.
- 01-qwen3-inference/main.asm:848 - `mov eax,SYS_read`, `syscall`, `cmp rax,-4`, `je` (848-851): libSystem `read()`.
- 01-qwen3-inference/main.asm:275 - `model_init` mmaps the `.asmbin`; Darwin mmap flags differ (no `MAP_POPULATE`, no `MAP_HUGETLB`).
- 01-qwen3-inference/main.asm:574 - `sys_clock_ns` (574, 595, 622, 665): `clock_gettime_nsec_np`, `mach_absolute_time`, or `cntvct_el0` scaled by `cntfrq_el0`.
- 01-qwen3-inference/main.asm:602 - `sys_openat_wr` for `--dump-logits`: O_* values and `AT_FDCWD` differ; Darwin `O_CREAT` is 0x200.
- 01-qwen3-inference/test_math.asm:56 - `read_all` (55-58): `SYS_read`, `syscall`, `cmp rax,-4`, `je`; plus `sys_exit_group` at 195 (use exit/_exit).

### 4.8 ABI, entry point, stack frames, Mach-O format

- 01-qwen3-inference/main.asm:41 - `_start` reads argc from `[rsp]` (43), argv from rsp+8 (44), `and rsp,-16` (45). macOS needs `_main(x0=argc, x1=argv)` via libSystem.
- 01-qwen3-inference/main.asm:535 - `sub rsp,8` (535, popped 823) and `sub rsp,16` (840, popped 873). The slot at 535 is the local `last_tok_unfed` (stored 625, 663; read 678): the AArch64 frame must keep a real local slot.
- 01-qwen3-inference/main.asm:967 - `msg_nl` and `msg_comma` have no NUL terminator; used only with explicit edx=1 (670-671, 812-813, 916-917, 927-928).
- 01-qwen3-inference/test_math.asm:69 - `_start` (69) + `and rsp,-16` (70).
- shared/transformer.asm:76 - 6 pushes + `sub rsp, STAT_SIZE+8` (epilogue 338). Struct stat size is 144 on Darwin arm64 too; rebuild the frame with `stp`/`ldp` of x19-x28, SP always 16B-aligned.
- shared/transformer.asm:688 - `push rcx/r11` around calls for 16B alignment (688-695, 738-745, 906-913, 921-928, 952-959). No push on AArch64: callee-saved x19+ or fixed frame slots.
- shared/transformer.asm:924 - `[rsp+24]` after `push r11; sub rsp,8` means the original `[rsp+8]` (pos); redo offsets against a fixed sp/fp frame.
- shared/transformer.asm:622 - packs `gqa_ratio` (u32 << 32) and `att_scale` float bits into rdx (622-625; unpacked 862-864). The float bits load via integer `mov eax` (624): plain `ldr w`, no `fmov`.
- shared/transformer.asm:32 - compute kernels are external `*_avx2` routines (32-41, plus `dequant_row_q8_0`); `matmul_q8_0_range` is reached via `tp_matmul_q8_0` (threads.asm 28).
- shared/transformer.asm:13 - `default rel` + `[rel g_ctx]` (78, 353, 403, 867), `[rel t_one]` (409): adrp+add `@PAGE`/`@PAGEOFF`. `.rodata` (979) and `.bss` (983) map to `__TEXT,__const`, `__DATA,__bss`.
- shared/matmul.asm:457 - legacy FAST_Q8=0 path keeps a 48-byte frame of spilled locals (`[rsp+0..40]`, 457-708). On AArch64 these fit in callee-saved x19-x28 (AAPCS64, `stp`/`ldp` fp/lr).
- shared/matmul.asm:65 - `[rel sym]` to .bss/.rodata (65, 77, 130-138, 280-287): adrp+add `@PAGE`/`@PAGEOFF`; exported symbols need a leading underscore.
- shared/matmul.asm:775 - `section .rodata` / `.bss` (775, 785) are ELF names: `__TEXT,__const`, `__DATA,__bss`/`.zerofill`.
- shared/math.asm:809 - `.rodata` with align 32/16 (809-810, 832); `i_iota8` loaded by aligned `vmovdqa` (601); `d_sign_mask` (844) is a 16-byte memory operand for `vxorpd` (141, 152, 156, 157, 268). Mach-O: `__TEXT,__const` + `.p2align` + adrp `@PAGE`.
- shared/syscalls.asm:365 - `.rodata` (365-371) + `[rel d_*]` loads (231, 251, 260, 266, 332, 333): `__TEXT,__const` and adrp+ldr `@PAGEOFF`.
- shared/tokenizer.asm:9 - `default rel` + `[rel g_ctx]` (42, 222) to an extern symbol: adrp+add (or GOT for an extern), underscore prefix.
- shared/tokenizer.asm:71 - `mov rsi, FIB_MULT_64` 64-bit immediate: movz/movk or literal load. `imul` (84) + `shr rdx, HT_SHIFT` (85, >>45) map to `mul` + `lsr`. Probe loop (87-97) uses 16-byte entries (`shl rdi,4` at 89); keep the on-disk layout.
- shared/tokenizer.asm:178 - prompt length bound is indirect: `tok_encode_bpe` caps at `max_toks` (35-37), `tok_build_chat_prompt` passes `max_toks-16` (186), total = max-4. Keep the 16-token reservation. No guard for `max_toks < 16`: `lea rcx,[r14-16]` wraps to a huge unsigned value (existing bug, carry it into the port as a fix).

## 5. How we compare against llama.cpp

Method (the same as the upstream README benchmark, plus a Metal bar):

1. **Same weights.** Qwen3-0.6B. llama.cpp uses the GGUF Q8_0 file. llm.asm uses the `.asmbin` converted from that same GGUF file, so both run identical Q8_0 weights.
2. **CPU-only throughput.** `llama-bench -m <qwen3-0.6b-q8_0.gguf> -ngl 0 -p 34 -n 64 -t <T>` at T = 1, 4, and all cores. 3 runs each, report the average. llm.asm runs the same prompt length (34 tokens) and generation length (64 tokens) at the same thread counts, 3-run average.
3. **Real-world bar on Apple chips.** A second llama.cpp run with Metal: `llama-bench ... -ngl 99 -p 34 -n 64`, 3-run average. This is the number a user on an Apple-chip Mac would actually get.
4. **Correctness.** Greedy decode (temperature 0) on one fixed prompt with both programs; both must print the same text.
5. **Report, per configuration:**
   - tok/s for prompt processing (pp34) and generation (tg64);
   - binary size (llm.asm executable vs `llama-cli`/`llama-bench` + linked libs);
   - peak RSS via `/usr/bin/time -l` ("maximum resident set size");
   - cold start time (first token latency after a fresh launch, file cache dropped where possible).

**Status:** throughput and peak RSS are measured (below). The greedy-decode correctness check and the cold start time are not run yet.

### 5.1 Results (2026-12-11)

Machine: Apple M4 Max, macOS 26.7.3. llama.cpp 1.1.1 (build 12977, commit 1579b0254, Homebrew bottle). Weights: Qwen3-0.6B Q8_0 (GGUF for llama.cpp, the `.asmbin` converted from it for llm.asm). 64 generated tokens, 3 runs each, average reported.

Generation (tok/s, higher is better):

| Threads | llama.cpp CPU (`-ngl 0`, tg64) | llm.asm arm64 (decode) |
|---|---|---|
| 1 | 109.83 | 91.46 |
| 4 | 254.07 | 289.10 |
| 10 | 261.78 | 236.38 |
| Metal (`-ngl 99`) | 320.88 | n/a (CPU only) |

Prompt processing (tok/s):

| Threads | llama.cpp CPU (pp34) | llm.asm arm64 (prefill, 29 tokens) |
|---|---|---|
| 1 | 261.54 | 82.15 |
| 4 | 955.26 | 313.92 |
| 10 | 1992.16 | 323.74 |
| Metal (`-ngl 99`) | 2568.91 | n/a (CPU only) |

Peak RSS at 4 threads (`/usr/bin/time -l`): llm.asm 668,303,360 bytes (637 MiB); `llama-bench` CPU-only 1,398,095,872 bytes (1333 MiB).

Raw llm.asm runs (prefill / decode tok/s):

| Threads | Run 1 | Run 2 | Run 3 |
|---|---|---|---|
| 1 | 29.96 / 92.11 | 111.02 / 91.93 | 105.47 / 90.34 |
| 4 | 339.87 / 317.03 | 294.34 / 274.06 | 307.56 / 276.21 |
| 10 | 239.08 / 252.45 | 350.37 / 168.93 | 381.77 / 287.77 |

Reading:

- Generation: llm.asm is ahead at 4 threads, behind at 1 thread, and behind at 10 threads, where its runs vary widely (168.93 to 287.77). Metal is faster than both CPU paths.
- Prompt processing: llama.cpp is about 3x faster at 1 and 4 threads and about 6x faster at 10 threads. Batched prefill is the largest gap in this port.
- Memory: llm.asm peaks at about half the RSS of `llama-bench`.

Caveats:

- The prompt lengths differ (29 tokens for llm.asm, 34 for `llama-bench`), so the prompt-processing rows are close but not identical work.
- The first 1-thread llm.asm run (29.96 tok/s prefill) includes a cold file cache and pulls that average down.
- The llama.cpp `±` spread at Metal pp34 was large (2568.91 ± 750.58).
- Binary size is not compared here: the Homebrew `llama-bench` is a small launcher over shared libraries, so its file size says nothing.
