# llm.asm on Apple-chip macOS (AArch64 + NEON): status (2026-12-10)

Machine: Apple M4 Max (10 performance + 4 efficiency cores), macOS, system clang. Nothing installed.
Model: Qwen3-0.6B, `.asmbin` v2 (fp16 block scales) made by `scripts/export_weights.py` from the HF BF16 safetensors:
643,469,504 bytes (613.66 MiB), md5 f5f3f75a2f151dec058b4df0c985e8ea.

Build: `make -f arm64/Makefile asm-llm` -> `build-arm64/asm-llm`, 38,488 bytes, Mach-O arm64, links libSystem
(pthreads; file, mmap and write are raw `svc #0x80`).

## Ported (target B of PORT-ARM64.md)

| x86 file | arm64 file | checked by |
|---|---|---|
| shared/constants.inc | arm64/shared/constants.h | values against the SDK headers |
| shared/syscalls.asm | arm64/shared/syscalls.S | scratch-syscalls driver: all pass |
| shared/math.asm | arm64/shared/math.S | scratch-math (0 mismatches vs a C model of x86, 15 functions); scripts/test_math.py |
| shared/matmul.asm (FAST_Q8=1) | arm64/shared/matmul.S | scratch-matmul (0 ulp vs a C model of x86); scripts/test_math.py |
| shared/threads.asm | arm64/shared/threads.S | scratch-threads: 150k-round stress at N = 1..64, no hang or missed range |
| shared/tokenizer.asm | arm64/shared/tokenizer.S | scratch-tokenizer: 3000 texts vs a C BPE; real-model prompt ids = Python reference |
| shared/transformer.asm (FAST_Q8=1) | arm64/shared/transformer.S | scratch-transformer: model_init 7 cases; end-to-end decode |
| 01-qwen3-inference/main.asm | arm64/01-qwen3-inference/main.S | options and error paths; end-to-end decode |
| 01-qwen3-inference/test_math.asm | arm64/01-qwen3-inference/test_math.S | `make -f arm64/Makefile test-math`: ALL PASSED |

## Not ported

- The legacy FAST_Q8=0 path (FP32 activations) in matmul.asm and transformer.asm (`#error` if asked for).
- The BARE_METAL variant of model_init, and phases 02-05 of the repo (bare-metal OS, training, hypervisor, eBPF).
- llama.cpp comparison (PORT-ARM64.md section 5): not run yet.

## Results

`scripts/test_math.py` on the arm64 kernels: expf 1.39e-7 rel, sincosf 2.94e-8, rope 4.4e-14, rmsnorm 2.1e-7,
silu_mul 6.8e-8, matmul Q8_0 v1 9.5e-7 / v2 6.0e-7. ALL PASSED.

`scripts/verify_ref.py --compare-asm` (the repo's NumPy reference uses FP32 activations; this engine is FAST_Q8=1,
INT8 activations): prompt token ids identical; first-step logits cosine 0.99969, same top-5 ids; greedy text agrees on
the first 19 tokens and then takes another, equally fluent, wording (21/52 positions).

Output is bit-identical at 1, 4, 10 and 14 threads (same md5 of the generated text).

Greedy decode, 64 tokens, prompt "Write a detailed story about a lighthouse keeper who finds a message in a bottle."
(29 prompt tokens), 3 runs each:

| threads | decode tok/s (runs) | decode avg | prefill tok/s avg |
|---|---|---|---|
| 1 | 88.59, 88.11, 88.79 | 88.5 | 105.5 |
| 4 | 277.69, 263.14, 275.58 | 272.1 | 297.7 |
| 10 (the P cores) | 318.06, 218.45, 355.93 | 297.5 | 304.3 |
| 14 (all) | 142.92, 110.25, 151.13 | 134.8 | 161.1 |

All 14 is slower than 10: the pool splits rows evenly, so every step waits for the 4 efficiency cores. Not tuned yet
(prefetch distance, 128-byte buffer alignment, an uneven P/E split are open).
