#!/bin/bash
# Build 01-qwen3-inference as a native macOS x86_64 Mach-O (static, no libSystem).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=build-macos; mkdir -p "$OUT"
for f in shared/syscalls shared/math shared/matmul shared/threads shared/tokenizer shared/pretok shared/transformer 01-qwen3-inference/main; do
  nasm -f macho64 -DMACOS -DFAST_Q8=${FAST_Q8:-1} -Ishared/ "$f.asm" -o "$OUT/$(basename "$f").o"
done
ld -arch x86_64 -static -e _start -platform_version macos 11.0 11.0 -o "$OUT/asm-llm" \
  "$OUT"/{syscalls,math,matmul,threads,tokenizer,pretok,transformer,main}.o
ls -l "$OUT/asm-llm"
