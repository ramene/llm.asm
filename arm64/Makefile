# llm.asm -- Apple-chip macOS AArch64 (NEON) port. See arm64/CONVENTIONS.md.
# Run from the repo root:   make -f arm64/Makefile test-math
# (paths are resolved from this file's location, so any cwd works.)

ROOT    := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/..)
A64     := $(ROOT)/arm64
SHARED  := $(A64)/shared
P1_DIR  := $(A64)/01-qwen3-inference
BUILD   := $(ROOT)/build-arm64

CC      := clang
ARCH    := -arch arm64
# Only the FAST_Q8=1 (INT8 x INT8) matmul path is ported.
ASFLAGS := $(ARCH) -I $(SHARED) -DFAST_Q8=1
LDFLAGS := $(ARCH)
PYTHON  ?= python3

TARGET  := $(BUILD)/asm-llm
TEST    := $(BUILD)/test_math

TEST_OBJS := \
	$(BUILD)/syscalls.o \
	$(BUILD)/math.o \
	$(BUILD)/matmul.o \
	$(BUILD)/test_math.o

LLM_OBJS := \
	$(BUILD)/syscalls.o \
	$(BUILD)/math.o \
	$(BUILD)/matmul.o \
	$(BUILD)/threads.o \
	$(BUILD)/tokenizer.o \
	$(BUILD)/transformer.o \
	$(BUILD)/main.o

.PHONY: all test_math test-math asm-llm inference

all: test_math

test_math: $(TEST)
asm-llm inference: $(TARGET)

$(TEST): $(TEST_OBJS)
	$(CC) $(LDFLAGS) -o $@ $^

$(TARGET): $(LLM_OBJS)
	$(CC) $(LDFLAGS) -o $@ $^

$(BUILD)/%.o: $(SHARED)/%.S $(SHARED)/constants.h | $(BUILD)
	$(CC) $(ASFLAGS) -c $< -o $@

$(BUILD)/%.o: $(P1_DIR)/%.S $(SHARED)/constants.h | $(BUILD)
	$(CC) $(ASFLAGS) -c $< -o $@

$(BUILD):
	mkdir -p $@

# scripts/test_math.py takes the binary path as argv[1].
test-math: $(TEST)
	cd $(ROOT) && $(PYTHON) scripts/test_math.py $(TEST)
