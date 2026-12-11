// Scratch stubs for symbols whose .S ports do not exist yet (math, tokenizer,
// transformer). Fake model: vocab 16, EOS = 15/14, forward(tok) makes argmax = tok+1.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

uint8_t g_ctx[384] __attribute__((aligned(64)));
#define F(off) (*(uint64_t *)(g_ctx + (off)))

static float logits[16], probs[16];
static uint32_t prompt_buf[8192], gen_buf[8192];

int64_t model_init(const char *path, uint64_t ctx) {
    if (strcmp(path, "FAKE") != 0) return -2;
    F(152) = 16; F(160) = ctx; F(184) = 15; F(192) = 14;
    F(280) = (uint64_t)logits; F(360) = (uint64_t)probs;
    F(344) = (uint64_t)prompt_buf; F(352) = (uint64_t)gen_buf;
    fprintf(stderr, "[stub] model_init ctx=%llu\n", (unsigned long long)ctx);
    return 0;
}
void model_free(void) { fprintf(stderr, "[stub] model_free\n"); }
void transformer_forward(uint32_t tok, uint64_t pos, int compute) {
    fprintf(stderr, "[stub] fwd tok=%u pos=%llu logits=%d\n", tok, (unsigned long long)pos, compute);
    if (compute) { memset(logits, 0, sizeof logits); logits[(tok + 1) % 16] = 1.0f; }
}
uint64_t argmax_f32(const float *x, uint64_t n) {
    uint64_t b = 0; for (uint64_t i = 1; i < n; i++) if (x[i] > x[b]) b = i; return b;
}
uint64_t sample_top_p(float *l, float *p, uint64_t v, float temp, float topp, uint64_t *rng) {
    fprintf(stderr, "[stub] sample temp=%.3f topp=%.3f vocab=%llu rng=%llu probs_ok=%d\n",
            temp, topp, (unsigned long long)v, (unsigned long long)*rng, p == probs);
    *rng += 1;
    return argmax_f32(l, v);
}
uint64_t tok_build_chat_prompt(const char *s, uint32_t *out, uint64_t max, int raw, int think) {
    fprintf(stderr, "[stub] build '%s' max=%llu raw=%d think=%d\n", s, (unsigned long long)max, raw, think);
    uint64_t n = 0; for (; s[n] && n < 4; n++) out[n] = (uint32_t)(s[n] % 10);
    return n;
}
void tok_write_stdout(uint32_t id) { printf("<%u>", id); fflush(stdout); }
void gqa_attn_range(void) { abort(); }
