// Scratch driver for arm64/shared/transformer.S: model_init / model_free only.
// Real syscalls.S (+ matmul.S, threads.S if they link); math.S kernels are
// stubbed here (they are not reached on the paths tested, except
// init_rope_freqs, whose arguments are recorded and checked).
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <math.h>

extern unsigned char g_ctx[384];
long model_init(const char *path, uint64_t max_seq_override);
void model_free(void);

#ifndef HAVE_MATH
static double *rf_out; static uint64_t rf_hd; static float rf_theta; static int rf_calls;
void init_rope_freqs(double *out, uint64_t hd, float theta) { rf_out = out; rf_hd = hd; rf_theta = theta; rf_calls++; }
#define STUB(n) void n(void) { fprintf(stderr, "stub " #n " called\n"); abort(); }
STUB(compute_rope_cs) STUB(rope_apply_neon) STUB(rmsnorm_neon) STUB(softmax_neon)
STUB(silu_mul_neon) STUB(vec_add_neon) STUB(fast_expf_neon) STUB(fast_expf_scalar)
#endif

static int fails;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)
#define U64(off) (*(uint64_t *)(g_ctx + (off)))
#define U32(off) (*(uint32_t *)(g_ctx + (off)))

static void wr(const char *p, const void *b, size_t n) {
    int fd = open(p, O_WRONLY | O_CREAT | O_TRUNC, 0644); write(fd, b, n); close(fd);
}

// Build a tiny synthetic .asmbin: header (128 B) + tokenizer section header.
static void make_bin(const char *p, uint32_t ver, uint32_t flags, uint32_t max_seq) {
    unsigned char buf[4096]; memset(buf, 0, sizeof buf);
    uint32_t *h = (uint32_t *)buf;
    h[0] = 0x4C4D5341; h[1] = ver;
    h[2] = 64;    // dim
    h[3] = 192;   // hidden
    h[4] = 3;     // n_layers
    h[5] = 4;     // n_heads
    h[6] = 2;     // n_kv_heads
    h[7] = 32;    // head_dim
    h[8] = 1000;  // vocab
    h[9] = max_seq;
    float eps = 1e-6f, theta = 1000000.0f;
    memcpy(&h[10], &eps, 4); memcpy(&h[11], &theta, 4);
    h[12] = 151645; h[13] = 151643; h[14] = 0x7FFFF; h[15] = flags;
    uint64_t *q = (uint64_t *)(buf + 64);
    q[0] = 256;             // off_tokenizer
    q[1] = 1024;            // off_embed
    q[2] = 2048;            // off_layers
    q[3] = 777;             // layer_stride
    q[4] = 3072;            // off_final_norm
    q[5] = sizeof buf;      // file size
    uint64_t *t = (uint64_t *)(buf + 256);
    t[0] = 32; t[1] = 40; t[2] = 48; t[3] = 56;
    wr(p, buf, sizeof buf);
}

static uint64_t al(uint64_t x) { return (x + 63) & ~(uint64_t)63; }

static void check_layout(uint64_t max_seq, uint32_t exp_fp16) {
    uint64_t base = U64(0);
    CHECK(U32(368) == exp_fp16, "fp16_scales %u want %u", U32(368), exp_fp16);
    CHECK(U32(372) == 3 + exp_fp16, "scale_shift %u", U32(372));
    CHECK(U64(88) == 64 && U64(96) == 192 && U64(104) == 3 && U64(112) == 4 && U64(120) == 2 && U64(128) == 32, "dims");
    CHECK(U64(136) == 128 && U64(144) == 64, "q_dim %llu kv_dim %llu", U64(136), U64(144));
    CHECK(U64(152) == 1000, "vocab");
    CHECK(U64(160) == max_seq, "max_seq %llu want %llu", U64(160), max_seq);
    CHECK(U64(168) == 777 && U64(176) == 0x7FFFF && U64(184) == 151645 && U64(192) == 151643, "stride/ht/eos");
    float eps, th; memcpy(&eps, g_ctx + 200, 4); memcpy(&th, g_ctx + 204, 4);
    CHECK(eps == 1e-6f && th == 1000000.0f, "eps/theta");
    CHECK(U64(8) == 4096, "mmap size %llu", U64(8));
    CHECK(U64(32) == base + 256 + 32 && U64(40) == base + 256 + 40 && U64(48) == base + 256 + 48 && U64(56) == base + 256 + 56, "tok ptrs");
    CHECK(U64(64) == base + 1024 && U64(72) == base + 2048 && U64(80) == base + 3072, "emb/layers/final");
    // expected arena offsets
    uint64_t o = 0, off[20];
    uint64_t sz[20] = { 64*4, 64*4, 128*4, 64*4, 64*4, 128*4, 4*max_seq*4, 192*4, 192*4, 1000*4, 1000*4,
                        192, 192>>3, 32*4, 16*4, 16*4, 8192*4, 8192*4, 3*max_seq*64*4, 3*max_seq*64*4 };
    // order in arena vs slot order in ctx (slots 208.. : X XB Q K V ATT_OUT ATT_SCR GATE UP LOGITS XQ XS INV COS SIN KC VC PROMPT GEN PROBS)
    int slot_of[20] = { 0,1,2,3,4,5,6,7,8,9, 19, 10,11, 12,13,14, 17,18, 15,16 };
    for (int i = 0; i < 20; i++) { o = al(o); off[slot_of[i]] = o; o += sz[i]; }
    o = al(o);
    uint64_t arena = U64(16);
    CHECK(U64(24) == o, "arena size %llu want %llu", U64(24), o);
    for (int s = 0; s < 20; s++)
        CHECK(U64(208 + 8*s) == arena + off[s], "slot %d: %llu want %llu", s, U64(208 + 8*s) - arena, off[s]);
    int nz = 0;
    for (uint64_t i = 0; i < o; i++) {
#ifdef HAVE_MATH
        if (i >= off[12] && i < off[12] + 16 * 8) continue;   // inv_freq written by init_rope_freqs
#endif
        nz |= ((unsigned char *)arena)[i];
    }
    CHECK(!nz, "arena not zeroed");
#ifdef HAVE_MATH
    { const double *f = (const double *)U64(304); double md = 0;
      for (int i = 0; i < 16; i++) { double e = pow(1000000.0, -(2.0 * i) / 32.0);
        double d = fabs(f[i] - e) / e; if (d > md) md = d; }
      CHECK(md < 1e-12, "inv_freq rel err %g", md); }
#endif
#ifndef HAVE_MATH
    CHECK(rf_calls == 1 && rf_out == (double *)U64(304) && rf_hd == 32 && rf_theta == 1000000.0f, "init_rope_freqs args");
    rf_calls = 0;
#endif
}

int main(void) {
    const char *d = "data";
    mkdir(d, 0755);
    char p[256];

    snprintf(p, sizeof p, "%s/does-not-exist.asmbin", d);
    long r = model_init(p, 0);
    CHECK(r == -1, "missing file: %ld", r);

    snprintf(p, sizeof p, "%s/empty.asmbin", d); wr(p, "", 0);
    r = model_init(p, 0);
    CHECK(r == -2, "empty file: %ld", r);

    snprintf(p, sizeof p, "%s/small.asmbin", d); wr(p, "not an asmbin!!!", 16);
    r = model_init(p, 0);
    CHECK(r == -3, "16-byte junk file: %ld", r);

    snprintf(p, sizeof p, "%s/badver.asmbin", d); make_bin(p, 3, 0, 40);
    r = model_init(p, 0);
    CHECK(r == -3, "bad version: %ld", r);

    snprintf(p, sizeof p, "%s/v2.asmbin", d); make_bin(p, 2, 0, 40);
    memset(g_ctx, 0, 384);
    r = model_init(p, 0);
    CHECK(r == 0, "v2: %ld", r);
    if (r == 0) { check_layout(40, 1); model_free(); }

    snprintf(p, sizeof p, "%s/v1f.asmbin", d); make_bin(p, 1, 4, 40);
    memset(g_ctx, 0, 384);
    r = model_init(p, 24);                     // override < header -> 24
    CHECK(r == 0, "v1+flag: %ld", r);
    if (r == 0) { check_layout(24, 1); model_free(); }

    snprintf(p, sizeof p, "%s/v1.asmbin", d); make_bin(p, 1, 0, 40);
    memset(g_ctx, 0, 384);
    r = model_init(p, 100);                    // override > header -> header 40
    CHECK(r == 0, "v1: %ld", r);
    if (r == 0) { check_layout(40, 0); model_free(); }

    printf("%s (%d failures)\n", fails ? "FAILED" : "ALL OK", fails);
    return fails != 0;
}
