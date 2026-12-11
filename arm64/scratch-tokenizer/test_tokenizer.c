// Driver for arm64/shared/tokenizer.S on a synthetic merge table.
// Build: clang -O2 -arch arm64 -I ../shared test_tokenizer.c ../shared/tokenizer.S -o test_tokenizer
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

uint64_t tok_encode_bpe(const uint8_t *text, uint64_t len, uint32_t *out, uint64_t max);
uint64_t tok_build_chat_prompt(const char *p, uint32_t *out, uint64_t max, int raw, int think);
void tok_write_stdout(uint32_t id);

#define HT_SLOTS (1u << 19)
typedef struct { uint64_t key; uint32_t merged, rank; } Entry;   // 16 bytes, on-disk layout
_Static_assert(sizeof(Entry) == 16, "entry");

_Alignas(16) uint8_t g_ctx[384];                 // defined by transformer.S in the real build
static Entry *ht; static uint32_t b2t[256];
static uint32_t offs[8]; static char tbytes[64];

uint64_t str_len(const char *s) { return strlen(s); }
static int w_fd = -1; static const void *w_buf; static uint64_t w_len; static int w_calls;
long sys_write_all(int fd, const void *buf, uint64_t len) { w_fd = fd; w_buf = buf; w_len = len; w_calls++; return (long)len; }

static uint64_t slot_of(uint64_t key) { return (key * 0x9E3779B97F4A7C15ull) >> 45; }
static int n_forced_probe;
static void ht_insert(uint32_t a, uint32_t b, uint32_t merged, uint32_t rank, int force_probe) {
    uint64_t key = ((uint64_t)a << 32) | b, s = slot_of(key);
    if (force_probe && ht[s].rank == 0xFFFFFFFFu) {   // decoy at the home slot -> lookup must probe
        ht[s].key = 0xDEAD000000000000ull | s; ht[s].merged = 0; ht[s].rank = 0x7FFFFFFF; n_forced_probe++;
    }
    while (ht[s].rank != 0xFFFFFFFFu) { if (ht[s].key == key) return; s = (s + 1) & (HT_SLOTS - 1); }
    ht[s].key = key; ht[s].merged = merged; ht[s].rank = rank;
}
static int ht_find(uint64_t key, uint32_t *merged, uint32_t *rank) {
    uint64_t s = slot_of(key);
    while (ht[s].rank != 0xFFFFFFFFu) {
        if (ht[s].key == key) { *merged = ht[s].merged; *rank = ht[s].rank; return 1; }
        s = (s + 1) & (HT_SLOTS - 1);
    }
    return 0;
}
static uint64_t ref_encode(const uint8_t *t, uint64_t len, uint32_t *out, uint64_t max) {
    if (len > max) len = max;
    uint64_t n = len;
    for (uint64_t i = 0; i < n; i++) out[i] = b2t[t[i]];
    while (n >= 2) {
        uint32_t best = 0xFFFFFFFFu, bm = 0; int64_t bi = -1;
        for (uint64_t i = 0; i + 1 < n; i++) {
            uint32_t m, r;
            if (ht_find(((uint64_t)out[i] << 32) | out[i + 1], &m, &r) && r < best) { best = r; bi = (int64_t)i; bm = m; }
        }
        if (bi < 0) break;
        out[bi] = bm;
        memmove(&out[bi + 1], &out[bi + 2], (n - bi - 2) * 4);
        n--;
    }
    return n;
}

int main(void) {
    int fails = 0;
    ht = malloc(sizeof(Entry) * HT_SLOTS);
    for (uint32_t i = 0; i < HT_SLOTS; i++) { ht[i].key = 0; ht[i].merged = 0; ht[i].rank = 0xFFFFFFFFu; }
    for (int b = 0; b < 256; b++) b2t[b] = 1000 + b;
    // Merges over a small alphabet: random pairs of existing tokens -> new ids.
    srand(7);
    uint32_t toks[600]; int nt = 0;
    for (int c = 'a'; c <= 'h'; c++) toks[nt++] = 1000 + c;
    for (uint32_t r = 0; r < 400; r++) {
        uint32_t a = toks[rand() % nt], b = toks[rand() % nt], m = 5000 + r;
        ht_insert(a, b, m, r, rand() & 1);
        toks[nt++] = m;
    }
    uint64_t *c = (uint64_t *)g_ctx;
    c[32 / 8] = (uint64_t)b2t; c[56 / 8] = (uint64_t)ht; c[176 / 8] = HT_SLOTS - 1;
    printf("table: 400 merges, %d forced probes\n", n_forced_probe);

    // 1. encode vs reference on random texts, random caps
    uint32_t o1[4096], o2[4096]; uint8_t text[2048];
    long total_tokens = 0;
    for (int it = 0; it < 3000; it++) {
        uint64_t len = rand() % 600;
        for (uint64_t i = 0; i < len; i++) text[i] = (rand() % 13 == 0) ? (uint8_t)(rand() & 255) : (uint8_t)('a' + rand() % 8);
        uint64_t max = (rand() % 4 == 0) ? (uint64_t)(rand() % 700) : 4096;
        memset(o1, 0xAB, sizeof o1); memset(o2, 0xAB, sizeof o2);
        uint64_t n1 = tok_encode_bpe(text, len, o1, max), n2 = ref_encode(text, len, o2, max);
        total_tokens += n1;
        if (n1 != n2 || memcmp(o1, o2, n1 * 4)) { if (fails < 5) printf("encode mismatch it=%d len=%llu n1=%llu n2=%llu\n", it, (unsigned long long)len, (unsigned long long)n1, (unsigned long long)n2); fails++; }
    }
    printf("encode: 3000 random texts, %ld tokens out\n", total_tokens);
    if (tok_encode_bpe(text, 0, o1, 10) != 0 || tok_encode_bpe(text, 5, o1, 0) != 0) { puts("zero-len/zero-max wrong"); fails++; }

    // 2. chat prompt layout
    const char *p = "abcabcdefgh";
    uint32_t ref[64]; uint64_t nr = ref_encode((const uint8_t *)p, strlen(p), ref, 100 - 16);
    for (int think = 0; think <= 1; think++) {
        memset(o1, 0, sizeof o1);
        uint64_t n = tok_build_chat_prompt(p, o1, 100, 0, think);
        uint32_t want[64]; int k = 0;
        want[k++] = 151644; want[k++] = 872; want[k++] = 198;
        for (uint64_t i = 0; i < nr; i++) want[k++] = ref[i];
        want[k++] = 151645; want[k++] = 198; want[k++] = 151644; want[k++] = 77091; want[k++] = 198;
        if (!think) { want[k++] = 151667; want[k++] = 271; want[k++] = 151668; want[k++] = 271; }
        if (n != (uint64_t)k || memcmp(o1, want, k * 4)) { printf("chat think=%d mismatch n=%llu want=%d\n", think, (unsigned long long)n, k); fails++; }
    }
    // high bits of the int args must be ignored (AAPCS64): raw=0 with junk upper half
    {
        uint64_t (*f)(const char *, uint32_t *, uint64_t, uint64_t, uint64_t) = (void *)tok_build_chat_prompt;
        uint64_t n = f(p, o1, 100, 0xFFFFFFFF00000000ull, 0x1234567800000000ull);   // raw=0, think=0
        if (n != nr + 12 || o1[0] != 151644) { printf("int-arg upper bits not ignored n=%llu\n", (unsigned long long)n); fails++; }
    }
    // raw mode
    { uint64_t n = tok_build_chat_prompt(p, o1, 100, 1, 0);
      if (n != ref_encode((const uint8_t *)p, strlen(p), o2, 100) || memcmp(o1, o2, n * 4)) { puts("raw mismatch"); fails++; } }
    // guard: max_toks < 16 in chat mode -> 0, nothing written
    for (uint64_t m = 0; m < 16; m++) {
        memset(o1, 0x5A, 64 * 4);
        uint64_t n = tok_build_chat_prompt(p, o1, m, 0, 0);
        if (n != 0 || o1[0] != 0x5A5A5A5Au) { printf("guard fail max=%llu n=%llu\n", (unsigned long long)m, (unsigned long long)n); fails++; }
    }
    { uint64_t n = tok_build_chat_prompt(p, o1, 16, 0, 0); if (n != 12) { printf("max=16 n=%llu\n", (unsigned long long)n); fails++; } }

    // 3. tok_write_stdout
    strcpy(tbytes, "hello world");
    offs[0] = 0; offs[1] = 5; offs[2] = 5; offs[3] = 11;      // tok0 "hello", tok1 "", tok2 " world"
    c[40 / 8] = (uint64_t)offs; c[48 / 8] = (uint64_t)tbytes; c[152 / 8] = 3;
    w_calls = 0; tok_write_stdout(0);
    if (w_calls != 1 || w_fd != 1 || w_buf != tbytes || w_len != 5) { puts("write tok0 wrong"); fails++; }
    w_calls = 0; tok_write_stdout(1); if (w_calls) { puts("empty token wrote"); fails++; }
    w_calls = 0; tok_write_stdout(2);
    if (w_calls != 1 || w_buf != tbytes + 5 || w_len != 6) { puts("write tok2 wrong"); fails++; }
    w_calls = 0; tok_write_stdout(3); if (w_calls) { puts("out-of-vocab wrote"); fails++; }
    { void (*f)(uint64_t) = (void *)tok_write_stdout; w_calls = 0; f(0xFFFFFFFF00000002ull);   // junk high half -> id 2
      if (w_calls != 1 || w_len != 6) { puts("uint32 arg high bits not cleared"); fails++; } }

    printf(fails ? "FAIL (%d)\n" : "PASS\n", fails);
    return fails != 0;
}
