// test_matmul.c — C driver for arm64/shared/matmul.S (FAST_Q8=1 path).
// Build: clang -arch arm64 -O1 -ffp-contract=off -DMATMUL_TEST_EXPORTS \
//          test_matmul.c ../shared/matmul.S -o test_matmul
// The C reference reproduces the x86 AVX2 kernel's arithmetic order exactly, so
// the expected result is bit-exact (0 ulp).
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void matmul_set_fp16(uint64_t is_fp16);
void quantize_x_q8_0(const float *x, uint64_t K);
void dequant_row_q8_0(const void *row, float *out, uint64_t K);
void matmul_q8_0_range(const void *W, const float *x, float *out, uint64_t K, uint64_t r0, uint64_t r1);
float dot_f32_neon(const float *a, const float *b, uint64_t n);
void saxpy_f32_neon(float *dst, const float *src, uint64_t n, float alpha);
extern int8_t q8_xq[];
extern float q8_xs[];

static uint64_t rng = 0x9E3779B97F4A7C15ull;
static uint64_t rnd(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }
static float frand(void) { return (float)((rnd() >> 11) * (1.0 / 9007199254740992.0)) * 2.0f - 1.0f; }

static uint32_t fbits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
// ulp distance between two finite floats
static int64_t ulpdiff(float a, float b) {
    int32_t ia = (int32_t)fbits(a), ib = (int32_t)fbits(b);
    if (ia < 0) ia = INT32_MIN - ia;
    if (ib < 0) ib = INT32_MIN - ib;
    int64_t d = (int64_t)ia - ib;
    return d < 0 ? -d : d;
}

// ---- reference quantizer (x86 quantize_x_q8_0) ----
static const float INV127 = 0.007874015748031496f;
static void ref_quant(const float *x, int K, int8_t *q, float *s) {
    for (int b = 0; b < K / 32; b++) {
        float m = 0.0f;
        for (int i = 0; i < 32; i++) { float a = fabsf(x[32 * b + i]); if (a > m) m = a; }
        s[b] = m * INV127;
        float inv = (m > 0.0f) ? 127.0f / m : 0.0f;
        for (int i = 0; i < 32; i++) {
            float v = x[32 * b + i] * inv;
            long r = lrintf(v);                       // RNE (default rounding mode)
            if (r > 32767) r = 32767; if (r < -32768) r = -32768;   // packssdw
            if (r > 127) r = 127; if (r < -128) r = -128;           // packsswb
            if (r < -127) r = -127;                                  // vpmaxsb -127
            q[32 * b + i] = (int8_t)r;
        }
    }
}

// ---- weights in asmbin layout ----
static size_t row_stride(int K, int fp16) { return (size_t)K + (fp16 ? (K >> 4) : (K >> 3)); }
static float wscale(const uint8_t *row, int K, int fp16, int b) {
    if (fp16) { _Float16 h; memcpy(&h, row + K + 2 * b, 2); return (float)h; }
    float f; memcpy(&f, row + K + 4 * b, 4); return f;
}

// ---- reference row dot (x86 FAST_Q8 kernel order) ----
static float ref_row(const uint8_t *row, int K, int fp16, const int8_t *xq, const float *xs) {
    float acc[4][8] = {{0}};
    int nb = K / 32, nb128 = (K & ~127) / 32;
    for (int b = 0; b < nb; b++) {
        int k = (b < nb128) ? (b & 3) : 0;             // tail blocks -> acc0
        float s = wscale(row, K, fp16, b) * xs[b];
        for (int l = 0; l < 8; l++) {
            int32_t isum = 0;
            for (int j = 0; j < 4; j++) isum += (int32_t)(int8_t)row[32 * b + 4 * l + j] * xq[32 * b + 4 * l + j];
            acc[k][l] = fmaf((float)isum, s, acc[k][l]);
        }
    }
    float v[8];
    for (int l = 0; l < 8; l++) v[l] = (acc[0][l] + acc[1][l]) + (acc[2][l] + acc[3][l]);
    return ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]));
}
// double-precision exact-activation dot for context only
// returns sum, *mag = sum of |terms| (for a scale-aware error metric)
static double exact_row(const uint8_t *row, int K, int fp16, const float *x, double *mag) {
    double s = 0, m = 0;
    for (int i = 0; i < K; i++) { double t = (double)(int8_t)row[i] * wscale(row, K, fp16, i / 32) * x[i]; s += t; m += fabs(t); }
    *mag = m;
    return s;
}
// a different (naive sequential) float order, to show the test can tell orders apart
static float naive_row(const uint8_t *row, int K, int fp16, const int8_t *xq, const float *xs) {
    float acc = 0;
    for (int b = 0; b < K / 32; b++) {
        int32_t isum = 0;
        for (int i = 0; i < 32; i++) isum += (int32_t)(int8_t)row[32 * b + i] * xq[32 * b + i];
        acc = fmaf((float)isum, wscale(row, K, fp16, b) * xs[b], acc);
    }
    return acc;
}

static float ref_dot(const float *a, const float *b, int n) {
    float acc[4][8] = {{0}};
    for (int c = 0; c < n; c += 32)
        for (int j = 0; j < 4; j++)
            for (int l = 0; l < 8; l++) acc[j][l] = fmaf(a[c + 8 * j + l], b[c + 8 * j + l], acc[j][l]);
    float v[8], w[4];
    for (int l = 0; l < 8; l++) v[l] = (acc[0][l] + acc[1][l]) + (acc[2][l] + acc[3][l]);
    for (int l = 0; l < 4; l++) w[l] = v[l] + v[l + 4];
    return (w[0] + w[1]) + (w[2] + w[3]);
}

typedef struct { const void *W; float *out; int K; int r0, r1; } job_t;
static void *worker(void *p) {
    job_t *j = p;
    matmul_q8_0_range(j->W, NULL, j->out, j->K, j->r0, j->r1);
    return NULL;
}

static int fails = 0;
#define CHECK(cond, ...) do { if (!(cond)) { fails++; printf("FAIL: " __VA_ARGS__); printf("\n"); } } while (0)

int main(void) {
    const int Ks[] = {64, 96, 1024, 3072};
    const int M = 37;
    for (int ki = 0; ki < 4; ki++) {
        int K = Ks[ki];
        // activations: mixed magnitudes, one all-zero block, one outlier block, exact .5 ties
        float *x = malloc(K * sizeof(float));
        for (int i = 0; i < K; i++) x[i] = frand() * (1 + (i % 7));
        for (int i = 32; i < 64 && K > 64; i++) x[i] = 0.0f;            // max_abs == 0 block
        if (K >= 128) x[70] = 250.0f;                                    // outlier
        // block 0: values whose scaled product lands exactly on .5 ties -> RNE matters
        x[0] = 127.0f; x[1] = 0.5f; x[2] = 1.5f; x[3] = 2.5f; x[4] = -0.5f; x[5] = -1.5f; x[6] = -127.0f;

        int8_t *rq = malloc(K); float *rs = malloc(K / 32 * sizeof(float));
        ref_quant(x, K, rq, rs);
        quantize_x_q8_0(x, K);
        int qbad = 0, sbad = 0;
        for (int i = 0; i < K; i++) qbad += (q8_xq[i] != rq[i]);
        for (int b = 0; b < K / 32; b++) sbad += (fbits(q8_xs[b]) != fbits(rs[b]));
        printf("K=%-5d quantize: int8 mismatches %d/%d, scale mismatches %d/%d  (q[1..5]=%d %d %d %d %d)\n",
               K, qbad, K, sbad, K / 32, q8_xq[1], q8_xq[2], q8_xq[3], q8_xq[4], q8_xq[5]);
        CHECK(qbad == 0 && sbad == 0, "quantize K=%d", K);

        for (int fp16 = 0; fp16 <= 1; fp16++) {
            size_t st = row_stride(K, fp16);
            uint8_t *W = malloc(st * M);
            for (int r = 0; r < M; r++) {
                uint8_t *row = W + st * r;
                for (int i = 0; i < K; i++) row[i] = (uint8_t)(int8_t)((int)(rnd() % 255) - 127);
                for (int b = 0; b < K / 32; b++) {
                    float sc = 0.0005f + 0.02f * (float)((rnd() >> 40) / 16777216.0);
                    if (fp16) { _Float16 h = (_Float16)sc; memcpy(row + K + 2 * b, &h, 2); }
                    else memcpy(row + K + 4 * b, &sc, 4);
                }
            }
            matmul_set_fp16(fp16);

            float *ref = malloc(M * sizeof(float));
            double maxrel_exact = 0; int naive_diff = 0;
            for (int r = 0; r < M; r++) {
                ref[r] = ref_row(W + st * r, K, fp16, rq, rs);
                double mag, e = exact_row(W + st * r, K, fp16, x, &mag);
                double rel = fabs(ref[r] - e) / mag;
                if (rel > maxrel_exact) maxrel_exact = rel;
                naive_diff += (fbits(naive_row(W + st * r, K, fp16, rq, rs)) != fbits(ref[r]));
            }
            // row ranges (r0, r1)
            const int ranges[][2] = {{0, M}, {0, 1}, {3, 7}, {M - 1, M}, {5, 5}, {9, 4}, {10, 33}};
            int64_t maxulp = 0; int untouched_bad = 0;
            for (int ri = 0; ri < 7; ri++) {
                int r0 = ranges[ri][0], r1 = ranges[ri][1];
                float out[64];
                for (int i = 0; i < 64; i++) out[i] = -12345.0f;
                matmul_q8_0_range(W, x, out, K, r0, r1);
                for (int r = 0; r < 64; r++) {
                    int in = (r >= r0 && r < r1);
                    if (in) { int64_t u = ulpdiff(out[r], ref[r]); if (u > maxulp) maxulp = u; }
                    else if (out[r] != -12345.0f) untouched_bad++;
                }
            }
            // 4 threads, disjoint ranges, concurrently
            float tout[64]; pthread_t th[4]; job_t jb[4];
            int cuts[5] = {0, 9, 10, 25, M};
            for (int t = 0; t < 4; t++) { jb[t] = (job_t){W, tout, K, cuts[t], cuts[t + 1]}; pthread_create(&th[t], NULL, worker, &jb[t]); }
            for (int t = 0; t < 4; t++) pthread_join(th[t], NULL);
            int thr_bad = 0;
            for (int r = 0; r < M; r++) thr_bad += (fbits(tout[r]) != fbits(ref[r]));

            printf("K=%-5d %s matmul: max ulp vs x86-order ref = %lld, out-of-range writes %d, "
                   "4-thread bit mismatches %d\n        [context: quant err vs fp64 / sum|terms| = %.2e; "
                   "a naive-order sum differs from the x86-order ref in %d/%d rows]\n",
                   K, fp16 ? "v2 fp16" : "v1 fp32", (long long)maxulp, untouched_bad, thr_bad, maxrel_exact, naive_diff, M);
            CHECK(maxulp == 0 && untouched_bad == 0 && thr_bad == 0, "matmul K=%d fp16=%d", K, fp16);

            // dequant_row_q8_0 on a few rows
            float *dq = malloc(K * sizeof(float)); int dqbad = 0;
            for (int r = 0; r < M; r += 5) {
                dequant_row_q8_0(W + st * r, dq, K);
                for (int i = 0; i < K; i++) {
                    float e = (float)(int8_t)W[st * r + i] * wscale(W + st * r, K, fp16, i / 32);
                    dqbad += (fbits(dq[i]) != fbits(e));
                }
            }
            printf("K=%-5d %s dequant_row_q8_0: bit mismatches %d\n", K, fp16 ? "v2 fp16" : "v1 fp32", dqbad);
            CHECK(dqbad == 0, "dequant K=%d fp16=%d", K, fp16);
            free(dq); free(ref); free(W);
        }
        free(x); free(rq); free(rs);
    }

    // dot_f32 / saxpy_f32
    const int Ns[] = {0, 32, 128, 1024};
    for (int ni = 0; ni < 4; ni++) {
        int n = Ns[ni];
        float a[1024], b[1024], d1[1024], d2[1024];
        for (int i = 0; i < n; i++) { a[i] = frand() * 3; b[i] = frand() * 5; d1[i] = d2[i] = frand(); }
        float got = dot_f32_neon(a, b, n), want = ref_dot(a, b, n);
        float alpha = frand() * 2;
        saxpy_f32_neon(d1, b, n, alpha);
        int sbad = 0;
        for (int i = 0; i < n; i++) sbad += (fbits(d1[i]) != fbits(fmaf(alpha, b[i], d2[i])));
        printf("n=%-5d dot_f32: got %.9g want %.9g (ulp %lld); saxpy_f32 bit mismatches %d\n",
               n, got, want, (long long)ulpdiff(got, want), sbad);
        CHECK(fbits(got) == fbits(want) && sbad == 0, "dot/saxpy n=%d", n);
    }

    printf(fails ? "RESULT: %d FAILURES\n" : "RESULT: ALL PASS (bit-exact)\n", fails);
    return fails != 0;
}
