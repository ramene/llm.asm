// Test driver for arm64/shared/math.S.
// Build: clang -arch arm64 -O1 -ffp-contract=off test_math_c.c math.o expf_shim.o -o test_math_c
// Every function is checked two ways:
//   (1) BIT-EXACT against a C model of the x86 AVX2 algorithm (same constants, same fused ops, same
//       summation order, same branch semantics) -> "x86-model mismatches";
//   (2) accuracy against libm / double-precision references -> max abs / rel error.
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

// ---- functions under test (C names have no underscore) ----
typedef struct { double s, c; } dpair;   // HFA -> returned in d0, d1
typedef struct { float s, c; } fpair;    // HFA -> returned in s0, s1
dpair fast_sincos_f64(double);
fpair fast_sincosf(float);
double log_f64(double);
double exp_f64(double);
void init_rope_freqs(double *, unsigned long, float);
void compute_rope_cs(float *, float *, const double *, unsigned long, unsigned long);
void rope_apply_neon(float *, const float *, const float *, unsigned long, unsigned long);
void rmsnorm_neon(float *, const float *, const float *, unsigned long, float);
void softmax_neon(float *, unsigned long);
void silu_mul_neon(float *, const float *, unsigned long);
void vec_add_neon(float *, const float *, unsigned long);
unsigned long argmax_f32(const float *, unsigned long);
unsigned long sample_top_p(float *, float *, unsigned long, float, float, uint64_t *);
void expf_shim(const float *in4, float *out4, uint64_t *before, uint64_t *after);
void expf_scalar_shim(const float *in1, float *out4, uint64_t *before, uint64_t *after);

static int g_fail = 0;
static uint32_t fb(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static uint64_t db(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }
static float bf(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static double bd(uint64_t u) { double d; memcpy(&d, &u, 8); return d; }
static int same_f(float a, float b) { return fb(a) == fb(b) || (isnan(a) && isnan(b)); }
static int same_d(double a, double b) { return db(a) == db(b) || (isnan(a) && isnan(b)); }

static uint64_t rs = 0x9E3779B97F4A7C15ull;
static uint64_t rnd64(void) { rs ^= rs >> 12; rs ^= rs << 25; rs ^= rs >> 27; return rs * 0x2545F4914F6CDD1Dull; }
static float frand(float lo, float hi) { return lo + (hi - lo) * (float)((rnd64() >> 40) * (1.0 / 16777216.0)); }

// ================= C models of the x86 algorithms =================
static float m_expf(float x) {
    const float LO = -87.3365447504000f, HI = 88.3762626647949f;
    int mask = x >= LO;
    float xc = (x > LO) ? x : LO;          // vmaxps
    xc = (xc < HI) ? xc : HI;              // vminps
    float kf = rintf(xc * 1.4426950408889634f);
    int ki = (int)kf;
    float r = fmaf(-kf, 0.693359375f, xc);
    r = fmaf(-kf, -0.000212194440f, r);
    float p = 0.0013888889225199819f;
    p = fmaf(p, r, 0.008333333767950535f);
    p = fmaf(p, r, 0.0416666679084301f);
    p = fmaf(p, r, 0.1666666716337204f);
    p = fmaf(p, r, 0.5f);
    p = fmaf(p, r, 1.0f);
    p = fmaf(p, r, 1.0f);
    float res = p * bf((uint32_t)(ki + 127) << 23);
    return mask ? res : 0.0f;
}
static dpair m_sincos(double x) {
    const double PH = bd(0x3FF921FB54400000ull), PL = bd(0x3DD0B4611A626331ull);
    double qd = rint(x * 0.63661977236758134308);
    long long q = (long long)qd;
    double r = fma(-qd, PH, x); r = fma(-qd, PL, r);
    double r2 = r * r;
    double s = -0.00000002505210838544;
    s = fma(s, r2, 0.00000275573192239859); s = fma(s, r2, -0.00019841269841269841);
    s = fma(s, r2, 0.00833333333333333333); s = fma(s, r2, -0.16666666666666666667);
    s = fma(s, r2, 1.0); s = s * r;
    double c = -0.00000027557319223986;
    c = fma(c, r2, 0.00002480158730158730); c = fma(c, r2, -0.00138888888888888889);
    c = fma(c, r2, 0.04166666666666666667); c = fma(c, r2, -0.5); c = fma(c, r2, 1.0);
    dpair o;
    switch (q & 3) {
    case 0: o.s = s; o.c = c; break;
    case 1: o.s = c; o.c = -s; break;
    case 2: o.s = -s; o.c = -c; break;
    default: o.s = -c; o.c = s; break;
    }
    return o;
}
static double m_log(double x) {
    uint64_t b = db(x);
    long long e = (long long)((b >> 52) & 0x7FF) - 1023;
    double m = bd((b & 0x000FFFFFFFFFFFFFull) | 0x3FF0000000000000ull);
    if (!(m < 1.4142135623730951)) { m *= 0.5; e++; }
    double u = (m - 1.0) / (m + 1.0), u2 = u * u;
    double p = 0.07692307692307692308;
    p = fma(p, u2, 0.09090909090909090909); p = fma(p, u2, 0.11111111111111111111);
    p = fma(p, u2, 0.14285714285714285714); p = fma(p, u2, 0.2);
    p = fma(p, u2, 0.33333333333333333333); p = fma(p, u2, 1.0);
    p = p * u; p = p + p;
    return fma((double)e, 0.69314718055994530942, p);
}
static double m_exp(double x) {
    double kd = rint(x * 1.44269504088896340736);
    long long k = (long long)kd;
    double r = fma(-kd, 0.69314718055994530942, x); r = fma(-kd, 0.0, r);
    double p = 0.00000027557319223986;
    p = fma(p, r, 0.00000275573192239859); p = fma(p, r, 0.00002480158730158730);
    p = fma(p, r, 0.00019841269841269841); p = fma(p, r, 0.00138888888888888889);
    p = fma(p, r, 0.00833333333333333333); p = fma(p, r, 0.04166666666666666667);
    p = fma(p, r, 0.16666666666666666667); p = fma(p, r, 0.5);
    p = fma(p, r, 1.0); p = fma(p, r, 1.0);
    return p * bd((uint64_t)(k + 1023) << 52);
}
static void m_init_rope(double *out, unsigned long hd, float theta) {
    double step = -(m_log((double)theta) / (double)hd);
    for (unsigned long i = 0; i < hd / 2; i++) out[i] = m_exp((double)(2 * i) * step);
}
static void m_rope_cs(float *co, float *si, const double *inv, unsigned long half, unsigned long pos) {
    for (unsigned long i = 0; i < half; i++) {
        dpair p = m_sincos((double)pos * inv[i]);
        si[i] = (float)p.s; co[i] = (float)p.c;
    }
}
static void m_rope_apply(float *v, const float *c, const float *s, unsigned long nh, unsigned long hd) {
    unsigned long h = hd / 2;
    for (unsigned long k = 0; k < nh; k++, v += hd)
        for (unsigned long i = 0; i < h; i++) {
            float x1 = v[i], x2 = v[h + i];
            v[i] = fmaf(-x2, s[i], x1 * c[i]);
            v[h + i] = fmaf(x1, s[i], x2 * c[i]);
        }
}
static void m_rmsnorm(float *out, const float *x, const float *w, unsigned long n, float eps) {
    float a[4][8] = {{0}};
    for (unsigned long i = 0; i < n; i += 32)
        for (int k = 0; k < 4; k++)
            for (int l = 0; l < 8; l++) { float t = x[i + 8 * k + l]; a[k][l] = fmaf(t, t, a[k][l]); }
    float s[8], b[4];
    for (int l = 0; l < 8; l++) s[l] = (a[0][l] + a[1][l]) + (a[2][l] + a[3][l]);
    for (int l = 0; l < 4; l++) b[l] = s[l] + s[l + 4];
    float sum = (b[0] + b[1]) + (b[2] + b[3]);
    float ms = sum / (float)n; ms = ms + eps;
    float inv = 1.0f / sqrtf(ms);
    for (unsigned long i = 0; i < n; i++) out[i] = (x[i] * inv) * w[i];
}
static void m_softmax(float *x, unsigned long n) {
    float mx = x[0];
    for (unsigned long i = 1; i < n; i++) mx = (mx > x[i]) ? mx : x[i];
    float a[8] = {0};
    unsigned long i = 0;
    for (; i + 8 <= n; i += 8)
        for (int l = 0; l < 8; l++) { x[i + l] = m_expf(x[i + l] - mx); a[l] = a[l] + x[i + l]; }
    float b[4];
    for (int l = 0; l < 4; l++) b[l] = a[l] + a[l + 4];
    float sum = (b[0] + b[1]) + (b[2] + b[3]);
    for (; i < n; i++) { x[i] = m_expf(x[i] - mx); sum = sum + x[i]; }
    float inv = 1.0f / sum;
    for (i = 0; i < n; i++) x[i] = x[i] * inv;
}
static void m_silu(float *g, const float *u, unsigned long n) {
    for (unsigned long i = 0; i < n; i++) {
        float x = g[i];
        float e = m_expf(-fabsf(x));
        float num = signbit(x) ? e : 1.0f;
        g[i] = ((num * x) / (1.0f + e)) * u[i];
    }
}
static unsigned long m_sample(const float *logits, float *probs, unsigned long V, float temp, float topp, uint64_t *rng) {
    float it = 1.0f / temp;
    for (unsigned long i = 0; i < V; i++) probs[i] = logits[i] * it;
    m_softmax(probs, V);
    uint64_t r = *rng; r ^= r >> 12; r ^= r << 25; r ^= r >> 27; *rng = r;
    uint32_t t24 = (uint32_t)((r * 0x2545F4914F6CDD1Dull) >> 40);
    float u = (float)(int32_t)t24 * 5.960464477539063e-8f;
    float omt = 1.0f - topp;
    if (!(omt > 1.0e-5f)) {                       // jbe .full_cdf
        float cum = 0.0f;
        for (unsigned long i = 0; i < V; i++) { cum = cum + probs[i]; if (cum >= u) return i; }
        return V - 1;
    }
    float mp = probs[0];
    for (unsigned long i = 1; i < V; i++) mp = (mp > probs[i]) ? mp : probs[i];
    float th = (mp * 1.0f) * omt;
    float ks = 0.0f;
    for (unsigned long i = 0; i < V; i++) if (!(probs[i] < th)) ks = ks + probs[i];
    float target = u * ks, cum = 0.0f;
    unsigned long last = 0;
    for (unsigned long i = 0; i < V; i++) {
        if (probs[i] < th) continue;
        last = i; cum = cum + probs[i];
        if (cum >= target) return i;
    }
    return last;
}

// ================= helpers =================
static double ulp_f(float a, float b) {
    if (same_f(a, b)) return 0;
    int32_t ia = (int32_t)fb(a), ib = (int32_t)fb(b);
    if (ia < 0) ia = (int32_t)0x80000000 - ia;
    if (ib < 0) ib = (int32_t)0x80000000 - ib;
    return fabs((double)ia - (double)ib);
}
static void report(const char *name, long mism, long total, double maxabs, double maxrel, const char *note) {
    printf("%-18s x86-model mismatches %6ld / %-8ld  max abs %-10.3g max rel %-10.3g %s\n",
           name, mism, total, maxabs, maxrel, note ? note : "");
    if (mism) g_fail = 1;
}

// ================= tests =================
static void test_expf(void) {
    static float in[240000];
    long n = 0;
    for (double x = -120.0; x <= 100.0; x += 0.001) in[n++] = (float)x;
    const float sp[] = {-120.f, -88.f, -87.3365447504f, -87.33654f, -87.0f, -1e-30f, -0.0f, 0.0f, 1e-30f,
                        1.0f, 88.0f, 88.37626f, 88.3762626647949f, 88.5f, 100.0f, 1e30f, -1e30f,
                        INFINITY, -INFINITY, NAN, -NAN};
    for (unsigned k = 0; k < sizeof sp / sizeof sp[0]; k++) in[n++] = sp[k];
    while (n % 4) in[n++] = 0.5f;

    uint64_t before[80], after[80];
    long mism = 0, mism_s = 0, contract_bad = 0;
    double maxrel = 0, maxulp = 0;
    for (long i = 0; i < n; i += 4) {
        float out[4];
        expf_shim(&in[i], out, before, after);
        for (int s = 0; s < 80; s++) {
            if (s == 18 || s == 31) continue;          // x18 (Darwin), unused slot
            if (before[s] != after[s]) contract_bad++;
        }
        for (int l = 0; l < 4; l++) {
            float x = in[i + l], ref = m_expf(x);
            if (!same_f(out[l], ref)) mism++;
            double ulp = ulp_f(out[l], ref); if (ulp > maxulp) maxulp = ulp;
            if (x > -87.0f && x < 88.3f) {
                double t = exp((double)x), rel = fabs((out[l] - t) / t);
                if (rel > maxrel) maxrel = rel;
            }
        }
        // scalar entry: lane 0 only
        expf_scalar_shim(&in[i + 1], out, before, after);
        for (int s = 0; s < 80; s++) {
            if (s == 18 || s == 31) continue;
            if (before[s] != after[s]) contract_bad++;
        }
        if (!same_f(out[0], m_expf(in[i + 1]))) mism_s++;
    }
    char note[200];
    snprintf(note, sizeof note, "(vs exp() on (-87,88.3); contract violations %ld)", contract_bad);
    report("fast_expf_neon", mism, n, 0, maxrel, note);
    snprintf(note, sizeof note, "(scalar entry; contract violations incl. above)");
    report("fast_expf_scalar", mism_s, n / 4, 0, 0, note);
    if (contract_bad) g_fail = 1;
    float out[4];
    float sx[4] = {-120.f, -88.f, 0.f, 88.f};
    expf_shim(sx, out, before, after);
    printf("   exp(-120,-88,0,88) = %g %g %g %g\n", out[0], out[1], out[2], out[3]);
    float sy[4] = {100.f, 88.3762626647949f, NAN, -INFINITY};
    expf_shim(sy, out, before, after);
    printf("   exp(100,hi,NaN,-inf) = %g %g %g %g   (libm exp(88)=%g)\n", out[0], out[1], out[2], out[3], exp(88.0));
}

static void test_sincos(void) {
    long mism = 0, mismf = 0, n = 0;
    double maxabs = 0, maxabsf = 0, maxabs_small = 0;
    const double sp[] = {0.0, -0.0, 1e-300, 0.5, M_PI / 4, M_PI / 2, M_PI, 3 * M_PI / 2, 2 * M_PI, 4096.0,
                         12345.67, 40959.0, 1e5, 1e6, 1e7, -1e7, -4096.0, -12345.67};
    for (int pass = 0; pass < 2; pass++) {
        long cnt = pass ? 200000 : (long)(sizeof sp / sizeof sp[0]);
        for (long i = 0; i < cnt; i++) {
            double x = pass ? (double)frand(-1.0f, 1.0f) * ((i % 3 == 0) ? 1e7 : (i % 3 == 1) ? 4.1e4 : 10.0) : sp[i];
            dpair a = fast_sincos_f64(x), m = m_sincos(x);
            if (!same_d(a.s, m.s) || !same_d(a.c, m.c)) mism++;
            double e = fmax(fabs(a.s - sin(x)), fabs(a.c - cos(x)));
            if (e > maxabs) maxabs = e;
            if (fabs(x) <= 41000 && e > maxabs_small) maxabs_small = e;
            float xf = (float)x;
            fpair af = fast_sincosf(xf);
            dpair mf = m_sincos((double)xf);
            if (!same_f(af.s, (float)mf.s) || !same_f(af.c, (float)mf.c)) mismf++;
            double ef = fmax(fabs(af.s - sin((double)xf)), fabs(af.c - cos((double)xf)));
            if (fabs(xf) <= 41000 && ef > maxabsf) maxabsf = ef;
            n++;
        }
    }
    char note[160];
    snprintf(note, sizeof note, "(|x|<=4.1e4: %.3g; up to 1e7 incl. 4096, 12345.67)", maxabs_small);
    report("fast_sincos_f64", mism, n, maxabs, 0, note);
    report("fast_sincosf", mismf, n, maxabsf, 0, "(|x|<=4.1e4, vs double sin/cos of the f32 angle)");
    dpair a = fast_sincos_f64(12345.67);
    printf("   sincos(12345.67) = %.17g %.17g  libm %.17g %.17g\n", a.s, a.c, sin(12345.67), cos(12345.67));
}

static void test_log_exp(void) {
    long mism = 0, n = 0; double maxrel = 0, maxabs = 0;
    for (int i = 0; i < 200000; i++) {
        double x = (i < 100000) ? exp((double)frand(-700.f, 700.f)) : (double)frand(1e-3f, 4.0f);
        if (i == 0) x = 1.0; if (i == 1) x = 1e6; if (i == 2) x = 1.4142135623730951; if (i == 3) x = 5e-324;
        double a = log_f64(x);
        if (!same_d(a, m_log(x))) mism++;
        if (x < 2.2250738585072014e-308) {   // denormal: x86 algorithm reads exponent field 0 as e=-1023
            printf("   log_f64(denormal %g) = %.6g (libm %.6g, x86 model %.6g)\n", x, a, log(x), m_log(x));
            n++; continue;
        }
        double e = fabs(a - log(x)); if (e > maxabs) maxabs = e;
        if (fabs(log(x)) > 1e-3) { double r = e / fabs(log(x)); if (r > maxrel) maxrel = r; }
        n++;
    }
    report("log_f64", mism, n, maxabs, maxrel, "(x in e^[-700,700] and [1e-3,4]; denormal excluded from err)");
    mism = 0; n = 0; maxrel = 0;
    for (int i = 0; i < 200000; i++) {
        double x = (i < 150000) ? (double)frand(-700.f, 700.f) : (double)frand(-20.f, 20.f);
        if (i == 0) x = 0.0; if (i == 1) x = -0.0; if (i == 2) x = 1.0; if (i == 3) x = -745.0;
        double a = exp_f64(x);
        if (!same_d(a, m_exp(x))) mism++;
        double t = exp(x);
        if (t > 1e-300) { double r = fabs(a - t) / t; if (r > maxrel) maxrel = r; }
        n++;
    }
    report("exp_f64", mism, n, 0, maxrel, "(x in [-700,700])");
}

static void test_rope(void) {
    double inv[64], minv[64];
    init_rope_freqs(inv, 128, 1000000.0f);
    m_init_rope(minv, 128, 1000000.0f);
    long mism = 0; double maxrel = 0;
    for (int i = 0; i < 64; i++) {
        if (!same_d(inv[i], minv[i])) mism++;
        double t = pow(1000000.0, -(2.0 * i) / 128.0), r = fabs(inv[i] - t) / t;
        if (r > maxrel) maxrel = r;
    }
    double inv2[32], minv2[32];
    init_rope_freqs(inv2, 64, 10000.0f); m_init_rope(minv2, 64, 10000.0f);
    for (int i = 0; i < 32; i++) {
        if (!same_d(inv2[i], minv2[i])) mism++;
        double t = pow(10000.0, -(2.0 * i) / 64.0), r = fabs(inv2[i] - t) / t;
        if (r > maxrel) maxrel = r;
    }
    report("init_rope_freqs", mism, 96, 0, maxrel, "(hd=128 theta=1e6; hd=64 theta=1e4; vs pow)");

    float co[64], si[64], mco[64], msi[64];
    long cm = 0, cn = 0; double cabs = 0;
    const unsigned long poss[] = {0, 1, 2, 7, 100, 4095, 4096, 12345, 40959, 1000000};
    for (unsigned p = 0; p < sizeof poss / sizeof poss[0]; p++) {
        compute_rope_cs(co, si, inv, 64, poss[p]);
        m_rope_cs(mco, msi, inv, 64, poss[p]);
        for (int i = 0; i < 64; i++) {
            if (!same_f(co[i], mco[i]) || !same_f(si[i], msi[i])) cm++;
            double ang = (double)poss[p] * inv[i];
            double e = fmax(fabs(co[i] - cos(ang)), fabs(si[i] - sin(ang)));
            if (e > cabs) cabs = e;
            cn++;
        }
    }
    report("compute_rope_cs", cm, cn, cabs, 0, "(pos up to 1e6, vs libm cos/sin)");

    // rope_apply: 16 heads x 128
    static float v[16 * 128], mv[16 * 128];
    double ref[16 * 128];
    compute_rope_cs(co, si, inv, 64, 777);
    for (int i = 0; i < 16 * 128; i++) mv[i] = v[i] = frand(-4.f, 4.f);
    for (int k = 0; k < 16; k++)
        for (int i = 0; i < 64; i++) {
            double x1 = v[k * 128 + i], x2 = v[k * 128 + 64 + i];
            ref[k * 128 + i] = x1 * co[i] - x2 * si[i];
            ref[k * 128 + 64 + i] = x2 * co[i] + x1 * si[i];
        }
    rope_apply_neon(v, co, si, 16, 128);
    m_rope_apply(mv, co, si, 16, 128);
    long rm = 0; double rabs = 0;
    for (int i = 0; i < 16 * 128; i++) {
        if (!same_f(v[i], mv[i])) rm++;
        double e = fabs(v[i] - ref[i]); if (e > rabs) rabs = e;
    }
    report("rope_apply_neon", rm, 16 * 128, rabs, 0, "(16 heads x 128, |x|<=4)");
}

static void test_rmsnorm(void) {
    const unsigned long ns[] = {32, 64, 128, 1024, 3072};
    long mism = 0, tot = 0; double maxrel = 0;
    static float x[3072], w[3072], o[3072], mo[3072], xi[3072];
    for (unsigned t = 0; t < sizeof ns / sizeof ns[0]; t++) {
        unsigned long n = ns[t];
        for (unsigned long i = 0; i < n; i++) { x[i] = frand(-10.f, 10.f) * (i % 17 == 0 ? 30.f : 1.f); w[i] = frand(0.5f, 1.5f); }
        rmsnorm_neon(o, x, w, n, 1e-6f);
        m_rmsnorm(mo, x, w, n, 1e-6f);
        double ss = 0; for (unsigned long i = 0; i < n; i++) ss += (double)x[i] * x[i];
        double inv = 1.0 / sqrt(ss / n + 1e-6);
        for (unsigned long i = 0; i < n; i++) {
            if (!same_f(o[i], mo[i])) mism++;
            double r = x[i] * inv * w[i];
            if (fabs(r) > 1e-3) { double e = fabs(o[i] - r) / fabs(r); if (e > maxrel) maxrel = e; }
            tot++;
        }
        memcpy(xi, x, n * 4);                       // in-place
        rmsnorm_neon(xi, xi, w, n, 1e-6f);
        for (unsigned long i = 0; i < n; i++) if (!same_f(xi[i], mo[i])) mism++;
    }
    report("rmsnorm_neon", mism, tot, 0, maxrel, "(n=32..3072, incl. in-place, vs double)");
}

static void test_softmax(void) {
    const unsigned long ns[] = {1, 2, 7, 8, 9, 13, 16, 17, 31, 64, 1000, 151936};
    static float x[151936], mx[151936], x0[151936];
    long mism = 0, tot = 0; double maxabs = 0, maxrel = 0, maxsumerr = 0;
    for (int mode = 0; mode < 3; mode++)
        for (unsigned t = 0; t < sizeof ns / sizeof ns[0]; t++) {
            unsigned long n = ns[t];
            for (unsigned long i = 0; i < n; i++) {
                float v = mode == 0 ? frand(-5.f, 5.f) : mode == 1 ? frand(-1e4f, 1e4f) : frand(1e4f, 1e4f + 30.f);
                x0[i] = v;
            }
            memcpy(x, x0, n * 4); memcpy(mx, x0, n * 4);
            softmax_neon(x, n); m_softmax(mx, n);
            double m = x0[0]; for (unsigned long i = 1; i < n; i++) if (x0[i] > m) m = x0[i];
            double s = 0; for (unsigned long i = 0; i < n; i++) s += exp((double)x0[i] - m);
            double sa = 0;
            for (unsigned long i = 0; i < n; i++) {
                if (!same_f(x[i], mx[i])) mism++;
                double r = exp((double)x0[i] - m) / s, e = fabs(x[i] - r);
                if (e > maxabs) maxabs = e;
                if (r > 1e-30) { double rr = e / r; if (r > 1e-6 && rr > maxrel) maxrel = rr; }
                sa += x[i]; tot++;
            }
            if (fabs(sa - 1.0) > maxsumerr) maxsumerr = fabs(sa - 1.0);
        }
    char note[160];
    snprintf(note, sizeof note, "(n=1..151936, values up to +-1e4 and ~1e4+30; rel for p>1e-6; |sum-1| max %.2g)", maxsumerr);
    report("softmax_neon", mism, tot, maxabs, maxrel, note);
}

static void test_silu_vecadd(void) {
    static float g[4096], u[4096], mg[4096];
    long mism = 0; double maxrel = 0;
    for (int i = 0; i < 4096; i++) {
        g[i] = (i < 4000) ? frand(-100.f, 100.f) * (i % 3 ? 0.05f : 1.f) : (float)((i - 4048));
        u[i] = frand(-3.f, 3.f);
    }
    g[1] = -0.0f; g[2] = 0.0f; g[3] = -87.5f; g[5] = -200.f; g[6] = 200.f; g[7] = 1e-20f;
    memcpy(mg, g, sizeof g);
    float g0[4096]; memcpy(g0, g, sizeof g);
    silu_mul_neon(g, u, 4096); m_silu(mg, u, 4096);
    for (int i = 0; i < 4096; i++) {
        if (!same_f(g[i], mg[i])) mism++;
        double x = g0[i], r = x / (1.0 + exp(-x)) * u[i];
        if (fabs(r) > 1e-6) { double e = fabs(g[i] - r) / fabs(r); if (e > maxrel) maxrel = e; }
    }
    report("silu_mul_neon", mism, 4096, 0, maxrel, "(|x|<=200 incl. +-0, vs double x*sigmoid(x)*up)");

    static float a[1024], b[1024], a0[1024];
    for (int i = 0; i < 1024; i++) { a[i] = a0[i] = frand(-1e3f, 1e3f); b[i] = frand(-1e3f, 1e3f); }
    vec_add_neon(a, b, 1024);
    long vm = 0; for (int i = 0; i < 1024; i++) if (!same_f(a[i], a0[i] + b[i])) vm++;
    report("vec_add_neon", vm, 1024, 0, 0, "(n=1024, exact)");
}

static unsigned long ref_argmax(const float *x, unsigned long n) {
    unsigned long b = 0;
    for (unsigned long i = 1; i < n; i++) if (x[i] > x[b]) b = i;
    return b;
}
static void test_argmax(void) {
    static float x[151936];
    long mism = 0, tot = 0;
    for (unsigned long n = 1; n <= 300; n++)
        for (int rep = 0; rep < 40; rep++) {
            int mode = rep % 4;
            for (unsigned long i = 0; i < n; i++)
                x[i] = mode == 0 ? frand(-1.f, 1.f) : mode == 1 ? (float)(int)frand(0.f, 4.f) : mode == 2 ? -1.0f : frand(-50.f, -10.f);
            if (mode == 2) { x[rnd64() % n] = 3.0f; x[rnd64() % n] = 3.0f; x[rnd64() % n] = 3.0f; }
            if (rep == 5 && n > 3) x[n - 1] = -INFINITY;
            if (argmax_f32(x, n) != ref_argmax(x, n)) mism++;
            tot++;
        }
    for (int rep = 0; rep < 20; rep++) {               // vocab-sized, ties in several lanes
        for (unsigned long i = 0; i < 151936; i++) x[i] = frand(-20.f, 20.f);
        float top = 25.0f;
        for (int k = 0; k < (rep % 5) + 1; k++) x[rnd64() % 151936] = top;
        if (argmax_f32(x, 151936) != ref_argmax(x, 151936)) mism++;
        tot++;
    }
    report("argmax_f32", mism, tot, 0, 0, "(n=1..300 + 151936, ties, -inf; vs first-index argmax)");
}

static void test_sample(void) {
    static float logits[151936], probs[151936], mprobs[151936];
    const unsigned long Vs[] = {5, 37, 1000, 151936};
    const float temps[] = {0.3f, 0.7f, 1.0f, 1.5f};
    const float topps[] = {0.5f, 0.9f, 0.95f, 1.0f, 0.99999f};
    long mism = 0, tot = 0, pmism = 0;
    for (unsigned vi = 0; vi < 4; vi++) {
        unsigned long V = Vs[vi];
        for (unsigned long i = 0; i < V; i++) logits[i] = frand(-8.f, 8.f) + (i % 997 == 3 ? 12.f : 0.f);
        for (int ti = 0; ti < 4; ti++)
            for (int pi = 0; pi < 5; pi++) {
                uint64_t ra = 0x1234567890ABCDEFull + 77 * ti + pi, rm = ra;
                int draws = V > 10000 ? 25 : 200;
                for (int d = 0; d < draws; d++) {
                    unsigned long a = sample_top_p(logits, probs, V, temps[ti], topps[pi], &ra);
                    unsigned long m = m_sample(logits, mprobs, V, temps[ti], topps[pi], &rm);
                    if (a != m || ra != rm) mism++;
                    if (d == 0) for (unsigned long i = 0; i < V; i++) if (!same_f(probs[i], mprobs[i])) pmism++;
                    tot++;
                }
            }
    }
    char note[120];
    snprintf(note, sizeof note, "(token+rng state; V=5..151936, temp 0.3..1.5, topp .5..1; prob mismatches %ld)", pmism);
    report("sample_top_p", mism + pmism, tot, 0, 0, note);
    uint64_t r = 42;
    printf("   sample_top_p(V=37,temp=0.7,topp=0.9,rng=42) x5 =");
    for (int d = 0; d < 5; d++) printf(" %lu", sample_top_p(logits, probs, 37, 0.7f, 0.9f, &r));
    printf("  (rng now %016llx)\n", (unsigned long long)r);
}

int main(void) {
    test_expf();
    test_sincos();
    test_log_exp();
    test_rope();
    test_rmsnorm();
    test_softmax();
    test_silu_vecadd();
    test_argmax();
    test_sample();
    printf(g_fail ? "RESULT: FAIL\n" : "RESULT: PASS (all bit-exact vs the x86-algorithm model)\n");
    return g_fail;
}
