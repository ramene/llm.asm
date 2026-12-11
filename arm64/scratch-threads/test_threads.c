// Driver for arm64/shared/threads.S: stub kernels record which ranges ran.
// Build: clang -O2 -arch arm64 -I ../shared test_threads.c ../shared/threads.S -o test_threads
// Usage: ./test_threads [rounds_per_N] [idle_every]
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <signal.h>
#include <unistd.h>
#include <pthread.h>
#include <sys/resource.h>
#include <time.h>

void tp_init(uint64_t n);
void tp_shutdown(void);
void tp_matmul_q8_0(const void *W, const float *x, float *out, uint64_t M, uint64_t K);
void tp_gqa_attn(uint64_t base, uint64_t pos, uint64_t packed, uint64_t n_heads);

#define MAXM 4096
static _Atomic int cover[MAXM];
static float out_buf[MAXM];
static _Atomic long n_calls, n_quant, bad_args;
static const void *exp_W; static const float *exp_x; static uint64_t exp_K;
static uint64_t exp_base, exp_pos, exp_packed;
static float cur_tag;
static pthread_t main_thread;

void quantize_x_q8_0(const float *x, uint64_t K) {
    atomic_fetch_add(&n_quant, 1);
    if (x != exp_x || K != exp_K || !pthread_equal(pthread_self(), main_thread))
        atomic_fetch_add(&bad_args, 1);
}

void matmul_q8_0_range(const void *W, const float *x, float *out, uint64_t K,
                       uint64_t r0, uint64_t r1) {
    atomic_fetch_add(&n_calls, 1);
    if (W != exp_W || x != exp_x || out != out_buf || K != exp_K || r1 > MAXM || r0 > r1)
        { atomic_fetch_add(&bad_args, 1); return; }
    for (uint64_t i = r0; i < r1; i++) {
        out[i] = cur_tag + (float)i;          // plain store: checks stlr/ldar publish
        atomic_fetch_add_explicit(&cover[i], 1, memory_order_relaxed);
    }
}

void gqa_attn_range(uint64_t base, uint64_t pos, uint64_t packed, uint64_t h0, uint64_t h1) {
    atomic_fetch_add(&n_calls, 1);
    if (base != exp_base || pos != exp_pos || packed != exp_packed || h1 > MAXM || h0 > h1)
        { atomic_fetch_add(&bad_args, 1); return; }
    for (uint64_t i = h0; i < h1; i++) {
        out_buf[i] = cur_tag - (float)i;
        atomic_fetch_add_explicit(&cover[i], 1, memory_order_relaxed);
    }
}

static void on_alarm(int sig) { (void)sig; static const char m[] = "HANG: timeout\n"; write(2, m, sizeof m - 1); _exit(2); }

static double cpu_secs(void) {
    struct rusage ru; getrusage(RUSAGE_SELF, &ru);
    return ru.ru_utime.tv_sec + ru.ru_utime.tv_usec / 1e6 + ru.ru_stime.tv_sec + ru.ru_stime.tv_usec / 1e6;
}

int main(int argc, char **argv) {
    long rounds = argc > 1 ? atol(argv[1]) : 20000;
    long idle_every = argc > 2 ? atol(argv[2]) : 2000;
    int Ns[] = {1, 2, 4, 14, 64, 0, -3, 100};   // last three test clamping
    int nN = sizeof Ns / sizeof Ns[0];
    main_thread = pthread_self();
    signal(SIGALRM, on_alarm);
    srand(12345);
    float xbuf[64]; char wbuf[64];
    long total_fail = 0;

    for (int t = 0; t < nN; t++) {
        alarm(120);
        tp_init((uint64_t)(int64_t)Ns[t]);
        long fails = 0;
        atomic_store(&n_calls, 0); atomic_store(&n_quant, 0); atomic_store(&bad_args, 0);
        for (long r = 0; r < rounds; r++) {
            uint64_t M;
            int pick = rand() % 10;
            if (pick == 0) M = 0;
            else if (pick == 1) M = rand() % 20;             // M < N cases
            else if (pick == 2) M = 1 + rand() % MAXM;
            else M = 1 + rand() % 600;
            cur_tag = (float)(r % 1000) * 10000.0f;
            int attn = rand() & 1;
            if (attn) {
                exp_base = 0x1000 + r; exp_pos = r * 3; exp_packed = ((uint64_t)8 << 32) | 0x3e000000u;
                tp_gqa_attn(exp_base, exp_pos, exp_packed, M);
            } else {
                exp_W = wbuf + (r & 31); exp_x = xbuf + (r & 31); exp_K = 32 * (1 + (r & 7));
                tp_matmul_q8_0(exp_W, exp_x, out_buf, M, exp_K);
            }
            for (uint64_t i = 0; i < MAXM; i++) {
                int c = atomic_load_explicit(&cover[i], memory_order_relaxed);
                int want = i < M ? 1 : 0;
                if (c != want) { if (fails < 5) fprintf(stderr, "N=%d r=%ld M=%llu idx=%llu cover=%d\n", Ns[t], r, (unsigned long long)M, (unsigned long long)i, c); fails++; }
                if (i < M) {
                    float e = attn ? cur_tag - (float)i : cur_tag + (float)i;
                    if (out_buf[i] != e) { if (fails < 5) fprintf(stderr, "N=%d r=%ld stale out[%llu]\n", Ns[t], r, (unsigned long long)i); fails++; }
                }
                atomic_store_explicit(&cover[i], 0, memory_order_relaxed);
            }
            if (idle_every > 0 && r % idle_every == idle_every - 1) {
                // Idle long enough for workers to leave the spin and sleep in ulock_wait.
                double c0 = cpu_secs();
                struct timespec ts = {0, 100 * 1000 * 1000};
                nanosleep(&ts, NULL);
                double used = cpu_secs() - c0;
                if (r == idle_every - 1)
                    printf("  N=%d idle 100ms: process cpu %.1f ms\n", Ns[t], used * 1e3);
            }
        }
        long q = atomic_load(&n_quant), b = atomic_load(&bad_args);
        tp_shutdown();
        printf("N=%-3d rounds=%ld range_calls=%ld quant_calls=%ld bad_args=%ld fails=%ld\n",
               Ns[t], rounds, atomic_load(&n_calls), q, b, fails);
        total_fail += fails + b;
    }
    alarm(0);
    printf(total_fail ? "FAIL\n" : "PASS\n");
    return total_fail ? 1 : 0;
}
