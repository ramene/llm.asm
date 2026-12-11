// C driver for arm64/shared/syscalls.S
// Build: clang -arch arm64 -O1 -I arm64/shared test_syscalls.c ../../build-arm64/syscalls.o
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <time.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <errno.h>

int64_t sys_openat_ro(const char *path);
int64_t sys_openat_wr(const char *path);
int64_t sys_close(int fd);
int64_t sys_fstat(int fd, void *statbuf);
void   *sys_mmap_file(uint64_t size, int fd);
void   *sys_mmap_anon(uint64_t size);
int64_t sys_munmap(void *addr, uint64_t size);
int64_t sys_write_all(int fd, const void *buf, uint64_t len);
uint64_t sys_clock_ns(void);
void    sys_exit_group(int code);
uint64_t str_len(const char *s);
int     str_eq(const char *a, const char *b);
uint64_t parse_u64(const char *s);
float   parse_f32(const char *s);
void    write_cstr(int fd, const char *s);
void    write_u64(int fd, uint64_t v);
void    write_f64_2dp(int fd, double v);

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

// Capture what fn writes to fd 1 via a pipe.
static int cap_pipe[2], saved_out;
static void cap_begin(void) { fflush(stdout); pipe(cap_pipe); saved_out = dup(1); dup2(cap_pipe[1], 1); }
static void cap_end(char *buf, size_t cap) {
    dup2(saved_out, 1); close(saved_out); close(cap_pipe[1]);
    ssize_t n = read(cap_pipe[0], buf, cap - 1); buf[n < 0 ? 0 : n] = 0; close(cap_pipe[0]);
}

int main(int argc, char **argv) {
    const char *self = argv[0];
    // --- openat / fstat / mmap_file ---
    int64_t fd = sys_openat_ro(self);
    CHECK(fd >= 0, "openat_ro(self) = %lld", fd);
    unsigned char st[144];
    memset(st, 0xAA, sizeof st);
    CHECK(sys_fstat((int)fd, st) == 0, "fstat");
    uint64_t sz = *(uint64_t *)(st + 96);
    struct stat ref; stat(self, &ref);
    CHECK(sz == (uint64_t)ref.st_size, "st_size %llu vs %lld", sz, (long long)ref.st_size);
    unsigned char *m = sys_mmap_file(sz, (int)fd);
    CHECK((int64_t)m > 0, "mmap_file = %p", m);
    if ((int64_t)m > 0) {
        CHECK(m[0] == 0xCF && m[1] == 0xFA && m[2] == 0xED && m[3] == 0xFE, "Mach-O magic");
        CHECK(sys_munmap(m, sz) == 0, "munmap file");
    }
    CHECK(sys_close((int)fd) == 0, "close");
    CHECK(sys_close((int)fd) == -EBADF, "close twice -> -EBADF, got %lld", sys_close((int)fd));
    CHECK(sys_openat_ro("/nonexistent/x") == -ENOENT, "openat missing -> -ENOENT");
    CHECK(sys_fstat(9999, st) == -EBADF, "fstat bad fd -> -EBADF");
    CHECK((int64_t)sys_mmap_file(4096, 9999) == -EBADF, "mmap bad fd -> -EBADF");

    // --- openat_wr: create/truncate + mode 0644 ---
    const char *wp = "arm64/scratch-syscalls/out_wr.txt";
    int64_t wfd = sys_openat_wr(wp);
    CHECK(wfd >= 0, "openat_wr = %lld", wfd);
    CHECK(sys_write_all((int)wfd, "hello\n", 6) == 0, "write_all file");
    sys_close((int)wfd);
    wfd = sys_openat_wr(wp);  // truncate
    CHECK(sys_write_all((int)wfd, "hi", 2) == 0, "write_all file 2");
    sys_close((int)wfd);
    struct stat ws; stat(wp, &ws);
    CHECK(ws.st_size == 2, "truncate: size %lld", (long long)ws.st_size);
    mode_t um = umask(0); umask(um);
    CHECK((ws.st_mode & 0777) == (0644 & ~um), "mode %o", ws.st_mode & 0777);

    // --- mmap_anon ---
    uint64_t asz = 1 << 20;
    uint64_t *a = sys_mmap_anon(asz);
    CHECK((int64_t)a > 0 && ((uintptr_t)a & 4095) == 0, "mmap_anon = %p", a);
    if ((int64_t)a > 0) {
        int zero = 1; for (uint64_t i = 0; i < asz / 8; i++) if (a[i]) zero = 0;
        CHECK(zero, "anon zeroed");
        a[100] = 42; CHECK(a[100] == 42, "anon writable");
        CHECK(sys_munmap(a, asz) == 0, "munmap anon");
    }
    CHECK((int64_t)sys_mmap_anon(0) == -EINVAL, "mmap_anon(0) should fail: %p", sys_mmap_anon(0));

    // --- write_all large through a pipe (partial writes) + bad fd ---
    CHECK(sys_write_all(9999, "x", 1) == -EBADF, "write_all bad fd");
    CHECK(sys_write_all(1, "", 0) == 0, "write_all len 0");
    fflush(stdout);
    sys_write_all(1, "[write_all to stdout ok]\n", 25);

    // --- clock ---
    uint64_t c0 = sys_clock_ns(), r0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    uint64_t rm0 = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
    struct timespec ts = {0, 200 * 1000 * 1000}; nanosleep(&ts, NULL);
    uint64_t c1 = sys_clock_ns(), r1 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    uint64_t rm1 = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
    int64_t dc = (int64_t)(c1 - c0), dr = (int64_t)(r1 - r0);
    printf("clock: sys_clock_ns delta %lld ns, UPTIME_RAW delta %lld ns, MONOTONIC_RAW delta %llu ns\n",
           dc, dr, rm1 - rm0);
    printf("clock: abs sys_clock_ns %llu, UPTIME_RAW %llu (diff %lld ns)\n", c0, r0, (long long)(c0 - r0));
    CHECK(c1 > c0, "monotonic");
    CHECK(llabs(dc - dr) < 2000000, "delta scale mismatch");
    CHECK(llabs((int64_t)(c0 - r0)) < 2000000, "absolute vs UPTIME_RAW mismatch");
    uint64_t prev = sys_clock_ns(); int mono = 1;
    for (int i = 0; i < 100000; i++) { uint64_t t = sys_clock_ns(); if (t < prev) mono = 0; prev = t; }
    CHECK(mono, "monotonic over 100k reads");

    // --- strings / parsing ---
    CHECK(str_len("") == 0 && str_len("abc") == 3 && str_len("hello world") == 11, "str_len");
    CHECK(str_eq("abc", "abc") == 1 && str_eq("", "") == 1, "str_eq equal");
    CHECK(str_eq("abc", "abd") == 0 && str_eq("abc", "ab") == 0 && str_eq("ab", "abc") == 0 &&
          str_eq("", "a") == 0, "str_eq unequal");
    CHECK(str_eq("\x80\xff", "\x80\xff") == 1, "str_eq high bytes");
    struct { const char *s; uint64_t v; } u[] = {
        {"0", 0}, {"7", 7}, {"42", 42}, {"8192", 8192}, {"123abc", 123}, {"", 0}, {"x1", 0},
        {"18446744073709551615", 18446744073709551615ULL}, {"16 ", 16}, {"/", 0}, {":", 0}};
    for (size_t i = 0; i < sizeof u / sizeof u[0]; i++)
        CHECK(parse_u64(u[i].s) == u[i].v, "parse_u64(%s) = %llu", u[i].s, parse_u64(u[i].s));
    const char *fs[] = {"0.0", "0.6", "0.95", "1.25", "-2.5", "3", "100.125", "0.000001",
                        "-0.7", "12345.678", "1e5", "2.", ".5", "-", "0.1234567890123"};
    for (size_t i = 0; i < sizeof fs / sizeof fs[0]; i++) {
        float got = parse_f32(fs[i]);
        // reference: same algorithm semantics -> compare with strtod (simple decimals)
        double r = strtod(fs[i], NULL);
        if (!strcmp(fs[i], "1e5")) r = 1.0;   // parser stops at 'e'
        if (!strcmp(fs[i], "-")) r = -0.0;    // x86 xor-sign of 0.0 -> -0.0
        float rf = (float)r;
        uint32_t gb, rb; memcpy(&gb, &got, 4); memcpy(&rb, &rf, 4);
        int ulps = (int)gb - (int)rb;
        CHECK(abs(ulps) <= 1, "parse_f32(%s) = %.9g vs %.9g (%d ulp)", fs[i], got, rf, ulps);
        printf("parse_f32(%-16s) = %.9g  (strtod->f32 %.9g, %d ulp)\n", fs[i], got, rf, ulps);
    }

    // --- write_cstr / write_u64 / write_f64_2dp (captured) ---
    char buf[256], ref2[64];
    cap_begin(); write_cstr(1, "abc def"); cap_end(buf, sizeof buf);
    CHECK(!strcmp(buf, "abc def"), "write_cstr [%s]", buf);
    uint64_t uv[] = {0, 1, 9, 10, 99, 100, 12345, 4294967296ULL, 18446744073709551615ULL};
    for (size_t i = 0; i < sizeof uv / sizeof uv[0]; i++) {
        cap_begin(); write_u64(1, uv[i]); cap_end(buf, sizeof buf);
        snprintf(ref2, sizeof ref2, "%llu", uv[i]);
        CHECK(!strcmp(buf, ref2), "write_u64 %s vs %s", buf, ref2);
    }
    double dv[] = {0.0, 0.004, 0.005, 0.006, 1.0, 1.5, 3.14159, 12.345, 99.999, 123.45, 1234.5678,
                   42.0, 0.1, 0.29, 1e6 + 0.25, 7.125, 65.432};
    int f64_mismatch = 0;
    for (size_t i = 0; i < sizeof dv / sizeof dv[0]; i++) {
        cap_begin(); write_f64_2dp(1, dv[i]); cap_end(buf, sizeof buf);
        snprintf(ref2, sizeof ref2, "%.2f", dv[i]);
        // x86 algorithm rounds half-up on the scaled value; printf rounds the exact binary value.
        int same = !strcmp(buf, ref2);
        if (!same) f64_mismatch++;
        printf("write_f64_2dp(%-12.6f) = %-12s printf %%.2f = %-12s %s\n", dv[i], buf, ref2, same ? "" : "(differs)");
    }
    cap_begin(); write_f64_2dp(1, -3.5); cap_end(buf, sizeof buf);
    CHECK(!strcmp(buf, "0.00"), "negative -> 0.00 [%s]", buf);
    cap_begin(); write_f64_2dp(1, 1e300); cap_end(buf, sizeof buf);
    CHECK(!strcmp(buf, "0.00"), "overflow -> 0.00 (x86 indefinite) [%s]", buf);
    cap_begin(); write_f64_2dp(1, 0.0 / 0.0); cap_end(buf, sizeof buf);
    CHECK(!strcmp(buf, "0.00"), "NaN -> 0.00 [%s]", buf);

    printf("\n%s (%d failures, %d write_f64_2dp vs printf differences)\n",
           fails ? "SYSCALLS TEST FAILED" : "ALL SYSCALLS TESTS PASSED", fails, f64_mismatch);
    fflush(stdout);
    if (argc > 1 && !strcmp(argv[1], "exit")) sys_exit_group(7);
    return fails ? 1 : 0;
}
