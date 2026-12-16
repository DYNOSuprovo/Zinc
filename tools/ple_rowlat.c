// PLE row-miss cost on this NVMe: O_DIRECT 4 KiB reads at random offsets of an uncompressed
// (chattr +m) file of random bytes. Times a batch of R row reads spread over T threads, the
// shape of PLE read-ahead (16 rows a token, 8 helpers) and of a verify round (16 x tokens).
// usage: rowlat FILE [GiB]   (creates FILE if missing; delete it afterwards)
#define _GNU_SOURCE
#include <fcntl.h>
#include <linux/fs.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static int fd;
static uint64_t pages;
static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
static uint64_t rng(uint64_t *s) {
    *s ^= *s << 13, *s ^= *s >> 7, *s ^= *s << 17;
    return *s;
}


// R reads over T persistent threads (released by a barrier, as the helpers are by a futex)
static pthread_barrier_t go[65], done[65];
static atomic_int next_row;
static int rows_now;
static void *pworker(void *p) {
    int T = (int)(intptr_t)p >> 8;
    uint64_t seed = ((intptr_t)p & 255) + 1 + T * 977;
    void *buf;
    if (posix_memalign(&buf, 4096, 4096)) return 0;
    for (;;) {
        pthread_barrier_wait(&go[T]);
        if (rows_now < 0) break;
        while (atomic_fetch_add(&next_row, 1) < rows_now) {
            uint64_t pg = rng(&seed) % pages;
            if (pread(fd, buf, 4096, pg * 4096) != 4096) perror("pread");
        }
        pthread_barrier_wait(&done[T]);
    }
    return 0;
}
static pthread_t pool[64];
static void start(int T) {
    pthread_barrier_init(&go[T], 0, T + 1);
    pthread_barrier_init(&done[T], 0, T + 1);
    for (int i = 0; i < T; i++) pthread_create(&pool[i], 0, pworker, (void *)(intptr_t)(T << 8 | i));
}
static void stop(int T) {
    rows_now = -1;
    pthread_barrier_wait(&go[T]);
    for (int i = 0; i < T; i++) pthread_join(pool[i], 0);
}
static double batch(int R, int T, uint64_t seed) {
    (void)seed;
    atomic_store(&next_row, 0);
    rows_now = R;
    double t0 = now();
    pthread_barrier_wait(&go[T]);
    pthread_barrier_wait(&done[T]);
    return now() - t0;
}
static int cmp(const void *a, const void *b) {
    double x = *(double *)a, y = *(double *)b;
    return x < y ? -1 : x > y;
}

int main(int argc, char **argv) {
    if (argc < 2) return 1;
    uint64_t gib = argc > 2 ? atoi(argv[2]) : 4;
    struct stat sb;
    if (stat(argv[1], &sb) != 0 || (uint64_t)sb.st_size < gib << 30) {
        int w = open(argv[1], O_WRONLY | O_CREAT | O_TRUNC, 0644);
        int fl = 0;
        ioctl(w, FS_IOC_GETFLAGS, &fl);
        fl |= FS_NOCOMP_FL;
        if (ioctl(w, FS_IOC_SETFLAGS, &fl)) perror("nocomp");
        size_t blk = 8 << 20;
        uint64_t *b = malloc(blk), s = 88172645463325252ull;
        for (uint64_t i = 0; i < (gib << 30) / blk; i++) {
            for (size_t k = 0; k < blk / 8; k++) b[k] = rng(&s);
            if (write(w, b, blk) != (ssize_t)blk) return 2;
        }
        fsync(w);
        close(w);
        free(b);
    }
    fd = open(argv[1], O_RDONLY | O_DIRECT);
    pages = (gib << 30) / 4096;
    int shapes[][2] = {{1, 1}, {16, 8}, {16, 16}, {32, 8}, {32, 16}, {64, 16}, {128, 16}, {8, 8}, {4, 4}, {0, 8}, {0, 16}};
    int reps = 200;
    double *t = malloc(reps * sizeof(double));
    for (size_t s = 0; s < sizeof shapes / sizeof shapes[0]; s++) {
        int R = shapes[s][0], T = shapes[s][1];
        start(T);
        for (int r = 0; r < reps; r++) {
            t[r] = batch(R, T, s * 1000 + r);
            usleep(2000); // a token apart, roughly
        }
        stop(T);
        qsort(t, reps, sizeof(double), cmp);
        printf("%3d rows on %2d threads: median %6.0f us  p90 %6.0f  p99 %6.0f\n", R, T, t[reps / 2] * 1e6,
               t[reps * 9 / 10] * 1e6, t[reps * 99 / 100] * 1e6);
    }
    return 0;
}
