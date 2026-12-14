// docs/36. Build: cc -O2 -o xent tools/xcode_entropy.c -lm; run: ./xent ~/.zinc/models/experts.q4x [experts a layer]
// Code statistics of a Q4ZB experts file (version 1: BP3 gate_up, Q4 down): order-0 entropy,
// and order-0 entropy conditioned on the row's previous code (cheap context models).
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>

enum { L = 40, E = 256, H = 2048, I = 512, G = 128 };
static const size_t guTiles = 2 * I / 8, dnTiles = H / 8;
static const size_t guPl = guTiles * (H / G) * 384, guSc = guTiles * (H / G) * 8;
static const size_t dnDa = dnTiles * (I / G) * 512, dnSc = dnTiles * (I / G) * 8;
static size_t layerBytes(void) { return (size_t)E * (guPl + 2 * guSc + dnDa + 2 * dnSc); }

static double ent(const double *h, int n) {
    double t = 0, s = 0;
    for (int i = 0; i < n; i++) t += h[i];
    for (int i = 0; i < n; i++) if (h[i] > 0) s -= h[i] / t * log2(h[i] / t);
    return s;
}

int main(int argc, char **argv) {
    int fd = open(argv[1], O_RDONLY);
    struct stat st; fstat(fd, &st);
    const uint8_t *f = mmap(0, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    int layers[] = {0, 5, 10, 20, 30, 39}, ne = argc > 2 ? atoi(argv[2]) : 8;
    double g8[8] = {0}, d16[16] = {0}, gc[8][8] = {{0}}, dc[16][16] = {{0}}, sch[65536 / 256] = {0};
    for (int li = 0; li < 6; li++) {
        size_t lo = 4096 + layers[li] * layerBytes();
        double lg[8] = {0}, ld[16] = {0};
        for (int k = 0; k < ne; k++) {
            int e = (k * 37 + 11) % E;
            const uint8_t *gp = f + lo + (size_t)e * guPl;
            for (size_t t = 0; t < guPl / 384; t++) { // tile: 16 steps x 2 halves x 12 bytes
                const uint8_t *tl = gp + t * 384;
                for (int half = 0; half < 2; half++)
                    for (int lr = 0; lr < 4; lr++) {
                        int prev = 3;
                        for (int step = 0; step < 16; step++) {
                            const uint8_t *s = tl + step * 24 + half * 12;
                            for (int b = 0; b < 8; b++) {
                                int c = ((s[lr] >> b) & 1) | (((s[4 + lr] >> b) & 1) << 1) | (((s[8 + lr] >> b) & 1) << 2);
                                g8[c]++, lg[c]++, gc[prev][c]++, prev = c;
                            }
                        }
                    }
            }
            const uint16_t *gs = (const uint16_t *)(f + lo + E * guPl + (size_t)e * 2 * guSc);
            for (size_t i = 0; i < guSc; i++) sch[gs[i] >> 8]++;
            const uint8_t *dp = f + lo + E * (guPl + 2 * guSc) + (size_t)e * dnDa;
            for (size_t t = 0; t < dnDa / 512; t++) {
                const uint8_t *tl = dp + t * 512;
                for (int rr = 0; rr < 8; rr++) {
                    int prev = 7;
                    for (int step = 0; step < 16; step++)
                        for (int b = 0; b < 8; b++) {
                            int c = (tl[step * 32 + rr * 4 + b / 2] >> (4 * (b & 1))) & 15;
                            d16[c]++, ld[c]++, dc[prev][c]++, prev = c;
                        }
                }
            }
        }
        printf("layer %2d: gate_up H0 %.3f bits  down H0 %.3f bits\n", layers[li], ent(lg, 8), ent(ld, 16));
    }
    double hg = 0, tg = 0, hd = 0, td = 0;
    for (int p = 0; p < 8; p++) { double t = 0; for (int c = 0; c < 8; c++) t += gc[p][c]; hg += t * ent(gc[p], 8); tg += t; }
    for (int p = 0; p < 16; p++) { double t = 0; for (int c = 0; c < 16; c++) t += dc[p][c]; hd += t * ent(dc[p], 16); td += t; }
    printf("all: gate_up H0 %.3f, H(c|prev) %.3f of 3; down H0 %.3f, H(c|prev) %.3f of 4\n", ent(g8, 8), hg / tg, ent(d16, 16), hd / td);
    printf("gate_up code histogram:"); for (int c = 0; c < 8; c++) printf(" %.3f", g8[c] / tg); printf("\n");
    printf("down code histogram:"); for (int c = 0; c < 16; c++) printf(" %.3f", d16[c] / td); printf("\n");
    printf("gate_up scale high-byte H0 %.2f of 8\n", ent(sch, 256));
    return 0;
}
