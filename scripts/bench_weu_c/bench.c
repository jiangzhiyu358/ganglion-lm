/* WEU CPU decode bench, C/OpenMP edition: after removing the interpreter tax,
 * does block emission still convert saved bytes (and saved unpack work) into
 * time? Mirrors bench_weu_cpu.py geometry: SwiGLU FFN stack, B=1 GEMV,
 * BLOCK=128 rows, down stored [hidden, dim] so fired rows are contiguous and
 * skipped bytes are never touched.
 *
 * Arms per size:
 *   f32_dense  : fp32 dots, all blocks        (memory-bound floor)
 *   f32_s50/35 : fp32 dots, fired blocks only (operator, fp32)
 *   i4_dense   : int4 unpack-in-register dots, all blocks
 *   i4_s50/35  : int4, fired blocks only
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>
#include <omp.h>

#define BLOCK 128
#define NT 8
#define TOKENS 48

typedef struct {
    float *q, *k, *vd;           /* [hidden][dim] fp32; vd = down rows */
    unsigned char *q4, *k4, *v4; /* [hidden][dim/2] packed int4 */
    float *sq, *sk, *sv;         /* per-row scales */
} Layer;

static double now_ms(void) {
    LARGE_INTEGER f, t;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart * 1000.0 / f.QuadPart;
}

static float frand(unsigned *s) {
    *s = *s * 1103515245u + 12345u;
    return (float)((*s >> 8) & 0xFFFFFF) / 8388608.0f - 1.0f; /* [-1,1) */
}

static void init_layer(Layer *L, int nh, int dim, unsigned *st) {
    size_t n = (size_t)nh * dim;
    L->q = malloc(n * 4);
    L->k = malloc(n * 4);
    L->vd = malloc(n * 4);
    L->q4 = malloc(n / 2);
    L->k4 = malloc(n / 2);
    L->v4 = malloc(n / 2);
    L->sq = malloc(nh * 4);
    L->sk = malloc(nh * 4);
    L->sv = malloc(nh * 4);
    for (size_t i = 0; i < n; i++) {
        L->q[i] = frand(st) * 0.02f;
        L->k[i] = frand(st) * 0.02f;
        L->vd[i] = frand(st) * 0.02f;
    }
    for (int r = 0; r < nh; r++) {
        float mx = 0;
        size_t b = (size_t)r * dim;
        for (int d = 0; d < dim; d++) {
            float t;
            t = fabsf(L->q[b + d]); if (t > mx) mx = t;
            t = fabsf(L->k[b + d]); if (t > mx) mx = t;
            t = fabsf(L->vd[b + d]); if (t > mx) mx = t;
        }
        (void)mx; /* per-matrix scales done in quant_all */
    }
}

static void quant_row(const float *w, int dim, unsigned char *p, float *sc) {
    float mx = 0;
    for (int d = 0; d < dim; d++) { float t = fabsf(w[d]); if (t > mx) mx = t; }
    float s = mx / 7.0f + 1e-8f;
    *sc = s;
    float inv = 1.0f / s;
    for (int d = 0; d < dim; d += 2) {
        int a = (int)lroundf(w[d] * inv) + 8;     if (a < 0) a = 0; if (a > 15) a = 15;
        int b = (int)lroundf(w[d + 1] * inv) + 8; if (b < 0) b = 0; if (b > 15) b = 15;
        p[d >> 1] = (unsigned char)(a | (b << 4));
    }
}

static void quant_all(Layer *L, int nh, int dim) {
    for (int r = 0; r < nh; r++) {
        quant_row(L->q + (size_t)r * dim, dim, L->q4 + (size_t)r * dim / 2, &L->sq[r]);
        quant_row(L->k + (size_t)r * dim, dim, L->k4 + (size_t)r * dim / 2, &L->sk[r]);
        quant_row(L->vd + (size_t)r * dim, dim, L->v4 + (size_t)r * dim / 2, &L->sv[r]);
    }
}

static inline float dotf(const float *a, const float *x, int dim) {
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int d = 0;
    for (; d + 4 <= dim; d += 4) {
        s0 += a[d] * x[d];
        s1 += a[d + 1] * x[d + 1];
        s2 += a[d + 2] * x[d + 2];
        s3 += a[d + 3] * x[d + 3];
    }
    for (; d < dim; d++) s0 += a[d] * x[d];
    return (s0 + s1) + (s2 + s3);
}

/* unpack int4 nibble pair and dot against fp32 activation */
static inline float doti(const unsigned char *p, const float *x, int dim, float sc) {
    float s0 = 0, s1 = 0;
    for (int d = 0; d < dim; d += 2) {
        unsigned char b = p[d >> 1];
        s0 += (float)(((int)b & 15) - 8) * x[d];
        s1 += (float)(((int)b >> 4) - 8) * x[d + 1];
    }
    return (s0 + s1) * sc;
}

static inline float silu(float v) { return v / (1.0f + expf(-v)); }

/* fired: block-length 0/1 map, NULL => all blocks. y: NT*dim scratch, x updated in place. */
static void run_f32(Layer *L, int nl, int nh, int dim, float *x, float *y,
                    const unsigned char *fired) {
    for (int l = 0; l < nl; l++) {
        memset(y, 0, (size_t)NT * dim * 4);
        #pragma omp parallel num_threads(NT)
        {
            int tid = omp_get_thread_num();
            float *yy = y + (size_t)tid * dim;
            int b;
            #pragma omp for schedule(static)
            for (b = 0; b < nh / BLOCK; b += 1) {
                if (!fired || fired[b]) {
                    const float *q = L[l].q + (size_t)b * BLOCK * dim;
                    const float *k = L[l].k + (size_t)b * BLOCK * dim;
                    const float *vd = L[l].vd + (size_t)b * BLOCK * dim;
                    for (int r = 0; r < BLOCK; r++) {
                        float g = silu(dotf(q + (size_t)r * dim, x, dim));
                        float h = g * dotf(k + (size_t)r * dim, x, dim);
                        const float *v = vd + (size_t)r * dim;
                        for (int d = 0; d < dim; d++) yy[d] += h * v[d];
                    }
                }
            }
        }
        for (int d = 0; d < dim; d++) {
            float t = 0;
            for (int t2 = 0; t2 < NT; t2++) t += y[(size_t)t2 * dim + d];
            x[d] += t;
        }
    }
}

static void run_i4(Layer *L, int nl, int nh, int dim, float *x, float *y,
                   const unsigned char *fired) {
    for (int l = 0; l < nl; l++) {
        memset(y, 0, (size_t)NT * dim * 4);
        #pragma omp parallel num_threads(NT)
        {
            int tid = omp_get_thread_num();
            float *yy = y + (size_t)tid * dim;
            int b;
            #pragma omp for schedule(static)
            for (b = 0; b < nh / BLOCK; b += 1) {
                if (!fired || fired[b]) {
                    const unsigned char *q = L[l].q4 + (size_t)b * BLOCK * dim / 2;
                    const unsigned char *k = L[l].k4 + (size_t)b * BLOCK * dim / 2;
                    const unsigned char *v = L[l].v4 + (size_t)b * BLOCK * dim / 2;
                    for (int r = 0; r < BLOCK; r++) {
                        float g = silu(doti(q + (size_t)r * dim / 2, x, dim, L[l].sq[b * BLOCK + r]));
                        float h = g * doti(k + (size_t)r * dim / 2, x, dim, L[l].sk[b * BLOCK + r]);
                        float sc = L[l].sv[b * BLOCK + r];
                        const unsigned char *vr = v + (size_t)r * dim / 2;
                        for (int d = 0; d < dim; d += 2) {
                            unsigned char pk = vr[d >> 1];
                            yy[d] += h * (float)(((int)pk & 15) - 8) * sc;
                            yy[d + 1] += h * (float)(((int)pk >> 4) - 8) * sc;
                        }
                    }
                }
            }
        }
        for (int d = 0; d < dim; d++) {
            float t = 0;
            for (int t2 = 0; t2 < NT; t2++) t += y[(size_t)t2 * dim + d];
            x[d] += t;
        }
    }
}

static double measure(void (*fn)(Layer *, int, int, int, float *, float *, const unsigned char *),
                      Layer *L, int nl, int nh, int dim, const float *x0, float *y,
                      float *xbak, const unsigned char *fired) {
    double best = 1e18;
    for (int it = 0; it < TOKENS; it++) {
        memcpy(xbak, x0, (size_t)dim * 4);
        double t0 = now_ms();
        fn(L, nl, nh, dim, xbak, y, fired);
        double dt = now_ms() - t0;
        if (dt < best) best = dt;
    }
    return best;
}

int main(void) {
    int dims[2] = {2048, 2048}, nhs[2] = {5632, 5632}, nls[2] = {16, 32};
    const char *names[2] = {"M_0.55B", "L_1.11B"};
    omp_set_dynamic(0);
    for (int c = 0; c < 2; c++) {
        int dim = dims[c], nh = nhs[c], nl = nls[c], BN = nh / BLOCK;
        unsigned st = 12345u + (unsigned)c;
        Layer *L = calloc(nl, sizeof(Layer));
        for (int l = 0; l < nl; l++) { init_layer(&L[l], nh, dim, &st); quant_all(&L[l], nh, dim); }
        float *x0 = malloc((size_t)dim * 4), *y = malloc((size_t)NT * dim * 4),
              *xb = malloc((size_t)dim * 4);
        for (int d = 0; d < dim; d++) x0[d] = frand(&st) * 0.1f;
        unsigned char *f50 = calloc(nl * BN, 1), *f35 = calloc(nl * BN, 1);
        for (int l = 0; l < nl; l++) {
            int perm[64], i, j, t;
            for (i = 0; i < BN; i++) perm[i] = i;
            for (i = BN - 1; i > 0; i--) { j = (int)(frand(&st) * 0.5f * (i + 1)) + (i + 1) / 2; if (j > i) j = i; t = perm[i]; perm[i] = perm[j]; perm[j] = t; }
            for (i = 0; i < (int)(BN * 0.5f + 0.5f); i++) f50[(size_t)l * BN + perm[i]] = 1;
            for (i = 0; i < (int)(BN * 0.35f + 0.5f); i++) f35[(size_t)l * BN + perm[i]] = 1;
        }
        double a = measure(run_f32, L, nl, nh, dim, x0, y, xb, NULL);
        double b = measure(run_f32, L, nl, nh, dim, x0, y, xb, f50);
        double d = measure(run_f32, L, nl, nh, dim, x0, y, xb, f35);
        double e = measure(run_i4, L, nl, nh, dim, x0, y, xb, NULL);
        double f = measure(run_i4, L, nl, nh, dim, x0, y, xb, f50);
        printf("%s f32_dense=%.2f f32_s50=%.2f(%.3fx,%.1f%%) f32_s35=%.2f(%.3fx,%.1f%%) i4_dense=%.2f i4_s50=%.2f(%.3fx,%.1f%%)\n",
               names[c], a, b, a / b, (a / b) * 0.5 * 100, d, a / d, (a / d) * 0.35 * 100, e, f, e / f, (e / f) * 0.5 * 100);
        double g = measure(run_i4, L, nl, nh, dim, x0, y, xb, f35);
        printf("%s i4_s35=%.2f(%.3fx)\n", names[c], g, e / g);
        fflush(stdout);
        free(f50); free(f35); free(x0); free(y); free(xb);
        for (int l = 0; l < nl; l++) {
            free(L[l].q); free(L[l].k); free(L[l].vd);
            free(L[l].q4); free(L[l].k4); free(L[l].v4);
            free(L[l].sq); free(L[l].sk); free(L[l].sv);
        }
        free(L);
    }
    return 0;
}
