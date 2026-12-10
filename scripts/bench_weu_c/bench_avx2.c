/* WEU CPU decode bench, AVX2 int4 edition.
 * Scalar verdict (doc 10.24): int4 dense SLOWER than fp32 dense (82 vs 64 ms),
 * because the nibble unpack is pure scalar integer work in front of every FMA.
 * Here the unpack is vectorized: 8 packed bytes -> 16 ordered nibbles via
 * pshufb replicate + blend, then cvtepu8_epi32 + cvtdq2ps riding the FMA pipe.
 * Both the int4 dots (q,k) and the int4 down-accumulation use SIMD.
 * Geometry mirrors bench.c exactly (M 0.55B / L 1.11B, BLOCK=128, NT=8,
 * TOKENS=48, same fired-block seeds) so numbers are comparable.
 */
#include <immintrin.h>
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
    float *q, *k, *vd;           /* [hidden][dim] fp32 */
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
    return (float)((*s >> 8) & 0xFFFFFF) / 8388608.0f - 1.0f;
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

static inline float silu(float v) { return v / (1.0f + expf(-v)); }

/* 8 packed bytes -> 16 ordered nibbles (0..15). byte i = elements (2i low, 2i+1 high). */
static inline __m128i unpack16(const unsigned char *p) {
    __m128i b = _mm_loadl_epi64((const __m128i *)p);
    __m128i dup = _mm_shuffle_epi8(b, _mm_setr_epi8(0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7));
    __m128i lo = _mm_and_si128(dup, _mm_set1_epi8(0x0F));
    __m128i hi = _mm_and_si128(_mm_srli_epi16(dup, 4), _mm_set1_epi8(0x0F));
    /* blendv tests the MSB of each mask byte, so the selector must be 0x00/0xFF */
    const __m128i odd = _mm_setr_epi8(0,-1,0,-1,0,-1,0,-1,0,-1,0,-1,0,-1,0,-1);
    return _mm_blendv_epi8(lo, hi, odd);
}

static inline float hsum256(__m256 v) {
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 0x55));
    return _mm_cvtss_f32(h);
}

static inline float doti_avx2(const unsigned char *p, const float *x, int dim, float sc) {
    const __m256i eight = _mm256_set1_epi32(8);
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    int d = 0;
    for (; d + 16 <= dim; d += 16) {
        __m128i n = unpack16(p + (d >> 1));
        __m256 f0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(n), eight));
        __m256 f1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
            _mm256_cvtepu8_epi32(_mm_srli_si128(n, 8)), eight));
        a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x + d), a0);
        a1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x + d + 8), a1);
    }
    float s = hsum256(_mm256_add_ps(a0, a1));
    for (; d < dim; d += 2) {
        unsigned char b = p[d >> 1];
        s += (float)(((int)b & 15) - 8) * x[d];
        s += (float)(((int)b >> 4) - 8) * x[d + 1];
    }
    return s * sc;
}

static inline void axpyi_avx2(float *yy, const unsigned char *p, int dim, float hsc) {
    const __m256i eight = _mm256_set1_epi32(8);
    const __m256 hs = _mm256_set1_ps(hsc);
    int d = 0;
    for (; d + 16 <= dim; d += 16) {
        __m128i n = unpack16(p + (d >> 1));
        __m256 f0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(n), eight));
        __m256 f1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
            _mm256_cvtepu8_epi32(_mm_srli_si128(n, 8)), eight));
        __m256 y0 = _mm256_loadu_ps(yy + d);
        __m256 y1 = _mm256_loadu_ps(yy + d + 8);
        _mm256_storeu_ps(yy + d, _mm256_fmadd_ps(f0, hs, y0));
        _mm256_storeu_ps(yy + d + 8, _mm256_fmadd_ps(f1, hs, y1));
    }
    for (; d < dim; d += 2) {
        unsigned char b = p[d >> 1];
        yy[d] += hsc * (float)(((int)b & 15) - 8);
        yy[d + 1] += hsc * (float)(((int)b >> 4) - 8);
    }
}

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
    int BN = nh / BLOCK;
    for (int l = 0; l < nl; l++) {
        memset(y, 0, (size_t)NT * dim * 4);
        #pragma omp parallel num_threads(NT)
        {
            int tid = omp_get_thread_num();
            float *yy = y + (size_t)tid * dim;
            int b;
            #pragma omp for schedule(static)
            for (b = 0; b < BN; b += 1) {
                if (!fired || fired[(size_t)l * BN + b]) {
                    const unsigned char *q = L[l].q4 + (size_t)b * BLOCK * dim / 2;
                    const unsigned char *k = L[l].k4 + (size_t)b * BLOCK * dim / 2;
                    const unsigned char *v = L[l].v4 + (size_t)b * BLOCK * dim / 2;
                    for (int r = 0; r < BLOCK; r++) {
                        int row = b * BLOCK + r;
                        float g = silu(doti_avx2(q + (size_t)r * dim / 2, x, dim, L[l].sq[row]));
                        float h = g * doti_avx2(k + (size_t)r * dim / 2, x, dim, L[l].sk[row]);
                        axpyi_avx2(yy, v + (size_t)r * dim / 2, dim, h * L[l].sv[row]);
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

static int self_check(void) {
    int dim = 2048;
    unsigned st = 999u;
    float *x = malloc(dim * 4);
    float *w = malloc(dim * 4);
    unsigned char *p = malloc(dim / 2);
    float sc;
    for (int d = 0; d < dim; d++) x[d] = frand(&st) * 0.1f;
    for (int d = 0; d < dim; d++) w[d] = frand(&st) * 0.02f;
    quant_row(w, dim, p, &sc);
    float s0 = 0;
    for (int d = 0; d < dim; d += 2) {
        unsigned char b = p[d >> 1];
        s0 += (float)(((int)b & 15) - 8) * x[d];
        s0 += (float)(((int)b >> 4) - 8) * x[d + 1];
    }
    float ref = s0 * sc, got = doti_avx2(p, x, dim, sc);
    float *yy = calloc(dim, 4);
    float *yz = calloc(dim, 4);
    axpyi_avx2(yy, p, dim, 1.0f);
    for (int d = 0; d < dim; d += 2) {
        unsigned char b = p[d >> 1];
        yz[d] += (float)(((int)b & 15) - 8);
        yz[d + 1] += (float)(((int)b >> 4) - 8);
    }
    float maxe = 0;
    for (int d = 0; d < dim; d++) { float e = fabsf(yy[d] - yz[d]); if (e > maxe) maxe = e; }
    int ok = (fabsf(ref - got) < 1e-3f * fabsf(ref) + 1e-6f) && maxe < 1e-5f;
    printf("selfcheck dot ref=%.6f got=%.6f axpy_maxerr=%.2e %s\n", ref, got, maxe, ok ? "OK" : "FAIL");
    free(x); free(w); free(p); free(yy); free(yz);
    return ok;
}

int main(void) {
    if (!self_check()) return 1;
    int dims[2] = {2048, 2048}, nhs[2] = {5632, 5632}, nls[2] = {16, 32};
    const char *names[2] = {"M_0.55B", "L_1.11B"};
    omp_set_dynamic(0);
    for (int c = 0; c < 2; c++) {
        int dim = dims[c], nh = nhs[c], nl = nls[c], BN = nh / BLOCK;
        unsigned st = 12345u + (unsigned)c;
        Layer *L = calloc(nl, sizeof(Layer));
        size_t n = (size_t)nh * dim;
        for (int l = 0; l < nl; l++) {
            L[l].q = malloc(n * 4); L[l].k = malloc(n * 4); L[l].vd = malloc(n * 4);
            L[l].q4 = malloc(n / 2); L[l].k4 = malloc(n / 2); L[l].v4 = malloc(n / 2);
            L[l].sq = malloc(nh * 4); L[l].sk = malloc(nh * 4); L[l].sv = malloc(nh * 4);
            for (size_t i = 0; i < n; i++) {
                L[l].q[i] = frand(&st) * 0.02f;
                L[l].k[i] = frand(&st) * 0.02f;
                L[l].vd[i] = frand(&st) * 0.02f;
            }
            quant_all(&L[l], nh, dim);
        }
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
        printf("%s f32_dense=%.2f f32_s50=%.2f(%.3fx,%.1f%%) f32_s35=%.2f(%.3fx,%.1f%%) i4avx2_dense=%.2f i4avx2_s50=%.2f(%.3fx,%.1f%%)\n",
               names[c], a, b, a / b, (a / b) * 0.5 * 100, d, a / d, (a / d) * 0.35 * 100, e, f, e / f, (e / f) * 0.5 * 100);
        double g = measure(run_i4, L, nl, nh, dim, x0, y, xb, f35);
        printf("%s i4avx2_s35=%.2f(%.3fx) i4avx2_dense_vs_f32_dense=%.3fx\n", names[c], g, e / g, e / a);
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
