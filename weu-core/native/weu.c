/* weu.c - WEU CPU kernels. See weu.h for layout conventions.
 * Two int4 paths: AVX2 (nibble unpack on the vector unit) and a portable
 * scalar fallback. OpenMP is optional: without _OPENMP everything runs
 * single-threaded and only scratch slice 0 is used.
 */
#include "weu.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(_MSC_VER)
#include <intrin.h>
#define WEU_INLINE __forceinline
#else
#include <immintrin.h>
#define WEU_INLINE static inline __attribute__((always_inline))
#endif

#if defined(__AVX2__) || (defined(_MSC_VER) && (defined(__AVX2__) || defined(WEU_FORCE_AVX2)))
#define WEU_HAVE_AVX2 1
#else
#define WEU_HAVE_AVX2 0
#endif

WEU_INLINE float silu(float v) { return v / (1.0f + expf(-v)); }

/* ---- fp32 dot: 4 accumulators so the FMA chains stay independent ---- */
static float dotf(const float *a, const float *x, int dim) {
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

/* ---- scalar int4 dot + axpy (fallback path) ---- */
static float doti_scalar(const unsigned char *p, const float *x, int dim, float sc) {
    float s0 = 0, s1 = 0;
    for (int d = 0; d < dim; d += 2) {
        unsigned char b = p[d >> 1];
        s0 += (float)(((int)b & 15) - 8) * x[d];
        s1 += (float)(((int)b >> 4) - 8) * x[d + 1];
    }
    return (s0 + s1) * sc;
}

static void axpyi_scalar(float *yy, const unsigned char *p, int dim, float hsc) {
    for (int d = 0; d < dim; d += 2) {
        unsigned char b = p[d >> 1];
        yy[d] += hsc * (float)(((int)b & 15) - 8);
        yy[d + 1] += hsc * (float)(((int)b >> 4) - 8);
    }
}

#if WEU_HAVE_AVX2
/* 8 packed bytes -> 16 ordered nibbles (0..15): byte i = element 2i (low),
 * element 2i+1 (high). Replicate each byte, take low nibble on even slots and
 * high nibble on odd slots. blendv selects on the mask byte's MSB, hence 0xFF. */
WEU_INLINE __m128i unpack16(const unsigned char *p) {
    __m128i b = _mm_loadl_epi64((const __m128i *)p);
    __m128i dup = _mm_shuffle_epi8(b, _mm_setr_epi8(0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7));
    __m128i lo = _mm_and_si128(dup, _mm_set1_epi8(0x0F));
    __m128i hi = _mm_and_si128(_mm_srli_epi16(dup, 4), _mm_set1_epi8(0x0F));
    const __m128i odd = _mm_setr_epi8(0,-1,0,-1,0,-1,0,-1,0,-1,0,-1,0,-1,0,-1);
    return _mm_blendv_epi8(lo, hi, odd);
}

WEU_INLINE float hsum256(__m256 v) {
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 0x55));
    return _mm_cvtss_f32(h);
}

static float doti_avx2(const unsigned char *p, const float *x, int dim, float sc) {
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
    if (d < dim) s += doti_scalar(p + (d >> 1), x + d, dim - d, 1.0f);
    return s * sc;
}

static void axpyi_avx2(float *yy, const unsigned char *p, int dim, float hsc) {
    const __m256i eight = _mm256_set1_epi32(8);
    const __m256 hs = _mm256_set1_ps(hsc);
    int d = 0;
    for (; d + 16 <= dim; d += 16) {
        __m128i n = unpack16(p + (d >> 1));
        __m256 f0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(n), eight));
        __m256 f1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
            _mm256_cvtepu8_epi32(_mm_srli_si128(n, 8)), eight));
        _mm256_storeu_ps(yy + d, _mm256_fmadd_ps(f0, hs, _mm256_loadu_ps(yy + d)));
        _mm256_storeu_ps(yy + d + 8, _mm256_fmadd_ps(f1, hs, _mm256_loadu_ps(yy + d + 8)));
    }
    if (d < dim) axpyi_scalar(yy + d, p + (d >> 1), dim - d, hsc);
}
#endif /* WEU_HAVE_AVX2 */

WEU_INLINE float doti(const unsigned char *p, const float *x, int dim, float sc) {
#if WEU_HAVE_AVX2
    return doti_avx2(p, x, dim, sc);
#else
    return doti_scalar(p, x, dim, sc);
#endif
}

WEU_INLINE void axpyi(float *yy, const unsigned char *p, int dim, float hsc) {
#if WEU_HAVE_AVX2
    axpyi_avx2(yy, p, dim, hsc);
#else
    axpyi_scalar(yy, p, dim, hsc);
#endif
}

/* reduce the per-thread slices into y = x + sum(slices) */
static void reduce(float *y, float *scratch, const float *x, int dim, int threads) {
    for (int d = 0; d < dim; d++) {
        float t = 0;
        for (int t2 = 0; t2 < threads; t2++) t += scratch[(size_t)t2 * dim + d];
        y[d] = x[d] + t;
    }
}

static int nthreads_eff(int threads) {
    if (threads <= 0) return 1;
#ifdef _OPENMP
    return threads;
#else
    (void)threads;
    return 1;
#endif
}

WEU_API int weu_ffn_f32(const float *q, const float *k, const float *v,
                        const float *x, float *y, float *scratch,
                        int dim, int nh, int block, int threads,
                        const unsigned char *fired) {
    if (!q || !k || !v || !x || !y || !scratch || dim <= 0 || nh <= 0 || block <= 0)
        return -1;
    if (nh % block != 0) return -2;
    int nt = nthreads_eff(threads);
    int nb = nh / block;
#ifdef _OPENMP
#pragma omp parallel num_threads(nt)
    {
        int tid = omp_get_thread_num();
        float *yy = scratch + (size_t)tid * dim;
        memset(yy, 0, (size_t)dim * sizeof(float));
        int b;
#pragma omp for schedule(static)
        for (b = 0; b < nb; b++) {
            if (fired && !fired[b]) continue;
#else
    {
        int tid = 0;
        float *yy = scratch;
        memset(yy, 0, (size_t)dim * sizeof(float));
        int b;
        for (b = 0; b < nb; b++) {
            if (fired && !fired[b]) continue;
#endif
            const float *qb = q + (size_t)b * block * dim;
            const float *kb = k + (size_t)b * block * dim;
            const float *vb = v + (size_t)b * block * dim;
            for (int r = 0; r < block; r++) {
                float g = silu(dotf(qb + (size_t)r * dim, x, dim));
                float h = g * dotf(kb + (size_t)r * dim, x, dim);
                const float *vr = vb + (size_t)r * dim;
                for (int d = 0; d < dim; d++) yy[d] += h * vr[d];
            }
        }
    }
    reduce(y, scratch, x, dim, nt);
    return 0;
}

WEU_API int weu_ffn_i4(const unsigned char *q4, const unsigned char *k4,
                       const unsigned char *v4,
                       const float *sq, const float *sk, const float *sv,
                       const float *x, float *y, float *scratch,
                       int dim, int nh, int block, int threads,
                       const unsigned char *fired) {
    if (!q4 || !k4 || !v4 || !sq || !sk || !sv || !x || !y || !scratch) return -1;
    if (dim <= 0 || nh <= 0 || block <= 0 || nh % block != 0) return -2;
    int nt = nthreads_eff(threads);
    int nb = nh / block;
    size_t rd = (size_t)dim / 2; /* packed bytes per row */
#ifdef _OPENMP
#pragma omp parallel num_threads(nt)
    {
        int tid = omp_get_thread_num();
        float *yy = scratch + (size_t)tid * dim;
        memset(yy, 0, (size_t)dim * sizeof(float));
        int b;
#pragma omp for schedule(static)
        for (b = 0; b < nb; b++) {
            if (fired && !fired[b]) continue;
#else
    {
        int tid = 0;
        float *yy = scratch;
        memset(yy, 0, (size_t)dim * sizeof(float));
        for (int b = 0; b < nb; b++) {
            if (fired && !fired[b]) continue;
#endif
            const unsigned char *qb = q4 + (size_t)b * block * rd;
            const unsigned char *kb = k4 + (size_t)b * block * rd;
            const unsigned char *vb = v4 + (size_t)b * block * rd;
            const float *sqb = sq + (size_t)b * block;
            const float *skb = sk + (size_t)b * block;
            const float *svb = sv + (size_t)b * block;
            for (int r = 0; r < block; r++) {
                float g = silu(doti(qb + (size_t)r * rd, x, dim, sqb[r]));
                float h = g * doti(kb + (size_t)r * rd, x, dim, skb[r]);
                axpyi(yy, vb + (size_t)r * rd, dim, h * svb[r]);
            }
        }
    }
    reduce(y, scratch, x, dim, nt);
    return 0;
}

WEU_API void weu_quantize_i4(const float *w, unsigned char *p, float *s,
                             int nh, int dim) {
    for (int r = 0; r < nh; r++) {
        const float *wr = w + (size_t)r * dim;
        unsigned char *pr = p + (size_t)r * (dim / 2);
        float mx = 0;
        for (int d = 0; d < dim; d++) { float t = fabsf(wr[d]); if (t > mx) mx = t; }
        float sc = mx / 7.0f + 1e-8f;
        if (s) s[r] = sc;
        float inv = 1.0f / sc;
        for (int d = 0; d + 1 < dim; d += 2) {
            int a = (int)lroundf(wr[d] * inv) + 8;     if (a < 0) a = 0; if (a > 15) a = 15;
            int b = (int)lroundf(wr[d + 1] * inv) + 8; if (b < 0) b = 0; if (b > 15) b = 15;
            pr[d >> 1] = (unsigned char)(a | (b << 4));
        }
        if (dim % 2) { /* odd dim: last element in low nibble of trailing byte */
            int a = (int)lroundf(wr[dim - 1] * inv) + 8; if (a < 0) a = 0; if (a > 15) a = 15;
            pr[(dim - 1) >> 1] = (unsigned char)((pr[(dim - 1) >> 1] & 0xF0) | a);
        }
    }
}
