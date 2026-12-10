/* weu.h - WEU (Weight Emission Unit) CPU kernels.
 *
 * One-layer SwiGLU FFN with per-block emission: a discrete gate decides
 * which contiguous row-blocks of the weight matrices participate for the
 * current token; skipped blocks' bytes are never touched. This is the
 * decode-time "bandwidth knob": firing ratio rho directly converts to
 * memory traffic (and time, when bandwidth-bound).
 *
 * Layout conventions (row-major, C order):
 *   q, k, v : [nh, dim] fp32.  v is the DOWN matrix stored as rows over
 *               hidden units: y[d] = x[d] + sum_r h[r] * v[r*dim + d].
 *   int4    : packed [nh, dim/2] uint8, low nibble = even column,
 *             high nibble = odd column, symmetric zero-point 8,
 *             per-row fp32 scale s[r] (weu_quantize_i4 produces these).
 *   fired   : [nh/block] uint8 map, 1 = block fires. NULL = all fire.
 *
 * All functions are pure C89-compatible + OpenMP 2.0 (MSVC-safe).
 */
#ifndef WEU_H
#define WEU_H

#ifdef _MSC_VER
#define WEU_API __declspec(dllexport)
#else
#define WEU_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* out = x + SwiGLU_emit(x).
 * scratch: caller-provided, threads*dim floats, zeroed internally.
 * returns 0 on success, negative on bad args. */
WEU_API int weu_ffn_f32(const float *q, const float *k, const float *v,
                        const float *x, float *y, float *scratch,
                        int dim, int nh, int block, int threads,
                        const unsigned char *fired);

WEU_API int weu_ffn_i4(const unsigned char *q4, const unsigned char *k4,
                       const unsigned char *v4,
                       const float *sq, const float *sk, const float *sv,
                       const float *x, float *y, float *scratch,
                       int dim, int nh, int block, int threads,
                       const unsigned char *fired);

/* Symmetric per-row int4 quantization. w,p,s as above; s may be NULL. */
WEU_API void weu_quantize_i4(const float *w, unsigned char *p, float *s,
                             int nh, int dim);

#ifdef __cplusplus
}
#endif

#endif /* WEU_H */
