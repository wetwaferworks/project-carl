/* UDEC16 with fp32 group scales: the Experiment Cycle Item 3 weight
 * representation for Genesis checkpoints ("GNCK2").
 *
 * Semantics mirror the canonical UDEC16 grouped quantization
 * (nanotensor tools/plusone/u_dec.h, udec16_quant_row) exactly, with
 * one change: the scale slot. Canon stores one binary16 scale per
 * group of 128 weights; this module stores the fp32 ideal scale
 * itself (s = max|w| / 99.99f, or 1 when the group is all zero).
 * Counts, grouping, clamping, padding and decode are unchanged:
 *   code_k = clamp(rintf((w_k / sd) * 100), -9999, +9999) + 9999
 *   w'_k   = (code_k - 9999) * (sd / 100)
 * where sd is the stored scale. A group whose scale underflows to
 * zero stores scale 0 and every code the zero code, as canon does.
 *
 * The fp32 scale is the Item 1 scale battery's winning variant
 * (16.25 bits per weight against binary16's 16.125), adopted at
 * Item 3 by JD's amendment of 2026-12-26. Canonical reference:
 * u_dec.h md5 144dc27e5e4bb8140684e30a6d195198. */
#ifndef GEN_UDEC16_H
#define GEN_UDEC16_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GEN_UDEC16_HMAX 9999
#define GEN_UDEC16_GROUP 128

/* Number of groups in a row of cols weights. */
int gen_udec16_groups(int cols);

/* Quantize one row of cols fp32 weights. codes receives
 * GEN_UDEC16_GROUP uint16 little-endian codes per group (a short
 * last group is padded with the zero code); scales receives one
 * fp32 scale per group. Caller provides both buffers. */
void gen_udec16_quant_row(const float *w, int cols, uint8_t *codes, float *scales);

/* Decode one row written by gen_udec16_quant_row back to fp32. */
void gen_udec16_decode_row(const uint8_t *codes, const float *scales, int cols, float *out);

#ifdef __cplusplus
}
#endif
#endif
