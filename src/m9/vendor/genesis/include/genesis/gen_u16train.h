/* UDEC16-native training state (Experiment Cycle Item 4B).
 *
 * The persistent learning state of a model that lives natively in
 * UDEC16: per parameter family, the UDEC16 code stream (uint16 codes,
 * GEN_UDEC16_GROUP codes per group in the padded group layout, exactly
 * the GNCK2 payload layout) plus one fp32 group scale per group
 * (groups of 128 over each family's flat parameter array, V1 scale
 * semantics as in genesis/gen_udec16.h). There is no fp32 master copy
 * of the weights anywhere in this state. A gen_model appears only as
 * transient working storage: the state is decoded into it for forward
 * and gradient computation, and a candidate formed in that working
 * arithmetic is quantized back onto the grid by
 * gen_u16state_apply_update before it may become the state.
 *
 * Scale policy (declared in the Item 4B protocol, frozen before
 * training): group scales are computed once, at initialization, by
 * the canonical V1 quantization of the seeded initial weights, and
 * are never recomputed afterward. Updates change counts only.
 *
 * Update rules (the rounding happens exactly once, when a candidate
 * formed in the trainer's working arithmetic is quantized onto the
 * grid; the ideal count of element k in group g is
 * y = (w_k / sd_g) * 100 in fp32, mirroring the canonical count
 * formula with the group's stored scale):
 *   GEN_U16_RNE:   count = clamp(rintf(y), -9999, +9999), rintf in
 *                  the default rounding mode (round to nearest even).
 *   GEN_U16_STOCH: count = clamp(stoch_round(y), -9999, +9999) with
 *                  stoch_round the magnitude-rule stochastic rounding
 *                  of the attested draw contract, version 1: with
 *                  a = |y|, n = floor(a), f = a - n, the magnitude
 *                  rounds up to n + 1 exactly when the top 32 bits w
 *                  of draw(seed, identity) satisfy w < f * 2^32,
 *                  compared in long double; the sign of y is
 *                  reapplied. draw(seed, j) is the splitmix64
 *                  finalizer over seed + 0x9E3779B97F4A7C15 * (j + 1).
 *                  Saturation is applied after rounding, as in the
 *                  version 1 contract. The element identity is the
 *                  element's index in the canonical whole-model order
 *                  (families in enum order, index within family); the
 *                  seed is a declared per-transaction input. */
#ifndef GEN_U16TRAIN_H
#define GEN_U16TRAIN_H

#include <stddef.h>
#include <stdint.h>

#include "genesis/gen_genesis.h"
#include "genesis/gen_udec16.h"

#ifdef __cplusplus
extern "C" {
#endif

enum gen_u16_rule {
	GEN_U16_RNE = 0,
	GEN_U16_STOCH = 1
};

/* Per-transaction diagnostics from gen_u16state_apply_update. */
typedef struct gen_u16_diag {
	uint64_t proposed_moved;  /* candidate count != start count */
	uint64_t clamp_events;    /* |ideal count| beyond the cap, pre-clamp */
	uint64_t sat_candidate;   /* counts at +-9999 in the candidate */
	uint64_t zero_scale_groups;
} gen_u16_diag;

typedef struct gen_u16state gen_u16state;

gen_u16state *gen_u16state_create(void);
void gen_u16state_free(gen_u16state *s);

/* Set the state by the canonical V1 quantization of m (this is the
 * initialization step; it also fixes the group scales). */
void gen_u16state_init_from_model(gen_u16state *s, const gen_model *m);
void gen_u16state_init_from_model_headroom(gen_u16state *s, const gen_model *m,
                                           float headroom, float zero_floor);

/* Decode the state into m (the canonical decode, group by group). */
void gen_u16state_decode(const gen_u16state *s, gen_model *m);

/* Copy the whole state (counts and scales). */
void gen_u16state_copy(gen_u16state *dst, const gen_u16state *src);

/* Number of groups in one family's grid. */
int gen_u16state_groups(const gen_u16state *s, int family);

/* The family's stored scale for group g (0 when out of range). */
float gen_u16state_scale(const gen_u16state *s, int family, int g);

/* The signed count (-9999..+9999) of one element. */
int gen_u16state_count(const gen_u16state *s, int family, size_t k);

/* Persistent bytes of the state as held in memory: per family,
 * ngroups * (GEN_UDEC16_GROUP codes * 2 bytes + one fp32 scale). */
uint64_t gen_u16state_bytes(const gen_u16state *s);

/* SHA-256 hex digest (65 bytes incl. NUL) of the persistent state:
 * per family in enum order, the fp32 scales bytes followed by the
 * code stream bytes, in the stored (padded group) layout. */
void gen_u16state_digest(const gen_u16state *s, char out[65]);

/* Form the candidate state: for every element, quantize the working
 * candidate weight cand onto start's grid (start's stored scales)
 * under the given rule. seed is the declared draw seed (stochastic
 * rule only). diag may be NULL. cand receives the candidate counts
 * and a copy of start's scales; start is not modified. */
void gen_u16state_apply_update(const gen_u16state *start,
			       const gen_model *cand, int rule,
			       uint64_t seed, gen_u16state *cand_state,
			       gen_u16_diag *diag);

/* Load a GNCK2 checkpoint's stored codes and scales directly into the
 * state (no re-quantization). Staged: on failure s is unchanged.
 * Returns 0 on success; GNCK1 files are refused. */
int gen_u16state_load(gen_u16state *s, const char *path);

/* Write the state as a GNCK2 checkpoint, byte for byte the layout
 * gen_checkpoint_save_udec16 writes, taken from the state directly
 * (no fp32 model is involved). extra is appended verbatim, as in
 * GNCK1/GNCK2. Returns 0 on success. The save is transactional
 * (GZ-10), as in gen_checkpoint_save: a failed save leaves any
 * previous checkpoint at the path byte-identical. */
int gen_u16state_save(const gen_u16state *s, const void *extra,
		      size_t extra_len, const char *path);

#ifdef __cplusplus
}
#endif
#endif
