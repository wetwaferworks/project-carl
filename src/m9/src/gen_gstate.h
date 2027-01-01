/* gen_gstate.h - grown-configuration stored state, per space.
 *
 * The storage substrate for the grown Carl (Prong 1 design Step 3
 * foundation): one grid state per named space, at JD's confirmed
 * grown counts, decoupled from the miniature's family inventory.
 * The stored form is Ruling G throughout: groups of 128 weights,
 * uint16 codes in [-9999, +9999] offset form, one FP32 group scale
 * per group (the tree's canonical V1 quantization,
 * genesis/gen_udec16.h), scales fixed at initialization and never
 * recomputed. Residuals: one FP32 residual per weight, in count
 * units, persistent state carried in the checkpoint beside the
 * codes it belongs to (Prong 1 design Sections 4.4 and 5).
 *
 * Checkpoint format "GNCK3G": header, then per space in canonical
 * order: count, group count, scales, codes, residuals. Saves are
 * transactional (temporary file beside the destination, renamed
 * over it only on full success), as in GNCK1/GNCK2.
 *
 * Scope, stated plainly: this is stored state and its proofs
 * (counts, quantization toll, digests, save/load identity,
 * budgets). It is not a trained model: no grown forward, backward,
 * or learn path reads it yet. */
#ifndef GEN_GSTATE_H
#define GEN_GSTATE_H

#include <stddef.h>
#include <stdint.h>

#include "gen_spaces.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct gen_gstate gen_gstate;

/* Create the grown state. Fails (NULL) unless the six space
 * counts are exactly JD's confirmed grown counts summing to
 * 15,728,640. All allocation happens here, at init scope. */
gen_gstate *gen_gstate_create(void);
void gen_gstate_free(gen_gstate *gs);

/* Initialize every space by the canonical V1 quantization of a
 * deterministic seeded working block (splitmix64 RNG, Xavier
 * uniform at the declared bound), fixing the group scales.
 * Residuals start at zero. The working block is transient: it is
 * allocated and freed inside this call, at init scope. */
void gen_gstate_init_seeded(gen_gstate *gs, uint64_t seed, float bound);

/* Decode one space's weights into out (grown_count floats,
 * caller storage). */
void gen_gstate_decode_space(const gen_gstate *gs, int space, float *out);

/* SHA-256 hex digest of one space's stored bytes (scales then
 * codes), and of the whole state composed in canonical order. */
void gen_gstate_space_digest(const gen_gstate *gs, int space, char out[65]);
void gen_gstate_digest(const gen_gstate *gs, char out[65]);

/* Census of one space's stored codes at the saturation rails. */
uint64_t gen_gstate_saturated(const gen_gstate *gs, int space);

/* Stored byte census: codes, scales, residuals, and their total. */
uint64_t gen_gstate_codes_bytes(const gen_gstate *gs);
uint64_t gen_gstate_scales_bytes(const gen_gstate *gs);
uint64_t gen_gstate_residual_bytes(const gen_gstate *gs);

/* GNCK3G save/load. Returns 0 on success. Load is staged: on
 * failure the state is unchanged. */
int gen_gstate_save(const gen_gstate *gs, const char *path);
int gen_gstate_load(gen_gstate *gs, const char *path);

/* The learn transaction's commit step for one space, under
 * Update Contract V2 (the gen_u16train contract generalized to
 * the grown grid): the candidate working weights cand (floats,
 * grown_count of them) are quantized onto this space's stored
 * grid, anchored on the stored group scales (scales never move),
 * under rule GEN_U16_RNE or GEN_U16_STOCH with the attested
 * version-1 draw (element identity = the element's index in the
 * canonical whole-model order: grown counts of the preceding
 * spaces, then the index within this space). The space's
 * residual ledger is updated in the same call: residual[k] is
 * the ideal count on the stored grid minus the stored count,
 * in count units. diag (the gen_u16_diag census) may be NULL. */
void gen_gstate_apply_space(gen_gstate *gs, int space,
			    const float *cand, int rule, uint64_t seed,
			    gen_u16_diag *diag);

/* Residual ledger census for one space: the largest absolute
 * residual (count units), the number of nonzero residuals, and
 * one residual read back by index. */
float gen_gstate_residual_max_abs(const gen_gstate *gs, int space);
uint64_t gen_gstate_residual_nonzero(const gen_gstate *gs, int space);
float gen_gstate_residual_at(const gen_gstate *gs, int space,
			     uint32_t idx);


/* ---- Item 1 harness additions (run-crew code under
 * PROTOCOL-ITEM1.md; the tree's gen_gstate is untouched) ---- */

/* Decode one space with the Arm 1B ledger rule: when
 * use_ledger is nonzero, out[k] = (count_k + residual_k) x
 * (scale_group / 100); when zero, identical to
 * gen_gstate_decode_space. */
void gen_gstate_decode_space_ledger(const gen_gstate *gs, int space,
				    float *out, int use_ledger);

/* Census helpers for the run manifest and the harness gate. */
uint64_t gen_gstate_zero_scale_groups(const gen_gstate *gs, int space);
float gen_gstate_group_scale(const gen_gstate *gs, int space,
			     uint32_t group);
int gen_gstate_count_at(const gen_gstate *gs, int space, uint32_t idx);

#ifdef __cplusplus
}
#endif
#endif
