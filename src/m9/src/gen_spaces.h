/* gen_spaces.h - the six-space layout of the grown Carl (Prong 1
 * design, PRONG1-GROWN-CARL-DESIGN.md), miniature floor first.
 *
 * The six named weight spaces of JD's confirmed configuration, in
 * canonical order: Left Hemisphere, Right Hemisphere, JEPA Layer,
 * J-Space, Latent Space, Metacognate. Today's miniature is a
 * degenerate configuration of this layout: the hemispheres are
 * theta_L and theta_R, the J-Space is theta_C (read) plus theta_W
 * (write), the Metacognate is theta_A (adapter) plus theta_MCORE,
 * and the JEPA Layer and Latent Space carry zero parameters at
 * miniature scale (their ancestors are functional, not weighted).
 *
 * The Weight Storage Layer (WSL) below is the only module that
 * knows the stored byte form of a weight. Under Ruling G (Elfie's
 * coordinator decision 2027-01-01, flagged for JD's review) the
 * backend is gen_u16state generalized: the GNCK2 group grid,
 * Update Contract V2, group scales fixed at init. Everything above
 * the WSL speaks in decoded working values and candidate updates.
 *
 * Residuals: one float per weight, in count units, owned by the
 * WSL and updated in the same apply call as the weights it belongs
 * to. The residual records the sub-count remainder the grid's
 * rounding produced (ideal count minus stored count). Residual
 * state is WSL state: it moves with its weights and is digested
 * with them. */
#ifndef GEN_SPACES_H
#define GEN_SPACES_H

#include <stddef.h>
#include <stdint.h>

#include "genesis/gen_genesis.h"
#include "genesis/gen_u16train.h"

#ifdef __cplusplus
extern "C" {
#endif

enum gen_space {
	GEN_SPACE_LEFT = 0,
	GEN_SPACE_RIGHT,
	GEN_SPACE_JEPA,
	GEN_SPACE_JSPACE,
	GEN_SPACE_LATENT,
	GEN_SPACE_METACOGNATE,
	GEN_SPACE_COUNT
};

typedef struct gen_space_desc {
	const char *name;
	uint32_t grown_count;     /* JD's confirmed counts */
	uint32_t miniature_count; /* today's degenerate configuration */
} gen_space_desc;

const gen_space_desc *gen_space_lookup(int space);
uint64_t gen_space_total_grown(void);     /* 15,728,640 */
uint64_t gen_space_total_miniature(void); /* 595,712 */

/* Family membership: the gen families that make up a space, in
 * family enum order. Returns the membership count (0 for the two
 * spaces that are new as weights), or -1 for an invalid space. */
int gen_space_family_count(int space);
int gen_space_family_at(int space, int k);

/* SHA-256 hex digest of one space's decoded weights in a model:
 * the member families' raw bytes, hashed in family enum order.
 * An empty space digests as the SHA-256 of the empty input. */
void gen_space_model_digest(const gen_model *m, int space, char out[65]);

/* Whole-model digest composed from the six per-space digests in
 * canonical space order (the space digests are the input bytes). */
void gen_space_composed_digest(const gen_model *m, char out[65]);

/* ---- the Weight Storage Layer (Ruling G backend) ---- */
typedef struct gen_wsl gen_wsl;

/* Create at init scope: owns the grid state, a candidate scratch
 * state, and the residual ledger (one float per miniature weight).
 * All allocation happens here, never per value or in a loop. */
gen_wsl *gen_wsl_create(void);
void gen_wsl_free(gen_wsl *w);

/* Set the stored state by the canonical V1 quantization of m;
 * this also fixes the group scales. Residuals reset to zero. */
void gen_wsl_init_from_model(gen_wsl *w, const gen_model *m);

/* Decode the stored state into m: the whole model, or one space's
 * families only (the rest of m is left as the caller set it). */
void gen_wsl_decode(const gen_wsl *w, gen_model *m);
void gen_wsl_decode_space(const gen_wsl *w, int space, gen_model *m);

/* The learn transaction's commit step, per space or whole model:
 * the candidate working model is quantized onto the stored grid
 * under Update Contract V2 (rule GEN_U16_RNE or GEN_U16_STOCH,
 * seed the declared draw seed for the stochastic rule), the
 * stored state is replaced by the candidate state, and the
 * residual ledger is updated in the same call. diag may be NULL. */
void gen_wsl_apply(gen_wsl *w, const gen_model *cand, int rule,
		   uint64_t seed, gen_u16_diag *diag);

/* SHA-256 hex digest of one space's stored state: per member
 * family, the group scale bytes followed by the count stream, in
 * family enum order, taken through the state's own accessors. */
void gen_wsl_space_digest(const gen_wsl *w, int space, char out[65]);

/* Checkpoint save/load of the stored state (GNCK2 layout, byte for
 * byte what gen_u16state_save writes). Returns 0 on success. */
int gen_wsl_save(const gen_wsl *w, const void *extra, size_t extra_len,
		 const char *path);
int gen_wsl_load(gen_wsl *w, const char *path);

/* Residual ledger census: the largest absolute residual (count
 * units) and the number of nonzero residuals. */
float gen_wsl_residual_max_abs(const gen_wsl *w);
uint64_t gen_wsl_residual_nonzero(const gen_wsl *w);

/* Read-only access to the underlying grid state (the state's own
 * accessors remain the way to read counts and scales). */
const gen_u16state *gen_wsl_state(const gen_wsl *w);

#ifdef __cplusplus
}
#endif
#endif
