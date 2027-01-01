/* gen_grown.h - the grown Carl compute model over the Latent
 * Space and the JEPA Layer (Prong 1 design Steps 3.4 and 3.5),
 * built 2027-01-01 on JD's word ("build the latent space and
 * the JEPA... using our mathematics library throughout").
 *
 * THE GEOMETRY (a released decision, JD's review): the grown
 * workspace is carried as a latent state vector h of dimension
 * GEN_GROWN_LATENT_DIM (2048). The spaces are shaped against it
 * so their counts are JD's exactly:
 *   Latent Space  A_L : 2048 x 2048 = 4,194,304. The learned
 *     dynamics of the latent state itself: the workspace's own
 *     transform, the part of the cycle machinery that read and
 *     merge do not cover (design Section 2).
 *   J-Space read  theta_C : 256 x 2048 = 524,288. Reads a
 *     context of dimension GEN_GROWN_CONTEXT_DIM (256) out of
 *     the latent state, as theta_C reads contexts out of the
 *     miniature's workspace.
 *   J-Space write theta_W : 2048 x 256 = 524,288. Writes the
 *     context back into the latent state, as theta_W merges
 *     staged contributions into the next workspace state.
 *     J-Space total: 1,048,576, read/write split kept as two
 *     named sub-blocks inside the space, per the design.
 *   JEPA Layer    J : 512 x 2048 = 1,048,576. Predicts the
 *     pooled sketch of the next latent state from the current
 *     one (below).
 * One cycle: ctx = theta_C h; u = A_L h; h' = u + theta_W ctx.
 * The cycle budget is bounded by GEN_GROWN_CYCLES_MAX; cycles
 * are counted in completed round trips, never wall-clock ticks
 * (design Section 4.2). The model's output is the final read,
 * y = theta_C h_final (256 values).
 *
 * THE JEPA TARGET AND METRIC (a released decision, JD's
 * review): the predicted next state is the pooled sketch of
 * the realized next latent state: GEN_GROWN_SKETCH_DIM (512)
 * values, each the mean of GEN_GROWN_POOL (4) consecutive
 * latent coordinates of h'. The grade of a transition is the
 * mean squared error between the JEPA prediction and the
 * realized sketch, in UDecimal arithmetic. Per transition the
 * cycle record carries the prediction digest, the realized
 * sketch digest, and the grade; the record digest composes
 * them in cycle order. Grading is a journal fact, not a state
 * change: it edits no weights. JEPA's own learning happens
 * only through the ordinary learn transaction below (design
 * Section 4.3), whose JEPA gradient is formed from the
 * prediction error with the realized sketch held constant
 * (the prediction head is gradient-detached from the trunk).
 *
 * THE MATHEMATICS (JD's constraint): every arithmetic
 * operation in this module's compute paths is performed by
 * the UDecimal C library (udecimal-runtime/c-lib) through its
 * public export surface and its runtime dispatch under AUTO:
 * matrix products are udec_matrix_matvec / matmul, elementwise
 * work is the udec_*_batch surface, scalars are udec_add /
 * udec_mul / udec_parse, and the grid boundary conversions
 * are the library's bit-exact binary-float converters at the
 * working width (udec_from_binary_float_bits /
 * udec_to_binary_float_bits at <1,6>; routing them through
 * the <2,2> converters would round every weight to four
 * decimal places, up to ten grid quanta, and is not done
 * anywhere in this module). No FP32 arithmetic loop exists in this
 * module: FP32 appears only as the grid's decode/apply form
 * at the Weight Storage Layer boundary (gen_gstate decode and
 * the V2 apply), which is the stored representation's own
 * machinery under Ruling G, exactly as the miniature's WSL
 * boundary works. The library has no transcendental
 * counterpart (no exp / tanh / sigmoid), so the grown paths
 * are linear: boundedness comes from the library's saturating
 * base-100 arithmetic itself. That gap is named in the build
 * report, not papered over.
 *
 * STORAGE: weights live in the caller's gen_gstate (the
 * GNCK3G grid, Ruling G). This module decodes a space's grid
 * block into a library matrix at create scope and, after a
 * learn transaction commits through gen_gstate_apply_space,
 * decodes it again, so the library view never drifts from the
 * stored state. Residuals are the grid state's ledger,
 * updated by the apply in the same call (design Section 4.4).
 *
 * THE HEMISPHERE EXTENSION (Prong 1 design Step 3.2, built
 * after the Step 4 closeout): gen_grown_extend_hemispheres
 * loads the two hemisphere spaces into their own arena, and
 * gen_grown_forward_full / gen_grown_learn_full run the
 * hemisphere-inclusive grown model. The original forward and
 * learn above are untouched: their code paths, digests, and
 * proofs stand exactly as the Latent + JEPA build and the
 * Step 4 closeout recorded them.
 *
 * Hemisphere geometry (a released decision, JD's review):
 * theta_L and theta_R are each a dense 256 x 2048 transform
 * (524,288 weights exactly, JD's count). Grounds: every
 * trained space in the grown model is a flat block at the
 * shared pitch 2048, and 524,288 is 256 rows at that pitch;
 * the staged width 256 is the miniature's workspace depth
 * GEN_D and the grown context width, the width the J-Space
 * read produces and the J-Space write consumes, so a staged
 * hemisphere output seats into the existing merge with no
 * new machinery; and the only thing that ever leaves a
 * miniature hemisphere is a pooled summary at its writers
 * (its token sequence and block chain are internal), so the
 * grown form keeps that interface (latent state in, staged
 * summary out) in dense form, the same move the Latent Space
 * made. The miniature's block chain at grown width does not
 * factor the count (8 blocks at width 256 with biases is
 * 1,052,672, twice the space), which is why the dense form
 * is the honest one.
 *
 * Hemisphere seating (design Section 4.1, in its order): per
 * cycle, each hemisphere stages its output from the current
 * latent state, staged_s = theta_s h; the merged context is
 * m = ctx + staged_L + staged_R, with ctx = theta_C h the
 * J-Space read; the J-Space write side merges both staged
 * outputs into the next latent state, h' = A_L h +
 * theta_W m; the read side reads the next cycle's context
 * from the new state; JEPA predicts and grades exactly as
 * in the original forward, detached from the trunk. The
 * trunk gradient reaches the hemispheres through the write
 * matrix and the merged context (the analytic gradient of
 * the linear chain, as in the original learn). The grown
 * paths stay linear: the library has no transcendental
 * family, and no local substitute is hand-rolled.
 *
 * ALLOCATION (JD's Allocation Discipline): all allocation
 * happens in gen_grown_create (the three library arenas, the
 * candidate float blocks) or at a function's declaration
 * scope; nothing is allocated per value or in a loop's
 * dynamic extent, directly or indirectly: every loop in this
 * module calls only allocation-free library and grid entry
 * points on storage acquired before the loop.
 */
#ifndef GEN_GROWN_H
#define GEN_GROWN_H

#include <stddef.h>
#include <stdint.h>

#include "gen_gstate.h"

#ifdef __cplusplus
extern "C" {
#endif

#define GEN_GROWN_LATENT_DIM 2048
#define GEN_GROWN_CONTEXT_DIM 256
#define GEN_GROWN_SKETCH_DIM 512
#define GEN_GROWN_POOL 4
#define GEN_GROWN_CYCLES_MAX 4

typedef struct gen_grown gen_grown;

/* Per-transition JEPA record and forward outcome. Grades are
 * reported as floats converted by the library from the exact
 * UDecimal grade values; the digests are over the library
 * value bytes of the prediction and the realized sketch. */
typedef struct gen_grown_forward_result {
	int cycles;
	float grade[GEN_GROWN_CYCLES_MAX];
	char pred_digest[GEN_GROWN_CYCLES_MAX][65];
	char realized_digest[GEN_GROWN_CYCLES_MAX][65];
	char record_digest[65];
	/* Timing Handshake execution metadata: recorded, and
	 * under the determinism contract never an input to any
	 * number above. */
	uint32_t threads_requested;
	uint32_t threads_effective;
} gen_grown_forward_result;

/* Learn outcome: trunk loss before and after the transaction
 * (library-converted floats of the exact UDecimal losses),
 * the JEPA grade mean over the pre-update forward's
 * transitions, and the V2 apply census summed over the four
 * grown spaces this module trains. */
typedef struct gen_grown_learn_result {
	float loss_pre;
	float loss_post;
	float jepa_grade_mean;
	uint64_t proposed_moved;
	uint64_t clamp_events;
	uint64_t sat_candidate;
	uint32_t threads_requested;
	uint32_t threads_effective;
} gen_grown_learn_result;

/* Create the grown compute model over the caller's grid state
 * (borrowed, not owned: the caller keeps the gen_gstate and
 * frees it after gen_grown_free). Runs library detection
 * (udec_init) and allocates the arenas at this scope, then
 * loads the Latent, JEPA, and J-Space matrices from the grid.
 * The Metacognate space is not loaded: its grown compute
 * waits on a library transcendental family (see the build
 * report). The hemispheres load through the extension below.
 * Returns NULL on any failure. */
gen_grown *gen_grown_create(gen_gstate *gs);
void gen_grown_free(gen_grown *gm);

/* Extend a created model with the two hemisphere spaces:
 * allocates the hemisphere arena and the two candidate blocks
 * at this scope and loads theta_L / theta_R from the grid.
 * Extends once: a second call on the same model fails.
 * Returns 0 on success. */
int gen_grown_extend_hemispheres(gen_grown *gm);

/* The forward: cycles round trips of the latent cycle from
 * h0 (GEN_GROWN_LATENT_DIM UDecimal<1,6> values, 8 bytes
 * each, library byte layout), writing the final latent state
 * to h_out and the output read to y_out (GEN_GROWN_CONTEXT_DIM
 * values); either output may be NULL. res (may be NULL)
 * receives the JEPA record. Returns 0 on success. */
int gen_grown_forward(gen_grown *gm, const uint8_t *h0, int cycles,
		      uint8_t *h_out, uint8_t *y_out,
		      gen_grown_forward_result *res);

/* One learn transaction: forward with the trace kept, the
 * analytic gradient of the trunk MSE loss (against target,
 * GEN_GROWN_CONTEXT_DIM values) plus the JEPA prediction
 * gradient, an SGD candidate per space formed entirely in
 * library arithmetic (candidate = W - lr * grad, lr parsed
 * from lr_text by the library), commit of every space through
 * the grid's V2 apply (rule and seed as in
 * gen_gstate_apply_space), and a reload of the library
 * matrices from the committed grid. res receives the
 * pre/post losses and the apply census. Returns 0 on
 * success; on failure the grid state is untouched (all
 * candidates are formed before any apply runs). */
int gen_grown_learn(gen_grown *gm, const uint8_t *h0,
		    const uint8_t *target, int cycles,
		    const char *lr_text, int rule, uint64_t seed,
		    gen_grown_learn_result *res);

/* The hemisphere-inclusive forward: the original cycle with
 * the hemisphere staging of the header's seating section.
 * Requires gen_grown_extend_hemispheres. Same input, output,
 * and JEPA record contract as gen_grown_forward. Returns 0
 * on success. */
int gen_grown_forward_full(gen_grown *gm, const uint8_t *h0,
			   int cycles, uint8_t *h_out,
			   uint8_t *y_out,
			   gen_grown_forward_result *res);

/* One hemisphere-inclusive learn transaction: the original
 * transaction's discipline (all candidates formed in library
 * arithmetic before any apply runs; on failure before the
 * commit phase the grid state is untouched), over the five
 * trained spaces (Left, Right, JEPA, J-Space, Latent),
 * committed in canonical space order through the grid's V2
 * apply. The Metacognate space is not trained (its grown
 * compute is not built). res receives the pre/post losses,
 * the JEPA grade mean, and the apply census summed over the
 * five spaces. Requires gen_grown_extend_hemispheres. */
int gen_grown_learn_full(gen_grown *gm, const uint8_t *h0,
			 const uint8_t *target, int cycles,
			 const char *lr_text, int rule,
			 uint64_t seed, gen_grown_learn_result *res);

/* Arena census for the budget record: capacity and used bytes
 * of the weights arena and of the scratch arena. */
uint64_t gen_grown_weights_arena_cap(const gen_grown *gm);
uint64_t gen_grown_weights_arena_used(const gen_grown *gm);
uint64_t gen_grown_scratch_arena_cap(const gen_grown *gm);
/* Capacity of the hemisphere extension arena (0 before the
 * extension runs). */
uint64_t gen_grown_hemi_arena_cap(const gen_grown *gm);


/* ---- Item 1 harness additions (run-crew code under
 * PROTOCOL-ITEM1.md; the tree's gen_grown is untouched) ---- */

/* Arm 1B switch: when set nonzero before create's loads and
 * left set, every decode of a space into the working model
 * (forward and candidate formation alike, including the
 * post-commit reload) uses the ledger rule of
 * gen_gstate_decode_space_ledger. Default off: Arm 1A, the
 * grown learn exactly as built. */
void gen_grown_set_ledger_read(gen_grown *gm, int on);

/* Reload every loaded matrix from the grid under the current
 * ledger switch (the same loads the learn finish performs). */
int gen_grown_reload(gen_grown *gm);

/* Per-space apply census of the most recent learn_full
 * transaction (proposed moved, clamp events, sat candidates
 * per space, canonical order). */
uint64_t gen_grown_last_moved(const gen_grown *gm, int space);
uint64_t gen_grown_last_clamp(const gen_grown *gm, int space);
uint64_t gen_grown_last_sat(const gen_grown *gm, int space);

/* Timing Handshake thread configuration (gen_th layer):
 * requested is what the caller asked for (0 = processor
 * count), effective the clamped value the executor uses.
 * Recorded in the result structs as metadata; it must not
 * move any number. Default 1 (the serial configuration). */
void gen_grown_set_threads(unsigned requested);
unsigned gen_grown_threads_requested(void);
unsigned gen_grown_threads_effective(void);

/* Forward-only validation: the hemisphere-inclusive forward
 * at cycles, then the trunk MSE against target computed in
 * library arithmetic exactly as the learn transaction
 * computes its pre loss. Requires the extension. */
int gen_grown_validate_full(gen_grown *gm, const uint8_t *h0,
			    int cycles, const uint8_t *target,
			    float *loss_out);

#ifdef __cplusplus
}
#endif
#endif
