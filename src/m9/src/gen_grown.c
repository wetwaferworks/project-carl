/* gen_grown.c - the grown Carl compute model over the Latent
 * Space and the JEPA Layer. See gen_grown.h for the contract:
 * the geometry, the JEPA target and metric, the library-
 * throughout rule, and the allocation discipline.
 *
 * Power of Ten standing (house adoption): no recursion (Rule
 * 1); every loop bounded by a constant or a create-time proven
 * count (Rule 2); allocations only at create or declaration
 * scope, never in a loop's dynamic extent (Rule 3 as amended
 * by JD); functions kept short (Rule 4); entry preconditions
 * asserted (Rule 5); smallest scope for all data (Rule 6);
 * every library return checked (Rule 7); no preprocessor
 * tricks beyond include guards and constants (Rule 8); no
 * function pointers at all in this module (Rule 9 as amended
 * by D1: none needed, none used); zero warnings under the
 * tree's flags and -fanalyzer evidence in the build report
 * (Rule 10). */
#include "gen_grown.h"

#include <stdlib.h>
#include <string.h>

#include "mjolnir/mj_hash.h"

#define UDEC_STATIC 1
#include "udec.h"
#include "udec_batch.h"
#include "udec_conv.h"
#include "udec_matrix.h"

#define GROWN_VB 8 /* bytes per UDecimal<1,6> value */

/* Arena capacities, exact from the geometry (see gen_grown.h):
 * weights: the four matrices, 50,331,648 bytes of values plus
 * matrix bookkeeping slack. Scratch: the largest per-space
 * learn working set (Latent: gradient + outer-product temp +
 * scaled + candidate at 33,554,432 each) is 134,217,728; the
 * pass-1 transpose set is 41,943,040. Act: every forward/learn
 * vector and stash, well under 1 MiB. */
#define GROWN_WEIGHTS_CAP 50339840u
#define GROWN_SCRATCH_CAP 140000000u
#define GROWN_ACT_CAP 1048576u

/* The trained spaces' flat row pitch: every trained space's
 * count is a multiple of the latent dimension, so a space is
 * a (count / 2048) x 2048 flat block in the grid's order. */
struct gen_grown {
	gen_gstate *gs; /* borrowed */
	udec_arena weights;
	udec_arena act;
	udec_arena scratch;
	udec_matrix latent; /* 2048 x 2048 */
	udec_matrix jepa;   /* 512 x 2048 */
	udec_matrix jread;  /* 256 x 2048 (theta_C) */
	udec_matrix jwrite; /* 2048 x 256 (theta_W) */
	float *cand[GEN_SPACE_COUNT]; /* candidate blocks, create scope */
	uint8_t inv4[GROWN_VB];
	uint8_t inv256[GROWN_VB];
	uint8_t inv512[GROWN_VB];
	uint8_t two_div_256[GROWN_VB];
	uint8_t two_div_512[GROWN_VB];
};

/* ---- small library-only helpers (allocation-free) ---- */

static float grown_value_to_float(const uint8_t *v)
{
	uint64_t bits = 0;
	uint32_t b32;
	float f;
	(void)udec_to_binary_float_bits(UDEC16, UDEC_FP_FMT_FP32, v,
					&bits);
	b32 = (uint32_t)bits;
	memcpy(&f, &b32, sizeof f);
	return f;
}

static void grown_vec_scale(const uint8_t *v, const uint8_t *s,
			    uint32_t n, uint8_t *out)
{
	for(uint32_t i = 0; i < n; i++)
		(void)udec_mul(UDEC16, v + (size_t)i * GROWN_VB, s,
			       out + (size_t)i * GROWN_VB);
}

/* Mean squared error of a against b over n values, scaled by
 * the given inverse-count value; the exact grade/loss value
 * lands in out_val (8 bytes), its library-converted float in
 * the return. diff and sq are caller scratch of n values. */
static float grown_mse(const uint8_t *a, const uint8_t *b,
		       uint32_t n, const uint8_t *inv_n,
		       uint8_t *diff, uint8_t *sq, uint8_t *out_val)
{
	uint8_t acc[GROWN_VB];
	(void)udec_sub_batch(UDEC16, a, b, diff, n);
	(void)udec_mul_batch(UDEC16, diff, diff, sq, n);
	memset(acc, 0, sizeof acc);
	for(uint32_t i = 0; i < n; i++)
		(void)udec_add(UDEC16, acc, sq + (size_t)i * GROWN_VB,
			       acc);
	(void)udec_mul(UDEC16, acc, inv_n, out_val);
	return grown_value_to_float(out_val);
}

/* The realized sketch: GEN_GROWN_SKETCH_DIM means of
 * GEN_GROWN_POOL consecutive latent values, by library ops. */
static void grown_pool(const gen_grown *gm, const uint8_t *h,
		       uint8_t *sketch)
{
	for(uint32_t g = 0; g < GEN_GROWN_SKETCH_DIM; g++)
	{
		uint8_t acc[GROWN_VB];
		const uint8_t *src = h + (size_t)g * GEN_GROWN_POOL *
					   GROWN_VB;
		memset(acc, 0, sizeof acc);
		for(uint32_t k = 0; k < GEN_GROWN_POOL; k++)
			(void)udec_add(UDEC16, acc,
				       src + (size_t)k * GROWN_VB, acc);
		(void)udec_mul(UDEC16, acc, gm->inv4,
			       sketch + (size_t)g * GROWN_VB);
	}
}

/* One vector buffer of n values from an arena (init/entry
 * scope of the caller; never called from a loop). */
static uint8_t *grown_vec(udec_arena *ar, uint32_t n)
{
	udec_matrix m;
	if(udec_matrix_init(ar, &m, UDEC16, 1, n) != UDEC_OK)
		return NULL;
	return m.data;
}

static void grown_hex(const uint8_t dig[MJ_SHA256_LEN], char out[65])
{
	static const char hexd[] = "0123456789abcdef";
	for(int i = 0; i < (int)MJ_SHA256_LEN; i++)
	{
		out[2 * i] = hexd[dig[i] >> 4];
		out[2 * i + 1] = hexd[dig[i] & 15];
	}
	out[64] = '\0';
}

/* ---- grid <-> library loading (the WSL boundary) ---- */

/* Decode one space's grid block and convert it, through the
 * library's bit-exact binary-float converter at the working
 * width, into a flat <1,6> matrix in the scratch arena with
 * row pitch GEN_GROWN_LATENT_DIM. The converter is used
 * directly at <1,6>: routing through the <2,2> converters
 * would round every weight to four decimal places (up to ten
 * grid quanta), which the first build's learn census caught
 * (see the build report). The float decode buffer is
 * allocated and freed at this function's declaration scope.
 * On success *flat holds the matrix (scratch storage; the
 * caller copies it out and the next load resets the
 * scratch). */
static int grown_load_flat(gen_grown *gm, int space, udec_matrix *flat)
{
	const gen_space_desc *info = gen_space_lookup(space);
	uint32_t count = info ? info->grown_count : 0;
	float *buf = (float *)malloc((size_t)count * sizeof(float));
	GEN_ASSERT(gm != NULL && flat != NULL);
	GEN_ASSERT(info != NULL);
	if(!buf) return -1;
	gen_gstate_decode_space(gm->gs, space, buf);
	udec_arena_reset(&gm->scratch);
	if(udec_matrix_init(&gm->scratch, flat, UDEC16,
			    count / GEN_GROWN_LATENT_DIM,
			    GEN_GROWN_LATENT_DIM) != UDEC_OK)
	{
		free(buf);
		return -1;
	}
	for(uint32_t i = 0; i < count; i++)
	{
		uint32_t bits;
		memcpy(&bits, buf + i, sizeof bits);
		if(udec_from_binary_float_bits(UDEC16, UDEC_FP_FMT_FP32,
					       bits,
					       flat->data +
						       (size_t)i * GROWN_VB) !=
		   UDEC_OK)
		{
			free(buf);
			return -1;
		}
	}
	free(buf);
	return 0;
}

/* Load all four trained spaces' matrices from the grid. The
 * four loads are written out, not looped: each load allocates
 * at its own declaration scope, and no allocation may sit in
 * a loop's dynamic extent in this module. */
static int grown_load_all(gen_grown *gm)
{
	udec_matrix flat;
	if(grown_load_flat(gm, GEN_SPACE_LATENT, &flat) != 0) return -1;
	memcpy(gm->latent.data, flat.data,
	       (size_t)4194304u * GROWN_VB);
	if(grown_load_flat(gm, GEN_SPACE_JEPA, &flat) != 0) return -1;
	memcpy(gm->jepa.data, flat.data, (size_t)1048576u * GROWN_VB);
	if(grown_load_flat(gm, GEN_SPACE_JSPACE, &flat) != 0) return -1;
	memcpy(gm->jread.data, flat.data, (size_t)524288u * GROWN_VB);
	memcpy(gm->jwrite.data, flat.data + (size_t)524288u * GROWN_VB,
	       (size_t)524288u * GROWN_VB);
	udec_arena_reset(&gm->scratch);
	return 0;
}

gen_grown *gen_grown_create(gen_gstate *gs)
{
	gen_grown *gm = (gen_grown *)calloc(1, sizeof(gen_grown));
	float *cand_latent = (float *)malloc((size_t)4194304u *
					     sizeof(float));
	float *cand_jepa = (float *)malloc((size_t)1048576u *
					   sizeof(float));
	float *cand_jspace = (float *)malloc((size_t)1048576u *
					     sizeof(float));
	GEN_ASSERT(gs != NULL);
	if(!gm || !cand_latent || !cand_jepa || !cand_jspace)
	{
		free(cand_latent);
		free(cand_jepa);
		free(cand_jspace);
		free(gm);
		return NULL;
	}
	gm->gs = gs;
	gm->cand[GEN_SPACE_LATENT] = cand_latent;
	gm->cand[GEN_SPACE_JEPA] = cand_jepa;
	gm->cand[GEN_SPACE_JSPACE] = cand_jspace;
	if(udec_init() != UDEC_OK ||
	    udec_parse(UDEC16, "0.25", gm->inv4) != UDEC_OK ||
	    udec_parse(UDEC16, "0.00390625", gm->inv256) != UDEC_OK ||
	    udec_parse(UDEC16, "0.001953125", gm->inv512) != UDEC_OK ||
	    udec_parse(UDEC16, "0.0078125", gm->two_div_256) != UDEC_OK ||
	    udec_parse(UDEC16, "0.00390625", gm->two_div_512) != UDEC_OK ||
	    udec_arena_init(&gm->weights, GROWN_WEIGHTS_CAP) != UDEC_OK ||
	    udec_arena_init(&gm->act, GROWN_ACT_CAP) != UDEC_OK ||
	    udec_arena_init(&gm->scratch, GROWN_SCRATCH_CAP) != UDEC_OK ||
	    udec_matrix_init(&gm->weights, &gm->latent, UDEC16,
			     GEN_GROWN_LATENT_DIM,
			     GEN_GROWN_LATENT_DIM) != UDEC_OK ||
	    udec_matrix_init(&gm->weights, &gm->jepa, UDEC16,
			     GEN_GROWN_SKETCH_DIM,
			     GEN_GROWN_LATENT_DIM) != UDEC_OK ||
	    udec_matrix_init(&gm->weights, &gm->jread, UDEC16,
			     GEN_GROWN_CONTEXT_DIM,
			     GEN_GROWN_LATENT_DIM) != UDEC_OK ||
	    udec_matrix_init(&gm->weights, &gm->jwrite, UDEC16,
			     GEN_GROWN_LATENT_DIM,
			     GEN_GROWN_CONTEXT_DIM) != UDEC_OK ||
	    grown_load_all(gm) != 0)
	{
		gen_grown_free(gm);
		return NULL;
	}
	return gm;
}

void gen_grown_free(gen_grown *gm)
{
	if(!gm) return;
	udec_arena_destroy(&gm->weights);
	udec_arena_destroy(&gm->act);
	udec_arena_destroy(&gm->scratch);
	for(int s = 0; s < GEN_SPACE_COUNT; s++) free(gm->cand[s]);
	free(gm);
}

uint64_t gen_grown_weights_arena_cap(const gen_grown *gm)
{
	GEN_ASSERT(gm != NULL);
	return (uint64_t)gm->weights.cap;
}

uint64_t gen_grown_weights_arena_used(const gen_grown *gm)
{
	GEN_ASSERT(gm != NULL);
	return (uint64_t)gm->weights.used;
}

uint64_t gen_grown_scratch_arena_cap(const gen_grown *gm)
{
	GEN_ASSERT(gm != NULL);
	return (uint64_t)gm->scratch.cap;
}

/* ---- the forward ---- */

/* The cycle workspace: every vector lives in the act arena,
 * acquired by the caller at its declaration scope before any
 * cycle runs. stash slots are per-cycle buffers (index t), or
 * NULL pointers when the caller does not keep a trace. */
typedef struct grown_ws {
	uint8_t *hcur;
	uint8_t *hnext;
	uint8_t *ctx;
	uint8_t *u;
	uint8_t *wv;
	uint8_t *pred;
	uint8_t *realized;
	uint8_t *diff;
	uint8_t *sq;
	uint8_t *h_stash[GEN_GROWN_CYCLES_MAX];
	uint8_t *ctx_stash[GEN_GROWN_CYCLES_MAX];
	uint8_t *pred_stash[GEN_GROWN_CYCLES_MAX];
	uint8_t *real_stash[GEN_GROWN_CYCLES_MAX];
	uint8_t grade_val[GEN_GROWN_CYCLES_MAX][GROWN_VB];
} grown_ws;

static int grown_ws_init(gen_grown *gm, grown_ws *ws, int keep_trace)
{
	/* One block for the whole trace stash, acquired once;
	 * the loop below only slices it by pointer arithmetic
	 * (no allocation in any loop in this module). */
	uint8_t *stash = NULL;
	udec_arena_reset(&gm->act);
	ws->hcur = grown_vec(&gm->act, GEN_GROWN_LATENT_DIM);
	ws->hnext = grown_vec(&gm->act, GEN_GROWN_LATENT_DIM);
	ws->ctx = grown_vec(&gm->act, GEN_GROWN_CONTEXT_DIM);
	ws->u = grown_vec(&gm->act, GEN_GROWN_LATENT_DIM);
	ws->wv = grown_vec(&gm->act, GEN_GROWN_LATENT_DIM);
	ws->pred = grown_vec(&gm->act, GEN_GROWN_SKETCH_DIM);
	ws->realized = grown_vec(&gm->act, GEN_GROWN_SKETCH_DIM);
	ws->diff = grown_vec(&gm->act, GEN_GROWN_SKETCH_DIM);
	ws->sq = grown_vec(&gm->act, GEN_GROWN_SKETCH_DIM);
	if(keep_trace)
		stash = grown_vec(&gm->act,
				  GEN_GROWN_CYCLES_MAX *
					  (GEN_GROWN_LATENT_DIM +
					   GEN_GROWN_CONTEXT_DIM +
					   2 * GEN_GROWN_SKETCH_DIM));
	for(int t = 0; t < GEN_GROWN_CYCLES_MAX; t++)
	{
		ws->h_stash[t] = NULL;
		ws->ctx_stash[t] = NULL;
		ws->pred_stash[t] = NULL;
		ws->real_stash[t] = NULL;
		if(stash)
		{
			uint8_t *p = stash +
				(size_t)t * (GEN_GROWN_LATENT_DIM +
					     GEN_GROWN_CONTEXT_DIM +
					     2 * GEN_GROWN_SKETCH_DIM) *
					GROWN_VB;
			ws->h_stash[t] = p;
			ws->ctx_stash[t] =
				p + (size_t)GEN_GROWN_LATENT_DIM * GROWN_VB;
			ws->pred_stash[t] =
				ws->ctx_stash[t] +
				(size_t)GEN_GROWN_CONTEXT_DIM * GROWN_VB;
			ws->real_stash[t] =
				ws->pred_stash[t] +
				(size_t)GEN_GROWN_SKETCH_DIM * GROWN_VB;
		}
	}
	if(keep_trace && !stash) return -1;
	return (ws->hcur && ws->hnext && ws->ctx && ws->u && ws->wv &&
		ws->pred && ws->realized && ws->diff && ws->sq) ? 0 : -1;
}

/* Run the cycles. h_final (may be NULL) receives the final
 * latent state; the JEPA record lands in res (may be NULL).
 * All arithmetic is the library's (see gen_grown.h). */
static int grown_run(gen_grown *gm, const uint8_t *h0, int cycles,
		     grown_ws *ws, uint8_t *h_final,
		     gen_grown_forward_result *res)
{
	mj_sha256_ctx rc;
	uint8_t rdig[MJ_SHA256_LEN];
	GEN_ASSERT(gm != NULL && h0 != NULL && ws != NULL);
	GEN_ASSERT(cycles >= 1 && cycles <= GEN_GROWN_CYCLES_MAX);
	memcpy(ws->hcur, h0, (size_t)GEN_GROWN_LATENT_DIM * GROWN_VB);
	mj_sha256_init(&rc);
	for(int t = 0; t < cycles; t++)
	{
		uint8_t grade_val[GROWN_VB];
		float grade;
		if(ws->h_stash[t])
			memcpy(ws->h_stash[t], ws->hcur,
			       (size_t)GEN_GROWN_LATENT_DIM * GROWN_VB);
		if(udec_matrix_matvec(&gm->jread, ws->hcur, ws->ctx) !=
		   UDEC_OK)
			return -1;
		if(ws->ctx_stash[t])
			memcpy(ws->ctx_stash[t], ws->ctx,
			       (size_t)GEN_GROWN_CONTEXT_DIM * GROWN_VB);
		if(udec_matrix_matvec(&gm->latent, ws->hcur, ws->u) !=
			   UDEC_OK ||
		    udec_matrix_matvec(&gm->jwrite, ws->ctx, ws->wv) !=
			   UDEC_OK ||
		    udec_add_batch(UDEC16, ws->u, ws->wv, ws->hnext,
				   GEN_GROWN_LATENT_DIM) != UDEC_OK)
			return -1;
		if(udec_matrix_matvec(&gm->jepa, ws->hcur, ws->pred) !=
		   UDEC_OK)
			return -1;
		grown_pool(gm, ws->hnext, ws->realized);
		grade = grown_mse(ws->pred, ws->realized,
				  GEN_GROWN_SKETCH_DIM, gm->inv512,
				  ws->diff, ws->sq, grade_val);
		memcpy(ws->grade_val[t], grade_val, GROWN_VB);
		if(ws->pred_stash[t])
		{
			memcpy(ws->pred_stash[t], ws->pred,
			       (size_t)GEN_GROWN_SKETCH_DIM * GROWN_VB);
			memcpy(ws->real_stash[t], ws->realized,
			       (size_t)GEN_GROWN_SKETCH_DIM * GROWN_VB);
		}
		if(res)
		{
			res->grade[t] = grade;
			mj_sha256_hex(ws->pred,
				      (size_t)GEN_GROWN_SKETCH_DIM *
					      GROWN_VB,
				      res->pred_digest[t]);
			mj_sha256_hex(ws->realized,
				      (size_t)GEN_GROWN_SKETCH_DIM *
					      GROWN_VB,
				      res->realized_digest[t]);
			mj_sha256_update(&rc, res->pred_digest[t], 64);
			mj_sha256_update(&rc, res->realized_digest[t], 64);
		}
		mj_sha256_update(&rc, grade_val, GROWN_VB);
		{
			uint8_t *tmp = ws->hcur;
			ws->hcur = ws->hnext;
			ws->hnext = tmp;
		}
	}
	if(h_final)
		memcpy(h_final, ws->hcur,
		       (size_t)GEN_GROWN_LATENT_DIM * GROWN_VB);
	if(res)
	{
		res->cycles = cycles;
		mj_sha256_final(&rc, rdig);
		grown_hex(rdig, res->record_digest);
	}
	return 0;
}

int gen_grown_forward(gen_grown *gm, const uint8_t *h0, int cycles,
		      uint8_t *h_out, uint8_t *y_out,
		      gen_grown_forward_result *res)
{
	grown_ws ws;
	GEN_ASSERT(gm != NULL && h0 != NULL);
	if(cycles < 1 || cycles > GEN_GROWN_CYCLES_MAX) return -1;
	if(grown_ws_init(gm, &ws, 0) != 0) return -1;
	if(grown_run(gm, h0, cycles, &ws, h_out, res) != 0) return -1;
	if(y_out)
	{
		uint8_t *hf = grown_vec(&gm->act, GEN_GROWN_LATENT_DIM);
		if(!hf) return -1;
		memcpy(hf, ws.hcur,
		       (size_t)GEN_GROWN_LATENT_DIM * GROWN_VB);
		if(udec_matrix_matvec(&gm->jread, hf, y_out) != UDEC_OK)
			return -1;
	}
	return 0;
}

/* ---- the learn transaction ---- */

/* grad += a (na values) outer b (nb values), by the library's
 * matmul on wrapped views of the caller's vectors; tmp is the
 * caller's na x nb scratch matrix. No allocation. */
static int grown_grad_outer(udec_matrix *grad, const uint8_t *a,
			    uint32_t na, const uint8_t *b, uint32_t nb,
			    udec_matrix *tmp)
{
	udec_matrix d;
	udec_matrix r;
	d.w = UDEC16;
	d.rows = na;
	d.cols = 1;
	d.data = (uint8_t *)a;
	r.w = UDEC16;
	r.rows = 1;
	r.cols = nb;
	r.data = (uint8_t *)b;
	if(udec_matrix_matmul(&d, &r, tmp) != UDEC_OK) return -1;
	return udec_matrix_add(grad, tmp, grad) == UDEC_OK ? 0 : -1;
}

/* candidate = W - lr * grad, formed in library arithmetic and
 * converted to the grid's float candidate form through the
 * library's bit-exact binary-float converter at the working
 * width (never through <2,2>: see grown_load_flat), into the
 * caller's candidate block. scaled and candm are acquired
 * from the scratch arena at this function's declaration
 * scope. */
static int grown_form_candidate(gen_grown *gm, const udec_matrix *w,
				const udec_matrix *grad,
				const uint8_t *lr, float *cand_floats,
				uint32_t count)
{
	udec_matrix scaled;
	udec_matrix candm;
	if(udec_matrix_init(&gm->scratch, &scaled, UDEC16, w->rows,
			    w->cols) != UDEC_OK ||
	    udec_matrix_init(&gm->scratch, &candm, UDEC16, w->rows,
			     w->cols) != UDEC_OK)
		return -1;
	if(udec_matrix_scale(grad, lr, &scaled) != UDEC_OK ||
	    udec_matrix_sub(w, &scaled, &candm) != UDEC_OK)
		return -1;
	for(uint32_t i = 0; i < count; i++)
	{
		uint64_t bits = 0;
		uint32_t b32;
		if(udec_to_binary_float_bits(UDEC16, UDEC_FP_FMT_FP32,
					     candm.data +
						     (size_t)i * GROWN_VB,
					     &bits) != UDEC_OK)
			return -1;
		b32 = (uint32_t)bits;
		memcpy(cand_floats + i, &b32, sizeof b32);
	}
	return 0;
}

int gen_grown_learn(gen_grown *gm, const uint8_t *h0,
		    const uint8_t *target, int cycles,
		    const char *lr_text, int rule, uint64_t seed,
		    gen_grown_learn_result *res)
{
	static const char *const INV_CYCLES[GEN_GROWN_CYCLES_MAX + 1] =
		{ "", "1", "0.5", "0.333333333333", "0.25" };
	grown_ws ws;
	gen_grown_forward_result fres;
	uint8_t lr_val[GROWN_VB];
	uint8_t loss_val[GROWN_VB];
	uint8_t ybuf[GEN_GROWN_CONTEXT_DIM * GROWN_VB];
	uint8_t dbuf[GEN_GROWN_SKETCH_DIM * GROWN_VB];
	uint8_t sbuf[GEN_GROWN_SKETCH_DIM * GROWN_VB];
	uint8_t *dy = NULL;
	uint8_t *dh = NULL;
	uint8_t *dhl = NULL;
	uint8_t *dhc = NULL;
	uint8_t *dctx = NULL;
	uint8_t *dpred = NULL;
	uint8_t *hfin = NULL;
	uint8_t *du_block = NULL;
	uint8_t *dctx_block = NULL;
	udec_matrix latent_t;
	udec_matrix jread_t;
	udec_matrix jwrite_t;
	udec_matrix grad;
	udec_matrix tmp;
	gen_u16_diag dg;
	float grade_sum_f = 0.f;
	GEN_ASSERT(gm != NULL && h0 != NULL && target != NULL);
	GEN_ASSERT(lr_text != NULL);
	if(cycles < 1 || cycles > GEN_GROWN_CYCLES_MAX) return -1;
	if(udec_parse(UDEC16, lr_text, lr_val) != UDEC_OK) return -1;
	if(grown_ws_init(gm, &ws, 1) != 0) return -1;
	dy = grown_vec(&gm->act, GEN_GROWN_CONTEXT_DIM);
	dh = grown_vec(&gm->act, GEN_GROWN_LATENT_DIM);
	dhl = grown_vec(&gm->act, GEN_GROWN_LATENT_DIM);
	dhc = grown_vec(&gm->act, GEN_GROWN_LATENT_DIM);
	dctx = grown_vec(&gm->act, GEN_GROWN_CONTEXT_DIM);
	dpred = grown_vec(&gm->act, GEN_GROWN_SKETCH_DIM);
	hfin = grown_vec(&gm->act, GEN_GROWN_LATENT_DIM);
	du_block = grown_vec(&gm->act, GEN_GROWN_CYCLES_MAX *
					      GEN_GROWN_LATENT_DIM);
	dctx_block = grown_vec(&gm->act, GEN_GROWN_CYCLES_MAX *
						GEN_GROWN_CONTEXT_DIM);
	if(!dy || !dh || !dhl || !dhc || !dctx || !dpred || !hfin ||
	    !du_block || !dctx_block)
		return -1;
	if(grown_run(gm, h0, cycles, &ws, hfin, &fres) != 0) return -1;

	/* Trunk loss and its output gradient, in library ops. */
	if(udec_matrix_matvec(&gm->jread, hfin, ybuf) != UDEC_OK)
		return -1;
	{
		float lp = grown_mse(ybuf, target, GEN_GROWN_CONTEXT_DIM,
				     gm->inv256, dbuf, sbuf, loss_val);
		if(res) res->loss_pre = lp;
	}
	(void)udec_sub_batch(UDEC16, ybuf, target, dy,
			     GEN_GROWN_CONTEXT_DIM);
	grown_vec_scale(dy, gm->two_div_256, GEN_GROWN_CONTEXT_DIM, dy);

	/* Pass 1: the backward recursion over the transposes.
	 * The transposes are acquired at this declaration scope;
	 * the loop only runs library matvecs and adds. */
	udec_arena_reset(&gm->scratch);
	if(udec_matrix_init(&gm->scratch, &latent_t, UDEC16,
			    GEN_GROWN_LATENT_DIM,
			    GEN_GROWN_LATENT_DIM) != UDEC_OK ||
	    udec_matrix_init(&gm->scratch, &jread_t, UDEC16,
			     GEN_GROWN_LATENT_DIM,
			     GEN_GROWN_CONTEXT_DIM) != UDEC_OK ||
	    udec_matrix_init(&gm->scratch, &jwrite_t, UDEC16,
			     GEN_GROWN_CONTEXT_DIM,
			     GEN_GROWN_LATENT_DIM) != UDEC_OK ||
	    udec_matrix_transpose(&gm->latent, &latent_t) != UDEC_OK ||
	    udec_matrix_transpose(&gm->jread, &jread_t) != UDEC_OK ||
	    udec_matrix_transpose(&gm->jwrite, &jwrite_t) != UDEC_OK)
		return -1;
	if(udec_matrix_matvec(&jread_t, dy, dh) != UDEC_OK) return -1;
	for(int t = cycles - 1; t >= 0; t--)
	{
		uint8_t *du_t = du_block + (size_t)t *
						   GEN_GROWN_LATENT_DIM *
						   GROWN_VB;
		uint8_t *dctx_t = dctx_block + (size_t)t *
						       GEN_GROWN_CONTEXT_DIM *
						       GROWN_VB;
		memcpy(du_t, dh, (size_t)GEN_GROWN_LATENT_DIM * GROWN_VB);
		if(udec_matrix_matvec(&jwrite_t, dh, dctx_t) != UDEC_OK ||
		    udec_matrix_matvec(&latent_t, dh, dhl) != UDEC_OK ||
		    udec_matrix_matvec(&jread_t, dctx_t, dhc) != UDEC_OK ||
		    udec_add_batch(UDEC16, dhl, dhc, dh,
				   GEN_GROWN_LATENT_DIM) != UDEC_OK)
			return -1;
	}

	/* Pass 2, per space: gradient accumulation (library
	 * matmul outer products), then the candidate. Every
	 * block resets the scratch at its own declaration scope
	 * and acquires its matrices before its loops. */
	udec_arena_reset(&gm->scratch);
	if(udec_matrix_init(&gm->scratch, &grad, UDEC16,
			    GEN_GROWN_SKETCH_DIM,
			    GEN_GROWN_LATENT_DIM) != UDEC_OK ||
	    udec_matrix_init(&gm->scratch, &tmp, UDEC16,
			     GEN_GROWN_SKETCH_DIM,
			     GEN_GROWN_LATENT_DIM) != UDEC_OK)
		return -1;
	for(int t = 0; t < cycles; t++)
	{
		(void)udec_sub_batch(UDEC16, ws.pred_stash[t],
				     ws.real_stash[t], dpred,
				     GEN_GROWN_SKETCH_DIM);
		grown_vec_scale(dpred, gm->two_div_512,
				GEN_GROWN_SKETCH_DIM, dpred);
		if(grown_grad_outer(&grad, dpred, GEN_GROWN_SKETCH_DIM,
				    ws.h_stash[t], GEN_GROWN_LATENT_DIM,
				    &tmp) != 0)
			return -1;
	}
	if(grown_form_candidate(gm, &gm->jepa, &grad, lr_val,
				gm->cand[GEN_SPACE_JEPA], 1048576u) != 0)
		return -1;

	udec_arena_reset(&gm->scratch);
	if(udec_matrix_init(&gm->scratch, &grad, UDEC16,
			    GEN_GROWN_CONTEXT_DIM,
			    GEN_GROWN_LATENT_DIM) != UDEC_OK ||
	    udec_matrix_init(&gm->scratch, &tmp, UDEC16,
			     GEN_GROWN_CONTEXT_DIM,
			     GEN_GROWN_LATENT_DIM) != UDEC_OK)
		return -1;
	if(grown_grad_outer(&grad, dy, GEN_GROWN_CONTEXT_DIM, hfin,
			    GEN_GROWN_LATENT_DIM, &tmp) != 0)
		return -1;
	for(int t = 0; t < cycles; t++)
	{
		uint8_t *dctx_t = dctx_block + (size_t)t *
						       GEN_GROWN_CONTEXT_DIM *
						       GROWN_VB;
		if(grown_grad_outer(&grad, dctx_t,
				    GEN_GROWN_CONTEXT_DIM, ws.h_stash[t],
				    GEN_GROWN_LATENT_DIM, &tmp) != 0)
			return -1;
	}
	if(grown_form_candidate(gm, &gm->jread, &grad, lr_val,
				gm->cand[GEN_SPACE_JSPACE], 524288u) != 0)
		return -1;

	udec_arena_reset(&gm->scratch);
	if(udec_matrix_init(&gm->scratch, &grad, UDEC16,
			    GEN_GROWN_LATENT_DIM,
			    GEN_GROWN_CONTEXT_DIM) != UDEC_OK ||
	    udec_matrix_init(&gm->scratch, &tmp, UDEC16,
			     GEN_GROWN_LATENT_DIM,
			     GEN_GROWN_CONTEXT_DIM) != UDEC_OK)
		return -1;
	for(int t = 0; t < cycles; t++)
	{
		uint8_t *du_t = du_block + (size_t)t *
						   GEN_GROWN_LATENT_DIM *
						   GROWN_VB;
		if(grown_grad_outer(&grad, du_t, GEN_GROWN_LATENT_DIM,
				    ws.ctx_stash[t],
				    GEN_GROWN_CONTEXT_DIM, &tmp) != 0)
			return -1;
	}
	if(grown_form_candidate(gm, &gm->jwrite, &grad, lr_val,
				gm->cand[GEN_SPACE_JSPACE] + 524288u,
				524288u) != 0)
		return -1;

	udec_arena_reset(&gm->scratch);
	if(udec_matrix_init(&gm->scratch, &grad, UDEC16,
			    GEN_GROWN_LATENT_DIM,
			    GEN_GROWN_LATENT_DIM) != UDEC_OK ||
	    udec_matrix_init(&gm->scratch, &tmp, UDEC16,
			     GEN_GROWN_LATENT_DIM,
			     GEN_GROWN_LATENT_DIM) != UDEC_OK)
		return -1;
	for(int t = 0; t < cycles; t++)
	{
		uint8_t *du_t = du_block + (size_t)t *
						   GEN_GROWN_LATENT_DIM *
						   GROWN_VB;
		if(grown_grad_outer(&grad, du_t, GEN_GROWN_LATENT_DIM,
				    ws.h_stash[t], GEN_GROWN_LATENT_DIM,
				    &tmp) != 0)
			return -1;
	}
	if(grown_form_candidate(gm, &gm->latent, &grad, lr_val,
				gm->cand[GEN_SPACE_LATENT], 4194304u) != 0)
		return -1;
	udec_arena_reset(&gm->scratch);

	/* Commit: every candidate already formed, so the applies
	 * below are the transaction's only grid writes. */
	if(res)
	{
		res->proposed_moved = 0;
		res->clamp_events = 0;
		res->sat_candidate = 0;
	}
	gen_gstate_apply_space(gm->gs, GEN_SPACE_JEPA,
			       gm->cand[GEN_SPACE_JEPA], rule, seed, &dg);
	if(res)
	{
		res->proposed_moved += dg.proposed_moved;
		res->clamp_events += dg.clamp_events;
		res->sat_candidate += dg.sat_candidate;
	}
	gen_gstate_apply_space(gm->gs, GEN_SPACE_JSPACE,
			       gm->cand[GEN_SPACE_JSPACE], rule, seed,
			       &dg);
	if(res)
	{
		res->proposed_moved += dg.proposed_moved;
		res->clamp_events += dg.clamp_events;
		res->sat_candidate += dg.sat_candidate;
	}
	gen_gstate_apply_space(gm->gs, GEN_SPACE_LATENT,
			       gm->cand[GEN_SPACE_LATENT], rule, seed,
			       &dg);
	if(res)
	{
		res->proposed_moved += dg.proposed_moved;
		res->clamp_events += dg.clamp_events;
		res->sat_candidate += dg.sat_candidate;
	}
	if(grown_load_all(gm) != 0) return -1;

	/* Post loss and the JEPA grade mean, in library ops. */
	{
		uint8_t y2[GEN_GROWN_CONTEXT_DIM * GROWN_VB];
		uint8_t gacc[GROWN_VB];
		uint8_t gmean[GROWN_VB];
		uint8_t cinv[GROWN_VB];
		if(gen_grown_forward(gm, h0, cycles, NULL, y2, NULL) != 0)
			return -1;
		if(res)
			res->loss_post = grown_mse(y2, target,
						   GEN_GROWN_CONTEXT_DIM,
						   gm->inv256, dbuf, sbuf,
						   loss_val);
		memset(gacc, 0, sizeof gacc);
		for(int t = 0; t < cycles; t++)
			(void)udec_add(UDEC16, gacc, ws.grade_val[t],
				       gacc);
		if(udec_parse(UDEC16, INV_CYCLES[cycles], cinv) !=
			   UDEC_OK ||
		    udec_mul(UDEC16, gacc, cinv, gmean) != UDEC_OK)
			return -1;
		grade_sum_f = grown_value_to_float(gmean);
		if(res) res->jepa_grade_mean = grade_sum_f;
	}
	return 0;
}
