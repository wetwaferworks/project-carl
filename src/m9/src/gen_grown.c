/* gen_grown.c - the grown Carl compute model over the Latent
 * Space and the JEPA Layer, plus the hemisphere extension
 * (the two hemisphere spaces, loaded and run through the
 * _full entry points at the end of this file). See
 * gen_grown.h for the contract: the geometry, the JEPA
 * target and metric, the hemisphere geometry and seating,
 * the library-throughout rule, and the allocation
 * discipline. The original forward and learn are unchanged
 * by the extension: the extension is additive, in its own
 * arena, behind its own entry points.
 *
 * Power of Ten standing (house adoption): no recursion (Rule
 * 1); every loop bounded by a constant or a create-time proven
 * count (Rule 2); allocations only at create or declaration
 * scope, never in a loop's dynamic extent (Rule 3 as amended
 * by JD); functions kept short (Rule 4); entry preconditions
 * asserted (Rule 5); smallest scope for all data (Rule 6);
 * every library return checked (Rule 7); no preprocessor
 * tricks beyond include guards and constants (Rule 8); function
 * pointers only as the Timing Handshake layer's job functions
 * (mj_par_fn ranges and gen_th job lists, filled once at phase
 * construction and never mutated during a phase; Rule 9 as
 * amended by D1); zero warnings under the
 * tree's flags and -fanalyzer evidence in the build report
 * (Rule 10). */
#include "gen_grown.h"

#include <stdlib.h>
#include <string.h>

#include "mjolnir/mj_hash.h"
#include "gen_th.h"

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

/* Hemisphere extension arena: the two hemisphere matrices,
 * 524,288 values each, plus the same bookkeeping slack the
 * weights arena carries. The hemispheres live in their own
 * arena so the weights arena's census (the four Latent /
 * JEPA / J-Space matrices) stays exactly what the earlier
 * proofs recorded; the extension is additive. */
#define GROWN_HEMI_CAP 8396800u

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
	udec_arena hemi;    /* extension arena; zeroed until extended */
	udec_matrix hemi_l; /* 256 x 2048 (theta_L) */
	udec_matrix hemi_r; /* 256 x 2048 (theta_R) */
	float *cand[GEN_SPACE_COUNT]; /* candidate blocks, create scope */
	uint8_t inv4[GROWN_VB];
	uint8_t inv256[GROWN_VB];
	uint8_t inv512[GROWN_VB];
	uint8_t two_div_256[GROWN_VB];
	uint8_t two_div_512[GROWN_VB];
	int ledger_read; /* Item 1 harness: Arm 1B decode switch */
	uint64_t last_moved[GEN_SPACE_COUNT];
	uint64_t last_clamp[GEN_SPACE_COUNT];
	uint64_t last_sat[GEN_SPACE_COUNT];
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


/* ---- Timing Handshake parallel operators (design Section 5) ----
 *
 * Every operator below partitions at output granularity only
 * (rule R1): a row block of a matvec is the same dot products
 * the serial call computes for those rows, in the same
 * internal order; the accumulation dimension is never the
 * partition dimension (rule R2); jobs write disjoint output
 * ranges and record failures in per-range slots indexed by
 * range start (rules R3, R4). The library calls inside a job
 * are the whole-call entry points on submatrix views. Q1 of
 * the qualification battery proves partitioned-call identity
 * and concurrent-call reentrancy for every entry point used
 * here; the job-size floor (gen_th) keeps small operations
 * on the serial path. */

typedef struct grown_mv_ctx {
	const udec_matrix *a;
	const uint8_t *x;
	uint8_t *y;
	int err[GEN_GROWN_LATENT_DIM];
} grown_mv_ctx;

static void grown_mv_job(void *vctx, uint32_t lo, uint32_t hi)
{
	grown_mv_ctx *c = (grown_mv_ctx *)vctx;
	udec_matrix sub;
	sub.w = c->a->w;
	sub.rows = (size_t)(hi - lo);
	sub.cols = c->a->cols;
	sub.data = c->a->data + (size_t)lo * c->a->cols * GROWN_VB;
	if(udec_matrix_matvec(&sub, c->x,
			      c->y + (size_t)lo * GROWN_VB) != UDEC_OK)
		c->err[lo] = 1;
}

/* udec_matrix_matvec, partitioned by output rows under the
 * handshake. Return convention matches the library's
 * (UDEC_OK on success). */
static int grown_matvec_par(const udec_matrix *a, const uint8_t *x,
			    uint8_t *y)
{
	grown_mv_ctx c;
	c.a = a;
	c.x = x;
	c.y = y;
	memset(c.err, 0, sizeof c.err);
	gen_th_par_for((uint32_t)a->rows, (uint64_t)a->cols,
		       grown_mv_job, &c);
	for(uint32_t i = 0; i < (uint32_t)a->rows; i++)
		if(c.err[i]) return -1;
	return UDEC_OK;
}

/* An elementwise matrix operation (scale by a scalar value,
 * subtract, add), partitioned by output rows the same way. */
typedef struct grown_mop_ctx {
	const udec_matrix *a;
	const udec_matrix *b;
	const uint8_t *s;
	udec_matrix *out;
	int mode; /* 0 scale, 1 sub, 2 add */
	int err[GEN_GROWN_LATENT_DIM];
} grown_mop_ctx;

static void grown_mop_view(const udec_matrix *m, uint32_t lo,
			   uint32_t hi, udec_matrix *v)
{
	v->w = m->w;
	v->rows = (size_t)(hi - lo);
	v->cols = m->cols;
	v->data = m->data + (size_t)lo * m->cols * GROWN_VB;
}

static void grown_mop_job(void *vctx, uint32_t lo, uint32_t hi)
{
	grown_mop_ctx *c = (grown_mop_ctx *)vctx;
	udec_matrix av, bv, ov;
	int rc;
	grown_mop_view(c->a, lo, hi, &av);
	grown_mop_view(c->out, lo, hi, &ov);
	if(c->mode == 0)
		rc = udec_matrix_scale(&av, c->s, &ov);
	else
	{
		grown_mop_view(c->b, lo, hi, &bv);
		rc = c->mode == 1 ? udec_matrix_sub(&av, &bv, &ov)
				  : udec_matrix_add(&av, &bv, &ov);
	}
	if(rc != UDEC_OK) c->err[lo] = 1;
}

static int grown_mop_par(const udec_matrix *a, const udec_matrix *b,
			 const uint8_t *s, udec_matrix *out, int mode)
{
	grown_mop_ctx c;
	c.a = a;
	c.b = b;
	c.s = s;
	c.out = out;
	c.mode = mode;
	memset(c.err, 0, sizeof c.err);
	gen_th_par_for((uint32_t)a->rows, (uint64_t)a->cols,
		       grown_mop_job, &c);
	for(uint32_t i = 0; i < (uint32_t)a->rows; i++)
		if(c.err[i]) return -1;
	return 0;
}

/* The candidate conversion step of grown_form_candidate:
 * per-element library conversion into the float candidate
 * block, run as an explicit phase job list (each job owns an
 * element range and its own outcome slot). */
typedef struct grown_conv_ctx {
	const uint8_t *data;
	float *out;
	uint32_t lo;
	uint32_t hi;
} grown_conv_ctx;

static int grown_conv_run(void *vctx)
{
	grown_conv_ctx *c = (grown_conv_ctx *)vctx;
	for(uint32_t i = c->lo; i < c->hi; i++)
	{
		uint64_t bits = 0;
		uint32_t b32;
		if(udec_to_binary_float_bits(UDEC16, UDEC_FP_FMT_FP32,
					     c->data +
						     (size_t)i * GROWN_VB,
					     &bits) != UDEC_OK)
			return -1;
		b32 = (uint32_t)bits;
		memcpy(c->out + i, &b32, sizeof b32);
	}
	return 0;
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
	gen_gstate_decode_space_ledger(gm->gs, space, buf,
				       gm->ledger_read);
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

/* Load the two hemisphere matrices from the grid into the
 * extension arena, through the same flat-load boundary as
 * grown_load_all. */
static int grown_load_hemispheres(gen_grown *gm)
{
	udec_matrix flat;
	if(grown_load_flat(gm, GEN_SPACE_LEFT, &flat) != 0) return -1;
	memcpy(gm->hemi_l.data, flat.data, (size_t)524288u * GROWN_VB);
	if(grown_load_flat(gm, GEN_SPACE_RIGHT, &flat) != 0) return -1;
	memcpy(gm->hemi_r.data, flat.data, (size_t)524288u * GROWN_VB);
	udec_arena_reset(&gm->scratch);
	return 0;
}

int gen_grown_extend_hemispheres(gen_grown *gm)
{
	float *cand_left = (float *)malloc((size_t)524288u *
					   sizeof(float));
	float *cand_right = (float *)malloc((size_t)524288u *
					    sizeof(float));
	GEN_ASSERT(gm != NULL);
	if(gm->hemi.cap != 0 || !cand_left || !cand_right)
	{
		free(cand_left);
		free(cand_right);
		return -1;
	}
	gm->cand[GEN_SPACE_LEFT] = cand_left;
	gm->cand[GEN_SPACE_RIGHT] = cand_right;
	if(udec_arena_init(&gm->hemi, GROWN_HEMI_CAP) != UDEC_OK ||
	    udec_matrix_init(&gm->hemi, &gm->hemi_l, UDEC16,
			     GEN_GROWN_CONTEXT_DIM,
			     GEN_GROWN_LATENT_DIM) != UDEC_OK ||
	    udec_matrix_init(&gm->hemi, &gm->hemi_r, UDEC16,
			     GEN_GROWN_CONTEXT_DIM,
			     GEN_GROWN_LATENT_DIM) != UDEC_OK ||
	    grown_load_hemispheres(gm) != 0)
	{
		udec_arena_destroy(&gm->hemi);
		free(gm->cand[GEN_SPACE_LEFT]);
		free(gm->cand[GEN_SPACE_RIGHT]);
		gm->cand[GEN_SPACE_LEFT] = NULL;
		gm->cand[GEN_SPACE_RIGHT] = NULL;
		return -1;
	}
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
	udec_arena_destroy(&gm->hemi);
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

uint64_t gen_grown_hemi_arena_cap(const gen_grown *gm)
{
	GEN_ASSERT(gm != NULL);
	return (uint64_t)gm->hemi.cap;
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
		if(grown_matvec_par(&gm->jread, ws->hcur, ws->ctx) !=
		   UDEC_OK)
			return -1;
		if(ws->ctx_stash[t])
			memcpy(ws->ctx_stash[t], ws->ctx,
			       (size_t)GEN_GROWN_CONTEXT_DIM * GROWN_VB);
		if(grown_matvec_par(&gm->latent, ws->hcur, ws->u) !=
			   UDEC_OK ||
		    grown_matvec_par(&gm->jwrite, ws->ctx, ws->wv) !=
			   UDEC_OK ||
		    udec_add_batch(UDEC16, ws->u, ws->wv, ws->hnext,
				   GEN_GROWN_LATENT_DIM) != UDEC_OK)
			return -1;
		if(grown_matvec_par(&gm->jepa, ws->hcur, ws->pred) !=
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
		res->threads_requested =
			(uint32_t)gen_th_threads_requested();
		res->threads_effective =
			(uint32_t)gen_th_threads_effective();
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
		if(grown_matvec_par(&gm->jread, hf, y_out) != UDEC_OK)
			return -1;
	}
	return 0;
}

/* ---- the learn transaction ---- */

/* grad += a (na values) outer b (nb values), by the library's
 * matmul on wrapped views of the caller's vectors; tmp is the
 * caller's na x nb scratch matrix. No allocation. */
typedef struct grown_outer_ctx {
	udec_matrix *grad;
	udec_matrix *tmp;
	const uint8_t *a;
	const uint8_t *b;
	uint32_t nb;
	int err[GEN_GROWN_LATENT_DIM];
} grown_outer_ctx;

static void grown_outer_job(void *vctx, uint32_t lo, uint32_t hi)
{
	grown_outer_ctx *c = (grown_outer_ctx *)vctx;
	udec_matrix d;
	udec_matrix r;
	udec_matrix tv;
	udec_matrix gv;
	d.w = UDEC16;
	d.rows = (size_t)(hi - lo);
	d.cols = 1;
	d.data = (uint8_t *)c->a + (size_t)lo * GROWN_VB;
	r.w = UDEC16;
	r.rows = 1;
	r.cols = c->nb;
	r.data = (uint8_t *)c->b;
	tv.w = UDEC16;
	tv.rows = (size_t)(hi - lo);
	tv.cols = c->nb;
	tv.data = c->tmp->data + (size_t)lo * c->nb * GROWN_VB;
	gv.w = UDEC16;
	gv.rows = (size_t)(hi - lo);
	gv.cols = c->nb;
	gv.data = c->grad->data + (size_t)lo * c->nb * GROWN_VB;
	if(udec_matrix_matmul(&d, &r, &tv) != UDEC_OK ||
	   udec_matrix_add(&gv, &tv, &gv) != UDEC_OK)
		c->err[lo] = 1;
}

static int grown_grad_outer(udec_matrix *grad, const uint8_t *a,
			    uint32_t na, const uint8_t *b, uint32_t nb,
			    udec_matrix *tmp)
{
	grown_outer_ctx c;
	c.grad = grad;
	c.tmp = tmp;
	c.a = a;
	c.b = b;
	c.nb = nb;
	memset(c.err, 0, sizeof c.err);
	gen_th_par_for(na, (uint64_t)nb, grown_outer_job, &c);
	for(uint32_t i = 0; i < na; i++)
		if(c.err[i]) return -1;
	return 0;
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
	if(grown_mop_par(grad, NULL, lr, &scaled, 0) != 0 ||
	    grown_mop_par(w, &scaled, NULL, &candm, 1) != 0)
		return -1;
	{
		grown_conv_ctx cc[MJ_PAR_THREADS_MAX];
		gen_th_job jobs[MJ_PAR_THREADS_MAX];
		uint32_t njobs = gen_th_threads_effective();
		if(njobs > (uint32_t)MJ_PAR_THREADS_MAX)
			njobs = MJ_PAR_THREADS_MAX;
		if((uint64_t)count < (uint64_t)GEN_TH_WORK_FLOOR)
			njobs = 1;
		for(uint32_t j = 0; j < njobs; j++)
		{
			cc[j].data = candm.data;
			cc[j].out = cand_floats;
			cc[j].lo = (uint32_t)((uint64_t)count * j /
					      njobs);
			cc[j].hi = (uint32_t)((uint64_t)count *
					      (j + 1) / njobs);
			jobs[j].name = "convert-range";
			jobs[j].run = grown_conv_run;
			jobs[j].ctx = &cc[j];
			jobs[j].status = 0;
		}
		if(gen_th_run_jobs("candidate-form", jobs, njobs) != 0)
			return -1;
	}
	return 0;
}

/* ---- the learn transaction, in stages ----
 *
 * One transaction, decomposed at its stage boundaries so each
 * stage's arena lifetimes read in their own function (Rule 4):
 * begin (parse, workspace, forward), trunk (loss and output
 * gradient), backward (the transposed recursion), one candidate
 * stage per trained space, commit (the V2 applies), finish
 * (reload, post loss, grade mean). The stages share one context
 * declared on gen_grown_learn's stack at its declaration scope;
 * nothing in the stages allocates. The decomposition is a pure
 * code motion: the stages run the original operations in the
 * original order on the original buffers. */

/* The transaction's shared state: the workspace and trace, the
 * backward pass's vectors and per-cycle blocks, the transposes,
 * and the value buffers the stages hand to each other. Every
 * pointer borrows the act arena or the caller's storage; the
 * struct itself lives on gen_grown_learn's stack. */
typedef struct grown_learn_ctx {
	gen_grown *gm;
	grown_ws ws;
	const uint8_t *h0;
	const uint8_t *target;
	int cycles;
	gen_grown_forward_result fres;
	uint8_t lr_val[GROWN_VB];
	uint8_t loss_val[GROWN_VB];
	uint8_t ybuf[GEN_GROWN_CONTEXT_DIM * GROWN_VB];
	uint8_t dbuf[GEN_GROWN_SKETCH_DIM * GROWN_VB];
	uint8_t sbuf[GEN_GROWN_SKETCH_DIM * GROWN_VB];
	uint8_t *dy;
	uint8_t *dh;
	uint8_t *dhl;
	uint8_t *dhc;
	uint8_t *dctx;
	uint8_t *dpred;
	uint8_t *hfin;
	uint8_t *du_block;
	uint8_t *dctx_block;
	udec_matrix latent_t;
	udec_matrix jread_t;
	udec_matrix jwrite_t;
} grown_learn_ctx;

/* Begin: parse the rate, acquire the workspace and the
 * backward vectors from the act arena, and run the forward
 * cycles into the trace. */
static int grown_learn_begin(grown_learn_ctx *c, gen_grown *gm,
			     const uint8_t *h0, const uint8_t *target,
			     int cycles, const char *lr_text)
{
	c->gm = gm;
	c->h0 = h0;
	c->target = target;
	c->cycles = cycles;
	if(udec_parse(UDEC16, lr_text, c->lr_val) != UDEC_OK)
		return -1;
	if(grown_ws_init(gm, &c->ws, 1) != 0) return -1;
	c->dy = grown_vec(&gm->act, GEN_GROWN_CONTEXT_DIM);
	c->dh = grown_vec(&gm->act, GEN_GROWN_LATENT_DIM);
	c->dhl = grown_vec(&gm->act, GEN_GROWN_LATENT_DIM);
	c->dhc = grown_vec(&gm->act, GEN_GROWN_LATENT_DIM);
	c->dctx = grown_vec(&gm->act, GEN_GROWN_CONTEXT_DIM);
	c->dpred = grown_vec(&gm->act, GEN_GROWN_SKETCH_DIM);
	c->hfin = grown_vec(&gm->act, GEN_GROWN_LATENT_DIM);
	c->du_block = grown_vec(&gm->act, GEN_GROWN_CYCLES_MAX *
					       GEN_GROWN_LATENT_DIM);
	c->dctx_block = grown_vec(&gm->act, GEN_GROWN_CYCLES_MAX *
						 GEN_GROWN_CONTEXT_DIM);
	if(!c->dy || !c->dh || !c->dhl || !c->dhc || !c->dctx ||
	    !c->dpred || !c->hfin || !c->du_block || !c->dctx_block)
		return -1;
	return grown_run(gm, h0, cycles, &c->ws, c->hfin, &c->fres);
}

/* Trunk: the output loss and its gradient, in library ops. */
static int grown_learn_trunk(grown_learn_ctx *c,
			     gen_grown_learn_result *res)
{
	if(grown_matvec_par(&c->gm->jread, c->hfin, c->ybuf) !=
	   UDEC_OK)
		return -1;
	{
		float lp = grown_mse(c->ybuf, c->target,
				     GEN_GROWN_CONTEXT_DIM,
				     c->gm->inv256, c->dbuf, c->sbuf,
				     c->loss_val);
		if(res) res->loss_pre = lp;
	}
	(void)udec_sub_batch(UDEC16, c->ybuf, c->target, c->dy,
			     GEN_GROWN_CONTEXT_DIM);
	grown_vec_scale(c->dy, c->gm->two_div_256,
			GEN_GROWN_CONTEXT_DIM, c->dy);
	return 0;
}

/* Backward: the recursion over the transposes. The transposes
 * are acquired at this function's declaration scope in the
 * scratch arena; the loop only runs library matvecs and adds,
 * filling the per-cycle du/dctx blocks the candidate stages
 * consume. */
static int grown_learn_backward(grown_learn_ctx *c)
{
	gen_grown *gm = c->gm;
	udec_arena_reset(&gm->scratch);
	if(udec_matrix_init(&gm->scratch, &c->latent_t, UDEC16,
			    GEN_GROWN_LATENT_DIM,
			    GEN_GROWN_LATENT_DIM) != UDEC_OK ||
	    udec_matrix_init(&gm->scratch, &c->jread_t, UDEC16,
			     GEN_GROWN_LATENT_DIM,
			     GEN_GROWN_CONTEXT_DIM) != UDEC_OK ||
	    udec_matrix_init(&gm->scratch, &c->jwrite_t, UDEC16,
			     GEN_GROWN_CONTEXT_DIM,
			     GEN_GROWN_LATENT_DIM) != UDEC_OK ||
	    udec_matrix_transpose(&gm->latent, &c->latent_t) !=
		    UDEC_OK ||
	    udec_matrix_transpose(&gm->jread, &c->jread_t) !=
		    UDEC_OK ||
	    udec_matrix_transpose(&gm->jwrite, &c->jwrite_t) !=
		    UDEC_OK)
		return -1;
	if(grown_matvec_par(&c->jread_t, c->dy, c->dh) != UDEC_OK)
		return -1;
	for(int t = c->cycles - 1; t >= 0; t--)
	{
		uint8_t *du_t = c->du_block + (size_t)t *
						      GEN_GROWN_LATENT_DIM *
						      GROWN_VB;
		uint8_t *dctx_t = c->dctx_block + (size_t)t *
							  GEN_GROWN_CONTEXT_DIM *
							  GROWN_VB;
		memcpy(du_t, c->dh,
		       (size_t)GEN_GROWN_LATENT_DIM * GROWN_VB);
		if(grown_matvec_par(&c->jwrite_t, c->dh, dctx_t) !=
			    UDEC_OK ||
		    grown_matvec_par(&c->latent_t, c->dh, c->dhl) !=
			    UDEC_OK ||
		    grown_matvec_par(&c->jread_t, dctx_t, c->dhc) !=
			    UDEC_OK ||
		    udec_add_batch(UDEC16, c->dhl, c->dhc, c->dh,
				   GEN_GROWN_LATENT_DIM) != UDEC_OK)
			return -1;
	}
	return 0;
}

/* One candidate stage's gradient pair, acquired in the scratch
 * arena at the stage's declaration scope. */
static int grown_learn_grad_pair(gen_grown *gm, udec_matrix *grad,
				 udec_matrix *tmp, uint32_t rows,
				 uint32_t cols)
{
	udec_arena_reset(&gm->scratch);
	if(udec_matrix_init(&gm->scratch, grad, UDEC16, rows, cols) !=
		    UDEC_OK ||
	    udec_matrix_init(&gm->scratch, tmp, UDEC16, rows, cols) !=
		    UDEC_OK)
		return -1;
	return 0;
}

/* JEPA candidate: the prediction gradient per cycle (the
 * realized sketch held constant, per the design), accumulated
 * as outer products over the trace, then the candidate. */
static int grown_learn_jepa(grown_learn_ctx *c)
{
	udec_matrix grad;
	udec_matrix tmp;
	if(grown_learn_grad_pair(c->gm, &grad, &tmp,
				 GEN_GROWN_SKETCH_DIM,
				 GEN_GROWN_LATENT_DIM) != 0)
		return -1;
	for(int t = 0; t < c->cycles; t++)
	{
		(void)udec_sub_batch(UDEC16, c->ws.pred_stash[t],
				     c->ws.real_stash[t], c->dpred,
				     GEN_GROWN_SKETCH_DIM);
		grown_vec_scale(c->dpred, c->gm->two_div_512,
				GEN_GROWN_SKETCH_DIM, c->dpred);
		if(grown_grad_outer(&grad, c->dpred,
				    GEN_GROWN_SKETCH_DIM,
				    c->ws.h_stash[t],
				    GEN_GROWN_LATENT_DIM, &tmp) != 0)
			return -1;
	}
	return grown_form_candidate(c->gm, &c->gm->jepa, &grad,
				    c->lr_val,
				    c->gm->cand[GEN_SPACE_JEPA],
				    1048576u);
}

/* J-Space read candidate: the output gradient's outer product
 * with the final state, plus the per-cycle context gradients
 * over the trace. First half of the J-Space candidate block. */
static int grown_learn_jread(grown_learn_ctx *c)
{
	udec_matrix grad;
	udec_matrix tmp;
	if(grown_learn_grad_pair(c->gm, &grad, &tmp,
				 GEN_GROWN_CONTEXT_DIM,
				 GEN_GROWN_LATENT_DIM) != 0)
		return -1;
	if(grown_grad_outer(&grad, c->dy, GEN_GROWN_CONTEXT_DIM,
			    c->hfin, GEN_GROWN_LATENT_DIM, &tmp) != 0)
		return -1;
	for(int t = 0; t < c->cycles; t++)
	{
		uint8_t *dctx_t = c->dctx_block + (size_t)t *
							  GEN_GROWN_CONTEXT_DIM *
							  GROWN_VB;
		if(grown_grad_outer(&grad, dctx_t,
				    GEN_GROWN_CONTEXT_DIM,
				    c->ws.h_stash[t],
				    GEN_GROWN_LATENT_DIM, &tmp) != 0)
			return -1;
	}
	return grown_form_candidate(c->gm, &c->gm->jread, &grad,
				    c->lr_val,
				    c->gm->cand[GEN_SPACE_JSPACE],
				    524288u);
}

/* J-Space write candidate: the per-cycle latent gradients over
 * the context trace. Second half of the J-Space candidate
 * block. */
static int grown_learn_jwrite(grown_learn_ctx *c)
{
	udec_matrix grad;
	udec_matrix tmp;
	if(grown_learn_grad_pair(c->gm, &grad, &tmp,
				 GEN_GROWN_LATENT_DIM,
				 GEN_GROWN_CONTEXT_DIM) != 0)
		return -1;
	for(int t = 0; t < c->cycles; t++)
	{
		uint8_t *du_t = c->du_block + (size_t)t *
						      GEN_GROWN_LATENT_DIM *
						      GROWN_VB;
		if(grown_grad_outer(&grad, du_t,
				    GEN_GROWN_LATENT_DIM,
				    c->ws.ctx_stash[t],
				    GEN_GROWN_CONTEXT_DIM, &tmp) != 0)
			return -1;
	}
	return grown_form_candidate(c->gm, &c->gm->jwrite, &grad,
				    c->lr_val,
				    c->gm->cand[GEN_SPACE_JSPACE] +
					    524288u,
				    524288u);
}

/* Latent candidate: the per-cycle latent gradients over the
 * state trace. The scratch reset at the end is the original
 * transaction's: the commit phase works from the candidate
 * blocks and the grid, not the scratch. */
static int grown_learn_latent(grown_learn_ctx *c)
{
	udec_matrix grad;
	udec_matrix tmp;
	if(grown_learn_grad_pair(c->gm, &grad, &tmp,
				 GEN_GROWN_LATENT_DIM,
				 GEN_GROWN_LATENT_DIM) != 0)
		return -1;
	for(int t = 0; t < c->cycles; t++)
	{
		uint8_t *du_t = c->du_block + (size_t)t *
						      GEN_GROWN_LATENT_DIM *
						      GROWN_VB;
		if(grown_grad_outer(&grad, du_t,
				    GEN_GROWN_LATENT_DIM,
				    c->ws.h_stash[t],
				    GEN_GROWN_LATENT_DIM, &tmp) != 0)
			return -1;
	}
	if(grown_form_candidate(c->gm, &c->gm->latent, &grad,
				c->lr_val,
				c->gm->cand[GEN_SPACE_LATENT],
				4194304u) != 0)
		return -1;
	udec_arena_reset(&c->gm->scratch);
	return 0;
}

/* Commit: every candidate already formed, so the applies
 * below are the transaction's only grid writes. */
static void grown_learn_commit(grown_learn_ctx *c, int rule,
			       uint64_t seed,
			       gen_grown_learn_result *res)
{
	gen_u16_diag dg;
	if(res)
	{
		res->proposed_moved = 0;
		res->clamp_events = 0;
		res->sat_candidate = 0;
	}
	gen_gstate_apply_space(c->gm->gs, GEN_SPACE_JEPA,
			       c->gm->cand[GEN_SPACE_JEPA], rule, seed,
			       &dg);
	if(res)
	{
		res->proposed_moved += dg.proposed_moved;
		res->clamp_events += dg.clamp_events;
		res->sat_candidate += dg.sat_candidate;
	}
	gen_gstate_apply_space(c->gm->gs, GEN_SPACE_JSPACE,
			       c->gm->cand[GEN_SPACE_JSPACE], rule,
			       seed, &dg);
	if(res)
	{
		res->proposed_moved += dg.proposed_moved;
		res->clamp_events += dg.clamp_events;
		res->sat_candidate += dg.sat_candidate;
	}
	gen_gstate_apply_space(c->gm->gs, GEN_SPACE_LATENT,
			       c->gm->cand[GEN_SPACE_LATENT], rule,
			       seed, &dg);
	if(res)
	{
		res->proposed_moved += dg.proposed_moved;
		res->clamp_events += dg.clamp_events;
		res->sat_candidate += dg.sat_candidate;
	}
}

/* Finish: reload the library view from the committed grid,
 * then the post loss and the JEPA grade mean, in library
 * ops. */
static int grown_learn_finish(grown_learn_ctx *c,
			      gen_grown_learn_result *res)
{
	static const char *const INV_CYCLES[GEN_GROWN_CYCLES_MAX + 1] =
		{ "", "1", "0.5", "0.333333333333", "0.25" };
	uint8_t y2[GEN_GROWN_CONTEXT_DIM * GROWN_VB];
	uint8_t gacc[GROWN_VB];
	uint8_t gmean[GROWN_VB];
	uint8_t cinv[GROWN_VB];
	if(grown_load_all(c->gm) != 0) return -1;
	if(gen_grown_forward(c->gm, c->h0, c->cycles, NULL, y2,
			     NULL) != 0)
		return -1;
	if(res)
		res->loss_post = grown_mse(y2, c->target,
					   GEN_GROWN_CONTEXT_DIM,
					   c->gm->inv256, c->dbuf,
					   c->sbuf, c->loss_val);
	memset(gacc, 0, sizeof gacc);
	for(int t = 0; t < c->cycles; t++)
		(void)udec_add(UDEC16, gacc, c->ws.grade_val[t], gacc);
	if(udec_parse(UDEC16, INV_CYCLES[c->cycles], cinv) !=
		    UDEC_OK ||
	    udec_mul(UDEC16, gacc, cinv, gmean) != UDEC_OK)
		return -1;
	if(res) res->jepa_grade_mean = grown_value_to_float(gmean);
	return 0;
}

int gen_grown_learn(gen_grown *gm, const uint8_t *h0,
		    const uint8_t *target, int cycles,
		    const char *lr_text, int rule, uint64_t seed,
		    gen_grown_learn_result *res)
{
	grown_learn_ctx c;
	GEN_ASSERT(gm != NULL && h0 != NULL && target != NULL);
	GEN_ASSERT(lr_text != NULL);
	if(cycles < 1 || cycles > GEN_GROWN_CYCLES_MAX) return -1;
	if(res)
	{
		res->threads_requested =
			(uint32_t)gen_th_threads_requested();
		res->threads_effective =
			(uint32_t)gen_th_threads_effective();
	}
	if(grown_learn_begin(&c, gm, h0, target, cycles, lr_text) !=
	   0)
		return -1;
	if(grown_learn_trunk(&c, res) != 0) return -1;
	if(grown_learn_backward(&c) != 0) return -1;
	if(grown_learn_jepa(&c) != 0) return -1;
	if(grown_learn_jread(&c) != 0) return -1;
	if(grown_learn_jwrite(&c) != 0) return -1;
	if(grown_learn_latent(&c) != 0) return -1;
	grown_learn_commit(&c, rule, seed, res);
	return grown_learn_finish(&c, res);
}

/* ---- the hemisphere-inclusive forward ---- */

/* The full cycle workspace: the original workspace's vectors
 * plus the hemisphere staging (sl, sr), the merged context
 * (mtmp, mrg), and the merged-context stash the backward
 * consumes. Every vector lives in the act arena, acquired by
 * the caller at its declaration scope before any cycle runs;
 * the trace stash is one block, sliced by pointer arithmetic
 * (no allocation in any loop in this module). */
typedef struct grown_ws_full {
	uint8_t *hcur;
	uint8_t *hnext;
	uint8_t *ctx;
	uint8_t *sl;
	uint8_t *sr;
	uint8_t *mtmp;
	uint8_t *mrg;
	uint8_t *u;
	uint8_t *wv;
	uint8_t *pred;
	uint8_t *realized;
	uint8_t *diff;
	uint8_t *sq;
	uint8_t *h_stash[GEN_GROWN_CYCLES_MAX];
	uint8_t *m_stash[GEN_GROWN_CYCLES_MAX];
	uint8_t *pred_stash[GEN_GROWN_CYCLES_MAX];
	uint8_t *real_stash[GEN_GROWN_CYCLES_MAX];
	uint8_t grade_val[GEN_GROWN_CYCLES_MAX][GROWN_VB];
} grown_ws_full;

static int grown_ws_full_init(gen_grown *gm, grown_ws_full *ws,
			      int keep_trace)
{
	uint8_t *stash = NULL;
	udec_arena_reset(&gm->act);
	ws->hcur = grown_vec(&gm->act, GEN_GROWN_LATENT_DIM);
	ws->hnext = grown_vec(&gm->act, GEN_GROWN_LATENT_DIM);
	ws->ctx = grown_vec(&gm->act, GEN_GROWN_CONTEXT_DIM);
	ws->sl = grown_vec(&gm->act, GEN_GROWN_CONTEXT_DIM);
	ws->sr = grown_vec(&gm->act, GEN_GROWN_CONTEXT_DIM);
	ws->mtmp = grown_vec(&gm->act, GEN_GROWN_CONTEXT_DIM);
	ws->mrg = grown_vec(&gm->act, GEN_GROWN_CONTEXT_DIM);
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
		ws->m_stash[t] = NULL;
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
			ws->m_stash[t] =
				p + (size_t)GEN_GROWN_LATENT_DIM * GROWN_VB;
			ws->pred_stash[t] =
				ws->m_stash[t] +
				(size_t)GEN_GROWN_CONTEXT_DIM * GROWN_VB;
			ws->real_stash[t] =
				ws->pred_stash[t] +
				(size_t)GEN_GROWN_SKETCH_DIM * GROWN_VB;
		}
	}
	if(keep_trace && !stash) return -1;
	return (ws->hcur && ws->hnext && ws->ctx && ws->sl && ws->sr &&
		ws->mtmp && ws->mrg && ws->u && ws->wv && ws->pred &&
		ws->realized && ws->diff && ws->sq) ? 0 : -1;
}

/* Run the hemisphere-inclusive cycles (gen_grown.h, the
 * seating section): read, both hemisphere stagings, the
 * merged context, the write, then the JEPA prediction,
 * pooling, grading, and record, which are the original
 * forward's, unchanged. */
static int grown_run_full(gen_grown *gm, const uint8_t *h0,
			  int cycles, grown_ws_full *ws,
			  uint8_t *h_final,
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
		if(grown_matvec_par(&gm->jread, ws->hcur, ws->ctx) !=
			   UDEC_OK ||
		    grown_matvec_par(&gm->hemi_l, ws->hcur, ws->sl) !=
			   UDEC_OK ||
		    grown_matvec_par(&gm->hemi_r, ws->hcur, ws->sr) !=
			   UDEC_OK ||
		    udec_add_batch(UDEC16, ws->ctx, ws->sl, ws->mtmp,
				   GEN_GROWN_CONTEXT_DIM) != UDEC_OK ||
		    udec_add_batch(UDEC16, ws->mtmp, ws->sr, ws->mrg,
				   GEN_GROWN_CONTEXT_DIM) != UDEC_OK)
			return -1;
		if(ws->m_stash[t])
			memcpy(ws->m_stash[t], ws->mrg,
			       (size_t)GEN_GROWN_CONTEXT_DIM * GROWN_VB);
		if(grown_matvec_par(&gm->latent, ws->hcur, ws->u) !=
			   UDEC_OK ||
		    grown_matvec_par(&gm->jwrite, ws->mrg, ws->wv) !=
			   UDEC_OK ||
		    udec_add_batch(UDEC16, ws->u, ws->wv, ws->hnext,
				   GEN_GROWN_LATENT_DIM) != UDEC_OK)
			return -1;
		if(grown_matvec_par(&gm->jepa, ws->hcur, ws->pred) !=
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
		res->threads_requested =
			(uint32_t)gen_th_threads_requested();
		res->threads_effective =
			(uint32_t)gen_th_threads_effective();
		mj_sha256_final(&rc, rdig);
		grown_hex(rdig, res->record_digest);
	}
	return 0;
}

int gen_grown_forward_full(gen_grown *gm, const uint8_t *h0,
			   int cycles, uint8_t *h_out,
			   uint8_t *y_out,
			   gen_grown_forward_result *res)
{
	grown_ws_full ws;
	GEN_ASSERT(gm != NULL && h0 != NULL);
	if(gm->hemi.cap == 0) return -1;
	if(cycles < 1 || cycles > GEN_GROWN_CYCLES_MAX) return -1;
	if(grown_ws_full_init(gm, &ws, 0) != 0) return -1;
	if(grown_run_full(gm, h0, cycles, &ws, h_out, res) != 0)
		return -1;
	if(y_out)
	{
		uint8_t *hf = grown_vec(&gm->act, GEN_GROWN_LATENT_DIM);
		if(!hf) return -1;
		memcpy(hf, ws.hcur,
		       (size_t)GEN_GROWN_LATENT_DIM * GROWN_VB);
		if(grown_matvec_par(&gm->jread, hf, y_out) != UDEC_OK)
			return -1;
	}
	return 0;
}

/* ---- the hemisphere-inclusive learn transaction ----
 *
 * The original transaction's stages and discipline, over the
 * five trained spaces. The backward adds the merged-context
 * path: dm_t = theta_W^T du_t feeds the read and both
 * hemisphere candidate stages, and the state gradient picks
 * up all three context-path transposes (read, left, right)
 * beside the latent transpose. */

/* The transaction's shared state, as in grown_learn_ctx:
 * every pointer borrows the act arena or the caller's
 * storage; the struct lives on gen_grown_learn_full's stack. */
typedef struct grown_learn_full_ctx {
	gen_grown *gm;
	grown_ws_full ws;
	const uint8_t *h0;
	const uint8_t *target;
	int cycles;
	gen_grown_forward_result fres;
	uint8_t lr_val[GROWN_VB];
	uint8_t loss_val[GROWN_VB];
	uint8_t ybuf[GEN_GROWN_CONTEXT_DIM * GROWN_VB];
	uint8_t dbuf[GEN_GROWN_SKETCH_DIM * GROWN_VB];
	uint8_t sbuf[GEN_GROWN_SKETCH_DIM * GROWN_VB];
	uint8_t *dy;
	uint8_t *dh;
	uint8_t *dhl;
	uint8_t *dhc;
	uint8_t *dtmp;
	uint8_t *dm;
	uint8_t *dpred;
	uint8_t *hfin;
	uint8_t *du_block;
	uint8_t *dm_block;
	udec_matrix latent_t;
	udec_matrix jread_t;
	udec_matrix jwrite_t;
	udec_matrix hemi_l_t;
	udec_matrix hemi_r_t;
} grown_learn_full_ctx;

/* Begin: the extension check, the rate parse, the workspace
 * and backward vectors, and the forward into the trace. */
static int grown_learn_full_begin(grown_learn_full_ctx *c,
				  gen_grown *gm, const uint8_t *h0,
				  const uint8_t *target, int cycles,
				  const char *lr_text)
{
	c->gm = gm;
	c->h0 = h0;
	c->target = target;
	c->cycles = cycles;
	if(gm->hemi.cap == 0) return -1;
	if(udec_parse(UDEC16, lr_text, c->lr_val) != UDEC_OK)
		return -1;
	if(grown_ws_full_init(gm, &c->ws, 1) != 0) return -1;
	c->dy = grown_vec(&gm->act, GEN_GROWN_CONTEXT_DIM);
	c->dh = grown_vec(&gm->act, GEN_GROWN_LATENT_DIM);
	c->dhl = grown_vec(&gm->act, GEN_GROWN_LATENT_DIM);
	c->dhc = grown_vec(&gm->act, GEN_GROWN_LATENT_DIM);
	c->dtmp = grown_vec(&gm->act, GEN_GROWN_LATENT_DIM);
	c->dm = grown_vec(&gm->act, GEN_GROWN_CONTEXT_DIM);
	c->dpred = grown_vec(&gm->act, GEN_GROWN_SKETCH_DIM);
	c->hfin = grown_vec(&gm->act, GEN_GROWN_LATENT_DIM);
	c->du_block = grown_vec(&gm->act, GEN_GROWN_CYCLES_MAX *
					       GEN_GROWN_LATENT_DIM);
	c->dm_block = grown_vec(&gm->act, GEN_GROWN_CYCLES_MAX *
						 GEN_GROWN_CONTEXT_DIM);
	if(!c->dy || !c->dh || !c->dhl || !c->dhc || !c->dtmp ||
	    !c->dm || !c->dpred || !c->hfin || !c->du_block ||
	    !c->dm_block)
		return -1;
	return grown_run_full(gm, h0, cycles, &c->ws, c->hfin,
			      &c->fres);
}

/* Trunk: the output loss and its gradient, in library ops. */
static int grown_learn_full_trunk(grown_learn_full_ctx *c,
				  gen_grown_learn_result *res)
{
	if(grown_matvec_par(&c->gm->jread, c->hfin, c->ybuf) !=
	   UDEC_OK)
		return -1;
	{
		float lp = grown_mse(c->ybuf, c->target,
				     GEN_GROWN_CONTEXT_DIM,
				     c->gm->inv256, c->dbuf, c->sbuf,
				     c->loss_val);
		if(res) res->loss_pre = lp;
	}
	(void)udec_sub_batch(UDEC16, c->ybuf, c->target, c->dy,
			     GEN_GROWN_CONTEXT_DIM);
	grown_vec_scale(c->dy, c->gm->two_div_256,
			GEN_GROWN_CONTEXT_DIM, c->dy);
	return 0;
}

/* Backward: the transposed recursion over the five
 * transposes, acquired at this function's declaration scope
 * in the scratch arena. Per cycle, du_t and dm_t are stashed
 * for the candidate stages and the state gradient is carried
 * through the latent transpose plus the three context-path
 * transposes. */
static int grown_learn_full_backward(grown_learn_full_ctx *c)
{
	gen_grown *gm = c->gm;
	udec_arena_reset(&gm->scratch);
	if(udec_matrix_init(&gm->scratch, &c->latent_t, UDEC16,
			    GEN_GROWN_LATENT_DIM,
			    GEN_GROWN_LATENT_DIM) != UDEC_OK ||
	    udec_matrix_init(&gm->scratch, &c->jread_t, UDEC16,
			     GEN_GROWN_LATENT_DIM,
			     GEN_GROWN_CONTEXT_DIM) != UDEC_OK ||
	    udec_matrix_init(&gm->scratch, &c->jwrite_t, UDEC16,
			     GEN_GROWN_CONTEXT_DIM,
			     GEN_GROWN_LATENT_DIM) != UDEC_OK ||
	    udec_matrix_init(&gm->scratch, &c->hemi_l_t, UDEC16,
			     GEN_GROWN_LATENT_DIM,
			     GEN_GROWN_CONTEXT_DIM) != UDEC_OK ||
	    udec_matrix_init(&gm->scratch, &c->hemi_r_t, UDEC16,
			     GEN_GROWN_LATENT_DIM,
			     GEN_GROWN_CONTEXT_DIM) != UDEC_OK ||
	    udec_matrix_transpose(&gm->latent, &c->latent_t) !=
		    UDEC_OK ||
	    udec_matrix_transpose(&gm->jread, &c->jread_t) !=
		    UDEC_OK ||
	    udec_matrix_transpose(&gm->jwrite, &c->jwrite_t) !=
		    UDEC_OK ||
	    udec_matrix_transpose(&gm->hemi_l, &c->hemi_l_t) !=
		    UDEC_OK ||
	    udec_matrix_transpose(&gm->hemi_r, &c->hemi_r_t) !=
		    UDEC_OK)
		return -1;
	if(grown_matvec_par(&c->jread_t, c->dy, c->dh) != UDEC_OK)
		return -1;
	for(int t = c->cycles - 1; t >= 0; t--)
	{
		uint8_t *du_t = c->du_block + (size_t)t *
						      GEN_GROWN_LATENT_DIM *
						      GROWN_VB;
		uint8_t *dm_t = c->dm_block + (size_t)t *
						      GEN_GROWN_CONTEXT_DIM *
						      GROWN_VB;
		memcpy(du_t, c->dh,
		       (size_t)GEN_GROWN_LATENT_DIM * GROWN_VB);
		if(grown_matvec_par(&c->jwrite_t, c->dh, c->dm) !=
			    UDEC_OK ||
		    grown_matvec_par(&c->latent_t, c->dh, c->dhl) !=
			    UDEC_OK ||
		    grown_matvec_par(&c->jread_t, c->dm, c->dhc) !=
			    UDEC_OK ||
		    udec_add_batch(UDEC16, c->dhl, c->dhc, c->dtmp,
				   GEN_GROWN_LATENT_DIM) != UDEC_OK ||
		    grown_matvec_par(&c->hemi_l_t, c->dm, c->dhl) !=
			    UDEC_OK ||
		    udec_add_batch(UDEC16, c->dtmp, c->dhl, c->dhc,
				   GEN_GROWN_LATENT_DIM) != UDEC_OK ||
		    grown_matvec_par(&c->hemi_r_t, c->dm, c->dhl) !=
			    UDEC_OK ||
		    udec_add_batch(UDEC16, c->dhc, c->dhl, c->dh,
				   GEN_GROWN_LATENT_DIM) != UDEC_OK)
			return -1;
		memcpy(dm_t, c->dm,
		       (size_t)GEN_GROWN_CONTEXT_DIM * GROWN_VB);
	}
	return 0;
}

/* JEPA candidate: as in the original transaction (the
 * realized sketch held constant), over the full trace. */
static int grown_learn_full_jepa(grown_learn_full_ctx *c)
{
	udec_matrix grad;
	udec_matrix tmp;
	if(grown_learn_grad_pair(c->gm, &grad, &tmp,
				 GEN_GROWN_SKETCH_DIM,
				 GEN_GROWN_LATENT_DIM) != 0)
		return -1;
	for(int t = 0; t < c->cycles; t++)
	{
		(void)udec_sub_batch(UDEC16, c->ws.pred_stash[t],
				     c->ws.real_stash[t], c->dpred,
				     GEN_GROWN_SKETCH_DIM);
		grown_vec_scale(c->dpred, c->gm->two_div_512,
				GEN_GROWN_SKETCH_DIM, c->dpred);
		if(grown_grad_outer(&grad, c->dpred,
				    GEN_GROWN_SKETCH_DIM,
				    c->ws.h_stash[t],
				    GEN_GROWN_LATENT_DIM, &tmp) != 0)
			return -1;
	}
	return grown_form_candidate(c->gm, &c->gm->jepa, &grad,
				    c->lr_val,
				    c->gm->cand[GEN_SPACE_JEPA],
				    1048576u);
}

/* J-Space read candidate: the output gradient's outer product
 * with the final state, plus the per-cycle merged-context
 * gradients over the trace. First half of the J-Space block. */
static int grown_learn_full_jread(grown_learn_full_ctx *c)
{
	udec_matrix grad;
	udec_matrix tmp;
	if(grown_learn_grad_pair(c->gm, &grad, &tmp,
				 GEN_GROWN_CONTEXT_DIM,
				 GEN_GROWN_LATENT_DIM) != 0)
		return -1;
	if(grown_grad_outer(&grad, c->dy, GEN_GROWN_CONTEXT_DIM,
			    c->hfin, GEN_GROWN_LATENT_DIM, &tmp) != 0)
		return -1;
	for(int t = 0; t < c->cycles; t++)
	{
		uint8_t *dm_t = c->dm_block + (size_t)t *
						      GEN_GROWN_CONTEXT_DIM *
						      GROWN_VB;
		if(grown_grad_outer(&grad, dm_t,
				    GEN_GROWN_CONTEXT_DIM,
				    c->ws.h_stash[t],
				    GEN_GROWN_LATENT_DIM, &tmp) != 0)
			return -1;
	}
	return grown_form_candidate(c->gm, &c->gm->jread, &grad,
				    c->lr_val,
				    c->gm->cand[GEN_SPACE_JSPACE],
				    524288u);
}

/* J-Space write candidate: the per-cycle latent gradients
 * over the merged-context trace. Second half of the block. */
static int grown_learn_full_jwrite(grown_learn_full_ctx *c)
{
	udec_matrix grad;
	udec_matrix tmp;
	if(grown_learn_grad_pair(c->gm, &grad, &tmp,
				 GEN_GROWN_LATENT_DIM,
				 GEN_GROWN_CONTEXT_DIM) != 0)
		return -1;
	for(int t = 0; t < c->cycles; t++)
	{
		uint8_t *du_t = c->du_block + (size_t)t *
						      GEN_GROWN_LATENT_DIM *
						      GROWN_VB;
		if(grown_grad_outer(&grad, du_t,
				    GEN_GROWN_LATENT_DIM,
				    c->ws.m_stash[t],
				    GEN_GROWN_CONTEXT_DIM, &tmp) != 0)
			return -1;
	}
	return grown_form_candidate(c->gm, &c->gm->jwrite, &grad,
				    c->lr_val,
				    c->gm->cand[GEN_SPACE_JSPACE] +
					    524288u,
				    524288u);
}

/* One hemisphere candidate: the merged-context gradients over
 * the state trace. Both hemispheres' trunk gradients have
 * this form; each space's own weights take the step. (The
 * read space's candidate adds the output term, in its own
 * stage above.) */
static int grown_learn_full_hemi(grown_learn_full_ctx *c,
				 const udec_matrix *w, float *cand_out)
{
	udec_matrix grad;
	udec_matrix tmp;
	if(grown_learn_grad_pair(c->gm, &grad, &tmp,
				 GEN_GROWN_CONTEXT_DIM,
				 GEN_GROWN_LATENT_DIM) != 0)
		return -1;
	for(int t = 0; t < c->cycles; t++)
	{
		uint8_t *dm_t = c->dm_block + (size_t)t *
						      GEN_GROWN_CONTEXT_DIM *
						      GROWN_VB;
		if(grown_grad_outer(&grad, dm_t,
				    GEN_GROWN_CONTEXT_DIM,
				    c->ws.h_stash[t],
				    GEN_GROWN_LATENT_DIM, &tmp) != 0)
			return -1;
	}
	return grown_form_candidate(c->gm, w, &grad, c->lr_val,
				    cand_out, 524288u);
}

/* Latent candidate: the per-cycle latent gradients over the
 * state trace; the trailing scratch reset is the original
 * transaction's (the commit works from the candidate blocks
 * and the grid, not the scratch). */
static int grown_learn_full_latent(grown_learn_full_ctx *c)
{
	udec_matrix grad;
	udec_matrix tmp;
	if(grown_learn_grad_pair(c->gm, &grad, &tmp,
				 GEN_GROWN_LATENT_DIM,
				 GEN_GROWN_LATENT_DIM) != 0)
		return -1;
	for(int t = 0; t < c->cycles; t++)
	{
		uint8_t *du_t = c->du_block + (size_t)t *
						      GEN_GROWN_LATENT_DIM *
						      GROWN_VB;
		if(grown_grad_outer(&grad, du_t,
				    GEN_GROWN_LATENT_DIM,
				    c->ws.h_stash[t],
				    GEN_GROWN_LATENT_DIM, &tmp) != 0)
			return -1;
	}
	if(grown_form_candidate(c->gm, &c->gm->latent, &grad,
				c->lr_val,
				c->gm->cand[GEN_SPACE_LATENT],
				4194304u) != 0)
		return -1;
	udec_arena_reset(&c->gm->scratch);
	return 0;
}

/* One space's commit, with the census accumulated. */
static void grown_commit_one_full(grown_learn_full_ctx *c,
				  int space, int rule,
				  uint64_t seed,
				  gen_grown_learn_result *res)
{
	gen_u16_diag dg;
	gen_gstate_apply_space(c->gm->gs, space, c->gm->cand[space],
			       rule, seed, &dg);
	c->gm->last_moved[space] = dg.proposed_moved;
	c->gm->last_clamp[space] = dg.clamp_events;
	c->gm->last_sat[space] = dg.sat_candidate;
	if(res)
	{
		res->proposed_moved += dg.proposed_moved;
		res->clamp_events += dg.clamp_events;
		res->sat_candidate += dg.sat_candidate;
	}
}

/* Commit, in canonical space order: every candidate already
 * formed, so the applies below are the transaction's only
 * grid writes. */
static void grown_learn_full_commit(grown_learn_full_ctx *c,
				    int rule, uint64_t seed,
				    gen_grown_learn_result *res)
{
	if(res)
	{
		res->proposed_moved = 0;
		res->clamp_events = 0;
		res->sat_candidate = 0;
	}
	grown_commit_one_full(c, GEN_SPACE_LEFT, rule, seed, res);
	grown_commit_one_full(c, GEN_SPACE_RIGHT, rule, seed, res);
	grown_commit_one_full(c, GEN_SPACE_JEPA, rule, seed, res);
	grown_commit_one_full(c, GEN_SPACE_JSPACE, rule, seed, res);
	grown_commit_one_full(c, GEN_SPACE_LATENT, rule, seed, res);
}

/* Finish: reload the library view (all six loaded matrices)
 * from the committed grid, then the post loss and the JEPA
 * grade mean, in library ops. */
static int grown_learn_full_finish(grown_learn_full_ctx *c,
				   gen_grown_learn_result *res)
{
	static const char *const INV_CYCLES[GEN_GROWN_CYCLES_MAX + 1] =
		{ "", "1", "0.5", "0.333333333333", "0.25" };
	uint8_t y2[GEN_GROWN_CONTEXT_DIM * GROWN_VB];
	uint8_t gacc[GROWN_VB];
	uint8_t gmean[GROWN_VB];
	uint8_t cinv[GROWN_VB];
	if(grown_load_all(c->gm) != 0) return -1;
	if(grown_load_hemispheres(c->gm) != 0) return -1;
	if(gen_grown_forward_full(c->gm, c->h0, c->cycles, NULL, y2,
				  NULL) != 0)
		return -1;
	if(res)
		res->loss_post = grown_mse(y2, c->target,
					   GEN_GROWN_CONTEXT_DIM,
					   c->gm->inv256, c->dbuf,
					   c->sbuf, c->loss_val);
	memset(gacc, 0, sizeof gacc);
	for(int t = 0; t < c->cycles; t++)
		(void)udec_add(UDEC16, gacc, c->ws.grade_val[t], gacc);
	if(udec_parse(UDEC16, INV_CYCLES[c->cycles], cinv) !=
		    UDEC_OK ||
	    udec_mul(UDEC16, gacc, cinv, gmean) != UDEC_OK)
		return -1;
	if(res) res->jepa_grade_mean = grown_value_to_float(gmean);
	return 0;
}

int gen_grown_learn_full(gen_grown *gm, const uint8_t *h0,
			 const uint8_t *target, int cycles,
			 const char *lr_text, int rule,
			 uint64_t seed, gen_grown_learn_result *res)
{
	grown_learn_full_ctx c;
	GEN_ASSERT(gm != NULL && h0 != NULL && target != NULL);
	GEN_ASSERT(lr_text != NULL);
	if(cycles < 1 || cycles > GEN_GROWN_CYCLES_MAX) return -1;
	if(res)
	{
		res->threads_requested =
			(uint32_t)gen_th_threads_requested();
		res->threads_effective =
			(uint32_t)gen_th_threads_effective();
	}
	if(grown_learn_full_begin(&c, gm, h0, target, cycles,
				  lr_text) != 0)
		return -1;
	if(grown_learn_full_trunk(&c, res) != 0) return -1;
	if(grown_learn_full_backward(&c) != 0) return -1;
	if(grown_learn_full_jepa(&c) != 0) return -1;
	if(grown_learn_full_jread(&c) != 0) return -1;
	if(grown_learn_full_jwrite(&c) != 0) return -1;
	if(grown_learn_full_hemi(&c, &gm->hemi_l,
				 gm->cand[GEN_SPACE_LEFT]) != 0)
		return -1;
	if(grown_learn_full_hemi(&c, &gm->hemi_r,
				 gm->cand[GEN_SPACE_RIGHT]) != 0)
		return -1;
	if(grown_learn_full_latent(&c) != 0) return -1;
	grown_learn_full_commit(&c, rule, seed, res);
	return grown_learn_full_finish(&c, res);
}

/* ---- Item 1 harness additions ---- */

void gen_grown_set_ledger_read(gen_grown *gm, int on)
{
	GEN_ASSERT(gm != NULL);
	gm->ledger_read = on ? 1 : 0;
}

uint64_t gen_grown_last_moved(const gen_grown *gm, int space)
{
	GEN_ASSERT(gm != NULL);
	GEN_ASSERT(space >= 0 && space < GEN_SPACE_COUNT);
	return gm->last_moved[space];
}

uint64_t gen_grown_last_clamp(const gen_grown *gm, int space)
{
	GEN_ASSERT(gm != NULL);
	GEN_ASSERT(space >= 0 && space < GEN_SPACE_COUNT);
	return gm->last_clamp[space];
}

uint64_t gen_grown_last_sat(const gen_grown *gm, int space)
{
	GEN_ASSERT(gm != NULL);
	GEN_ASSERT(space >= 0 && space < GEN_SPACE_COUNT);
	return gm->last_sat[space];
}

int gen_grown_reload(gen_grown *gm)
{
	GEN_ASSERT(gm != NULL);
	if(grown_load_all(gm) != 0) return -1;
	if(gm->hemi.cap != 0 && grown_load_hemispheres(gm) != 0)
		return -1;
	return 0;
}

int gen_grown_validate_full(gen_grown *gm, const uint8_t *h0,
			    int cycles, const uint8_t *target,
			    float *loss_out)
{
	grown_ws_full ws;
	uint8_t ybuf[GEN_GROWN_CONTEXT_DIM * GROWN_VB];
	uint8_t dbuf[GEN_GROWN_SKETCH_DIM * GROWN_VB];
	uint8_t sbuf[GEN_GROWN_SKETCH_DIM * GROWN_VB];
	uint8_t loss_val[GROWN_VB];
	uint8_t *hfin;
	GEN_ASSERT(gm != NULL && h0 != NULL && target != NULL);
	GEN_ASSERT(loss_out != NULL);
	if(gm->hemi.cap == 0) return -1;
	if(cycles < 1 || cycles > GEN_GROWN_CYCLES_MAX) return -1;
	if(grown_ws_full_init(gm, &ws, 0) != 0) return -1;
	hfin = grown_vec(&gm->act, GEN_GROWN_LATENT_DIM);
	if(!hfin) return -1;
	if(grown_run_full(gm, h0, cycles, &ws, hfin, NULL) != 0)
		return -1;
	if(grown_matvec_par(&gm->jread, hfin, ybuf) != UDEC_OK)
		return -1;
	*loss_out = grown_mse(ybuf, target, GEN_GROWN_CONTEXT_DIM,
			      gm->inv256, dbuf, sbuf, loss_val);
	return 0;
}

/* ---- Timing Handshake configuration (design Sections 5, 10) ----
 *
 * Thread count is an execution parameter, recorded in the
 * forward and learn results as metadata; under the
 * determinism contract it must not move any number. The
 * configuration itself lives in the gen_th layer; these
 * entry points are the grown model's surface for it. */

void gen_grown_set_threads(unsigned requested)
{
	gen_th_set_threads(requested);
}

unsigned gen_grown_threads_requested(void)
{
	return gen_th_threads_requested();
}

unsigned gen_grown_threads_effective(void)
{
	return gen_th_threads_effective();
}
