/* test_th_q1.c - Timing Handshake qualification Q1: library
 * partitioned-call identity and concurrent-call reentrancy
 * (TIMING-HANDSHAKE-CARL-DESIGN.md, Section 10).
 *
 * For every library entry point the threaded path uses:
 *   (a) a whole call equals the concatenation of row-block /
 *       element-range calls over the same operands, byte for
 *       byte, at the cycle's shapes; and
 *   (b) the same entry points called concurrently on disjoint
 *       operands from 8 workers produce byte-identical
 *       results to the serial calls.
 * An entry point failing either half stays whole-call and
 * serial in the threaded build, named in the qualification
 * report. This test is the evidence; it exercises the library
 * directly, at the partition shapes the production job
 * functions use (submatrix views over row ranges, pointer
 * ranges over element ranges).
 * Usage: test_th_q1 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define UDEC_STATIC 1
#include "udec.h"
#include "udec_batch.h"
#include "udec_conv.h"
#include "udec_matrix.h"

#include "gen_th.h"
#include "mjolnir/mj_par.h"

static int fails = 0;

static void check(int ok, const char *what)
{
	printf("%s: %s\n", ok ? "ok" : "FAIL", what);
	if(!ok) fails++;
}

/* Deterministic UDEC16 values from the tree's stream rule. */
typedef struct th_rng {
	uint64_t z;
} th_rng;

static float th_xavier(th_rng *r, float bound)
{
	uint64_t z;
	r->z += 0x9E3779B97F4A7C15ull;
	z = r->z;
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
	z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
	z = z ^ (z >> 31);
	return (float)((double)(z >> 40) / 16777216.0 - 0.5) * 2.f *
	       bound;
}

static void fill_mat(udec_matrix *m, uint64_t seed, float bound)
{
	th_rng r;
	r.z = seed;
	for(size_t i = 0; i < m->rows * m->cols; i++)
	{
		uint32_t bits;
		float f = th_xavier(&r, bound);
		memcpy(&bits, &f, sizeof bits);
		(void)udec_from_binary_float_bits(
			UDEC16, UDEC_FP_FMT_FP32, bits,
			m->data + i * 8);
	}
}

static void fill_vec(uint8_t *v, uint32_t n, uint64_t seed,
		     float bound)
{
	th_rng r;
	r.z = seed;
	for(uint32_t i = 0; i < n; i++)
	{
		uint32_t bits;
		float f = th_xavier(&r, bound);
		memcpy(&bits, &f, sizeof bits);
		(void)udec_from_binary_float_bits(
			UDEC16, UDEC_FP_FMT_FP32, bits,
			v + (size_t)i * 8);
	}
}

static udec_matrix view_of(const udec_matrix *m, uint32_t lo,
			   uint32_t hi)
{
	udec_matrix v;
	v.w = m->w;
	v.rows = (size_t)(hi - lo);
	v.cols = m->cols;
	v.data = m->data + (size_t)lo * m->cols * 8;
	return v;
}

/* ---- (a) partitioned identity, per entry point ---- */

typedef struct mv_ctx {
	const udec_matrix *a;
	const uint8_t *x;
	uint8_t *y;
} mv_ctx;

static void mv_job(void *vctx, uint32_t lo, uint32_t hi)
{
	mv_ctx *c = (mv_ctx *)vctx;
	udec_matrix sub = view_of(c->a, lo, hi);
	(void)udec_matrix_matvec(&sub, c->x,
				 c->y + (size_t)lo * 8);
}

static void test_matvec(udec_arena *ar, uint32_t rows,
			uint32_t cols, const char *tag)
{
	udec_matrix a;
	uint8_t *x = (uint8_t *)malloc((size_t)cols * 8);
	uint8_t *y1 = (uint8_t *)malloc((size_t)rows * 8);
	uint8_t *y2 = (uint8_t *)malloc((size_t)rows * 8);
	char what[128];
	check(x && y1 && y2, "matvec buffers");
	(void)udec_matrix_init(ar, &a, UDEC16, rows, cols);
	fill_mat(&a, 1000 + rows, 0.05f);
	fill_vec(x, cols, 77, 0.05f);
	(void)udec_matrix_matvec(&a, x, y1);
	{
		mv_ctx c;
		c.a = &a;
		c.x = x;
		c.y = y2;
		gen_th_set_threads(8);
		gen_th_par_for(rows, cols, mv_job, &c);
	}
	snprintf(what, sizeof what, "matvec partitioned identity %s",
		 tag);
	check(!memcmp(y1, y2, (size_t)rows * 8), what);
	free(x);
	free(y1);
	free(y2);
}

typedef struct mm_ctx {
	const udec_matrix *a;
	const udec_matrix *b;
	udec_matrix *out;
} mm_ctx;

static void mm_job(void *vctx, uint32_t lo, uint32_t hi)
{
	mm_ctx *c = (mm_ctx *)vctx;
	udec_matrix av = view_of(c->a, lo, hi);
	udec_matrix ov = view_of(c->out, lo, hi);
	(void)udec_matrix_matmul(&av, c->b, &ov);
}

static void test_matmul(udec_arena *ar)
{
	udec_matrix a, b, o1, o2;
	(void)udec_matrix_init(ar, &a, UDEC16, 256, 128);
	(void)udec_matrix_init(ar, &b, UDEC16, 128, 512);
	(void)udec_matrix_init(ar, &o1, UDEC16, 256, 512);
	(void)udec_matrix_init(ar, &o2, UDEC16, 256, 512);
	fill_mat(&a, 5, 0.05f);
	fill_mat(&b, 6, 0.05f);
	(void)udec_matrix_matmul(&a, &b, &o1);
	{
		mm_ctx c;
		c.a = &a;
		c.b = &b;
		c.out = &o2;
		gen_th_set_threads(8);
		gen_th_par_for(256, 128, mm_job, &c);
	}
	check(!memcmp(o1.data, o2.data, (size_t)256 * 512 * 8),
	      "matmul partitioned identity 256x128 by 128x512");
	/* The candidate outer product's own shape: (n x 1)(1 x m). */
	{
		udec_matrix d, r, t1, t2;
		(void)udec_matrix_init(ar, &d, UDEC16, 2048, 1);
		(void)udec_matrix_init(ar, &r, UDEC16, 1, 2048);
		(void)udec_matrix_init(ar, &t1, UDEC16, 2048, 2048);
		(void)udec_matrix_init(ar, &t2, UDEC16, 2048, 2048);
		fill_mat(&d, 7, 0.05f);
		fill_mat(&r, 8, 0.05f);
		(void)udec_matrix_matmul(&d, &r, &t1);
		{
			mm_ctx c;
			c.a = &d;
			c.b = &r;
			c.out = &t2;
			gen_th_par_for(2048, 1, mm_job, &c);
		}
		check(!memcmp(t1.data, t2.data,
			      (size_t)2048 * 2048 * 8),
		      "matmul partitioned identity outer 2048x1 by "
		      "1x2048");
	}
}

typedef struct mop_ctx {
	const udec_matrix *a;
	const udec_matrix *b;
	const uint8_t *s;
	udec_matrix *out;
	int mode;
} mop_ctx;

static void mop_job(void *vctx, uint32_t lo, uint32_t hi)
{
	mop_ctx *c = (mop_ctx *)vctx;
	udec_matrix av = view_of(c->a, lo, hi);
	udec_matrix ov = view_of(c->out, lo, hi);
	if(c->mode == 0)
		(void)udec_matrix_scale(&av, c->s, &ov);
	else if(c->mode == 1)
	{
		udec_matrix bv = view_of(c->b, lo, hi);
		(void)udec_matrix_sub(&av, &bv, &ov);
	}
	else
	{
		udec_matrix bv = view_of(c->b, lo, hi);
		(void)udec_matrix_add(&av, &bv, &ov);
	}
}

static void test_mops(udec_arena *ar)
{
	udec_matrix a, b, o1, o2;
	uint8_t sv[8];
	(void)udec_matrix_init(ar, &a, UDEC16, 512, 2048);
	(void)udec_matrix_init(ar, &b, UDEC16, 512, 2048);
	(void)udec_matrix_init(ar, &o1, UDEC16, 512, 2048);
	(void)udec_matrix_init(ar, &o2, UDEC16, 512, 2048);
	fill_mat(&a, 11, 0.05f);
	fill_mat(&b, 12, 0.05f);
	(void)udec_parse(UDEC16, "2", sv);
	for(int mode = 0; mode < 3; mode++)
	{
		char what[96];
		mop_ctx c;
		if(mode == 0)
			(void)udec_matrix_scale(&a, sv, &o1);
		else if(mode == 1)
			(void)udec_matrix_sub(&a, &b, &o1);
		else
			(void)udec_matrix_add(&a, &b, &o1);
		c.a = &a;
		c.b = &b;
		c.s = sv;
		c.out = &o2;
		c.mode = mode;
		gen_th_set_threads(8);
		gen_th_par_for(512, 2048, mop_job, &c);
		snprintf(what, sizeof what,
			 "matrix %s partitioned identity",
			 mode == 0 ? "scale" : mode == 1 ? "sub"
							 : "add");
		check(!memcmp(o1.data, o2.data,
			      (size_t)512 * 2048 * 8),
		      what);
	}
}

typedef struct batch_ctx {
	const uint8_t *a;
	const uint8_t *b;
	uint8_t *out;
	int mode;
} batch_ctx;

static void batch_job(void *vctx, uint32_t lo, uint32_t hi)
{
	batch_ctx *c = (batch_ctx *)vctx;
	uint32_t n = hi - lo;
	const uint8_t *a = c->a + (size_t)lo * 8;
	const uint8_t *b = c->b + (size_t)lo * 8;
	uint8_t *o = c->out + (size_t)lo * 8;
	if(c->mode == 0)
		(void)udec_add_batch(UDEC16, a, b, o, n);
	else if(c->mode == 1)
		(void)udec_sub_batch(UDEC16, a, b, o, n);
	else
		(void)udec_mul_batch(UDEC16, a, b, o, n);
}

static void test_batch(void)
{
	uint32_t n = 1048576;
	uint8_t *a = (uint8_t *)malloc((size_t)n * 8);
	uint8_t *b = (uint8_t *)malloc((size_t)n * 8);
	uint8_t *o1 = (uint8_t *)malloc((size_t)n * 8);
	uint8_t *o2 = (uint8_t *)malloc((size_t)n * 8);
	check(a && b && o1 && o2, "batch buffers");
	fill_vec(a, n, 21, 0.05f);
	fill_vec(b, n, 22, 0.05f);
	for(int mode = 0; mode < 3; mode++)
	{
		char what[96];
		batch_ctx c;
		if(mode == 0)
			(void)udec_add_batch(UDEC16, a, b, o1, n);
		else if(mode == 1)
			(void)udec_sub_batch(UDEC16, a, b, o1, n);
		else
			(void)udec_mul_batch(UDEC16, a, b, o1, n);
		c.a = a;
		c.b = b;
		c.out = o2;
		c.mode = mode;
		gen_th_set_threads(8);
		gen_th_par_for(n, 1, batch_job, &c);
		snprintf(what, sizeof what,
			 "batch %s partitioned identity",
			 mode == 0 ? "add" : mode == 1 ? "sub" : "mul");
		check(!memcmp(o1, o2, (size_t)n * 8), what);
	}
	free(a);
	free(b);
	free(o1);
	free(o2);
}

typedef struct conv_ctx {
	const uint8_t *in;
	float *out;
} conv_ctx;

static void conv_job(void *vctx, uint32_t lo, uint32_t hi)
{
	conv_ctx *c = (conv_ctx *)vctx;
	for(uint32_t i = lo; i < hi; i++)
	{
		uint64_t bits = 0;
		uint32_t b32;
		(void)udec_to_binary_float_bits(
			UDEC16, UDEC_FP_FMT_FP32,
			c->in + (size_t)i * 8, &bits);
		b32 = (uint32_t)bits;
		memcpy(c->out + i, &b32, sizeof b32);
	}
}

static void test_conv(void)
{
	uint32_t n = 524288;
	uint8_t *in = (uint8_t *)malloc((size_t)n * 8);
	float *o1 = (float *)malloc((size_t)n * sizeof(float));
	float *o2 = (float *)malloc((size_t)n * sizeof(float));
	check(in && o1 && o2, "conv buffers");
	fill_vec(in, n, 31, 0.05f);
	{
		conv_ctx c;
		c.in = in;
		c.out = o1;
		conv_job(&c, 0, n);
		c.out = o2;
		gen_th_set_threads(8);
		gen_th_par_for(n, 1, conv_job, &c);
	}
	check(!memcmp(o1, o2, (size_t)n * sizeof(float)),
	      "to_binary_float_bits partitioned identity");
	free(in);
	free(o1);
	free(o2);
}

/* ---- (b) concurrent reentrancy on disjoint operands ---- */

#define REENT_WORKERS 8
#define REENT_ITERS 20

typedef struct reent_slot {
	udec_matrix a; /* 256 x 2048, own arena slice */
	uint8_t *x;
	uint8_t *y;
	uint8_t *ref;
	int bad;
} reent_slot;

typedef struct reent_ctx {
	reent_slot *slots;
} reent_ctx;

static void reent_job(void *vctx, uint32_t lo, uint32_t hi)
{
	reent_ctx *c = (reent_ctx *)vctx;
	for(uint32_t i = lo; i < hi; i++)
	{
		reent_slot *s = &c->slots[i];
		for(int it = 0; it < REENT_ITERS; it++)
		{
			if(udec_matrix_matvec(&s->a, s->x, s->y) !=
			   UDEC_OK)
			{
				s->bad = 1;
				return;
			}
			if(memcmp(s->y, s->ref, (size_t)256 * 8))
			{
				s->bad = 1;
				return;
			}
		}
	}
}

static void test_reentrancy(void)
{
	udec_arena ar;
	reent_slot slots[REENT_WORKERS];
	reent_ctx c;
	check(udec_arena_init(&ar, 400000000u) == UDEC_OK,
	      "reentrancy arena");
	for(int i = 0; i < REENT_WORKERS; i++)
	{
		slots[i].x = (uint8_t *)malloc((size_t)2048 * 8);
		slots[i].y = (uint8_t *)malloc((size_t)256 * 8);
		slots[i].ref = (uint8_t *)malloc((size_t)256 * 8);
		slots[i].bad = 0;
		(void)udec_matrix_init(&ar, &slots[i].a, UDEC16,
				       256, 2048);
		fill_mat(&slots[i].a, 500 + (uint64_t)i, 0.05f);
		fill_vec(slots[i].x, 2048, 900 + (uint64_t)i, 0.05f);
		(void)udec_matrix_matvec(&slots[i].a, slots[i].x,
					 slots[i].ref);
	}
	c.slots = slots;
	mj_par_for(REENT_WORKERS, REENT_WORKERS, reent_job, &c);
	for(int i = 0; i < REENT_WORKERS; i++)
	{
		check(!slots[i].bad, "concurrent matvec matches serial");
		free(slots[i].x);
		free(slots[i].y);
		free(slots[i].ref);
	}
	udec_arena_destroy(&ar);
}

int main(void)
{
	udec_arena ar;
	check(udec_init() == UDEC_OK, "udec_init");
	check(udec_arena_init(&ar, 400000000u) == UDEC_OK,
	      "identity arena");
	test_matvec(&ar, 2048, 2048, "2048x2048");
	udec_arena_reset(&ar);
	test_matvec(&ar, 256, 2048, "256x2048");
	udec_arena_reset(&ar);
	test_matvec(&ar, 2048, 256, "2048x256");
	udec_arena_reset(&ar);
	test_matvec(&ar, 512, 2048, "512x2048");
	udec_arena_reset(&ar);
	test_matmul(&ar);
	udec_arena_reset(&ar);
	test_mops(&ar);
	udec_arena_destroy(&ar);
	test_batch();
	test_conv();
	test_reentrancy();
	if(fails)
	{
		printf("TH Q1: FAIL (%d)\n", fails);
		return 1;
	}
	printf("TH Q1: PASS\n");
	return 0;
}
