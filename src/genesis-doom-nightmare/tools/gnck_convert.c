/* gnck_convert.c - Convert a GNCK1 checkpoint to the Item 3 GNCK2
 * format (UDEC16 counts plus fp32 group scales), and measure what
 * the conversion does: file sizes for both formats, the binary16
 * scale equivalent size for the same payload, decoded-vs-original
 * fidelity, the clamping census, and a load-back verification that
 * the written file decodes bit-identically to the in-memory decode.
 *
 * Usage: gnck_convert <in.gnck> <out.gnck2>
 * The input file is never modified. Refuses GNCK2 input (converting
 * twice would quantize an already quantized model). */
#include "genesis/gen_genesis.h"
#include "genesis/gen_udec16.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/stat.h>

static long file_size(const char *path)
{
	GEN_ASSERT(path != NULL);
	struct stat st;
	if(stat(path, &st))
		return -1;
	return (long)st.st_size;
}

static int clamp_count_of(float w, float sd)
{
	GEN_ASSERT(sd != 0.f);
	float q = rintf((w / sd) * 100.f);
	if(q > (float)GEN_UDEC16_HMAX)
		return 1;
	if(q < -(float)GEN_UDEC16_HMAX)
		return 1;
	return 0;
}

/* State shared by the conversion stages: the two checkpoint
 * buffers, the original and load-back models, and the digests and
 * sizes the report stage prints. */
struct conv_run {
	const char *in_path;
	const char *out_path;
	long in_bytes;
	long out_bytes;
	size_t cap;
	size_t extra_len;
	size_t extra2_len;
	uint8_t *extra;
	uint8_t *extra2;
	gen_model *a;
	gen_model *b;
	char digest_a[65];
	char digest_b[65];
	int extra_ok;
};

/* Fidelity totals measured by the measure stage and printed by
 * the report stage. */
struct conv_stats {
	double sum_e;
	double sum_w;
	double max_abs;
	double rel_l2;
	long groups;
	long clamp_groups;
	long clamp_elems;
	long zero_scale_groups;
	long bit_mismatch;
};

static void conv_stats_init(struct conv_stats *s)
{
	GEN_ASSERT(s != NULL);
	s->sum_e = 0.0;
	s->sum_w = 0.0;
	s->max_abs = 0.0;
	s->rel_l2 = 0.0;
	s->groups = 0;
	s->clamp_groups = 0;
	s->clamp_elems = 0;
	s->zero_scale_groups = 0;
	s->bit_mismatch = 0;
	GEN_ASSERT(s->groups == 0 && s->bit_mismatch == 0 && s->sum_e == 0.0 && s->sum_w == 0.0);
}

/* Stage: read the input's first bytes and refuse anything that is
 * not a GNCK1 checkpoint. Returns 0 when the input may proceed. */
static int conv_check_input(const char *in_path)
{
	GEN_ASSERT(in_path != NULL);
	FILE *f = fopen(in_path, "rb");
	if(!f)
	{
		fprintf(stderr, "cannot open %s\n", in_path);
		return 1;
	}
	char magic[5];
	size_t got = fread(magic, 1, 5, f);
	int crc = fclose(f);
	if(got != 5 || crc != 0 || memcmp(magic, "GNCK1", 5))
	{
		fprintf(stderr, "input is not a GNCK1 checkpoint; refusing\n");
		return 1;
	}
	return 0;
}

/* Stage: allocate the checkpoint buffers and models, load the
 * GNCK1 input, save it as GNCK2, and load the written file back.
 * The two buffers are allocated in this stage's leading
 * declaration block, sized from the input size, owned by the run
 * and freed by main. Returns 0 on success. */
static int conv_load_convert_loadback(struct conv_run *r)
{
	long in_bytes = file_size(r->in_path);
	size_t cap = in_bytes > 0 ? (size_t)in_bytes : 1;
	uint8_t *extra = (uint8_t *)malloc(cap);
	uint8_t *extra2 = (uint8_t *)malloc(cap);
	gen_model *a = gen_model_create();
	gen_model *b = gen_model_create();
	GEN_ASSERT(r != NULL && r->in_path != NULL && r->out_path != NULL);
	r->in_bytes = in_bytes;
	r->cap = cap;
	r->extra = extra;
	r->extra2 = extra2;
	r->a = a;
	r->b = b;
	if(!r->extra || !r->extra2 || !r->a || !r->b)
	{
		fprintf(stderr, "out of memory\n");
		return 1;
	}
	r->extra_len = 0;
	if(gen_checkpoint_load(r->a, r->extra, r->cap, &r->extra_len, r->in_path))
	{
		fprintf(stderr, "GNCK1 load failed for %s\n", r->in_path);
		return 1;
	}
	GEN_ASSERT(r->extra_len <= r->cap);
	gen_model_digest(r->a, -1, r->digest_a);
	if(gen_checkpoint_save_udec16(r->a, r->extra, r->extra_len, r->out_path))
	{
		fprintf(stderr, "GNCK2 save failed for %s\n", r->out_path);
		return 1;
	}
	r->out_bytes = file_size(r->out_path);
	GEN_ASSERT(r->out_bytes > 0);
	r->extra2_len = 0;
	if(gen_checkpoint_load(r->b, r->extra2, r->cap, &r->extra2_len, r->out_path))
	{
		fprintf(stderr, "GNCK2 load-back failed for %s\n", r->out_path);
		return 1;
	}
	GEN_ASSERT(r->extra2_len <= r->cap);
	gen_model_digest(r->b, -1, r->digest_b);
	GEN_ASSERT(strlen(r->digest_a) == 64 && strlen(r->digest_b) == 64);
	r->extra_ok = r->extra2_len == r->extra_len &&
		!memcmp(r->extra, r->extra2, r->extra_len);
	return 0;
}

/* Count one group's clamped elements at its scale, updating the
 * running element total. Returns 1 when any element clamped. */
static int conv_group_clamped(struct conv_stats *s, const float *w,
	float sd, int n, int base)
{
	GEN_ASSERT(s != NULL && w != NULL);
	GEN_ASSERT(n >= 0 && base >= 0);
	int group_clamped = 0;
	for(int k = 0; k < n; k++)
	{
		float orig = w[(size_t)base + k];
		if(sd > 0.f && clamp_count_of(orig, sd))
		{
			group_clamped = 1;
			s->clamp_elems++;
		}
	}
	return group_clamped;
}

/* Measure one family: quantize and decode its row into the
 * caller's per-family buffers, take the clamping census group by
 * group, and accumulate the decoded-vs-original error totals and
 * the load-back bit mismatches, in the original order. */
static void conv_measure_family(struct conv_run *r, struct conv_stats *s,
	int fam, uint8_t *codes, float *scales, float *dec)
{
	GEN_ASSERT(r != NULL && s != NULL && codes != NULL && scales != NULL && dec != NULL);
	GEN_ASSERT(fam >= 0 && fam < GEN_FAM_COUNT);
	int cols = (int)gen_model_family_count(fam);
	const float *w = gen_model_params_const(r->a, fam);
	const float *wb = gen_model_params_const(r->b, fam);
	GEN_ASSERT(w != NULL && wb != NULL);
	int ng = gen_udec16_groups(cols);
	gen_udec16_quant_row(w, cols, codes, scales);
	gen_udec16_decode_row(codes, scales, cols, dec);
	for(int gi = 0; gi < ng; gi++)
	{
		int n = gi * GEN_UDEC16_GROUP + GEN_UDEC16_GROUP <= cols
			? GEN_UDEC16_GROUP
			: cols - gi * GEN_UDEC16_GROUP;
		GEN_ASSERT(n >= 1 && n <= GEN_UDEC16_GROUP);
		float sd = scales[gi];
		if(!(sd > 0.f))
			s->zero_scale_groups++;
		if(conv_group_clamped(s, w, sd, n, gi * GEN_UDEC16_GROUP))
			s->clamp_groups++;
		s->groups++;
	}
	for(int i = 0; i < cols; i++)
	{
		double d = (double)dec[i] - (double)w[i];
		s->sum_e += d * d;
		s->sum_w += (double)w[i] * (double)w[i];
		if(fabs(d) > s->max_abs)
			s->max_abs = fabs(d);
		if(memcmp(&dec[i], &wb[i], sizeof(float)))
			s->bit_mismatch++;
	}
}

/* The largest family width in the model architecture: the bound
 * every per-family conversion buffer must cover. */
static size_t conv_max_family_cols(void)
{
	size_t max_cols = 0;
	GEN_ASSERT(GEN_FAM_COUNT > 0);
	for(int fam = 0; fam < GEN_FAM_COUNT; fam++)
	{
		size_t cols = gen_model_family_count(fam);
		if(cols > max_cols)
			max_cols = cols;
	}
	GEN_ASSERT(max_cols > 0);
	return max_cols;
}

/* Stage: measure every family in order over shared conversion
 * buffers. The buffers are allocated once in this stage's leading
 * declaration block at the maximum sizes any family reaches
 * (gen_udec16_groups grows with the width, so the widest family
 * bounds the codes and scales buffers too), reused across
 * families, and freed at the end. Returns 0 on success. */
static int conv_measure_all(struct conv_run *r, struct conv_stats *s)
{
	size_t max_cols = conv_max_family_cols();
	int max_ng = gen_udec16_groups((int)max_cols);
	uint8_t *codes = (uint8_t *)malloc((size_t)max_ng * GEN_UDEC16_GROUP * 2);
	float *scales = (float *)malloc((size_t)max_ng * sizeof(float));
	float *dec = (float *)malloc(max_cols * sizeof(float));
	GEN_ASSERT(r != NULL && s != NULL);
	GEN_ASSERT(max_cols > 0 && max_ng > 0);
	if(!codes || !scales || !dec)
	{
		fprintf(stderr, "out of memory\n");
		free(codes);
		free(scales);
		free(dec);
		return 1;
	}
	for(int fam = 0; fam < GEN_FAM_COUNT; fam++)
		conv_measure_family(r, s, fam, codes, scales, dec);
	free(codes);
	free(scales);
	free(dec);
	return 0;
}

/* Stage: print the conversion report. The binary16-scale
 * equivalent of the same payload: identical framing, scales at
 * 2 bytes per group instead of 4. */
static void conv_report(struct conv_run *r, struct conv_stats *s)
{
	GEN_ASSERT(r != NULL && s != NULL);
	GEN_ASSERT(strlen(r->digest_a) == 64 && strlen(r->digest_b) == 64);
	long bin16_bytes = r->out_bytes - s->groups * 2;
	printf("input            %s\n", r->in_path);
	printf("output           %s\n", r->out_path);
	printf("gnck1_bytes      %ld\n", r->in_bytes);
	printf("gnck2_bytes      %ld\n", r->out_bytes);
	printf("bin16_equiv_bytes %ld\n", bin16_bytes);
	printf("delta_fp32_minus_bin16_bytes %ld\n", r->out_bytes - bin16_bytes);
	printf("groups           %ld\n", s->groups);
	printf("extra_len        %zu\n", r->extra_len);
	printf("extra_roundtrip  %s\n", r->extra_ok ? "OK" : "MISMATCH");
	printf("digest_before    %s\n", r->digest_a);
	printf("digest_after     %s\n", r->digest_b);
	printf("rel_l2_decoded_vs_original %.6e\n", s->rel_l2);
	printf("max_abs_err      %.6e\n", s->max_abs);
	printf("clamp_groups     %ld (%.2f%%)\n", s->clamp_groups,
		s->groups > 0 ? 100.0 * (double)s->clamp_groups / (double)s->groups : 0.0);
	printf("clamp_elements   %ld\n", s->clamp_elems);
	printf("zero_scale_groups %ld\n", s->zero_scale_groups);
	printf("loadback_bit_mismatch %ld\n", s->bit_mismatch);
}

int main(int argc, char **argv)
{
	if(argc != 3)
	{
		fprintf(stderr, "usage: gnck_convert <in.gnck> <out.gnck2>\n");
		return 2;
	}
	struct conv_run r;
	struct conv_stats s;
	r.in_path = argv[1];
	r.out_path = argv[2];
	if(strcmp(r.in_path, r.out_path) == 0)
	{
		fprintf(stderr, "gnck_convert: refusing to overwrite input path '%s'\n", r.in_path);
		return 1;
	}
	{
		struct stat sa, sb;
		if(stat(r.in_path, &sa) == 0 && stat(r.out_path, &sb) == 0
		   && sa.st_ino != 0 && sa.st_dev == sb.st_dev && sa.st_ino == sb.st_ino)
		{
			fprintf(stderr, "gnck_convert: input and output refer to the same file\n");
			return 1;
		}
	}
	if(conv_check_input(r.in_path))
		return 1;
	if(conv_load_convert_loadback(&r))
		return 1;
	GEN_ASSERT(r.a != NULL && r.b != NULL && r.extra != NULL && r.extra2 != NULL);
	conv_stats_init(&s);
	/* Fidelity of the representation change, measured on the
	 * loaded parameters family by family over the shared buffers
	 * conv_measure_all allocates once at declaration scope. */
	if(conv_measure_all(&r, &s))
		return 1;
	s.rel_l2 = s.sum_w > 0.0 ? sqrt(s.sum_e / s.sum_w) : 0.0;
	GEN_ASSERT(s.groups > 0 && s.rel_l2 >= 0.0);
	conv_report(&r, &s);
	gen_model_free(r.a);
	gen_model_free(r.b);
	free(r.extra);
	free(r.extra2);
	if(!r.extra_ok || s.bit_mismatch)
		return 1;
	return 0;
}
