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

static long file_size(const char *path)
{
	struct stat st;
	if(stat(path, &st))
		return -1;
	return (long)st.st_size;
}

static int clamp_count_of(float w, float sd)
{
	float q = rintf((w / sd) * 100.f);
	if(q > (float)GEN_UDEC16_HMAX)
		return 1;
	if(q < -(float)GEN_UDEC16_HMAX)
		return 1;
	return 0;
}

int main(int argc, char **argv)
{
	if(argc != 3)
	{
		fprintf(stderr, "usage: gnck_convert <in.gnck> <out.gnck2>\n");
		return 2;
	}
	const char *in_path = argv[1];
	const char *out_path = argv[2];
	{
		FILE *f = fopen(in_path, "rb");
		if(!f)
		{
			fprintf(stderr, "cannot open %s\n", in_path);
			return 1;
		}
		char magic[5];
		size_t got = fread(magic, 1, 5, f);
		fclose(f);
		if(got != 5 || memcmp(magic, "GNCK1", 5))
		{
			fprintf(stderr, "input is not a GNCK1 checkpoint; refusing\n");
			return 1;
		}
	}
	long in_bytes = file_size(in_path);
	size_t cap = in_bytes > 0 ? (size_t)in_bytes : 1;
	uint8_t *extra = (uint8_t *)malloc(cap);
	uint8_t *extra2 = (uint8_t *)malloc(cap);
	gen_model *a = gen_model_create();
	gen_model *b = gen_model_create();
	if(!extra || !extra2 || !a || !b)
	{
		fprintf(stderr, "out of memory\n");
		return 1;
	}
	size_t extra_len = 0;
	if(gen_checkpoint_load(a, extra, cap, &extra_len, in_path))
	{
		fprintf(stderr, "GNCK1 load failed for %s\n", in_path);
		return 1;
	}
	char digest_a[65];
	gen_model_digest(a, -1, digest_a);
	if(gen_checkpoint_save_udec16(a, extra, extra_len, out_path))
	{
		fprintf(stderr, "GNCK2 save failed for %s\n", out_path);
		return 1;
	}
	long out_bytes = file_size(out_path);
	size_t extra2_len = 0;
	if(gen_checkpoint_load(b, extra2, cap, &extra2_len, out_path))
	{
		fprintf(stderr, "GNCK2 load-back failed for %s\n", out_path);
		return 1;
	}
	char digest_b[65];
	gen_model_digest(b, -1, digest_b);
	int extra_ok = extra2_len == extra_len && !memcmp(extra, extra2, extra_len);

	/* Fidelity of the representation change, measured on the loaded
	 * parameters: decode each family in memory and compare against
	 * the original fp32 values, and against the load-back model
	 * (which must agree bit for bit). */
	double sum_e = 0.0;
	double sum_w = 0.0;
	double max_abs = 0.0;
	long groups = 0;
	long clamp_groups = 0;
	long clamp_elems = 0;
	long zero_scale_groups = 0;
	long bit_mismatch = 0;
	for(int fam = 0; fam < GEN_FAM_COUNT; fam++)
	{
		int cols = (int)gen_model_family_count(fam);
		const float *w = gen_model_params_const(a, fam);
		const float *wb = gen_model_params_const(b, fam);
		int ng = gen_udec16_groups(cols);
		uint8_t *codes = (uint8_t *)malloc((size_t)ng * GEN_UDEC16_GROUP * 2);
		float *scales = (float *)malloc((size_t)ng * sizeof(float));
		float *dec = (float *)malloc((size_t)cols * sizeof(float));
		if(!codes || !scales || !dec)
		{
			fprintf(stderr, "out of memory\n");
			return 1;
		}
		gen_udec16_quant_row(w, cols, codes, scales);
		gen_udec16_decode_row(codes, scales, cols, dec);
		for(int gi = 0; gi < ng; gi++)
		{
			int n = gi * GEN_UDEC16_GROUP + GEN_UDEC16_GROUP <= cols
				? GEN_UDEC16_GROUP
				: cols - gi * GEN_UDEC16_GROUP;
			float sd = scales[gi];
			int group_clamped = 0;
			if(!(sd > 0.f))
				zero_scale_groups++;
			for(int k = 0; k < n; k++)
			{
				float orig = w[(size_t)gi * GEN_UDEC16_GROUP + k];
				if(sd > 0.f && clamp_count_of(orig, sd))
				{
					group_clamped = 1;
					clamp_elems++;
				}
			}
			if(group_clamped)
				clamp_groups++;
			groups++;
		}
		for(int i = 0; i < cols; i++)
		{
			double d = (double)dec[i] - (double)w[i];
			sum_e += d * d;
			sum_w += (double)w[i] * (double)w[i];
			if(fabs(d) > max_abs)
				max_abs = fabs(d);
			if(memcmp(&dec[i], &wb[i], sizeof(float)))
				bit_mismatch++;
		}
		free(codes);
		free(scales);
		free(dec);
	}
	double rel_l2 = sum_w > 0.0 ? sqrt(sum_e / sum_w) : 0.0;
	/* The binary16-scale equivalent of the same payload: identical
	 * framing, scales at 2 bytes per group instead of 4. */
	long bin16_bytes = out_bytes - groups * 2;

	printf("input            %s\n", in_path);
	printf("output           %s\n", out_path);
	printf("gnck1_bytes      %ld\n", in_bytes);
	printf("gnck2_bytes      %ld\n", out_bytes);
	printf("bin16_equiv_bytes %ld\n", bin16_bytes);
	printf("delta_fp32_minus_bin16_bytes %ld\n", out_bytes - bin16_bytes);
	printf("groups           %ld\n", groups);
	printf("extra_len        %zu\n", extra_len);
	printf("extra_roundtrip  %s\n", extra_ok ? "OK" : "MISMATCH");
	printf("digest_before    %s\n", digest_a);
	printf("digest_after     %s\n", digest_b);
	printf("rel_l2_decoded_vs_original %.6e\n", rel_l2);
	printf("max_abs_err      %.6e\n", max_abs);
	printf("clamp_groups     %ld (%.2f%%)\n", clamp_groups,
		groups > 0 ? 100.0 * (double)clamp_groups / (double)groups : 0.0);
	printf("clamp_elements   %ld\n", clamp_elems);
	printf("zero_scale_groups %ld\n", zero_scale_groups);
	printf("loadback_bit_mismatch %ld\n", bit_mismatch);
	gen_model_free(a);
	gen_model_free(b);
	free(extra);
	free(extra2);
	if(!extra_ok || bit_mismatch)
		return 1;
	return 0;
}
