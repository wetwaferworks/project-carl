/* UDEC16-native training state. See gen_u16train.h for the format
 * contract, the scale policy, and the two update rules. The draw
 * below is an independent scalar implementation of the attested draw
 * contract, version 1 (the construction documented in the AVX branch
 * header, PCHIE_UDEC_DRAW_ALGORITHM_VERSION 1, and implemented the
 * same way by the Item 2 battery); the stochastic rounding mirrors
 * that battery's magnitude rule exactly. */
#include "genesis/gen_u16train.h"

#include "genesis/gen_udec16.h"
#include "mjolnir/mj_hash.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct gen_u16state {
	uint8_t *codes[GEN_FAM_COUNT];	/* ngr * GROUP uint16 codes, LE */
	float *scales[GEN_FAM_COUNT];	/* ngr fp32 group scales */
	int ngroups[GEN_FAM_COUNT];
};

static int u16_clamp_h(long h)
{
	if(h > GEN_UDEC16_HMAX)
		return GEN_UDEC16_HMAX;
	if(h < -GEN_UDEC16_HMAX)
		return -GEN_UDEC16_HMAX;
	return (int)h;
}

static void u16_put(uint8_t *gp, int k, unsigned c)
{
	gp[2 * k] = (uint8_t)(c & 0xffu);
	gp[2 * k + 1] = (uint8_t)(c >> 8);
}

static unsigned u16_get(const uint8_t *gp, int k)
{
	return (unsigned)gp[2 * k] | ((unsigned)gp[2 * k + 1] << 8);
}

static uint64_t u16_draw64(uint64_t seed, uint64_t idx)
{
	uint64_t z = seed + 0x9E3779B97F4A7C15ull * (idx + 1);
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
	z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
	return z ^ (z >> 31);
}

static long u16_stoch_round(float y, uint64_t seed, uint64_t identity)
{
	if(y == 0.f) return 0;
	long double a = fabsl((long double)y);
	long double fl = floorl(a);
	double f = (double)(a - fl);
	uint32_t w = (uint32_t)(u16_draw64(seed, identity) >> 32);
	long mag = (long)fl;
	if((long double)w < (long double)f * 4294967296.0L) mag++;
	return y < 0.f ? -mag : mag;
}

gen_u16state *gen_u16state_create(void)
{
	gen_u16state *s = (gen_u16state *)calloc(1, sizeof(*s));
	if(!s) return NULL;
	for(int f = 0; f < GEN_FAM_COUNT; f++)
	{
		int ng = gen_udec16_groups((int)gen_model_family_count(f));
		s->ngroups[f] = ng;
		s->codes[f] = (uint8_t *)malloc((size_t)ng * GEN_UDEC16_GROUP * 2);
		s->scales[f] = (float *)malloc((size_t)ng * sizeof(float));
		if(!s->codes[f] || !s->scales[f])
		{
			gen_u16state_free(s);
			return NULL;
		}
		for(int g = 0; g < ng; g++)
		{
			s->scales[f][g] = 1.f;
			for(int k = 0; k < GEN_UDEC16_GROUP; k++)
				u16_put(s->codes[f] + (size_t)g * (GEN_UDEC16_GROUP * 2),
					k, GEN_UDEC16_HMAX);
		}
	}
	return s;
}

void gen_u16state_free(gen_u16state *s)
{
	if(!s) return;
	for(int f = 0; f < GEN_FAM_COUNT; f++)
	{
		free(s->codes[f]);
		free(s->scales[f]);
	}
	free(s);
}

void gen_u16state_init_from_model(gen_u16state *s, const gen_model *m)
{
	for(int f = 0; f < GEN_FAM_COUNT; f++)
		gen_udec16_quant_row(gen_model_params_const(m, f),
				     (int)gen_model_family_count(f),
				     s->codes[f], s->scales[f]);
}

void gen_u16state_decode(const gen_u16state *s, gen_model *m)
{
	for(int f = 0; f < GEN_FAM_COUNT; f++)
		gen_udec16_decode_row(s->codes[f], s->scales[f],
				      (int)gen_model_family_count(f),
				      gen_model_params(m, f));
}

void gen_u16state_copy(gen_u16state *dst, const gen_u16state *src)
{
	for(int f = 0; f < GEN_FAM_COUNT; f++)
	{
		memcpy(dst->codes[f], src->codes[f],
		       (size_t)src->ngroups[f] * GEN_UDEC16_GROUP * 2);
		memcpy(dst->scales[f], src->scales[f],
		       (size_t)src->ngroups[f] * sizeof(float));
	}
}

int gen_u16state_groups(const gen_u16state *s, int family)
{
	if(!s || family < 0 || family >= GEN_FAM_COUNT) return 0;
	return s->ngroups[family];
}

float gen_u16state_scale(const gen_u16state *s, int family, int g)
{
	if(!s || family < 0 || family >= GEN_FAM_COUNT) return 0.f;
	if(g < 0 || g >= s->ngroups[family]) return 0.f;
	return s->scales[family][g];
}

int gen_u16state_count(const gen_u16state *s, int family, size_t k)
{
	if(!s || family < 0 || family >= GEN_FAM_COUNT) return 0;
	if(k >= gen_model_family_count(family)) return 0;
	const uint8_t *gp = s->codes[family]
		+ (k / GEN_UDEC16_GROUP) * (GEN_UDEC16_GROUP * 2);
	return (int)u16_get(gp, (int)(k % GEN_UDEC16_GROUP)) - GEN_UDEC16_HMAX;
}

uint64_t gen_u16state_bytes(const gen_u16state *s)
{
	uint64_t total = 0;
	if(!s) return 0;
	for(int f = 0; f < GEN_FAM_COUNT; f++)
		total += (uint64_t)s->ngroups[f]
			* (GEN_UDEC16_GROUP * 2 + sizeof(float));
	return total;
}

void gen_u16state_digest(const gen_u16state *s, char out[65])
{
	mj_sha256_ctx c;
	mj_sha256_init(&c);
	for(int f = 0; f < GEN_FAM_COUNT; f++)
	{
		mj_sha256_update(&c, s->scales[f],
				 (size_t)s->ngroups[f] * sizeof(float));
		mj_sha256_update(&c, s->codes[f],
				 (size_t)s->ngroups[f] * GEN_UDEC16_GROUP * 2);
	}
	uint8_t dig[MJ_SHA256_LEN];
	mj_sha256_final(&c, dig);
	static const char hexd[] = "0123456789abcdef";
	for(int i = 0; i < 32; i++)
	{
		out[2 * i] = hexd[dig[i] >> 4];
		out[2 * i + 1] = hexd[dig[i] & 15];
	}
	out[64] = '\0';
}

void gen_u16state_apply_update(const gen_u16state *start,
			       const gen_model *cand, int rule,
			       uint64_t seed, gen_u16state *cand_state,
			       gen_u16_diag *diag)
{
	gen_u16_diag d;
	memset(&d, 0, sizeof d);
	gen_u16state_copy(cand_state, start);
	uint64_t identity_base = 0;
	for(int f = 0; f < GEN_FAM_COUNT; f++)
	{
		size_t cnt = gen_model_family_count(f);
		const float *w = gen_model_params_const(cand, f);
		int ng = start->ngroups[f];
		for(int g = 0; g < ng; g++)
		{
			float sd = start->scales[f][g];
			int zs = !(sd > 0.f);
			if(zs) d.zero_scale_groups++;
			uint8_t *gp = cand_state->codes[f]
				+ (size_t)g * (GEN_UDEC16_GROUP * 2);
			const uint8_t *sp = start->codes[f]
				+ (size_t)g * (GEN_UDEC16_GROUP * 2);
			size_t lo = (size_t)g * GEN_UDEC16_GROUP;
			size_t hi = lo + GEN_UDEC16_GROUP <= cnt
				? lo + GEN_UDEC16_GROUP : cnt;
			for(size_t k = lo; k < hi; k++)
			{
				int j = (int)(k - lo);
				int cur = (int)u16_get(sp, j) - GEN_UDEC16_HMAX;
				long rounded = 0;
				if(!zs)
				{
					float y = (w[k] / sd) * 100.f;
					rounded = rule == GEN_U16_STOCH
						? u16_stoch_round(y, seed,
								  identity_base + k)
						: (long)rintf(y);
					if(rounded > GEN_UDEC16_HMAX
					   || rounded < -GEN_UDEC16_HMAX)
						d.clamp_events++;
				}
				int next = u16_clamp_h(rounded);
				if(next == GEN_UDEC16_HMAX
				   || next == -GEN_UDEC16_HMAX)
					d.sat_candidate++;
				if(next != cur) d.proposed_moved++;
				u16_put(gp, j, (unsigned)(next + GEN_UDEC16_HMAX));
			}
		}
		identity_base += cnt;
	}
	if(diag) *diag = d;
}

int gen_u16state_save(const gen_u16state *s, const void *extra,
		      size_t extra_len, const char *path)
{
	FILE *f = fopen(path, "wb");
	if(!f) return -1;
	int rc = -1;
	uint32_t ver = 2u;
	uint64_t elen = (uint64_t)extra_len;
	if(fwrite("GNCK2", 1, 5, f) != 5) goto done;
	if(fwrite(&ver, sizeof ver, 1, f) != 1) goto done;
	for(int fam = 0; fam < GEN_FAM_COUNT; fam++)
	{
		uint64_t cnt = (uint64_t)gen_model_family_count(fam);
		uint64_t ngr = (uint64_t)s->ngroups[fam];
		int ok = fwrite(&cnt, sizeof cnt, 1, f) == 1
			&& fwrite(&ngr, sizeof ngr, 1, f) == 1
			&& fwrite(s->scales[fam], sizeof(float), (size_t)ngr, f)
				== (size_t)ngr
			&& fwrite(s->codes[fam], 1,
				  (size_t)ngr * GEN_UDEC16_GROUP * 2, f)
				== (size_t)ngr * GEN_UDEC16_GROUP * 2;
		if(!ok) goto done;
	}
	if(fwrite(&elen, sizeof elen, 1, f) != 1) goto done;
	if(elen > 0 && fwrite(extra, 1, (size_t)elen, f) != (size_t)elen)
		goto done;
	{
		int cres = fclose(f);
		f = NULL;
		if(cres == 0) rc = 0;
	}
done:
	if(f) fclose(f);
	return rc;
}
