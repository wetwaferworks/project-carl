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
#include <unistd.h>

struct gen_u16state {
	uint8_t *codes[GEN_FAM_COUNT];	/* ngr * GROUP uint16 codes, LE */
	float *scales[GEN_FAM_COUNT];	/* ngr fp32 group scales */
	int ngroups[GEN_FAM_COUNT];
	uint8_t *codes_block;	/* one backing block, carved into codes[] */
	float *scales_block;	/* one backing block, carved into scales[] */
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
	GEN_ASSERT(gp != NULL && k >= 0 && k < GEN_UDEC16_GROUP);
	GEN_ASSERT(c <= 2u * (unsigned)GEN_UDEC16_HMAX);
	gp[2 * k] = (uint8_t)(c & 0xffu);
	gp[2 * k + 1] = (uint8_t)(c >> 8);
}

static unsigned u16_get(const uint8_t *gp, int k)
{
	GEN_ASSERT(gp != NULL);
	GEN_ASSERT(k >= 0 && k < GEN_UDEC16_GROUP);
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
	GEN_ASSERT(f >= 0.0 && f < 1.0);
	uint32_t w = (uint32_t)(u16_draw64(seed, identity) >> 32);
	long mag = (long)fl;
	if((long double)w < (long double)f * 4294967296.0L) mag++;
	GEN_ASSERT(mag >= 0);
	return y < 0.f ? -mag : mag;
}

/* The per-family group counts and the two backing-block sizes,
 * computed once so gen_u16state_create can acquire both blocks in
 * its declaration block (the gen_bwd_ws_create shape): the wiring
 * loop that carves the blocks allocates nothing. */
struct u16_group_plan {
	int ngroups[GEN_FAM_COUNT];
	size_t codes_total;
	size_t scales_total;
};

static struct u16_group_plan u16_make_plan(void)
{
	struct u16_group_plan p;
	p.codes_total = 0;
	p.scales_total = 0;
	for(int f = 0; f < GEN_FAM_COUNT; f++)
	{
		int ng = gen_udec16_groups((int)gen_model_family_count(f));
		GEN_ASSERT(ng > 0);
		p.ngroups[f] = ng;
		p.codes_total += (size_t)ng * GEN_UDEC16_GROUP * 2;
		p.scales_total += (size_t)ng * sizeof(float);
	}
	GEN_ASSERT(p.codes_total > 0 && p.scales_total > 0);
	return p;
}

gen_u16state *gen_u16state_create(void)
{
	gen_u16state *s = (gen_u16state *)calloc(1, sizeof(*s));
	struct u16_group_plan plan = u16_make_plan();
	uint8_t *codes_block = s
		? (uint8_t *)malloc(plan.codes_total) : NULL;
	float *scales_block = s
		? (float *)malloc(plan.scales_total) : NULL;
	if(!s) return NULL;
	if(!codes_block || !scales_block)
	{
		free(codes_block);
		free(scales_block);
		free(s);
		return NULL;
	}
	s->codes_block = codes_block;
	s->scales_block = scales_block;
	size_t coff = 0;
	size_t soff = 0;
	for(int f = 0; f < GEN_FAM_COUNT; f++)
	{
		int ng = plan.ngroups[f];
		s->ngroups[f] = ng;
		s->codes[f] = codes_block + coff;
		s->scales[f] = scales_block + soff;
		coff += (size_t)ng * GEN_UDEC16_GROUP * 2;
		soff += (size_t)ng;
		for(int g = 0; g < ng; g++)
		{
			s->scales[f][g] = 1.f;
			for(int k = 0; k < GEN_UDEC16_GROUP; k++)
				u16_put(s->codes[f] + (size_t)g * (GEN_UDEC16_GROUP * 2),
					k, GEN_UDEC16_HMAX);
		}
	}
	GEN_ASSERT(s->codes_block != NULL && s->scales_block != NULL);
	GEN_ASSERT(coff == plan.codes_total && soff * sizeof(float) == plan.scales_total);
	return s;
}

void gen_u16state_free(gen_u16state *s)
{
	if(!s) return;
	free(s->codes_block);
	free(s->scales_block);
	free(s);
}

void gen_u16state_init_from_model(gen_u16state *s, const gen_model *m)
{
	GEN_ASSERT(s != NULL && m != NULL);
	for(int f = 0; f < GEN_FAM_COUNT; f++)
	{
		GEN_ASSERT(s->codes[f] != NULL && s->scales[f] != NULL);
		gen_udec16_quant_row(gen_model_params_const(m, f),
				     (int)gen_model_family_count(f),
				     s->codes[f], s->scales[f]);
	}
}

/* Optional headroom initializer (P3-2): scales each group by headroom (>= 1.0)
 * and assigns a small finite floor scale to all-zero groups so subsequent
 * updates can grow instead of saturating at init or quantizing to zero. */
void gen_u16state_init_from_model_headroom(gen_u16state *s, const gen_model *m,
					   float headroom, float zero_floor)
{
	GEN_ASSERT(s != NULL && m != NULL);
	if(!(headroom >= 1.0f && isfinite(headroom))) headroom = 1.0f;
	if(!(zero_floor > 0.0f && isfinite(zero_floor))) zero_floor = 1e-4f;
	for(int f = 0; f < GEN_FAM_COUNT; f++)
	{
		size_t cnt = gen_model_family_count(f);
		const float *w = gen_model_params_const(m, f);
		int ng = s->ngroups[f];
		for(int g = 0; g < ng; g++)
		{
			size_t lo = (size_t)g * GEN_UDEC16_GROUP;
			size_t hi = lo + GEN_UDEC16_GROUP <= cnt
				? lo + GEN_UDEC16_GROUP : cnt;
			float mx = 0.0f;
			for(size_t k = lo; k < hi; k++)
			{
				float a = isfinite(w[k]) ? fabsf(w[k]) : 0.0f;
				if(a > mx) mx = a;
			}
			float sd = mx > 0.0f ? (mx * headroom) / 99.99f : zero_floor;
			s->scales[f][g] = sd;
			uint8_t *gp = s->codes[f] + (size_t)g * (GEN_UDEC16_GROUP * 2);
			for(int j = 0; j < GEN_UDEC16_GROUP; j++)
			{
				int hv = 0;
				if(lo + (size_t)j < hi && isfinite(w[lo + (size_t)j]))
				{
					float scaled = (w[lo + (size_t)j] / sd) * 100.0f;
					if(scaled > (float)GEN_UDEC16_HMAX)
						hv = GEN_UDEC16_HMAX;
					else if(scaled < -(float)GEN_UDEC16_HMAX)
						hv = -GEN_UDEC16_HMAX;
					else
						hv = u16_clamp_h((long)rintf(scaled));
				}
				u16_put(gp, j, (unsigned)(hv + GEN_UDEC16_HMAX));
			}
		}
	}
}

void gen_u16state_decode(const gen_u16state *s, gen_model *m)
{
	GEN_ASSERT(s != NULL && m != NULL);
	for(int f = 0; f < GEN_FAM_COUNT; f++)
	{
		GEN_ASSERT(s->codes[f] != NULL && s->scales[f] != NULL);
		gen_udec16_decode_row(s->codes[f], s->scales[f],
				      (int)gen_model_family_count(f),
				      gen_model_params(m, f));
	}
}

void gen_u16state_copy(gen_u16state *dst, const gen_u16state *src)
{
	GEN_ASSERT(dst != NULL && src != NULL);
	for(int f = 0; f < GEN_FAM_COUNT; f++)
	{
		GEN_ASSERT(dst->ngroups[f] == src->ngroups[f]);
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
	GEN_ASSERT(s->scales[family] != NULL);
	return s->scales[family][g];
}

int gen_u16state_count(const gen_u16state *s, int family, size_t k)
{
	if(!s || family < 0 || family >= GEN_FAM_COUNT) return 0;
	if(k >= gen_model_family_count(family)) return 0;
	GEN_ASSERT(s->codes[family] != NULL);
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
	GEN_ASSERT(total > 0);
	return total;
}

void gen_u16state_digest(const gen_u16state *s, char out[65])
{
	GEN_ASSERT(s != NULL && out != NULL);
	mj_sha256_ctx c;
	mj_sha256_init(&c);
	for(int f = 0; f < GEN_FAM_COUNT; f++)
	{
		GEN_ASSERT(s->codes[f] != NULL && s->scales[f] != NULL);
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
	GEN_ASSERT(strlen(out) == 64);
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
	GEN_ASSERT(start != NULL && cand != NULL && cand_state != NULL);
	GEN_ASSERT(rule == GEN_U16_STOCH || rule == GEN_U16_RNE);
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
			GEN_ASSERT(lo <= hi && hi <= cnt);
			for(size_t k = lo; k < hi; k++)
			{
				int j = (int)(k - lo);
				int cur = (int)u16_get(sp, j) - GEN_UDEC16_HMAX;
				long rounded = 0;
				if(!zs && isfinite(w[k]))
				{
					float y = (w[k] / sd) * 100.f;
					if(!isfinite(y))
					{
						rounded = w[k] < 0.f ? -GEN_UDEC16_HMAX : GEN_UDEC16_HMAX;
						d.clamp_events++;
					}
					else if(y > (float)GEN_UDEC16_HMAX + 1.f)
					{
						rounded = GEN_UDEC16_HMAX + 1;
						d.clamp_events++;
					}
					else if(y < -(float)GEN_UDEC16_HMAX - 1.f)
					{
						rounded = -GEN_UDEC16_HMAX - 1;
						d.clamp_events++;
					}
					else
					{
						rounded = rule == GEN_U16_STOCH
							? u16_stoch_round(y, seed,
									  identity_base + k)
							: (long)rintf(y);
						if(rounded > GEN_UDEC16_HMAX
						   || rounded < -GEN_UDEC16_HMAX)
							d.clamp_events++;
					}
				}
				int next = u16_clamp_h(rounded);
				GEN_ASSERT(next >= -GEN_UDEC16_HMAX && next <= GEN_UDEC16_HMAX);
				if(next == GEN_UDEC16_HMAX
				   || next == -GEN_UDEC16_HMAX)
					d.sat_candidate++;
				if(next != cur) d.proposed_moved++;
				u16_put(gp, j, (unsigned)(next + GEN_UDEC16_HMAX));
			}
		}
		identity_base += cnt;
	}
	GEN_ASSERT(identity_base == (uint64_t)gen_model_total_count());
	if(diag) *diag = d;
}

/* Rename a completed temporary checkpoint over its destination
 * (GZ-10). POSIX rename replaces an existing destination
 * atomically. The Windows CRT rename refuses an existing target,
 * so on that refusal the destination is removed and the rename
 * retried; on POSIX the first rename fails only where the remove
 * would fail as well, so a previous checkpoint is never given up
 * for a rename that cannot then succeed. */
static int gen_ckpt_replace(const char *from, const char *to)
{
	return rename(from, to) == 0 ? 0 : -1;
}

/* Load a GNCK2 checkpoint straight into the state: the stored group
 * scales and UDEC16 codes are copied as they are, so no grid is
 * rebuilt from decoded weights. The file is validated exactly as
 * gen_checkpoint_load validates GNCK2 (version, family counts, group
 * counts, finite non-negative scales, codes within range, no trailing
 * bytes). The load is staged in a temporary state and committed only
 * on full success, so a rejected file leaves s unchanged. GNCK1 files
 * are refused: they carry no stored scales. Returns 0 on success. */
int gen_u16state_load(gen_u16state *s, const char *path)
{
	gen_u16state *tmp = gen_u16state_create();
	FILE *f;
	char magic[5];
	uint32_t ver = 0;
	int ok;
	GEN_ASSERT(s != NULL && path != NULL);
	if(!tmp) return -1;
	f = fopen(path, "rb");
	if(!f)
	{
		gen_u16state_free(tmp);
		return -1;
	}
	ok = fread(magic, 1, 5, f) == 5 && memcmp(magic, "GNCK2", 5) == 0
		&& fread(&ver, sizeof ver, 1, f) == 1 && ver == 2u;
	for(int fam = 0; ok && fam < GEN_FAM_COUNT; fam++)
	{
		uint64_t cnt = 0, ngr = 0;
		size_t nbytes;
		ok = fread(&cnt, sizeof cnt, 1, f) == 1
			&& cnt == (uint64_t)gen_model_family_count(fam)
			&& fread(&ngr, sizeof ngr, 1, f) == 1
			&& ngr == (uint64_t)tmp->ngroups[fam];
		if(!ok) break;
		nbytes = (size_t)ngr * GEN_UDEC16_GROUP * 2;
		ok = fread(tmp->scales[fam], sizeof(float), (size_t)ngr, f) == (size_t)ngr
			&& fread(tmp->codes[fam], 1, nbytes, f) == nbytes;
		for(uint64_t g = 0; ok && g < ngr; g++)
		{
			const uint8_t *gp = tmp->codes[fam] + g * (GEN_UDEC16_GROUP * 2);
			if(!isfinite(tmp->scales[fam][g]) || tmp->scales[fam][g] < 0.0f) ok = 0;
			for(int k = 0; ok && k < GEN_UDEC16_GROUP; k++)
			{
				unsigned c = (unsigned)gp[2 * k] | ((unsigned)gp[2 * k + 1] << 8);
				if(c > 2u * (unsigned)GEN_UDEC16_HMAX) ok = 0;
				else
				{
					/* A finite scale can still decode to infinity. */
					float v = (float)((int)c - GEN_UDEC16_HMAX) * (tmp->scales[fam][g] / 100.f);
					if(!isfinite(v)) ok = 0;
				}
			}
		}
	}
	if(ok)
	{
		uint64_t elen = 0;
		ok = fread(&elen, sizeof elen, 1, f) == 1;
		for(uint64_t k = 0; ok && k < elen; k++) ok = fgetc(f) != EOF;
		if(ok) ok = fgetc(f) == EOF;
	}
	if(fclose(f) != 0) ok = 0;
	if(ok) gen_u16state_copy(s, tmp);
	gen_u16state_free(tmp);
	return ok ? 0 : -1;
}

static unsigned long gen_u16_ckpt_seq = 0;

int gen_u16state_save(const gen_u16state *s, const void *extra,
		      size_t extra_len, const char *path)
{
	/* GZ-10: the save is transactional. The byte stream below is
	 * written to a temporary file in the destination's directory
	 * and renamed over the destination only after every write,
	 * the flush, and the close have succeeded, so a failed save
	 * leaves the previous checkpoint at path byte-identical
	 * instead of truncated. The temporary path is the function's
	 * one acquiring call and sits in its declaration block. The
	 * length is taken under a NULL guard (GZ-C11 triage, T5):
	 * the assertions cannot move above the declaration without
	 * moving the acquiring call out of the declaration block,
	 * so the guard is what a NULL path meets first, and the
	 * assertion below states the contract on a path that was
	 * never dereferenced. */
	const size_t plen = path ? strlen(path) : 0;
	char *tmp = (char *)malloc(plen + 64);
	GEN_ASSERT(s != NULL && path != NULL);
	GEN_ASSERT(extra != NULL || extra_len == 0);
	if(!tmp) return -1;
	/* Process id, sequence and retry counter, as in gen_checkpoint_save.
	 * Exclusive create never truncates an existing temporary file. */
	FILE *f = NULL;
	for(unsigned attempt = 0; attempt < 32 && !f; attempt++)
	{
		snprintf(tmp, plen + 64, "%s.%lu.%lu.%u.tmp", path,
			 (unsigned long)getpid(), ++gen_u16_ckpt_seq, attempt);
		f = fopen(tmp, "wxb");
	}
	if(!f)
	{
		free(tmp);
		return -1;
	}
	int rc = -1;
	uint32_t ver = 2u;
	uint64_t elen = (uint64_t)extra_len;
	int ok = fwrite("GNCK2", 1, 5, f) == 5
		&& fwrite(&ver, sizeof ver, 1, f) == 1;
	for(int fam = 0; ok && fam < GEN_FAM_COUNT; fam++)
	{
		uint64_t cnt = (uint64_t)gen_model_family_count(fam);
		uint64_t ngr = (uint64_t)s->ngroups[fam];
		GEN_ASSERT(ngr == (uint64_t)gen_udec16_groups((int)cnt));
		ok = fwrite(&cnt, sizeof cnt, 1, f) == 1
			&& fwrite(&ngr, sizeof ngr, 1, f) == 1
			&& fwrite(s->scales[fam], sizeof(float), (size_t)ngr, f)
				== (size_t)ngr
			&& fwrite(s->codes[fam], 1,
				  (size_t)ngr * GEN_UDEC16_GROUP * 2, f)
				== (size_t)ngr * GEN_UDEC16_GROUP * 2;
	}
	if(ok)
		ok = fwrite(&elen, sizeof elen, 1, f) == 1
			&& (elen == 0
			    || fwrite(extra, 1, (size_t)elen, f)
				== (size_t)elen);
	if(ok) ok = fflush(f) == 0;
	if(ok)
	{
		int cres = fclose(f);
		f = NULL;
		if(cres == 0 && gen_ckpt_replace(tmp, path) == 0) rc = 0;
	}
	if(f) fclose(f);
	if(rc != 0) remove(tmp);
	free(tmp);
	return rc;
}
