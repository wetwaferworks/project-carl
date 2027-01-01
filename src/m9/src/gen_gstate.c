/* gen_gstate.c - grown-configuration stored state. See
 * gen_gstate.h for the contract and its stated scope. */
#include "gen_gstate.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "genesis/gen_udec16.h"
#include "mjolnir/mj_hash.h"
#include "gen_th.h"

struct gen_gstate {
	uint8_t *codes[GEN_SPACE_COUNT];   /* ngroups * 128 * 2 bytes */
	float *scales[GEN_SPACE_COUNT];    /* ngroups */
	float *residual[GEN_SPACE_COUNT];  /* count floats */
	/* The three stores the per-space arrays slice into,
	 * allocated once at create scope in the tree's block
	 * pattern (gen_u16state's codes_block / scales_block),
	 * so no allocation sits in a loop anywhere in create. */
	uint8_t *codes_store;
	float *scales_store;
	float *residual_store;
};

static uint32_t space_groups(int space)
{
	uint32_t n = gen_space_lookup(space)->grown_count;
	return (n + GEN_UDEC16_GROUP - 1) / GEN_UDEC16_GROUP;
}

/* Allocation-free size censuses over the space table, so
 * create and init_seeded can make every allocation in their
 * leading declarations (the alloc gate's declaration scope).
 * The loops here carry no acquiring call. */
static uint64_t gstate_codes_bytes_total(void)
{
	uint64_t t = 0;
	for(int s = 0; s < GEN_SPACE_COUNT; s++)
		t += (uint64_t)space_groups(s) * GEN_UDEC16_GROUP * 2u;
	return t;
}

static uint64_t gstate_scales_total(void)
{
	uint64_t t = 0;
	for(int s = 0; s < GEN_SPACE_COUNT; s++)
		t += space_groups(s);
	return t;
}

static uint32_t gstate_count_max(void)
{
	uint32_t m = 0;
	for(int s = 0; s < GEN_SPACE_COUNT; s++)
	{
		uint32_t n = gen_space_lookup(s)->grown_count;
		if(n > m) m = n;
	}
	return m;
}

gen_gstate *gen_gstate_create(void)
{
	uint64_t total = gen_space_total_grown();
	gen_gstate *gs = (gen_gstate *)calloc(1, sizeof(gen_gstate));
	uint8_t *codes_store = (uint8_t *)calloc(
		(size_t)gstate_codes_bytes_total(), 1);
	float *scales_store = (float *)calloc(
		(size_t)gstate_scales_total(), sizeof(float));
	float *residual_store = (float *)calloc((size_t)total,
						sizeof(float));
	if(!gs || !codes_store || !scales_store || !residual_store ||
	    total != 15728640u)
	{
		free(codes_store);
		free(scales_store);
		free(residual_store);
		free(gs);
		return NULL;
	}
	gs->codes_store = codes_store;
	gs->scales_store = scales_store;
	gs->residual_store = residual_store;
	{
		uint64_t coff = 0;
		uint64_t soff = 0;
		uint64_t roff = 0;
		for(int s = 0; s < GEN_SPACE_COUNT; s++)
		{
			uint32_t ng = space_groups(s);
			uint32_t n = gen_space_lookup(s)->grown_count;
			gs->codes[s] = codes_store + coff;
			gs->scales[s] = scales_store + soff;
			gs->residual[s] = residual_store + roff;
			coff += (uint64_t)ng * GEN_UDEC16_GROUP * 2u;
			soff += ng;
			roff += n;
		}
	}
	return gs;
}

void gen_gstate_free(gen_gstate *gs)
{
	if(!gs) return;
	free(gs->codes_store);
	free(gs->scales_store);
	free(gs->residual_store);
	free(gs);
}

void gen_gstate_init_seeded(gen_gstate *gs, uint64_t seed, float bound)
{
	/* The working block is acquired once, at this function's
	 * declaration scope, sized to the largest space; each
	 * space's pass rewrites its prefix in full before
	 * quantizing, so reuse across spaces changes nothing. */
	float *w = (float *)malloc((size_t)gstate_count_max() *
				   sizeof(float));
	GEN_ASSERT(gs != NULL);
	GEN_ASSERT(w != NULL);
	for(int s = 0; s < GEN_SPACE_COUNT; s++)
	{
		uint32_t n = gen_space_lookup(s)->grown_count;
		gen_rng rng;
		gen_rng_seed(&rng, seed + 0x9E3779B97F4A7C15ull * (uint64_t)(s + 1));
		for(uint32_t i = 0; i < n; i++)
			w[i] = gen_rng_xavier(&rng, bound);
		gen_udec16_quant_row(w, (int)n, gs->codes[s], gs->scales[s]);
		memset(gs->residual[s], 0, (size_t)n * sizeof(float));
	}
	free(w);
}

void gen_gstate_decode_space(const gen_gstate *gs, int space, float *out)
{
	GEN_ASSERT(gs != NULL && out != NULL);
	GEN_ASSERT(space >= 0 && space < GEN_SPACE_COUNT);
	gen_udec16_decode_row(gs->codes[space], gs->scales[space],
			      (int)gen_space_lookup(space)->grown_count, out);
}

static void hex_digest(const uint8_t dig[MJ_SHA256_LEN], char out[65])
{
	static const char hexd[] = "0123456789abcdef";
	for(int i = 0; i < (int)MJ_SHA256_LEN; i++)
	{
		out[2 * i] = hexd[dig[i] >> 4];
		out[2 * i + 1] = hexd[dig[i] & 15];
	}
	out[64] = '\0';
}

void gen_gstate_space_digest(const gen_gstate *gs, int space, char out[65])
{
	GEN_ASSERT(gs != NULL && out != NULL);
	GEN_ASSERT(space >= 0 && space < GEN_SPACE_COUNT);
	mj_sha256_ctx c;
	uint8_t dig[MJ_SHA256_LEN];
	uint32_t ng = space_groups(space);
	mj_sha256_init(&c);
	mj_sha256_update(&c, gs->scales[space], (size_t)ng * sizeof(float));
	mj_sha256_update(&c, gs->codes[space],
			 (size_t)ng * GEN_UDEC16_GROUP * 2);
	mj_sha256_final(&c, dig);
	hex_digest(dig, out);
}

void gen_gstate_digest(const gen_gstate *gs, char out[65])
{
	GEN_ASSERT(gs != NULL && out != NULL);
	mj_sha256_ctx c;
	uint8_t dig[MJ_SHA256_LEN];
	char sd[65];
	mj_sha256_init(&c);
	for(int s = 0; s < GEN_SPACE_COUNT; s++)
	{
		gen_gstate_space_digest(gs, s, sd);
		mj_sha256_update(&c, sd, 64);
	}
	mj_sha256_final(&c, dig);
	hex_digest(dig, out);
}

uint64_t gen_gstate_saturated(const gen_gstate *gs, int space)
{
	GEN_ASSERT(gs != NULL);
	GEN_ASSERT(space >= 0 && space < GEN_SPACE_COUNT);
	uint32_t n = gen_space_lookup(space)->grown_count;
	uint64_t sat = 0;
	for(uint32_t i = 0; i < n; i++)
	{
		uint16_t code = (uint16_t)(gs->codes[space][2 * i] |
					   (gs->codes[space][2 * i + 1] << 8));
		if(code == 0 || code == 2 * GEN_UDEC16_HMAX) sat++;
	}
	return sat;
}

uint64_t gen_gstate_codes_bytes(const gen_gstate *gs)
{
	GEN_ASSERT(gs != NULL);
	uint64_t t = 0;
	for(int s = 0; s < GEN_SPACE_COUNT; s++)
		t += (uint64_t)space_groups(s) * GEN_UDEC16_GROUP * 2;
	return t;
}

uint64_t gen_gstate_scales_bytes(const gen_gstate *gs)
{
	GEN_ASSERT(gs != NULL);
	uint64_t t = 0;
	for(int s = 0; s < GEN_SPACE_COUNT; s++)
		t += (uint64_t)space_groups(s) * sizeof(float);
	return t;
}

uint64_t gen_gstate_residual_bytes(const gen_gstate *gs)
{
	GEN_ASSERT(gs != NULL);
	return (uint64_t)15728640u * sizeof(float);
}

/* ---- V2 apply (Update Contract V2 on the grown grid) ---- */

/* The attested draw contract, version 1, mirrored scalar for
 * scalar from gen_u16train.c (the same construction the Item 2
 * battery implements): splitmix64 finalizer over
 * seed + 0x9E3779B97F4A7C15 * (identity + 1). */
static uint64_t gstate_draw64(uint64_t seed, uint64_t idx)
{
	uint64_t z = seed + 0x9E3779B97F4A7C15ull * (idx + 1);
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
	z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
	return z ^ (z >> 31);
}

static long gstate_stoch_round(float y, uint64_t seed, uint64_t identity)
{
	if(y == 0.f) return 0;
	long double a = fabsl((long double)y);
	long double fl = floorl(a);
	double f = (double)(a - fl);
	uint32_t w = (uint32_t)(gstate_draw64(seed, identity) >> 32);
	long mag = (long)fl;
	if((long double)w < (long double)f * 4294967296.0L) mag++;
	return y < 0.f ? -mag : mag;
}

static int gstate_clamp_h(long h)
{
	if(h > GEN_UDEC16_HMAX) return GEN_UDEC16_HMAX;
	if(h < -GEN_UDEC16_HMAX) return -GEN_UDEC16_HMAX;
	return (int)h;
}

/* One contiguous group range of the V2 apply, exactly the
 * serial loop's work over those groups: each element's full
 * step (decode, draw, round, clamp, code write, residual
 * write) performed whole by this one call, with diagnostics
 * accumulated into the caller's own slot (design rules R1
 * and R4: element ownership is whole, and the ledger write
 * is inseparable from the apply). */
static void gstate_apply_range(gen_gstate *gs, int space,
			       const float *cand, int rule,
			       uint64_t seed, uint64_t identity0,
			       uint32_t glo, uint32_t ghi,
			       gen_u16_diag *dg)
{
	uint32_t n = gen_space_lookup(space)->grown_count;
	for(uint32_t g = glo; g < ghi; g++)
	{
		uint32_t g0 = g * GEN_UDEC16_GROUP;
		uint32_t g1 = g0 + GEN_UDEC16_GROUP;
		float sd = gs->scales[space][g];
		if(g1 > n) g1 = n;
		if(sd <= 0.f) dg->zero_scale_groups++;
		for(uint32_t k = g0; k < g1; k++)
		{
			uint8_t *cp = gs->codes[space] + 2u * k;
			int old = (int)(cp[0] | (cp[1] << 8)) -
				  GEN_UDEC16_HMAX;
			float y = 0.f;
			long cnt = 0;
			if(sd > 0.f)
			{
				y = (cand[k] / sd) * 100.f;
				if(y > (float)GEN_UDEC16_HMAX ||
				    y < -(float)GEN_UDEC16_HMAX)
					dg->clamp_events++;
				cnt = gstate_clamp_h(
					rule == GEN_U16_STOCH
						? gstate_stoch_round(
							y, seed,
							identity0 + k)
						: (long)rintf(y));
			}
			if(cnt != old) dg->proposed_moved++;
			if(cnt == GEN_UDEC16_HMAX ||
			    cnt == -GEN_UDEC16_HMAX)
				dg->sat_candidate++;
			cp[0] = (uint8_t)((cnt + GEN_UDEC16_HMAX) & 0xff);
			cp[1] = (uint8_t)(((cnt + GEN_UDEC16_HMAX) >> 8) &
					  0xff);
			gs->residual[space][k] = y - (float)cnt;
		}
	}
}

/* One apply job's context: a group range and its own
 * diagnostic slot, summed at the phase boundary in list
 * order by the caller (rule R3). */
typedef struct gstate_apply_job_ctx {
	gen_gstate *gs;
	int space;
	const float *cand;
	int rule;
	uint64_t seed;
	uint64_t identity0;
	uint32_t glo;
	uint32_t ghi;
	gen_u16_diag diag;
} gstate_apply_job_ctx;

static int gstate_apply_job_run(void *vctx)
{
	gstate_apply_job_ctx *c = (gstate_apply_job_ctx *)vctx;
	memset(&c->diag, 0, sizeof c->diag);
	gstate_apply_range(c->gs, c->space, c->cand, c->rule,
			   c->seed, c->identity0, c->glo, c->ghi,
			   &c->diag);
	return 0;
}

/* The V2 apply, under the Timing Handshake (phase P5 of the
 * design): the space's groups are partitioned into element-
 * range jobs at output granularity; each element is owned
 * whole by exactly one job (its code, residual, draw, and
 * diagnostics together); the draw is the stateless attested
 * draw, a pure function of (seed, element identity), so who
 * computes an element cannot change what it draws (rule
 * R5). Diagnostics land in per-job slots and are summed
 * serially at the boundary in list order. With one effective
 * thread the apply is the serial loop over the whole range,
 * unchanged. */
void gen_gstate_apply_space(gen_gstate *gs, int space,
			    const float *cand, int rule, uint64_t seed,
			    gen_u16_diag *diag)
{
	GEN_ASSERT(gs != NULL && cand != NULL);
	GEN_ASSERT(space >= 0 && space < GEN_SPACE_COUNT);
	GEN_ASSERT(rule == GEN_U16_RNE || rule == GEN_U16_STOCH);
	uint32_t n = gen_space_lookup(space)->grown_count;
	uint32_t ngroups = (n + GEN_UDEC16_GROUP - 1) /
			   GEN_UDEC16_GROUP;
	uint64_t identity0 = 0;
	gen_u16_diag local_diag;
	gen_u16_diag *dg = diag ? diag : &local_diag;
	unsigned eff = gen_th_threads_effective();
	memset(dg, 0, sizeof(*dg));
	for(int s = 0; s < space; s++)
		identity0 += gen_space_lookup(s)->grown_count;
	if(eff <= 1 || ngroups < 2)
	{
		gstate_apply_range(gs, space, cand, rule, seed,
				   identity0, 0, ngroups, dg);
		return;
	}
	{
		gstate_apply_job_ctx jc[MJ_PAR_THREADS_MAX];
		gen_th_job jobs[MJ_PAR_THREADS_MAX];
		uint32_t njobs = (uint32_t)eff;
		if(njobs > ngroups) njobs = ngroups;
		for(uint32_t j = 0; j < njobs; j++)
		{
			jc[j].gs = gs;
			jc[j].space = space;
			jc[j].cand = cand;
			jc[j].rule = rule;
			jc[j].seed = seed;
			jc[j].identity0 = identity0;
			jc[j].glo = (uint32_t)((uint64_t)ngroups * j /
					       njobs);
			jc[j].ghi = (uint32_t)((uint64_t)ngroups *
					       (j + 1) / njobs);
			memset(&jc[j].diag, 0, sizeof jc[j].diag);
			jobs[j].name = "apply-range";
			jobs[j].run = gstate_apply_job_run;
			jobs[j].ctx = &jc[j];
			jobs[j].status = 0;
		}
		/* The apply jobs cannot fail (the range work has
		 * no failure return, as in the serial code); the
		 * phase call is the boundary discipline, and its
		 * verdict is checked like every other phase's. */
		if(gen_th_run_jobs("apply", jobs, njobs) != 0)
		{
			/* Unreachable by construction; if it ever
			 * fired, the partial diagnostics are not
			 * summed and the zeroed totals stand as the
			 * incident's record. */
			return;
		}
		for(uint32_t j = 0; j < njobs; j++)
		{
			dg->proposed_moved += jc[j].diag.proposed_moved;
			dg->clamp_events += jc[j].diag.clamp_events;
			dg->sat_candidate += jc[j].diag.sat_candidate;
			dg->zero_scale_groups +=
				jc[j].diag.zero_scale_groups;
		}
	}
}

float gen_gstate_residual_max_abs(const gen_gstate *gs, int space)
{
	GEN_ASSERT(gs != NULL);
	GEN_ASSERT(space >= 0 && space < GEN_SPACE_COUNT);
	uint32_t n = gen_space_lookup(space)->grown_count;
	float mx = 0.f;
	for(uint32_t i = 0; i < n; i++)
	{
		float a = gs->residual[space][i] < 0.f
				? -gs->residual[space][i]
				: gs->residual[space][i];
		if(a > mx) mx = a;
	}
	return mx;
}

uint64_t gen_gstate_residual_nonzero(const gen_gstate *gs, int space)
{
	GEN_ASSERT(gs != NULL);
	GEN_ASSERT(space >= 0 && space < GEN_SPACE_COUNT);
	uint32_t n = gen_space_lookup(space)->grown_count;
	uint64_t cnt = 0;
	for(uint32_t i = 0; i < n; i++)
		if(gs->residual[space][i] != 0.f) cnt++;
	return cnt;
}

float gen_gstate_residual_at(const gen_gstate *gs, int space,
			     uint32_t idx)
{
	GEN_ASSERT(gs != NULL);
	GEN_ASSERT(space >= 0 && space < GEN_SPACE_COUNT);
	GEN_ASSERT(idx < gen_space_lookup(space)->grown_count);
	return gs->residual[space][idx];
}

/* ---- GNCK3G save/load ---- */
static int write_all(FILE *f, const void *p, size_t n)
{
	return fwrite(p, 1, n, f) == n ? 0 : -1;
}

static int read_all(FILE *f, void *p, size_t n)
{
	return fread(p, 1, n, f) == n ? 0 : -1;
}

int gen_gstate_save(const gen_gstate *gs, const char *path)
{
	GEN_ASSERT(gs != NULL && path != NULL);
	char tmp[1024];
	FILE *f;
	uint32_t hdr[3];
	snprintf(tmp, sizeof tmp, "%s.tmp%ld", path, (long)getpid());
	f = fopen(tmp, "wb");
	if(!f) return -1;
	hdr[0] = 0x47334B4Eu; /* "GNCK" little-endian tag bytes */
	hdr[1] = 3u;          /* format generation */
	hdr[2] = GEN_SPACE_COUNT;
	if(write_all(f, "GNCK3G", 6) || write_all(f, hdr + 1, 8))
	{
		fclose(f);
		remove(tmp);
		return -1;
	}
	for(int s = 0; s < GEN_SPACE_COUNT; s++)
	{
		uint64_t cnt = gen_space_lookup(s)->grown_count;
		uint64_t ng = space_groups(s);
		if(write_all(f, &cnt, 8) || write_all(f, &ng, 8) ||
		    write_all(f, gs->scales[s], (size_t)ng * sizeof(float)) ||
		    write_all(f, gs->codes[s],
			      (size_t)ng * GEN_UDEC16_GROUP * 2) ||
		    write_all(f, gs->residual[s],
			      (size_t)cnt * sizeof(float)))
		{
			fclose(f);
			remove(tmp);
			return -1;
		}
	}
	if(fclose(f) != 0)
	{
		remove(tmp);
		return -1;
	}
	if(rename(tmp, path) != 0)
	{
		remove(tmp);
		return -1;
	}
	return 0;
}

int gen_gstate_load(gen_gstate *gs, const char *path)
{
	GEN_ASSERT(gs != NULL && path != NULL);
	gen_gstate *tmp = gen_gstate_create();
	FILE *f;
	char magic[6];
	uint32_t ver = 0, nsp = 0;
	if(!tmp) return -1;
	f = fopen(path, "rb");
	if(!f)
	{
		gen_gstate_free(tmp);
		return -1;
	}
	if(read_all(f, magic, 6) || memcmp(magic, "GNCK3G", 6) ||
	    read_all(f, &ver, 4) || read_all(f, &nsp, 4) ||
	    ver != 3u || nsp != GEN_SPACE_COUNT)
	{
		fclose(f);
		gen_gstate_free(tmp);
		return -1;
	}
	for(int s = 0; s < GEN_SPACE_COUNT; s++)
	{
		uint64_t cnt = 0, ng = 0;
		if(read_all(f, &cnt, 8) || read_all(f, &ng, 8) ||
		    cnt != gen_space_lookup(s)->grown_count ||
		    ng != space_groups(s) ||
		    read_all(f, tmp->scales[s],
			     (size_t)ng * sizeof(float)) ||
		    read_all(f, tmp->codes[s],
			     (size_t)ng * GEN_UDEC16_GROUP * 2) ||
		    read_all(f, tmp->residual[s],
			     (size_t)cnt * sizeof(float)))
		{
			fclose(f);
			gen_gstate_free(tmp);
			return -1;
		}
	}
	fclose(f);
	for(int s = 0; s < GEN_SPACE_COUNT; s++)
	{
		uint32_t ng = space_groups(s);
		uint32_t n = gen_space_lookup(s)->grown_count;
		memcpy(gs->scales[s], tmp->scales[s],
		       (size_t)ng * sizeof(float));
		memcpy(gs->codes[s], tmp->codes[s],
		       (size_t)ng * GEN_UDEC16_GROUP * 2);
		memcpy(gs->residual[s], tmp->residual[s],
		       (size_t)n * sizeof(float));
	}
	gen_gstate_free(tmp);
	return 0;
}

/* ---- Item 1 harness additions ---- */

void gen_gstate_decode_space_ledger(const gen_gstate *gs, int space,
				    float *out, int use_ledger)
{
	uint32_t n;
	uint32_t i;
	GEN_ASSERT(gs != NULL && out != NULL);
	GEN_ASSERT(space >= 0 && space < GEN_SPACE_COUNT);
	if(!use_ledger)
	{
		gen_gstate_decode_space(gs, space, out);
		return;
	}
	n = gen_space_lookup(space)->grown_count;
	for(i = 0; i < n; i++)
	{
		uint32_t g = i / 128u;
		float gm = gs->scales[space][g] / 100.f;
		int cnt = (int)(gs->codes[space][2u * i] |
				(gs->codes[space][2u * i + 1u] << 8)) -
			  GEN_UDEC16_HMAX;
		out[i] = ((float)cnt + gs->residual[space][i]) * gm;
	}
}

uint64_t gen_gstate_zero_scale_groups(const gen_gstate *gs, int space)
{
	uint32_t ng;
	uint32_t g;
	uint64_t z = 0;
	GEN_ASSERT(gs != NULL);
	GEN_ASSERT(space >= 0 && space < GEN_SPACE_COUNT);
	ng = (gen_space_lookup(space)->grown_count + 127u) / 128u;
	for(g = 0; g < ng; g++)
		if(gs->scales[space][g] <= 0.f) z++;
	return z;
}

float gen_gstate_group_scale(const gen_gstate *gs, int space,
			     uint32_t group)
{
	GEN_ASSERT(gs != NULL);
	GEN_ASSERT(space >= 0 && space < GEN_SPACE_COUNT);
	return gs->scales[space][group];
}

int gen_gstate_count_at(const gen_gstate *gs, int space, uint32_t idx)
{
	GEN_ASSERT(gs != NULL);
	GEN_ASSERT(space >= 0 && space < GEN_SPACE_COUNT);
	return (int)(gs->codes[space][2u * idx] |
		     (gs->codes[space][2u * idx + 1u] << 8)) -
	       GEN_UDEC16_HMAX;
}
