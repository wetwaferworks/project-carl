/* gen_spaces.c - six-space layout and the Weight Storage Layer.
 * See gen_spaces.h for the contract. Ruling G backend: the stored
 * form is the GNCK2 group grid held by gen_u16state; this module
 * generalizes it from six families to six spaces and adds the
 * persistent residual ledger the Prong 1 design requires. */
#include "gen_spaces.h"

#include <stdlib.h>
#include <string.h>

#include "mjolnir/mj_hash.h"

/* ---- the space table (canonical order) ---- */
static const gen_space_desc GEN_SPACES[GEN_SPACE_COUNT] = {
	{ "Left Hemisphere", 524288u, GEN_COUNT_THETA_L },
	{ "Right Hemisphere", 524288u, GEN_COUNT_THETA_R },
	{ "JEPA Layer", 1048576u, 0u },
	{ "J-Space", 1048576u, GEN_COUNT_THETA_C + GEN_COUNT_THETA_W },
	{ "Latent Space", 4194304u, 0u },
	{ "Metacognate", 8388608u,
	  GEN_COUNT_THETA_A + GEN_COUNT_THETA_MCORE }
};

/* Member families per space, in family enum order. */
static const int GEN_SPACE_FAMS[GEN_SPACE_COUNT][2] = {
	{ GEN_FAM_THETA_L, -1 },
	{ GEN_FAM_THETA_R, -1 },
	{ -1, -1 },
	{ GEN_FAM_THETA_C, GEN_FAM_THETA_W },
	{ -1, -1 },
	{ GEN_FAM_THETA_A, GEN_FAM_THETA_MCORE }
};
static const int GEN_SPACE_NFAMS[GEN_SPACE_COUNT] = { 1, 1, 0, 2, 0, 2 };

const gen_space_desc *gen_space_lookup(int space)
{
	if(space < 0 || space >= GEN_SPACE_COUNT) return NULL;
	return &GEN_SPACES[space];
}

uint64_t gen_space_total_grown(void)
{
	uint64_t total = 0;
	for(int s = 0; s < GEN_SPACE_COUNT; s++)
		total += GEN_SPACES[s].grown_count;
	return total;
}

uint64_t gen_space_total_miniature(void)
{
	uint64_t total = 0;
	for(int s = 0; s < GEN_SPACE_COUNT; s++)
		total += GEN_SPACES[s].miniature_count;
	return total;
}

int gen_space_family_count(int space)
{
	if(space < 0 || space >= GEN_SPACE_COUNT) return -1;
	return GEN_SPACE_NFAMS[space];
}

int gen_space_family_at(int space, int k)
{
	if(space < 0 || space >= GEN_SPACE_COUNT) return -1;
	if(k < 0 || k >= GEN_SPACE_NFAMS[space]) return -1;
	return GEN_SPACE_FAMS[space][k];
}

/* ---- digests ---- */
static void digest_hex(const uint8_t dig[MJ_SHA256_LEN], char out[65])
{
	static const char hexd[] = "0123456789abcdef";
	for(int i = 0; i < (int)MJ_SHA256_LEN; i++)
	{
		out[2 * i] = hexd[dig[i] >> 4];
		out[2 * i + 1] = hexd[dig[i] & 15];
	}
	out[64] = '\0';
}

void gen_space_model_digest(const gen_model *m, int space, char out[65])
{
	GEN_ASSERT(m != NULL && out != NULL);
	GEN_ASSERT(space >= 0 && space < GEN_SPACE_COUNT);
	mj_sha256_ctx c;
	uint8_t dig[MJ_SHA256_LEN];
	mj_sha256_init(&c);
	for(int k = 0; k < GEN_SPACE_NFAMS[space]; k++)
	{
		int f = GEN_SPACE_FAMS[space][k];
		mj_sha256_update(&c, gen_model_params_const(m, f),
				 gen_model_family_count(f) * sizeof(float));
	}
	mj_sha256_final(&c, dig);
	digest_hex(dig, out);
}

void gen_space_composed_digest(const gen_model *m, char out[65])
{
	GEN_ASSERT(m != NULL && out != NULL);
	mj_sha256_ctx c;
	uint8_t dig[MJ_SHA256_LEN];
	char space_dig[65];
	mj_sha256_init(&c);
	for(int s = 0; s < GEN_SPACE_COUNT; s++)
	{
		gen_space_model_digest(m, s, space_dig);
		mj_sha256_update(&c, space_dig, 64);
	}
	mj_sha256_final(&c, dig);
	digest_hex(dig, out);
}

/* ---- the Weight Storage Layer ---- */
struct gen_wsl {
	gen_u16state *state;
	gen_u16state *scratch;
	float *residual; /* one per miniature weight, canonical order */
};

gen_wsl *gen_wsl_create(void)
{
	gen_wsl *w = (gen_wsl *)calloc(1, sizeof(gen_wsl));
	gen_u16state *state = gen_u16state_create();
	gen_u16state *scratch = gen_u16state_create();
	float *residual = (float *)calloc(GEN_COUNT_TOTAL,
					  sizeof(float));
	if(!w || !state || !scratch || !residual)
	{
		gen_u16state_free(state);
		gen_u16state_free(scratch);
		free(residual);
		free(w);
		return NULL;
	}
	w->state = state;
	w->scratch = scratch;
	w->residual = residual;
	return w;
}

void gen_wsl_free(gen_wsl *w)
{
	if(!w) return;
	gen_u16state_free(w->state);
	gen_u16state_free(w->scratch);
	free(w->residual);
	free(w);
}

void gen_wsl_init_from_model(gen_wsl *w, const gen_model *m)
{
	GEN_ASSERT(w != NULL && m != NULL);
	gen_u16state_init_from_model(w->state, m);
	memset(w->residual, 0, GEN_COUNT_TOTAL * sizeof(float));
}

void gen_wsl_decode(const gen_wsl *w, gen_model *m)
{
	GEN_ASSERT(w != NULL && m != NULL);
	gen_u16state_decode(w->state, m);
}

void gen_wsl_decode_space(const gen_wsl *w, int space, gen_model *m)
{
	GEN_ASSERT(w != NULL && m != NULL);
	GEN_ASSERT(space >= 0 && space < GEN_SPACE_COUNT);
	/* Decode is whole-state in the grid backend; the per-space
	 * form decodes into a scratch model and copies only this
	 * space's families across, so other families in m keep the
	 * caller's values. The scratch model is the caller's own
	 * responsibility pattern of the tree: created and freed at
	 * this function's scope, never in a loop. */
	gen_model *tmp = gen_model_create();
	GEN_ASSERT(tmp != NULL);
	gen_u16state_decode(w->state, tmp);
	for(int k = 0; k < GEN_SPACE_NFAMS[space]; k++)
	{
		int f = GEN_SPACE_FAMS[space][k];
		memcpy(gen_model_params(m, f), gen_model_params_const(tmp, f),
		       gen_model_family_count(f) * sizeof(float));
	}
	gen_model_free(tmp);
}

void gen_wsl_apply(gen_wsl *w, const gen_model *cand, int rule,
		   uint64_t seed, gen_u16_diag *diag)
{
	GEN_ASSERT(w != NULL && cand != NULL);
	gen_u16state_apply_update(w->state, cand, rule, seed,
				  w->scratch, diag);
	/* Residual ledger, updated in the same call: for each
	 * element, the ideal count on the start grid minus the
	 * stored candidate count. The start state's scales are the
	 * grid; the candidate model's weights are the working
	 * values. Saturation is the diag's business (clamp_events);
	 * the ledger records the remainder as formed. */
	size_t off = 0;
	for(int f = 0; f < GEN_FAM_COUNT; f++)
	{
		size_t cnt = gen_model_family_count(f);
		const float *cw = gen_model_params_const(cand, f);
		for(size_t k = 0; k < cnt; k++)
		{
			int g = (int)(k / GEN_UDEC16_GROUP);
			float sd = gen_u16state_scale(w->state, f, g);
			float resid = 0.f;
			if(sd > 0.f)
			{
				float y = (cw[k] / sd) * 100.f;
				int stored =
					gen_u16state_count(w->scratch, f, k);
				resid = y - (float)stored;
			}
			w->residual[off + k] = resid;
		}
		off += cnt;
	}
	gen_u16state_copy(w->state, w->scratch);
}

void gen_wsl_space_digest(const gen_wsl *w, int space, char out[65])
{
	GEN_ASSERT(w != NULL && out != NULL);
	GEN_ASSERT(space >= 0 && space < GEN_SPACE_COUNT);
	mj_sha256_ctx c;
	uint8_t dig[MJ_SHA256_LEN];
	mj_sha256_init(&c);
	for(int k = 0; k < GEN_SPACE_NFAMS[space]; k++)
	{
		int f = GEN_SPACE_FAMS[space][k];
		int ng = gen_u16state_groups(w->state, f);
		for(int g = 0; g < ng; g++)
		{
			float sd = gen_u16state_scale(w->state, f, g);
			mj_sha256_update(&c, &sd, sizeof(sd));
		}
		size_t cnt = gen_model_family_count(f);
		for(size_t i = 0; i < cnt; i++)
		{
			int16_t v =
				(int16_t)gen_u16state_count(w->state, f, i);
			mj_sha256_update(&c, &v, sizeof(v));
		}
	}
	mj_sha256_final(&c, dig);
	digest_hex(dig, out);
}

int gen_wsl_save(const gen_wsl *w, const void *extra, size_t extra_len,
		 const char *path)
{
	GEN_ASSERT(w != NULL && path != NULL);
	return gen_u16state_save(w->state, extra, extra_len, path);
}

int gen_wsl_load(gen_wsl *w, const char *path)
{
	GEN_ASSERT(w != NULL && path != NULL);
	int rc = gen_u16state_load(w->state, path);
	if(rc == 0)
		memset(w->residual, 0, GEN_COUNT_TOTAL * sizeof(float));
	return rc;
}

float gen_wsl_residual_max_abs(const gen_wsl *w)
{
	GEN_ASSERT(w != NULL);
	float mx = 0.f;
	for(size_t i = 0; i < GEN_COUNT_TOTAL; i++)
	{
		float a = w->residual[i] < 0.f ? -w->residual[i]
					       : w->residual[i];
		if(a > mx) mx = a;
	}
	return mx;
}

uint64_t gen_wsl_residual_nonzero(const gen_wsl *w)
{
	GEN_ASSERT(w != NULL);
	uint64_t n = 0;
	for(size_t i = 0; i < GEN_COUNT_TOTAL; i++)
		if(w->residual[i] != 0.f) n++;
	return n;
}

const gen_u16state *gen_wsl_state(const gen_wsl *w)
{
	GEN_ASSERT(w != NULL);
	return w->state;
}
