/* u16_check.c - Item 4B sanity checks for the UDEC16-native state.
 *
 * Checks, in order:
 *   1. The seeded initialization reproduces the incumbent fp32 init
 *      digest (938b2bdd...), so the native arms start from exactly
 *      the incumbent's initial weights.
 *   2. A zero update under the RNE rule moves zero counts (the grid
 *      is a fixed point of its own decode-quantize round trip at the
 *      stored scales).
 *   3. A zero update under the stochastic rule moves only the small
 *      near-integer fraction (printed, not gated).
 *   4. gen_u16state_save writes a GNCK2 file that gen_checkpoint_load
 *      reads back to exactly the state's decode, at the GNCK2 file
 *      size recorded by Items 3 and 4.
 * Usage: u16_check [scratch_dir] */
#include "genesis/gen_genesis.h"
#include "genesis/gen_u16train.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *INIT_DIGEST =
	"938b2bdd195a8a1329f49ffd3248eafb5a868781f0f983b901c2f8bd8020aa01";

/* Stage: seed the initialization, print its fp32 digest, and check
 * it against the incumbent's. Returns the failure count. */
static int check_init_digest(gen_model *init, char *d)
{
	GEN_ASSERT(init != NULL && d != NULL);
	int fails = 0;
	gen_rng rng;
	gen_rng_seed(&rng, 20261219u);
	gen_model_init(init, &rng);
	gen_model_digest(init, -1, d);
	GEN_ASSERT(strlen(d) == 64);
	printf("init fp32 digest   %s\n", d);
	if(strcmp(d, INIT_DIGEST))
	{
		printf("FAIL: init digest differs from the incumbent's\n");
		fails++;
	}
	return fails;
}

/* Stage: build the native state from the initialized model, print
 * its digests and census (groups, zero-scale groups, counts
 * saturated at init), and decode it into the work model. */
static void report_native_state(gen_u16state *s, gen_model *init,
	gen_model *work, char *d)
{
	GEN_ASSERT(s != NULL && init != NULL && work != NULL && d != NULL);
	gen_u16state_init_from_model(s, init);
	gen_u16state_digest(s, d);
	printf("init native digest %s\n", d);
	gen_u16state_decode(s, work);
	gen_model_digest(work, -1, d);
	GEN_ASSERT(strlen(d) == 64);
	printf("init decoded digest %s\n", d);
	printf("state bytes        %llu\n",
	       (unsigned long long)gen_u16state_bytes(s));
	int ngroups = 0;
	uint64_t zsg = 0, sat = 0;
	for(int f = 0; f < GEN_FAM_COUNT; f++)
	{
		int ng = gen_u16state_groups(s, f);
		ngroups += ng;
		for(int g = 0; g < ng; g++)
			if(!(gen_u16state_scale(s, f, g) > 0.f)) zsg++;
		size_t cnt = gen_model_family_count(f);
		for(size_t k = 0; k < cnt; k++)
		{
			int v = gen_u16state_count(s, f, k);
			if(v == GEN_UDEC16_HMAX || v == -GEN_UDEC16_HMAX) sat++;
		}
	}
	GEN_ASSERT(ngroups > 0);
	printf("groups             %d\n", ngroups);
	printf("zero-scale groups  %llu\n", (unsigned long long)zsg);
	printf("saturated at init  %llu\n", (unsigned long long)sat);
}

/* Stage: apply a zero update under each rule and print what moved;
 * movement under the RNE rule is a failure. Returns the failure
 * count. */
static int check_zero_updates(gen_u16state *s, gen_model *work,
	gen_u16state *c)
{
	GEN_ASSERT(s != NULL && work != NULL && c != NULL && s != c);
	int fails = 0;
	gen_u16_diag dg;
	gen_u16state_apply_update(s, work, GEN_U16_RNE, 0, c, &dg);
	printf("zero-update RNE    moved %llu, clamp %llu\n",
	       (unsigned long long)dg.proposed_moved,
	       (unsigned long long)dg.clamp_events);
	if(dg.proposed_moved)
	{
		printf("FAIL: zero update moved counts under RNE\n");
		fails++;
	}
	gen_u16state_apply_update(s, work, GEN_U16_STOCH, 0x5EED4B01ull, c, &dg);
	printf("zero-update STOCH  moved %llu, clamp %llu\n",
	       (unsigned long long)dg.proposed_moved,
	       (unsigned long long)dg.clamp_events);
	return fails;
}

/* Stage: save the state, check the written file's size against the
 * recorded GNCK2 size, load it back, and compare the load-back
 * decode against the state's decode element by element. Returns
 * the failure count. */
static int check_roundtrip(gen_u16state *s, gen_model *work,
	gen_model *back, const char *dir)
{
	GEN_ASSERT(s != NULL && work != NULL && back != NULL && dir != NULL);
	int fails = 0;
	char path[1024];
	snprintf(path, sizeof path, "%s/u16-check.gnck2", dir);
	GEN_ASSERT(strlen(path) < sizeof path);
	if(gen_u16state_save(s, NULL, 0, path))
	{
		printf("FAIL: state save\n");
		fails++;
	}
	FILE *fp = fopen(path, "rb");
	long fsz = -1;
	if(fp)
	{
		if(fseek(fp, 0, SEEK_END) == 0)
			fsz = ftell(fp);
		fclose(fp);
	}
	printf("saved file bytes   %ld\n", fsz);
	if(fsz != 1210413L)
	{
		printf("FAIL: GNCK2 file size differs from Items 3 and 4\n");
		fails++;
	}
	size_t elen = 0;
	if(gen_checkpoint_load(back, NULL, 0, &elen, path))
	{
		printf("FAIL: checkpoint load-back\n");
		fails++;
	}
	uint64_t mism = 0;
	for(int f = 0; f < GEN_FAM_COUNT; f++)
	{
		const float *a = gen_model_params_const(work, f);
		const float *b = gen_model_params_const(back, f);
		size_t cnt = gen_model_family_count(f);
		for(size_t k = 0; k < cnt; k++)
			if(memcmp(&a[k], &b[k], sizeof(float))) mism++;
	}
	printf("load-back mismatches %llu\n", (unsigned long long)mism);
	if(mism)
	{
		printf("FAIL: load-back decode differs\n");
		fails++;
	}
	return fails;
}

int main(int argc, char **argv)
{
	const char *dir = argc > 1 ? argv[1] : ".";
	GEN_ASSERT(dir != NULL);
	int fails = 0;
	gen_model *init = gen_model_create();
	gen_model *work = gen_model_create();
	gen_model *back = gen_model_create();
	if(!init || !work || !back)
	{
		fprintf(stderr, "out of memory\n");
		return 1;
	}
	char d[65];
	fails += check_init_digest(init, d);
	gen_u16state *s = gen_u16state_create();
	gen_u16state *c = gen_u16state_create();
	if(!s || !c)
	{
		fprintf(stderr, "out of memory\n");
		return 1;
	}
	GEN_ASSERT(s != NULL && c != NULL && s != c);
	report_native_state(s, init, work, d);
	fails += check_zero_updates(s, work, c);
	fails += check_roundtrip(s, work, back, dir);
	gen_u16state_free(s);
	gen_u16state_free(c);
	gen_model_free(init);
	gen_model_free(work);
	gen_model_free(back);
	printf(fails ? "U16 CHECK: FAIL (%d)\n" : "U16 CHECK: PASS\n", fails);
	return fails ? 1 : 0;
}
