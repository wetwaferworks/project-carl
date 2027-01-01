/* test_gstate.c - proofs for the grown-configuration stored
 * state (gen_gstate): create-time count proof against JD's
 * confirmed grown counts, seeded V1 quantization with its toll
 * measured per space, per-space and composed digest stability
 * across a GNCK3G save/load round trip, decode determinism, and
 * the resident budget against the 1 GiB envelope.
 * Usage: test_gstate [scratch_path] */
#include "gen_gstate.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails = 0;

static void check(int ok, const char *what)
{
	if(!ok)
	{
		printf("FAIL: %s\n", what);
		fails++;
	}
}

int main(int argc, char **argv)
{
	const char *scratch =
		argc > 1 ? argv[1] : "/tmp/test_gstate.gnck3g";
	gen_gstate *gs = gen_gstate_create();
	gen_gstate *gs2 = gen_gstate_create();
	check(gs != NULL && gs2 != NULL, "grown state creation");
	if(!gs || !gs2) return 1;

	/* Count proof: create already refused any other total. */
	uint64_t total = 0;
	for(int s = 0; s < GEN_SPACE_COUNT; s++)
		total += gen_space_lookup(s)->grown_count;
	check(total == 15728640u, "grown counts sum to 15,728,640");
	printf("grown total        %llu\n", (unsigned long long)total);

	gen_gstate_init_seeded(gs, 20270101u, 0.05f);

	/* Per-space toll: decode and compare against a fresh seeded
	 * working block regenerated identically (the init path is
	 * deterministic), measuring movement in group quanta. */
	char dig_before[GEN_SPACE_COUNT][65];
	for(int s = 0; s < GEN_SPACE_COUNT; s++)
	{
		uint32_t n = gen_space_lookup(s)->grown_count;
		float *dec = (float *)malloc((size_t)n * sizeof(float));
		float *ref = (float *)malloc((size_t)n * sizeof(float));
		gen_rng rng;
		check(dec != NULL && ref != NULL, "toll buffers");
		gen_rng_seed(&rng, 20270101u +
				   0x9E3779B97F4A7C15ull * (uint64_t)(s + 1));
		for(uint32_t i = 0; i < n; i++)
			ref[i] = gen_rng_xavier(&rng, 0.05f);
		gen_gstate_decode_space(gs, s, dec);
		/* Movement in units of the
		 * element's group quantum (scale/100), the scale
		 * recovered from the decoded group's rail element:
		 * the group max decodes to 9999 * scale/100, so the
		 * quantum is max|dec in group| / 9999. */
		double worst = 0.0;
		for(uint32_t g0 = 0; g0 < n; g0 += GEN_UDEC16_GROUP)
		{
			uint32_t g1 = g0 + GEN_UDEC16_GROUP;
			double gmax = 0.0;
			if(g1 > n) g1 = n;
			for(uint32_t i = g0; i < g1; i++)
				if(fabs((double)dec[i]) > gmax)
					gmax = fabs((double)dec[i]);
			if(gmax <= 0.0) continue;
			for(uint32_t i = g0; i < g1; i++)
			{
				double q =
					fabs((double)dec[i] - (double)ref[i]) /
					(gmax / 9999.0);
				if(q > worst) worst = q;
			}
		}
		gen_gstate_space_digest(gs, s, dig_before[s]);
		printf("space %-15s count %9u saturated %llu "
		       "toll_worst_quanta %.4f digest %s\n",
		       gen_space_lookup(s)->name, n,
		       (unsigned long long)gen_gstate_saturated(gs, s),
		       worst, dig_before[s]);
		/* Half a quantum is the exact-arithmetic bound; the
		 * measured excess over 0.5 (about 0.001 quanta) is
		 * the FP32 encode/decode arithmetic error, the same
		 * effect the Phase A conversion toll recorded (ties
		 * tipped by float decode error, max absolute
		 * movement 1.54e-05 at miniature scale). The gate is
		 * set at 0.51 so a real regression past the float
		 * error band still fails. */
		check(worst <= 0.51, "toll within half a quantum + FP32 error");
		free(dec);
		free(ref);
	}

	/* Budgets, as built (bytes). */
	uint64_t codes = gen_gstate_codes_bytes(gs);
	uint64_t scales = gen_gstate_scales_bytes(gs);
	uint64_t resid = gen_gstate_residual_bytes(gs);
	uint64_t working = total * sizeof(float);
	uint64_t resident = codes + scales + resid + working + working;
	printf("codes %llu scales %llu residuals %llu working %llu "
	       "gradients %llu resident %llu (1 GiB = 1073741824)\n",
	       (unsigned long long)codes, (unsigned long long)scales,
	       (unsigned long long)resid, (unsigned long long)working,
	       (unsigned long long)working,
	       (unsigned long long)resident);
	check(resident < 1073741824ull, "resident fits the 1 GiB envelope");

	/* Save/load round trip: digests identical per space. */
	char d_all[65], d_all2[65];
	gen_gstate_digest(gs, d_all);
	check(gen_gstate_save(gs, scratch) == 0, "GNCK3G save");
	check(gen_gstate_load(gs2, scratch) == 0, "GNCK3G load");
	gen_gstate_digest(gs2, d_all2);
	check(!strcmp(d_all, d_all2), "composed digest round trip");
	for(int s = 0; s < GEN_SPACE_COUNT; s++)
	{
		char d[65];
		gen_gstate_space_digest(gs2, s, d);
		check(!strcmp(d, dig_before[s]), "space digest round trip");
	}
	printf("composed digest    %s\n", d_all);

	/* Decode determinism across the round trip. */
	{
		uint32_t n = gen_space_lookup(GEN_SPACE_LEFT)->grown_count;
		float *a = (float *)malloc((size_t)n * sizeof(float));
		float *b = (float *)malloc((size_t)n * sizeof(float));
		check(a != NULL && b != NULL, "decode buffers");
		gen_gstate_decode_space(gs, GEN_SPACE_LEFT, a);
		gen_gstate_decode_space(gs2, GEN_SPACE_LEFT, b);
		check(!memcmp(a, b, (size_t)n * sizeof(float)),
		      "decode identical after round trip");
		free(a);
		free(b);
	}

	gen_gstate_free(gs);
	gen_gstate_free(gs2);
	if(fails)
	{
		printf("GSTATE: FAIL (%d)\n", fails);
		return 1;
	}
	printf("GSTATE: PASS\n");
	return 0;
}
