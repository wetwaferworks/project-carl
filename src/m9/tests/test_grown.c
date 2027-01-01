/* test_grown.c - proofs for the grown compute model
 * (gen_grown): the Latent Space and JEPA Layer at JD's grown
 * counts, on the UDecimal C library throughout.
 *
 * Proofs, in order:
 *   1. Forward at grown counts runs; the JEPA record carries
 *      a grade and both digests per transition.
 *   2. Determinism: the same forward on the same model, and
 *      on a second identically seeded model, reproduces the
 *      record digest exactly.
 *   3. The residual ledger, Phase 1's way: a zero update
 *      (candidate = the decoded stored weights) through the
 *      grown V2 apply moves zero counts, leaves the space
 *      digest unchanged, and leaves only the sub-quantum
 *      decode remainder in the ledger.
 *   4. One learn transaction (library-formed candidates,
 *      V2 commit): losses and the JEPA grade mean reported
 *      as measured; the apply census and the residual census
 *      printed; the trained state differs from the seeded
 *      state in digest or ledger.
 *   5. Determinism of the whole transaction: a second
 *      identically seeded model put through the identical
 *      learn lands on the identical final digest.
 *   6. GNCK3G save/load of the trained state is digest-exact.
 *   7. Budgets: arena capacities and the resident total
 *      against the 1 GiB envelope.
 * Usage: test_grown [scratch_path] */
#include "gen_grown.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define UDEC_STATIC 1
#include "udec.h"
#include "udec_conv.h"

static int fails = 0;

static void check(int ok, const char *what)
{
	if(!ok)
	{
		printf("FAIL: %s\n", what);
		fails++;
	}
}

/* Fill a UDEC16 vector with seeded working values, through
 * the library's bit-exact binary-float converter at <1,6>. */
static void fill_values(uint8_t *v, int n, uint64_t seed, float bound)
{
	gen_rng rng;
	gen_rng_seed(&rng, seed);
	for(int i = 0; i < n; i++)
	{
		uint32_t bits;
		float f = gen_rng_xavier(&rng, bound);
		memcpy(&bits, &f, sizeof bits);
		(void)udec_from_binary_float_bits(
			UDEC16, UDEC_FP_FMT_FP32, bits,
			v + (size_t)i * 8);
	}
}

int main(int argc, char **argv)
{
	const char *scratch =
		argc > 1 ? argv[1] : "/tmp/test_grown.gnck3g";
	gen_gstate *gs = gen_gstate_create();
	gen_gstate *gs2 = gen_gstate_create();
	gen_gstate *gs3 = gen_gstate_create();
	uint8_t *h0 = (uint8_t *)malloc((size_t)2048 * 8);
	uint8_t *target = (uint8_t *)calloc((size_t)256, 8);
	gen_grown *gm = NULL;
	gen_grown *gm2 = NULL;
	gen_grown_forward_result fr;
	gen_grown_learn_result lr;
	char dig_seed[65], dig_trained[65], dig_trained2[65], d[65];
	check(gs != NULL && gs2 != NULL && gs3 != NULL, "gstate create");
	check(h0 != NULL && target != NULL, "input buffers");
	if(!gs || !gs2 || !gs3 || !h0 || !target) return 1;
	gen_gstate_init_seeded(gs, 20270101u, 0.05f);
	gen_gstate_init_seeded(gs2, 20270101u, 0.05f);
	gen_gstate_digest(gs, dig_seed);
	fill_values(h0, 2048, 424242u, 0.05f);

	/* 1 + 2: forward, JEPA record, determinism on one model. */
	gm = gen_grown_create(gs);
	check(gm != NULL, "grown create");
	if(!gm) return 1;
	printf("weights arena used %llu cap %llu; scratch cap %llu\n",
	       (unsigned long long)gen_grown_weights_arena_used(gm),
	       (unsigned long long)gen_grown_weights_arena_cap(gm),
	       (unsigned long long)gen_grown_scratch_arena_cap(gm));
	check(gen_grown_weights_arena_used(gm) == 50331648u,
	      "weights arena holds exactly the four matrices");
	check(gen_grown_forward(gm, h0, 2, NULL, NULL, &fr) == 0,
	      "forward runs");
	printf("forward cycles %d grades %.9g %.9g record %s\n",
	       fr.cycles, (double)fr.grade[0], (double)fr.grade[1],
	       fr.record_digest);
	for(int t = 0; t < fr.cycles; t++)
	{
		check(fr.grade[t] >= 0.f && isfinite(fr.grade[t]),
		      "grade finite and nonnegative");
		printf("  t%d pred %s realized %s\n", t,
		       fr.pred_digest[t], fr.realized_digest[t]);
	}
	{
		gen_grown_forward_result fr2;
		check(gen_grown_forward(gm, h0, 2, NULL, NULL, &fr2) == 0,
		      "forward reruns");
		check(!strcmp(fr.record_digest, fr2.record_digest),
		      "forward deterministic on one model");
	}

	/* 3: the zero-update ledger check on the fresh state. */
	{
		float *dec = (float *)malloc((size_t)4194304u *
					     sizeof(float));
		gen_u16_diag dg;
		char before[65], after[65];
		check(dec != NULL, "decode buffer");
		gen_gstate_space_digest(gs2, GEN_SPACE_LATENT, before);
		gen_gstate_decode_space(gs2, GEN_SPACE_LATENT, dec);
		gen_gstate_apply_space(gs2, GEN_SPACE_LATENT, dec,
				       GEN_U16_RNE, 1u, &dg);
		gen_gstate_space_digest(gs2, GEN_SPACE_LATENT, after);
		printf("zero update: moved %llu clamp %llu residual "
		       "max %.6f counts, nonzero %llu\n",
		       (unsigned long long)dg.proposed_moved,
		       (unsigned long long)dg.clamp_events,
		       (double)gen_gstate_residual_max_abs(
			       gs2, GEN_SPACE_LATENT),
		       (unsigned long long)gen_gstate_residual_nonzero(
			       gs2, GEN_SPACE_LATENT));
		check(dg.proposed_moved == 0, "zero update moves zero");
		check(!strcmp(before, after),
		      "zero update leaves digest unchanged");
		check(gen_gstate_residual_max_abs(gs2,
						  GEN_SPACE_LATENT) <=
			      0.51f,
		      "zero-update residuals are sub-quantum remainder");
		free(dec);
	}

	/* 4: one learn transaction on the library path. */
	check(gen_grown_learn(gm, h0, target, 2, "2", GEN_U16_RNE,
			      777u, &lr) == 0,
	      "learn transaction runs");
	printf("learn: loss %.9g -> %.9g (measured), jepa grade mean "
	       "%.9g, moved %llu, clamp %llu, sat %llu\n",
	       (double)lr.loss_pre, (double)lr.loss_post,
	       (double)lr.jepa_grade_mean,
	       (unsigned long long)lr.proposed_moved,
	       (unsigned long long)lr.clamp_events,
	       (unsigned long long)lr.sat_candidate);
	check(isfinite(lr.loss_pre) && isfinite(lr.loss_post) &&
		      lr.loss_pre > 0.f,
	      "losses finite, pre positive");
	gen_gstate_digest(gs, dig_trained);
	for(int s = 0; s < GEN_SPACE_COUNT; s++)
	{
		gen_gstate_space_digest(gs, s, d);
		printf("  space %-15s digest %s residual nonzero %llu "
		       "max %.4f\n",
		       gen_space_lookup(s)->name, d,
		       (unsigned long long)gen_gstate_residual_nonzero(
			       gs, s),
		       (double)gen_gstate_residual_max_abs(gs, s));
	}
	check(strcmp(dig_seed, dig_trained) != 0 ||
		      gen_gstate_residual_nonzero(gs,
						  GEN_SPACE_LATENT) > 0,
	      "training moved the state or the ledger");

	/* 6: checkpoint round trip of the trained state. */
	check(gen_gstate_save(gs, scratch) == 0, "GNCK3G save trained");
	check(gen_gstate_load(gs3, scratch) == 0, "GNCK3G load trained");
	gen_gstate_digest(gs3, d);
	check(!strcmp(d, dig_trained), "trained digest round trip");

	/* 5: the identical transaction on the second model. */
	gm2 = gen_grown_create(gs2);
	check(gm2 != NULL, "second grown create");
	if(gm2)
	{
		gen_grown_forward_result fr3;
		gen_grown_learn_result lr2;
		check(gen_grown_forward(gm2, h0, 2, NULL, NULL, &fr3) ==
			      0 &&
			      !strcmp(fr.record_digest,
				      fr3.record_digest),
		      "forward deterministic across models");
		check(gen_grown_learn(gm2, h0, target, 2, "2",
				      GEN_U16_RNE, 777u, &lr2) == 0,
		      "second learn runs");
		gen_gstate_digest(gs2, dig_trained2);
		printf("determinism: trained digests %s vs %s; losses "
		       "%.9g -> %.9g\n",
		       dig_trained, dig_trained2, (double)lr2.loss_pre,
		       (double)lr2.loss_post);
		check(!strcmp(dig_trained, dig_trained2),
		      "learn deterministic across models");
		check(lr2.loss_pre == lr.loss_pre &&
			      lr2.loss_post == lr.loss_post,
		      "learn losses identical across models");
	}

	/* 7: budgets as built. */
	{
		uint64_t stored = gen_gstate_codes_bytes(gs) +
				  gen_gstate_scales_bytes(gs) +
				  gen_gstate_residual_bytes(gs);
		uint64_t cand = (4194304ull + 1048576ull + 1048576ull) *
				sizeof(float);
		uint64_t resident = stored +
				    gen_grown_weights_arena_cap(gm) +
				    gen_grown_scratch_arena_cap(gm) +
				    1048576ull + cand;
		printf("resident: stored %llu + weights cap %llu + "
		       "scratch cap %llu + act cap 1048576 + cand "
		       "%llu = %llu (1 GiB = 1073741824)\n",
		       (unsigned long long)stored,
		       (unsigned long long)gen_grown_weights_arena_cap(gm),
		       (unsigned long long)gen_grown_scratch_arena_cap(gm),
		       (unsigned long long)cand,
		       (unsigned long long)resident);
		check(resident < 1073741824ull, "resident fits 1 GiB");
	}

	gen_grown_free(gm);
	gen_grown_free(gm2);
	gen_gstate_free(gs);
	gen_gstate_free(gs2);
	gen_gstate_free(gs3);
	free(h0);
	free(target);
	if(fails)
	{
		printf("GROWN: FAIL (%d)\n", fails);
		return 1;
	}
	printf("GROWN: PASS\n");
	return 0;
}
