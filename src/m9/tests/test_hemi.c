/* test_hemi.c - proofs for the hemisphere extension of the
 * grown compute model (gen_grown): the two hemisphere spaces
 * wired into the grown cycle alongside the Latent, J-Space,
 * and JEPA paths, on the UDecimal C library throughout.
 *
 * Proofs, in order:
 *   1. The extension loads; the original weights-arena census
 *      is unchanged (the extension is additive, in its own
 *      arena), and the _full entry points refuse an
 *      unextended model.
 *   2. Hemisphere-inclusive forward at grown counts runs; the
 *      JEPA record carries a grade and both digests per
 *      transition; determinism on one model and across two
 *      identically seeded models.
 *   3. The residual ledger, Phase 1's way, on the Left
 *      Hemisphere: a zero update through the grown V2 apply
 *      moves zero counts, leaves the space digest unchanged,
 *      and leaves only the sub-quantum decode remainder.
 *   4. One hemisphere-inclusive learn transaction (library-
 *      formed candidates, V2 commit over the five trained
 *      spaces): losses and the JEPA grade mean reported as
 *      measured; the hemisphere spaces' digests move, the
 *      Metacognate's does not (its grown compute is not
 *      built; it is never an apply target here).
 *   5. Determinism of the whole transaction across models.
 *   6. GNCK3G save/load of the trained state is digest-exact.
 *   7. Budgets: arena capacities and the resident total
 *      against the 1 GiB envelope.
 * Usage: test_hemi [scratch_path] */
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
		argc > 1 ? argv[1] : "/tmp/test_hemi.gnck3g";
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
	char seed_l[65], seed_r[65], seed_mc[65];
	check(gs != NULL && gs2 != NULL && gs3 != NULL, "gstate create");
	check(h0 != NULL && target != NULL, "input buffers");
	if(!gs || !gs2 || !gs3 || !h0 || !target) return 1;
	gen_gstate_init_seeded(gs, 20270101u, 0.05f);
	gen_gstate_init_seeded(gs2, 20270101u, 0.05f);
	gen_gstate_digest(gs, dig_seed);
	gen_gstate_space_digest(gs, GEN_SPACE_LEFT, seed_l);
	gen_gstate_space_digest(gs, GEN_SPACE_RIGHT, seed_r);
	gen_gstate_space_digest(gs, GEN_SPACE_METACOGNATE, seed_mc);
	fill_values(h0, 2048, 424242u, 0.05f);

	/* 1: create, the unextended refusal, and the extension. */
	gm = gen_grown_create(gs);
	check(gm != NULL, "grown create");
	if(!gm) return 1;
	check(gen_grown_weights_arena_used(gm) == 50331648u,
	      "weights arena still holds exactly the four matrices");
	check(gen_grown_hemi_arena_cap(gm) == 0,
	      "hemisphere arena absent before extension");
	check(gen_grown_forward_full(gm, h0, 2, NULL, NULL, NULL) ==
		      -1,
	      "forward_full refuses an unextended model");
	check(gen_grown_extend_hemispheres(gm) == 0, "extension loads");
	check(gen_grown_hemi_arena_cap(gm) == 8396800u,
	      "hemisphere arena holds the two matrices plus slack");
	printf("extension: hemi arena cap %llu; weights arena used "
	       "%llu cap %llu; scratch cap %llu\n",
	       (unsigned long long)gen_grown_hemi_arena_cap(gm),
	       (unsigned long long)gen_grown_weights_arena_used(gm),
	       (unsigned long long)gen_grown_weights_arena_cap(gm),
	       (unsigned long long)gen_grown_scratch_arena_cap(gm));

	/* 2: forward_full, JEPA record, determinism on one model. */
	check(gen_grown_forward_full(gm, h0, 2, NULL, NULL, &fr) == 0,
	      "forward_full runs");
	printf("forward_full cycles %d grades %.9g %.9g record %s\n",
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
		check(gen_grown_forward_full(gm, h0, 2, NULL, NULL,
					     &fr2) == 0,
		      "forward_full reruns");
		check(!strcmp(fr.record_digest, fr2.record_digest),
		      "forward_full deterministic on one model");
	}

	/* 3: the zero-update ledger check on the Left Hemisphere. */
	{
		float *dec = (float *)malloc((size_t)524288u *
					     sizeof(float));
		gen_u16_diag dg;
		char before[65], after[65];
		check(dec != NULL, "decode buffer");
		gen_gstate_space_digest(gs2, GEN_SPACE_LEFT, before);
		gen_gstate_decode_space(gs2, GEN_SPACE_LEFT, dec);
		gen_gstate_apply_space(gs2, GEN_SPACE_LEFT, dec,
				       GEN_U16_RNE, 1u, &dg);
		gen_gstate_space_digest(gs2, GEN_SPACE_LEFT, after);
		printf("zero update (Left): moved %llu clamp %llu "
		       "residual max %.6f counts, nonzero %llu\n",
		       (unsigned long long)dg.proposed_moved,
		       (unsigned long long)dg.clamp_events,
		       (double)gen_gstate_residual_max_abs(
			       gs2, GEN_SPACE_LEFT),
		       (unsigned long long)gen_gstate_residual_nonzero(
			       gs2, GEN_SPACE_LEFT));
		check(dg.proposed_moved == 0, "zero update moves zero");
		check(!strcmp(before, after),
		      "zero update leaves digest unchanged");
		check(gen_gstate_residual_max_abs(gs2,
						  GEN_SPACE_LEFT) <=
			      0.51f,
		      "zero-update residuals are sub-quantum remainder");
		free(dec);
	}

	/* 4: one hemisphere-inclusive learn transaction. */
	check(gen_grown_learn_full(gm, h0, target, 2, "2",
				   GEN_U16_RNE, 777u, &lr) == 0,
	      "learn_full transaction runs");
	printf("learn_full: loss %.9g -> %.9g (measured), jepa grade "
	       "mean %.9g, moved %llu, clamp %llu, sat %llu\n",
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
	gen_gstate_space_digest(gs, GEN_SPACE_LEFT, d);
	check(strcmp(d, seed_l) != 0, "Left Hemisphere trained");
	gen_gstate_space_digest(gs, GEN_SPACE_RIGHT, d);
	check(strcmp(d, seed_r) != 0, "Right Hemisphere trained");
	gen_gstate_space_digest(gs, GEN_SPACE_METACOGNATE, d);
	check(!strcmp(d, seed_mc), "Metacognate digest untouched");
	check(gen_gstate_residual_nonzero(gs, GEN_SPACE_LEFT) > 0 &&
		      gen_gstate_residual_nonzero(gs,
						  GEN_SPACE_RIGHT) > 0,
	      "hemisphere ledgers carry the step's remainders");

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
		check(gen_grown_extend_hemispheres(gm2) == 0,
		      "second extension loads");
		check(gen_grown_forward_full(gm2, h0, 2, NULL, NULL,
					     &fr3) == 0 &&
			      !strcmp(fr.record_digest,
				      fr3.record_digest),
		      "forward_full deterministic across models");
		check(gen_grown_learn_full(gm2, h0, target, 2, "2",
					   GEN_U16_RNE, 777u, &lr2) == 0,
		      "second learn_full runs");
		gen_gstate_digest(gs2, dig_trained2);
		printf("determinism: trained digests %s vs %s; losses "
		       "%.9g -> %.9g\n",
		       dig_trained, dig_trained2, (double)lr2.loss_pre,
		       (double)lr2.loss_post);
		check(!strcmp(dig_trained, dig_trained2),
		      "learn_full deterministic across models");
		check(lr2.loss_pre == lr.loss_pre &&
			      lr2.loss_post == lr.loss_post,
		      "learn_full losses identical across models");
	}

	/* 7: budgets as built. */
	{
		uint64_t stored = gen_gstate_codes_bytes(gs) +
				  gen_gstate_scales_bytes(gs) +
				  gen_gstate_residual_bytes(gs);
		uint64_t cand = (524288ull + 524288ull + 1048576ull +
				 1048576ull + 4194304ull) *
				sizeof(float);
		uint64_t resident = stored +
				    gen_grown_weights_arena_cap(gm) +
				    gen_grown_scratch_arena_cap(gm) +
				    1048576ull +
				    gen_grown_hemi_arena_cap(gm) + cand;
		printf("resident: stored %llu + weights cap %llu + "
		       "scratch cap %llu + act cap 1048576 + hemi cap "
		       "%llu + cand %llu = %llu (1 GiB = 1073741824)\n",
		       (unsigned long long)stored,
		       (unsigned long long)gen_grown_weights_arena_cap(gm),
		       (unsigned long long)gen_grown_scratch_arena_cap(gm),
		       (unsigned long long)gen_grown_hemi_arena_cap(gm),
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
		printf("HEMI: FAIL (%d)\n", fails);
		return 1;
	}
	printf("HEMI: PASS\n");
	return 0;
}
