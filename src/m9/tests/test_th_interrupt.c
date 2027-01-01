/* test_th_interrupt.c - the Timing Handshake Q4 variant of
 * test_grown_interrupt.c: the Step 4 interruption proof re-run
 * at a configured thread count (TH_THREADS, default 1),
 * everything else identical, so the threaded proof and the
 * serial proof differ only in the execution parameter.
 *
 * Original header follows.
 *
 * test_grown_interrupt.c - Prong 1 design Step 4 on the grown
 * learn path: the interruption proof (interrupted versus
 * uninterrupted, identity, not closeness).
 *
 * The run under proof is the build report's seed-777 smoke
 * configuration extended to four identical learn transactions
 * (seeded substrate 20270101 at bound 0.05; h0 seeded 424242;
 * cycles 2; lr "2"; RNE; draw seed 777; zero target), with the
 * Phase 1 zero-update check on the Latent Space inserted at
 * the same point of the operation stream in every arm (after
 * transaction 2). Three modes, three separate processes when
 * driven by gates/run_interrupt_proof.sh:
 *
 *   full          : T1 T2, zero-update check, T3 T4, in one
 *                   uninterrupted process.
 *   part1 <ckpt>  : T1 T2, GNCK3G checkpoint, prints READY and
 *                   waits; the driver SIGKILLs it there. No
 *                   cleanup runs: the process dies holding its
 *                   in-memory state, and only the checkpoint
 *                   on disk survives.
 *   part2 <ckpt>  : a fresh process and a fresh grid state:
 *                   load the checkpoint, zero-update check,
 *                   T3 T4.
 *
 * The proof (the driver's comparisons): part2's loaded digest
 * equals part1's checkpoint-time digest; both zero-update
 * checks move zero counts with the composed digest unchanged;
 * part2's final composed digest and residual digest equal
 * full's exactly. The residual digest is a SHA-256 over every
 * space's residual ledger in canonical order, read back
 * element by element through gen_gstate_residual_at (host
 * float bytes; both arms run the same binary on the same
 * seat, which is the comparison the design asks for).
 *
 * This test is built and run by gates/run_interrupt_proof.sh
 * (a separate, longer run by design, like gates/run_lsan.sh);
 * build.sh does not build it. Usage:
 *   test_grown_interrupt full
 *   test_grown_interrupt part1 <ckpt_path>
 *   test_grown_interrupt part2 <ckpt_path> */
#include "gen_grown.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "mjolnir/mj_hash.h"

#define UDEC_STATIC 1
#include "udec.h"
#include "udec_conv.h"

/* Fill a UDEC16 vector with seeded working values, through
 * the library's bit-exact binary-float converter at <1,6>
 * (the same helper as test_grown.c). */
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

/* One transaction of the smoke configuration, printed as
 * measured. */
static int run_txn(gen_grown *gm, const uint8_t *h0,
		   const uint8_t *target, const char *tag)
{
	gen_grown_learn_result lr;
	if(gen_grown_learn(gm, h0, target, 2, "2", GEN_U16_RNE,
			   777u, &lr) != 0)
	{
		printf("TXN %s FAILED\n", tag);
		return -1;
	}
	printf("TXN %s loss %.9g -> %.9g moved %llu clamp %llu "
	       "sat %llu\n",
	       tag, (double)lr.loss_pre, (double)lr.loss_post,
	       (unsigned long long)lr.proposed_moved,
	       (unsigned long long)lr.clamp_events,
	       (unsigned long long)lr.sat_candidate);
	fflush(stdout);
	return 0;
}

/* The zero-update check, Phase 1's way, on the Latent Space:
 * the candidate is the decoded stored weights themselves, so
 * a healthy ledger moves zero counts and leaves the composed
 * digest unchanged. Returns 0 iff both hold. */
static int zero_check(gen_gstate *gs)
{
	float *dec = (float *)malloc((size_t)4194304u *
				     sizeof(float));
	gen_u16_diag dg;
	char before[65], after[65];
	int same;
	if(!dec) return -1;
	gen_gstate_digest(gs, before);
	gen_gstate_decode_space(gs, GEN_SPACE_LATENT, dec);
	gen_gstate_apply_space(gs, GEN_SPACE_LATENT, dec,
			       GEN_U16_RNE, 1u, &dg);
	gen_gstate_digest(gs, after);
	same = !strcmp(before, after);
	printf("ZERO_MOVED %llu\n",
	       (unsigned long long)dg.proposed_moved);
	printf("ZERO_DIGEST_SAME %d\n", same ? 1 : 0);
	fflush(stdout);
	free(dec);
	return (dg.proposed_moved == 0 && same) ? 0 : -1;
}

/* SHA-256 over the whole residual ledger, canonical space
 * order, element by element through the public readback. */
static void residual_digest(const gen_gstate *gs, char out[65])
{
	static const char hexd[] = "0123456789abcdef";
	mj_sha256_ctx c;
	uint8_t dig[MJ_SHA256_LEN];
	float buf[4096];
	mj_sha256_init(&c);
	for(int s = 0; s < GEN_SPACE_COUNT; s++)
	{
		uint32_t n = gen_space_lookup(s)->grown_count;
		uint32_t i = 0;
		while(i < n)
		{
			uint32_t m = n - i;
			if(m > 4096u) m = 4096u;
			for(uint32_t k = 0; k < m; k++)
				buf[k] = gen_gstate_residual_at(gs, s,
								i + k);
			mj_sha256_update(&c, buf,
					 (size_t)m * sizeof(float));
			i += m;
		}
	}
	mj_sha256_final(&c, dig);
	for(int i = 0; i < (int)MJ_SHA256_LEN; i++)
	{
		out[2 * i] = hexd[dig[i] >> 4];
		out[2 * i + 1] = hexd[dig[i] & 15];
	}
	out[64] = '\0';
}

/* The shared tail: zero-update check, T3, T4, final digests.
 * Reached by full (in one process) and by part2 (after the
 * checkpoint load), at the identical point of the stream. */
static int run_tail(gen_gstate *gs, gen_grown *gm,
		    const uint8_t *h0, const uint8_t *target)
{
	char d[65];
	if(zero_check(gs) != 0) return 1;
	if(run_txn(gm, h0, target, "T3") != 0) return 1;
	if(run_txn(gm, h0, target, "T4") != 0) return 1;
	gen_gstate_digest(gs, d);
	printf("FINAL_DIGEST %s\n", d);
	residual_digest(gs, d);
	printf("RESIDUAL_DIGEST %s\n", d);
	for(int s = 0; s < GEN_SPACE_COUNT; s++)
	{
		printf("  space %-15s residual nonzero %llu max %.4f\n",
		       gen_space_lookup(s)->name,
		       (unsigned long long)gen_gstate_residual_nonzero(
			       gs, s),
		       (double)gen_gstate_residual_max_abs(gs, s));
	}
	fflush(stdout);
	return 0;
}

/* The shared head: fresh seeded state, T1, T2, and the
 * checkpoint-time digest. On success *gs_out / *gm_out hold
 * the live state and model (caller frees). */
static int run_head(gen_gstate **gs_out, gen_grown **gm_out,
		    const uint8_t *h0, const uint8_t *target)
{
	gen_gstate *gs = gen_gstate_create();
	gen_grown *gm = NULL;
	char d[65];
	if(!gs) return -1;
	gen_gstate_init_seeded(gs, 20270101u, 0.05f);
	gm = gen_grown_create(gs);
	if(!gm)
	{
		gen_gstate_free(gs);
		return -1;
	}
	if(run_txn(gm, h0, target, "T1") != 0 ||
	    run_txn(gm, h0, target, "T2") != 0)
	{
		gen_grown_free(gm);
		gen_gstate_free(gs);
		return -1;
	}
	gen_gstate_digest(gs, d);
	printf("POST_DIGEST %s\n", d);
	fflush(stdout);
	*gs_out = gs;
	*gm_out = gm;
	return 0;
}

static int run_full(const uint8_t *h0, const uint8_t *target)
{
	gen_gstate *gs = NULL;
	gen_grown *gm = NULL;
	int rc;
	if(run_head(&gs, &gm, h0, target) != 0) return 1;
	rc = run_tail(gs, gm, h0, target);
	gen_grown_free(gm);
	gen_gstate_free(gs);
	return rc;
}

static int run_part1(const char *ckpt, const uint8_t *h0,
		     const uint8_t *target)
{
	gen_gstate *gs = NULL;
	gen_grown *gm = NULL;
	if(run_head(&gs, &gm, h0, target) != 0) return 1;
	if(gen_gstate_save(gs, ckpt) != 0)
	{
		printf("SAVE_FAILED\n");
		fflush(stdout);
		return 1;
	}
	/* The checkpoint has landed (save is transactional: the
	 * rename is the landing). Announce it and wait to be
	 * killed; nothing below this line ever runs. */
	printf("READY\n");
	fflush(stdout);
	for(;;)
		pause();
}

static int run_part2(const char *ckpt, const uint8_t *h0,
		     const uint8_t *target)
{
	gen_gstate *gs = gen_gstate_create();
	gen_grown *gm = NULL;
	char d[65];
	int rc;
	if(!gs) return 1;
	if(gen_gstate_load(gs, ckpt) != 0)
	{
		printf("LOAD_FAILED\n");
		gen_gstate_free(gs);
		return 1;
	}
	gen_gstate_digest(gs, d);
	printf("LOADED_DIGEST %s\n", d);
	fflush(stdout);
	gm = gen_grown_create(gs);
	if(!gm)
	{
		gen_gstate_free(gs);
		return 1;
	}
	rc = run_tail(gs, gm, h0, target);
	gen_grown_free(gm);
	gen_gstate_free(gs);
	return rc;
}

int main(int argc, char **argv)
{
	{
		const char *th_env = getenv("TH_THREADS");
		if(th_env) gen_grown_set_threads((unsigned)atoi(th_env));
		printf("THREADS requested %u effective %u\n",
		       gen_grown_threads_requested(),
		       gen_grown_threads_effective());
		fflush(stdout);
	}
	uint8_t *h0 = (uint8_t *)malloc((size_t)2048 * 8);
	uint8_t *target = (uint8_t *)calloc((size_t)256, 8);
	int rc = 2;
	if(!h0 || !target)
	{
		free(h0);
		free(target);
		return 1;
	}
	fill_values(h0, 2048, 424242u, 0.05f);
	if(argc >= 2 && !strcmp(argv[1], "full"))
		rc = run_full(h0, target);
	else if(argc >= 3 && !strcmp(argv[1], "part1"))
		rc = run_part1(argv[2], h0, target);
	else if(argc >= 3 && !strcmp(argv[1], "part2"))
		rc = run_part2(argv[2], h0, target);
	else
		fprintf(stderr,
			"usage: test_grown_interrupt full | "
			"part1 <ckpt> | part2 <ckpt>\n");
	free(h0);
	free(target);
	return rc;
}
