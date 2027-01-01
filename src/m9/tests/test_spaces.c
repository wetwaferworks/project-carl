/* test_spaces.c - the Prong 1 regression floor for the six-space
 * layout and the Weight Storage Layer (PRONG1-GROWN-CARL-DESIGN.md
 * Steps 0-2), at miniature scale:
 *   1. the space table: grown counts sum to JD's 15,728,640; the
 *      miniature counts reproduce today's family inventory exactly
 *      (hemispheres 22,016 each, J-Space 398,848, Metacognate
 *      152,832, JEPA and Latent zero), summing to 595,712.
 *   2. the floor: the stored baselines decode through the WSL to
 *      exactly their recorded model digests (Baseline-A GNCK2
 *      efcb51f6, Baseline-B GNCK2 7f050df0, Baseline-A FP32
 *      b83f86a3), the same digests gnck_eval reports.
 *   3. per-space digests: each space digests independently; the
 *      empty spaces digest as the SHA-256 of the empty input; the
 *      composed digest is stable across a decode round trip.
 *   4. the zero-update invariant through the WSL: a candidate equal
 *      to the decoded state moves zero counts under RNE, and the
 *      stored per-space digests are unchanged by it.
 *   5. save/load through the WSL reproduces the per-space digests
 *      and the decoded model digest exactly.
 * Usage: test_spaces [weights_dir] [scratch_path] */
#include "gen_spaces.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *DIGEST_A_FP32 =
	"b83f86a3a744199c639d997f576f8901c4e7047707a2e441b7ae0f779427cd25";
static const char *DIGEST_A_GNCK2 =
	"efcb51f6f87fe409e578d6563e2de480b33dc84746b10883fe34c1d3287f4844";
static const char *DIGEST_B_GNCK2 =
	"7f050df0292a7cb38071c0e4c83fa36f22591bb25f03fe3a59425869218728a4";
static const char *DIGEST_EMPTY =
	"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";

static int fails = 0;

static void check(int ok, const char *what)
{
	if(!ok)
	{
		printf("FAIL: %s\n", what);
		fails++;
	}
}

static void check_digest(const char *got, const char *want,
			 const char *what)
{
	if(strcmp(got, want))
	{
		printf("FAIL: %s\n  got  %s\n  want %s\n", what, got, want);
		fails++;
	}
}

int main(int argc, char **argv)
{
	const char *wdir = argc > 1 ? argv[1] : "../../weights";
	const char *scratch = argc > 2 ? argv[2] : "/tmp/test_spaces.gnck2";
	char path[1024];
	char d[65], d2[65];

	/* 1. the space table */
	check(gen_space_total_grown() == 15728640u, "grown total");
	check(gen_space_total_miniature() == GEN_COUNT_TOTAL,
	      "miniature total");
	static const uint32_t want_mini[GEN_SPACE_COUNT] = {
		22016u, 22016u, 0u, 398848u, 0u, 152832u
	};
	for(int s = 0; s < GEN_SPACE_COUNT; s++)
	{
		const gen_space_desc *info = gen_space_lookup(s);
		check(info != NULL, "space info present");
		check(info && info->miniature_count == want_mini[s],
		      "miniature space count");
		printf("space %-15s grown %9u miniature %7u\n", info->name,
		       info->grown_count, info->miniature_count);
	}

	gen_model *m = gen_model_create();
	gen_model *work = gen_model_create();
	gen_wsl *w = gen_wsl_create();
	gen_wsl *w2 = gen_wsl_create();
	check(m != NULL && work != NULL && w != NULL && w2 != NULL,
	      "floor allocations");

	/* 2. the floor: stored baselines through the WSL */
	snprintf(path, sizeof path, "%s/Baseline-A-ep35-weights.gnck2",
		 wdir);
	check(gen_wsl_load(w, path) == 0, "WSL load Baseline-A GNCK2");
	gen_wsl_decode(w, m);
	gen_model_digest(m, -1, d);
	printf("Baseline-A GNCK2 decoded digest %s\n", d);
	check_digest(d, DIGEST_A_GNCK2, "Baseline-A GNCK2 digest");

	snprintf(path, sizeof path, "%s/Baseline-B-ep35-weights.gnck2",
		 wdir);
	check(gen_wsl_load(w2, path) == 0, "WSL load Baseline-B GNCK2");
	gen_wsl_decode(w2, work);
	gen_model_digest(work, -1, d);
	printf("Baseline-B GNCK2 decoded digest %s\n", d);
	check_digest(d, DIGEST_B_GNCK2, "Baseline-B GNCK2 digest");

	snprintf(path, sizeof path, "%s/Baseline-A-ep35-weights.gnck",
		 wdir);
	size_t extra_len = 0;
	check(gen_checkpoint_load(m, NULL, 0, &extra_len, path) == 0,
	      "FP32 Baseline-A load");
	gen_model_digest(m, -1, d);
	printf("Baseline-A FP32  digest          %s\n", d);
	check_digest(d, DIGEST_A_FP32, "Baseline-A FP32 digest");

	/* back to Baseline-A GNCK2 in w for the remaining stages */
	snprintf(path, sizeof path, "%s/Baseline-A-ep35-weights.gnck2",
		 wdir);
	check(gen_wsl_load(w, path) == 0, "WSL reload Baseline-A GNCK2");
	gen_wsl_decode(w, m);

	/* 3. per-space digests */
	char space_dig[GEN_SPACE_COUNT][65];
	for(int s = 0; s < GEN_SPACE_COUNT; s++)
	{
		gen_space_model_digest(m, s, space_dig[s]);
		gen_wsl_space_digest(w, s, d2);
		printf("space %-15s model %s state %s\n",
		       gen_space_lookup(s)->name, space_dig[s], d2);
	}
	gen_space_model_digest(m, GEN_SPACE_JEPA, d);
	check_digest(d, DIGEST_EMPTY, "JEPA space digests empty");
	gen_space_model_digest(m, GEN_SPACE_LATENT, d);
	check_digest(d, DIGEST_EMPTY, "Latent space digests empty");
	gen_space_composed_digest(m, d);
	gen_wsl_decode(w, work);
	gen_space_composed_digest(work, d2);
	check_digest(d2, d, "composed digest stable across decode");

	/* 4. zero-update invariant through the WSL apply path */
	char before[GEN_SPACE_COUNT][65];
	for(int s = 0; s < GEN_SPACE_COUNT; s++)
		gen_wsl_space_digest(w, s, before[s]);
	gen_u16_diag diag;
	memset(&diag, 0, sizeof diag);
	gen_wsl_apply(w, m, GEN_U16_RNE, 0, &diag);
	printf("zero update: proposed_moved %llu clamp %llu "
	       "residual max %.6f nonzero %llu\n",
	       (unsigned long long)diag.proposed_moved,
	       (unsigned long long)diag.clamp_events,
	       (double)gen_wsl_residual_max_abs(w),
	       (unsigned long long)gen_wsl_residual_nonzero(w));
	check(diag.proposed_moved == 0, "zero update moves zero counts");
	for(int s = 0; s < GEN_SPACE_COUNT; s++)
	{
		gen_wsl_space_digest(w, s, d);
		check_digest(d, before[s],
			     "space digest unchanged by zero update");
	}

	/* 5. save/load round trip through the WSL */
	check(gen_wsl_save(w, NULL, 0, scratch) == 0, "WSL save");
	check(gen_wsl_load(w2, scratch) == 0, "WSL load round trip");
	for(int s = 0; s < GEN_SPACE_COUNT; s++)
	{
		gen_wsl_space_digest(w2, s, d);
		check_digest(d, before[s], "round trip space digest");
	}
	gen_wsl_decode(w2, work);
	gen_model_digest(work, -1, d);
	check_digest(d, DIGEST_A_GNCK2, "round trip decoded digest");

	gen_wsl_free(w);
	gen_wsl_free(w2);
	gen_model_free(m);
	gen_model_free(work);

	if(fails)
	{
		printf("SPACES FLOOR: FAIL (%d)\n", fails);
		return 1;
	}
	printf("SPACES FLOOR: PASS\n");
	return 0;
}
