/* item1_run.c - Resumed Item 1 decimal-arm trainer and harness
 * gate (run-crew code under PROTOCOL-ITEM1.md; the m9 tree is
 * untouched). Modes:
 *   run    --arm 1A|1B --rep R --seq N --out DIR
 *             --progress DIR --src-rev S --lib-rev L
 *   gate   --out DIR        (the Arm 1B harness gate)
 *   verify --manifest FILE --dir DIR
 * Standing configuration (protocol): grown hemisphere-inclusive
 * model, SGD, lr "2", 3 cycles per transaction, 35 transactions,
 * fresh seeded init at bound 0.05, V2 stochastic draw version 1,
 * one draw seed per transaction (task seed + t - 1). Validation:
 * 48 bank vectors from the bank seed, forward only, trunk MSE
 * against the zero target at 3 cycles, in the arm's arithmetic. */
#include "gen_grown.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define UDEC_STATIC 1
#include "udec.h"
#include "udec_conv.h"
#include "genesis/gen_genesis.h"

#define NTRANS 35
#define NCYCLES 3
#define NBANK 48

static const char *const SPACE_NAMES[GEN_SPACE_COUNT] = {
	"LEFT", "RIGHT", "JEPA", "JSPACE", "LATENT", "METACOGNATE"
};

static uint64_t seed_init_of(int rep)
{
	return 20270101ull + (uint64_t)(rep - 1) * 7919ull;
}

/* Fill a float vector from the tree's stream rule (splitmix64
 * gen_rng, Xavier uniform at the declared bound), drawing in
 * order from a stream the caller keeps across draws. */
static void draw_floats(gen_rng *rng, float *out, int n, float bound)
{
	for(int i = 0; i < n; i++) out[i] = gen_rng_xavier(rng, bound);
}

static void floats_to_udec(const float *in, uint8_t *out, int n)
{
	for(int i = 0; i < n; i++)
	{
		uint32_t bits;
		memcpy(&bits, in + i, sizeof bits);
		(void)udec_from_binary_float_bits(
			UDEC16, UDEC_FP_FMT_FP32, bits,
			out + (size_t)i * 8);
	}
}

static const char *tier_name(int t)
{
	switch(t)
	{
	case UDEC_TIER_AVX512: return "AVX512";
	case UDEC_TIER_AVX2: return "AVX2";
	case UDEC_TIER_AVX: return "AVX";
	case UDEC_TIER_SSE42: return "SSE42";
	case UDEC_TIER_NEON: return "NEON";
	case UDEC_TIER_SCALAR: return "SCALAR";
	default: return "AUTO";
	}
}

static void progress_line(const char *pdir, const char *line)
{
	char path[1024];
	FILE *f;
	snprintf(path, sizeof path, "%s/console-progress.txt", pdir);
	f = fopen(path, "a");
	if(!f) return;
	fprintf(f, "%s\n", line);
	fclose(f);
}

static void progress_header(const char *pdir, const char *run_id,
			    const char *arm, int rep, uint64_t seed)
{
	char path[1024];
	FILE *f;
	snprintf(path, sizeof path, "%s/console-header.txt", pdir);
	f = fopen(path, "w");
	if(!f) return;
	fprintf(f, "RUN %s\nItem 1\nArm %s\nReplicate %d\nSeed %llu\n"
		   "Seat workstation\n",
		run_id, arm, rep, (unsigned long long)seed);
	fclose(f);
}

/* Validation over the bank: mean of the per-vector trunk MSE,
 * each computed by the library-arithmetic validate entry. */
static int validate(gen_grown *gm, uint64_t bank_seed, float *loss_out)
{
	gen_rng rng;
	float *vec = (float *)malloc((size_t)2048 * sizeof(float));
	uint8_t *h0 = (uint8_t *)malloc((size_t)2048 * 8);
	uint8_t *target = (uint8_t *)calloc((size_t)256, 8);
	double acc = 0.0;
	if(!vec || !h0 || !target)
	{
		free(vec); free(h0); free(target);
		return -1;
	}
	gen_rng_seed(&rng, bank_seed);
	for(int b = 0; b < NBANK; b++)
	{
		float l;
		draw_floats(&rng, vec, 2048, 0.05f);
		floats_to_udec(vec, h0, 2048);
		if(gen_grown_validate_full(gm, h0, NCYCLES, target,
					   &l) != 0)
		{
			free(vec); free(h0); free(target);
			return -1;
		}
		acc += (double)l;
	}
	free(vec); free(h0); free(target);
	*loss_out = (float)(acc / NBANK);
	return 0;
}

static int mode_run(int argc, char **argv)
{
	const char *arm = NULL, *out = NULL, *pdir = NULL;
	const char *src_rev = "unknown", *lib_rev = "unknown";
	int rep = 0, seq = 0, ledger = 0;
	uint64_t s_init, s_task, s_bank;
	gen_gstate *gs = NULL;
	gen_grown *gm = NULL;
	gen_rng trng;
	float *vec = NULL;
	uint8_t *h0 = NULL, *target = NULL;
	float loss_init = 0.f, loss_final = 0.f;
	uint64_t moved_space[GEN_SPACE_COUNT] = {0};
	uint64_t clamp_tot = 0, satc_tot = 0;
	uint64_t cap_init = 0, cap_end = 0, zs_init = 0, zs_end = 0;
	float rmax_space[GEN_SPACE_COUNT] = {0};
	uint64_t rnonzero_tot = 0;
	float rmax_all = 0.f;
	char dig[65], path[1024], line[512], run_id[32];
	time_t t0;
	double wall;
	FILE *rec = NULL;
	int rc = 1;

	for(int i = 2; i + 1 < argc; i += 2)
	{
		if(!strcmp(argv[i], "--arm")) arm = argv[i + 1];
		else if(!strcmp(argv[i], "--rep")) rep = atoi(argv[i + 1]);
		else if(!strcmp(argv[i], "--seq")) seq = atoi(argv[i + 1]);
		else if(!strcmp(argv[i], "--out")) out = argv[i + 1];
		else if(!strcmp(argv[i], "--progress")) pdir = argv[i + 1];
		else if(!strcmp(argv[i], "--src-rev")) src_rev = argv[i + 1];
		else if(!strcmp(argv[i], "--threads"))
			gen_grown_set_threads((unsigned)atoi(argv[i + 1]));
		else if(!strcmp(argv[i], "--lib-rev")) lib_rev = argv[i + 1];
	}
	if(!arm || !out || !pdir || rep < 1 || rep > 8) return 2;
	ledger = !strcmp(arm, "1B") ? 1 : 0;
	if(strcmp(arm, "1A") && strcmp(arm, "1B")) return 2;
	s_init = seed_init_of(rep);
	s_task = s_init + 104729ull;
	s_bank = s_init + 208843ull;
	snprintf(run_id, sizeof run_id, "I1-%s-r%d", arm, rep);
	t0 = time(NULL);

	progress_header(pdir, run_id, arm, rep, s_init);
	snprintf(line, sizeof line, "PHASE INIT seed %llu",
		 (unsigned long long)s_init);
	progress_line(pdir, line);

	gs = gen_gstate_create();
	if(!gs) goto done;
	gen_gstate_init_seeded(gs, s_init, 0.05f);
	gen_gstate_digest(gs, dig);
	snprintf(line, sizeof line, "DIGEST init %s", dig);
	progress_line(pdir, line);
	for(int s = 0; s < GEN_SPACE_COUNT; s++)
	{
		cap_init += gen_gstate_saturated(gs, s);
		zs_init += gen_gstate_zero_scale_groups(gs, s);
	}
	gm = gen_grown_create(gs);
	if(!gm) goto done;
	gen_grown_set_ledger_read(gm, ledger);
	if(gen_grown_extend_hemispheres(gm) != 0) goto done;
	if(gen_grown_reload(gm) != 0) goto done;

	vec = (float *)malloc((size_t)2048 * sizeof(float));
	h0 = (uint8_t *)malloc((size_t)2048 * 8);
	target = (uint8_t *)calloc((size_t)256, 8);
	if(!vec || !h0 || !target) goto done;

	snprintf(path, sizeof path, "%s/run-record.json", out);
	rec = fopen(path, "w");
	if(!rec) goto done;
	fprintf(rec, "{\n \"run_id\": \"%s\",\n \"transactions\": [\n",
		run_id);

	progress_line(pdir, "PHASE VALIDATE_INIT");
	if(validate(gm, s_bank, &loss_init) != 0) goto done;
	printf("init_loss %.9g\n", (double)loss_init);

	gen_rng_seed(&trng, s_task);
	for(int t = 1; t <= NTRANS; t++)
	{
		gen_grown_learn_result lr;
		uint64_t dm[GEN_SPACE_COUNT];
		draw_floats(&trng, vec, 2048, 0.05f);
		floats_to_udec(vec, h0, 2048);
		if(gen_grown_learn_full(gm, h0, target, NCYCLES, "2",
					GEN_U16_STOCH,
					s_task + (uint64_t)(t - 1),
					&lr) != 0)
			goto done;
		for(int s = 0; s < GEN_SPACE_COUNT; s++)
		{
			dm[s] = gen_grown_last_moved(gm, s);
			moved_space[s] += dm[s];
			clamp_tot += gen_grown_last_clamp(gm, s);
			satc_tot += gen_grown_last_sat(gm, s);
		}
		fprintf(rec,
			"  {\"t\": %d, \"loss_pre\": %.9g, "
			"\"loss_post\": %.9g, \"jepa_grade_mean\": %.9g, "
			"\"moved\": %llu, \"moved_per_space\": "
			"[%llu, %llu, %llu, %llu, %llu, %llu]}%s\n",
			t, (double)lr.loss_pre, (double)lr.loss_post,
			(double)lr.jepa_grade_mean,
			(unsigned long long)lr.proposed_moved,
			(unsigned long long)dm[0],
			(unsigned long long)dm[1],
			(unsigned long long)dm[2],
			(unsigned long long)dm[3],
			(unsigned long long)dm[4],
			(unsigned long long)dm[5],
			t < NTRANS ? "," : "");
		snprintf(line, sizeof line, "PHASE TRANSACTION %d/%d",
			 t, NTRANS);
		progress_line(pdir, line);
		snprintf(line, sizeof line,
			 "MOVED LEFT %llu RIGHT %llu JEPA %llu "
			 "JSPACE %llu LATENT %llu METACOGNATE %llu",
			 (unsigned long long)moved_space[0],
			 (unsigned long long)moved_space[1],
			 (unsigned long long)moved_space[2],
			 (unsigned long long)moved_space[3],
			 (unsigned long long)moved_space[4],
			 (unsigned long long)moved_space[5]);
		progress_line(pdir, line);
	}
	fprintf(rec, " ]\n}\n");
	fclose(rec);
	rec = NULL;

	progress_line(pdir, "PHASE VALIDATE_END");
	if(validate(gm, s_bank, &loss_final) != 0) goto done;
	printf("final_loss %.9g\n", (double)loss_final);

	for(int s = 0; s < GEN_SPACE_COUNT; s++)
	{
		cap_end += gen_gstate_saturated(gs, s);
		zs_end += gen_gstate_zero_scale_groups(gs, s);
		rmax_space[s] = gen_gstate_residual_max_abs(gs, s);
		if(rmax_space[s] > rmax_all) rmax_all = rmax_space[s];
		rnonzero_tot += gen_gstate_residual_nonzero(gs, s);
	}
	gen_gstate_digest(gs, dig);
	snprintf(line, sizeof line, "DIGEST final %s", dig);
	progress_line(pdir, line);
	snprintf(path, sizeof path, "%s/final.gnck3g", out);
	if(gen_gstate_save(gs, path) != 0) goto done;

	wall = difftime(time(NULL), t0);
	{
		uint64_t stored = gen_gstate_codes_bytes(gs) +
			gen_gstate_scales_bytes(gs) +
			gen_gstate_residual_bytes(gs);
		uint64_t cand = (524288ull + 524288ull + 1048576ull +
				 1048576ull + 4194304ull) *
				sizeof(float);
		uint64_t resident = stored +
			gen_grown_weights_arena_cap(gm) +
			gen_grown_scratch_arena_cap(gm) + 1048576ull +
			gen_grown_hemi_arena_cap(gm) + cand;
		uint64_t total_moved = 0;
		FILE *mf;
		(void)udec_init();
		for(int s = 0; s < GEN_SPACE_COUNT; s++)
			total_moved += moved_space[s];
		snprintf(path, sizeof path, "%s/run-manifest.json", out);
		mf = fopen(path, "w");
		if(!mf) goto done;
		fprintf(mf, "{\n");
		fprintf(mf, " \"run_id\": \"%s\",\n", run_id);
		fprintf(mf, " \"seq\": %d,\n", seq);
		fprintf(mf, " \"item\": 1,\n");
		fprintf(mf, " \"arm\": \"%s\",\n", arm);
		fprintf(mf, " \"replicate\": %d,\n", rep);
		fprintf(mf, " \"seed_init\": %llu,\n",
			(unsigned long long)s_init);
		fprintf(mf, " \"seed_task\": %llu,\n",
			(unsigned long long)s_task);
		fprintf(mf, " \"seed_bank\": %llu,\n",
			(unsigned long long)s_bank);
		fprintf(mf, " \"seat\": \"workstation\",\n");
		fprintf(mf, " \"source_revision\": \"%s\",\n", src_rev);
		fprintf(mf, " \"library_revision\": \"%s\",\n", lib_rev);
		fprintf(mf, " \"backend_requested\": \"AUTO\",\n");
		fprintf(mf, " \"backend_effective\": \"%s\",\n",
			tier_name((int)udec_cpu_tier()));
		fprintf(mf, " \"threads_requested\": %u,\n",
			gen_grown_threads_requested());
		fprintf(mf, " \"threads_effective\": %u,\n",
			gen_grown_threads_effective());
		fprintf(mf, " \"status\": \"sealed\",\n");
		fprintf(mf, " \"initial_validation_loss\": %.9g,\n",
			(double)loss_init);
		fprintf(mf, " \"final_validation_loss\": %.9g,\n",
			(double)loss_final);
		fprintf(mf, " \"moved_per_space\": {");
		for(int s = 0; s < GEN_SPACE_COUNT; s++)
			fprintf(mf, "%s\"%s\": %llu", s ? ", " : "",
				SPACE_NAMES[s],
				(unsigned long long)moved_space[s]);
		fprintf(mf, "},\n");
		fprintf(mf, " \"total_moved\": %llu,\n",
			(unsigned long long)total_moved);
		fprintf(mf, " \"clamp_events_total\": %llu,\n",
			(unsigned long long)clamp_tot);
		fprintf(mf, " \"sat_candidate_total\": %llu,\n",
			(unsigned long long)satc_tot);
		fprintf(mf, " \"residual_max_abs_per_space\": {");
		for(int s = 0; s < GEN_SPACE_COUNT; s++)
			fprintf(mf, "%s\"%s\": %.9g", s ? ", " : "",
				SPACE_NAMES[s], (double)rmax_space[s]);
		fprintf(mf, "},\n");
		fprintf(mf, " \"residual_max_abs\": %.9g,\n",
			(double)rmax_all);
		fprintf(mf, " \"residual_nonzero_total\": %llu,\n",
			(unsigned long long)rnonzero_tot);
		fprintf(mf, " \"saturation_at_cap_init\": %llu,\n",
			(unsigned long long)cap_init);
		fprintf(mf, " \"saturation_at_cap_end\": %llu,\n",
			(unsigned long long)cap_end);
		fprintf(mf, " \"zero_scale_groups_init\": %llu,\n",
			(unsigned long long)zs_init);
		fprintf(mf, " \"zero_scale_groups_end\": %llu,\n",
			(unsigned long long)zs_end);
		fprintf(mf, " \"resident_bytes\": %llu,\n",
			(unsigned long long)resident);
		fprintf(mf, " \"wall_seconds\": %.1f,\n", wall);
		fprintf(mf, " \"final_digest\": \"%s\",\n", dig);
		fprintf(mf, " \"transactions\": %d,\n", NTRANS);
		fprintf(mf, " \"cycles_per_transaction\": %d,\n",
			NCYCLES);
		fprintf(mf, " \"draw_attestation\": {\"algorithm_version\""
			": 1, \"identity\": \"element index in canonical "
			"whole-model order\", \"seed_rule\": "
			"\"task_seed + (t - 1)\"}\n");
		fprintf(mf, "}\n");
		fclose(mf);
	}
	progress_line(pdir, "STATE SEALED");
	printf("sealed %s final_digest %s wall %.1f\n", run_id, dig,
	       wall);
	rc = 0;
done:
	if(rec) fclose(rec);
	if(rc != 0) progress_line(pdir, "STATE INCIDENT");
	free(vec); free(h0); free(target);
	if(gm) gen_grown_free(gm);
	if(gs) gen_gstate_free(gs);
	return rc;
}

/* ---- the Arm 1B harness gate (protocol, before Item 1 opens) ---- */

static int gate_fail(const char *what, FILE *out)
{
	fprintf(out, "GATE FAIL: %s\n", what);
	printf("GATE FAIL: %s\n", what);
	return 1;
}

static int mode_gate(const char *outdir)
{
	char path[1024];
	FILE *out;
	gen_gstate *gs = NULL, *gs2 = NULL;
	gen_grown *gm = NULL;
	uint8_t *h0 = NULL, *target = NULL;
	float *vec = NULL;
	gen_grown_learn_result lr;
	char dig[65];
	int fails = 0;

	snprintf(path, sizeof path, "%s/gate-record.txt", outdir);
	out = fopen(path, "w");
	if(!out) return 2;
	fprintf(out, "Arm 1B harness gate, PROTOCOL-ITEM1.md\n");

	/* Part A: ledger read disabled, the qualification record's
	 * hemisphere-inclusive smoke reproduced exactly. */
	gs = gen_gstate_create();
	vec = (float *)malloc((size_t)2048 * sizeof(float));
	h0 = (uint8_t *)malloc((size_t)2048 * 8);
	target = (uint8_t *)calloc((size_t)256, 8);
	if(!gs || !vec || !h0 || !target)
	{
		fails += gate_fail("gate allocations", out);
		goto done;
	}
	gen_gstate_init_seeded(gs, 20270101u, 0.05f);
	{
		gen_rng rng;
		gen_rng_seed(&rng, 424242u);
		draw_floats(&rng, vec, 2048, 0.05f);
	}
	floats_to_udec(vec, h0, 2048);
	gm = gen_grown_create(gs);
	if(!gm)
	{
		fails += gate_fail("gate grown create", out);
		goto done;
	}
	gen_grown_set_ledger_read(gm, 0);
	if(gen_grown_extend_hemispheres(gm) != 0)
	{
		fails += gate_fail("gate extension", out);
		goto done;
	}
	if(gen_grown_learn_full(gm, h0, target, 2, "2", GEN_U16_RNE,
				777u, &lr) != 0)
	{
		fails += gate_fail("gate learn_full", out);
		goto done;
	}
	gen_gstate_digest(gs, dig);
	fprintf(out, "ledger OFF smoke: trained digest %s\n", dig);
	fprintf(out, "ledger OFF smoke: losses %.9g -> %.9g, grade "
		"mean %.9g, moved %llu\n",
		(double)lr.loss_pre, (double)lr.loss_post,
		(double)lr.jepa_grade_mean,
		(unsigned long long)lr.proposed_moved);
	printf("gate smoke digest %s losses %.9g -> %.9g\n", dig,
	       (double)lr.loss_pre, (double)lr.loss_post);
	if(strcmp(dig,
		  "3bf015b7f47dae575459673c67fc422ac16df02852ad8eb3e0252d0214ca5f6c"))
		fails += gate_fail("ledger OFF digest != 3bf015b7...",
				   out);
	if(fabsf(lr.loss_pre - 0.0129173873f) > 1e-6f ||
	   fabsf(lr.loss_post - 0.00162686908f) > 1e-7f)
		fails += gate_fail("ledger OFF losses off record", out);
	gen_grown_free(gm);
	gm = NULL;
	gen_gstate_free(gs);
	gs = NULL;

	/* Part B: ledger identity and the zero intended update,
	 * on every space. */
	gs2 = gen_gstate_create();
	if(!gs2)
	{
		fails += gate_fail("gate gstate 2", out);
		goto done;
	}
	gen_gstate_init_seeded(gs2, 20270101u, 0.05f);
	for(int s = 0; s < GEN_SPACE_COUNT; s++)
	{
		uint32_t n = gen_space_lookup(s)->grown_count;
		float *cand = (float *)malloc((size_t)n * sizeof(float));
		gen_u16_diag dg;
		if(!cand)
		{
			fails += gate_fail("gate cand alloc", out);
			break;
		}
		/* Build the ledger: zero intended update, read OFF. */
		gen_gstate_decode_space_ledger(gs2, s, cand, 0);
		gen_gstate_apply_space(gs2, s, cand, GEN_U16_RNE, 1u,
				       &dg);
		if(dg.proposed_moved != 0)
		{
			char what[128];
			snprintf(what, sizeof what,
				 "zero update (off) moved %llu in %s",
				 (unsigned long long)dg.proposed_moved,
				 SPACE_NAMES[s]);
			fails += gate_fail(what, out);
		}
		/* Identity: ledger decode = (count + residual) x
		 * (scale / 100), element for element. */
		gen_gstate_decode_space_ledger(gs2, s, cand, 1);
		for(uint32_t k = 0; k < n; k++)
		{
			float gm_ = gen_gstate_group_scale(
					      gs2, s, k / 128u) /
				    100.f;
			float expect = ((float)gen_gstate_count_at(
						gs2, s, k) +
					gen_gstate_residual_at(
						gs2, s, k)) *
				       gm_;
			if(cand[k] != expect)
			{
				char what[128];
				snprintf(what, sizeof what,
					 "ledger identity fails in %s "
					 "at %u",
					 SPACE_NAMES[s], k);
				fails += gate_fail(what, out);
				break;
			}
		}
		/* Zero intended update, read ON: nothing moves. */
		gen_gstate_apply_space(gs2, s, cand, GEN_U16_RNE, 1u,
				       &dg);
		if(dg.proposed_moved != 0)
		{
			char what[128];
			snprintf(what, sizeof what,
				 "zero update (on) moved %llu in %s",
				 (unsigned long long)dg.proposed_moved,
				 SPACE_NAMES[s]);
			fails += gate_fail(what, out);
		}
		free(cand);
	}
	fprintf(out, "ledger ON identity and zero-update: %s\n",
		fails ? "see failures above" : "PASS on all six spaces");
done:
	if(gm) gen_grown_free(gm);
	if(gs) gen_gstate_free(gs);
	if(gs2) gen_gstate_free(gs2);
	free(vec); free(h0); free(target);
	fprintf(out, "GATE: %s\n", fails ? "FAIL" : "PASS");
	fclose(out);
	printf("GATE: %s\n", fails ? "FAIL" : "PASS");
	return fails ? 1 : 0;
}

/* ---- standalone verification of a sealed run ---- */

static int mode_verify(const char *manifest, const char *dir)
{
	FILE *f = fopen(manifest, "r");
	char buf[65536], want[65] = "", got[65], path[1024];
	gen_gstate *gs;
	size_t rd;
	if(!f) return 2;
	rd = fread(buf, 1, sizeof buf - 1, f);
	buf[rd] = '\0';
	fclose(f);
	{
		const char *p = strstr(buf, "\"final_digest\"");
		if(!p) return 2;
		p = strchr(p, ':');
		if(!p) return 2;
		p = strchr(p, '"');
		if(!p || strlen(p) < 65) return 2;
		memcpy(want, p + 1, 64);
		want[64] = '\0';
	}
	gs = gen_gstate_create();
	if(!gs) return 2;
	snprintf(path, sizeof path, "%s/final.gnck3g", dir);
	if(gen_gstate_load(gs, path) != 0)
	{
		printf("VERIFY FAIL: checkpoint load\n");
		gen_gstate_free(gs);
		return 1;
	}
	gen_gstate_digest(gs, got);
	gen_gstate_free(gs);
	if(strcmp(want, got))
	{
		printf("VERIFY FAIL: digest %s != manifest %s\n", got,
		       want);
		return 1;
	}
	printf("VERIFY PASS: %s\n", got);
	return 0;
}

int main(int argc, char **argv)
{
	const char *th_env = getenv("ITEM1_THREADS");
	if(th_env) gen_grown_set_threads((unsigned)atoi(th_env));
	if(argc >= 2 && !strcmp(argv[1], "run"))
		return mode_run(argc, argv);
	if(argc >= 4 && !strcmp(argv[1], "gate"))
		return mode_gate(argv[3]);
	if(argc >= 6 && !strcmp(argv[1], "verify"))
		return mode_verify(argv[3], argv[5]);
	fprintf(stderr, "usage: item1_run run|gate --out DIR|verify "
		"--manifest F --dir D\n");
	return 2;
}
