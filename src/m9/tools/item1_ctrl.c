/* item1_ctrl.c - Resumed Item 1 contemporary controls (Arms 1C
 * FP32, 1D FP64): a protocol implementation item under
 * PROTOCOL-ITEM1.md, mirroring the miniature cycle's FP64 port
 * pattern. The identical linear chain as gen_grown_learn_full
 * (same five trained transforms at the same shapes, same
 * 3-cycle forward, same task stream, bank, seeds, and
 * transaction count), carried end to end in native precision:
 * no grid, no group scales, no ledger, no rounding, no draw.
 * Initial weights are the FP32 decode of the replicate's
 * seeded grid state. Build with -DCTRL_FP64 for Arm 1D.
 *   run --arm 1C|1D --rep R --seq N --out DIR --progress DIR
 *       --src-rev S --lib-rev L
 *   verify --manifest FILE --dir DIR */
#include "gen_gstate.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "genesis/gen_genesis.h"
#include "mjolnir/mj_hash.h"

#ifdef CTRL_FP64
typedef double real;
#define ARM_NAME "1D"
#define PREC_NAME "FP64"
#else
typedef float real;
#define ARM_NAME "1C"
#define PREC_NAME "FP32"
#endif

#define NTRANS 35
#define NCYCLES 3
#define NBANK 48
#define HD 2048
#define CD 256
#define SD 512

static const char *const SPACE_NAMES[GEN_SPACE_COUNT] = {
	"LEFT", "RIGHT", "JEPA", "JSPACE", "LATENT", "METACOGNATE"
};
/* trained-block sizes in canonical order */
static const uint32_t BLK[6] = {
	524288u, 524288u, 1048576u, 1048576u, 4194304u, 0u
};

typedef struct chain {
	real *L, *R, *J, *C, *W, *A;
	real *gL, *gR, *gJ, *gC, *gW, *gA;
	real *init; /* snapshot of all blocks, canonical order */
} chain;

static void matvec(const real *w, const real *x, real *y,
		   int rows, int cols)
{
	for(int i = 0; i < rows; i++)
	{
		double acc = 0.0;
		const real *row = w + (size_t)i * cols;
		for(int j = 0; j < cols; j++) acc += (double)row[j] * x[j];
		y[i] = (real)acc;
	}
}

static void matvec_t(const real *w, const real *x, real *y,
		     int rows, int cols)
{
	/* y (cols) = W^T x (rows) */
	for(int j = 0; j < cols; j++) y[j] = 0;
	for(int i = 0; i < rows; i++)
	{
		double xi = x[i];
		const real *row = w + (size_t)i * cols;
		for(int j = 0; j < cols; j++) y[j] += (real)(row[j] * xi);
	}
}

static void outer_add(real *g, const real *a, const real *b,
		      int na, int nb)
{
	for(int i = 0; i < na; i++)
	{
		double ai = a[i];
		real *row = g + (size_t)i * nb;
		for(int j = 0; j < nb; j++) row[j] += (real)(ai * b[j]);
	}
}

typedef struct ws {
	real h[HD], hn[HD], ctx[CD], sl[CD], sr[CD], m[CD];
	real u[HD], wv[HD], pred[SD], realz[SD];
	real hs[NCYCLES][HD], ms[NCYCLES][CD];
	real ps[NCYCLES][SD], rs[NCYCLES][SD];
	real y[CD];
} ws;

static double forward(chain *c, ws *w, const real *h0, int cycles,
		      const real *target, double *grade_mean)
{
	double gacc = 0.0;
	memcpy(w->h, h0, sizeof w->h);
	for(int t = 0; t < cycles; t++)
	{
		double g = 0.0;
		memcpy(w->hs[t], w->h, sizeof w->h);
		matvec(c->C, w->h, w->ctx, CD, HD);
		matvec(c->L, w->h, w->sl, CD, HD);
		matvec(c->R, w->h, w->sr, CD, HD);
		for(int i = 0; i < CD; i++)
			w->m[i] = w->ctx[i] + w->sl[i] + w->sr[i];
		memcpy(w->ms[t], w->m, sizeof w->m);
		matvec(c->A, w->h, w->u, HD, HD);
		matvec(c->W, w->m, w->wv, HD, CD);
		for(int i = 0; i < HD; i++) w->hn[i] = w->u[i] + w->wv[i];
		matvec(c->J, w->h, w->pred, SD, HD);
		for(int i = 0; i < SD; i++)
		{
			double s = 0.0;
			for(int k = 0; k < 4; k++)
				s += w->hn[4 * i + k];
			w->realz[i] = (real)(s / 4.0);
		}
		for(int i = 0; i < SD; i++)
		{
			double d = (double)w->pred[i] - w->realz[i];
			g += d * d;
		}
		gacc += g / SD;
		memcpy(w->ps[t], w->pred, sizeof w->pred);
		memcpy(w->rs[t], w->realz, sizeof w->realz);
		memcpy(w->h, w->hn, sizeof w->h);
	}
	matvec(c->C, w->h, w->y, CD, HD);
	{
		double l = 0.0;
		for(int i = 0; i < CD; i++)
		{
			double d = (double)w->y[i] - target[i];
			l += d * d;
		}
		if(grade_mean) *grade_mean = gacc / cycles;
		return l / CD;
	}
}

/* One learn transaction: forward with trace, the analytic
 * gradient of the trunk MSE plus the detached JEPA gradient
 * (the gen_grown_learn_full stage order), then SGD at lr 2
 * applied to all five trained spaces at once. */
static double learn(chain *c, ws *w, const real *h0,
		    const real *target, double *loss_post,
		    double *grade_mean)
{
	double pre = forward(c, w, h0, NCYCLES, target, grade_mean);
	real dy[CD], dh[HD], dm[CD], dhl[HD], dhc[HD];
	real du[NCYCLES][HD], dms[NCYCLES][CD];
	real dpred[SD];
	memset(c->gL, 0, (size_t)BLK[0] * sizeof(real));
	memset(c->gR, 0, (size_t)BLK[1] * sizeof(real));
	memset(c->gJ, 0, (size_t)BLK[2] * sizeof(real));
	memset(c->gC, 0, (size_t)BLK[3] / 2 * sizeof(real));
	memset(c->gW, 0, (size_t)BLK[3] / 2 * sizeof(real));
	memset(c->gA, 0, (size_t)BLK[4] * sizeof(real));
	for(int i = 0; i < CD; i++)
		dy[i] = (real)((2.0 / CD) * (w->y[i] - target[i]));
	matvec_t(c->C, dy, dh, CD, HD);
	for(int t = NCYCLES - 1; t >= 0; t--)
	{
		memcpy(du[t], dh, sizeof dh);
		matvec_t(c->W, dh, dm, HD, CD);
		matvec_t(c->A, dh, dhl, HD, HD);
		matvec_t(c->C, dm, dhc, CD, HD);
		for(int i = 0; i < HD; i++) dh[i] = dhl[i] + dhc[i];
		matvec_t(c->L, dm, dhl, CD, HD);
		for(int i = 0; i < HD; i++) dh[i] += dhl[i];
		matvec_t(c->R, dm, dhl, CD, HD);
		for(int i = 0; i < HD; i++) dh[i] += dhl[i];
		memcpy(dms[t], dm, sizeof dm);
	}
	for(int t = 0; t < NCYCLES; t++)
	{
		for(int i = 0; i < SD; i++)
			dpred[i] = (real)((2.0 / SD) *
					   (w->ps[t][i] - w->rs[t][i]));
		outer_add(c->gJ, dpred, w->hs[t], SD, HD);
	}
	outer_add(c->gC, dy, w->h, CD, HD);
	for(int t = 0; t < NCYCLES; t++)
	{
		outer_add(c->gC, dms[t], w->hs[t], CD, HD);
		outer_add(c->gW, du[t], w->ms[t], HD, CD);
		outer_add(c->gL, dms[t], w->hs[t], CD, HD);
		outer_add(c->gR, dms[t], w->hs[t], CD, HD);
		outer_add(c->gA, du[t], w->hs[t], HD, HD);
	}
	{
		real *ws_[6] = {c->L, c->R, c->J, c->C, c->W, c->A};
		real *gs_[6] = {c->gL, c->gR, c->gJ, c->gC, c->gW, c->gA};
		uint32_t ns[6] = {BLK[0], BLK[1], BLK[2], BLK[3] / 2,
				  BLK[3] / 2, BLK[4]};
		for(int b = 0; b < 6; b++)
			for(uint32_t i = 0; i < ns[b]; i++)
				ws_[b][i] -= (real)(2.0 * gs_[b][i]);
	}
	*loss_post = forward(c, w, h0, NCYCLES, target, NULL);
	return pre;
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

static int load_chain(chain *c, gen_gstate *gs)
{
	/* canonical blocks: L, R, J, C+W (from JSPACE), A */
	float *dec = NULL;
	real **dst = &c->L;
	int spaces[5] = {GEN_SPACE_LEFT, GEN_SPACE_RIGHT,
			 GEN_SPACE_JEPA, GEN_SPACE_JSPACE,
			 GEN_SPACE_LATENT};
	real *blocks[6];
	blocks[0] = c->L; blocks[1] = c->R; blocks[2] = c->J;
	blocks[3] = c->C; blocks[4] = c->W; blocks[5] = c->A;
	(void)dst;
	for(int b = 0; b < 5; b++)
	{
		uint32_t n = gen_space_lookup(spaces[b])->grown_count;
		dec = (float *)malloc((size_t)n * sizeof(float));
		if(!dec) return -1;
		gen_gstate_decode_space(gs, spaces[b], dec);
		if(b < 3)
		{
			for(uint32_t i = 0; i < n; i++)
				blocks[b][i] = (real)dec[i];
		}
		else if(b == 3)
		{
			for(uint32_t i = 0; i < 524288u; i++)
				c->C[i] = (real)dec[i];
			for(uint32_t i = 0; i < 524288u; i++)
				c->W[i] = (real)dec[524288u + i];
		}
		else
		{
			for(uint32_t i = 0; i < n; i++)
				c->A[i] = (real)dec[i];
		}
		free(dec);
		dec = NULL;
	}
	return 0;
}

static int mode_run(int argc, char **argv)
{
	const char *arm = NULL, *out = NULL, *pdir = NULL;
	const char *src_rev = "unknown", *lib_rev = "unknown";
	int rep = 0, seq = 0;
	uint64_t s_init, s_task, s_bank;
	gen_gstate *gs = NULL;
	chain c;
	ws *w = NULL;
	gen_rng trng;
	float *vec = NULL;
	real *h0 = NULL, *target = NULL;
	double loss_init = 0.0, loss_final = 0.0;
	uint64_t moved_space[GEN_SPACE_COUNT] = {0};
	char path[1024], line[512], run_id[32], dig[65];
	time_t t0;
	double wall;
	FILE *rec = NULL;
	int rc = 1;

	memset(&c, 0, sizeof c);
	for(int i = 2; i + 1 < argc; i += 2)
	{
		if(!strcmp(argv[i], "--arm")) arm = argv[i + 1];
		else if(!strcmp(argv[i], "--rep")) rep = atoi(argv[i + 1]);
		else if(!strcmp(argv[i], "--seq")) seq = atoi(argv[i + 1]);
		else if(!strcmp(argv[i], "--out")) out = argv[i + 1];
		else if(!strcmp(argv[i], "--progress")) pdir = argv[i + 1];
		else if(!strcmp(argv[i], "--src-rev")) src_rev = argv[i + 1];
		else if(!strcmp(argv[i], "--lib-rev")) lib_rev = argv[i + 1];
	}
	if(!arm || strcmp(arm, ARM_NAME) || !out || !pdir ||
	    rep < 1 || rep > 8)
		return 2;
	s_init = 20270101ull + (uint64_t)(rep - 1) * 7919ull;
	s_task = s_init + 104729ull;
	s_bank = s_init + 208843ull;
	snprintf(run_id, sizeof run_id, "I1-%s-r%d", arm, rep);
	t0 = time(NULL);
	{
		char hp[1024];
		FILE *hf;
		snprintf(hp, sizeof hp, "%s/console-header.txt", pdir);
		hf = fopen(hp, "w");
		if(hf)
		{
			fprintf(hf, "RUN %s\nItem 1\nArm %s\nReplicate "
				"%d\nSeed %llu\nSeat workstation\n",
				run_id, arm, rep,
				(unsigned long long)s_init);
			fclose(hf);
		}
	}
	snprintf(line, sizeof line, "PHASE INIT seed %llu",
		 (unsigned long long)s_init);
	progress_line(pdir, line);

	c.L = (real *)malloc((size_t)BLK[0] * sizeof(real));
	c.R = (real *)malloc((size_t)BLK[1] * sizeof(real));
	c.J = (real *)malloc((size_t)BLK[2] * sizeof(real));
	c.C = (real *)malloc((size_t)BLK[3] / 2 * sizeof(real));
	c.W = (real *)malloc((size_t)BLK[3] / 2 * sizeof(real));
	c.A = (real *)malloc((size_t)BLK[4] * sizeof(real));
	c.gL = (real *)malloc((size_t)BLK[0] * sizeof(real));
	c.gR = (real *)malloc((size_t)BLK[1] * sizeof(real));
	c.gJ = (real *)malloc((size_t)BLK[2] * sizeof(real));
	c.gC = (real *)malloc((size_t)BLK[3] / 2 * sizeof(real));
	c.gW = (real *)malloc((size_t)BLK[3] / 2 * sizeof(real));
	c.gA = (real *)malloc((size_t)BLK[4] * sizeof(real));
	c.init = (real *)malloc((size_t)7340032u * sizeof(real));
	w = (ws *)malloc(sizeof(ws));
	vec = (float *)malloc((size_t)2048 * sizeof(float));
	h0 = (real *)malloc((size_t)2048 * sizeof(real));
	target = (real *)calloc((size_t)256, sizeof(real));
	if(!c.L || !c.R || !c.J || !c.C || !c.W || !c.A || !c.gL ||
	    !c.gR || !c.gJ || !c.gC || !c.gW || !c.gA || !c.init || !w ||
	    !vec || !h0 || !target)
		goto done;
	gs = gen_gstate_create();
	if(!gs) goto done;
	gen_gstate_init_seeded(gs, s_init, 0.05f);
	if(load_chain(&c, gs) != 0) goto done;
	{
		real *blocks[6] = {c.L, c.R, c.J, c.C, c.W, c.A};
		uint32_t ns[6] = {BLK[0], BLK[1], BLK[2], BLK[3] / 2,
				  BLK[3] / 2, BLK[4]};
		size_t off = 0;
		for(int b = 0; b < 6; b++)
		{
			memcpy(c.init + off, blocks[b],
			       (size_t)ns[b] * sizeof(real));
			off += ns[b];
		}
	}
	/* validation at init */
	{
		gen_rng brng;
		double acc = 0.0;
		gen_rng_seed(&brng, s_bank);
		for(int b = 0; b < NBANK; b++)
		{
			for(int i = 0; i < 2048; i++)
				h0[i] = (real)gen_rng_xavier(&brng, 0.05f);
			acc += forward(&c, w, h0, NCYCLES, target, NULL);
		}
		loss_init = acc / NBANK;
	}
	printf("init_loss %.9g\n", loss_init);
	snprintf(path, sizeof path, "%s/run-record.json", out);
	rec = fopen(path, "w");
	if(!rec) goto done;
	fprintf(rec, "{\n \"run_id\": \"%s\",\n \"transactions\": [\n",
		run_id);
	gen_rng_seed(&trng, s_task);
	for(int t = 1; t <= NTRANS; t++)
	{
		double post, gm_, pre;
		for(int i = 0; i < 2048; i++)
			h0[i] = (real)gen_rng_xavier(&trng, 0.05f);
		pre = learn(&c, w, h0, target, &post, &gm_);
		fprintf(rec, "  {\"t\": %d, \"loss_pre\": %.9g, "
			"\"loss_post\": %.9g, \"jepa_grade_mean\": "
			"%.9g}%s\n",
			t, pre, post, gm_, t < NTRANS ? "," : "");
		snprintf(line, sizeof line, "PHASE TRANSACTION %d/%d",
			 t, NTRANS);
		progress_line(pdir, line);
	}
	fprintf(rec, " ]\n}\n");
	fclose(rec);
	rec = NULL;
	{
		gen_rng brng;
		double acc = 0.0;
		gen_rng_seed(&brng, s_bank);
		for(int b = 0; b < NBANK; b++)
		{
			for(int i = 0; i < 2048; i++)
				h0[i] = (real)gen_rng_xavier(&brng, 0.05f);
			acc += forward(&c, w, h0, NCYCLES, target, NULL);
		}
		loss_final = acc / NBANK;
	}
	printf("final_loss %.9g\n", loss_final);
	{
		real *blocks[6] = {c.L, c.R, c.J, c.C, c.W, c.A};
		uint32_t ns[6] = {BLK[0], BLK[1], BLK[2], BLK[3] / 2,
				  BLK[3] / 2, BLK[4]};
		int bidx[6] = {0, 1, 2, 3, 3, 4};
		size_t off = 0;
		FILE *bf;
		mj_sha256_ctx sc;
		uint8_t dbuf[MJ_SHA256_LEN];
		static const char hexd[] = "0123456789abcdef";
		for(int b = 0; b < 6; b++)
		{
			for(uint32_t i = 0; i < ns[b]; i++)
				if(blocks[b][i] != c.init[off + i])
					moved_space[bidx[b]]++;
			off += ns[b];
		}
		snprintf(path, sizeof path, "%s/weights.bin", out);
		bf = fopen(path, "wb");
		if(!bf) goto done;
		mj_sha256_init(&sc);
		off = 0;
		for(int b = 0; b < 6; b++)
		{
			fwrite(blocks[b], sizeof(real), ns[b], bf);
			mj_sha256_update(&sc, blocks[b],
					 (size_t)ns[b] * sizeof(real));
			off += ns[b];
		}
		fclose(bf);
		mj_sha256_final(&sc, dbuf);
		for(int i = 0; i < (int)MJ_SHA256_LEN; i++)
		{
			dig[2 * i] = hexd[dbuf[i] >> 4];
			dig[2 * i + 1] = hexd[dbuf[i] & 15];
		}
		dig[64] = '\0';
	}
	snprintf(line, sizeof line, "DIGEST final %s", dig);
	progress_line(pdir, line);
	wall = difftime(time(NULL), t0);
	{
		uint64_t total_moved = 0;
		FILE *mf;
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
		fprintf(mf, " \"backend_effective\": \"NATIVE_%s\",\n",
			PREC_NAME);
		fprintf(mf, " \"status\": \"sealed\",\n");
		fprintf(mf, " \"initial_validation_loss\": %.9g,\n",
			loss_init);
		fprintf(mf, " \"final_validation_loss\": %.9g,\n",
			loss_final);
		fprintf(mf, " \"moved_per_space\": {");
		for(int s = 0; s < GEN_SPACE_COUNT; s++)
			fprintf(mf, "%s\"%s\": %llu", s ? ", " : "",
				SPACE_NAMES[s],
				(unsigned long long)moved_space[s]);
		fprintf(mf, "},\n");
		fprintf(mf, " \"total_moved\": %llu,\n",
			(unsigned long long)total_moved);
		fprintf(mf, " \"moved_definition\": \"count of weights "
			"whose stored value changed across the run "
			"(native precision analogue)\",\n");
		fprintf(mf, " \"residual_max_abs\": null,\n");
		fprintf(mf, " \"saturation_at_cap_init\": null,\n");
		fprintf(mf, " \"saturation_at_cap_end\": null,\n");
		fprintf(mf, " \"zero_scale_groups_init\": null,\n");
		fprintf(mf, " \"zero_scale_groups_end\": null,\n");
		fprintf(mf, " \"resident_bytes\": %llu,\n",
			(unsigned long long)(7340032ull *
					     sizeof(real) * 3ull));
		fprintf(mf, " \"wall_seconds\": %.1f,\n", wall);
		fprintf(mf, " \"final_digest\": \"%s\",\n", dig);
		fprintf(mf, " \"transactions\": %d,\n", NTRANS);
		fprintf(mf, " \"cycles_per_transaction\": %d,\n",
			NCYCLES);
		fprintf(mf, " \"draw_attestation\": null\n");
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
	free(c.L); free(c.R); free(c.J); free(c.C); free(c.W);
	free(c.A); free(c.gL); free(c.gR); free(c.gJ); free(c.gC);
	free(c.gW); free(c.gA); free(c.init); free(w); free(vec);
	free(h0); free(target);
	if(gs) gen_gstate_free(gs);
	return rc;
}

static int mode_verify(const char *manifest, const char *dir)
{
	FILE *f = fopen(manifest, "r");
	char buf[65536], want[65] = "", path[1024];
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
	snprintf(path, sizeof path, "%s/weights.bin", dir);
	f = fopen(path, "rb");
	if(!f)
	{
		printf("VERIFY FAIL: weights.bin missing\n");
		return 1;
	}
	{
		mj_sha256_ctx sc;
		uint8_t dbuf[MJ_SHA256_LEN];
		uint8_t chunk[65536];
		char got[65];
		static const char hexd[] = "0123456789abcdef";
		size_t n;
		mj_sha256_init(&sc);
		while((n = fread(chunk, 1, sizeof chunk, f)) > 0)
			mj_sha256_update(&sc, chunk, n);
		fclose(f);
		mj_sha256_final(&sc, dbuf);
		for(int i = 0; i < (int)MJ_SHA256_LEN; i++)
		{
			got[2 * i] = hexd[dbuf[i] >> 4];
			got[2 * i + 1] = hexd[dbuf[i] & 15];
		}
		got[64] = '\0';
		if(strcmp(want, got))
		{
			printf("VERIFY FAIL: digest %s != manifest %s\n",
			       got, want);
			return 1;
		}
		printf("VERIFY PASS: %s\n", got);
		return 0;
	}
}

int main(int argc, char **argv)
{
	if(argc >= 2 && !strcmp(argv[1], "run"))
		return mode_run(argc, argv);
	if(argc >= 6 && !strcmp(argv[1], "verify"))
		return mode_verify(argv[3], argv[5]);
	fprintf(stderr, "usage: item1_ctrl run|verify ...\n");
	return 2;
}
