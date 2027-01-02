/* grown_doom_seat.c - the grown Carl's first game: Doom E1M1 on
 * the genuine DOOM.WAD, played by the grown compute model
 * (src/gen_grown.c, hemisphere-inclusive) through the tree's own
 * hs-doom environment (src/doom_env.c). Built 2027-01-01 on JD's
 * word ("Seat Carl in his first game"), with the WAD retrieved
 * from JD's workstation by JD's ruling (the genuine article, not
 * a substitute: different pixels mean different training).
 *
 * THE SEATING (released decisions, recorded for JD's review;
 * the grown spaces themselves are used exactly as built):
 * - Observations enter through the model's only input path, the
 *   latent state h. The frame is reduced by the tree's own
 *   tokenizer (gd_tokens_from_frame, the miniature's observation
 *   path) to 32 brightness tokens; each token is embedded as a
 *   constant 64-coordinate block of h, centered and scaled to
 *   the grown proofs' own input bound (0.05): the token value
 *   ((tok - 63.5) / 63.5) * 0.05 is formed as a float at the
 *   boundary and converted by the library's bit-exact binary
 *   float converter at <1,6>, the same boundary discipline
 *   gen_grown documents for its own inputs. Every arithmetic
 *   operation after the boundary is the library's.
 * - Actions leave through the model's only output path, the
 *   read y = theta_C . h_final: the action is the argmax over
 *   the first GD_NACTIONS coordinates of y, compared with the
 *   library's own total order (udec_cmp). The grown model has
 *   no dedicated action head; this is the minimal decode, and
 *   it is named here as a seating convention, not hidden.
 * - The decision cadence, the per-decision reward, and the
 *   episode-end conditions are the tree's own, taken verbatim
 *   from the miniature's harness (src/main.c): 4 tics per
 *   action; reward 0.02 per decision, +1.0 per kill, -0.02 per
 *   health point lost, +0.03 / -0.01 for moving more than 8
 *   map units or not, -2.0 on death, +5.0 at the intermission;
 *   episodes end on death, level finish, the 2100-tic cap, or
 *   leaving the level. Nothing about the reward is invented
 *   here; the score reported is the environment's own state
 *   (kills, health, tics survived), read from gd_doom_state.
 * - JEPA grading is live: every decision runs the grown
 *   forward, whose per-transition grades and record digest are
 *   written into the session record as they happen.
 * - Play does not learn. Learning happens afterwards, from
 *   the record alone: a fresh identically seeded substrate
 *   replays the first SEAT_REPLAY_LEARNS recorded decisions,
 *   first verifying that each replayed forward reproduces the
 *   recorded y digest and JEPA record digest exactly, then
 *   running one ordinary grown learn transaction per decision
 *   whose target is the recorded y with the taken action's
 *   coordinate moved by (recorded reward x 0.05), formed with
 *   library arithmetic (udec_parse / udec_mul / udec_add).
 *   The transactions are the model's own (Update Contract V2,
 *   residuals conserved, library path), in the house learn
 *   configuration (cycles 2, lr "2", RNE, draw seed 777).
 *
 * SESSION SHAPE (stated up front, fixed in this file): skill 1
 * (the trainer's default), E1M1, at most 3 episodes, at most
 * 240 recorded decisions in total, 4 tics per decision, 2100
 * tics per episode cap. The record carries no wall-clock: its
 * chained bytes cover only deterministic content, so a second
 * identical run must land on the identical record, byte for
 * byte, and the trained grid on the identical digest.
 *
 * THE RECORD (GJS1): a text file in the genesis journal's own
 * discipline (vendor/genesis/gen_journal.c): one record per
 * line, "GJS1|seq|prev|fields...|hash", where hash is the
 * SHA-256 (mjolnir mj_hash, the tree's digest primitive) of
 * every byte before the final "|hash" and prev is the previous
 * line's hash (64 zeros on line 1). Appends are written only
 * through the chain writer below; the verify mode re-checks a
 * record file's whole chain.
 *
 * Usage:
 *   grown_doom_seat --wad PATH --record PATH --trained PATH
 *   grown_doom_seat verify RECORD_PATH
 */
#include "genesis_doom.h"
#include "gen_grown.h"
#include "gen_gstate.h"
#include "gen_spaces.h"
#include "mjolnir/mj_hash.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define UDEC_STATIC 1
#include "udec.h"
#include "udec_conv.h"

extern int gd_doom_player_xy(int *x, int *y);

/* Session constants: the bounded seating, stated up front. */
#define SEAT_SKILL 1
#define SEAT_TPA 4
#define SEAT_CYCLES 2
#define SEAT_MAX_EPISODES 3
#define SEAT_MAX_DECISIONS 240
#define SEAT_MAX_TICS_PER_EP 2100
#define SEAT_REPLAY_LEARNS 8
#define SEAT_SUBSTRATE_SEED 20270101u
#define SEAT_SUBSTRATE_BOUND 0.05f
#define SEAT_EMBED_BOUND 0.05f
#define SEAT_LEARN_LR "2"
#define SEAT_LEARN_SEED 777u
#define SEAT_LINE_MAX 8192
#define SEAT_READ_MAX 16384
#define SEAT_ZERO_HASH \
	"0000000000000000000000000000000000000000000000000000000000000000"

/* One recorded decision: everything the replay needs and the
 * report quotes, kept in declaration-scope storage. */
typedef struct seat_decision {
	int episode;
	int32_t tok[GD_TOKENS];
	int action;
	float reward;
	int health;
	int kills;
	int dead;
	float grade[GEN_GROWN_CYCLES_MAX];
	char hin_digest[65];
	char y_digest[65];
	char jepa_digest[65];
} seat_decision;

/* The session log: fixed capacity, one allocation at main's
 * declaration scope, no growth anywhere (Rule 2, Rule 3). */
typedef struct seat_log {
	seat_decision dec[SEAT_MAX_DECISIONS];
	uint8_t y_stash[SEAT_REPLAY_LEARNS][GEN_GROWN_CONTEXT_DIM * 8];
	int n_dec;
	int episodes_done;
	long total_tics;
	int kills_sum;
	float total_reward;
} seat_log;

/* The GJS1 chain writer. */
typedef struct seat_record {
	FILE *f;
	uint64_t seq;
	char prev[65];
	int broken;
} seat_record;

/* The previous-decision bookkeeping of the reward convention. */
typedef struct seat_prev {
	int health;
	int kills;
	int x;
	int y;
	int have;
} seat_prev;

/* Stream a file's SHA-256 (the WAD identity for the record
 * head). The buffer is the caller's declaration-scope storage.
 * Returns 0 on success. */
static int seat_file_sha256(const char *path, uint8_t *buf, size_t bufsz,
			    char out[65])
{
	FILE *f = NULL;
	mj_sha256_ctx c;
	uint8_t dig[MJ_SHA256_LEN];
	size_t n = 0;
	int i = 0;
	GEN_ASSERT(path != NULL && buf != NULL && out != NULL);
	GEN_ASSERT(bufsz > 0);
	f = fopen(path, "rb");
	if(!f) return -1;
	mj_sha256_init(&c);
	while((n = fread(buf, 1, bufsz, f)) > 0)
		mj_sha256_update(&c, buf, n);
	if(ferror(f))
	{
		(void)fclose(f);
		return -1;
	}
	(void)fclose(f);
	mj_sha256_final(&c, dig);
	for(i = 0; i < (int)MJ_SHA256_LEN; i++)
		(void)snprintf(out + 2 * i, 3, "%02x", (unsigned)dig[i]);
	out[64] = '\0';
	return 0;
}

/* Open a session record for writing (truncating). The chain
 * starts at the zero hash, as GJN1 does. */
static int seat_rec_open(seat_record *r, const char *path)
{
	GEN_ASSERT(r != NULL && path != NULL);
	r->f = fopen(path, "wb");
	r->seq = 0;
	r->broken = 0;
	(void)snprintf(r->prev, sizeof r->prev, "%s", SEAT_ZERO_HASH);
	return r->f ? 0 : -1;
}

/* Append one record body (the fields after prev, before hash).
 * Composes the covered bytes, hashes them, writes the line.
 * Returns 0 on success; on any failure the record is marked
 * broken and the caller stops. */
static int seat_rec_line(seat_record *r, const char *body)
{
	char covered[SEAT_LINE_MAX];
	char hex[65];
	int n = 0;
	GEN_ASSERT(r != NULL && body != NULL);
	GEN_ASSERT(r->f != NULL);
	if(r->broken) return -1;
	n = snprintf(covered, sizeof covered, "GJS1|%llu|%s|%s",
		     (unsigned long long)(r->seq + 1), r->prev, body);
	if(n < 0 || (size_t)n >= sizeof covered)
	{
		r->broken = 1;
		return -1;
	}
	mj_sha256_hex(covered, (size_t)n, hex);
	if(fprintf(r->f, "%s|%s\n", covered, hex) < 0)
	{
		r->broken = 1;
		return -1;
	}
	(void)snprintf(r->prev, sizeof r->prev, "%s", hex);
	r->seq++;
	return 0;
}

static void seat_rec_close(seat_record *r)
{
	GEN_ASSERT(r != NULL);
	if(r->f) (void)fclose(r->f);
	r->f = NULL;
}

/* Check one record line in place: the tag, the sequence
 * number, the prev linkage, and the line's hash recomputed
 * over its covered bytes. On success the line's own hash is
 * copied to hash_out. Returns 0 when the line is intact. */
static int seat_verify_line(char *buf, long expect_seq,
			    const char *prev, char hash_out[65])
{
	size_t len = strlen(buf);
	char *bar = NULL;
	char *seqf = NULL;
	char *prevf = NULL;
	char hex[65];
	const char *pf = NULL;
	size_t want = 0;
	GEN_ASSERT(buf != NULL && prev != NULL && hash_out != NULL);
	if(len == 0 || strncmp(buf, "GJS1|", 5) != 0) return -1;
	bar = strrchr(buf, '|');
	if(!bar || strlen(bar + 1) != 64) return -1;
	*bar = '\0';
	mj_sha256_hex(buf, len - 65, hex);
	if(strcmp(hex, bar + 1)) return -1;
	seqf = buf + 5; /* past "GJS1|" */
	prevf = strchr(seqf, '|');
	if(!prevf) return -1;
	*prevf = '\0';
	if(strtoull(seqf, NULL, 10) != (unsigned long long)expect_seq)
		return -1;
	pf = prevf + 1;
	want = strlen(prev);
	if(strncmp(pf, prev, want) != 0 || pf[want] != '|') return -1;
	(void)snprintf(hash_out, 65, "%s", bar + 1);
	return 0;
}

/* Verify a record file's whole chain, GJN1's way. On success
 * *head receives the final line's hash and *lines the line
 * count. Returns 0 when the chain is intact. */
static int seat_verify_record(const char *path, char head[65],
			      long *lines)
{
	FILE *f = NULL;
	char buf[SEAT_READ_MAX];
	char prev[65];
	char hash[65];
	long count = 0;
	int ok = 1;
	GEN_ASSERT(path != NULL && head != NULL && lines != NULL);
	f = fopen(path, "rb");
	if(!f) return -1;
	(void)snprintf(prev, sizeof prev, "%s", SEAT_ZERO_HASH);
	while(ok && fgets(buf, (int)sizeof buf, f))
	{
		size_t len = strlen(buf);
		if(len > 0 && buf[len - 1] == '\n') buf[len - 1] = '\0';
		if(seat_verify_line(buf, count + 1, prev, hash) != 0)
		{
			ok = 0;
		}
		else
		{
			(void)snprintf(prev, sizeof prev, "%s", hash);
			count++;
		}
	}
	(void)fclose(f);
	if(!ok || count == 0) return -1;
	(void)snprintf(head, 65, "%s", prev);
	*lines = count;
	return 0;
}

/* The observation embedding: the tree's 32 frame tokens into
 * the latent input, one constant 64-coordinate block per
 * token, centered and scaled to the grown input bound, every
 * value converted by the library's bit-exact converter. */
static void seat_embed(const int32_t tok[GD_TOKENS], uint8_t *h)
{
	int k = 0, j = 0;
	GEN_ASSERT(tok != NULL && h != NULL);
	for(k = 0; k < GD_TOKENS; k++)
	{
		uint8_t val[8];
		uint32_t bits = 0;
		float v = ((float)tok[k] - 63.5f) / 63.5f * SEAT_EMBED_BOUND;
		memcpy(&bits, &v, sizeof bits);
		(void)udec_from_binary_float_bits(
			UDEC16, UDEC_FP_FMT_FP32, bits, val);
		for(j = 0; j < 64; j++)
			memcpy(h + ((size_t)k * 64 + (size_t)j) * 8, val, 8);
	}
}

/* The action decode: argmax over the first GD_NACTIONS read
 * coordinates under the library's own total order. Ties keep
 * the lower index, so the decode is deterministic. */
static int seat_pick_action(const uint8_t *y)
{
	int best = 0, a = 0;
	GEN_ASSERT(y != NULL);
	for(a = 1; a < GD_NACTIONS; a++)
	{
		if(udec_cmp(UDEC16, y + (size_t)a * 8,
			    y + (size_t)best * 8) > 0)
			best = a;
	}
	GEN_ASSERT(best >= 0 && best < GD_NACTIONS);
	return best;
}

/* The harness's per-decision reward, verbatim from src/main.c
 * (sim_tic): the tree's own convention, not this seating's
 * invention. Updates the previous-state bookkeeping in the
 * same act, as the harness does. */
static float seat_reward(const gd_doom_state_t *d, seat_prev *p)
{
	float r = 0.02f;
	int x = 0, y = 0;
	GEN_ASSERT(d != NULL && p != NULL);
	(void)gd_doom_player_xy(&x, &y);
	if(p->have)
	{
		r += 1.0f * (float)(d->kills - p->kills);
		r -= 0.02f * (float)(p->health - d->health > 0 ?
				     p->health - d->health : 0);
		{
			double dx = (double)(x - p->x) / 65536.0;
			double dy = (double)(y - p->y) / 65536.0;
			double dist = dx * dx + dy * dy;
			r += dist > 64.0 ? 0.03f : -0.01f;
		}
	}
	if(d->dead) r -= 2.0f;
	if(d->gamestate == 1) r += 5.0f;
	p->health = d->health;
	p->kills = d->kills;
	p->x = x;
	p->y = y;
	p->have = 1;
	return r;
}

/* The seating context: the play model, the record, the log,
 * and the declaration-scope buffers, wired once in main. */
typedef struct seat_ctx {
	gen_grown *gm;
	seat_record *rec;
	seat_log *log;
	uint8_t *h_in;
	uint8_t *h_out;
	uint8_t *y;
	uint8_t *target;
	int pend_action;
} seat_ctx;

/* Write one decision line into the record. The token list is
 * composed into its own bounded buffer first. Returns 0 on
 * success. */
static int seat_write_decision(seat_ctx *c, const seat_decision *pd)
{
	char tokbuf[512];
	char body[SEAT_LINE_MAX];
	size_t off = 0;
	int k = 0, n = 0;
	GEN_ASSERT(c != NULL && pd != NULL);
	tokbuf[0] = '\0';
	for(k = 0; k < GD_TOKENS; k++)
	{
		n = snprintf(tokbuf + off, sizeof tokbuf - off,
			     k ? ",%d" : "%d", (int)pd->tok[k]);
		if(n < 0 || (size_t)n >= sizeof tokbuf - off) return -1;
		off += (size_t)n;
	}
	n = snprintf(body, sizeof body,
		     "dec|ep=%d|i=%d|tok=%s|act=%d|rew=%.9g|hp=%d|"
		     "kills=%d|dead=%d|hin=%s|y=%s|jepa=%s|"
		     "g0=%.9g|g1=%.9g",
		     pd->episode, c->log->n_dec, tokbuf, pd->action,
		     (double)pd->reward, pd->health, pd->kills, pd->dead,
		     pd->hin_digest, pd->y_digest, pd->jepa_digest,
		     (double)pd->grade[0], (double)pd->grade[1]);
	if(n < 0 || (size_t)n >= sizeof body) return -1;
	return seat_rec_line(c->rec, body);
}

/* Take one decision: the current frame through the tree's
 * tokenizer, embedded into the latent input, one grown
 * forward (JEPA grading live inside it), the action decoded
 * from the read. The decision is staged into the log's next
 * slot; it becomes a record only when its window closes.
 * Returns 0 on success. */
static int seat_take_decision(seat_ctx *c, int episode)
{
	int32_t tok[GD_TOKENS];
	seat_decision *pd = NULL;
	gen_grown_forward_result fr;
	GEN_ASSERT(c != NULL);
	GEN_ASSERT(c->log->n_dec < SEAT_MAX_DECISIONS);
	gd_tokens_from_frame(gd_doom_pixels(), gd_doom_palette(), tok);
	seat_embed(tok, c->h_in);
	if(gen_grown_forward_full(c->gm, c->h_in, SEAT_CYCLES,
				  c->h_out, c->y, &fr) != 0)
		return -1;
	pd = &c->log->dec[c->log->n_dec];
	memset(pd, 0, sizeof *pd);
	pd->episode = episode;
	memcpy(pd->tok, tok, sizeof pd->tok);
	pd->action = seat_pick_action(c->y);
	pd->grade[0] = fr.grade[0];
	pd->grade[1] = fr.grade[1];
	mj_sha256_hex(c->h_in, (size_t)GEN_GROWN_LATENT_DIM * 8,
		      pd->hin_digest);
	mj_sha256_hex(c->y, (size_t)GEN_GROWN_CONTEXT_DIM * 8,
		      pd->y_digest);
	(void)snprintf(pd->jepa_digest, sizeof pd->jepa_digest, "%s",
		       fr.record_digest);
	c->pend_action = pd->action;
	return 0;
}

/* Close the staged decision's window: the harness reward from
 * the state at the close, the decision written into the
 * record and counted. Returns 0 on success. */
static int seat_close_decision(seat_ctx *c, const gd_doom_state_t *d,
			       seat_prev *prev, float *ep_reward)
{
	seat_decision *pd = NULL;
	float r = 0.0f;
	GEN_ASSERT(c != NULL && d != NULL && prev != NULL);
	GEN_ASSERT(ep_reward != NULL);
	pd = &c->log->dec[c->log->n_dec];
	r = seat_reward(d, prev);
	pd->reward = r;
	pd->health = d->health;
	pd->kills = d->kills;
	pd->dead = d->dead;
	if(seat_write_decision(c, pd) != 0) return -1;
	c->log->n_dec++;
	*ep_reward += r;
	c->log->total_reward += r;
	return 0;
}

/* Play one episode, mirroring the harness's sim_tic shape:
 * decide at a window's start, tic the window through, close
 * and record at the window's end, then the harness's own
 * episode-end conditions in the harness's own order. A
 * decision still in flight when the tic cap ends the episode
 * is dropped unrecorded, exactly as the harness drops it.
 * Writes the episode-end line. Returns 0 on success. */
static int seat_episode(seat_ctx *c, int episode)
{
	gd_doom_state_t d;
	seat_prev prev;
	char body[1024];
	const char *why = "";
	float ep_reward = 0.0f;
	int surv = 0, since = 0, over = 0, n = 0;
	GEN_ASSERT(c != NULL);
	memset(&d, 0, sizeof d);
	memset(&prev, 0, sizeof prev);
	gd_doom_reset((uint32_t)episode);
	while(!over)
	{
		if(since == 0 && seat_take_decision(c, episode) != 0)
			return -1;
		if(gd_doom_tic(gd_action_pad(c->pend_action)) != 0)
			return -1;
		surv++;
		c->log->total_tics++;
		since++;
		gd_doom_state(&d);
		if(since >= SEAT_TPA || d.dead || d.gamestate != 0)
		{
			if(seat_close_decision(c, &d, &prev,
					       &ep_reward) != 0)
				return -1;
			since = 0;
		}
		if(d.dead && surv > 10) { why = "died"; over = 1; }
		else if(d.gamestate == 1) { why = "finished"; over = 1; }
		else if(surv >= SEAT_MAX_TICS_PER_EP)
		{
			why = "cap";
			over = 1;
		}
		else if(d.gamestate != 0 && surv > 35)
		{
			why = "left";
			over = 1;
		}
		else if(c->log->n_dec >= SEAT_MAX_DECISIONS)
		{
			why = "budget";
			over = 1;
		}
	}
	c->log->kills_sum += d.kills;
	c->log->episodes_done++;
	n = snprintf(body, sizeof body,
		     "epend|ep=%d|why=%s|tics=%d|kills=%d|eprew=%.9g",
		     episode, why, surv, d.kills, (double)ep_reward);
	if(n < 0 || (size_t)n >= sizeof body) return -1;
	if(seat_rec_line(c->rec, body) != 0) return -1;
	printf("episode %d: %s after %d tics, kills %d, "
	       "episode reward %.9g\n",
	       episode, why, surv, d.kills, (double)ep_reward);
	return 0;
}

/* Replay pass 1: re-derive the first n recorded decisions on
 * the fresh replay model and require every recorded digest
 * to reproduce exactly. The verified reads are stashed for
 * the learn pass, so the targets derive from the recorded
 * experience itself. Returns 0 when the record replays
 * exactly. */
static int seat_replay_verify(seat_ctx *c, gen_grown *gm2, int n)
{
	gen_grown_forward_result fr;
	char dig[65];
	int i = 0;
	GEN_ASSERT(c != NULL && gm2 != NULL);
	GEN_ASSERT(n >= 0 && n <= SEAT_REPLAY_LEARNS);
	for(i = 0; i < n; i++)
	{
		const seat_decision *pd = &c->log->dec[i];
		seat_embed(pd->tok, c->h_in);
		mj_sha256_hex(c->h_in, (size_t)GEN_GROWN_LATENT_DIM * 8,
			      dig);
		if(strcmp(dig, pd->hin_digest))
		{
			printf("replay: decision %d input digest "
			       "mismatch\n", i);
			return -1;
		}
		if(gen_grown_forward_full(gm2, c->h_in, SEAT_CYCLES,
					  c->h_out, c->y, &fr) != 0)
			return -1;
		mj_sha256_hex(c->y, (size_t)GEN_GROWN_CONTEXT_DIM * 8,
			      dig);
		if(strcmp(dig, pd->y_digest) ||
		   strcmp(fr.record_digest, pd->jepa_digest))
		{
			printf("replay: decision %d read/JEPA digest "
			       "mismatch\n", i);
			return -1;
		}
		memcpy(c->log->y_stash[i], c->y,
		       (size_t)GEN_GROWN_CONTEXT_DIM * 8);
	}
	printf("replay: %d recorded decisions reproduced exactly "
	       "(inputs, reads, JEPA records)\n", n);
	return 0;
}

/* Replay pass 2: one ordinary grown learn transaction per
 * replayed decision, in record order. The target is the
 * recorded read with the taken action's coordinate moved by
 * (recorded reward x 0.05), formed in library arithmetic.
 * Writes one learn line per transaction. Returns 0 on
 * success. */
static int seat_replay_learn(seat_ctx *c, gen_grown *gm2,
			     gen_gstate *gs2, int n)
{
	uint8_t scale[8];
	int i = 0;
	GEN_ASSERT(c != NULL && gm2 != NULL && gs2 != NULL);
	GEN_ASSERT(n >= 0 && n <= SEAT_REPLAY_LEARNS);
	if(udec_parse(UDEC16, "0.05", scale) != UDEC_OK) return -1;
	for(i = 0; i < n; i++)
	{
		const seat_decision *pd = &c->log->dec[i];
		gen_grown_learn_result lr;
		uint8_t rv[8], delta[8];
		uint32_t bits = 0;
		char body[1024], grid[65];
		int m = 0;
		seat_embed(pd->tok, c->h_in);
		memcpy(c->target, c->log->y_stash[i],
		       (size_t)GEN_GROWN_CONTEXT_DIM * 8);
		memcpy(&bits, &pd->reward, sizeof bits);
		if(udec_from_binary_float_bits(UDEC16, UDEC_FP_FMT_FP32,
					       bits, rv) != UDEC_OK)
			return -1;
		if(udec_mul(UDEC16, rv, scale, delta) != UDEC_OK)
			return -1;
		if(udec_add(UDEC16,
			    c->target + (size_t)pd->action * 8, delta,
			    c->target + (size_t)pd->action * 8) != UDEC_OK)
			return -1;
		if(gen_grown_learn_full(gm2, c->h_in, c->target,
					SEAT_CYCLES, SEAT_LEARN_LR,
					GEN_U16_RNE, SEAT_LEARN_SEED,
					&lr) != 0)
			return -1;
		gen_gstate_digest(gs2, grid);
		m = snprintf(body, sizeof body,
			     "learn|i=%d|loss_pre=%.9g|loss_post=%.9g|"
			     "jepa=%.9g|moved=%llu|clamp=%llu|sat=%llu|"
			     "grid=%s",
			     i, (double)lr.loss_pre,
			     (double)lr.loss_post,
			     (double)lr.jepa_grade_mean,
			     (unsigned long long)lr.proposed_moved,
			     (unsigned long long)lr.clamp_events,
			     (unsigned long long)lr.sat_candidate, grid);
		if(m < 0 || (size_t)m >= sizeof body) return -1;
		if(seat_rec_line(c->rec, body) != 0) return -1;
		printf("learn %d: loss %.9g -> %.9g, moved %llu, "
		       "grid %s\n",
		       i, (double)lr.loss_pre, (double)lr.loss_post,
		       (unsigned long long)lr.proposed_moved, grid);
	}
	return 0;
}

/* The size of a file in bytes, or -1 when it cannot be read. */
static long seat_file_size(const char *path)
{
	FILE *f = NULL;
	long n = -1;
	GEN_ASSERT(path != NULL);
	f = fopen(path, "rb");
	if(!f) return -1;
	if(fseek(f, 0, SEEK_END) == 0) n = ftell(f);
	(void)fclose(f);
	return n;
}

/* Run the whole seating: play on the pristine grown model,
 * then learn from the record on a fresh identical substrate.
 * Prints the session's figures as they land. Returns 0 on
 * success, 1 on any failure (with the reason printed). The
 * stages run in sequence under one ok flag (Rule 8: no goto);
 * cleanup at the end is guarded by what was actually opened. */
static int seat_run(const char *wad, const char *record_path,
		    const char *trained_path)
{
	seat_ctx ctx;
	seat_record rec;
	seat_log *log = NULL;
	gen_gstate *gs = NULL, *gs2 = NULL;
	gen_grown *gm = NULL, *gm2 = NULL;
	uint8_t *buf = NULL;
	char wad_sha[65], substrate[65], grid[65];
	char trained_digest[65], head[65], body[SEAT_LINE_MAX];
	long wad_bytes = -1, lines = 0;
	int ep = 0, n_learn = 0, ok = 1, m = 0;
	int doom_open = 0, rec_open = 0;
	memset(&ctx, 0, sizeof ctx);
	memset(&rec, 0, sizeof rec);
	log = (seat_log *)calloc(1, sizeof *log);
	ctx.h_in = (uint8_t *)calloc((size_t)GEN_GROWN_LATENT_DIM, 8);
	ctx.h_out = (uint8_t *)calloc((size_t)GEN_GROWN_LATENT_DIM, 8);
	ctx.y = (uint8_t *)calloc((size_t)GEN_GROWN_CONTEXT_DIM, 8);
	ctx.target = (uint8_t *)calloc((size_t)GEN_GROWN_CONTEXT_DIM, 8);
	buf = (uint8_t *)malloc(65536);
	if(!log || !ctx.h_in || !ctx.h_out || !ctx.y || !ctx.target ||
	   !buf)
	{
		printf("seat: allocation failed\n");
		ok = 0;
	}
	ctx.log = log;
	ctx.rec = &rec;
	if(ok && (seat_file_sha256(wad, buf, 65536, wad_sha) != 0 ||
		  (wad_bytes = seat_file_size(wad)) < 0))
	{
		printf("seat: cannot read the WAD at %s\n", wad);
		ok = 0;
	}
	if(ok)
	{
		gs = gen_gstate_create();
		if(!gs) ok = 0;
	}
	if(ok)
	{
		gen_gstate_init_seeded(gs, SEAT_SUBSTRATE_SEED,
				       SEAT_SUBSTRATE_BOUND);
		gen_gstate_digest(gs, substrate);
		gm = gen_grown_create(gs);
		if(!gm || gen_grown_extend_hemispheres(gm) != 0)
		{
			printf("seat: grown model build failed\n");
			ok = 0;
		}
	}
	ctx.gm = gm;
	if(ok && gd_doom_open(wad, SEAT_SKILL) != 0)
	{
		printf("seat: the Doom environment refused the WAD\n");
		ok = 0;
	}
	if(ok) doom_open = 1;
	if(ok && seat_rec_open(&rec, record_path) != 0)
	{
		printf("seat: cannot open the record for writing\n");
		ok = 0;
	}
	if(ok) rec_open = 1;
	if(ok)
	{
		m = snprintf(body, sizeof body,
			     "head|wad_sha256=%s|wad_bytes=%ld|skill=%d|"
			     "tpa=%d|cycles=%d|budget=%d|episodes=%d|"
			     "tics_per_ep=%d|substrate_seed=%u|"
			     "substrate_digest=%s|replay_learns=%d|"
			     "embed=GJS1EMBED1|lr=%s|learn_seed=%u",
			     wad_sha, wad_bytes, SEAT_SKILL, SEAT_TPA,
			     SEAT_CYCLES, SEAT_MAX_DECISIONS,
			     SEAT_MAX_EPISODES, SEAT_MAX_TICS_PER_EP,
			     SEAT_SUBSTRATE_SEED, substrate,
			     SEAT_REPLAY_LEARNS, SEAT_LEARN_LR,
			     SEAT_LEARN_SEED);
		if(m < 0 || (size_t)m >= sizeof body ||
		   seat_rec_line(&rec, body) != 0)
			ok = 0;
	}
	for(ep = 1; ok && ep <= SEAT_MAX_EPISODES &&
		   log->n_dec < SEAT_MAX_DECISIONS; ep++)
	{
		if(seat_episode(&ctx, ep) != 0)
		{
			printf("seat: episode %d failed\n", ep);
			ok = 0;
		}
	}
	if(doom_open) gd_doom_close();
	if(ok)
	{
		/* Play must not have learned: the grid after play
		 * is the substrate grid, byte for byte. */
		gen_gstate_digest(gs, grid);
		if(strcmp(grid, substrate))
		{
			printf("seat: play moved the weights (it "
			       "must not)\n");
			ok = 0;
		}
	}
	if(ok)
	{
		m = snprintf(body, sizeof body,
			     "playend|grid=%s|decisions=%d|tics=%ld|"
			     "kills=%d|total_reward=%.9g",
			     grid, log->n_dec, log->total_tics,
			     log->kills_sum,
			     (double)log->total_reward);
		if(m < 0 || (size_t)m >= sizeof body ||
		   seat_rec_line(&rec, body) != 0)
			ok = 0;
	}
	if(ok)
	{
		gs2 = gen_gstate_create();
		if(!gs2) ok = 0;
	}
	if(ok)
	{
		gen_gstate_init_seeded(gs2, SEAT_SUBSTRATE_SEED,
				       SEAT_SUBSTRATE_BOUND);
		gen_gstate_digest(gs2, grid);
		if(strcmp(grid, substrate))
		{
			printf("seat: replay substrate differs from "
			       "the play substrate\n");
			ok = 0;
		}
	}
	if(ok)
	{
		gm2 = gen_grown_create(gs2);
		if(!gm2 || gen_grown_extend_hemispheres(gm2) != 0)
		{
			printf("seat: replay model build failed\n");
			ok = 0;
		}
	}
	if(ok)
	{
		n_learn = log->n_dec < SEAT_REPLAY_LEARNS ?
			log->n_dec : SEAT_REPLAY_LEARNS;
		if(seat_replay_verify(&ctx, gm2, n_learn) != 0 ||
		   seat_replay_learn(&ctx, gm2, gs2, n_learn) != 0)
			ok = 0;
	}
	if(ok && gen_gstate_save(gs2, trained_path) != 0)
	{
		printf("seat: trained grid save failed\n");
		ok = 0;
	}
	if(ok)
	{
		gen_gstate_digest(gs2, trained_digest);
		m = snprintf(body, sizeof body,
			     "seal|decisions=%d|tics=%ld|kills=%d|"
			     "episodes=%d|total_reward=%.9g|trained=%s",
			     log->n_dec, log->total_tics,
			     log->kills_sum, log->episodes_done,
			     (double)log->total_reward, trained_digest);
		if(m < 0 || (size_t)m >= sizeof body ||
		   seat_rec_line(&rec, body) != 0)
			ok = 0;
	}
	if(rec_open) seat_rec_close(&rec);
	if(ok && seat_verify_record(record_path, head, &lines) != 0)
	{
		printf("seat: the record chain does not verify\n");
		ok = 0;
	}
	if(ok)
	{
		printf("record: %ld lines, chain head %s\n", lines,
		       head);
		printf("trained grid (from his own play): %s\n",
		       trained_digest);
		printf("SESSION: %d decisions, %ld tics, %d episodes, "
		       "%d kills, total reward %.9g\n",
		       log->n_dec, log->total_tics,
		       log->episodes_done, log->kills_sum,
		       (double)log->total_reward);
	}
	if(gm2) gen_grown_free(gm2);
	if(gm) gen_grown_free(gm);
	if(gs2) gen_gstate_free(gs2);
	if(gs) gen_gstate_free(gs);
	free(buf);
	free(ctx.target);
	free(ctx.y);
	free(ctx.h_out);
	free(ctx.h_in);
	free(log);
	return ok ? 0 : 1;
}

int main(int argc, char **argv)
{
	const char *wad = NULL, *record = NULL, *trained = NULL;
	char head[65];
	long lines = 0;
	int i = 0;
	if(argc >= 2 && !strcmp(argv[1], "verify"))
	{
		if(argc != 3)
		{
			printf("usage: grown_doom_seat verify RECORD\n");
			return 2;
		}
		if(seat_verify_record(argv[2], head, &lines) != 0)
		{
			printf("RECORD CHAIN: FAIL\n");
			return 1;
		}
		printf("RECORD CHAIN: PASS, %ld lines, head %s\n",
		       lines, head);
		return 0;
	}
	for(i = 1; i + 1 < argc; i += 2)
	{
		if(!strcmp(argv[i], "--wad")) wad = argv[i + 1];
		else if(!strcmp(argv[i], "--record"))
			record = argv[i + 1];
		else if(!strcmp(argv[i], "--trained"))
			trained = argv[i + 1];
		else
		{
			printf("unknown argument: %s\n", argv[i]);
			return 2;
		}
	}
	if(!wad || !record || !trained)
	{
		printf("usage: grown_doom_seat --wad PATH --record "
		       "PATH --trained PATH\n");
		return 2;
	}
	return seat_run(wad, record, trained);
}
