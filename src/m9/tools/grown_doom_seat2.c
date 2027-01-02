/* grown_doom_seat2.c - the grown Carl's second game: the
 * doorway experiment. The Ultimate Doom, E1M1, skill 1, on
 * JD's genuine DOOM.WAD, played by the grown compute model
 * from the FIRST game's trained grid (digest
 * 1f02e02ae1cd0542417f29ced2a7c76348c87282511540edcdd95fa88ca063bd),
 * never from a fresh seed. Built 2027-01-01 on JD's two
 * choices: interleave learning between episodes, and add an
 * exploration rule for the next seat. A second arm was added
 * by JD's later word the same morning: change the reward so
 * waiting stops paying, but waiting is never punished either,
 * because waiting could be him planning.
 *
 * THE TWO ARMS (the whole experiment; stated before results):
 * - ARM 1, the control: the reward exactly as written, taken
 *   verbatim from the miniature's harness (src/main.c): 0.02
 *   per decision, +1.0 per kill, -0.02 per health point lost,
 *   +0.03 / -0.01 for moving more than 8 map units or not,
 *   -2.0 on death, +5.0 at the intermission. Under this reward
 *   WAIT nets +0.01 per decision (the coordinator's analysis,
 *   on record), and the first game's post-play learning
 *   nudged the WAIT coordinate upward.
 * - ARM 2: the identical session with EXACTLY ONE change.
 *   A decision whose taken action is WAIT (GD_WAIT) earns
 *   exactly 0 total reward: the survival increment is not
 *   paid, the not-moving penalty does not apply, and no other
 *   term (kill, health, movement, death, intermission) is
 *   added either... the total is 0, uniformly. Every non-WAIT
 *   action keeps the verbatim Arm 1 terms. The previous-state
 *   bookkeeping (health, kills, position) updates exactly as
 *   the harness does, so later decisions' deltas are the
 *   harness's own. The reasoning, JD's: waiting stops being
 *   an income strategy (it can never net positive), and
 *   waiting is never punished, because waiting could be him
 *   planning; planning costs time and nothing else, while
 *   acting is the only way to earn.
 * One variable differs between the arms; everything else
 * (substrate, exploration rule and parameters, interleave
 * schedule, episode structure, seeds, cadence) is held.
 *
 * THE EXPLORATION RULE (parameters stated before results):
 * - epsilon = 0.20, constant across episodes and decisions,
 *   expressed in thousandths (EPS_MILLE 200) so the draw is
 *   integer arithmetic.
 * - The draw stream is splitmix64, seeded once per session
 *   with EXPLORE_SEED 20270102, drawn in decision order.
 * - Per decision: u1 = next draw; draw = u1 mod 1000; the
 *   decision explores iff draw < 200. When it explores, a
 *   second draw u2 picks alt = u2 mod (GD_NACTIONS - 1), and
 *   the taken action is the alt-th action in index order
 *   SKIPPING the read's argmax (so an exploratory decision
 *   never takes the argmax). When it does not explore, the
 *   taken action is the argmax and no second draw is taken.
 * - Every decision's record line carries arg (the read's
 *   argmax), act (the taken action), exp (0/1), draw, and
 *   alt (-1 when not exploring): the rule's state is sealed
 *   with the decision, so an auditor can re-derive the rule
 *   without trusting this code. The rule fires only in live
 *   play; verification passes follow the record exactly and
 *   never draw.
 * - The rule's draws are the seating's own integer mechanism,
 *   like the tokenizer's float boundary in the first seat:
 *   every model comparison and arithmetic operation (the
 *   argmax under udec_cmp, the forwards, the learns, the
 *   target formation) is the library's, under AUTO dispatch.
 *
 * INTERLEAVED LEARNING (the schedule, stated before results):
 * - The session is 3 episodes of at most 80 decisions each
 *   (240 in total, game one's scale), 4 tics per decision,
 *   the harness's 2100-tic episode cap, skill 1, E1M1.
 * - Play within an episode does not learn (proven per
 *   episode: the grid digest at episode end equals the grid
 *   digest at episode start, both sealed in the epend line).
 * - After each episode, the interleave runs over the FIRST 8
 *   decisions of the episode just played (the first game's
 *   SEAT_REPLAY_LEARNS convention, applied per episode
 *   segment; the segment's first decisions are the doorway
 *   decisions this experiment is about). Pass 1 verifies:
 *   each decision's forward is re-derived on the current
 *   grid and its input, read, and JEPA digests must equal
 *   the record exactly (valid because play did not learn).
 *   Pass 2 learns: one ordinary grown learn transaction per
 *   verified decision (Update Contract V2, residuals
 *   conserved, library path, the house configuration:
 *   cycles 2, lr "2", RNE, draw seed 777), whose target is
 *   the recorded read with the TAKEN action's coordinate
 *   moved by (recorded reward x 0.05), formed in library
 *   arithmetic. The episode's closing grid digest, after
 *   the interleave, is sealed in an epgrid line. The next
 *   episode plays from the updated grid. The interleave
 *   after episode 3 produces the session's trained grid.
 *
 * THE SEATING (unchanged from the first game, recorded
 * there in full): frames enter through the tree's own
 * tokenizer (gd_tokens_from_frame) as 32 brightness tokens,
 * each embedded as a constant 64-coordinate block of the
 * latent input at the 0.05 bound through the library's
 * bit-exact binary float converter at <1,6>; actions leave
 * as the argmax over the first GD_NACTIONS coordinates of
 * the read y under udec_cmp; JEPA grading is live inside
 * every forward; cadence and episode-end conditions are
 * the harness's own from src/main.c. The score reported is
 * the environment's own state, never a proxy.
 *
 * THE RECORD (GJS1): the genesis journal's discipline, as
 * the first game: "GJS1|seq|prev|fields...|hash", hash the
 * SHA-256 of every byte before the final "|hash", prev the
 * previous line's hash (zeros on line 1). No wall-clock:
 * the bytes are deterministic content, so the identical
 * session run twice lands on the identical record and the
 * identical trained checkpoint, byte for byte.
 *
 * Usage:
 *   grown_doom_seat2 --wad PATH --start GNCK3G --record PATH
 *                    --trained PATH --arm 1|2
 *   grown_doom_seat2 verify RECORD_PATH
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

/* Session constants: the bounded seating, stated up front.
 * The episode/decision shape may be shrunk at compile time
 * for a smoke build only; the shipped binary uses these. */
#define SEAT2_SKILL 1
#define SEAT2_TPA 4
#define SEAT2_CYCLES 2
#ifndef SEAT2_EPISODES
#define SEAT2_EPISODES 3
#endif
#ifndef SEAT2_DEC_PER_EP
#define SEAT2_DEC_PER_EP 80
#endif
#define SEAT2_MAX_DECISIONS (SEAT2_EPISODES * SEAT2_DEC_PER_EP)
#define SEAT2_MAX_TICS_PER_EP 2100
#define SEAT2_LEARN_PER_EP 8
#define SEAT2_EPS_MILLE 200
#define SEAT2_EXPLORE_SEED 20270102u
#define SEAT2_START_DIGEST \
	"1f02e02ae1cd0542417f29ced2a7c76348c87282511540edcdd95fa88ca063bd"
#define SEAT2_EMBED_BOUND 0.05f
#define SEAT2_LEARN_LR "2"
#define SEAT2_LEARN_SEED 777u
#define SEAT2_LINE_MAX 8192
#define SEAT2_READ_MAX 16384
#define SEAT2_ZERO_HASH \
	"0000000000000000000000000000000000000000000000000000000000000000"

/* One recorded decision: everything the replay and the
 * report need, in declaration-scope storage. */
typedef struct seat2_decision {
	int episode;
	int32_t tok[GD_TOKENS];
	int argmax;
	int action;
	int explored;
	int draw;
	int alt;
	float reward;
	int health;
	int kills;
	int dead;
	float grade[GEN_GROWN_CYCLES_MAX];
	char hin_digest[65];
	char y_digest[65];
	char jepa_digest[65];
} seat2_decision;

/* The session log: fixed capacity, one allocation at the
 * run's declaration scope, no growth anywhere. The y stash
 * holds one interleave segment's verified reads. */
typedef struct seat2_log {
	seat2_decision dec[SEAT2_MAX_DECISIONS];
	uint8_t y_stash[SEAT2_LEARN_PER_EP]
		       [GEN_GROWN_CONTEXT_DIM * 8];
	int n_dec;
	int episodes_done;
	long total_tics;
	int kills_sum;
	float total_reward;
} seat2_log;

/* One episode's measured play, computed from its slice of
 * the log at episode end. */
typedef struct seat2_epstats {
	int decisions;
	int tics;
	int kills;
	int deaths;
	int min_health;
	int end_health;
	int explored;
	int distinct_frames;
	int act_count[GD_NACTIONS];
	int arg_count[GD_NACTIONS];
	double grade_sum[SEAT2_CYCLES];
} seat2_epstats;

/* The GJS1 chain writer. */
typedef struct seat2_record {
	FILE *f;
	uint64_t seq;
	char prev[65];
	int broken;
} seat2_record;

/* The previous-decision bookkeeping of the reward
 * convention. */
typedef struct seat2_prev {
	int health;
	int kills;
	int x;
	int y;
	int have;
} seat2_prev;

/* The seating context: the play model and its grid, the
 * record, the log, the exploration stream, the arm, and
 * the declaration-scope buffers, wired once in the run. */
typedef struct seat2_ctx {
	gen_grown *gm;
	gen_gstate *gs;
	seat2_record *rec;
	seat2_log *log;
	uint8_t *h_in;
	uint8_t *h_out;
	uint8_t *y;
	uint8_t *target;
	uint64_t explore_state;
	int arm;
	int pend_action;
} seat2_ctx;

/* Stream a file's SHA-256. The buffer is the caller's
 * declaration-scope storage. Returns 0 on success. */
static int seat2_file_sha256(const char *path, uint8_t *buf,
			     size_t bufsz, char out[65])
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

/* Open a session record for writing (truncating). */
static int seat2_rec_open(seat2_record *r, const char *path)
{
	GEN_ASSERT(r != NULL && path != NULL);
	r->f = fopen(path, "wb");
	r->seq = 0;
	r->broken = 0;
	(void)snprintf(r->prev, sizeof r->prev, "%s",
		       SEAT2_ZERO_HASH);
	return r->f ? 0 : -1;
}

/* Append one record body. Returns 0 on success; on any
 * failure the record is marked broken and the caller
 * stops. */
static int seat2_rec_line(seat2_record *r, const char *body)
{
	char covered[SEAT2_LINE_MAX];
	char hex[65];
	int n = 0;
	GEN_ASSERT(r != NULL && body != NULL);
	GEN_ASSERT(r->f != NULL);
	if(r->broken) return -1;
	n = snprintf(covered, sizeof covered, "GJS1|%llu|%s|%s",
		     (unsigned long long)(r->seq + 1), r->prev,
		     body);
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

static void seat2_rec_close(seat2_record *r)
{
	GEN_ASSERT(r != NULL);
	if(r->f) (void)fclose(r->f);
	r->f = NULL;
}

/* Check one record line in place: tag, sequence, prev
 * linkage, recomputed hash. Returns 0 when intact. */
static int seat2_verify_line(char *buf, long expect_seq,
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
	seqf = buf + 5;
	prevf = strchr(seqf, '|');
	if(!prevf) return -1;
	*prevf = '\0';
	if(strtoull(seqf, NULL, 10) != (unsigned long long)expect_seq)
		return -1;
	pf = prevf + 1;
	want = strlen(prev);
	if(strncmp(pf, prev, want) != 0 || pf[want] != '|')
		return -1;
	(void)snprintf(hash_out, 65, "%s", bar + 1);
	return 0;
}

/* Verify a record file's whole chain. Returns 0 when
 * intact; *head and *lines receive the head and count. */
static int seat2_verify_record(const char *path, char head[65],
			       long *lines)
{
	FILE *f = NULL;
	char buf[SEAT2_READ_MAX];
	char prev[65];
	char hash[65];
	long count = 0;
	int ok = 1;
	GEN_ASSERT(path != NULL && head != NULL && lines != NULL);
	f = fopen(path, "rb");
	if(!f) return -1;
	(void)snprintf(prev, sizeof prev, "%s", SEAT2_ZERO_HASH);
	while(ok && fgets(buf, (int)sizeof buf, f))
	{
		size_t len = strlen(buf);
		if(len > 0 && buf[len - 1] == '\n') buf[len - 1] = '\0';
		if(seat2_verify_line(buf, count + 1, prev, hash) != 0)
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

/* The observation embedding, the first game's: the tree's
 * 32 frame tokens into the latent input, one constant
 * 64-coordinate block per token, centered and scaled to
 * the grown input bound, every value converted by the
 * library's bit-exact converter. */
static void seat2_embed(const int32_t tok[GD_TOKENS],
			uint8_t *h)
{
	int k = 0, j = 0;
	GEN_ASSERT(tok != NULL && h != NULL);
	for(k = 0; k < GD_TOKENS; k++)
	{
		uint8_t val[8];
		uint32_t bits = 0;
		float v = ((float)tok[k] - 63.5f) / 63.5f *
			SEAT2_EMBED_BOUND;
		memcpy(&bits, &v, sizeof bits);
		(void)udec_from_binary_float_bits(
			UDEC16, UDEC_FP_FMT_FP32, bits, val);
		for(j = 0; j < 64; j++)
			memcpy(h + ((size_t)k * 64 + (size_t)j) * 8,
			       val, 8);
	}
}

/* The read decode: argmax over the first GD_NACTIONS read
 * coordinates under the library's own total order. Ties
 * keep the lower index. */
static int seat2_pick_action(const uint8_t *y)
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

/* One draw of the exploration stream (splitmix64). The
 * stream state lives in the seating context; draws happen
 * in decision order, in live play only. */
static uint64_t seat2_rng_next(uint64_t *state)
{
	uint64_t z = 0;
	GEN_ASSERT(state != NULL);
	*state += 0x9E3779B97F4A7C15ULL;
	z = *state;
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
	z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
	return z ^ (z >> 31);
}

/* The exploration rule, as chartered: draw in thousandths
 * against epsilon; on an exploratory decision, a second
 * draw picks the alt-th action in index order skipping
 * the argmax. Fills the decision's rule fields and its
 * taken action. */
static void seat2_explore(seat2_ctx *c, seat2_decision *pd)
{
	uint64_t u1 = 0, u2 = 0;
	int skip = 0, s = 0, seen = -1;
	GEN_ASSERT(c != NULL && pd != NULL);
	u1 = seat2_rng_next(&c->explore_state);
	pd->draw = (int)(u1 % 1000u);
	pd->explored = pd->draw < SEAT2_EPS_MILLE;
	pd->alt = -1;
	pd->action = pd->argmax;
	if(!pd->explored) return;
	u2 = seat2_rng_next(&c->explore_state);
	skip = (int)(u2 % (uint64_t)(GD_NACTIONS - 1));
	pd->alt = skip;
	for(s = 0; s < GD_NACTIONS; s++)
	{
		if(s == pd->argmax) continue;
		seen++;
		if(seen == skip)
		{
			pd->action = s;
			break;
		}
	}
	GEN_ASSERT(pd->action != pd->argmax);
}

/* The harness's per-decision reward, verbatim from
 * src/main.c (sim_tic), with the experiment's single Arm 2
 * change applied at the end: under Arm 2 a WAIT decision's
 * total is exactly 0. The previous-state bookkeeping
 * updates in the same act either way, as the harness
 * does. */
static float seat2_reward(const gd_doom_state_t *d,
			  seat2_prev *p, int arm, int action)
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
	if(arm == 2 && action == GD_WAIT) r = 0.0f;
	p->health = d->health;
	p->kills = d->kills;
	p->x = x;
	p->y = y;
	p->have = 1;
	return r;
}

/* Write one decision line into the record. */
static int seat2_write_decision(seat2_ctx *c,
				const seat2_decision *pd)
{
	char tokbuf[512];
	char body[SEAT2_LINE_MAX];
	size_t off = 0;
	int k = 0, n = 0;
	GEN_ASSERT(c != NULL && pd != NULL);
	tokbuf[0] = '\0';
	for(k = 0; k < GD_TOKENS; k++)
	{
		n = snprintf(tokbuf + off, sizeof tokbuf - off,
			     k ? ",%d" : "%d", (int)pd->tok[k]);
		if(n < 0 || (size_t)n >= sizeof tokbuf - off)
			return -1;
		off += (size_t)n;
	}
	n = snprintf(body, sizeof body,
		     "dec|ep=%d|i=%d|tok=%s|arg=%d|act=%d|exp=%d|"
		     "draw=%d|alt=%d|rew=%.9g|hp=%d|kills=%d|"
		     "dead=%d|hin=%s|y=%s|jepa=%s|g0=%.9g|g1=%.9g",
		     pd->episode, c->log->n_dec, tokbuf,
		     pd->argmax, pd->action, pd->explored,
		     pd->draw, pd->alt, (double)pd->reward,
		     pd->health, pd->kills, pd->dead,
		     pd->hin_digest, pd->y_digest,
		     pd->jepa_digest, (double)pd->grade[0],
		     (double)pd->grade[1]);
	if(n < 0 || (size_t)n >= sizeof body) return -1;
	return seat2_rec_line(c->rec, body);
}

/* Take one decision: the current frame through the tree's
 * tokenizer, embedded into the latent input, one grown
 * forward (JEPA grading live inside it), the read's
 * argmax decoded, the exploration rule applied. The
 * decision is staged into the log's next slot; it becomes
 * a record only when its window closes. */
static int seat2_take_decision(seat2_ctx *c, int episode)
{
	int32_t tok[GD_TOKENS];
	seat2_decision *pd = NULL;
	gen_grown_forward_result fr;
	GEN_ASSERT(c != NULL);
	GEN_ASSERT(c->log->n_dec < SEAT2_MAX_DECISIONS);
	gd_tokens_from_frame(gd_doom_pixels(), gd_doom_palette(),
			     tok);
	seat2_embed(tok, c->h_in);
	if(gen_grown_forward_full(c->gm, c->h_in, SEAT2_CYCLES,
				  c->h_out, c->y, &fr) != 0)
		return -1;
	pd = &c->log->dec[c->log->n_dec];
	memset(pd, 0, sizeof *pd);
	pd->episode = episode;
	memcpy(pd->tok, tok, sizeof pd->tok);
	pd->argmax = seat2_pick_action(c->y);
	seat2_explore(c, pd);
	pd->grade[0] = fr.grade[0];
	pd->grade[1] = fr.grade[1];
	mj_sha256_hex(c->h_in, (size_t)GEN_GROWN_LATENT_DIM * 8,
		      pd->hin_digest);
	mj_sha256_hex(c->y, (size_t)GEN_GROWN_CONTEXT_DIM * 8,
		      pd->y_digest);
	(void)snprintf(pd->jepa_digest, sizeof pd->jepa_digest,
		       "%s", fr.record_digest);
	c->pend_action = pd->action;
	return 0;
}

/* Close the staged decision's window: the reward under the
 * session's arm from the state at the close, the decision
 * written into the record and counted. */
static int seat2_close_decision(seat2_ctx *c,
				const gd_doom_state_t *d,
				seat2_prev *prev,
				float *ep_reward)
{
	seat2_decision *pd = NULL;
	float r = 0.0f;
	GEN_ASSERT(c != NULL && d != NULL && prev != NULL);
	GEN_ASSERT(ep_reward != NULL);
	pd = &c->log->dec[c->log->n_dec];
	r = seat2_reward(d, prev, c->arm, pd->action);
	pd->reward = r;
	pd->health = d->health;
	pd->kills = d->kills;
	pd->dead = d->dead;
	if(seat2_write_decision(c, pd) != 0) return -1;
	c->log->n_dec++;
	*ep_reward += r;
	c->log->total_reward += r;
	return 0;
}

/* Compute one episode's measured play from its slice of
 * the log: the action distributions (taken and argmax),
 * the distinct frame count (distinct input digests), the
 * explored count, health extremes, deaths, JEPA means. */
static void seat2_episode_stats(const seat2_log *log,
				int start, int tics,
				seat2_epstats *st)
{
	int i = 0, j = 0;
	GEN_ASSERT(log != NULL && st != NULL);
	memset(st, 0, sizeof *st);
	st->decisions = log->n_dec - start;
	st->tics = tics;
	st->min_health = 0;
	for(i = start; i < log->n_dec; i++)
	{
		const seat2_decision *pd = &log->dec[i];
		st->act_count[pd->action]++;
		st->arg_count[pd->argmax]++;
		st->explored += pd->explored;
		st->deaths += pd->dead;
		st->end_health = pd->health;
		if(i == start || pd->health < st->min_health)
			st->min_health = pd->health;
		st->grade_sum[0] += (double)pd->grade[0];
		st->grade_sum[1] += (double)pd->grade[1];
		st->distinct_frames++;
		for(j = start; j < i; j++)
		{
			if(!strcmp(log->dec[j].hin_digest,
				   pd->hin_digest))
			{
				st->distinct_frames--;
				break;
			}
		}
	}
	if(log->n_dec > start)
		st->kills = log->dec[log->n_dec - 1].kills;
}

/* Compose a 9-count distribution into a bounded buffer as
 * comma-separated counts. Returns 0 on success. */
static int seat2_dist(char *buf, size_t bufsz,
		      const int count[GD_NACTIONS])
{
	size_t off = 0;
	int a = 0, n = 0;
	GEN_ASSERT(buf != NULL && count != NULL);
	buf[0] = '\0';
	for(a = 0; a < GD_NACTIONS; a++)
	{
		n = snprintf(buf + off, bufsz - off,
			     a ? ",%d" : "%d", count[a]);
		if(n < 0 || (size_t)n >= bufsz - off) return -1;
		off += (size_t)n;
	}
	return 0;
}

/* Play one episode, mirroring the harness's sim_tic shape
 * and its episode-end conditions in its own order, with
 * the experiment's per-episode decision budget added last.
 * A decision still in flight when the tic cap ends the
 * episode is dropped unrecorded, exactly as the harness
 * drops it. On success *start_out holds the log index of
 * the episode's first decision, *stats_out its measured
 * play, and the grid digests bracketing the episode
 * (equal: play does not learn) are sealed in the epend
 * line. Returns 0 on success. */
static int seat2_episode(seat2_ctx *c, int episode,
			 int *start_out, seat2_epstats *stats_out)
{
	gd_doom_state_t d;
	seat2_prev prev;
	seat2_epstats st;
	char body[SEAT2_LINE_MAX];
	char actbuf[128], argbuf[128];
	char grid_pre[65], grid_post[65];
	const char *why = "";
	float ep_reward = 0.0f;
	int start = 0, surv = 0, since = 0, over = 0, n = 0;
	GEN_ASSERT(c != NULL && start_out != NULL);
	GEN_ASSERT(stats_out != NULL);
	memset(&d, 0, sizeof d);
	memset(&prev, 0, sizeof prev);
	start = c->log->n_dec;
	gen_gstate_digest(c->gs, grid_pre);
	gd_doom_reset((uint32_t)episode);
	while(!over)
	{
		if(since == 0 &&
		   seat2_take_decision(c, episode) != 0)
			return -1;
		if(gd_doom_tic(gd_action_pad(c->pend_action)) != 0)
			return -1;
		surv++;
		c->log->total_tics++;
		since++;
		gd_doom_state(&d);
		if(since >= SEAT2_TPA || d.dead || d.gamestate != 0)
		{
			if(seat2_close_decision(c, &d, &prev,
						 &ep_reward) != 0)
				return -1;
			since = 0;
		}
		if(d.dead && surv > 10) { why = "died"; over = 1; }
		else if(d.gamestate == 1)
		{
			why = "finished";
			over = 1;
		}
		else if(surv >= SEAT2_MAX_TICS_PER_EP)
		{
			why = "cap";
			over = 1;
		}
		else if(d.gamestate != 0 && surv > 35)
		{
			why = "left";
			over = 1;
		}
		else if(c->log->n_dec - start >= SEAT2_DEC_PER_EP)
		{
			why = "epbudget";
			over = 1;
		}
		else if(c->log->n_dec >= SEAT2_MAX_DECISIONS)
		{
			why = "budget";
			over = 1;
		}
	}
	gen_gstate_digest(c->gs, grid_post);
	if(strcmp(grid_pre, grid_post))
	{
		printf("seat2: play moved the weights in episode "
		       "%d (it must not)\n", episode);
		return -1;
	}
	seat2_episode_stats(c->log, start, surv, &st);
	c->log->kills_sum += d.kills;
	c->log->episodes_done++;
	if(seat2_dist(actbuf, sizeof actbuf, st.act_count) != 0 ||
	   seat2_dist(argbuf, sizeof argbuf, st.arg_count) != 0)
		return -1;
	n = snprintf(body, sizeof body,
		     "epend|ep=%d|why=%s|tics=%d|dec=%d|kills=%d|"
		     "deaths=%d|minhp=%d|endhp=%d|frames=%d|"
		     "explored=%d|eprew=%.9g|act=%s|arg=%s|"
		     "g0mean=%.9g|g1mean=%.9g|grid_pre=%s|"
		     "grid_post=%s",
		     episode, why, surv, st.decisions, st.kills,
		     st.deaths, st.min_health, st.end_health,
		     st.distinct_frames, st.explored,
		     (double)ep_reward, actbuf, argbuf,
		     st.decisions ?
			st.grade_sum[0] / st.decisions : 0.0,
		     st.decisions ?
			st.grade_sum[1] / st.decisions : 0.0,
		     grid_pre, grid_post);
	if(n < 0 || (size_t)n >= sizeof body) return -1;
	if(seat2_rec_line(c->rec, body) != 0) return -1;
	printf("episode %d (arm %d): %s after %d tics, %d "
	       "decisions, kills %d, frames %d, explored %d, "
	       "episode reward %.9g\n",
	       episode, c->arm, why, surv, st.decisions,
	       st.kills, st.distinct_frames, st.explored,
	       (double)ep_reward);
	*start_out = start;
	*stats_out = st;
	return 0;
}

/* Interleave pass 1: re-derive the first n decisions of
 * the episode just played on the current grid and require
 * every recorded digest to reproduce exactly. The verified
 * reads are stashed for the learn pass. Returns 0 when the
 * record replays exactly. */
static int seat2_interleave_verify(seat2_ctx *c, int start,
				   int n)
{
	gen_grown_forward_result fr;
	char dig[65];
	int j = 0;
	GEN_ASSERT(c != NULL);
	GEN_ASSERT(n >= 0 && n <= SEAT2_LEARN_PER_EP);
	for(j = 0; j < n; j++)
	{
		const seat2_decision *pd =
			&c->log->dec[start + j];
		seat2_embed(pd->tok, c->h_in);
		mj_sha256_hex(c->h_in,
			      (size_t)GEN_GROWN_LATENT_DIM * 8, dig);
		if(strcmp(dig, pd->hin_digest))
		{
			printf("interleave: decision %d input "
			       "digest mismatch\n", start + j);
			return -1;
		}
		if(gen_grown_forward_full(c->gm, c->h_in,
					  SEAT2_CYCLES, c->h_out,
					  c->y, &fr) != 0)
			return -1;
		mj_sha256_hex(c->y,
			      (size_t)GEN_GROWN_CONTEXT_DIM * 8,
			      dig);
		if(strcmp(dig, pd->y_digest) ||
		   strcmp(fr.record_digest, pd->jepa_digest))
		{
			printf("interleave: decision %d read/JEPA "
			       "digest mismatch\n", start + j);
			return -1;
		}
		memcpy(c->log->y_stash[j], c->y,
		       (size_t)GEN_GROWN_CONTEXT_DIM * 8);
	}
	return 0;
}

/* Interleave pass 2: one ordinary grown learn transaction
 * per verified decision, in record order. The target is
 * the recorded read with the TAKEN action's coordinate
 * moved by (recorded reward x 0.05), formed in library
 * arithmetic. Writes one ilrn line per transaction.
 * Returns 0 on success. */
static int seat2_interleave_learn(seat2_ctx *c, int episode,
				  int start, int n)
{
	uint8_t scale[8];
	int j = 0;
	GEN_ASSERT(c != NULL);
	GEN_ASSERT(n >= 0 && n <= SEAT2_LEARN_PER_EP);
	if(udec_parse(UDEC16, "0.05", scale) != UDEC_OK)
		return -1;
	for(j = 0; j < n; j++)
	{
		const seat2_decision *pd =
			&c->log->dec[start + j];
		gen_grown_learn_result lr;
		uint8_t rv[8], delta[8];
		uint32_t bits = 0;
		char body[1024], grid[65];
		int m = 0;
		seat2_embed(pd->tok, c->h_in);
		memcpy(c->target, c->log->y_stash[j],
		       (size_t)GEN_GROWN_CONTEXT_DIM * 8);
		memcpy(&bits, &pd->reward, sizeof bits);
		if(udec_from_binary_float_bits(UDEC16,
					       UDEC_FP_FMT_FP32,
					       bits, rv) != UDEC_OK)
			return -1;
		if(udec_mul(UDEC16, rv, scale, delta) != UDEC_OK)
			return -1;
		if(udec_add(UDEC16,
			    c->target + (size_t)pd->action * 8,
			    delta,
			    c->target + (size_t)pd->action * 8)
				!= UDEC_OK)
			return -1;
		if(gen_grown_learn_full(c->gm, c->h_in, c->target,
					SEAT2_CYCLES,
					SEAT2_LEARN_LR,
					GEN_U16_RNE,
					SEAT2_LEARN_SEED,
					&lr) != 0)
			return -1;
		gen_gstate_digest(c->gs, grid);
		m = snprintf(body, sizeof body,
			     "ilrn|ep=%d|i=%d|loss_pre=%.9g|"
			     "loss_post=%.9g|jepa=%.9g|moved=%llu|"
			     "clamp=%llu|sat=%llu|grid=%s",
			     episode, start + j,
			     (double)lr.loss_pre,
			     (double)lr.loss_post,
			     (double)lr.jepa_grade_mean,
			     (unsigned long long)lr.proposed_moved,
			     (unsigned long long)lr.clamp_events,
			     (unsigned long long)lr.sat_candidate,
			     grid);
		if(m < 0 || (size_t)m >= sizeof body) return -1;
		if(seat2_rec_line(c->rec, body) != 0) return -1;
		printf("interleave ep %d learn %d: loss %.9g -> "
		       "%.9g, moved %llu, grid %s\n",
		       episode, start + j,
		       (double)lr.loss_pre, (double)lr.loss_post,
		       (unsigned long long)lr.proposed_moved,
		       grid);
	}
	return 0;
}

/* The interleave for one episode: verify the segment's
 * first SEAT2_LEARN_PER_EP decisions against the record,
 * learn over them, then seal the episode's closing grid
 * digest in an epgrid line. Returns 0 on success. */
static int seat2_interleave(seat2_ctx *c, int episode,
			    int start, int ep_decisions)
{
	char body[1024], grid[65];
	int n = 0, m = 0;
	GEN_ASSERT(c != NULL);
	n = ep_decisions < SEAT2_LEARN_PER_EP ?
		ep_decisions : SEAT2_LEARN_PER_EP;
	if(seat2_interleave_verify(c, start, n) != 0) return -1;
	if(seat2_interleave_learn(c, episode, start, n) != 0)
		return -1;
	gen_gstate_digest(c->gs, grid);
	m = snprintf(body, sizeof body, "epgrid|ep=%d|grid=%s",
		     episode, grid);
	if(m < 0 || (size_t)m >= sizeof body) return -1;
	if(seat2_rec_line(c->rec, body) != 0) return -1;
	printf("interleave ep %d: %d transactions, closing "
	       "grid %s\n", episode, n, grid);
	return 0;
}

/* The size of a file in bytes, or -1 when it cannot be
 * read. */
static long seat2_file_size(const char *path)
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

/* Run the whole experiment session for one arm: load the
 * first game's trained grid (its digest is the
 * experiment's foundation and is checked), play the
 * episodes with the interleave after each, save the final
 * grid, seal the record, verify the chain. Prints the
 * figures as they land. Returns 0 on success. */
static int seat2_run(const char *wad, const char *start_path,
		     const char *record_path,
		     const char *trained_path, int arm)
{
	seat2_ctx ctx;
	seat2_record rec;
	seat2_log *log = NULL;
	gen_gstate *gs = NULL;
	gen_grown *gm = NULL;
	uint8_t *buf = NULL;
	char wad_sha[65], start_digest[65], grid[65];
	char head[65], body[SEAT2_LINE_MAX];
	long wad_bytes = -1, lines = 0;
	int ep = 0, ok = 1, m = 0;
	int doom_open = 0, rec_open = 0;
	memset(&ctx, 0, sizeof ctx);
	memset(&rec, 0, sizeof rec);
	log = (seat2_log *)calloc(1, sizeof *log);
	ctx.h_in = (uint8_t *)calloc((size_t)GEN_GROWN_LATENT_DIM,
				     8);
	ctx.h_out = (uint8_t *)calloc((size_t)GEN_GROWN_LATENT_DIM,
				      8);
	ctx.y = (uint8_t *)calloc((size_t)GEN_GROWN_CONTEXT_DIM,
				  8);
	ctx.target = (uint8_t *)calloc(
		(size_t)GEN_GROWN_CONTEXT_DIM, 8);
	buf = (uint8_t *)malloc(65536);
	if(!log || !ctx.h_in || !ctx.h_out || !ctx.y ||
	   !ctx.target || !buf)
	{
		printf("seat2: allocation failed\n");
		ok = 0;
	}
	ctx.log = log;
	ctx.rec = &rec;
	ctx.arm = arm;
	ctx.explore_state = (uint64_t)SEAT2_EXPLORE_SEED;
	if(ok && (seat2_file_sha256(wad, buf, 65536, wad_sha) != 0 ||
		  (wad_bytes = seat2_file_size(wad)) < 0))
	{
		printf("seat2: cannot read the WAD at %s\n", wad);
		ok = 0;
	}
	if(ok)
	{
		gs = gen_gstate_create();
		if(!gs) ok = 0;
	}
	if(ok && gen_gstate_load(gs, start_path) != 0)
	{
		printf("seat2: cannot load the start grid at "
		       "%s\n", start_path);
		ok = 0;
	}
	if(ok)
	{
		gen_gstate_digest(gs, start_digest);
		if(strcmp(start_digest, SEAT2_START_DIGEST))
		{
			printf("seat2: start grid digest %s is "
			       "not the first game's trained "
			       "grid\n", start_digest);
			ok = 0;
		}
	}
	if(ok)
	{
		gm = gen_grown_create(gs);
		if(!gm || gen_grown_extend_hemispheres(gm) != 0)
		{
			printf("seat2: grown model build failed\n");
			ok = 0;
		}
	}
	ctx.gm = gm;
	ctx.gs = gs;
	if(ok && gd_doom_open(wad, SEAT2_SKILL) != 0)
	{
		printf("seat2: the Doom environment refused the "
		       "WAD\n");
		ok = 0;
	}
	if(ok) doom_open = 1;
	if(ok && seat2_rec_open(&rec, record_path) != 0)
	{
		printf("seat2: cannot open the record for "
		       "writing\n");
		ok = 0;
	}
	if(ok) rec_open = 1;
	if(ok)
	{
		m = snprintf(body, sizeof body,
			     "head|arm=%d|reward=%s|wad_sha256=%s|"
			     "wad_bytes=%ld|skill=%d|tpa=%d|"
			     "cycles=%d|episodes=%d|dec_per_ep=%d|"
			     "budget=%d|tics_per_ep=%d|"
			     "start_digest=%s|explore=splitmix64|"
			     "explore_seed=%u|eps_mille=%d|"
			     "learn_per_ep=%d|lr=%s|learn_seed=%u",
			     arm,
			     arm == 2 ? "wait_zero" :
					"verbatim_mainc",
			     wad_sha, wad_bytes, SEAT2_SKILL,
			     SEAT2_TPA, SEAT2_CYCLES,
			     SEAT2_EPISODES, SEAT2_DEC_PER_EP,
			     SEAT2_MAX_DECISIONS,
			     SEAT2_MAX_TICS_PER_EP, start_digest,
			     SEAT2_EXPLORE_SEED, SEAT2_EPS_MILLE,
			     SEAT2_LEARN_PER_EP, SEAT2_LEARN_LR,
			     SEAT2_LEARN_SEED);
		if(m < 0 || (size_t)m >= sizeof body ||
		   seat2_rec_line(&rec, body) != 0)
			ok = 0;
	}
	for(ep = 1; ok && ep <= SEAT2_EPISODES; ep++)
	{
		int start = 0;
		seat2_epstats st;
		if(seat2_episode(&ctx, ep, &start, &st) != 0)
		{
			printf("seat2: episode %d failed\n", ep);
			ok = 0;
		}
		else if(seat2_interleave(&ctx, ep, start,
					 st.decisions) != 0)
		{
			printf("seat2: interleave after episode "
			       "%d failed\n", ep);
			ok = 0;
		}
	}
	if(doom_open) gd_doom_close();
	if(ok && gen_gstate_save(gs, trained_path) != 0)
	{
		printf("seat2: trained grid save failed\n");
		ok = 0;
	}
	if(ok)
	{
		gen_gstate_digest(gs, grid);
		m = snprintf(body, sizeof body,
			     "seal|arm=%d|decisions=%d|tics=%ld|"
			     "kills=%d|episodes=%d|"
			     "total_reward=%.9g|trained=%s",
			     arm, log->n_dec, log->total_tics,
			     log->kills_sum, log->episodes_done,
			     (double)log->total_reward, grid);
		if(m < 0 || (size_t)m >= sizeof body ||
		   seat2_rec_line(&rec, body) != 0)
			ok = 0;
	}
	if(rec_open) seat2_rec_close(&rec);
	if(ok && seat2_verify_record(record_path, head,
				     &lines) != 0)
	{
		printf("seat2: the record chain does not "
		       "verify\n");
		ok = 0;
	}
	if(ok)
	{
		printf("record: %ld lines, chain head %s\n",
		       lines, head);
		printf("trained grid (arm %d, from his own "
		       "play): %s\n", arm, grid);
		printf("SESSION (arm %d): %d decisions, %ld "
		       "tics, %d episodes, %d kills, total "
		       "reward %.9g\n",
		       arm, log->n_dec, log->total_tics,
		       log->episodes_done, log->kills_sum,
		       (double)log->total_reward);
	}
	if(gm) gen_grown_free(gm);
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
	const char *wad = NULL, *start = NULL;
	const char *record = NULL, *trained = NULL;
	char head[65];
	long lines = 0;
	int arm = 0, i = 0;
	if(argc >= 2 && !strcmp(argv[1], "verify"))
	{
		if(argc != 3)
		{
			printf("usage: grown_doom_seat2 verify "
			       "RECORD\n");
			return 2;
		}
		if(seat2_verify_record(argv[2], head, &lines) != 0)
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
		else if(!strcmp(argv[i], "--start"))
			start = argv[i + 1];
		else if(!strcmp(argv[i], "--record"))
			record = argv[i + 1];
		else if(!strcmp(argv[i], "--trained"))
			trained = argv[i + 1];
		else if(!strcmp(argv[i], "--arm"))
			arm = atoi(argv[i + 1]);
		else
		{
			printf("unknown argument: %s\n", argv[i]);
			return 2;
		}
	}
	if(!wad || !start || !record || !trained ||
	   (arm != 1 && arm != 2))
	{
		printf("usage: grown_doom_seat2 --wad PATH "
		       "--start GNCK3G --record PATH --trained "
		       "PATH --arm 1|2\n");
		return 2;
	}
	return seat2_run(wad, start, record, trained, arm);
}
