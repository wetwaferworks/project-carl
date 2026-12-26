/* learner_u16.c - Item 4B: Mjolnir Genesis learns to play Nightmare
 * Doom with its weights living natively in UDEC16.
 *
 * Identical in every trainer discipline to learner.c (same episode
 * machinery, batch construction, shuffle, acceptance rule, journal),
 * with one change: the persistent learning state is a gen_u16state
 * (UDEC16 counts plus fp32 group scales, scales frozen at
 * initialization; see genesis/gen_u16train.h). The gen_model held
 * here is transient working storage only, decoded from the state;
 * there is no fp32 master. Each dream computes the SGD candidate in
 * the working arithmetic exactly as learner.c does, quantizes that
 * candidate onto the grid (gen_u16state_apply_update), decodes the
 * candidate state, and validates the decoded candidate against the
 * decoded start under the incumbent acceptance rule. The journal's
 * start and candidate digests are digests of the persistent state;
 * the decoded weights' digests ride in the notes.
 *
 * The update rule is selected at compile time: U16_ARM_STOCH=1
 * builds the stochastic arm (Baseline-U16-S), U16_ARM_STOCH=0 the
 * round-to-nearest-even control (Baseline-U16-R). The stochastic
 * arm's per-dream draw seed is U16_DRAW_SEED_BASE + (dream - 1);
 * the seed, the element identity (whole-model index in family
 * order), and draw algorithm version 1 are the declared draw inputs.
 * The dream path is the threaded-batch path of learner.c at any
 * thread count (per-example gradient slots summed in example order,
 * so the arithmetic is thread-count independent); the protocol pins
 * threads=10, as in Item 4. */
#include "genesis_doom.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "genesis/gen_genesis.h"
#include "genesis/gen_journal.h"
#include "genesis/gen_u16train.h"
#include "gen_internal.h"
#include "pchie_c/pet_emotion_probe.h"

#ifndef U16_ARM_STOCH
#define U16_ARM_STOCH 0
#endif

#define U16_DRAW_SEED_BASE 0x5EED4B01ull

#ifdef _WIN32
#include <windows.h>
#include <direct.h>
#define gd_mkdir(p) _mkdir(p)
#else
#include <pthread.h>
#include <sys/stat.h>
#define gd_mkdir(p) mkdir(p, 0755)
#endif

#define GD_REPLAY_EPISODES 6
#define GD_BATCH_MAX 96
#define GD_GAMMA 0.97f
#define GD_LR 0.02f

typedef struct { int32_t tok[GD_TOKENS]; int32_t tokR[GD_TOKENS]; int action; float ret; } gd_dec_t;
typedef struct { gd_dec_t *d; int n; float total; } gd_ep_t;

struct gd_learner {
    gen_model *m;
    gen_config cfg;
    gen_policy pol;
    gen_trace *trace;
    gen_journal *journal;
    char save_dir[512], journal_path[600], ckpt_path[600];
    int threads;
    gen_rng rng;
    gd_ep_t eps[GD_REPLAY_EPISODES];
    int ep_head, ep_count;
    gd_dec_t *cur; int cur_n;
    int dreams, keeps, rollbacks, aborts, steps;
    float last_pre, last_post;
    float loss_hist[64]; int loss_n;
    float rew_hist[64]; int rew_n;
    const char *last_outcome;
    float prev_stability;
    double train_secs;
    /* parallel scratch: one gradient slot per example */
    float *slot[GD_BATCH_MAX][GEN_FAM_COUNT];
    float slot_loss[GD_BATCH_MAX];
    /* Item 4B: the persistent UDEC16 state and its candidate */
    gen_u16state *state;
    gen_u16state *cand_state;
    gen_model *cm;              /* decoded candidate working storage */
    uint64_t sat_state;         /* counts at the cap in the live state */
    FILE *diag;
    char diag_path[600];
};

static double now_s(void)
{
#ifdef _WIN32
    return (double)GetTickCount64() / 1000.0;
#else
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

/* ---- static-range parallel for, zero mutexes ---- */
typedef void (*par_fn)(void *ctx, int i);
typedef struct { par_fn fn; void *ctx; int lo, hi; } par_part;

#ifdef _WIN32
static DWORD WINAPI par_main(LPVOID p) { par_part *q = (par_part *)p; for (int i = q->lo; i < q->hi; i++) q->fn(q->ctx, i); return 0; }
#else
static void *par_main(void *p) { par_part *q = (par_part *)p; for (int i = q->lo; i < q->hi; i++) q->fn(q->ctx, i); return NULL; }
#endif

static void par_for(int n, int threads, par_fn fn, void *ctx)
{
    par_part parts[GD_THREADS_MAX];
    int t;
    if (threads > GD_THREADS_MAX) threads = GD_THREADS_MAX;
    if (threads > n) threads = n;
    if (threads <= 1 || n <= 1) { for (int i = 0; i < n; i++) fn(ctx, i); return; }
    for (t = 0; t < threads; t++) {
        parts[t].fn = fn; parts[t].ctx = ctx;
        parts[t].lo = (int)((long long)n * t / threads);
        parts[t].hi = (int)((long long)n * (t + 1) / threads);
    }
#ifdef _WIN32
    HANDLE h[GD_THREADS_MAX];
    int started = 0;
    for (t = 1; t < threads; t++) {
        h[t] = CreateThread(NULL, 0, par_main, &parts[t], 0, NULL);
        if (!h[t]) { for (int i = parts[t].lo; i < parts[t].hi; i++) fn(ctx, i); h[t] = NULL; }
        started++;
    }
    (void)started;
    par_main(&parts[0]);
    for (t = 1; t < threads; t++) if (h[t]) { WaitForSingleObject(h[t], INFINITE); CloseHandle(h[t]); }
#else
    pthread_t h[GD_THREADS_MAX];
    int ok[GD_THREADS_MAX];
    for (t = 1; t < threads; t++) ok[t] = pthread_create(&h[t], NULL, par_main, &parts[t]) == 0;
    par_main(&parts[0]);
    for (t = 1; t < threads; t++) {
        if (ok[t]) pthread_join(h[t], NULL);
        else for (int i = parts[t].lo; i < parts[t].hi; i++) fn(ctx, i);
    }
#endif
}

static void utc_now(char out[32])
{
    time_t t = time(NULL);
    struct tm g;
#ifdef _WIN32
    gmtime_s(&g, &t);
#else
    gmtime_r(&t, &g);
#endif
    strftime(out, 32, "%Y-%m-%dT%H:%M:%SZ", &g);
}

static uint64_t u16_count_sat(const gen_u16state *s)
{
    uint64_t n = 0;
    for (int f = 0; f < GEN_FAM_COUNT; f++) {
        size_t cnt = gen_model_family_count(f);
        for (size_t k = 0; k < cnt; k++) {
            int c = gen_u16state_count(s, f, k);
            if (c == GEN_UDEC16_HMAX || c == -GEN_UDEC16_HMAX) n++;
        }
    }
    return n;
}

static uint64_t u16_count_zero_scale(const gen_u16state *s)
{
    uint64_t n = 0;
    for (int f = 0; f < GEN_FAM_COUNT; f++) {
        int ng = gen_u16state_groups(s, f);
        for (int g = 0; g < ng; g++)
            if (!(gen_u16state_scale(s, f, g) > 0.f)) n++;
    }
    return n;
}

gd_learner_t *gd_learner_create(const char *save_dir, int threads, uint64_t seed)
{
    gd_learner_t *L = (gd_learner_t *)calloc(1, sizeof(*L));
    if (!L) return NULL;
    snprintf(L->save_dir, sizeof L->save_dir, "%s", save_dir);
    gd_mkdir(save_dir);
    snprintf(L->journal_path, sizeof L->journal_path, "%s/genesis-doom-journal.txt", save_dir);
    snprintf(L->ckpt_path, sizeof L->ckpt_path, "%s/genesis-doom-weights.gnck", save_dir);
    snprintf(L->diag_path, sizeof L->diag_path, "%s/u16-diagnostics.csv", save_dir);
    L->threads = threads < 1 ? 1 : threads;
    L->m = gen_model_create();
    if (!L->m) { free(L); return NULL; }
    gen_rng_seed(&L->rng, seed);
    gen_model_init(L->m, &L->rng);          /* from scratch, fp32 scratch */
    /* Item 4B: the seeded initialization is quantized onto the grid
     * once; that quantization fixes the group scales for the whole
     * run. The working model is then the decode of the state, and
     * the fp32 initialization itself is discarded. */
    L->state = gen_u16state_create();
    L->cand_state = gen_u16state_create();
    L->cm = gen_model_create();
    if (!L->state || !L->cand_state || !L->cm) {
        gen_u16state_free(L->state);
        gen_u16state_free(L->cand_state);
        gen_model_free(L->cm);
        gen_model_free(L->m);
        free(L);
        return NULL;
    }
    gen_u16state_init_from_model(L->state, L->m);
    gen_u16state_decode(L->state, L->m);
    L->sat_state = u16_count_sat(L->state);
    L->diag = fopen(L->diag_path, "w");
    if (L->diag) {
        fprintf(L->diag, "dream,outcome,loss_val_start,loss_val_cand,loss_train_start,moved_proposed,moved_applied,clamp_events,sat_candidate,sat_state,zero_scale_groups,draw_seed\n");
        fprintf(L->diag, "0,init,0,0,0,0,0,0,0,%llu,%llu,%llu\n",
                (unsigned long long)L->sat_state,
                (unsigned long long)u16_count_zero_scale(L->state),
                (unsigned long long)U16_DRAW_SEED_BASE);
        fflush(L->diag);
    }
    gen_config_init(&L->cfg);
    memset(&L->pol, 0, sizeof L->pol);
    L->pol.freeze_config = GEN_CFG_F2;      /* nothing frozen: train all from scratch */
    for (int f = 0; f < GEN_FAM_COUNT; f++) L->pol.lr[f] = GD_LR;
    L->pol.eps_tol = 0.0f;
    L->pol.grad_norm_bound = 0.0f;
    L->pol.policy_id = "doom-nightmare-dream";
    L->pol.external = 1;
    gen_policy_derive(&L->pol, &L->cfg);
    L->trace = gen_trace_create();
    L->journal = gen_journal_open(L->journal_path);
    L->cur = (gd_dec_t *)calloc(GD_MAX_EP_DECISIONS, sizeof(gd_dec_t));
    for (int i = 0; i < GD_REPLAY_EPISODES; i++)
        L->eps[i].d = (gd_dec_t *)calloc(GD_MAX_EP_DECISIONS, sizeof(gd_dec_t));
    for (int i = 0; i < GD_BATCH_MAX; i++)
        for (int f = 0; f < GEN_FAM_COUNT; f++)
            L->slot[i][f] = (float *)calloc(gen_model_family_count(f), sizeof(float));
    L->last_outcome = "-";
    return L;
}

void gd_learner_free(gd_learner_t *L)
{
    if (!L) return;
    if (L->journal) gen_journal_close(L->journal);
    if (L->diag) fclose(L->diag);
    gen_u16state_free(L->state);
    gen_u16state_free(L->cand_state);
    gen_model_free(L->cm);
    gen_model_free(L->m);
    gen_trace_free(L->trace);
    free(L->cur);
    for (int i = 0; i < GD_REPLAY_EPISODES; i++) free(L->eps[i].d);
    for (int i = 0; i < GD_BATCH_MAX; i++)
        for (int f = 0; f < GEN_FAM_COUNT; f++) free(L->slot[i][f]);
    free(L);
}

static void make_example(const gd_dec_t *d, gen_example *ex)
{
    ex->x = d->tok; ex->T = GD_TOKENS; ex->xL = d->tok; ex->xR = d->tokR; ex->target = d->action;
}

/* ---- affect: numeric indices -> a distribution over the 34 PCHIE categories ---- */
static const int CAT_POS[] = {18, 23, 25, 26, 29, 33};           /* Excitement Joy Pride Relief Satisfaction Triumph */
static const int CAT_NEG[] = {4, 5, 13, 19, 21, 28};             /* Anger Anxiety Disappointment Fear Horror Sadness */
static const int CAT_NEU[] = {8, 9, 10, 22};                     /* Boredom Calmness Confusion Interest */

static void fill_affect(gd_learner_t *L, gd_status_t *st)
{
    double lp[34]; uint32_t ids[34];
    double w[34]; double z = 0.0, mass;
    float v = 2.0f * st->idx_reward - 1.0f;          /* reward valence -1..1 */
    float conf = st->confidence;
    float agree = st->hemi_agree;
    mass = 0.05 + 0.90 * (double)conf;                /* evidence mass grows with action confidence */
    for (int c = 0; c < 34; c++) w[c] = 0.0;
    for (int k = 0; k < 6; k++) w[CAT_POS[k]] = v > 0 ? 0.2 + v : 0.05;
    for (int k = 0; k < 6; k++) w[CAT_NEG[k]] = v < 0 ? 0.2 - v : 0.05;
    for (int k = 0; k < 4; k++) w[CAT_NEU[k]] = 0.3 * (1.0 - fabs(v)) + 0.05;
    w[9] += 0.5 * st->stability;                     /* Calmness tracks stability */
    for (int c = 0; c < 34; c++) z += w[c];
    for (int c = 0; c < 34; c++) {
        double p = z > 0 ? mass * w[c] / z : 0.0;
        lp[c] = p > 0 ? log(p) : -INFINITY;
        ids[c] = (uint32_t)c;
    }
    pchie_pet_emotion_probe_result pr;
    memset(&pr, 0, sizeof pr);
    if (pchie_pet_emotion_probe(lp, ids, &pr)) {
        st->probe_determined = pr.determined;
        st->probe_coverage = pr.coverage;
        st->probe_top = pr.top;
        memcpy(st->probe_rel, pr.relative_affinity, 34);
        memcpy(st->probe_abs, pr.absolute_probability, 34);
    }
    st->stability = 0.35f * conf + 0.25f * (agree > 0 ? agree : 0) + 0.25f * st->idx_calm + 0.15f * st->idx_reward;
    st->stability_trend = st->stability - L->prev_stability;
    L->prev_stability = st->stability;
    if (st->doom.dead) st->affect = "DOWN (dead)";
    else if (st->doom.health < 30 || st->doom.damagecount > 0) st->affect = v < 0 ? "STRAINED" : "HURT";
    else if (v > 0.25f && conf > 0.3f) st->affect = "ENGAGED";
    else if (st->stability > 0.6f) st->affect = "STEADY";
    else st->affect = "UNCERTAIN";
}

static float clampf(float x) { return x < 0 ? 0 : (x > 1 ? 1 : x); }

int gd_learner_act(gd_learner_t *L, const int32_t tok[GD_TOKENS], gd_status_t *st, int explore)
{
    gd_dec_t d; gen_example ex; gen_forward_result res;
    float mx = -1e30f, sum = 0.f;
    int best = 0;
    memcpy(d.tok, tok, sizeof d.tok);
    for (int i = 0; i < GD_TOKENS; i++) d.tokR[i] = tok[GD_TOKENS - 1 - i];
    d.action = 0;
    make_example(&d, &ex);
    gen_forward(L->m, &L->cfg, &ex, &res, NULL, NULL, NULL);
    gen_trace_forward(L->m, &L->cfg, &ex, L->trace);
    for (int a = 0; a < GD_NACTIONS; a++) if (res.logits[a] > mx) mx = res.logits[a];
    for (int a = 0; a < GD_NACTIONS; a++) { st->probs[a] = expf(res.logits[a] - mx); sum += st->probs[a]; }
    for (int a = 0; a < GD_NACTIONS; a++) { st->probs[a] /= sum; if (st->probs[a] > st->probs[best]) best = a; }
    st->action = best;
    st->confidence = st->probs[best];
    if (explore) {
        /* epsilon exploration, decaying with dreams; sampled from the policy otherwise */
        float eps = 0.6f / (1.0f + 0.15f * (float)L->dreams);
        float u = gen_rng_uniform(&L->rng);
        if (u < eps) st->action = (int)(gen_rng_uniform(&L->rng) * GD_NACTIONS) % GD_NACTIONS;
        else {
            float r = gen_rng_uniform(&L->rng), acc = 0;
            for (int a = 0; a < GD_NACTIONS; a++) { acc += st->probs[a]; if (r <= acc) { st->action = a; break; } }
        }
    }
    /* hemisphere agreement: cosine between left and right final-cycle block outputs */
    {
        double dot = 0, na = 0, nb = 0;
        for (int b = 0; b < GEN_NB; b++)
            for (int k = 0; k < GEN_D; k++) {
                double l = L->trace->v[GEN_CYCLES - 1][0][b][k], r = L->trace->v[GEN_CYCLES - 1][1][b][k];
                dot += l * r; na += l * l; nb += r * r;
            }
        st->hemi_agree = (na > 0 && nb > 0) ? (float)(dot / sqrt(na * nb)) : 0.f;
    }
    st->idx_conf = st->confidence;
    st->idx_agree = clampf(0.5f + 0.5f * st->hemi_agree);
    st->step = L->steps;
    L->steps++;
    return st->action;
}

void gd_learner_record(gd_learner_t *L, const int32_t tok[GD_TOKENS], int action, float reward)
{
    if (L->cur_n >= GD_MAX_EP_DECISIONS) return;
    gd_dec_t *d = &L->cur[L->cur_n++];
    memcpy(d->tok, tok, sizeof d->tok);
    for (int i = 0; i < GD_TOKENS; i++) d->tokR[i] = tok[GD_TOKENS - 1 - i];
    d->action = action;
    d->ret = reward; /* replaced by discounted return at episode end */
}

static void push_hist(float *h, int *n, float v)
{
    if (*n < 64) h[(*n)++] = v;
    else { memmove(h, h + 1, 63 * sizeof(float)); h[63] = v; }
}

/* ---- threaded batch gradient ---- */
typedef struct { gd_learner_t *L; const gen_example *b; } grad_ctx;
static void grad_one(void *c, int i)
{
    grad_ctx *g = (grad_ctx *)c;
    gd_learner_t *L = g->L;
    L->slot_loss[i] = gen_batch_grad(L->m, &L->cfg, &g->b[i], 1, L->slot[i]);
}
typedef struct { gd_learner_t *L; const gen_example *b; gen_model *m; } loss_ctx;
static void loss_one(void *c, int i)
{
    loss_ctx *g = (loss_ctx *)c;
    gen_forward_result r;
    gen_forward(g->m, &g->L->cfg, &g->b[i], &r, NULL, NULL, NULL);
    g->L->slot_loss[i] = r.loss;
}

static float threaded_batch_loss(gd_learner_t *L, gen_model *m, const gen_example *b, int n)
{
    loss_ctx g = {L, b, m};
    double s = 0;
    par_for(n, L->threads, loss_one, &g);
    for (int i = 0; i < n; i++) s += L->slot_loss[i];
    return (float)(s / n);
}

/* One dream = one learn transaction, on the grid. The gradient and
 * the SGD candidate are formed in the working arithmetic exactly as
 * in learner.c's threaded path; the candidate is then quantized onto
 * the grid, decoded, and validated in its decoded form. Returns 1
 * KEEP, 0 ROLLBACK, -1 ABORT. */
static int run_dream(gd_learner_t *L, const gen_example *tr, int ntr, const gen_example *va, int nva)
{
    char txn[48], when[32], startd[65], candd[65], dec_start[65], dec_cand[65];
    float *grads[GEN_FAM_COUNT];
    gen_model *fcand;
    float vstart, vpost, tloss = 0;
    int accepted;
    gen_u16_diag diag;
    uint64_t seed;
    L->dreams++;
    seed = U16_DRAW_SEED_BASE + (uint64_t)(L->dreams - 1);
    snprintf(txn, sizeof txn, "doom-dream-%04d", L->dreams);
    utc_now(when);
    gen_u16state_digest(L->state, startd);
    gen_model_digest(L->m, -1, dec_start);
    for (int f = 0; f < GEN_FAM_COUNT; f++) grads[f] = (float *)calloc(gen_model_family_count(f), sizeof(float));
    {
        grad_ctx g = {L, tr};
        par_for(ntr, L->threads, grad_one, &g);
        for (int i = 0; i < ntr; i++) {
            tloss += L->slot_loss[i];
            for (int f = 0; f < GEN_FAM_COUNT; f++) {
                size_t cnt = gen_model_family_count(f);
                for (size_t k = 0; k < cnt; k++) grads[f][k] += L->slot[i][f][k];
            }
        }
        for (int f = 0; f < GEN_FAM_COUNT; f++) {
            size_t cnt = gen_model_family_count(f);
            for (size_t k = 0; k < cnt; k++) grads[f][k] /= (float)ntr;
        }
        tloss /= (float)ntr;
    }
    {
        gen_opt opt;
        gen_opt_init(&opt, L->pol.trainable, L->pol.lr);
        fcand = gen_model_create();
        gen_opt_candidate(L->m, &opt, grads, fcand);
    }
    /* The single rounding point of the transaction: the working
     * candidate is quantized onto the grid under this arm's rule. */
    gen_u16state_apply_update(L->state, fcand,
                              U16_ARM_STOCH ? GEN_U16_STOCH : GEN_U16_RNE,
                              seed, L->cand_state, &diag);
    gen_model_free(fcand);
    gen_u16state_decode(L->cand_state, L->cm);
    gen_u16state_digest(L->cand_state, candd);
    gen_model_digest(L->cm, -1, dec_cand);
    vstart = threaded_batch_loss(L, L->m, va, nva);
    vpost = threaded_batch_loss(L, L->cm, va, nva);
    accepted = isfinite(vstart) && isfinite(vpost) && vpost <= vstart + L->pol.eps_tol;
    if (L->journal) {
        gen_journal_record rec;
        char lpre[32], lpost[32], notes[2048];
        snprintf(lpre, sizeof lpre, "%.6f", (double)vstart);
        snprintf(lpost, sizeof lpost, "%.6f", (double)vpost);
        snprintf(notes, sizeof notes,
                 "freeze=F%d;adapter_trainable=%d;start=%s;"
                 "accept_rule=L_val(cand)<=L_val(start)+eps_tol;"
                 "loss_val_start=%.6f;loss_val_cand=%.6f;eps_tol=%.6g;loss_train_start=%.6f;"
                 "doom_dream;threads=%d;train_n=%d;val_n=%d;"
                 "u16_arm=%s;u16_scales=frozen-at-init;u16_draw_seed=%llu;u16_draw_version=1;"
                 "dec_start=%s;dec_cand=%s;moved=%llu;clamp=%llu;sat_cand=%llu",
                 L->pol.freeze_config, L->cfg.adapter_trainable_in_f1, startd,
                 (double)vstart, (double)vpost, (double)L->pol.eps_tol, (double)tloss,
                 L->threads, ntr, nva,
                 U16_ARM_STOCH ? "S" : "R",
                 (unsigned long long)seed, dec_start, dec_cand,
                 (unsigned long long)diag.proposed_moved,
                 (unsigned long long)diag.clamp_events,
                 (unsigned long long)diag.sat_candidate);
        memset(&rec, 0, sizeof rec);
        rec.txn = txn; rec.when = when; rec.kind = "learn"; rec.policy = L->pol.policy_id;
        rec.grader = "acceptance-rule"; rec.batch = "doom-nightmare-replay"; rec.start = startd;
        rec.candidate = candd; rec.update = "fams=LRCWAM;opt=sgd;grid=udec16"; rec.loss_pre = lpre; rec.loss_post = lpost;
        rec.shift = "-"; rec.gates = "threaded-batch"; rec.outcome = accepted ? "accepted" : "rolled-back";
        rec.notes = notes;
        gen_journal_append(L->journal, &rec);
    }
    L->last_pre = vstart; L->last_post = vpost;
    if (accepted) {
        gen_u16state_copy(L->state, L->cand_state);
        L->sat_state = diag.sat_candidate;
        for (int f = 0; f < GEN_FAM_COUNT; f++)
            memcpy(gen_model_params(L->m, f), gen_model_params_const(L->cm, f), gen_model_family_count(f) * sizeof(float));
        L->keeps++; L->last_outcome = "KEEP";
    } else { L->rollbacks++; L->last_outcome = "ROLLBACK"; }
    if (L->diag) {
        fprintf(L->diag, "%d,%s,%.6f,%.6f,%.6f,%llu,%llu,%llu,%llu,%llu,%llu,%llu\n",
                L->dreams, accepted ? "KEEP" : "ROLLBACK",
                (double)vstart, (double)vpost, (double)tloss,
                (unsigned long long)diag.proposed_moved,
                (unsigned long long)(accepted ? diag.proposed_moved : 0),
                (unsigned long long)diag.clamp_events,
                (unsigned long long)diag.sat_candidate,
                (unsigned long long)L->sat_state,
                (unsigned long long)diag.zero_scale_groups,
                (unsigned long long)seed);
        fflush(L->diag);
    }
    for (int f = 0; f < GEN_FAM_COUNT; f++) free(grads[f]);
    return accepted;
}

void gd_learner_dream(gd_learner_t *L, gd_status_t *st, float episode_reward)
{
    gd_ep_t *e = &L->eps[L->ep_head];
    double t0 = now_s();
    int n = L->cur_n;
    /* discounted returns */
    float g = 0;
    for (int i = n - 1; i >= 0; i--) { g = L->cur[i].ret + GD_GAMMA * g; L->cur[i].ret = g; }
    memcpy(e->d, L->cur, (size_t)n * sizeof(gd_dec_t));
    e->n = n; e->total = episode_reward;
    L->ep_head = (L->ep_head + 1) % GD_REPLAY_EPISODES;
    if (L->ep_count < GD_REPLAY_EPISODES) L->ep_count++;
    L->cur_n = 0;
    push_hist(L->rew_hist, &L->rew_n, episode_reward);

    /* gather decisions, compute return threshold = mean return */
    {
        static gd_dec_t pool[GD_REPLAY_EPISODES * GD_MAX_EP_DECISIONS];
        int np = 0;
        double mean = 0;
        for (int k = 0; k < L->ep_count; k++)
            for (int i = 0; i < L->eps[k].n; i++) { pool[np] = L->eps[k].d[i]; mean += pool[np].ret; np++; }
        if (np >= 8) {
            static int idx[GD_REPLAY_EPISODES * GD_MAX_EP_DECISIONS];
            int ns = 0;
            mean /= np;
            for (int i = 0; i < np; i++) if (pool[i].ret > mean) idx[ns++] = i;
            /* deterministic shuffle */
            for (int i = ns - 1; i > 0; i--) {
                int j = (int)(gen_rng_next(&L->rng) % (uint64_t)(i + 1));
                int t = idx[i]; idx[i] = idx[j]; idx[j] = t;
            }
            if (ns >= 8) {
                gen_example tr[GD_BATCH_MAX], va[GD_BATCH_MAX];
                int nva = ns / 4; if (nva > GD_BATCH_MAX / 2) nva = GD_BATCH_MAX / 2; if (nva < 2) nva = 2;
                int ntr = ns - nva; if (ntr > GD_BATCH_MAX) ntr = GD_BATCH_MAX;
                if (nva > GD_BATCH_MAX) nva = GD_BATCH_MAX;
                for (int i = 0; i < ntr; i++) make_example(&pool[idx[i]], &tr[i]);
                for (int i = 0; i < nva; i++) make_example(&pool[idx[ntr % ns == 0 ? i : (ntr + i) % ns]], &va[i]);
                run_dream(L, tr, ntr, va, nva);
                push_hist(L->loss_hist, &L->loss_n, L->last_post);
            }
        }
    }
    L->train_secs += now_s() - t0;
    /* The per-dream checkpoint is the native state itself, written
     * in the GNCK2 layout under the incumbent's checkpoint filename
     * (readers dispatch on the magic). No fp32 form is saved. */
    gen_u16state_save(L->state, NULL, 0, L->ckpt_path);
    gd_learner_status(L, st);
}

void gd_learner_status(gd_learner_t *L, gd_status_t *st)
{
    st->dreams = L->dreams; st->keeps = L->keeps; st->rollbacks = L->rollbacks; st->aborts = L->aborts;
    st->last_loss_pre = L->last_pre; st->last_loss_post = L->last_post;
    memcpy(st->loss_hist, L->loss_hist, sizeof L->loss_hist); st->loss_hist_n = L->loss_n;
    memcpy(st->reward_hist, L->rew_hist, sizeof L->rew_hist); st->reward_hist_n = L->rew_n;
    st->last_outcome = L->last_outcome;
    st->params = gen_model_total_count();
    if (L->journal) gen_journal_head(L->journal, st->journal_head);
    gen_model_digest(L->m, -1, st->weights_digest);
    /* reward index: recent episode reward vs best so far */
    {
        float best = -1e30f, recent = 0;
        for (int i = 0; i < L->rew_n; i++) if (L->rew_hist[i] > best) best = L->rew_hist[i];
        if (L->rew_n) recent = L->rew_hist[L->rew_n - 1];
        st->idx_reward = (L->rew_n && best > 0) ? clampf(0.5f + 0.5f * recent / best) : 0.5f;
    }
    st->idx_calm = clampf((float)st->doom.health / 100.f);
    fill_affect(L, st);
}

int gd_learner_verify_journal(gd_learner_t *L) { return gen_journal_verify_file(L->journal_path); }
const char *gd_learner_journal_path(gd_learner_t *L) { return L->journal_path; }
double gd_learner_train_seconds(gd_learner_t *L) { return L->train_secs; }
