/* learner.c - Project Marine M5 learner on Mjolnir Genesis.
 *
 * M5.1 Evaluation Integrity:
 * - Stale cached_parent_comp removed completely.
 * - Parent and candidate are evaluated contemporaneously on matched seed sets,
 *   asserting 100% initial-state digest parity per seed.
 * - Supports configurable eps_comp (default 0.05) and greedy/stochastic eval.
 *
 * M5.4 Telemetry & Rollback State Classification:
 * - Rollback-managed training state (restored byte-for-byte on ROLLBACK/ABORT):
 *     * Model weights (L->m - never mutated in-place; cand freed on rollback)
 *     * M3 running baseline (has_baseline, return_baseline, return_std, return_count)
 * - Persistent experience state (intentionally preserved across rollbacks):
 *     * Replay buffer (L->eps[], L->ep_head, L->ep_count)
 *     * Exploration RNG (L->rng)
 * - rolling_ep_comp tracks actual gameplay ep_comp EMA strictly and is never
 *   blended with parent_eval_comp on rollback. */
#include "genesis_doom.h"
#include "handhold.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "genesis/gen_genesis.h"
#include "genesis/gen_journal.h"
#include "gen_internal.h"
#include "pchie_c/pet_emotion_probe.h"

#ifdef _WIN32
#include <windows.h>
#include <direct.h>
#define gd_mkdir(p) _mkdir(p)
#else
#include <pthread.h>
#include <sys/stat.h>
#include <dirent.h>
#define gd_mkdir(p) mkdir(p, 0755)
#endif

#define GD_REPLAY_EPISODES 6
#define GD_BATCH_MAX 96
#define GD_GAMMA 0.97f
#define GD_LR 0.02f

typedef struct {
    int32_t tok[GD_TOKENS];
    int32_t tokR[GD_TOKENS];
    int action;
    uint32_t goal_id;
    float hemi_conf;
    float imm_reward;
    float ret;
    float adv;
    uint8_t goal_done;
    uint8_t terminal;
    float legacy_reward;     /* M7: legacy (M6) step reward, RNG-parity shadow only */
    float legacy_ret;
    float legacy_adv;
} gd_dec_t;

typedef struct { gd_dec_t *d; int n; float total; } gd_ep_t;

struct gd_learner {
    gen_model *m;
    gen_config cfg;
    gen_policy pol;
    gen_trace *trace;
    gen_journal *journal;
    char save_dir[512], journal_path[600], ckpt_path[600];
    int threads;
    gen_rng rng;              /* Persistent experience state */
    gd_arm_t arm;
    wander_arm_t warm;
    float temp;
    float eps_comp;
    gd_comp_eval_fn eval_fn;
    void *eval_ctx;

    gd_ep_t eps[GD_REPLAY_EPISODES]; /* Persistent experience state */
    int ep_head, ep_count;
    gd_dec_t *cur; int cur_n;
    int dreams, keeps, rollbacks, aborts, steps;
    float last_pre, last_post;
    float loss_hist[64]; int loss_n;
    float rew_hist[64]; int rew_n;
    const char *last_outcome;
    float prev_stability;
    double train_secs;
    int learn_enabled;
    const char *dream_reason;

    /* Rollback-managed M3 running baseline state */
    int has_baseline;
    float return_baseline;
    float return_std;
    uint32_t return_count;

    /* M5.4 separated competency telemetry (zero stale parent cache) */
    float ep_comp;
    float rolling_ep_comp;
    int ep_comp_count;
    float parent_eval_comp;
    float cand_eval_comp;
    float eval_delta;
    int eval_digest_mismatches;
    m6_config_t m6_cfg;

    /* M7 intrinsic recalibration: shadow legacy (M6) reward accounting so the
     * dream-pool shuffle draws from L->rng exactly as many values as M6 would,
     * keeping the exploration RNG stream (and thus trajectories) M6-identical. */
    int legacy_parity;
    int lg_has_baseline;
    float lg_baseline, lg_std;
    uint32_t lg_count;

    /* M7 held-out evaluation hook (NULL = OFF) */
    gd_heldout_eval_fn heldout_fn;
    void *heldout_ctx;

    /* M7 hand-hold demonstrations (NULL/0 = OFF; OFF path is untouched) */
    const void *hh_steps;
    int hh_n;
    float hh_mix;
    uint64_t hh_rng;
    long hh_batch_samples;
    long hh_batch_total;

    /* M8 */
    float dream_lr;             /* --dream-lr (default GD_LR = 0.02) */
    int action_mask_9;          /* M8-P1: --action-mask-9 (0 = 128-class, 1 = 9-action masked) */
    int elig_mask_adv;          /* M8-P1: --elig-mask-adv (0 = legacy clamp 0.20, 1 = adv > 0 mask) */
    double last_weight_delta_l2;/* L2 displacement of the last dream candidate from its parent */
    long hh_review_steps;       /* demo steps processed by the last sequential hand-hold review */
    int hh_review_windows;      /* sequential windows used by the last review */
    long hh_review_steps_total;
    char cand_save_path[700];   /* M8 hand-hold watch: save each dream candidate here (even on ROLLBACK) */
    int cand_saved;

    /* M8 extended dream research (all OFF unless an extended-dream flag is given) */
    int xd_on;                  /* telemetry enabled */
    int xd_chrono;              /* 1 = chronological replay of the latest episode (d60/d120/coverage) */
    double xd_coverage;         /* fraction of the latest episode reviewed, from step 0 */
    int xd_target_ms;
    int xd_opt_steps;           /* 0 = one chronological pass */
    int xd_archive_max;
    int xd_archive_next;
    gd_dream_telemetry_t xd;
    char xd_prev_rej_cand[65], xd_prev_rej_parent[65];
    long xd_prev_rej_dream;
    double xd_t_dream0, xd_prep_s, xd_opt_s, xd_eval_s;
    int xd_pool_n, xd_train_n, xd_val_n;
    int xd_latest_n, xd_buffer_total;

    /* parallel scratch: one gradient slot per example (zero mutexes) */
    float *slot[GD_BATCH_MAX][GEN_FAM_COUNT];
    float slot_loss[GD_BATCH_MAX];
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

static float clampf(float x) { return x < 0.f ? 0.f : (x > 1.f ? 1.f : x); }
static float clamp_rng(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }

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
    for (t = 1; t < threads; t++) {
        h[t] = CreateThread(NULL, 0, par_main, &parts[t], 0, NULL);
        if (!h[t]) { for (int i = parts[t].lo; i < parts[t].hi; i++) fn(ctx, i); h[t] = NULL; }
    }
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

const char *gd_arm_name(gd_arm_t arm)
{
    static const char *const names[5] = { "m0", "m1", "m2", "m3", "m4" };
    return (arm >= 0 && arm < 5) ? names[arm] : "m4";
}

gd_learner_t *gd_learner_create(const char *save_dir, int threads, uint64_t seed)
{
    gd_learner_t *L = (gd_learner_t *)calloc(1, sizeof(*L));
    if (!L) return NULL;
    snprintf(L->save_dir, sizeof L->save_dir, "%s", save_dir);
    gd_mkdir(save_dir);
    snprintf(L->journal_path, sizeof L->journal_path, "%s/genesis-doom-journal.txt", save_dir);
    snprintf(L->ckpt_path, sizeof L->ckpt_path, "%s/genesis-doom-weights.gnck", save_dir);
    L->threads = threads < 1 ? 1 : threads;
    L->arm = GD_ARM_M4;
    L->warm = WANDER_ARM_W4;
    L->temp = 1.0f;
    L->eps_comp = 0.05f;
    L->m = gen_model_create();
    if (!L->m) { free(L); return NULL; }
    gen_rng_seed(&L->rng, seed);
    gen_model_init(L->m, &L->rng);
    gen_config_init(&L->cfg);
    memset(&L->pol, 0, sizeof L->pol);
    L->pol.freeze_config = GEN_CFG_F2;
    for (int f = 0; f < GEN_FAM_COUNT; f++) L->pol.lr[f] = GD_LR;
    L->dream_lr = GD_LR;
    L->pol.eps_tol = 0.0f;
    L->pol.grad_norm_bound = 0.0f;
    L->pol.policy_id = "project-marine-m5-dream";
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
    L->learn_enabled = 1;
    m6_config_init_default(&L->m6_cfg);
    L->dream_reason = "-";
    L->return_std = 1.0f;
    return L;
}

void gd_learner_configure(gd_learner_t *L, gd_arm_t arm, wander_arm_t warm, float temp)
{
    L->arm = arm;
    L->warm = warm;
    L->temp = temp > 0.05f ? temp : 1.0f;
}

void gd_learner_set_eps_comp(gd_learner_t *L, float eps_comp)
{
    L->eps_comp = eps_comp >= 0.0f ? eps_comp : 0.05f;
}

void gd_learner_set_eval(gd_learner_t *L, gd_comp_eval_fn fn, void *ctx)
{
    L->eval_fn = fn;
    L->eval_ctx = ctx;
}

void gd_learner_set_m6_config(gd_learner_t *L, const m6_config_t *cfg)
{
    if (!L) return;
    if (cfg) L->m6_cfg = *cfg;
    else m6_config_init_default(&L->m6_cfg);
}

/* Crash-safe checkpoint write: write <path>.tmp, then replace <path> in one step,
 * so an interrupted save never leaves a truncated genesis-doom-weights.gnck.
 * Windows rename() fails when the destination exists, so use MoveFileEx there. */
static int gd_checkpoint_save_atomic(const gen_model *m, const void *meta, size_t meta_len, const char *dst)
{
    char tmp[640];
    int n = snprintf(tmp, sizeof tmp, "%s.tmp", dst);
    if (n < 0 || (size_t)n >= sizeof tmp) return gen_checkpoint_save(m, meta, meta_len, dst);
    if (gen_checkpoint_save(m, meta, meta_len, tmp) != 0) { remove(tmp); return -1; }
#ifdef _WIN32
    if (!MoveFileExA(tmp, dst, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) { remove(tmp); return -1; }
#else
    if (rename(tmp, dst) != 0) { remove(tmp); return -1; }
#endif
    return 0;
}

int gd_learner_save_weights(gd_learner_t *L, const char *path)
{
    if (!L) return -1;
    const char *dst = (path && path[0]) ? path : L->ckpt_path;
    m6_ckpt_meta_t meta;
    meta.magic              = M6_CKPT_MAGIC;
    meta.obs_schema_version = (L->m6_cfg.flags != 0u) ? M6_OBS_SCHEMA_VERSION : 5u;
    meta.feature_flags      = L->m6_cfg.flags;
    meta.token_dim          = GD_TOKENS;
    meta.sensory_cfg_hash   = m6_hash_sensory_config(&L->m6_cfg);
    meta.reward_cfg_hash    = m6_hash_reward_config(&L->m6_cfg);
    return gd_checkpoint_save_atomic(L->m, &meta, sizeof(meta), dst);
}

int gd_learner_load_weights_checked(gd_learner_t *L, const char *path,
                                    int strict_schema, m6_ckpt_meta_t *out_meta)
{
    m6_ckpt_meta_t meta;
    size_t extra_len = 0;
    memset(&meta, 0, sizeof(meta));
    int rc = gen_checkpoint_load(L->m, &meta, sizeof(meta), &extra_len, path);
    if (rc != 0) return rc;

    if (extra_len == 0u) {
        /* Legacy M5 checkpoint (no extra payload): compatible for warm-start (token_dim=32) */
        meta.magic              = M6_CKPT_MAGIC;
        meta.obs_schema_version = 5u;
        meta.feature_flags      = 0u;
        meta.token_dim          = GD_TOKENS;
        meta.sensory_cfg_hash   = 0ULL;
        meta.reward_cfg_hash    = 0ULL;
        if (strict_schema && L->m6_cfg.flags != 0u) {
            if (out_meta) *out_meta = meta;
            return -2; /* strict schema mismatch: M5 checkpoint loaded into M6-enabled config */
        }
        if (out_meta) *out_meta = meta;
        return 0;
    }

    if (extra_len != sizeof(m6_ckpt_meta_t) || meta.magic != M6_CKPT_MAGIC) {
        return -3; /* unrecognized or corrupt checkpoint metadata */
    }
    if (meta.token_dim != GD_TOKENS) {
        if (out_meta) *out_meta = meta;
        return -4; /* incompatible model token dimension */
    }
    if (strict_schema) {
        uint32_t exp_ver = (L->m6_cfg.flags != 0u) ? M6_OBS_SCHEMA_VERSION : 5u;
        uint64_t exp_sh  = m6_hash_sensory_config(&L->m6_cfg);
        if (meta.obs_schema_version != exp_ver || meta.sensory_cfg_hash != exp_sh) {
            if (out_meta) *out_meta = meta;
            return -2; /* strict sensory schema/config mismatch */
        }
    }
    if (out_meta) *out_meta = meta;
    return 0;
}

int gd_learner_load_weights(gd_learner_t *L, const char *path)
{
    return gd_learner_load_weights_checked(L, path, 0, NULL);
}

void gd_learner_set_learn(gd_learner_t *L, int enabled) { L->learn_enabled = enabled; }
const char *gd_learner_dream_reason(gd_learner_t *L) { return L->dream_reason; }

const void *gd_learner_model_handle(const gd_learner_t *L) { return L ? (const void *)L->m : NULL; }

void gd_learner_baseline_state(const gd_learner_t *L, int *has_base, float *mean, float *std, uint32_t *count)
{
    if (!L) return;
    if (has_base) *has_base = L->has_baseline;
    if (mean) *mean = L->return_baseline;
    if (std) *std = L->return_std;
    if (count) *count = L->return_count;
}

void gd_learner_free(gd_learner_t *L)
{
    if (!L) return;
    if (L->journal) gen_journal_close(L->journal);
    gen_model_free(L->m);
    gen_trace_free(L->trace);
    free(L->cur);
    for (int i = 0; i < GD_REPLAY_EPISODES; i++) free(L->eps[i].d);
    for (int i = 0; i < GD_BATCH_MAX; i++)
        for (int f = 0; f < GEN_FAM_COUNT; f++) free(L->slot[i][f]);
    free(L);
}

static void build_right_tokens(gd_arm_t arm, const int32_t tok[GD_TOKENS], int32_t tokR[GD_TOKENS])
{
    if (arm >= GD_ARM_M2) {
        for (int i = 0; i < 27; i++) tokR[i] = tok[26 - i];
        for (int i = 27; i < GD_TOKENS; i++) tokR[i] = tok[i];
    } else {
        for (int i = 0; i < GD_TOKENS; i++) tokR[i] = tok[GD_TOKENS - 1 - i];
    }
}

static void make_example(const gd_dec_t *d, gen_example *ex)
{
    ex->x = d->tok; ex->T = GD_TOKENS; ex->xL = d->tok; ex->xR = d->tokR; ex->target = d->action;
}

/* M8 mood telemetry: distinct per-mood affinities from live learner/game telemetry.
 * Telemetry only: reads status fields and never touches policy, gradients, rewards or evals.
 * Indices follow the PCHIE 34-emotion order (render.c EMO[]). */
static double mood_cl(double x) { return x < 0 ? 0 : (x > 1 ? 1 : x); }

static void fill_affect(gd_learner_t *L, gd_status_t *st)
{
    double lp[34]; uint32_t ids[34];
    double w[34]; double z = 0.0, mass;
    float v = 2.0f * st->idx_reward - 1.0f;
    float conf = st->confidence;
    float agree = st->hemi_agree;
    const gd_ep_stats_t *e = &st->ep;
    const wander_state_t *wd = &st->wander;
    const goal_state_t *g = &st->goal;
    double hp = mood_cl(st->doom.health / 100.0);
    double hurt = st->doom.damagecount > 0 ? mood_cl(st->doom.damagecount / 16.0) : 0.0;
    double dead = st->doom.dead ? 1.0 : 0.0;
    double lowhp = 1.0 - hp;
    double nov = mood_cl(wd->novelty), cur = mood_cl(wd->curiosity), rep = mood_cl(wd->repetition);
    double stag = mood_cl(wd->stagnation_ticks / 30.0);
    double prog = mood_cl(wd->progress);
    double H = 0.0;
    for (int i = 0; i < GD_NACTIONS; i++) if (st->probs[i] > 1e-9f) H -= st->probs[i] * log(st->probs[i]);
    double ent = mood_cl(H / log((double)GD_NACTIONS));
    double unc = mood_cl(0.5 * (1.0 - conf) + 0.5 * ent);
    double kills = mood_cl(st->doom.kills / 4.0);
    double hit = e->shots_fired > 0 ? mood_cl((double)e->shots_hit / e->shots_fired) : 0.0;
    double combat = mood_cl(0.5 * kills + 0.5 * mood_cl(e->damage_dealt / 200.0));
    double keys = mood_cl(e->keys_acquired / 2.0);
    double doors = mood_cl(e->doors_opened / 3.0);
    double picks = mood_cl(e->pickups_beneficial / 4.0);
    double areas = mood_cl(e->unique_areas / 12.0);
    double goals = mood_cl(g->goals_completed / 6.0);
    double aband = (g->goals_completed + g->goals_abandoned) > 0
        ? (double)g->goals_abandoned / (g->goals_completed + g->goals_abandoned) : 0.0;
    double done = e->completed ? 1.0 : 0.0;
    double rw = mood_cl(st->idx_reward);
    double keep = (st->last_outcome && !strcmp(st->last_outcome, "KEEP")) ? 1.0 : 0.0;
    double rb = (st->last_outcome && !strcmp(st->last_outcome, "ROLLBACK")) ? 1.0 : 0.0;
    double recover = wd->mode == 5u ? 1.0 : 0.0; /* WANDER_RECOVER */
    double calm = mood_cl(0.5 * hp + 0.3 * (1.0 - hurt) + 0.2 * (agree > 0 ? agree : 0));
    double ammo_low = (st->doom.ammo >= 0 && st->doom.ammo < 10) ? 1.0 - st->doom.ammo / 10.0 : 0.0;
    double fired = mood_cl(e->shots_fired / 40.0);
    mass = 0.05 + 0.90 * (double)conf;
    for (int c = 0; c < 34; c++) w[c] = 0.004;           /* tiny baseline for every channel */
    /* social / romantic / autobiographical moods: not applicable to CARL, stay at baseline */
    w[0] = w[1] = w[11] = w[15] = w[17] = w[20] = w[24] = w[27] = w[30] = w[32] = 0.003;
    /* exploration / novelty */
    w[22] = 0.08 + 0.55 * nov + 0.20 * cur + 0.10 * areas;                 /* Interest */
    w[6]  = 0.04 + 0.50 * nov * nov + 0.35 * areas * nov + 0.15 * done;    /* Awe */
    w[18] = 0.06 + 0.35 * cur + 0.25 * nov * prog + 0.20 * combat + 0.15 * rw; /* Excitement */
    w[16] = 0.03 + 0.40 * nov * (1.0 - rep) * (1.0 - stag) + 0.20 * doors; /* Entrancement */
    w[31] = 0.03 + 0.45 * hurt * (1.0 - dead) + 0.30 * nov * cur + 0.20 * keep; /* Surprise */
    w[3]  = 0.03 + 0.35 * picks + 0.25 * hit * fired + 0.15 * nov * (1.0 - hurt); /* Amusement */
    w[12] = 0.03 + 0.40 * ammo_low + 0.25 * lowhp * (1.0 - dead) + 0.15 * (1.0 - picks); /* Craving */
    /* steady survival / recovery */
    w[9]  = 0.06 + 0.50 * calm * (1.0 - combat) + 0.20 * (1.0 - nov) + 0.10 * (1.0 - rep); /* Calmness */
    w[26] = 0.03 + 0.45 * recover + 0.35 * hp * (hurt == 0.0 ? 1.0 : 0.0) * lowhp * 2.0 * (lowhp < 0.5 ? 1.0 : 0.5)
            + 0.15 * keep;                                                 /* Relief */
    w[29] = 0.04 + 0.35 * goals + 0.30 * picks + 0.20 * doors + 0.15 * rw * hp; /* Satisfaction */
    /* progress / achievement */
    w[25] = 0.04 + 0.40 * keys + 0.30 * keep + 0.20 * goals + 0.15 * hit;  /* Pride */
    w[33] = 0.03 + 0.40 * kills + 0.35 * done + 0.25 * keys * keep + 0.15 * combat; /* Triumph */
    w[23] = 0.04 + 0.35 * rw * (v > 0 ? 1.0 : 0.3) + 0.25 * picks + 0.20 * keys + 0.15 * doors; /* Joy */
    /* low confidence / stagnation / wall fixation */
    w[10] = 0.04 + 0.45 * unc + 0.25 * rep + 0.15 * (1.0 - (agree > 0 ? agree : 0)); /* Confusion */
    w[8]  = 0.03 + 0.45 * stag + 0.35 * rep * (1.0 - nov) + 0.10 * (1.0 - cur); /* Boredom */
    w[7]  = 0.03 + 0.40 * stag * rep + 0.30 * aband + 0.15 * unc * rep;    /* Awkwardness */
    w[14] = 0.01 + 0.20 * rep * stag + 0.10 * rb;                          /* Disgust (repetition) */
    /* damage / hurt / setbacks */
    w[5]  = 0.03 + 0.40 * lowhp * (1.0 - dead) + 0.30 * hurt * unc + 0.20 * ammo_low * combat; /* Anxiety */
    w[19] = 0.02 + 0.50 * hurt + 0.30 * lowhp * lowhp + 0.10 * combat * lowhp; /* Fear */
    w[4]  = 0.02 + 0.40 * hurt * fired + 0.30 * combat * hurt + 0.15 * rb * hurt; /* Anger */
    w[13] = 0.03 + 0.45 * rb + 0.30 * aband + 0.15 * (v < 0 ? -v : 0);     /* Disappointment */
    w[21] = 0.01 + 0.60 * dead + 0.35 * hurt * lowhp * lowhp;              /* Horror */
    w[28] = 0.02 + 0.45 * dead + 0.30 * rb * (1.0 - rw) + 0.15 * lowhp * rep; /* Sadness */
    for (int c = 0; c < 34; c++) w[c] += 1e-6 * (34 - c);  /* deterministic strict tie-break */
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
        /* PCHIE numeric affect: copy all 34 channels (byte counts, not channel counts). */
        _Static_assert(sizeof(st->probe_rel) == sizeof(pr.relative_affinity),
                       "probe_rel must hold every PCHIE relative-affinity channel");
        _Static_assert(sizeof(st->probe_abs) == sizeof(pr.absolute_probability),
                       "probe_abs must hold every PCHIE absolute-probability channel");
        memcpy(st->probe_rel, pr.relative_affinity, sizeof(st->probe_rel));
        memcpy(st->probe_abs, pr.absolute_probability, sizeof(st->probe_abs));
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

int gd_learner_act_model(gd_learner_t *L, const void *model_handle, const int32_t tok[GD_TOKENS])
{
    const gen_model *m = (const gen_model *)model_handle;
    gd_dec_t d; gen_example ex; gen_forward_result res;
    int best = 0;
    float mx = -1e30f;
    memcpy(d.tok, tok, sizeof d.tok);
    build_right_tokens(L->arm, tok, d.tokR);
    d.action = 0;
    make_example(&d, &ex);
    gen_forward(m, &L->cfg, &ex, &res, NULL, NULL, NULL);
    for (int a = 0; a < GD_NACTIONS; a++) {
        if (res.logits[a] > mx) { mx = res.logits[a]; best = a; }
    }
    return best;
}

static uint64_t eval_splitmix64(uint64_t *state)
{
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

int gd_learner_act_model_stochastic(gd_learner_t *L, const void *model_handle,
                                    const int32_t tok[GD_TOKENS], float eps, uint64_t *rng_state)
{
    int best = gd_learner_act_model(L, model_handle, tok);
    if (eps <= 0.0f || !rng_state) return best;
    double u = (double)(eval_splitmix64(rng_state) >> 11) * (1.0 / 9007199254740992.0);
    if (u < (double)eps) {
        return (int)(eval_splitmix64(rng_state) % (uint64_t)GD_NACTIONS);
    }
    return best;
}

int gd_learner_act(gd_learner_t *L, const int32_t tok[GD_TOKENS], gd_status_t *st, int explore)
{
    gd_dec_t d; gen_example ex; gen_forward_result res;
    float mx = -1e30f, sum = 0.f;
    float eff_temp = L->temp;
    int best = 0;
    if (L->warm == WANDER_ARM_W1) eff_temp *= 1.35f;
    memcpy(d.tok, tok, sizeof d.tok);
    build_right_tokens(L->arm, tok, d.tokR);
    d.action = 0;
    make_example(&d, &ex);
    gen_forward(L->m, &L->cfg, &ex, &res, NULL, NULL, NULL);
    gen_trace_forward(L->m, &L->cfg, &ex, L->trace);
    for (int a = 0; a < GD_NACTIONS; a++) if (res.logits[a] > mx) mx = res.logits[a];
    for (int a = 0; a < GD_NACTIONS; a++) {
        st->probs[a] = expf((res.logits[a] - mx) / eff_temp);
        sum += st->probs[a];
    }
    for (int a = 0; a < GD_NACTIONS; a++) { st->probs[a] /= sum; if (st->probs[a] > st->probs[best]) best = a; }

    float entropy = 0.0f;
    for (int a = 0; a < GD_NACTIONS; a++) {
        if (st->probs[a] > 1e-6f) entropy -= st->probs[a] * logf(st->probs[a]);
    }
    float sample_p[GD_NACTIONS];
    memcpy(sample_p, st->probs, sizeof sample_p);
    if (explore && L->arm >= GD_ARM_M3 && entropy < 0.35f) {
        float s2 = 0.f, t2 = eff_temp * 1.45f;
        for (int a = 0; a < GD_NACTIONS; a++) { sample_p[a] = expf((res.logits[a] - mx) / t2); s2 += sample_p[a]; }
        for (int a = 0; a < GD_NACTIONS; a++) sample_p[a] /= s2;
    }

    st->action = best;
    st->confidence = st->probs[best];
    if (explore) {
        float base_eps = (L->warm == WANDER_ARM_W1) ? 0.75f : 0.45f;
        float eps = base_eps / (1.0f + 0.15f * (float)L->dreams);
        if (L->arm >= GD_ARM_M3 && entropy < 0.35f && eps < 0.15f) eps = 0.15f;
        float u = gen_rng_uniform(&L->rng);
        if (u < eps) st->action = (int)(gen_rng_uniform(&L->rng) * GD_NACTIONS) % GD_NACTIONS;
        else {
            float r = gen_rng_uniform(&L->rng), acc = 0;
            for (int a = 0; a < GD_NACTIONS; a++) { acc += sample_p[a]; if (r <= acc) { st->action = a; break; } }
        }
    }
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

void gd_learner_record_full(gd_learner_t *L, const int32_t tok[GD_TOKENS], int action,
                            uint32_t goal_id, float hemi_conf, float imm_reward,
                            int goal_done, int terminal)
{
    if (L->cur_n >= GD_MAX_EP_DECISIONS) return;
    gd_dec_t *d = &L->cur[L->cur_n++];
    memcpy(d->tok, tok, sizeof d->tok);
    build_right_tokens(L->arm, tok, d->tokR);
    d->action = action;
    d->goal_id = goal_id;
    d->hemi_conf = hemi_conf;
    d->imm_reward = imm_reward;
    d->ret = imm_reward;
    d->adv = 0.0f;
    d->goal_done = (uint8_t)(goal_done ? 1 : 0);
    d->terminal = (uint8_t)(terminal ? 1 : 0);
}

static void push_hist(float *h, int *n, float v)
{
    if (*n < 64) h[(*n)++] = v;
    else { memmove(h, h + 1, 63 * sizeof(float)); h[63] = v; }
}

typedef struct { gd_learner_t *L; const gen_example *b; } grad_ctx;
static void grad_one(void *c, int i)
{
    grad_ctx *g = (grad_ctx *)c;
    gd_learner_t *L = g->L;
    L->slot_loss[i] = gen_batch_grad(L->m, &L->cfg, &g->b[i], 1, L->slot[i]);
}
typedef struct { gd_learner_t *L; const gen_example *b; const gen_model *m; } loss_ctx;
static void loss_one(void *c, int i)
{
    loss_ctx *g = (loss_ctx *)c;
    gen_forward_result r;
    gen_forward(g->m, &g->L->cfg, &g->b[i], &r, NULL, NULL, NULL);
    g->L->slot_loss[i] = r.loss;
}

static float threaded_batch_loss(gd_learner_t *L, const gen_model *m, const gen_example *b, int n)
{
    loss_ctx g = {L, b, m};
    double s = 0;
    par_for(n, L->threads, loss_one, &g);
    for (int i = 0; i < n; i++) s += L->slot_loss[i];
    return (float)(s / n);
}


void gd_learner_set_extended_dream(gd_learner_t *L, int telemetry_on, int chronological,
                                  double coverage, int target_ms, int opt_steps, int archive_max)
{
    if (!L) return;
    L->xd_on = telemetry_on ? 1 : 0;
    L->xd_chrono = chronological ? 1 : 0;
    L->xd_coverage = coverage;
    L->xd_target_ms = target_ms;
    L->xd_opt_steps = opt_steps > 0 ? opt_steps : 0;
    L->xd_archive_max = archive_max > 0 ? archive_max : 0;
    L->xd_archive_next = 0;
}

const gd_dream_telemetry_t *gd_learner_dream_telemetry(const gd_learner_t *L)
{
    return L ? &L->xd : NULL;
}

static double xd_grad_l2(float *const g[GEN_FAM_COUNT], const int trainable[GEN_FAM_COUNT])
{
    double s = 0.0;
    for (int f = 0; f < GEN_FAM_COUNT; f++) {
        if (trainable && !trainable[f]) continue;
        size_t cnt = gen_model_family_count(f);
        for (size_t k = 0; k < cnt; k++) s += (double)g[f][k] * (double)g[f][k];
    }
    return sqrt(s);
}

static const char *gd_elig_rule_version(const gd_learner_t *L)
{
    if (L->arm < GD_ARM_M3) return "uniform_1.0";
    return L->elig_mask_adv ? "adv_gt_0_v1" : "legacy_clamp_0.20";
}

static float xd_step_weight(const gd_learner_t *L, const gd_dec_t *d)
{
    if (L->arm < GD_ARM_M3) return 1.0f;
    if (L->elig_mask_adv) {
        /* Explicit reinforcement eligibility mask (NOT merely lowering clamp floor):
         * adv <= 0.0f -> strictly 0.0f regardless of goal_done or any additive term. */
        if (d->adv <= 0.0f) return 0.0f;
        return clamp_rng(1.0f + 0.65f * d->adv + (d->goal_done ? 0.50f : 0.0f), 0.0f, 3.00f);
    }
    return clamp_rng(1.0f + 0.65f * d->adv + (d->goal_done ? 0.50f : 0.0f), 0.20f, 3.00f);
}

static int cmp_double_asc(const void *a, const void *b)
{
    double da = *(const double *)a, db = *(const double *)b;
    return (da < db) ? -1 : (da > db ? 1 : 0);
}

typedef struct {
    double l128, l9, p_valid, neg_ln_pvalid, max_err;
} gd_decomp_stats_t;

static void gd_eval_decomp_one(const float logits[GEN_V], int target,
                               double *l128, double *l9, double *p_valid, double *neg_ln_pv)
{
    double mx128 = (double)logits[0];
    for (int v = 1; v < GEN_V; v++) if ((double)logits[v] > mx128) mx128 = (double)logits[v];
    double s128 = 0.0;
    for (int v = 0; v < GEN_V; v++) s128 += exp((double)logits[v] - mx128);
    double logZ128 = mx128 + log(s128);

    double mx9 = (double)logits[0];
    for (int v = 1; v < GD_NACTIONS; v++) if ((double)logits[v] > mx9) mx9 = (double)logits[v];
    double s9 = 0.0;
    for (int v = 0; v < GD_NACTIONS; v++) s9 += exp((double)logits[v] - mx9);
    double logZ9 = mx9 + log(s9);

    double zy = (target >= 0 && target < GEN_V) ? (double)logits[target] : (double)logits[0];
    *l128 = logZ128 - zy;
    *l9 = logZ9 - zy;
    *neg_ln_pv = logZ128 - logZ9;
    *p_valid = exp(-(*neg_ln_pv));
}

static double gd_margin9(const float logits[GEN_V], int *out_arg)
{
    int best = 0;
    double top1 = (double)logits[0], top2 = -1e30;
    for (int v = 1; v < GD_NACTIONS; v++) {
        double z = (double)logits[v];
        if (z > top1) { top2 = top1; top1 = z; best = v; }
        else if (z > top2) { top2 = z; }
    }
    if (out_arg) *out_arg = best;
    return top1 - top2;
}

static double gd_kl9(const float p_logits[GEN_V], const float q_logits[GEN_V])
{
    double mp = (double)p_logits[0], mq = (double)q_logits[0];
    for (int v = 1; v < GD_NACTIONS; v++) {
        if ((double)p_logits[v] > mp) mp = (double)p_logits[v];
        if ((double)q_logits[v] > mq) mq = (double)q_logits[v];
    }
    double sp = 0.0, sq = 0.0;
    double lp[GD_NACTIONS], lq[GD_NACTIONS];
    for (int v = 0; v < GD_NACTIONS; v++) {
        sp += exp((double)p_logits[v] - mp);
        sq += exp((double)q_logits[v] - mq);
    }
    double logZp = mp + log(sp), logZq = mq + log(sq);
    double kl = 0.0;
    for (int v = 0; v < GD_NACTIONS; v++) {
        lp[v] = (double)p_logits[v] - logZp;
        lq[v] = (double)q_logits[v] - logZq;
        double pv = exp(lp[v]);
        kl += pv * (lp[v] - lq[v]);
    }
    if (kl < 0.0 && kl > -1e-12) kl = 0.0;
    return kl;
}

static void gd_compute_p1_telemetry(gd_learner_t *L, const gen_model *parent, const gen_model *cand,
                                    const gen_example *tr, int ntr, const gen_example *va, int nva)
{
    gd_dream_telemetry_t *T = &L->xd;
    T->action_mask_9 = L->action_mask_9;
    T->elig_mask_adv = L->elig_mask_adv;
    double max_err = 0.0;
    int total = ntr + nva;
    double *pmargins = (total > 0) ? (double *)calloc((size_t)total, sizeof(double)) : NULL;
    double pm_sum = 0.0, cm_sum = 0.0, kl_sum = 0.0, pv_all_sum = 0.0;
    int flips = 0, idx = 0;

    /* Train batch */
    double tl128_0 = 0, tl128_1 = 0, tl9_0 = 0, tl9_1 = 0, tpv_0 = 0, tpv_1 = 0, tnlp_0 = 0, tnlp_1 = 0;
    for (int i = 0; i < ntr; i++) {
        gen_forward_result rp, rc;
        gen_forward(parent, &L->cfg, &tr[i], &rp, NULL, NULL, NULL);
        gen_forward(cand, &L->cfg, &tr[i], &rc, NULL, NULL, NULL);
        double a128, a9, apv, anlp, b128, b9, bpv, bnlp;
        gd_eval_decomp_one(rp.logits, tr[i].target, &a128, &a9, &apv, &anlp);
        gd_eval_decomp_one(rc.logits, tr[i].target, &b128, &b9, &bpv, &bnlp);
        double e1 = fabs(a128 - (a9 - log(apv)));
        double e2 = fabs(b128 - (b9 - log(bpv)));
        if (e1 > max_err) max_err = e1;
        if (e2 > max_err) max_err = e2;
        tl128_0 += a128; tl9_0 += a9; tpv_0 += apv; tnlp_0 += anlp;
        tl128_1 += b128; tl9_1 += b9; tpv_1 += bpv; tnlp_1 += bnlp;
        int ap = 0, ac = 0;
        double pm = gd_margin9(rp.logits, &ap);
        double cm = gd_margin9(rc.logits, &ac);
        if (ap != ac) flips++;
        kl_sum += gd_kl9(rp.logits, rc.logits);
        pm_sum += pm; cm_sum += cm; pv_all_sum += apv;
        if (pmargins) pmargins[idx++] = pm;
    }
    if (ntr > 0) {
        T->train_l128_before = tl128_0 / ntr; T->train_l128_after = tl128_1 / ntr;
        T->train_l9_before = tl9_0 / ntr; T->train_l9_after = tl9_1 / ntr;
        T->train_p_valid_before = tpv_0 / ntr; T->train_p_valid_after = tpv_1 / ntr;
        T->train_neg_ln_pvalid_before = tnlp_0 / ntr; T->train_neg_ln_pvalid_after = tnlp_1 / ntr;
    }

    /* Val batch */
    double vl128_0 = 0, vl128_1 = 0, vl9_0 = 0, vl9_1 = 0, vpv_0 = 0, vpv_1 = 0, vnlp_0 = 0, vnlp_1 = 0;
    for (int i = 0; i < nva; i++) {
        gen_forward_result rp, rc;
        gen_forward(parent, &L->cfg, &va[i], &rp, NULL, NULL, NULL);
        gen_forward(cand, &L->cfg, &va[i], &rc, NULL, NULL, NULL);
        double a128, a9, apv, anlp, b128, b9, bpv, bnlp;
        gd_eval_decomp_one(rp.logits, va[i].target, &a128, &a9, &apv, &anlp);
        gd_eval_decomp_one(rc.logits, va[i].target, &b128, &b9, &bpv, &bnlp);
        double e1 = fabs(a128 - (a9 - log(apv)));
        double e2 = fabs(b128 - (b9 - log(bpv)));
        if (e1 > max_err) max_err = e1;
        if (e2 > max_err) max_err = e2;
        vl128_0 += a128; vl9_0 += a9; vpv_0 += apv; vnlp_0 += anlp;
        vl128_1 += b128; vl9_1 += b9; vpv_1 += bpv; vnlp_1 += bnlp;
        int ap = 0, ac = 0;
        double pm = gd_margin9(rp.logits, &ap);
        double cm = gd_margin9(rc.logits, &ac);
        if (ap != ac) flips++;
        kl_sum += gd_kl9(rp.logits, rc.logits);
        pm_sum += pm; cm_sum += cm; pv_all_sum += apv;
        if (pmargins) pmargins[idx++] = pm;
    }
    if (nva > 0) {
        T->val_l128_before = vl128_0 / nva; T->val_l128_after = vl128_1 / nva;
        T->val_l9_before = vl9_0 / nva; T->val_l9_after = vl9_1 / nva;
        T->val_p_valid_before = vpv_0 / nva; T->val_p_valid_after = vpv_1 / nva;
        T->val_neg_ln_pvalid_before = vnlp_0 / nva; T->val_neg_ln_pvalid_after = vnlp_1 / nva;
    }
    T->decomp_max_abs_err = max_err;
    if (total > 0) {
        T->argmax_flip_rate = (double)flips / (double)total;
        T->kl9_mean = kl_sum / (double)total;
        T->parent_margin_mean = pm_sum / (double)total;
        T->cand_margin_mean = cm_sum / (double)total;
        T->p_valid_mean = pv_all_sum / (double)total;
        if (pmargins) {
            qsort(pmargins, (size_t)total, sizeof(double), cmp_double_asc);
            int p10_i = (int)(0.10 * (double)(total - 1));
            if (p10_i < 0) p10_i = 0;
            if (p10_i >= total) p10_i = total - 1;
            T->parent_margin_p10 = pmargins[p10_i];
            T->parent_margin_median = (total % 2 == 1)
                ? pmargins[total / 2]
                : 0.5 * (pmargins[total / 2 - 1] + pmargins[total / 2]);
        }
    }
    free(pmargins);
}

/* Chronological replay of the latest recorded episode, steps [0, cover), in bounded
 * windows of GD_BATCH_MAX consecutive steps. Windows never cross an episode boundary
 * because only the latest episode is read. Each window takes one SGD step at
 * dream_lr * (window steps / covered steps) * passes, so one full pass moves the
 * weights about as far as one ordinary dream step (same rule as the M8 hand-hold
 * review). With a fixed optimizer-step budget the windows are cycled in order.
 * Per-step weights are the unchanged advantage/goal weights. Uses no learner RNG.
 * Returns the finished candidate (caller owns it). */
static gen_model *xd_chronological_review(gd_learner_t *L, const gd_ep_t *ep, int cover, int budget,
                                         long *reviewed, int *windows, int *passes, int *opt_steps,
                                         double *grad_l2)
{
    gen_model *work = gen_model_create();
    gen_model *next = gen_model_create();
    float *grads[GEN_FAM_COUNT];
    for (int f = 0; f < GEN_FAM_COUNT; f++) grads[f] = (float *)calloc(gen_model_family_count(f), sizeof(float));
    {
        gen_opt id;
        float zero[GEN_FAM_COUNT];
        int none[GEN_FAM_COUNT];
        for (int f = 0; f < GEN_FAM_COUNT; f++) { zero[f] = 0.0f; none[f] = 0; }
        gen_opt_init(&id, none, zero);
        gen_opt_candidate(L->m, &id, grads, work); /* bit-exact copy of the parent */
    }
    int nwin = (cover + GD_BATCH_MAX - 1) / GD_BATCH_MAX;
    int total_steps = budget > 0 ? budget : nwin;
    double pass_scale = budget > 0 ? (double)total_steps / (double)nwin : 1.0;
    gen_example batch[GD_BATCH_MAX];
    long done = 0;
    int nw = 0;
    double gl2 = 0.0;
    for (int k = 0; k < total_steps; k++) {
        int w = k % nwin;
        int start = w * GD_BATCH_MAX;
        int len = cover - start < GD_BATCH_MAX ? cover - start : GD_BATCH_MAX;
        for (int i = 0; i < len; i++) make_example(&ep->d[start + i], &batch[i]);
        for (int f = 0; f < GEN_FAM_COUNT; f++)
            memset(grads[f], 0, gen_model_family_count(f) * sizeof(float));
        {
            grad_ctx g = {L, batch};
            double wsum = 0.0;
            gen_model *saved = L->m;
            L->m = work;
            par_for(len, L->threads, grad_one, &g);
            L->m = saved;
            for (int i = 0; i < len; i++) {
                float wi = xd_step_weight(L, &ep->d[start + i]);
                wsum += (double)wi;
                for (int f = 0; f < GEN_FAM_COUNT; f++) {
                    size_t cnt = gen_model_family_count(f);
                    for (size_t q = 0; q < cnt; q++) grads[f][q] += wi * L->slot[i][f][q];
                }
            }
            if (wsum > 1e-12) {
                for (int f = 0; f < GEN_FAM_COUNT; f++) {
                    size_t cnt = gen_model_family_count(f);
                    for (size_t q = 0; q < cnt; q++) grads[f][q] /= (float)wsum;
                }
            } else {
                for (int f = 0; f < GEN_FAM_COUNT; f++)
                    memset(grads[f], 0, gen_model_family_count(f) * sizeof(float));
            }
        }
        gl2 = xd_grad_l2(grads, L->pol.trainable);
        {
            gen_opt opt;
            float lr[GEN_FAM_COUNT];
            double scale = (double)len / (double)cover / pass_scale;
            for (int f = 0; f < GEN_FAM_COUNT; f++) lr[f] = (float)((double)L->dream_lr * scale);
            gen_opt_init(&opt, L->pol.trainable, lr);
            gen_opt_candidate(work, &opt, grads, next);
        }
        { gen_model *t = work; work = next; next = t; }
        done += len;
        nw++;
    }
    gen_model_free(next);
    for (int f = 0; f < GEN_FAM_COUNT; f++) free(grads[f]);
    *reviewed = done;
    *windows = nw;
    *opt_steps = nw;
    *passes = nwin > 0 ? nw / nwin : 0;
    *grad_l2 = gl2;
    return work;
}

static void xd_remove_slot(const char *dir, int slot)
{
#ifdef _WIN32
    char pat[700];
    WIN32_FIND_DATAA fd;
    snprintf(pat, sizeof pat, "%s/slot%02d_*.gnck", dir, slot);
    HANDLE h = FindFirstFileA(pat, &fd);
    if (h == INVALID_HANDLE_VALUE) return;
    do {
        char victim[1000];
        snprintf(victim, sizeof victim, "%s/%s", dir, fd.cFileName);
        DeleteFileA(victim);
    } while (FindNextFileA(h, &fd));
    FindClose(h);
#else
    DIR *dp = opendir(dir);
    struct dirent *de;
    char prefix[32];
    if (!dp) return;
    snprintf(prefix, sizeof prefix, "slot%02d_", slot);
    while ((de = readdir(dp)) != NULL) {
        if (!strncmp(de->d_name, prefix, strlen(prefix))) {
            char victim[1000];
            snprintf(victim, sizeof victim, "%s/%s", dir, de->d_name);
            remove(victim);
        }
    }
    closedir(dp);
#endif
}

static void xd_archive_rejected(gd_learner_t *L, const gen_model *cand, const char *cand_sha)
{
    char dir[600], path[760];
    if (L->xd_archive_max <= 0) return;
    snprintf(dir, sizeof dir, "%s/rejected_candidates", L->save_dir);
    gd_mkdir(dir);
    snprintf(path, sizeof path, "%s/slot%02d_dream%04d_%.16s.gnck", dir,
             L->xd_archive_next % L->xd_archive_max, L->dreams, cand_sha);
    /* Bounded ring: each slot keeps one file, removed before the slot is reused,
     * so at most archive_max rejected candidates stay on disk. */
    xd_remove_slot(dir, L->xd_archive_next % L->xd_archive_max);
    m6_ckpt_meta_t cmeta;
    cmeta.magic              = M6_CKPT_MAGIC;
    cmeta.obs_schema_version = (L->m6_cfg.flags != 0u) ? M6_OBS_SCHEMA_VERSION : 5u;
    cmeta.feature_flags      = L->m6_cfg.flags;
    cmeta.token_dim          = GD_TOKENS;
    cmeta.sensory_cfg_hash   = m6_hash_sensory_config(&L->m6_cfg);
    cmeta.reward_cfg_hash    = m6_hash_reward_config(&L->m6_cfg);
    gd_checkpoint_save_atomic(cand, &cmeta, sizeof cmeta, path);
    L->xd_archive_next++;
}

int gd_learner_set_dream_lr(gd_learner_t *L, float lr)
{
    if (!L || !isfinite(lr) || lr < 0.0f) return -1;
    L->dream_lr = lr;
    for (int f = 0; f < GEN_FAM_COUNT; f++) L->pol.lr[f] = lr;
    return 0;
}
void gd_learner_set_action_mask_9(gd_learner_t *L, int enabled)
{
    if (!L) return;
    L->action_mask_9 = enabled ? 1 : 0;
    L->cfg.action_vocab_limit = L->action_mask_9 ? GD_NACTIONS : 0;
}
void gd_learner_set_elig_mask_adv(gd_learner_t *L, int enabled)
{
    if (!L) return;
    L->elig_mask_adv = enabled ? 1 : 0;
}
int gd_learner_action_mask_9(const gd_learner_t *L) { return L ? L->action_mask_9 : 0; }
int gd_learner_elig_mask_adv(const gd_learner_t *L) { return L ? L->elig_mask_adv : 0; }
float gd_learner_dream_lr(const gd_learner_t *L) { return L ? L->dream_lr : GD_LR; }
double gd_learner_weight_delta_l2(const gd_learner_t *L) { return L ? L->last_weight_delta_l2 : 0.0; }
long gd_learner_handhold_review_steps(const gd_learner_t *L) { return L ? L->hh_review_steps : 0; }
int gd_learner_handhold_review_windows(const gd_learner_t *L) { return L ? L->hh_review_windows : 0; }

static double model_l2_delta(const gen_model *a, const gen_model *b, const int trainable[GEN_FAM_COUNT])
{
    double s = 0.0;
    for (int f = 0; f < GEN_FAM_COUNT; f++) {
        if (trainable && !trainable[f]) continue;
        const float *pa = gen_model_params_const(a, f);
        const float *pb = gen_model_params_const(b, f);
        size_t cnt = gen_model_family_count(f);
        for (size_t k = 0; k < cnt; k++) { double d = (double)pb[k] - (double)pa[k]; s += d * d; }
    }
    return sqrt(s);
}

/* M8 hand-hold review: walk the ENTIRE demonstration in sequential bounded windows
 * (GD_BATCH_MAX steps each). Each window takes one conservative SGD step of size
 * dream_lr * (window steps / total demo steps), so the whole review moves the weights
 * about as far as one ordinary dream would, however long the recording is.
 * Every recorded step is used exactly once: no sampling, no truncation.
 * Returns the finished candidate (caller owns it). Uses no learner RNG. */
static gen_model *hh_sequential_review(gd_learner_t *L, long *steps_done, int *windows)
{
    const hh_step_t *demo = (const hh_step_t *)L->hh_steps;
    int n = L->hh_n;
    gen_model *work = gen_model_create();
    gen_model *next = gen_model_create();
    float *grads[GEN_FAM_COUNT];
    for (int f = 0; f < GEN_FAM_COUNT; f++) grads[f] = (float *)calloc(gen_model_family_count(f), sizeof(float));
    {
        gen_opt id;
        float zero[GEN_FAM_COUNT];
        int none[GEN_FAM_COUNT];
        for (int f = 0; f < GEN_FAM_COUNT; f++) { zero[f] = 0.0f; none[f] = 0; }
        gen_opt_init(&id, none, zero);
        gen_opt_candidate(L->m, &id, grads, work); /* bit-exact copy of the parent */
    }
    gen_example batch[GD_BATCH_MAX];
    gd_dec_t tmp;
    long done = 0;
    int nw = 0;
    for (int start = 0; start < n; start += GD_BATCH_MAX) {
        int len = n - start < GD_BATCH_MAX ? n - start : GD_BATCH_MAX;
        for (int i = 0; i < len; i++) {
            memset(&tmp, 0, sizeof tmp);
            memcpy(tmp.tok, demo[start + i].tok, sizeof tmp.tok);
            build_right_tokens(L->arm, tmp.tok, tmp.tokR);
            tmp.action = demo[start + i].action;
            make_example(&tmp, &batch[i]);
        }
        for (int f = 0; f < GEN_FAM_COUNT; f++)
            memset(grads[f], 0, gen_model_family_count(f) * sizeof(float));
        {
            grad_ctx g = {L, batch};
            gen_model *saved = L->m;
            L->m = work; /* gradients are taken at the current working weights */
            par_for(len, L->threads, grad_one, &g);
            L->m = saved;
            for (int i = 0; i < len; i++)
                for (int f = 0; f < GEN_FAM_COUNT; f++) {
                    size_t cnt = gen_model_family_count(f);
                    for (size_t k = 0; k < cnt; k++) grads[f][k] += L->slot[i][f][k];
                }
            for (int f = 0; f < GEN_FAM_COUNT; f++) {
                size_t cnt = gen_model_family_count(f);
                for (size_t k = 0; k < cnt; k++) grads[f][k] /= (float)len;
            }
        }
        {
            gen_opt opt;
            float lr[GEN_FAM_COUNT];
            for (int f = 0; f < GEN_FAM_COUNT; f++) lr[f] = L->dream_lr * (float)len / (float)n;
            gen_opt_init(&opt, L->pol.trainable, lr);
            gen_opt_candidate(work, &opt, grads, next);
        }
        { gen_model *t = work; work = next; next = t; }
        done += len;
        nw++;
    }
    gen_model_free(next);
    for (int f = 0; f < GEN_FAM_COUNT; f++) free(grads[f]);
    *steps_done = done;
    *windows = nw;
    return work;
}

static int run_dream(gd_learner_t *L, const gen_example *tr, const float *tr_w, int ntr,
                     const gen_example *va, int nva)
{
    char txn[48], when[32], startd[65], candd[65];
    float *grads[GEN_FAM_COUNT];
    gen_model *cand;
    float vstart, vpost, tloss = 0;
    int accepted = 0;
    int use_m4_gate = (L->arm == GD_ARM_M4 && L->eval_fn != NULL);

    L->dreams++;
    snprintf(txn, sizeof txn, "marine-m5-dream-%04d", L->dreams);
    utc_now(when);

    if (L->threads <= 1 && L->arm < GD_ARM_M3 && !use_m4_gate) {
        gen_learn_result r;
        gen_learn(L->m, &L->cfg, &L->pol, tr, (size_t)ntr, va, (size_t)nva, L->journal, txn, &r);
        L->last_pre = r.loss_val_start; L->last_post = r.loss_post;
        L->dream_reason = r.final_state == GEN_LS_ACCEPTED ? "VAL LOSS NOT WORSE" : "VAL LOSS WORSE";
        if (r.final_state == GEN_LS_ACCEPTED) { L->keeps++; L->last_outcome = "KEEP"; return 1; }
        if (r.final_state == GEN_LS_ROLLED_BACK) { L->rollbacks++; L->last_outcome = "ROLLBACK"; return 0; }
        L->aborts++; L->last_outcome = "ABORT"; return -1;
    }

    gen_model_digest(L->m, -1, startd);
    for (int f = 0; f < GEN_FAM_COUNT; f++) grads[f] = (float *)calloc(gen_model_family_count(f), sizeof(float));
    {
        grad_ctx g = {L, tr};
        double wsum = 0.0;
        par_for(ntr, L->threads, grad_one, &g);
        for (int i = 0; i < ntr; i++) {
            float wi = (L->arm >= GD_ARM_M3 && tr_w) ? tr_w[i] : 1.0f;
            wsum += (double)wi;
            tloss += wi * L->slot_loss[i];
            for (int f = 0; f < GEN_FAM_COUNT; f++) {
                size_t cnt = gen_model_family_count(f);
                for (size_t k = 0; k < cnt; k++) grads[f][k] += wi * L->slot[i][f][k];
            }
        }
        if (wsum > 1e-12) {
            for (int f = 0; f < GEN_FAM_COUNT; f++) {
                size_t cnt = gen_model_family_count(f);
                for (size_t k = 0; k < cnt; k++) grads[f][k] /= (float)wsum;
            }
            tloss /= (float)wsum;
        } else {
            for (int f = 0; f < GEN_FAM_COUNT; f++)
                memset(grads[f], 0, gen_model_family_count(f) * sizeof(float));
            tloss = 0.0f;
        }
    }
    {
        gen_opt opt;
        gen_opt_init(&opt, L->pol.trainable, L->pol.lr);
        cand = gen_model_create();
        gen_opt_candidate(L->m, &opt, grads, cand);
    }
    L->hh_review_steps = 0;
    L->hh_review_windows = 0;
    if (L->hh_steps && L->hh_n > 0) {
        /* M8: the hand-hold review replaces the mixed batch step with a sequential
         * pass over 100% of the recorded demonstration. */
        gen_model_free(cand);
        cand = hh_sequential_review(L, &L->hh_review_steps, &L->hh_review_windows);
        L->hh_review_steps_total += L->hh_review_steps;
        L->hh_batch_samples = L->hh_review_steps;
        L->hh_batch_total += L->hh_review_steps;
    }
    if (L->xd_on) {
        gd_dream_telemetry_t *T = &L->xd;
        T->ran = 1;
        T->train_n = ntr; T->val_n = nva;
        T->gradient_l2 = xd_grad_l2(grads, L->pol.trainable);
        T->optimizer_steps = 1;
        T->dream_windows_processed = 1;
        T->dream_passes_completed = 1;
        T->experience_steps_reviewed = (long)ntr + (long)nva;
        T->experience_unique_steps_reviewed = (long)ntr + (long)nva;
        T->chronological = 0;
    }
    if (L->xd_chrono && !(L->hh_steps && L->hh_n > 0)) {
        int latest = (L->ep_head + GD_REPLAY_EPISODES - 1) % GD_REPLAY_EPISODES;
        const gd_ep_t *ep = &L->eps[latest];
        int n = ep->n;
        int cover = L->xd_coverage >= 1.0 ? n : (int)(L->xd_coverage * (double)n);
        if (cover < 1 && n > 0) cover = 1;
        if (cover > n) cover = n;
        if (cover > 0) {
            long reviewed = 0; int windows = 0, passes = 0, osteps = 0; double gl2 = 0.0;
            gen_model_free(cand);
            cand = xd_chronological_review(L, ep, cover, L->xd_opt_steps, &reviewed, &windows, &passes, &osteps, &gl2);
            if (L->xd_on) {
                gd_dream_telemetry_t *T = &L->xd;
                int nwin = (cover + GD_BATCH_MAX - 1) / GD_BATCH_MAX;
                long uniq = reviewed < cover ? reviewed : cover;
                T->chronological = 1;
                T->experience_steps_reviewed = reviewed;
                T->experience_unique_steps_reviewed = uniq;
                T->dream_windows_processed = windows;
                T->dream_passes_completed = passes;
                T->optimizer_steps = osteps;
                T->gradient_l2 = gl2;
                (void)nwin;
            }
        }
    }
    if (L->xd_on) L->xd_opt_s = now_s() - L->xd_t_dream0 - L->xd_prep_s;
    L->last_weight_delta_l2 = model_l2_delta(L->m, cand, L->pol.trainable);
    gen_model_digest(cand, -1, candd);
    gd_compute_p1_telemetry(L, L->m, cand, tr, ntr, va, nva);
    if (L->cand_save_path[0]) {
        /* M8 hand-hold watch: keep this dream's candidate for later review, accepted or not. */
        m6_ckpt_meta_t cmeta;
        cmeta.magic              = M6_CKPT_MAGIC;
        cmeta.obs_schema_version = (L->m6_cfg.flags != 0u) ? M6_OBS_SCHEMA_VERSION : 5u;
        cmeta.feature_flags      = L->m6_cfg.flags;
        cmeta.token_dim          = GD_TOKENS;
        cmeta.sensory_cfg_hash   = m6_hash_sensory_config(&L->m6_cfg);
        cmeta.reward_cfg_hash    = m6_hash_reward_config(&L->m6_cfg);
        L->cand_saved = gd_checkpoint_save_atomic(cand, &cmeta, sizeof cmeta, L->cand_save_path) == 0;
    }
    {
    double t_eval0 = now_s();
    vstart = threaded_batch_loss(L, L->m, va, nva);
    vpost = threaded_batch_loss(L, cand, va, nva);
    if (L->xd_on) L->xd_eval_s += now_s() - t_eval0;
    }

    if (use_m4_gate) {
        /* M5.1: Always evaluate parent and candidate contemporaneously on matched seeds.
         * Stale parent competency caching is completely removed. */
        uint64_t p_dig[GD_MAX_EVAL_SEEDS], c_dig[GD_MAX_EVAL_SEEDS];
        int pn = 0, cn = 0;
        double t_gate0 = now_s();
        float pcomp = L->eval_fn(L->eval_ctx, L, L->m, p_dig, GD_MAX_EVAL_SEEDS, &pn);
        float ccomp = L->eval_fn(L->eval_ctx, L, cand, c_dig, GD_MAX_EVAL_SEEDS, &cn);
        if (L->xd_on) L->xd_eval_s += now_s() - t_gate0;

        int mismatch = (pn != cn) ? 1 : 0;
        for (int s = 0; s < pn && s < cn; s++) {
            if (p_dig[s] != c_dig[s]) mismatch = 1;
        }
        if (mismatch) L->eval_digest_mismatches++;

        L->parent_eval_comp = pcomp;
        L->cand_eval_comp = ccomp;
        L->eval_delta = ccomp - pcomp;

        if (mismatch) {
            accepted = 0;
            L->dream_reason = "EVAL DIGEST MISMATCH";
        } else if (!isfinite(vstart) || !isfinite(vpost) || vpost > vstart * 1.5f + 1.0f) {
            accepted = 0;
            L->dream_reason = "VAL LOSS DIVERGED";
        } else if (ccomp > pcomp + L->eps_comp) {
            accepted = 1;
            L->dream_reason = "COMP IMPROVED";
        } else if (ccomp >= pcomp - L->eps_comp) {
            accepted = 1;
            L->dream_reason = "COMP NON-REGRESS";
        } else {
            accepted = 0;
            L->dream_reason = "COMP REGRESSED";
        }
    } else {
        accepted = isfinite(vstart) && isfinite(vpost) && vpost <= vstart + L->pol.eps_tol;
        L->dream_reason = accepted ? "VAL LOSS NOT WORSE" : "VAL LOSS WORSE";
    }

    /* Priority 1.5 Ruling 2: bit-exact identical weights classify as NO_CHANGE, never KEEP. */
    int no_change = (L->last_weight_delta_l2 == 0.0 && !strcmp(startd, candd)) ? 1 : 0;
    if (no_change) {
        accepted = 0;
        L->dream_reason = "WEIGHTS UNCHANGED";
    }

    if (L->journal) {
        gen_journal_record rec;
        char lpre[32], lpost[32], notes[2400];
        const gd_dream_telemetry_t *T = &L->xd;
        snprintf(lpre, sizeof lpre, "%.6f", (double)vstart);
        snprintf(lpost, sizeof lpost, "%.6f", (double)vpost);
        snprintf(notes, sizeof notes,
                 "arm=%s;wander=%s;freeze=F%d;start=%s;"
                 "accept_rule=%s;reason=%s;"
                 "parent_eval_comp=%.4f;cand_eval_comp=%.4f;eval_delta=%.4f;eps_comp=%.4f;"
                 "ep_comp=%.4f;rolling_ep_comp=%.4f;digest_mismatches=%d;"
                 "loss_val_start=%.6f;loss_val_cand=%.6f;loss_train_start=%.6f;"
                 "threads=%d;train_n=%d;val_n=%d;obs_schema=%u;m6_flags=0x%x;sensory_hash=%016llx;reward_hash=%016llx;"
                 "action_mask_9=%d;elig_mask_adv=%d;elig_rule=%s;elig_count=%d;elig_total=%d;elig_frac=%.4f;"
                 "elig_w_mean=%.4f;elig_w_sum=%.4f;batch_hash=%016llx;batch_ret_mean=%.4f;"
                 "val_l128=%.6f->%.6f;val_l9=%.6f->%.6f;val_pv=%.6f->%.6f;decomp_err=%.2e;"
                 "argmax_flip_rate=%.6f;kl9_mean=%.6f;pmargin_mean=%.6f;cmargin_mean=%.6f",
                 gd_arm_name(L->arm), wander_arm_name(L->warm),
                 L->pol.freeze_config, startd,
                 use_m4_gate ? "m5_paired_cand>=parent-eps" : "L_val(cand)<=L_val(start)+eps_tol",
                 L->dream_reason,
                 (double)L->parent_eval_comp, (double)L->cand_eval_comp,
                 (double)L->eval_delta, (double)L->eps_comp,
                 (double)L->ep_comp, (double)L->rolling_ep_comp, L->eval_digest_mismatches,
                 (double)vstart, (double)vpost, (double)tloss,
                 L->threads, ntr, nva,
                 (unsigned)((L->m6_cfg.flags != 0u) ? M6_OBS_SCHEMA_VERSION : 5u),
                 (unsigned)L->m6_cfg.flags,
                 (unsigned long long)m6_hash_sensory_config(&L->m6_cfg),
                 (unsigned long long)m6_hash_reward_config(&L->m6_cfg),
                 T->action_mask_9, T->elig_mask_adv,
                 T->elig_rule_version[0] ? T->elig_rule_version : gd_elig_rule_version(L),
                 T->elig_count, T->elig_total, T->elig_frac,
                 T->elig_weight_mean, T->elig_weight_sum,
                 (unsigned long long)T->train_batch_hash, T->train_batch_ret_mean,
                 T->val_l128_before, T->val_l128_after, T->val_l9_before, T->val_l9_after,
                 T->val_p_valid_before, T->val_p_valid_after, T->decomp_max_abs_err,
                 T->argmax_flip_rate, T->kl9_mean, T->parent_margin_mean, T->cand_margin_mean);
        memset(&rec, 0, sizeof rec);
        rec.txn = txn; rec.when = when; rec.kind = "learn"; rec.policy = L->pol.policy_id;
        rec.grader = use_m4_gate ? "m5-paired-comp-gate" : "acceptance-rule";
        rec.batch = "project-marine-replay"; rec.start = startd;
        rec.candidate = candd; rec.update = L->arm >= GD_ARM_M3 ? "fams=LRCWAM;opt=adv-sgd" : "fams=LRCWAM;opt=sgd";
        rec.loss_pre = lpre; rec.loss_post = lpost;
        rec.shift = "-"; rec.gates = use_m4_gate ? "m5-paired-nonregress" : "threaded-batch";
        rec.outcome = no_change ? "NO_CHANGE" : (accepted ? "accepted" : "rolled-back");
        rec.notes = notes;
        gen_journal_append(L->journal, &rec);
    }
    L->last_pre = vstart; L->last_post = vpost;
    if (L->heldout_fn && use_m4_gate) {
        double t_h0 = now_s();
        L->heldout_fn(L->heldout_ctx, L, L->m, cand, accepted);
        if (L->xd_on) L->xd_eval_s += now_s() - t_h0;
    }

    if (L->xd_on) {
        gd_dream_telemetry_t *T = &L->xd;
        snprintf(T->candidate_sha256, sizeof T->candidate_sha256, "%s", candd);
        snprintf(T->parent_sha256, sizeof T->parent_sha256, "%s", startd);
        T->val_loss_start = vstart; T->val_loss_cand = vpost;
        T->parent_eval_comp = L->parent_eval_comp; T->cand_eval_comp = L->cand_eval_comp;
        T->weight_delta_l2 = L->last_weight_delta_l2;
        T->repeat_rejected = 0;
        if (!accepted && L->xd_prev_rej_cand[0] &&
            !strcmp(L->xd_prev_rej_cand, candd) && !strcmp(L->xd_prev_rej_parent, startd))
            T->repeat_rejected = 1;
    }
    if (no_change) {
        gen_model_free(cand);
        L->last_outcome = "NO_CHANGE";
        if (L->xd_on) {
            L->xd.repeat_rejected = 0;
            L->xd.rollback_restored = -1;
        }
    } else if (accepted) {
        gen_model_free(L->m);
        L->m = cand;
        L->keeps++; L->last_outcome = "KEEP";
    } else {
        if (L->xd_on) {
            if (L->xd_archive_max > 0) xd_archive_rejected(L, cand, candd);
            snprintf(L->xd_prev_rej_cand, sizeof L->xd_prev_rej_cand, "%s", candd);
            snprintf(L->xd_prev_rej_parent, sizeof L->xd_prev_rej_parent, "%s", startd);
            L->xd_prev_rej_dream = L->dreams;
        }
        gen_model_free(cand);
        L->rollbacks++; L->last_outcome = "ROLLBACK";
        if (L->xd_on) {
            char after[65];
            gen_model_digest(L->m, -1, after);
            L->xd.rollback_restored = !strcmp(after, startd) ? 1 : 0;
        }
    }
    if (L->xd_on) {
        gd_dream_telemetry_t *T = &L->xd;
        gen_model_digest(L->m, -1, T->committed_weights_sha256);
        T->dream_outcome = L->last_outcome;
        if (accepted || no_change) T->rollback_restored = -1;
        snprintf(T->rollback_reason, sizeof T->rollback_reason, "%s%s",
                 accepted ? "-" : L->dream_reason,
                 (!no_change && T->repeat_rejected) ? " (REPEAT REJECTED CANDIDATE)" : "");
    }
    for (int f = 0; f < GEN_FAM_COUNT; f++) free(grads[f]);
    return accepted;
}

void gd_learner_set_legacy_parity(gd_learner_t *L, int enabled) { if (L) L->legacy_parity = enabled ? 1 : 0; }

void gd_learner_set_last_legacy_reward(gd_learner_t *L, float legacy_total)
{
    if (!L || L->cur_n <= 0) return;
    L->cur[L->cur_n - 1].legacy_reward = legacy_total;
}

/* Returns the number of shuffle RNG draws the legacy (M6) reward accounting would
 * perform for this dream, or -1 if no dream would run. Mirrors the pool logic below. */
static void legacy_shadow_returns(gd_learner_t *L);
static int legacy_shadow_pool_draws(gd_learner_t *L);
static void legacy_shadow_returns(gd_learner_t *L)
{
    if (L->cur_n > 0) {
        float g = 0.f; double ret_sum = 0.0;
        for (int i = L->cur_n - 1; i >= 0; i--) {
            float step_r = L->cur[i].legacy_reward;
            if (L->arm >= GD_ARM_M3 && L->cur[i].goal_done) step_r += 0.15f;
            g = step_r + GD_GAMMA * g;
            L->cur[i].legacy_ret = g;
            ret_sum += (double)g;
        }
        float ep_mean = (float)(ret_sum / (double)L->cur_n);
        double var = 0.0;
        for (int i = 0; i < L->cur_n; i++) {
            double d = (double)L->cur[i].legacy_ret - (double)ep_mean;
            var += d * d;
        }
        float ep_std = sqrtf((float)(var / (double)L->cur_n) + 1e-4f);
        if (!L->lg_has_baseline) {
            L->lg_baseline = ep_mean; L->lg_std = ep_std; L->lg_has_baseline = 1;
        } else {
            L->lg_baseline = 0.85f * L->lg_baseline + 0.15f * ep_mean;
            L->lg_std = 0.85f * L->lg_std + 0.15f * ep_std;
        }
        L->lg_count++;
    }
}

static int legacy_shadow_pool_draws(gd_learner_t *L)
{
    int draws = -1;
    {
        int total = 0; double sum = 0;
        for (int e = 0; e < L->ep_count; e++) {
            total += L->eps[e].n;
            for (int i = 0; i < L->eps[e].n; i++) sum += L->eps[e].d[i].legacy_ret;
        }
        if (total >= 8) {
            float thresh = (L->arm >= GD_ARM_M3 && L->lg_has_baseline)
                ? (L->lg_baseline - 0.10f * L->lg_std)
                : (float)(sum / total);
            int np = 0;
            for (int e = 0; e < L->ep_count && np < 512; e++)
                for (int i = 0; i < L->eps[e].n && np < 512; i++)
                    if (L->eps[e].d[i].legacy_ret >= thresh) np++;
            if (np < 8) {
                np = 0;
                for (int e = 0; e < L->ep_count && np < 64; e++)
                    for (int i = 0; i < L->eps[e].n && np < 64; i++) np++;
            }
            if (np >= 8) draws = np - 1;
        }
    }
    return draws;
}

void gd_learner_dream(gd_learner_t *L, gd_status_t *st, float episode_reward, float ep_comp)
{
    double t0 = now_s();
    int lg_draws = -1;
    int lg_snap_has = L->lg_has_baseline;
    float lg_snap_base = L->lg_baseline, lg_snap_std = L->lg_std;
    uint32_t lg_snap_cnt = L->lg_count;
    gen_rng rng_before_shuffle = L->rng;
    int actual_draws = 0;
    if (L->xd_on) {
        memset(&L->xd, 0, sizeof L->xd);
        L->xd.rollback_restored = -1;
        L->xd.dream_outcome = "-";
        snprintf(L->xd.rollback_reason, sizeof L->xd.rollback_reason, "-");
        L->xd.dream_target_ms = L->xd_target_ms;
        L->xd.dream_lr = L->dream_lr;
        L->xd_t_dream0 = now_s();
        L->xd_prep_s = 0.0; L->xd_opt_s = 0.0; L->xd_eval_s = 0.0;
        L->xd_latest_n = L->cur_n;
    }

    /* M5.4: Update actual gameplay competency EMA independently of dream outcome */
    L->ep_comp = ep_comp;
    L->ep_comp_count++;
    L->rolling_ep_comp = (L->ep_comp_count == 1)
        ? ep_comp
        : (0.7f * L->rolling_ep_comp + 0.3f * ep_comp);

    /* Snapshot rollback-managed M3 baseline state BEFORE updating */
    int snap_has_base = L->has_baseline;
    float snap_base = L->return_baseline;
    float snap_std = L->return_std;
    uint32_t snap_cnt = L->return_count;

    float g = 0.f;
    double ret_sum = 0.0;
    for (int i = L->cur_n - 1; i >= 0; i--) {
        float step_r = L->cur[i].imm_reward;
        if (L->arm >= GD_ARM_M3 && L->cur[i].goal_done) step_r += 0.15f;
        g = step_r + GD_GAMMA * g;
        L->cur[i].ret = g;
        ret_sum += (double)g;
    }
    if (L->cur_n > 0) {
        float ep_mean = (float)(ret_sum / (double)L->cur_n);
        double var = 0.0;
        for (int i = 0; i < L->cur_n; i++) {
            double d = (double)L->cur[i].ret - (double)ep_mean;
            var += d * d;
        }
        float ep_std = sqrtf((float)(var / (double)L->cur_n) + 1e-4f);
        if (!L->has_baseline) {
            L->return_baseline = ep_mean;
            L->return_std = ep_std;
            L->has_baseline = 1;
        } else {
            L->return_baseline = 0.85f * L->return_baseline + 0.15f * ep_mean;
            L->return_std = 0.85f * L->return_std + 0.15f * ep_std;
        }
        L->return_count++;
        for (int i = 0; i < L->cur_n; i++)
            L->cur[i].adv = (L->cur[i].ret - L->return_baseline) / (L->return_std + 1e-4f);
    }

    if (L->legacy_parity) legacy_shadow_returns(L);

    /* Persistent experience state: append episode to replay buffer */
    gd_ep_t *slot = &L->eps[L->ep_head];
    memcpy(slot->d, L->cur, (size_t)L->cur_n * sizeof(gd_dec_t));
    slot->n = L->cur_n; slot->total = episode_reward;
    L->ep_head = (L->ep_head + 1) % GD_REPLAY_EPISODES;
    if (L->ep_count < GD_REPLAY_EPISODES) L->ep_count++;
    L->cur_n = 0;
    push_hist(L->rew_hist, &L->rew_n, episode_reward);
    if (L->legacy_parity) lg_draws = legacy_shadow_pool_draws(L);

    int total = 0; double sum = 0;
    for (int e = 0; e < L->ep_count; e++) {
        total += L->eps[e].n;
        for (int i = 0; i < L->eps[e].n; i++) sum += L->eps[e].d[i].ret;
    }
    int dream_rc = 0;
    int ran_dream = 0;
    if (total >= 8) {
        float thresh = (L->arm >= GD_ARM_M3 && L->has_baseline)
            ? (L->return_baseline - 0.10f * L->return_std)
            : (float)(sum / total);
        gd_dec_t pool[512]; int np = 0;
        for (int e = 0; e < L->ep_count && np < 512; e++)
            for (int i = 0; i < L->eps[e].n && np < 512; i++)
                if (L->eps[e].d[i].ret >= thresh) pool[np++] = L->eps[e].d[i];
        if (np < 8) {
            for (int e = 0; e < L->ep_count && np < 64; e++)
                for (int i = 0; i < L->eps[e].n && np < 64; i++) pool[np++] = L->eps[e].d[i];
        }
        int hh_review = (L->hh_steps && L->hh_n > 0);
        if (np < 8 && hh_review) {
            /* M8: a hand-hold review runs even before the replay pool fills; the pool is
             * then the first few recorded decisions, shuffled exactly as usual. */
            np = 0;
            for (int e = 0; e < L->ep_count && np < 8; e++)
                for (int i = 0; i < L->eps[e].n && np < 8; i++) pool[np++] = L->eps[e].d[i];
            if (np == 0) { memset(&pool[0], 0, sizeof pool[0]); np = 1; }
        }
        if (np >= 8 || (hh_review && np >= 1)) {
            int idx[512]; for (int i = 0; i < np; i++) idx[i] = i;
            rng_before_shuffle = L->rng;
            actual_draws = np - 1;
            for (int i = np - 1; i > 0; i--) {
                int j = (int)(gen_rng_uniform(&L->rng) * (i + 1));
                if (j > i) j = i;
                int tmp = idx[i]; idx[i] = idx[j]; idx[j] = tmp;
            }
            int ns = np > GD_BATCH_MAX ? GD_BATCH_MAX : np;
            if (L->xd_on) L->xd_pool_n = np;
            int nva = ns / 4; if (nva < 4) nva = 4; if (nva >= ns) nva = ns / 2;
            int ntr = ns - nva; if (ntr > GD_BATCH_MAX) ntr = GD_BATCH_MAX;
            if (nva > GD_BATCH_MAX) nva = GD_BATCH_MAX;
            gen_example tr[GD_BATCH_MAX], va[GD_BATCH_MAX];
            float tr_w[GD_BATCH_MAX];
            {
                int ecnt = 0;
                double wsum_elig = 0.0, ret_sum_b = 0.0;
                uint64_t bhash = 14695981039346656037ULL;
                for (int i = 0; i < ntr; i++) {
                    const gd_dec_t *d = &pool[idx[i]];
                    make_example(d, &tr[i]);
                    float w = xd_step_weight(L, d);
                    tr_w[i] = w;
                    if (w > 0.0f) ecnt++;
                    wsum_elig += (double)w;
                    ret_sum_b += (double)d->ret;
                    for (int t = 0; t < GD_TOKENS; t++) {
                        bhash ^= (uint64_t)(uint32_t)d->tok[t];
                        bhash *= 1099511628211ULL;
                    }
                    bhash ^= (uint64_t)(uint32_t)d->action;
                    bhash *= 1099511628211ULL;
                }
                snprintf(L->xd.elig_rule_version, sizeof L->xd.elig_rule_version, "%s", gd_elig_rule_version(L));
                L->xd.elig_count = ecnt;
                L->xd.elig_total = ntr;
                L->xd.elig_frac = ntr > 0 ? (double)ecnt / (double)ntr : 0.0;
                L->xd.elig_weight_sum = wsum_elig;
                L->xd.elig_weight_mean = ntr > 0 ? wsum_elig / (double)ntr : 0.0;
                L->xd.train_batch_hash = bhash;
                L->xd.train_batch_ret_mean = ntr > 0 ? ret_sum_b / (double)ntr : 0.0;
            }
            for (int i = 0; i < nva; i++)
                make_example(&pool[idx[ntr % ns == 0 ? i : (ntr + i) % ns]], &va[i]);
            if (L->xd_on) { L->xd_train_n = ntr; L->xd_val_n = nva; }
            L->hh_batch_samples = 0;
            if (L->hh_steps && L->hh_n > 0 && L->hh_mix > 0.0f) {
                /* M7 hand-hold: replace a mix fraction of the TRAINING batch with human
                 * demonstration (tok, action) examples, weighted as positive-advantage
                 * demonstrations. Validation split and Mjolnir's dream gate are unchanged.
                 * Uses a private RNG so the learner's exploration RNG stream is untouched. */
                const hh_step_t *demo = (const hh_step_t *)L->hh_steps;
                int nd = (int)(L->hh_mix * (float)ntr + 0.5f);
                if (nd < 1) nd = 1;
                if (nd > ntr) nd = ntr;
                static gd_dec_t hh_keep[GD_BATCH_MAX];
                for (int k = 0; k < nd; k++) {
                    L->hh_rng = L->hh_rng * 6364136223846793005ULL + 1442695040888963407ULL;
                    int di = (int)((L->hh_rng >> 33) % (uint64_t)L->hh_n);
                    gd_dec_t *ddp = &hh_keep[ntr - 1 - k];
                    memset(ddp, 0, sizeof *ddp);
                    memcpy(ddp->tok, demo[di].tok, sizeof ddp->tok);
                    build_right_tokens(L->arm, ddp->tok, ddp->tokR);
                    ddp->action = demo[di].action;
                    ddp->goal_id = demo[di].goal_id;
                    make_example(ddp, &tr[ntr - 1 - k]);
                    tr_w[ntr - 1 - k] = 2.0f; /* positive-advantage demonstration weight */
                }
                L->hh_batch_samples = nd;
                L->hh_batch_total += nd;
            }
            if (L->xd_on) L->xd_prep_s = now_s() - L->xd_t_dream0;
            if (!L->learn_enabled) {
                /* M8 frozen twin: same pool, same shuffle (same RNG draws), same dream
                 * count that drives exploration decay; no gradient, no candidate, no
                 * gate, no journal entry, weights untouched. Baselines are restored
                 * below exactly as after a ROLLBACK. */
                L->dreams++;
                L->last_outcome = "SKIP";
                L->dream_reason = "NO-LEARN TWIN";
                if (L->xd_on) {
                    L->xd.dream_outcome = "SKIP";
                    snprintf(L->xd.rollback_reason, sizeof L->xd.rollback_reason, "NO-LEARN TWIN");
                    L->xd.train_n = L->xd_train_n; L->xd.val_n = L->xd_val_n;
                }
                L->last_weight_delta_l2 = 0.0;
                L->hh_review_steps = 0; L->hh_review_windows = 0;
                dream_rc = 0;
                ran_dream = 0;
            } else {
            dream_rc = run_dream(L, tr, tr_w, ntr, va, nva);
            ran_dream = 1;
            }
            push_hist(L->loss_hist, &L->loss_n, L->last_post);
        }
    }

    /* M5.4: Restore rollback-managed M3 baseline state byte-for-byte on ROLLBACK/ABORT */
    if (L->legacy_parity && (!ran_dream || dream_rc <= 0)) {
        L->lg_has_baseline = lg_snap_has; L->lg_baseline = lg_snap_base;
        L->lg_std = lg_snap_std; L->lg_count = lg_snap_cnt;
    }
    if (!ran_dream || dream_rc <= 0) {
        L->has_baseline = snap_has_base;
        L->return_baseline = snap_base;
        L->return_std = snap_std;
        L->return_count = snap_cnt;
    }

    if (L->legacy_parity && lg_draws != actual_draws && lg_draws >= 0) {
        /* Realign the exploration RNG to the legacy shuffle consumption. */
        L->rng = rng_before_shuffle;
        for (int i = lg_draws; i > 0; i--) (void)gen_rng_uniform(&L->rng);
    } else if (L->legacy_parity && lg_draws < 0 && actual_draws > 0) {
        L->rng = rng_before_shuffle;
    }

    L->train_secs += now_s() - t0;
    if (L->xd_on) {
        gd_dream_telemetry_t *T = &L->xd;
        int total_buf = 0;
        for (int e = 0; e < L->ep_count; e++) total_buf += L->eps[e].n;
        T->experience_steps_total = L->xd_latest_n;
        T->buffer_steps_total = total_buf;
        if (!T->ran && T->dream_outcome && !strcmp(T->dream_outcome, "-")) {
            T->dream_outcome = "NO DREAM";
            snprintf(T->rollback_reason, sizeof T->rollback_reason, "POOL TOO SMALL");
        }
        if (!T->ran) {
            gen_model_digest(L->m, -1, T->committed_weights_sha256);
            T->experience_steps_reviewed = 0;
            T->experience_unique_steps_reviewed = 0;
        }
        if (T->ran && !T->chronological) {
            /* legacy sampled dream: unique reviewed steps are counted against the replay buffer */
            T->experience_coverage_pct = total_buf > 0 ? 100.0 * (double)T->experience_unique_steps_reviewed / (double)total_buf : 0.0;
        } else if (T->ran) {
            T->experience_coverage_pct = T->experience_steps_total > 0
                ? 100.0 * (double)T->experience_unique_steps_reviewed / (double)T->experience_steps_total : 0.0;
        }
        if (T->ran && T->rollback_restored == 1) {
            /* W-10: rollback-managed baseline state must equal its pre-dream snapshot too */
            int base_ok = (L->has_baseline == snap_has_base) &&
                          memcmp(&L->return_baseline, &snap_base, sizeof snap_base) == 0 &&
                          memcmp(&L->return_std, &snap_std, sizeof snap_std) == 0 &&
                          L->return_count == snap_cnt;
            if (L->legacy_parity)
                base_ok = base_ok && L->lg_has_baseline == lg_snap_has &&
                          memcmp(&L->lg_baseline, &lg_snap_base, sizeof lg_snap_base) == 0 &&
                          memcmp(&L->lg_std, &lg_snap_std, sizeof lg_snap_std) == 0 &&
                          L->lg_count == lg_snap_cnt;
            if (!base_ok) T->rollback_restored = 0;
        }
        T->dream_prep_ms = L->xd_prep_s * 1000.0;
        T->dream_eval_ms = L->xd_eval_s * 1000.0;
        T->dream_elapsed_ms = (now_s() - L->xd_t_dream0) * 1000.0;
        T->dream_opt_ms = T->dream_elapsed_ms - T->dream_prep_ms - T->dream_eval_ms;
        if (T->dream_opt_ms < 0.0) T->dream_opt_ms = 0.0;
        if (!T->ran) { T->dream_opt_ms = 0.0; }
    }
    {
        m6_ckpt_meta_t meta;
        meta.magic              = M6_CKPT_MAGIC;
        meta.obs_schema_version = (L->m6_cfg.flags != 0u) ? M6_OBS_SCHEMA_VERSION : 5u;
        meta.feature_flags      = L->m6_cfg.flags;
        meta.token_dim          = GD_TOKENS;
        meta.sensory_cfg_hash   = m6_hash_sensory_config(&L->m6_cfg);
        meta.reward_cfg_hash    = m6_hash_reward_config(&L->m6_cfg);
        gd_checkpoint_save_atomic(L->m, &meta, sizeof(meta), L->ckpt_path);
    }
    gd_learner_status(L, st);
}

void gd_learner_status(gd_learner_t *L, gd_status_t *st)
{
    st->dreams = L->dreams; st->keeps = L->keeps; st->rollbacks = L->rollbacks; st->aborts = L->aborts;
    st->last_loss_pre = L->last_pre; st->last_loss_post = L->last_post;
    memcpy(st->loss_hist, L->loss_hist, sizeof L->loss_hist); st->loss_hist_n = L->loss_n;
    memcpy(st->reward_hist, L->rew_hist, sizeof L->rew_hist); st->reward_hist_n = L->rew_n;
    st->last_outcome = L->last_outcome;
    st->dream_reason = L->dream_reason;
    st->ep_comp = L->ep_comp;
    st->rolling_ep_comp = L->rolling_ep_comp;
    st->parent_eval_comp = L->parent_eval_comp;
    st->cand_eval_comp = L->cand_eval_comp;
    st->eval_delta = L->eval_delta;
    st->eval_digest_mismatches = L->eval_digest_mismatches;
    st->params = gen_model_total_count();
    if (L->journal) gen_journal_head(L->journal, st->journal_head);
    gen_model_digest(L->m, -1, st->weights_digest);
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

void gd_learner_set_heldout(gd_learner_t *L, gd_heldout_eval_fn fn, void *ctx)
{
    if (!L) return;
    L->heldout_fn = fn;
    L->heldout_ctx = ctx;
}

void gd_learner_restore_counters(gd_learner_t *L, int dreams, int keeps, int rollbacks, int aborts,
                                 float rolling_ep_comp, int ep_comp_count)
{
    if (!L) return;
    L->dreams = dreams; L->keeps = keeps; L->rollbacks = rollbacks; L->aborts = aborts;
    if (ep_comp_count > 0) {
        L->rolling_ep_comp = rolling_ep_comp;
        L->ep_comp_count = ep_comp_count;
    }
}

void gd_learner_get_rolling(const gd_learner_t *L, float *rolling_ep_comp, int *ep_comp_count)
{
    if (rolling_ep_comp) *rolling_ep_comp = L ? L->rolling_ep_comp : 0.0f;
    if (ep_comp_count) *ep_comp_count = L ? L->ep_comp_count : 0;
}

const char *gd_learner_ckpt_path(const gd_learner_t *L)
{
    return L ? L->ckpt_path : "";
}

void gd_learner_set_candidate_save(gd_learner_t *L, const char *path)
{
    if (!L) return;
    snprintf(L->cand_save_path, sizeof L->cand_save_path, "%s", path ? path : "");
    L->cand_saved = 0;
}

void gd_learner_handhold_watch_begin(gd_learner_t *L)
{
    /* Per-episode reset for hand-hold watch: drop any unfinished current episode. */
    if (L) L->cur_n = 0;
}

void gd_learner_set_handhold(gd_learner_t *L, const void *steps, int n, float mix)
{
    if (!L) return;
    L->hh_steps = steps; L->hh_n = n; L->hh_mix = mix;
    L->hh_rng = 0x9E3779B97F4A7C15ULL;
    L->hh_batch_samples = 0; L->hh_batch_total = 0;
}

long gd_learner_handhold_batch_samples(const gd_learner_t *L) { return L ? L->hh_batch_samples : 0; }
long gd_learner_handhold_batch_total(const gd_learner_t *L) { return L ? L->hh_batch_total : 0; }
