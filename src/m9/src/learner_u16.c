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

typedef struct { int32_t tok[GD_TOKENS]; int32_t tokR[GD_TOKENS]; int action; float ret; uint8_t is_val; } gd_dec_t;
typedef struct { gd_dec_t *d; int n; float total; uint32_t ep_id; uint8_t is_val; } gd_ep_t;

struct gd_learner {
    gen_model *m;
    gen_config cfg;
    gen_policy pol;
    gen_trace *trace;
    gen_trace *slot_trace;  /* Pass 3, P1: one caller-owned trace per
                             * dispatch slot, pooled in gd_learner_create */
    int slot_trace_n;
    gen_bwd_ws *slot_bwd;   /* Pass 4, FU-2: one caller-owned backward
                             * workspace per dispatch slot, pooled
                             * beside slot_trace in gd_learner_create */
    int slot_bwd_n;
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
    /* parallel scratch: one gradient slot per worker thread (wave-summed in example order) */
    float *slot[GD_THREADS_MAX][GEN_FAM_COUNT];
    float slot_loss[GD_BATCH_MAX];
    char cached_digest[65];
    char run_id[20];
    uint32_t next_ep_id;
    int weights_dirty;
    /* R3-a: create-time backing blocks. dec_block backs cur and
     * every eps[i].d; slot_block backs every slot[i][f];
     * grads_block backs the dream gradient accumulators
     * grads[f]. One allocation each at gd_learner_create's
     * declaration scope, carved by pointer arithmetic there,
     * freed as blocks in gd_learner_free. */
    gd_dec_t *dec_block;
    float *slot_block;
    float *grads_block;
    float *grads[GEN_FAM_COUNT];
    /* Item 4B: the persistent UDEC16 state and its candidate */
    gen_u16state *state;
    gen_u16state *cand_state;
    gen_learn_ws *learn_ws;     /* shared gradient validation workspace */
    gen_model *cm;              /* decoded candidate working storage */
    gen_model *fcand;           /* Seam pass: the working-arithmetic
                                 * candidate, owned by the learner on
                                 * the same terms as cm, created in
                                 * gd_learner_create, freed in
                                 * gd_learner_free, reused across
                                 * dreams (the candidate formation
                                 * writes every parameter of every
                                 * family before any read) */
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

/* ---- static-range parallel dispatch, zero mutexes ----
 * Power of Ten Pass 3, Shape A: the body is selected by tag, never
 * by function pointer. par_body_run is the only route to a body and
 * its switch enumerates every body the dispatch can run. Each part
 * carries its own slot index (slot == part index), assigned by
 * par_for and never derived from the example index, so a part and
 * its per-slot resources stay together whichever thread executes
 * the part, including on the platform fallback paths below. */
typedef enum { PAR_BODY_LOSS, PAR_BODY_GRAD } par_body;
typedef struct {
    gd_learner_t *L;
    const gen_example *b;
    gen_model *m;
    par_body body;
    gen_trace *traces;
} par_task;
typedef struct { par_task *task; int lo, hi, slot; } par_part;

static void loss_one(par_task *task, int slot, int i);
static void grad_one(par_task *task, int slot, int i);

static void par_body_run(par_task *task, int slot, int i)
{
    GEN_ASSERT(task != NULL);
    GEN_ASSERT(slot >= 0 && slot < GD_THREADS_MAX);
    GEN_ASSERT(i >= 0);
    switch (task->body) {
    case PAR_BODY_LOSS: loss_one(task, slot, i); break;
    case PAR_BODY_GRAD: grad_one(task, slot, i); break;
    }
}

#ifdef _WIN32
static DWORD WINAPI par_main(LPVOID p) { par_part *q = (par_part *)p; for (int i = q->lo; i < q->hi; i++) par_body_run(q->task, q->slot, i); return 0; }

/* ---- reusable worker pool ----
 * Workers are started once per learner and parked between dispatches,
 * so a dream's many gradient waves no longer create and join threads
 * for every wave. Each dispatch hands every worker the same part it
 * would have received from CreateThread/pthread_create, so the work
 * split, the slot assignment and the summation order are unchanged.
 * If the pool cannot be started, or a dispatch comes from a learner
 * that does not own it, par_for falls back to creating threads per
 * dispatch exactly as before. */
#define POOL_MAX (GD_THREADS_MAX - 1)
static struct {
    gd_learner_t *owner;
    int n;                       /* parked workers */
    volatile int stop;
    par_part *part[POOL_MAX];
    HANDLE th[POOL_MAX];
    HANDLE go[POOL_MAX];
    HANDLE done[POOL_MAX];
} g_pool;

static DWORD WINAPI pool_worker(LPVOID p)
{
    int k = (int)(intptr_t)p;
    for (;;) {
        WaitForSingleObject(g_pool.go[k], INFINITE);
        if (g_pool.stop) return 0;
        par_main(g_pool.part[k]);
        SetEvent(g_pool.done[k]);
    }
}

static void pool_stop(void)
{
    if (!g_pool.owner) return;
    g_pool.stop = 1;
    for (int k = 0; k < g_pool.n; k++) SetEvent(g_pool.go[k]);
    for (int k = 0; k < g_pool.n; k++) {
        WaitForSingleObject(g_pool.th[k], INFINITE);
        CloseHandle(g_pool.th[k]);
        CloseHandle(g_pool.go[k]);
        CloseHandle(g_pool.done[k]);
    }
    memset(&g_pool, 0, sizeof g_pool);
}

static void pool_start(gd_learner_t *L)
{
    int want = L->threads - 1;
    if (want > POOL_MAX) want = POOL_MAX;
    pool_stop();
    for (int k = 0; k < want; k++) {
        g_pool.go[k] = CreateEvent(NULL, FALSE, FALSE, NULL);
        g_pool.done[k] = CreateEvent(NULL, FALSE, FALSE, NULL);
        if (g_pool.go[k] && g_pool.done[k])
            g_pool.th[k] = CreateThread(NULL, 0, pool_worker, (LPVOID)(intptr_t)k, 0, NULL);
        if (!g_pool.th[k]) {
            g_pool.n = k;
            g_pool.owner = L;
            pool_stop();
            return;
        }
        g_pool.n = k + 1;
    }
    g_pool.owner = want > 0 ? L : NULL;
}
#else
static void *par_main(void *p) {
    par_part *q = (par_part *)p;
    GEN_ASSERT(p != NULL);
    GEN_ASSERT(q->lo <= q->hi);
    for (int i = q->lo; i < q->hi; i++) par_body_run(q->task, q->slot, i);
    return NULL;
}

/* ---- reusable worker pool ----
 * Workers are started once per learner and parked between dispatches,
 * so a dream's many gradient waves no longer create and join threads
 * for every wave. Each dispatch hands every worker the same part it
 * would have received from pthread_create, so the work split, the
 * slot assignment and the summation order are unchanged. If the pool
 * cannot be started, or a dispatch comes from a learner that does not
 * own it, par_for falls back to creating threads per dispatch exactly
 * as before. */
#define POOL_MAX (GD_THREADS_MAX - 1)
static struct {
    gd_learner_t *owner;
    int n;                       /* parked workers */
    int stop;
    unsigned gen;                /* dispatch generation */
    int finished;                /* workers done in this generation */
    int active;                  /* workers assigned in this generation */
    par_part *part[POOL_MAX];
    pthread_t th[POOL_MAX];
    pthread_mutex_t mu;
    pthread_cond_t cv_go;
    pthread_cond_t cv_done;
} g_pool;

static void *pool_worker(void *p)
{
    int k = (int)(intptr_t)p;
    unsigned seen = 0;
    for (;;) {
        pthread_mutex_lock(&g_pool.mu);
        while (!g_pool.stop && g_pool.gen == seen) pthread_cond_wait(&g_pool.cv_go, &g_pool.mu);
        if (g_pool.stop) { pthread_mutex_unlock(&g_pool.mu); return NULL; }
        seen = g_pool.gen;
        pthread_mutex_unlock(&g_pool.mu);
        /* A dispatch may use fewer workers than the pool holds.
         * Unassigned workers skip the work, but still report done so
         * the dispatcher can wait until every worker has finished
         * with this generation before the next one reuses the parts. */
        if (k < g_pool.active)
            par_main(g_pool.part[k]);
        pthread_mutex_lock(&g_pool.mu);
        g_pool.finished++;
        pthread_cond_signal(&g_pool.cv_done);
        pthread_mutex_unlock(&g_pool.mu);
    }
}

static void pool_stop(void)
{
    if (!g_pool.owner) return;
    pthread_mutex_lock(&g_pool.mu);
    g_pool.stop = 1;
    pthread_cond_broadcast(&g_pool.cv_go);
    pthread_mutex_unlock(&g_pool.mu);
    for (int k = 0; k < g_pool.n; k++) pthread_join(g_pool.th[k], NULL);
    pthread_mutex_destroy(&g_pool.mu);
    pthread_cond_destroy(&g_pool.cv_go);
    pthread_cond_destroy(&g_pool.cv_done);
    g_pool.owner = NULL;
    g_pool.n = 0;
}

static void pool_start(gd_learner_t *L)
{
    int want = L->threads - 1;
    if (want > POOL_MAX) want = POOL_MAX;
    pool_stop();
    if (want <= 0) return;
    pthread_mutex_init(&g_pool.mu, NULL);
    pthread_cond_init(&g_pool.cv_go, NULL);
    pthread_cond_init(&g_pool.cv_done, NULL);
    g_pool.stop = 0;
    g_pool.gen = 0;
    g_pool.n = 0;
    for (int k = 0; k < want; k++) {
        if (pthread_create(&g_pool.th[k], NULL, pool_worker, (void *)(intptr_t)k) != 0) {
            g_pool.owner = L;
            pool_stop();
            return;
        }
        g_pool.n = k + 1;
    }
    g_pool.owner = L;
}
#endif

static void par_for(int n, int threads, par_body body, par_task *task)
{
    par_part parts[GD_THREADS_MAX];
    GEN_ASSERT(task != NULL);
    GEN_ASSERT(n >= 0);
    int t;
    if (threads > GD_THREADS_MAX) threads = GD_THREADS_MAX;
    if (threads > n) threads = n;
    task->body = body;
    if (!g_pool.owner && threads > 1 && task->L) pool_start(task->L);
    if (threads <= 1 || n <= 1) { for (int i = 0; i < n; i++) par_body_run(task, 0, i); return; }
    for (t = 0; t < threads; t++) {
        parts[t].task = task;
        parts[t].lo = (int)((long long)n * t / threads);
        parts[t].hi = (int)((long long)n * (t + 1) / threads);
        parts[t].slot = t;
    }
    GEN_ASSERT(parts[0].lo == 0);
    GEN_ASSERT(parts[threads - 1].hi == n);
#ifdef _WIN32
    if (g_pool.owner && g_pool.owner == task->L && g_pool.n >= threads - 1) {
        for (t = 1; t < threads; t++) {
            g_pool.part[t - 1] = &parts[t];
            SetEvent(g_pool.go[t - 1]);
        }
        par_main(&parts[0]);
        for (t = 1; t < threads; t++) WaitForSingleObject(g_pool.done[t - 1], INFINITE);
        return;
    }
    HANDLE h[GD_THREADS_MAX];
    int started = 0;
    for (t = 1; t < threads; t++) {
        h[t] = CreateThread(NULL, 0, par_main, &parts[t], 0, NULL);
        if (!h[t]) { par_main(&parts[t]); h[t] = NULL; }
        started++;
    }
    (void)started;
    par_main(&parts[0]);
    for (t = 1; t < threads; t++) if (h[t]) { WaitForSingleObject(h[t], INFINITE); CloseHandle(h[t]); }
#else
    if (g_pool.owner && g_pool.owner == task->L && g_pool.n >= threads - 1) {
        pthread_mutex_lock(&g_pool.mu);
        for (t = 1; t < threads; t++) g_pool.part[t - 1] = &parts[t];
        g_pool.finished = 0;
        g_pool.active = threads - 1;
        g_pool.gen++;
        pthread_cond_broadcast(&g_pool.cv_go);
        pthread_mutex_unlock(&g_pool.mu);
        par_main(&parts[0]);
        pthread_mutex_lock(&g_pool.mu);
        while (g_pool.finished < g_pool.n) pthread_cond_wait(&g_pool.cv_done, &g_pool.mu);
        pthread_mutex_unlock(&g_pool.mu);
        return;
    }
    pthread_t h[GD_THREADS_MAX];
    int ok[GD_THREADS_MAX];
    for (t = 1; t < threads; t++) ok[t] = pthread_create(&h[t], NULL, par_main, &parts[t]) == 0;
    par_main(&parts[0]);
    for (t = 1; t < threads; t++) {
        if (ok[t])pthread_join(h[t], NULL);
        else par_main(&parts[t]);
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
    GEN_ASSERT(out != NULL);
    strftime(out, 32, "%Y-%m-%dT%H:%M:%SZ", &g);
    GEN_ASSERT(strlen(out) == 20);
}

static uint64_t u16_count_sat(const gen_u16state *s)
{
    GEN_ASSERT(s != NULL);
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
    GEN_ASSERT(s != NULL);
    uint64_t n = 0;
    for (int f = 0; f < GEN_FAM_COUNT; f++) {
        int ng = gen_u16state_groups(s, f);
        for (int g = 0; g < ng; g++)
            if (!(gen_u16state_scale(s, f, g) > 0.f)) n++;
    }
    return n;
}

/* R4-e: gd_learner_create's create-time stages, split out so
 * the create function itself stays within the Rule 4 length.
 * The helpers allocate nothing: every acquiring call stays at
 * gd_learner_create's declaration scope, and a helper only
 * receives storage create already owns. */
/* Carve stage: assign the three create-time backing blocks to
 * the fields they back. Pointer arithmetic only; the wiring
 * loops allocate nothing, as they did inline. */
static void create_carve(gd_learner_t *L, gd_dec_t *dec_block,
                         float *slot_block, float *grads_block, int nslots)
{
    GEN_ASSERT(L != NULL);
    GEN_ASSERT(dec_block != NULL);
    GEN_ASSERT(slot_block != NULL);
    GEN_ASSERT(grads_block != NULL);
    GEN_ASSERT(nslots >= 1 && nslots <= GD_THREADS_MAX);
    L->dec_block = dec_block;
    L->slot_block = slot_block;
    L->grads_block = grads_block;
    L->cur = dec_block;
    for (int i = 0; i < GD_REPLAY_EPISODES; i++)
        L->eps[i].d = dec_block + (size_t)(i + 1) * GD_MAX_EP_DECISIONS;
    {
        size_t off = 0;
        for (int i = 0; i < nslots; i++)
            for (int f = 0; f < GEN_FAM_COUNT; f++) {
                L->slot[i][f] = slot_block + off;
                off += gen_model_family_count(f);
            }
        GEN_ASSERT(off == (size_t)nslots
                          * (size_t)gen_model_total_count());
        off = 0;
        for (int f = 0; f < GEN_FAM_COUNT; f++) {
            L->grads[f] = grads_block + off;
            off += gen_model_family_count(f);
        }
        GEN_ASSERT(off == gen_model_total_count());
    }
}

/* Paths stage: name the learner's save directory and its
 * journal, checkpoint and diagnostics paths, in the original
 * order. */
static int file_exists(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    fclose(f);
    return 1;
}

static int create_paths(gd_learner_t *L, const char *save_dir, int dir_mode)
{
    GEN_ASSERT(L != NULL);
    GEN_ASSERT(save_dir != NULL);
    int n0 = snprintf(L->save_dir, sizeof L->save_dir, "%s", save_dir);
    int n1 = snprintf(L->journal_path, sizeof L->journal_path, "%s/genesis-doom-journal.txt", save_dir);
    int n2 = snprintf(L->ckpt_path, sizeof L->ckpt_path, "%s/genesis-doom-weights.gnck2", save_dir);
    int n3 = snprintf(L->diag_path, sizeof L->diag_path, "%s/u16-diagnostics.csv", save_dir);
    if (n0 < 0 || (size_t)n0 >= sizeof L->save_dir
        || n1 < 0 || (size_t)n1 >= sizeof L->journal_path
        || n2 < 0 || (size_t)n2 >= sizeof L->ckpt_path
        || n3 < 0 || (size_t)n3 >= sizeof L->diag_path) {
        fprintf(stderr, "save_dir path too long: %s\n", save_dir);
        return -1;
    }
    int has_ckpt = file_exists(L->ckpt_path);
    int has_jrn = file_exists(L->journal_path);
    int has_diag = file_exists(L->diag_path);
    if (dir_mode == GD_DIR_STRICT && (has_ckpt || has_jrn || has_diag)) {
        fprintf(stderr, "output directory '%s' already contains a run; pass --resume, --overwrite, or a fresh --save-dir\n", save_dir);
        return -1;
    }
    if (dir_mode == GD_DIR_RESUME && !has_ckpt) {
        fprintf(stderr, "--resume requested but no checkpoint found at '%s'\n", L->ckpt_path);
        return -1;
    }
    if (dir_mode == GD_DIR_OVERWRITE) {
        const char *paths[3] = { L->ckpt_path, L->journal_path, L->diag_path };
        int present[3] = { has_ckpt, has_jrn, has_diag };
        for (int k = 0; k < 3; k++) {
            if (present[k] && remove(paths[k]) != 0) {
                fprintf(stderr, "--overwrite could not delete '%s'\n", paths[k]);
                return -1;
            }
        }
    }
    gd_mkdir(save_dir);
    return 0;
}

/* Grid stage: quantize the seeded initialization onto the
 * grid once, decode the state back into the working model,
 * and count the live state's saturated counts. No allocation:
 * the state and the model are create's own. */
/* Optional headroom initialization (P3-2), off by default so the
 * canonical baseline grid is unchanged. Set before create. */
static int g_u16_headroom = 0;

void gd_learner_use_u16_headroom(int on)
{
    g_u16_headroom = on ? 1 : 0;
}

static void create_grid_init(gd_learner_t *L)
{
    GEN_ASSERT(L != NULL);
    GEN_ASSERT(L->state != NULL && L->m != NULL);
    if (g_u16_headroom)
        gen_u16state_init_from_model_headroom(L->state, L->m, 1.25f, 1e-4f);
    else
        gen_u16state_init_from_model(L->state, L->m);
    gen_u16state_decode(L->state, L->m);
    L->sat_state = u16_count_sat(L->state);
}

/* Diagnostics stage: write the diagnostics file's header and
 * its init row, exactly as inline. The file itself is opened
 * by gd_learner_create; this stage only writes to it. */
static void create_diag_header(gd_learner_t *L)
{
    GEN_ASSERT(L != NULL);
    GEN_ASSERT(L->diag != NULL);
    fprintf(L->diag, "dream,outcome,loss_val_start,loss_val_cand,loss_train_start,moved_proposed,moved_applied,clamp_events,sat_candidate,sat_state,zero_scale_groups,draw_seed\n");
    fprintf(L->diag, "0,init,0,0,0,0,0,0,0,%llu,%llu,%llu\n",
            (unsigned long long)L->sat_state,
            (unsigned long long)u16_count_zero_scale(L->state),
            (unsigned long long)U16_DRAW_SEED_BASE);
    fflush(L->diag);
}

/* Configure stage: set the config and policy, ending in the
 * policy derivation whose result the caller checks exactly
 * as before. No allocation. */
static int create_configure(gd_learner_t *L)
{
    GEN_ASSERT(L != NULL);
    gen_config_init(&L->cfg);
    memset(&L->pol, 0, sizeof L->pol);
    L->pol.freeze_config = GEN_CFG_F2;      /* nothing frozen: train all from scratch */
    for (int f = 0; f < GEN_FAM_COUNT; f++) L->pol.lr[f] = GD_LR;
    L->pol.eps_tol = 0.0f;
    L->pol.grad_norm_bound = 0.0f;
    L->pol.policy_id = "doom-nightmare-dream";
    L->pol.external = 1;
    return gen_policy_derive(&L->pol, &L->cfg);
}

gd_learner_t *gd_learner_create_ex(const char *save_dir, int threads, uint64_t seed, int dir_mode)
{
    int nslots = threads < 1 ? 1 : (threads > GD_THREADS_MAX ? GD_THREADS_MAX : threads);
    gd_learner_t *L = (gd_learner_t *)calloc(1, sizeof(*L));
    gd_dec_t *dec_block = (gd_dec_t *)calloc(
        (GD_REPLAY_EPISODES + 1) * GD_MAX_EP_DECISIONS, sizeof(gd_dec_t));
    float *slot_block = (float *)calloc(
        (size_t)nslots * (size_t)gen_model_total_count(), sizeof(float));
    float *grads_block = (float *)calloc(
        (size_t)gen_model_total_count(), sizeof(float));
    GEN_ASSERT(save_dir != NULL);
    if (!L || !dec_block || !slot_block || !grads_block) {
        free(dec_block); free(slot_block); free(grads_block); free(L);
        return NULL;
    }
    create_carve(L, dec_block, slot_block, grads_block, nslots);
    if (create_paths(L, save_dir, dir_mode) != 0) {
        free(L->dec_block); free(L->slot_block); free(L->grads_block); free(L);
        return NULL;
    }
    L->threads = nslots;
    L->slot_trace_n = nslots;
    L->m = gen_model_create();
    if (!L->m) { free(L->dec_block); free(L->slot_block); free(L->grads_block); free(L); return NULL; }
    L->slot_trace = gen_trace_pool_create(L->slot_trace_n);
    if (!L->slot_trace) { gen_model_free(L->m); free(L->dec_block); free(L->slot_block); free(L->grads_block); free(L); return NULL; }
    /* Pass 4, FU-2: one backward workspace pool per learner,
     * beside the trace pool, same sizing and the same failure
     * shape: free what exists, return NULL. */
    L->slot_bwd_n = L->slot_trace_n;
    L->slot_bwd = gen_bwd_ws_pool_create(L->slot_bwd_n);
    if (!L->slot_bwd) { gen_trace_pool_free(L->slot_trace); gen_model_free(L->m); free(L->dec_block); free(L->slot_block); free(L->grads_block); free(L); return NULL; }
    gen_rng_seed(&L->rng, seed);
    gen_model_init(L->m, &L->rng);          /* from scratch, fp32 scratch */
    /* Item 4B: the seeded initialization is quantized onto the grid
     * once; that quantization fixes the group scales for the whole
     * run. The working model is then the decode of the state, and
     * the fp32 initialization itself is discarded. */
    L->state = gen_u16state_create();
    L->cand_state = gen_u16state_create();
    L->cm = gen_model_create();
    /* Seam pass: the working candidate joins the Item 4B
     * working storage here, on the same terms as cm. */
    L->fcand = gen_model_create();
    L->learn_ws = gen_learn_ws_create();
    if (!L->state || !L->cand_state || !L->cm || !L->fcand || !L->learn_ws) {
        gen_learn_ws_free(L->learn_ws);
        gen_model_free(L->fcand);
        gen_u16state_free(L->state);
        gen_u16state_free(L->cand_state);
        gen_model_free(L->cm);
        /* GZ-05: the two pools join this branch's releases. They
         * were acquired above (slot_trace, then slot_bwd) and the
         * destructor releases both; omitting them here leaked the
         * pools and their internal blocks on exactly this failure
         * path, which no successful run ever exercises. */
        gen_bwd_ws_pool_free(L->slot_bwd);
        gen_trace_pool_free(L->slot_trace);
        gen_model_free(L->m);
        free(L->dec_block); free(L->slot_block); free(L->grads_block);
        free(L);
        return NULL;
    }
    if (dir_mode == GD_DIR_RESUME) {
        /* Restore the stored UDEC16 codes and frozen group scales
         * directly. Rebuilding the grid from the decoded weights
         * would recompute the scales and change the saved model. */
        if (gen_u16state_load(L->state, L->ckpt_path) != 0) {
            fprintf(stderr, "--resume failed to load GNCK2 checkpoint '%s'\n", L->ckpt_path);
            gd_learner_free(L);
            return NULL;
        }
        gen_u16state_decode(L->state, L->m);
        L->sat_state = u16_count_sat(L->state);
    } else {
        create_grid_init(L);
    }
    gen_model_digest(L->m, -1, L->cached_digest);
    {
        unsigned long long rid = ((unsigned long long)time(NULL) << 16) ^ (unsigned long long)(uintptr_t)L;
        snprintf(L->run_id, sizeof L->run_id, "%08llx", rid & 0xffffffffull);
    }
    {
        int diag_existed = file_exists(L->diag_path);
        L->diag = fopen(L->diag_path, dir_mode == GD_DIR_RESUME ? "a" : "w");
        if (L->diag && (!diag_existed || dir_mode != GD_DIR_RESUME))
            create_diag_header(L);
    }
    if (create_configure(L) != 0) { gd_learner_free(L); return NULL; }
    L->trace = gen_trace_create();
    L->journal = gen_journal_open(L->journal_path);
    if (!L->trace || !L->journal) { gd_learner_free(L); return NULL; }
    GEN_ASSERT(L->m != NULL && L->state != NULL && L->cand_state != NULL && L->cm != NULL && L->fcand != NULL && L->slot_trace != NULL && L->slot_bwd != NULL);
    L->last_outcome = "-";
    L->weights_dirty = (dir_mode != GD_DIR_RESUME) ? 1 : 0;
    return L;
}

int gd_decision_is_val(uint32_t ep_id, int i, int n)
{
    if (ep_id == 1u) return i >= (n * 3) / 4;
    return (ep_id >= 2u && (ep_id % 4u) == 2u) ? 1 : 0;
}

gd_learner_t *gd_learner_create(const char *save_dir, int threads, uint64_t seed)
{
    return gd_learner_create_ex(save_dir, threads, seed, GD_DIR_STRICT);
}

int gd_learner_save_checkpoint(gd_learner_t *L)
{
    GEN_ASSERT(L != NULL && L->state != NULL);
    if (!L->weights_dirty) return 0; /* nothing changed since the last save */
    if (gen_u16state_save(L->state, NULL, 0, L->ckpt_path) != 0) {
        fprintf(stderr, "gd_learner_save_checkpoint: failed: %s\n", L->ckpt_path);
        return -1;
    }
    L->weights_dirty = 0;
    return 0;
}

void gd_learner_free(gd_learner_t *L)
{
    if (!L) return;
    if (g_pool.owner == L) pool_stop();
    if (L->journal) gen_journal_close(L->journal);
    if (L->diag) fclose(L->diag);
    gen_u16state_free(L->state);
    gen_u16state_free(L->cand_state);
    gen_learn_ws_free(L->learn_ws);
    gen_model_free(L->cm);
    gen_model_free(L->fcand);
    gen_model_free(L->m);
    gen_trace_free(L->trace);
    gen_trace_pool_free(L->slot_trace);
    gen_bwd_ws_pool_free(L->slot_bwd);
    /* R3-a: cur, the episode arrays, the gradient slots, and the
     * dream accumulators are carvings of the three create-time
     * blocks, not separate allocations; the blocks are what is
     * freed. */
    free(L->dec_block);
    free(L->slot_block);
    free(L->grads_block);
    free(L);
}

static void make_example(const gd_dec_t *d, gen_example *ex)
{
    GEN_ASSERT(d != NULL);
    GEN_ASSERT(ex != NULL);
    GEN_ASSERT(d->action >= 0 && d->action < GD_NACTIONS);
    ex->x = d->tok; ex->T = GD_TOKENS; ex->xL = d->tok; ex->xR = d->tokR; ex->target = d->action;
    GEN_ASSERT(ex->T == GD_TOKENS && ex->target == d->action);
}

/* ---- affect: numeric indices -> a distribution over the 34 PCHIE categories ---- */
static const int CAT_POS[] = {18, 23, 25, 26, 29, 33};           /* Excitement Joy Pride Relief Satisfaction Triumph */
static const int CAT_NEG[] = {4, 5, 13, 19, 21, 28};             /* Anger Anxiety Disappointment Fear Horror Sadness */
static const int CAT_NEU[] = {8, 9, 10, 22};                     /* Boredom Calmness Confusion Interest */

static void fill_affect(gd_learner_t *L, gd_status_t *st)
{
    GEN_ASSERT(L != NULL);
    GEN_ASSERT(st != NULL);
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
        memcpy(st->probe_abs, pr.absolute_probability, sizeof st->probe_abs);
    }
    st->stability = 0.35f * conf + 0.25f * (agree > 0 ? agree : 0) + 0.25f * st->idx_calm + 0.15f * st->idx_reward;
    st->stability_trend = st->stability - L->prev_stability;
    L->prev_stability = st->stability;
    if (st->doom.dead) st->affect = "DOWN (dead)";
    else if (st->doom.health < 30 || st->doom.damagecount > 0) st->affect = v < 0 ? "STRAINED" : "HURT";
    else if (v > 0.25f && conf > 0.3f) st->affect = "ENGAGED";
    else if (st->stability > 0.6f) st->affect = "STEADY";
    else st->affect = "UNCERTAIN";
    GEN_ASSERT(st->affect != NULL);
}

static float clampf(float x) { return x < 0 ? 0 : (x > 1 ? 1 : x); }

int gd_learner_act(gd_learner_t *L, const int32_t tok[GD_TOKENS], gd_status_t *st, int explore)
{
    GEN_ASSERT(L != NULL);
    GEN_ASSERT(tok != NULL);
    GEN_ASSERT(st != NULL);
    GEN_ASSERT(L->m != NULL && L->trace != NULL);
    gd_dec_t d; gen_example ex;
    float mx = -1e30f, sum = 0.f;
    int best = 0;
    memcpy(d.tok, tok, sizeof d.tok);
    for (int i = 0; i < GD_TOKENS; i++) d.tokR[i] = tok[GD_TOKENS - 1 - i];
    d.action = 0;
    make_example(&d, &ex);
    gen_trace_forward(L->m, &L->cfg, &ex, L->trace);
    for (int a = 0; a < GD_NACTIONS; a++) if (L->trace->logits[a] > mx) mx = L->trace->logits[a];
    for (int a = 0; a < GD_NACTIONS; a++) { st->probs[a] = expf(L->trace->logits[a] - mx); sum += st->probs[a]; }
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
    GEN_ASSERT(st->action >= 0 && st->action < GD_NACTIONS);
    return st->action;
}

void gd_learner_record(gd_learner_t *L, const int32_t tok[GD_TOKENS], int action, float reward)
{
    GEN_ASSERT(L != NULL);
    GEN_ASSERT(tok != NULL);
    GEN_ASSERT(action >= 0 && action < GD_NACTIONS);
    if (L->cur_n >= GD_MAX_EP_DECISIONS) return;
    gd_dec_t *d = &L->cur[L->cur_n++];
    memcpy(d->tok, tok, sizeof d->tok);
    for (int i = 0; i < GD_TOKENS; i++) d->tokR[i] = tok[GD_TOKENS - 1 - i];
    d->action = action;
    d->ret = reward; /* replaced by discounted return at episode end */
}

static void push_hist(float *h, int *n, float v)
{
    GEN_ASSERT(h != NULL);
    GEN_ASSERT(n != NULL);
    GEN_ASSERT(*n >= 0 && *n <= 64);
    if (*n < 64) h[(*n)++] = v;
    else { memmove(h, h + 1, 63 * sizeof(float)); h[63] = v; }
}

/* ---- threaded batch gradient ---- */
static void grad_one(par_task *g, int slot, int i)
{
    GEN_ASSERT(g != NULL);
    GEN_ASSERT(g->L != NULL);
    GEN_ASSERT(slot >= 0 && slot < GD_THREADS_MAX);
    GEN_ASSERT(i >= 0 && i < GD_THREADS_MAX);
    gd_learner_t *L = g->L;
    L->slot_loss[slot] = gen_batch_grad_into(L->m, &L->cfg, &g->b[i], 1,
                                             L->slot[slot],
                                             L->slot_bwd + slot);
}
static void loss_one(par_task *g, int slot, int i)
{
    GEN_ASSERT(g != NULL);
    GEN_ASSERT(g->traces != NULL);
    GEN_ASSERT(slot >= 0 && slot < GD_THREADS_MAX);
    GEN_ASSERT(i >= 0 && i < GD_BATCH_MAX);
    g->L->slot_loss[i] = gen_trace_forward(g->m, &g->L->cfg, &g->b[i],
                                           g->traces + slot);
}

static float threaded_batch_loss(gd_learner_t *L, gen_model *m, const gen_example *b, int n)
{
    GEN_ASSERT(L != NULL);
    GEN_ASSERT(m != NULL);
    GEN_ASSERT(b != NULL);
    GEN_ASSERT(n >= 1);
    GEN_ASSERT(L->slot_trace != NULL);
    par_task g = {L, b, m, PAR_BODY_LOSS, L->slot_trace};
    double s = 0;
    par_for(n, L->threads, PAR_BODY_LOSS, &g);
    for (int i = 0; i < n; i++) s += L->slot_loss[i];
    return (float)(s / n);
}

/* R4-e: run_dream's separable phases, split out so the dream
 * function itself stays within the Rule 4 length. The dispatch
 * and reduction phase is not among them: it stays whole inside
 * run_dream, in its original order, with no per-range or
 * per-stage partial sums anywhere in the new structure. The
 * helpers allocate nothing and reorder no floating point
 * operation; each runs at exactly the point its code ran
 * inline. */
/* Candidate phase: form the SGD candidate in the working
 * arithmetic, quantize it onto the grid under this arm's rule
 * (the single rounding point of the transaction), decode the
 * candidate state, and digest both candidate forms. */
static void dream_quantize(gd_learner_t *L, float *grads[GEN_FAM_COUNT],
                           uint64_t seed, char candd[65], char dec_cand[65],
                           gen_u16_diag *diag)
{
    GEN_ASSERT(L != NULL);
    GEN_ASSERT(grads != NULL);
    GEN_ASSERT(diag != NULL);
    GEN_ASSERT(L->fcand != NULL && L->state != NULL && L->cm != NULL);
    gen_opt opt;
    gen_model *fcand;
    gen_opt_init(&opt, L->pol.trainable, L->pol.lr);
    /* Seam pass: the learner-owned working candidate, reused
     * across dreams; the candidate formation below writes
     * every element of every family, and the quantization
     * reads it only after that write. It is freed in
     * gd_learner_free, not here. */
    fcand = L->fcand;
    gen_opt_candidate(L->m, &opt, grads, fcand);
    /* The single rounding point of the transaction: the working
     * candidate is quantized onto the grid under this arm's rule. */
    gen_u16state_apply_update(L->state, fcand,
                              U16_ARM_STOCH ? GEN_U16_STOCH : GEN_U16_RNE,
                              seed, L->cand_state, diag);
    gen_u16state_decode(L->cand_state, L->cm);
    gen_u16state_digest(L->cand_state, candd);
    gen_model_digest(L->cm, -1, dec_cand);
    GEN_ASSERT(strlen(candd) == 64 && strlen(dec_cand) == 64);
}

/* Journal phase: append the dream's record to the journal,
 * with the same fields in the same order as inline. Returns the
 * gen_journal_append result: GZ-04 makes a successful append a
 * prerequisite for the commit in run_dream. */
static int dream_journal(gd_learner_t *L, const char *txn, const char *when,
                          const char *startd, const char *candd,
                          const char *dec_start, const char *dec_cand,
                          float vstart, float vpost, float tloss,
                          int ntr, int nva, int accepted,
                          const gen_u16_diag *diag, uint64_t seed)
{
    GEN_ASSERT(L != NULL);
    GEN_ASSERT(txn != NULL);
    GEN_ASSERT(when != NULL);
    GEN_ASSERT(startd != NULL);
    GEN_ASSERT(candd != NULL);
    GEN_ASSERT(dec_start != NULL && dec_cand != NULL);
    GEN_ASSERT(diag != NULL);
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
             (unsigned long long)diag->proposed_moved,
             (unsigned long long)diag->clamp_events,
             (unsigned long long)diag->sat_candidate);
    memset(&rec, 0, sizeof rec);
    rec.txn = txn; rec.when = when; rec.kind = "learn"; rec.policy = L->pol.policy_id;
    rec.grader = "acceptance-rule"; rec.batch = "doom-nightmare-replay"; rec.start = startd;
    rec.candidate = candd; rec.update = "fams=LRCWAM;opt=sgd;grid=udec16"; rec.loss_pre = lpre; rec.loss_post = lpost;
    rec.shift = "-"; rec.gates = "threaded-batch"; rec.outcome = accepted ? "accepted" : "rolled-back";
    rec.notes = notes;
    return gen_journal_append(L->journal, &rec);
}

/* Diagnostics phase: append the dream's row to the
 * diagnostics file, with the same fields in the same order
 * as inline. outcome is the dream's result code: 1 KEEP,
 * 0 ROLLBACK, -1 ABORT (the GZ-04 journal-failure abort). */
static void dream_diag_write(gd_learner_t *L, int outcome,
                             float vstart, float vpost, float tloss,
                             const gen_u16_diag *diag, uint64_t seed)
{
    GEN_ASSERT(L != NULL);
    GEN_ASSERT(diag != NULL);
    GEN_ASSERT(L->diag != NULL);
    fprintf(L->diag, "%d,%s,%.6f,%.6f,%.6f,%llu,%llu,%llu,%llu,%llu,%llu,%llu\n",
            L->dreams, outcome > 0 ? "KEEP" : outcome == 0 ? "ROLLBACK" : "ABORT",
            (double)vstart, (double)vpost, (double)tloss,
            (unsigned long long)diag->proposed_moved,
            (unsigned long long)(outcome > 0 ? diag->proposed_moved : 0),
            (unsigned long long)diag->clamp_events,
            (unsigned long long)diag->sat_candidate,
            (unsigned long long)L->sat_state,
            (unsigned long long)diag->zero_scale_groups,
            (unsigned long long)seed);
    fflush(L->diag);
}

/* One dream = one learn transaction, on the grid. The gradient and
 * the SGD candidate are formed in the working arithmetic exactly as
 * in learner.c's threaded path; the candidate is then quantized onto
 * the grid, decoded, and validated in its decoded form. Returns 1
 * KEEP, 0 ROLLBACK, -1 ABORT. */
static int run_dream(gd_learner_t *L, const gen_example *tr, int ntr, const gen_example *va, int nva)
{
    GEN_ASSERT(L != NULL);
    GEN_ASSERT(tr != NULL);
    GEN_ASSERT(va != NULL);
    GEN_ASSERT(ntr >= 1 && ntr <= GD_BATCH_MAX);
    GEN_ASSERT(nva >= 1 && nva <= GD_BATCH_MAX);
    char txn[48], when[32], startd[65], candd[65], dec_start[65], dec_cand[65];
    float *grads[GEN_FAM_COUNT];
    float vstart, vpost, tloss = 0;
    int accepted;
    gen_u16_diag diag;
    uint64_t seed;
    L->dreams++;
    seed = U16_DRAW_SEED_BASE + (uint64_t)(L->dreams - 1);
    snprintf(txn, sizeof txn, "doom-%s-dream-%04d", L->run_id, L->dreams);
    utc_now(when);
    gen_u16state_digest(L->state, startd);
    gen_model_digest(L->m, -1, dec_start);
    /* R3-a: the accumulators are the learner-owned arrays carved
     * from grads_block in gd_learner_create. The per-dream
     * callocs that stood here (unchecked; the gcc -fanalyzer
     * true null-dereference findings of Pass R10) are gone. The
     * memsets supply the zeroing the callocs provided, at the
     * same point in the dream, before the same accumulation in
     * the same order; the arrays are touched only by this
     * thread (the dispatch writes the per-example slots, the
     * accumulation and averaging below run after the join). */
    for (int f = 0; f < GEN_FAM_COUNT; f++) {
        grads[f] = L->grads[f];
        memset(grads[f], 0, gen_model_family_count(f) * sizeof(float));
    }
    {
        for (int base = 0; base < ntr; base += L->slot_trace_n) {
            int w = ntr - base;
            if (w > L->slot_trace_n) w = L->slot_trace_n;
            par_task g = {L, tr + base, NULL, PAR_BODY_GRAD, L->slot_trace};
            par_for(w, L->threads, PAR_BODY_GRAD, &g);
            for (int s = 0; s < w; s++) {
                tloss += L->slot_loss[s];
                for (int f = 0; f < GEN_FAM_COUNT; f++) {
                    size_t cnt = gen_model_family_count(f);
                    for (size_t k = 0; k < cnt; k++) grads[f][k] += L->slot[s][f][k];
                }
            }
        }
        for (int f = 0; f < GEN_FAM_COUNT; f++) {
            size_t cnt = gen_model_family_count(f);
            for (size_t k = 0; k < cnt; k++) grads[f][k] /= (float)ntr;
        }
        tloss /= (float)ntr;
    }
    /* Same gradient validation as the FP32 learner: finite-difference
     * probe and norm bound. A rejected gradient aborts the dream and
     * leaves the incumbent state untouched. */
    if (!gen_learn_validate_grad_into(L->m, &L->cfg, &L->pol, tr, (size_t)ntr, grads, L->learn_ws)) {
        if (L->journal) {
            gen_journal_record rec;
            memset(&rec, 0, sizeof rec);
            rec.txn = txn; rec.when = when; rec.kind = "learn"; rec.policy = L->pol.policy_id;
            rec.grader = "gradient-validation"; rec.batch = "doom-nightmare-replay"; rec.start = startd;
            rec.candidate = "-"; rec.update = "-"; rec.loss_pre = "-"; rec.loss_post = "-";
            rec.shift = "-"; rec.gates = "fd-probe+norm"; rec.outcome = "aborted";
            rec.notes = "gradient validation failed";
            gen_journal_append(L->journal, &rec);
        }
        L->aborts++; L->last_outcome = "ABORT";
        return -1;
    }
    dream_quantize(L, grads, seed, candd, dec_cand, &diag);
    vstart = threaded_batch_loss(L, L->m, va, nva);
    vpost = threaded_batch_loss(L, L->cm, va, nva);
    accepted = isfinite(vstart) && isfinite(vpost) && vpost <= vstart + L->pol.eps_tol;
    /* GZ-04: a successful journal append is a prerequisite for
     * the commit. On append failure the dream aborts explicitly
     * and the incumbent state (grid and decoded weights) is
     * preserved. */
    int journal_ok = 1;
    if (L->journal) journal_ok = dream_journal(L, txn, when, startd, candd, dec_start, dec_cand, vstart, vpost, tloss, ntr, nva, accepted, &diag, seed) == 0;
    L->last_pre = vstart; L->last_post = vpost;
    if (!journal_ok) {
        L->aborts++; L->last_outcome = "ABORT";
        if (L->diag) dream_diag_write(L, -1, vstart, vpost, tloss, &diag, seed);
        return -1;
    }
    if (accepted) {
        gen_u16state_copy(L->state, L->cand_state);
        L->sat_state = diag.sat_candidate;
        for (int f = 0; f < GEN_FAM_COUNT; f++)
            memcpy(gen_model_params(L->m, f), gen_model_params_const(L->cm, f), gen_model_family_count(f) * sizeof(float));
        memcpy(L->cached_digest, dec_cand, 65);
        L->weights_dirty = 1;
        L->keeps++; L->last_outcome = "KEEP";
    } else { L->rollbacks++; L->last_outcome = "ROLLBACK"; }
    if (L->diag) dream_diag_write(L, accepted, vstart, vpost, tloss, &diag, seed);
    return accepted;
}

void gd_learner_dream(gd_learner_t *L, gd_status_t *st, float episode_reward)
{
    GEN_ASSERT(L != NULL);
    GEN_ASSERT(st != NULL);
    GEN_ASSERT(L->ep_head >= 0 && L->ep_head < GD_REPLAY_EPISODES);
    gd_ep_t *e = &L->eps[L->ep_head];
    double t0 = now_s();
    int n = L->cur_n;
    GEN_ASSERT(n >= 0 && n <= GD_MAX_EP_DECISIONS);
    /* discounted returns */
    float g = 0;
    for (int i = n - 1; i >= 0; i--) { g = L->cur[i].ret + GD_GAMMA * g; L->cur[i].ret = g; }
    L->next_ep_id++;
    e->ep_id = L->next_ep_id;
    e->is_val = (e->ep_id >= 2 && (e->ep_id % 4u) == 2u) ? 1u : 0u;
    for (int i = 0; i < n; i++) {
        L->cur[i].is_val = (uint8_t)gd_decision_is_val(e->ep_id, i, n);
    }
    memcpy(e->d, L->cur, (size_t)n * sizeof(gd_dec_t));
    e->n = n; e->total = episode_reward;
    L->ep_head = (L->ep_head + 1) % GD_REPLAY_EPISODES;
    if (L->ep_count < GD_REPLAY_EPISODES) L->ep_count++;
    L->cur_n = 0;
    push_hist(L->rew_hist, &L->rew_n, episode_reward);

    {
        static gd_dec_t tr_pool[GD_REPLAY_EPISODES * GD_MAX_EP_DECISIONS];
        static gd_dec_t va_pool[GD_REPLAY_EPISODES * GD_MAX_EP_DECISIONS];
        static int tr_idx[GD_REPLAY_EPISODES * GD_MAX_EP_DECISIONS];
        static int va_idx[GD_REPLAY_EPISODES * GD_MAX_EP_DECISIONS];
        int n_tr_all = 0, n_va_all = 0;
        double tr_mean = 0.0, va_mean = 0.0;
        for (int k = 0; k < L->ep_count; k++) {
            for (int i = 0; i < L->eps[k].n; i++) {
                const gd_dec_t *d = &L->eps[k].d[i];
                if (d->is_val) { va_pool[n_va_all++] = *d; va_mean += d->ret; }
                else           { tr_pool[n_tr_all++] = *d; tr_mean += d->ret; }
            }
        }
        if (n_tr_all >= 4 && n_va_all >= 2) {
            int ntr_s = 0, nva_s = 0;
            tr_mean /= n_tr_all;
            va_mean /= n_va_all;
            for (int i = 0; i < n_tr_all; i++) if (tr_pool[i].ret > tr_mean) tr_idx[ntr_s++] = i;
            for (int i = 0; i < n_va_all; i++) if (va_pool[i].ret > va_mean) va_idx[nva_s++] = i;
            for (int i = ntr_s - 1; i > 0; i--) {
                int j = (int)(gen_rng_next(&L->rng) % (uint64_t)(i + 1));
                int t = tr_idx[i]; tr_idx[i] = tr_idx[j]; tr_idx[j] = t;
            }
            for (int i = nva_s - 1; i > 0; i--) {
                int j = (int)(gen_rng_next(&L->rng) % (uint64_t)(i + 1));
                int t = va_idx[i]; va_idx[i] = va_idx[j]; va_idx[j] = t;
            }
            if (ntr_s >= 4 && nva_s >= 2) {
                gen_example tr[GD_BATCH_MAX], va[GD_BATCH_MAX];
                int ntr = ntr_s > GD_BATCH_MAX ? GD_BATCH_MAX : ntr_s;
                int nva = nva_s > GD_BATCH_MAX / 2 ? GD_BATCH_MAX / 2 : nva_s;
                for (int i = 0; i < ntr; i++) make_example(&tr_pool[tr_idx[i]], &tr[i]);
                for (int i = 0; i < nva; i++) make_example(&va_pool[va_idx[i]], &va[i]);
                int rc = run_dream(L, tr, ntr, va, nva);
                push_hist(L->loss_hist, &L->loss_n, L->last_post);
                if (rc == 1) gd_learner_save_checkpoint(L);
            }
        }
    }
    L->train_secs += now_s() - t0;
    gd_learner_status(L, st);
}

void gd_learner_status(gd_learner_t *L, gd_status_t *st)
{
    GEN_ASSERT(L != NULL);
    GEN_ASSERT(st != NULL);
    st->dreams = L->dreams; st->keeps = L->keeps; st->rollbacks = L->rollbacks; st->aborts = L->aborts;
    st->last_loss_pre = L->last_pre; st->last_loss_post = L->last_post;
    memcpy(st->loss_hist, L->loss_hist, sizeof L->loss_hist); st->loss_hist_n = L->loss_n;
    memcpy(st->reward_hist, L->rew_hist, sizeof L->rew_hist); st->reward_hist_n = L->rew_n;
    st->last_outcome = L->last_outcome;
    st->params = gen_model_total_count();
    if (L->journal) gen_journal_head(L->journal, st->journal_head);
    memcpy(st->weights_digest, L->cached_digest, 65);
    GEN_ASSERT(strlen(st->weights_digest) == 64);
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

int gd_learner_verify_journal(gd_learner_t *L) {
    GEN_ASSERT(L != NULL);
    return gen_journal_verify_file(L->journal_path);
}
const char *gd_learner_journal_path(gd_learner_t *L) {
    GEN_ASSERT(L != NULL);
    return L->journal_path;
}
double gd_learner_train_seconds(gd_learner_t *L) {
    GEN_ASSERT(L != NULL);
    return L->train_secs;
}
