/* Genesis miniature: controlled task generators (charter S3),
 * version GEN_TASK_GEN_VERSION. Fixed seeded generators:
 *
 * T1 symbol continuation: a seeded order-1 Markov chain over V=128
 * (each symbol's successor distribution is a seeded sparse mix);
 * the sequence is a walk, the target is the next symbol.
 * T2 split information: shared filler from the T1 chain; positions
 * 1 and T-2 are designated. The left view carries p at position 1
 * and a mask symbol at T-2; the right view carries a mask at 1 and
 * q at T-2; the shared sequence carries the mask at both. Target =
 * (p + q) mod V. Neither view, nor the shared sequence, determines
 * the target.
 * T3 counting: position 0 is the query symbol; the remainder is
 * uniform random symbols; target = count of the query symbol in the
 * remainder (a label in 0..T-1, hence in 0..31 for T <= 32). */
#include "genesis/gen_tasks.h"
#include "gen_internal.h"

#include <stdlib.h>
#include <string.h>

#define GEN_MASK_TOKEN 0

/* Chain tables from a fixed generator seed (Pass R4-d stage: the
 * tables and their ready flag stay owned by
 * gen_dataset_generate_into; this stage fills them once, in the
 * original order). */
static void dataset_chain_init(int32_t *next1, int32_t *next2,
                               int *ready) {
    GEN_ASSERT(next1 != NULL && next2 != NULL && ready != NULL);
    if (*ready) return;
    gen_rng cr;
    gen_rng_seed(&cr, 0xC0FFEE11ull);
    int32_t perm[GEN_V];
    for (int i = 0; i < GEN_V; i++) perm[i] = i;
    for (int i = GEN_V - 1; i > 0; i--) {
        int j = (int)(gen_rng_next(&cr) % (uint64_t)(i + 1));
        GEN_ASSERT(j >= 0 && j <= i);
        int32_t tmp = perm[i];
        perm[i] = perm[j];
        perm[j] = tmp;
    }
    for (int i = 0; i < GEN_V; i++) {
        next1[i] = perm[i];
        next2[i] = (int32_t)(gen_rng_next(&cr) % GEN_V);
    }
    *ready = 1;
}

/* The shared Markov walk over the chain tables (T1 and T2 fill). */
static void dataset_walk(int32_t *x, int T, gen_rng *rng,
                         const int32_t *next1, const int32_t *next2,
                         int32_t *target) {
    GEN_ASSERT(x != NULL && rng != NULL && next1 != NULL && next2 != NULL && target != NULL);
    GEN_ASSERT(T >= 1);
    int32_t cur = (int32_t)(gen_rng_next(rng) % GEN_V);
    for (int s = 0; s < T; s++) {
        GEN_ASSERT(cur >= 0 && cur < GEN_V);
        x[s] = cur;
        uint64_t u = gen_rng_next(rng) % 4;
        cur = (u == 0) ? next2[cur] : next1[cur];
    }
    *target = cur;
}

static void dataset_gen_t3(int32_t *x, gen_example *e, int T,
                           gen_rng *rng) {
    GEN_ASSERT(x != NULL && e != NULL && rng != NULL);
    GEN_ASSERT(T >= 1);
    int32_t q = (int32_t)(gen_rng_next(rng) % GEN_V);
    x[0] = q;
    int count = 0;
    for (int s = 1; s < T; s++) {
        x[s] = (int32_t)(gen_rng_next(rng) % GEN_V);
        if (x[s] == q) count++;
    }
    e->target = count; /* 0..T-1 <= 31 < GEN_V */
    GEN_ASSERT(e->target >= 0 && e->target < T);
}

static void dataset_gen_t2(int32_t *x, gen_example *e, int T,
                           gen_rng *rng, const int32_t *next1,
                           const int32_t *next2) {
    GEN_ASSERT(x != NULL && e != NULL && rng != NULL && next1 != NULL && next2 != NULL);
    GEN_ASSERT(T >= 4);
    int32_t *xL = x + T;
    int32_t *xR = x + 2 * T;
    int32_t walked = 0;
    dataset_walk(x, T, rng, next1, next2, &walked);
    int32_t p = (int32_t)(gen_rng_next(rng) % GEN_V);
    int32_t q = (int32_t)(gen_rng_next(rng) % GEN_V);
    memcpy(xL, x, (size_t)T * sizeof(int32_t));
    memcpy(xR, x, (size_t)T * sizeof(int32_t));
    x[1] = GEN_MASK_TOKEN;
    x[T - 2] = GEN_MASK_TOKEN;
    xL[1] = p;
    xL[T - 2] = GEN_MASK_TOKEN;
    xR[1] = GEN_MASK_TOKEN;
    xR[T - 2] = q;
    e->xL = xL;
    e->xR = xR;
    e->target = (p + q) % GEN_V;
    GEN_ASSERT(e->target >= 0 && e->target < GEN_V);
}

/* Fill one example for the task; returns -1 for an unknown task,
 * exactly where the monolith rejected it inside its loop. */
static int dataset_gen_one(gen_dataset *ds, int task, size_t i,
                           size_t arrays, gen_rng *rng,
                           const int32_t *next1, const int32_t *next2) {
    GEN_ASSERT(ds != NULL && rng != NULL && next1 != NULL && next2 != NULL);
    GEN_ASSERT(i < ds->n);
    GEN_ASSERT(task != GEN_TASK_T2 || arrays == 3);
    int T = ds->T;
    int32_t *x = ds->storage + i * arrays * (size_t)T;
    gen_example *e = &ds->ex[i];
    e->x = x;
    e->T = T;
    e->xL = NULL;
    e->xR = NULL;
    if (task == GEN_TASK_T1) {
        dataset_walk(x, T, rng, next1, next2, &e->target);
    } else if (task == GEN_TASK_T3) {
        dataset_gen_t3(x, e, T, rng);
    } else if (task == GEN_TASK_T2) {
        dataset_gen_t2(x, e, T, rng, next1, next2);
    } else {
        return -1;
    }
    return 0;
}

/* Caller owned storage form of gen_dataset_generate: the caller
 * supplies the example array (n elements) and the token storage
 * (n * arrays * T elements; arrays is 3 for GEN_TASK_T2, else 1),
 * allocated once at its own declaration scope, and keeps ownership
 * of both on every path: this form never frees them. Validation
 * failure leaves ds untouched and returns -1. A rejected task
 * leaves ds->ex and ds->storage NULL with n and T set, exactly as
 * the owning form leaves them. The generation sequence and RNG
 * use are the owning form's, unchanged. */
int gen_dataset_generate_into(gen_dataset *ds, int task, int split,
                              size_t n, int T, uint64_t seed,
                              gen_example *ex, int32_t *storage) {
    /* chain tables from a fixed generator seed */
    static int32_t next1[GEN_V], next2[GEN_V];
    static int ready = 0;
    /* T2 needs three arrays per example; others one */
    size_t arrays = (task == GEN_TASK_T2) ? 3 : 1;
    (void)split;
    if (!ds || !ex || !storage || T < 4 || T > GEN_TMAX || n == 0)
        return -1;
    dataset_chain_init(next1, next2, &ready);
    GEN_ASSERT(ready == 1);
    ds->ex = ex;
    ds->storage = storage;
    ds->n = n;
    ds->T = T;
    GEN_ASSERT(ds->ex != NULL && ds->storage != NULL);
    gen_rng rng;
    gen_rng_seed(&rng, seed);
    for (size_t i = 0; i < n; i++) {
        if (dataset_gen_one(ds, task, i, arrays, &rng, next1, next2)
            != 0) {
            ds->ex = NULL;
            ds->storage = NULL;
            return -1;
        }
    }
    return 0;
}

/* Owning convenience form of gen_dataset_generate_into: both
 * buffers are allocated in this function's leading declaration
 * block (their sizes depend only on n, task, and T), released on
 * every failure path, and owned by ds on success, released with
 * gen_dataset_free. An invalid argument returns -1 with ds
 * untouched; an allocation failure returns -1 with ds->ex and
 * ds->storage NULL, as before. */
int gen_dataset_generate(gen_dataset *ds, int task, int split,
                         size_t n, int T, uint64_t seed) {
    size_t arrays = (task == GEN_TASK_T2) ? 3 : 1;
    gen_example *ex = (gen_example *)calloc(n, sizeof(gen_example));
    int32_t *storage = (int32_t *)calloc(n * arrays * (size_t)T,
                                         sizeof(int32_t));
    (void)split;
    if (!ds || T < 4 || T > GEN_TMAX || n == 0) {
        free(ex);
        free(storage);
        return -1;
    }
    if (!ex || !storage) {
        free(ex);
        free(storage);
        ds->ex = NULL;
        ds->storage = NULL;
        return -1;
    }
    if (gen_dataset_generate_into(ds, task, split, n, T, seed, ex,
                                  storage) != 0) {
        free(ex);
        free(storage);
        ds->ex = NULL;
        ds->storage = NULL;
        return -1;
    }
    return 0;
}

void gen_dataset_free(gen_dataset *ds) {
    if (!ds) return;
    free(ds->ex);
    free(ds->storage);
    ds->ex = NULL;
    ds->storage = NULL;
    ds->n = 0;
}

/* Caller owned trace form of gen_dataset_eval: the forward trace
 * is the caller's, allocated once at its own declaration scope
 * through gen_trace_create, reused across calls, and neither
 * created nor released here. gen_trace_forward re-zeroes the
 * trace on entry, so a reused trace is indistinguishable from a
 * fresh one. The loss accumulation order is the owning form's,
 * unchanged. */
void gen_dataset_eval_into(const gen_model *m, const gen_config *cfg,
                           const gen_dataset *ds, float *loss_out,
                           float *acc_out, gen_trace *tr) {
    double loss = 0.0;
    size_t correct = 0;
    GEN_ASSERT(m != NULL && cfg != NULL && ds != NULL);
    GEN_ASSERT(ds->n > 0);
    GEN_ASSERT(tr != NULL);
    for (size_t i = 0; i < ds->n; i++) {
        float l = gen_trace_forward(m, cfg, &ds->ex[i], tr);
        loss += l;
        int am = 0;
        for (int v = 1; v < GEN_V; v++)
            if (tr->logits[v] > tr->logits[am]) am = v;
        if (am == ds->ex[i].target) correct++;
    }
    if (loss_out) *loss_out = (float)(loss / (double)ds->n);
    if (acc_out) *acc_out = (float)correct / (float)ds->n;
}

/* Owning convenience form of gen_dataset_eval_into: it creates
 * and frees a trace per call and is therefore not for use inside
 * loops. */
void gen_dataset_eval(const gen_model *m, const gen_config *cfg,
                      const gen_dataset *ds, float *loss_out,
                      float *acc_out) {
    gen_trace *tr = gen_trace_create();
    gen_dataset_eval_into(m, cfg, ds, loss_out, acc_out, tr);
    gen_trace_free(tr);
}

void gen_dataset_eval_e(const gen_model_e *m, const gen_dataset *ds,
                        int task, float *loss_out, float *acc_out) {
    GEN_ASSERT(m != NULL && ds != NULL);
    GEN_ASSERT(ds->n > 0);
    double loss = 0.0;
    size_t correct = 0;
    for (size_t i = 0; i < ds->n; i++) {
        const gen_example *e = &ds->ex[i];
        int32_t seq[GEN_TMAX];
        int T = e->T;
        GEN_ASSERT(T >= 1 && T <= GEN_TMAX);
        if (task == GEN_TASK_T2 && e->xL && e->xR) {
            /* the control sees both views in one stream: the first
             * half from the left view, the second from the right, so
             * both p and q are present in its single input. */
            int half = e->T / 2;
            memcpy(seq, e->xL, (size_t)half * sizeof(int32_t));
            memcpy(seq + half, e->xR + half,
                   (size_t)(e->T - half) * sizeof(int32_t));
        } else {
            memcpy(seq, e->x, (size_t)e->T * sizeof(int32_t));
        }
        loss += gen_e_loss(m, seq, T, e->target);
        if (gen_e_predict(m, seq, T) == e->target) correct++;
    }
    if (loss_out) *loss_out = (float)(loss / (double)ds->n);
    if (acc_out) *acc_out = (float)correct / (float)ds->n;
}
