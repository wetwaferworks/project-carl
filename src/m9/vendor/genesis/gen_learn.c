/* Genesis miniature: ponder() and the learn() transaction
 * (GENESIS-ARCHITECTURE.md S6). The only transitions that change
 * persistent parameters are S8 (candidate creation, reversible) and
 * S11 (acceptance); both are gated by the externally verified policy
 * of S2. An inference process cannot invoke learn(), cannot supply or
 * amend a policy, and cannot accept its own candidate: the policy
 * must arrive with external = 1 from outside the model. */
#define _POSIX_C_SOURCE 200809L /* gmtime_r */
#include "genesis/gen_genesis.h"
#include "genesis/gen_journal.h"
#include "gen_internal.h"

#include "mjolnir/mj_hash.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void now_utc(char out[21]) {
    GEN_ASSERT(out != NULL);
    time_t t = time(NULL);
    struct tm tmv;
    gmtime_r(&t, &tmv);
    strftime(out, 21, "%Y-%m-%dT%H:%M:%SZ", &tmv);
    GEN_ASSERT(strlen(out) == 20);
}

static void batch_digest(const gen_example *batch, size_t n,
                         const char *provenance, char out[80]) {
    GEN_ASSERT(batch != NULL);
    GEN_ASSERT(provenance != NULL);
    GEN_ASSERT(out != NULL);
    for (size_t i = 0; i < n; i++) GEN_ASSERT(batch[i].T >= 0 && batch[i].T <= GEN_TMAX);
    mj_sha256_ctx c;
    mj_sha256_init(&c);
    for (size_t i = 0; i < n; i++) {
        mj_sha256_update(&c, batch[i].x,
                         (size_t)batch[i].T * sizeof(int32_t));
        if (batch[i].xL)
            mj_sha256_update(&c, batch[i].xL,
                             (size_t)batch[i].T * sizeof(int32_t));
        if (batch[i].xR)
            mj_sha256_update(&c, batch[i].xR,
                             (size_t)batch[i].T * sizeof(int32_t));
        mj_sha256_update(&c, &batch[i].target, sizeof(int32_t));
    }
    uint8_t dig[MJ_SHA256_LEN];
    mj_sha256_final(&c, dig);
    static const char hexd[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        out[2 * i] = hexd[dig[i] >> 4];
        out[2 * i + 1] = hexd[dig[i] & 15];
    }
    out[64] = '-';
    size_t pl = strlen(provenance);
    memcpy(out + 65, provenance, pl + 1);
    GEN_ASSERT(strlen(out) >= 65 && strlen(out) < 80);
}

static float batch_loss_only(const gen_model *m, const gen_config *cfg,
                             const gen_example *batch, size_t n,
                             gen_trace *tr) {
    float total = 0.0f;
    for (size_t i = 0; i < n; i++)
        total += gen_trace_forward(m, cfg, &batch[i], tr);
    GEN_ASSERT(m != NULL);
    GEN_ASSERT(cfg != NULL);
    GEN_ASSERT(batch != NULL);
    GEN_ASSERT(tr != NULL);
    return n ? total / (float)n : 0.0f;
}

/* ---------------- ponder() ---------------- */

int gen_ponder(const gen_model *m, const gen_config *cfg,
               const gen_example *ex, gen_journal *j,
               const char *txn_id, gen_forward_result *res) {
    GEN_ASSERT(m != NULL);
    GEN_ASSERT(cfg != NULL);
    GEN_ASSERT(ex != NULL);
    if (cfg->workspace_persistent) return -1; /* A-19: the persistent
        branch is not implemented in Phase I; refused loudly. */
    char when[21];
    now_utc(when);
    char bdig[80];
    batch_digest(ex, 1, "actual", bdig);
    char startd[65];
    gen_model_digest(m, -1, startd);
    gen_config c2 = *cfg;
    int aborted = 0;
    if (cfg->abort_after_cycle >= 0
        && cfg->abort_after_cycle < cfg->cycles) {
        c2.cycles = cfg->abort_after_cycle;
        aborted = 1;
    }
    gen_forward_result r;
    gen_forward(m, &c2, ex, &r, NULL, NULL, NULL);
    if (res) *res = r;
    if (j) {
        char notes[1200];
        if (aborted) {
            snprintf(notes, sizeof notes,
                     "aborted after cycle %d; digests W0=%s W1=%s "
                     "W2=%s; no later workspace fabricated",
                     c2.cycles, r.w_digest[0],
                     c2.cycles >= 1 ? r.w_digest[1] : "-",
                     c2.cycles >= 2 ? r.w_digest[2] : "-");
        } else {
            snprintf(notes, sizeof notes,
                     "W0=%s;W1=%s;W2=%s;W3=%s;a=%s",
                     r.w_digest[0], r.w_digest[1], r.w_digest[2],
                     r.w_digest[3], r.a_digest);
        }
        gen_journal_record rec;
        rec.txn = txn_id;
        rec.when = when;
        rec.kind = "ponder";
        rec.policy = "-";
        rec.grader = "-";
        rec.batch = bdig;
        rec.start = startd;
        rec.candidate = "-";
        rec.update = "-";
        rec.loss_pre = "-";
        rec.loss_post = "-";
        rec.shift = "-";
        rec.gates = "-";
        rec.outcome = aborted ? "aborted" : "ponder";
        rec.notes = notes;
        if (gen_journal_append(j, &rec) != 0) return -1;
    }
    return aborted ? 1 : 0;
}

/* ---------------- learn workspace ---------------- */

/* Sum of the per-family parameter counts: the size of each of
 * the workspace's two gradient backing blocks. */
static size_t learn_family_total(void) {
    size_t total = 0;
    for (int f = 0; f < GEN_FAM_COUNT; f++)
        total += gen_model_family_count(f);
    GEN_ASSERT(total == gen_model_total_count());
    return total;
}

gen_learn_ws *gen_learn_ws_create(void) {
    gen_learn_ws *ws = (gen_learn_ws *)calloc(1, sizeof(*ws));
    const size_t total = learn_family_total();
    gen_trace *tr = ws ? gen_trace_create() : NULL;
    gen_bwd_ws *bwd = ws ? gen_bwd_ws_create() : NULL;
    float *grads_block = ws ? (float *)calloc(total, sizeof(float))
                            : NULL;
    float *one_block = ws ? (float *)calloc(total, sizeof(float))
                          : NULL;
    gen_model *cand = ws ? gen_model_create() : NULL;
    if (!ws) return NULL;
    if (!tr || !bwd || !grads_block || !one_block || !cand) {
        gen_trace_free(tr);
        gen_bwd_ws_free(bwd);
        free(grads_block);
        free(one_block);
        gen_model_free(cand);
        free(ws);
        return NULL;
    }
    ws->trace = tr;
    ws->bwd = bwd;
    ws->cand = cand;
    ws->grads_block = grads_block;
    ws->one_block = one_block;
    size_t off = 0;
    for (int f = 0; f < GEN_FAM_COUNT; f++) {
        ws->grads[f] = grads_block + off;
        ws->one[f] = one_block + off;
        off += gen_model_family_count(f);
    }
    GEN_ASSERT(off == total);
    GEN_ASSERT(ws->trace != NULL && ws->bwd != NULL && ws->cand != NULL && ws->grads_block != NULL && ws->one_block != NULL);
    return ws;
}

void gen_learn_ws_free(gen_learn_ws *ws) {
    if (!ws) return;
    gen_trace_free(ws->trace);
    gen_bwd_ws_free(ws->bwd);
    free(ws->grads_block);
    free(ws->one_block);
    gen_model_free(ws->cand);
    free(ws);
}

/* ---------------- learn() ---------------- */

static void journal_abort(gen_journal *j, const char *txn_id,
                          const char *when, const char *policy_id,
                          const char *bdig, const char *startd,
                          int state, const char *cause) {
    GEN_ASSERT(!j || (txn_id != NULL && when != NULL && bdig != NULL && startd != NULL && cause != NULL));
    if (!j) return;
    char notes[512];
    snprintf(notes, sizeof notes, "aborted at state S%d; cause %s",
             state, cause);
    gen_journal_record rec;
    rec.txn = txn_id;
    rec.when = when;
    rec.kind = "learn";
    rec.policy = policy_id ? policy_id : "-";
    rec.grader = "acceptance-rule";
    rec.batch = bdig;
    rec.start = startd;
    rec.candidate = "-";
    rec.update = "-";
    rec.loss_pre = "-";
    rec.loss_post = "-";
    rec.shift = "-";
    rec.gates = "-";
    rec.outcome = "aborted";
    rec.notes = notes;
    gen_journal_append(j, &rec);
}

/* The transaction's stages, decomposed along the S1 to S11
 * structure the body already carried as commented blocks with a
 * state variable (Pass R4-b). Each helper is one stage with its
 * own contract; the stages run in the original order, no floating
 * point operation is reordered, and no evaluation or accumulation
 * order changes anywhere. The FD spot checks call the library
 * gen_fd_param_into (gen_backward.c) over the workspace trace. */

/* Prologue: refuse bad arguments, zero the result, and record
 * the transaction's timestamp, batch digest, and start digest.
 * Returns -1 on bad arguments, gen_learn_into's existing refusal
 * return, and 0 otherwise. */
static int learn_setup(gen_model *live, const gen_policy *policy,
                       const gen_example *train_batch,
                       const gen_example *val_batch,
                       gen_learn_result *res, char when[21],
                       char startd[65]) {
    GEN_ASSERT(when != NULL && startd != NULL);
    if (!live || !policy || !train_batch || !val_batch || !res)
        return -1;
    memset(res, 0, sizeof(*res));
    res->loss_val_start = -1.0f;
    res->loss_post = -1.0f;
    now_utc(when);
    gen_model_digest(live, -1, startd);
    memcpy(res->start_digest, startd, 65);
    GEN_ASSERT(strlen(startd) == 64);
    return 0;
}

/* S1 ADMITTING: refuse workspace persistence (A-19), validate
 * the batch schema, and refuse empty batches. On any refusal the
 * abort is journaled, res carries the aborted state, and the
 * helper returns 0; on admission it returns 1. The batch digest
 * is recomputed over the true training count by the caller
 * before this stage runs. */
static int learn_admit(const gen_config *cfg,
                       const gen_policy *policy,
                       const gen_example *train_batch, size_t n_train,
                       const gen_example *val_batch, size_t n_val,
                       gen_journal *j, const char *txn_id,
                       const char *when, const char *bdig,
                       const char *startd, gen_learn_result *res) {
    int state = GEN_LS_ADMITTING;
    GEN_ASSERT(cfg != NULL);
    GEN_ASSERT(policy != NULL);
    GEN_ASSERT(res != NULL);
    if (cfg->workspace_persistent) {
        res->final_state = GEN_LS_ABORTED;
        res->abort_state = state;
        journal_abort(j, txn_id, when, policy->policy_id, bdig, startd,
                      state, "workspace persistence not implemented "
                      "(A-19 open)");
        return 0;
    }
    for (size_t i = 0; i < n_train + n_val; i++) {
        const gen_example *e =
            (i < n_train) ? &train_batch[i] : &val_batch[i - n_train];
        if (!e->x || e->T < 1 || e->T > GEN_TMAX || e->target < 0
            || e->target >= GEN_V) {
            res->final_state = GEN_LS_ABORTED;
            res->abort_state = state;
            journal_abort(j, txn_id, when, policy->policy_id, bdig,
                          startd, state, "batch schema violation");
            return 0;
        }
        for (int s = 0; s < e->T; s++) {
            if (e->x[s] < 0 || e->x[s] >= GEN_V) {
                res->final_state = GEN_LS_ABORTED;
                res->abort_state = state;
                journal_abort(j, txn_id, when, policy->policy_id, bdig,
                              startd, state, "token out of range");
                return 0;
            }
        }
    }
    if (n_train == 0 || n_val == 0) {
        res->final_state = GEN_LS_ABORTED;
        res->abort_state = state;
        journal_abort(j, txn_id, when, policy->policy_id, bdig, startd,
                      state, "empty batch");
        return 0;
    }
    return 1;
}

/* S2 POLICY_VERIFIED: the policy must originate outside the
 * model (Genesis S6, S16). Copies the policy into pol and derives
 * it against cfg; on failure the abort is journaled and the
 * helper returns 0, else 1. */
static int learn_policy_verified(const gen_policy *policy,
                                 gen_config *cfg, gen_policy *pol,
                                 gen_journal *j, const char *txn_id,
                                 const char *when, const char *bdig,
                                 const char *startd,
                                 gen_learn_result *res) {
    int state = GEN_LS_POLICY_VERIFIED;
    GEN_ASSERT(policy != NULL);
    GEN_ASSERT(cfg != NULL);
    GEN_ASSERT(pol != NULL);
    GEN_ASSERT(res != NULL);
    *pol = *policy;
    if (!pol->external || !pol->policy_id
        || gen_policy_derive(pol, cfg) != 0) {
        res->final_state = GEN_LS_ABORTED;
        res->abort_state = state;
        journal_abort(j, txn_id, when, policy->policy_id, bdig, startd,
                      state, "policy not externally verified");
        return 0;
    }
    return 1;
}

/* S7 probe half: finite-difference spot checks on a fixed probe
 * subset spanning the families, each probe compared against the
 * subset's own analytic gradient. Returns 1 while every probe
 * agrees, else 0. The probe sequence, eps, and comparison are
 * the transaction's own, step for step. */
static int learn_fd_probes_ok(gen_model *live, const gen_config *cfg,
                              const gen_example *train_batch,
                              size_t n_train, gen_learn_ws *ws) {
    GEN_ASSERT(live != NULL);
    GEN_ASSERT(cfg != NULL);
    GEN_ASSERT(train_batch != NULL);
    GEN_ASSERT(ws != NULL);
    GEN_ASSERT(ws->trace != NULL && ws->bwd != NULL && ws->grads[0] != NULL);
    int validated = 1;
    size_t sub = n_train < 4 ? n_train : 4;
    static const struct { int fam; size_t idx; } probes[] = {
        { GEN_FAM_THETA_L, 0 }, { GEN_FAM_THETA_R, 5 },
        { GEN_FAM_THETA_C, 100 }, { GEN_FAM_THETA_W, 64 },
        { GEN_FAM_THETA_A, 1000 }, { GEN_FAM_THETA_MCORE, 0 }
    };
    for (size_t pi = 0; pi < sizeof probes / sizeof probes[0]; pi++) {
        int fam = probes[pi].fam;
        size_t idx = probes[pi].idx;
        GEN_ASSERT(idx < gen_model_family_count(fam));
        float fd = gen_fd_param_into(live, cfg, train_batch, sub,
                                     fam, idx, 1e-3f, ws->trace);
        float an = ws->grads[fam][idx];
        /* batch_grad averaged over n_train; the FD subset mean
         * differs, so compare against the subset's own analytic
         * gradient instead. The subset arrays are the
         * workspace's, fully rewritten by gen_batch_grad_into
         * on entry; only the probed family's array is read. */
        gen_batch_grad_into(live, cfg, train_batch, sub,
                            ws->one, ws->bwd);
        an = ws->one[fam][idx];
        float denom = fabsf(fd) > 1.0f ? fabsf(fd) : 1.0f;
        if (!isfinite(fd) || !isfinite(an)
            || fabsf(an - fd) / denom >= 1e-2f)
            validated = 0;
    }
    return validated;
}

/* S7 GRADIENT_VALIDATED: the FD probes plus the policy norm
 * bound. Sets res->grad_validated; on failure the abort is
 * journaled and the helper returns 0, else 1. */
static int learn_grad_validated(gen_model *live,
                                const gen_config *cfg,
                                const gen_example *train_batch,
                                size_t n_train, gen_learn_ws *ws,
                                const gen_policy *pol,
                                gen_journal *j, const char *txn_id,
                                const char *when, const char *bdig,
                                const char *startd,
                                gen_learn_result *res) {
    int state = GEN_LS_GRADIENT_VALIDATED;
    GEN_ASSERT(live != NULL);
    GEN_ASSERT(cfg != NULL);
    GEN_ASSERT(train_batch != NULL);
    GEN_ASSERT(ws != NULL);
    GEN_ASSERT(pol != NULL);
    GEN_ASSERT(res != NULL);
    int validated = learn_fd_probes_ok(live, cfg, train_batch,
                                       n_train, ws);
    if (pol->grad_norm_bound > 0.0f) {
        double ss = 0.0;
        for (int f = 0; f < GEN_FAM_COUNT; f++) {
            size_t cnt = gen_model_family_count(f);
            for (size_t k = 0; k < cnt; k++)
                ss += (double)ws->grads[f][k]
                    * ws->grads[f][k];
        }
        if (!isfinite(ss) || sqrt(ss) > (double)pol->grad_norm_bound)
            validated = 0;
    }
    res->grad_validated = validated;
    if (!validated) {
        res->final_state = GEN_LS_ABORTED;
        res->abort_state = state;
        journal_abort(j, txn_id, when, pol->policy_id, bdig, startd,
                      state, "gradient validation failed");
        return 0;
    }
    return 1;
}

int gen_learn_validate_grad_into(gen_model *live, const gen_config *cfg,
                                 const gen_policy *pol,
                                 const gen_example *train_batch,
                                 size_t n_train,
                                 float *const grads[GEN_FAM_COUNT],
                                 gen_learn_ws *ws) {
    GEN_ASSERT(live != NULL && cfg != NULL && pol != NULL);
    GEN_ASSERT(train_batch != NULL && n_train > 0 && grads != NULL && ws != NULL);
    int validated = learn_fd_probes_ok(live, cfg, train_batch, n_train, ws);
    for (int f = 0; f < GEN_FAM_COUNT && validated; f++) {
        size_t cnt = gen_model_family_count(f);
        for (size_t k = 0; k < cnt; k++) {
            if (!isfinite(grads[f][k])) { validated = 0; break; }
        }
    }
    if (validated && pol->grad_norm_bound > 0.0f) {
        double ss = 0.0;
        for (int f = 0; f < GEN_FAM_COUNT; f++) {
            size_t cnt = gen_model_family_count(f);
            for (size_t k = 0; k < cnt; k++)
                ss += (double)grads[f][k] * grads[f][k];
        }
        if (!isfinite(ss) || sqrt(ss) > (double)pol->grad_norm_bound)
            validated = 0;
    }
    return validated;
}

/* S8 CANDIDATE_UPDATED: candidate only; live untouched. The
 * candidate is the workspace's model, reused across
 * transactions: gen_opt_candidate writes every parameter of
 * every family (gradient step for trainable families,
 * identity copy for frozen ones), so no residue of an earlier
 * transaction survives into this one. Records the candidate
 * digest in res and the maximum relative shift in maxshift_out;
 * returns the candidate. */
static gen_model *learn_candidate(gen_model *live,
                                  const gen_policy *pol,
                                  gen_learn_ws *ws,
                                  gen_learn_result *res,
                                  double *maxshift_out) {
    GEN_ASSERT(live != NULL);
    GEN_ASSERT(pol != NULL);
    GEN_ASSERT(ws != NULL);
    GEN_ASSERT(res != NULL);
    GEN_ASSERT(maxshift_out != NULL);
    gen_opt opt;
    gen_opt_init(&opt, pol->trainable, pol->lr);
    gen_model *cand = ws->cand;
    gen_opt_candidate(live, &opt, ws->grads, cand);
    char candd[65];
    gen_model_digest(cand, -1, candd);
    memcpy(res->candidate_digest, candd, 65);
    double maxshift = 0.0;
    for (int f = 0; f < GEN_FAM_COUNT; f++) {
        if (!pol->trainable[f]) continue;
        const float *s = gen_model_params_const(live, f);
        const float *c = gen_model_params_const(cand, f);
        size_t cnt = gen_model_family_count(f);
        for (size_t k = 0; k < cnt; k++) {
            double denom = fabs((double)s[k]) + 1e-6;
            double rel = fabs((double)c[k] - s[k]) / denom;
            if (rel > maxshift) maxshift = rel;
        }
    }
    *maxshift_out = maxshift;
    GEN_ASSERT(*maxshift_out >= 0.0);
    return cand;
}

/* S9 POST_EVALUATED on the disjoint validation batch.
 * The acceptance rule (GENESIS-ARCHITECTURE.md S5.2.4) compares
 * L_val(candidate) against L_val(start): BOTH operands are
 * evaluated here, on the same validation batch, through the
 * same evaluation path and configuration, so the comparison is
 * like with like. (F-01 correction, 2026-12-11: the baseline
 * was previously res->loss_pre, the S5 TRAINING-batch loss,
 * which made the threshold differ from the contracted one by
 * the train/validation loss gap.) A nonfinite acceptance operand
 * is a validation failure (S5.2.4: any validation failure retains
 * the starting checkpoint): the abort is journaled with the
 * candidate discarded and the live model untouched, and the
 * helper returns 0; else 1. */
static int learn_post_eval(gen_model *live, gen_model *cand,
                           const gen_config *cfg,
                           const gen_example *val_batch, size_t n_val,
                           gen_learn_ws *ws, gen_journal *j,
                           const char *txn_id, const char *when,
                           const char *policy_id, const char *bdig,
                           const char *startd, gen_learn_result *res) {
    int state = GEN_LS_POST_EVALUATED;
    GEN_ASSERT(live != NULL);
    GEN_ASSERT(cand != NULL);
    GEN_ASSERT(cfg != NULL);
    GEN_ASSERT(val_batch != NULL);
    GEN_ASSERT(ws != NULL);
    GEN_ASSERT(res != NULL);
    res->loss_val_start = batch_loss_only(live, cfg, val_batch,
                                          n_val, ws->trace);
    res->loss_post = batch_loss_only(cand, cfg, val_batch, n_val,
                                     ws->trace);
    if (!isfinite(res->loss_val_start) || !isfinite(res->loss_post)) {
        res->final_state = GEN_LS_ABORTED;
        res->abort_state = state;
        journal_abort(j, txn_id, when, policy_id, bdig, startd,
                      state, "nonfinite acceptance metric");
        return 0;
    }
    GEN_ASSERT(isfinite(res->loss_val_start) && isfinite(res->loss_post));
    return 1;
}

/* S10 JOURNALED: write the learn record carrying the acceptance
 * operands themselves, L_val(start) and L_val(candidate), both
 * on the validation batch (F-01 correction); the notes spell the
 * comparison out in full, including eps_tol and the S5 training
 * loss, so the record shows exactly what was compared and
 * decided. No-op when no journal is attached. Returns the
 * gen_journal_append result (0 when no journal is attached):
 * GZ-04 makes a successful append a prerequisite for the S11
 * commit, so the caller must see the failure. */
static int learn_journal(gen_journal *j, const char *txn_id,
                          const char *when, const gen_policy *pol,
                          const gen_config *cfg, const char *bdig,
                          const char *startd, const char *candd,
                          const gen_example *val_batch, size_t n_val,
                          double maxshift, int accepted,
                          const gen_learn_result *res) {
    if (!j) return 0;
    char upd[32];
    GEN_ASSERT(pol != NULL && cfg != NULL && res != NULL);
    GEN_ASSERT(txn_id != NULL && when != NULL && bdig != NULL && startd != NULL && candd != NULL);
    GEN_ASSERT(val_batch != NULL);
    const char letters[GEN_FAM_COUNT + 1] = "LRCWAM";
    for (int f = 0; f < GEN_FAM_COUNT; f++)
        upd[f] = pol->trainable[f] ? letters[f] : '-';
    upd[GEN_FAM_COUNT] = '\0';
    char updbuf[48];
    snprintf(updbuf, sizeof updbuf, "fams=%s;opt=sgd", upd);
    char lpre[32], lpost[32], sh[32];
    snprintf(lpre, sizeof lpre, "%.6f",
             (double)res->loss_val_start);
    snprintf(lpost, sizeof lpost, "%.6f", (double)res->loss_post);
    snprintf(sh, sizeof sh, "%.6g", maxshift);
    char vdig[80];
    batch_digest(val_batch, n_val, "actual", vdig);
    char notes[1200];
    snprintf(notes, sizeof notes,
             "freeze=F%d;adapter_trainable=%d;start=%s;"
             "accept_rule=L_val(cand)<=L_val(start)+eps_tol;"
             "loss_val_start=%.6f;loss_val_cand=%.6f;"
             "eps_tol=%.6g;loss_train_start=%.6f;val_batch=%s",
             pol->freeze_config, cfg->adapter_trainable_in_f1,
             startd, (double)res->loss_val_start,
             (double)res->loss_post, (double)pol->eps_tol,
             (double)res->loss_pre, vdig);
    gen_journal_record rec;
    rec.txn = txn_id;
    rec.when = when;
    rec.kind = "learn";
    rec.policy = pol->policy_id;
    rec.grader = "acceptance-rule";
    rec.batch = bdig;
    rec.start = startd;
    rec.candidate = candd;
    rec.update = updbuf;
    rec.loss_pre = lpre;
    rec.loss_post = lpost;
    rec.shift = sh;
    rec.gates = "fd=pass;norm=pass";
    rec.outcome = accepted ? "accepted" : "rolled-back";
    rec.notes = notes;
    return gen_journal_append(j, &rec);
}

int gen_learn_into(gen_model *live, const gen_config *cfg_in,
                   const gen_policy *policy,
                   const gen_example *train_batch, size_t n_train,
                   const gen_example *val_batch, size_t n_val,
                   gen_journal *j, const char *txn_id,
                   gen_learn_result *res, gen_learn_ws *ws) {
    char when[21], bdig[80], startd[65];
    if (learn_setup(live, policy, train_batch, val_batch, res,
                    when, startd) != 0)
        return -1;
    batch_digest(train_batch, n_train, "actual", bdig);
    gen_config cfg = *cfg_in;
    if (policy->freeze_config == GEN_CFG_F4) cfg.comm_disabled = 1;
    /* S1 ADMITTING */
    if (!learn_admit(&cfg, policy, train_batch, n_train, val_batch,
                     n_val, j, txn_id, when, bdig, startd, res))
        return 0;
    /* S2 POLICY_VERIFIED */
    gen_policy pol;
    if (!learn_policy_verified(policy, &cfg, &pol, j, txn_id, when,
                               bdig, startd, res))
        return 0;
    /* S3 CHECKPOINT_ESTABLISHED, then S4 FORWARD + S5 LOSS_EVALUATED: the start state's loss on
     * the TRAINING batch; diagnostic only (S9 holds the baseline). */
    res->loss_pre = batch_loss_only(live, &cfg, train_batch, n_train,
                                    ws->trace);
    /* S6 BACKWARD over the workspace's gradient arrays. */
    gen_batch_grad_into(live, &cfg, train_batch, n_train, ws->grads,
                        ws->bwd);
    /* S7 GRADIENT_VALIDATED */
    if (!learn_grad_validated(live, &cfg, train_batch, n_train, ws,
                              &pol, j, txn_id, when, bdig, startd,
                              res))
        return 0;
    /* S8 CANDIDATE_UPDATED */
    double maxshift = 0.0;
    gen_model *cand = learn_candidate(live, &pol, ws, res,
                                      &maxshift);
    char candd[65];
    memcpy(candd, res->candidate_digest, 65);
    /* S9 POST_EVALUATED */
    if (!learn_post_eval(live, cand, &cfg, val_batch, n_val, ws, j,
                         txn_id, when, pol.policy_id, bdig, startd,
                         res))
        return 0;
    /* S10 JOURNALED, then S11 ACCEPTED or S11' ROLLED_BACK.
     * GZ-04: in journaled (verified) mode the S10 append is a
     * prerequisite for the commit. On append failure the
     * transaction aborts explicitly at S10 and the incumbent
     * weights are preserved: no candidate commits unjournaled.
     * The abort is itself journaled best-effort (journal_abort),
     * like every other abort path in this transaction. */
    int accepted = (res->loss_post <= res->loss_val_start
                    + pol.eps_tol) ? 1 : 0;
    if (learn_journal(j, txn_id, when, &pol, &cfg, bdig, startd, candd,
                      val_batch, n_val, maxshift, accepted, res) != 0) {
        res->final_state = GEN_LS_ABORTED;
        res->abort_state = GEN_LS_JOURNALED;
        journal_abort(j, txn_id, when, pol.policy_id, bdig, startd,
                      GEN_LS_JOURNALED,
                      "journal append failed; candidate not committed");
        return 0;
    }
    if (accepted) {
        for (int f = 0; f < GEN_FAM_COUNT; f++)
            memcpy(gen_model_params(live, f),
                   gen_model_params_const(cand, f),
                   gen_model_family_count(f) * sizeof(float));
        res->final_state = GEN_LS_ACCEPTED;
    } else {
        res->final_state = GEN_LS_ROLLED_BACK;
    }
    return 0;
}

int gen_learn(gen_model *live, const gen_config *cfg_in,
              const gen_policy *policy,
              const gen_example *train_batch, size_t n_train,
              const gen_example *val_batch, size_t n_val,
              gen_journal *j, const char *txn_id,
              gen_learn_result *res) {
    /* Owning convenience form: creates the workspace at its
     * declaration, delegates to gen_learn_into, and frees the
     * workspace on its only exit path. It allocates per call and
     * is therefore not for use inside loops; a loop that runs
     * many transactions uses gen_learn_into with a caller-owned
     * workspace instead. A failed workspace creation returns -1:
     * the pre-pass code had no such shape (its per-transaction
     * callocs were unchecked), and -1 is this function's existing
     * refusal return. */
    GEN_ASSERT(cfg_in != NULL);
    gen_learn_ws *ws = gen_learn_ws_create();
    int rc;
    if (!ws) return -1;
    rc = gen_learn_into(live, cfg_in, policy, train_batch, n_train,
                        val_batch, n_val, j, txn_id, res, ws);
    gen_learn_ws_free(ws);
    return rc;
}
