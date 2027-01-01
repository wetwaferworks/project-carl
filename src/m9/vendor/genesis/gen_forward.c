/* Genesis miniature: the shared forward (GENESIS-ARCHITECTURE.md
 * sections 2-4), the public forward with digests, and normal
 * inference. Operation order is fixed and sequential: L then R,
 * blocks ascending, cells ascending; no parallel reductions. */
#include "genesis/gen_genesis.h"
#include "gen_internal.h"

#include "mjolnir/mj_hash.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

gen_trace *gen_trace_create(void) {
    /* The trace allocator primitive (Allocation Discipline): the
     * allocation sits in this function's declaration, and ownership
     * transfers visibly to the caller, whose own declaration point
     * is where the trace's lifetime is scoped. */
    gen_trace *tr = (gen_trace *)calloc(1, sizeof(gen_trace));
    return tr;
}

void gen_trace_free(gen_trace *tr) { free(tr); }

/* Caller-owned trace pool (Power of Ten Pass 3, design P1): one
 * calloc at this primitive's own declaration buys n traces in a
 * single allocation; ownership of the whole pool transfers visibly
 * to the caller through the return value, and the caller releases
 * it with gen_trace_pool_free at its own scope exit. Slot t of the
 * pool is pool + t. A dispatch that evaluates examples on several
 * worker slots gives each slot its own trace from one pool, so no
 * loop and no per-example call allocates trace storage. */
gen_trace *gen_trace_pool_create(int n) {
    gen_trace *pool = (gen_trace *)calloc((size_t)n, sizeof(gen_trace));
    GEN_ASSERT(n >= 1);
    return pool;
}

void gen_trace_pool_free(gen_trace *pool) { free(pool); }

static float sigmoidf_(float x) {
    float r = 1.0f / (1.0f + expf(-x));
    GEN_ASSERT(r > 0.0f && r < 1.0f);
    return r;
}

/* One hemisphere's cycle: blocks ascending, context injected at each
 * block input (cycle >= 1), outputs and pooled states recorded.
 * Decomposed (Pass R4-d) into its separable stages: embedding, block
 * input, block activation, block output, block pooling, and the
 * writer stage. Every stage runs in the original order with the
 * original accumulation order. */
static void hemi_embed(const float *fam, int side, const int32_t *x,
                       int T, gen_trace *tr) {
    GEN_ASSERT(fam != NULL);
    GEN_ASSERT(x != NULL);
    GEN_ASSERT(tr != NULL);
    GEN_ASSERT(T >= 1 && T <= GEN_TMAX);
    for (int s = 0; s < T; s++) GEN_ASSERT(x[s] >= 0 && x[s] < GEN_V);
    const int d = GEN_DS;
    const float *E = GEN_HEMI_E(fam);
    const float *PE = GEN_HEMI_PE(fam);
    for (int s = 0; s < T; s++)
        for (int i = 0; i < d; i++)
            tr->emb[side][s * d + i] =
                E[x[s] * d + i] + PE[s * d + i];
}

static void hemi_block_input(const float *hprev, const float *ctxv,
                             int t, const gen_trace *tr, int T,
                             float *hin) {
    GEN_ASSERT(hprev != NULL);
    GEN_ASSERT(ctxv != NULL);
    GEN_ASSERT(hin != NULL);
    GEN_ASSERT(T >= 1 && T <= GEN_TMAX);
    const int d = GEN_DS;
    for (int s = 0; s < T; s++) {
        for (int i = 0; i < d; i++) {
            float hv = hprev[s * d + i];
            if (t >= 1 && tr->comm) hv += ctxv[i];
            hin[s * d + i] = hv;
        }
    }
}

static void hemi_block_act(const float *blk, const float *hin, int T,
                           float *act) {
    GEN_ASSERT(blk != NULL);
    GEN_ASSERT(hin != NULL);
    GEN_ASSERT(act != NULL);
    GEN_ASSERT(T >= 1 && T <= GEN_TMAX);
    const int d = GEN_DS;
    const float *W1 = GEN_BLK_W1(blk);
    const float *b1 = GEN_BLK_B1(blk);
    for (int s = 0; s < T; s++) {
        for (int j = 0; j < d; j++) {
            float acc = b1[j];
            for (int i = 0; i < d; i++)
                acc += W1[j * d + i] * hin[s * d + i];
            act[s * d + j] = tanhf(acc);
        }
    }
}

static void hemi_block_out(const float *blk, const float *hin,
                           const float *act, int T, float *out) {
    GEN_ASSERT(blk != NULL);
    GEN_ASSERT(hin != NULL);
    GEN_ASSERT(act != NULL);
    GEN_ASSERT(out != NULL);
    GEN_ASSERT(T >= 1 && T <= GEN_TMAX);
    const int d = GEN_DS;
    const float *W2 = GEN_BLK_W2(blk);
    const float *b2 = GEN_BLK_B2(blk);
    for (int s = 0; s < T; s++) {
        for (int j = 0; j < d; j++) {
            float acc = hin[s * d + j] + b2[j];
            for (int k = 0; k < d; k++)
                acc += W2[j * d + k] * act[s * d + k];
            out[s * d + j] = acc;
        }
    }
}

static void hemi_block_pool(const float *out, int T, float *hb) {
    GEN_ASSERT(out != NULL);
    GEN_ASSERT(hb != NULL);
    GEN_ASSERT(T >= 1 && T <= GEN_TMAX);
    const int d = GEN_DS;
    for (int i = 0; i < d; i++) {
        float acc = 0.0f;
        for (int s = 0; s < T; s++) acc += out[s * d + i];
        hb[i] = acc / (float)T;
    }
}

static void hemi_writers(const float *tc, int side, int b,
                         const float *hb, int t, gen_trace *tr) {
    GEN_ASSERT(tc != NULL);
    GEN_ASSERT(tr != NULL);
    GEN_ASSERT(hb != NULL);
    GEN_ASSERT(side == 0 || side == 1);
    GEN_ASSERT(b >= 0 && b < GEN_NB);
    GEN_ASSERT(t >= 0 && t < GEN_CYCLES);
    const int d = GEN_DS;
    const float *vcc = GEN_VCC_BLK(tc, b);
    const float *A = (side == 0) ? GEN_VCC_AL(vcc)
                                 : GEN_VCC_AR(vcc);
    const float *G = (side == 0) ? GEN_VCC_GL(vcc)
                                 : GEN_VCC_GR(vcc);
    const float *g0 = (side == 0) ? GEN_VCC_G0L(vcc)
                                  : GEN_VCC_G0R(vcc);
    float *vv = tr->v[t][side][b];
    float *gg = tr->g[t][side][b];
    for (int k = 0; k < GEN_D; k++) {
        float av = 0.0f, gv = g0[k];
        for (int i = 0; i < d; i++) {
            av += A[k * d + i] * hb[i];
            gv += G[k * d + i] * hb[i];
        }
        vv[k] = av;
        gg[k] = sigmoidf_(gv);
    }
}

static void hemi_cycle(const float *fam, const float *tc, int side,
                       const int32_t *x, int T, int t, gen_trace *tr) {
    GEN_ASSERT(fam != NULL);
    GEN_ASSERT(tc != NULL);
    GEN_ASSERT(x != NULL);
    GEN_ASSERT(tr != NULL);
    GEN_ASSERT(side == 0 || side == 1);
    GEN_ASSERT(T >= 1 && T <= GEN_TMAX);
    GEN_ASSERT(t >= 0 && t < GEN_CYCLES);
    const int d = GEN_DS;
    float hin[GEN_TMAX * GEN_DS];
    float act[GEN_TMAX * GEN_DS];
    float out[GEN_TMAX * GEN_DS];
    /* embedding (same in every cycle; recorded once per side) */
    if (t == 0) hemi_embed(fam, side, x, T, tr);
    const float *hprev = tr->emb[side];
    for (int b = 0; b < GEN_NB; b++) {
        const float *blk = GEN_HEMI_BLK(fam, b);
        const float *ctxv = tr->ctx[t][side][b];
        hemi_block_input(hprev, ctxv, t, tr, T, hin);
        hemi_block_act(blk, hin, T, act);
        hemi_block_out(blk, hin, act, T, out);
        memcpy(tr->h[t][side][b], out, (size_t)T * d * sizeof(float));
        /* writers consume the pooled block output */
        float *hb = tr->hbar[t][side][b];
        hemi_block_pool(out, T, hb);
        if (tr->comm) hemi_writers(tc, side, b, hb, t, tr);
        hprev = tr->h[t][side][b];
    }
}

/* Merge one cycle: W_{t+1} from W_t and the staged contributions, in
 * the fixed order (w0*W + wL*AL) + wR*AR (architecture S3.3). */
static void merge_cycle(const float *tw, const gen_trace *tr, int t) {
    GEN_ASSERT(tw != NULL);
    GEN_ASSERT(tr != NULL);
    GEN_ASSERT(t >= 0 && t < GEN_CYCLES);
    float *Wn = (float *)tr->W[t + 1];
    const float *Wt = tr->W[t];
    if (!tr->comm) {
        memset(Wn, 0, GEN_WSIZE * sizeof(float));
        return;
    }
    for (int b = 0; b < GEN_NB; b++) {
        const float *mu = GEN_MU_BLK(tw, b);
        const float *mu0 = mu, *muL = mu + 64, *muR = mu + 128;
        for (int c = 0; c < GEN_CELLS; c++) {
            float m0 = mu0[c], mL = muL[c], mR = muR[c];
            float mx = m0;
            if (mL > mx) mx = mL;
            if (mR > mx) mx = mR;
            float e0 = expf(m0 - mx), eL = expf(mL - mx),
                  eR = expf(mR - mx);
            float sum = (e0 + eL) + eR;
            float w0 = e0 / sum, wL = eL / sum, wR = eR / sum;
            const float *wsrc = Wt + (b * GEN_CELLS + c) * GEN_D;
            float *dst = Wn + (b * GEN_CELLS + c) * GEN_D;
            const float *vL = tr->v[t][0][b];
            const float *gL = tr->g[t][0][b];
            const float *vR = tr->v[t][1][b];
            const float *gR = tr->g[t][1][b];
            for (int k = 0; k < GEN_D; k++) {
                float al = gL[k] * vL[k];
                float ar = gR[k] * vR[k];
                dst[k] = (w0 * wsrc[k] + wL * al) + wR * ar;
            }
        }
    }
}

/* Readers: contexts for cycle t+1 from W_{t+1}. */
static void read_cycle(const float *tc, gen_trace *tr, int t) {
    GEN_ASSERT(tc != NULL);
    GEN_ASSERT(tr != NULL);
    GEN_ASSERT(t >= 0 && t < GEN_CYCLES);
    if (!tr->comm || t + 1 >= GEN_CYCLES) return;
    const float *Wn = tr->W[t + 1];
    for (int side = 0; side < 2; side++) {
        for (int b = 0; b < GEN_NB; b++) {
            const float *vcc = GEN_VCC_BLK(tc, b);
            const float *P = (side == 0) ? GEN_VCC_PWL(vcc)
                                         : GEN_VCC_PWR(vcc);
            float mean[GEN_D];
            for (int k = 0; k < GEN_D; k++) {
                float acc = 0.0f;
                for (int c = 0; c < GEN_CELLS; c++)
                    acc += Wn[(b * GEN_CELLS + c) * GEN_D + k];
                mean[k] = acc / (float)GEN_CELLS;
            }
            float *ctxv = tr->ctx[t + 1][side][b];
            for (int i = 0; i < GEN_DS; i++) {
                float acc = 0.0f;
                for (int k = 0; k < GEN_D; k++)
                    acc += P[i * GEN_D + k] * mean[k];
                ctxv[i] = acc;
            }
        }
    }
}

/* The Metacognate on (original input, a): stand-in form of
 * SHAPE-INVENTORY.md S7. */
static void metacognate(const float *tm, const float *ta,
                        const int32_t *x, int T, const float *Wfin,
                        gen_trace *tr) {
    GEN_ASSERT(tm != NULL && ta != NULL && x != NULL && tr != NULL);
    const float *EM = GEN_MC_EM(tm);
    for (int i = 0; i < GEN_DM; i++) {
        float acc = 0.0f;
        for (int s = 0; s < T; s++) acc += EM[x[s] * GEN_DM + i];
        tr->pM[i] = acc / (float)T;
    }
    /* adapter: cell mean of the final workspace, flatten, linear */
    for (int b = 0; b < GEN_NB; b++) {
        for (int k = 0; k < GEN_D; k++) {
            float acc = 0.0f;
            for (int c = 0; c < GEN_CELLS; c++)
                acc += Wfin[(b * GEN_CELLS + c) * GEN_D + k];
            tr->cm[b * GEN_D + k] = acc / (float)GEN_CELLS;
        }
    }
    const float *WA = GEN_ADA_WA(ta);
    const float *bA = GEN_ADA_BA(ta);
    for (int o = 0; o < GEN_DA; o++) {
        float acc = bA[o];
        for (int k = 0; k < GEN_NB * GEN_D; k++)
            acc += WA[o * (GEN_NB * GEN_D) + k] * tr->cm[k];
        tr->a[o] = acc;
    }
    if (tr->abound == 1) {
        /* Crew GH bounded-adapter diagnostic, mode 1: keep the
         * adapter output inside the downstream tanh's live range
         * with an elementwise tanh. The backward applies the
         * matching (1 - a^2) factor. */
        for (int o = 0; o < GEN_DA; o++) tr->a[o] = tanhf(tr->a[o]);
    } else if (tr->abound == 2) {
        /* Crew GH diagnostic, mode 2: non-saturating bound. Scale
         * the adapter output so its rms is at most 1; direction is
         * preserved and the Jacobian (applied in the backward) is
         * s * (I - a a^T / GEN_DA) with s = 1/rms(a_pre), which is
         * nonzero whenever the branch is active. */
        float ss = 0.0f;
        for (int o = 0; o < GEN_DA; o++) ss += tr->a[o] * tr->a[o];
        float rms = sqrtf(ss / (float)GEN_DA);
        tr->anorm_active = (rms > 1.0f);
        tr->anorm_scale = tr->anorm_active ? 1.0f / rms : 1.0f;
        if (tr->anorm_active)
            for (int o = 0; o < GEN_DA; o++)
                tr->a[o] *= tr->anorm_scale;
    }
    const float *W1 = GEN_MC_W1(tm);
    const float *b1 = GEN_MC_B1(tm);
    const float *W2 = GEN_MC_W2(tm);
    const float *b2 = GEN_MC_B2(tm);
    for (int o = 0; o < GEN_HM; o++) {
        float acc = b1[o];
        for (int k = 0; k < GEN_DM; k++)
            acc += W1[o * (GEN_DM + GEN_DA) + k] * tr->pM[k];
        for (int k = 0; k < GEN_DA; k++)
            acc += W1[o * (GEN_DM + GEN_DA) + GEN_DM + k] * tr->a[k];
        tr->hid[o] = tanhf(acc);
    }
    for (int v = 0; v < GEN_V; v++) {
        float acc = b2[v];
        for (int o = 0; o < GEN_HM; o++)
            acc += W2[v * GEN_HM + o] * tr->hid[o];
        tr->logits[v] = acc;
    }
}

float gen_trace_forward(const gen_model *m, const gen_config *cfg,
                        const gen_example *ex, gen_trace *tr) {
    GEN_ASSERT(m != NULL);
    GEN_ASSERT(cfg != NULL);
    GEN_ASSERT(ex != NULL);
    GEN_ASSERT(tr != NULL);
    return gen_trace_forward_swap(m, cfg, ex, tr, 0, NULL);
}

float gen_trace_forward_swap(const gen_model *m, const gen_config *cfg,
                             const gen_example *ex, gen_trace *tr,
                             int swap_cycle, const float *W_swap) {
    GEN_ASSERT(m != NULL);
    GEN_ASSERT(cfg != NULL);
    GEN_ASSERT(ex != NULL);
    GEN_ASSERT(tr != NULL);
    GEN_ASSERT(ex->x != NULL);
    GEN_ASSERT(ex->T >= 1 && ex->T <= GEN_TMAX);
    GEN_ASSERT(ex->target >= 0 && ex->target < GEN_V);
    GEN_ASSERT(cfg->cycles >= 0 && cfg->cycles <= GEN_CYCLES);
    GEN_ASSERT(!W_swap || (swap_cycle >= 1 && swap_cycle <= cfg->cycles));
    const float *tL = gen_model_params_const(m, GEN_FAM_THETA_L);
    const float *tR = gen_model_params_const(m, GEN_FAM_THETA_R);
    const float *tC = gen_model_params_const(m, GEN_FAM_THETA_C);
    const float *tW = gen_model_params_const(m, GEN_FAM_THETA_W);
    const float *tA = gen_model_params_const(m, GEN_FAM_THETA_A);
    const float *tM = gen_model_params_const(m, GEN_FAM_THETA_MCORE);
    const int32_t *xL = ex->xL ? ex->xL : ex->x;
    const int32_t *xR = ex->xR ? ex->xR : ex->x;
    memset(tr, 0, sizeof(*tr));
    tr->xL = xL;
    tr->xR = xR;
    tr->T[0] = ex->T;
    tr->T[1] = ex->T;
    tr->target = ex->target;
    tr->cycles = cfg->cycles;
    tr->comm = cfg->comm_disabled ? 0 : 1;
    tr->abound = cfg->adapter_bound_diag;
    /* W0 = 0 (already, from the memset): stateless per transaction,
     * A-19's adopted recommendation, exposed in gen_config. */
    for (int t = 0; t < cfg->cycles; t++) {
        hemi_cycle(tL, tC, 0, xL, ex->T, t, tr);
        hemi_cycle(tR, tC, 1, xR, ex->T, t, tr);
        merge_cycle(tW, tr, t);
        if (W_swap && swap_cycle == t + 1) {
            /* Counterfactual fork (VCC-SLM S13): the intervention
             * lands at the phase boundary; the committed W_{t+1} is
             * replaced before the next cycle's reads, and the
             * contexts below are computed from the swapped state. */
            memcpy(tr->W[t + 1], W_swap, GEN_WSIZE * sizeof(float));
        }
        read_cycle(tC, tr, t);
    }
    metacognate(tM, tA, ex->x, ex->T, tr->W[cfg->cycles], tr);
    /* stable cross-entropy */
    float mx = tr->logits[0];
    for (int v = 1; v < GEN_V; v++)
        if (tr->logits[v] > mx) mx = tr->logits[v];
    float sum = 0.0f;
    for (int v = 0; v < GEN_V; v++) sum += expf(tr->logits[v] - mx);
    return (mx + logf(sum)) - tr->logits[ex->target];
}

void gen_forward_into(const gen_model *m, const gen_config *cfg,
                      const gen_example *ex, gen_forward_result *out,
                      float *W1, float *W2, float *W3, gen_trace *tr) {
    GEN_ASSERT(m != NULL);
    GEN_ASSERT(cfg != NULL);
    GEN_ASSERT(ex != NULL);
    GEN_ASSERT(out != NULL);
    GEN_ASSERT(tr != NULL);
    float loss = gen_trace_forward(m, cfg, ex, tr);
    memcpy(out->logits, tr->logits, sizeof out->logits);
    memcpy(out->a, tr->a, sizeof out->a);
    out->loss = loss;
    static const float zero_w[GEN_WSIZE]; /* an unexecuted cycle has
                                           * no workspace; its digest
                                           * is the zero digest */
    for (int t = 0; t <= GEN_CYCLES; t++) {
        if (t <= cfg->cycles)
            mj_sha256_hex(tr->W[t], GEN_WSIZE * sizeof(float),
                          out->w_digest[t]);
        else
            mj_sha256_hex(zero_w, GEN_WSIZE * sizeof(float),
                          out->w_digest[t]);
    }
    mj_sha256_hex(tr->a, sizeof tr->a, out->a_digest);
    if (W1 && cfg->cycles >= 1)
        memcpy(W1, tr->W[1], GEN_WSIZE * sizeof(float));
    if (W2 && cfg->cycles >= 2)
        memcpy(W2, tr->W[2], GEN_WSIZE * sizeof(float));
    if (W3 && cfg->cycles >= 3)
        memcpy(W3, tr->W[3], GEN_WSIZE * sizeof(float));
}

/* Owning convenience form: creates the trace at this function's
 * declaration and frees it on its only exit path. Callers inside
 * loops use gen_forward_into with a caller-owned trace instead. */
void gen_forward(const gen_model *m, const gen_config *cfg,
                 const gen_example *ex, gen_forward_result *out,
                 float *W1, float *W2, float *W3) {
    GEN_ASSERT(m != NULL);
    GEN_ASSERT(cfg != NULL);
    GEN_ASSERT(ex != NULL);
    GEN_ASSERT(out != NULL);
    gen_trace *tr = gen_trace_create();
    gen_forward_into(m, cfg, ex, out, W1, W2, W3, tr);
    gen_trace_free(tr);
}

void gen_forward_swapped_into(const gen_model *m,
                              const gen_config *cfg,
                              const gen_example *ex, int swap_cycle,
                              const float *W_swap,
                              gen_forward_result *out, gen_trace *tr) {
    GEN_ASSERT(m != NULL);
    GEN_ASSERT(cfg != NULL);
    GEN_ASSERT(ex != NULL);
    GEN_ASSERT(out != NULL);
    GEN_ASSERT(tr != NULL);
    float loss = gen_trace_forward_swap(m, cfg, ex, tr, swap_cycle,
                                        W_swap);
    memcpy(out->logits, tr->logits, sizeof out->logits);
    memcpy(out->a, tr->a, sizeof out->a);
    out->loss = loss;
    for (int t = 0; t <= GEN_CYCLES; t++)
        mj_sha256_hex(tr->W[t], GEN_WSIZE * sizeof(float),
                      out->w_digest[t]);
    mj_sha256_hex(tr->a, sizeof tr->a, out->a_digest);
}

/* Owning convenience form, as gen_forward: creates the trace at
 * this function's declaration and frees it on its only exit path.
 * Callers inside loops use gen_forward_swapped_into instead. */
void gen_forward_swapped(const gen_model *m, const gen_config *cfg,
                         const gen_example *ex, int swap_cycle,
                         const float *W_swap,
                         gen_forward_result *out) {
    GEN_ASSERT(m != NULL);
    GEN_ASSERT(cfg != NULL);
    GEN_ASSERT(ex != NULL);
    GEN_ASSERT(out != NULL);
    gen_trace *tr = gen_trace_create();
    gen_forward_swapped_into(m, cfg, ex, swap_cycle, W_swap, out,
                             tr);
    gen_trace_free(tr);
}

void gen_infer(const gen_model *m, const int32_t *x, int T,
               float logits[GEN_V]) {
    GEN_ASSERT(m != NULL);
    GEN_ASSERT(x != NULL);
    GEN_ASSERT(logits != NULL);
    GEN_ASSERT(T >= 1 && T <= GEN_TMAX);
    for (int s = 0; s < T; s++) GEN_ASSERT(x[s] >= 0 && x[s] < GEN_V);
    /* Bridges inactive: no workspace is created or consulted, and
     * a = A_M(0) = b_A. The result cannot depend on any ponder. */
    const float *tA = gen_model_params_const(m, GEN_FAM_THETA_A);
    const float *tM = gen_model_params_const(m, GEN_FAM_THETA_MCORE);
    gen_trace *tr = gen_trace_create();
    GEN_ASSERT(tr != NULL);
    memset(tr, 0, sizeof(*tr));
    const float *bA = GEN_ADA_BA(tA);
    memcpy(tr->a, bA, sizeof tr->a);
    const float *EM = GEN_MC_EM(tM);
    for (int i = 0; i < GEN_DM; i++) {
        float acc = 0.0f;
        for (int s = 0; s < T; s++) acc += EM[x[s] * GEN_DM + i];
        tr->pM[i] = acc / (float)T;
    }
    const float *W1 = GEN_MC_W1(tM);
    const float *b1 = GEN_MC_B1(tM);
    const float *W2 = GEN_MC_W2(tM);
    const float *b2 = GEN_MC_B2(tM);
    for (int o = 0; o < GEN_HM; o++) {
        float acc = b1[o];
        for (int k = 0; k < GEN_DM; k++)
            acc += W1[o * (GEN_DM + GEN_DA) + k] * tr->pM[k];
        for (int k = 0; k < GEN_DA; k++)
            acc += W1[o * (GEN_DM + GEN_DA) + GEN_DM + k] * tr->a[k];
        tr->hid[o] = tanhf(acc);
    }
    for (int v = 0; v < GEN_V; v++) {
        float acc = b2[v];
        for (int o = 0; o < GEN_HM; o++)
            acc += W2[v * GEN_HM + o] * tr->hid[o];
        logits[v] = acc;
    }
    gen_trace_free(tr);
}
