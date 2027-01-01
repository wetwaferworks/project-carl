/* Genesis miniature: analytic backward per GENESIS-ARCHITECTURE.md
 * section 5 (path classes P1-P9), batch gradients, the finite-
 * difference checker, the optimizer candidate rule, and policy
 * derivation. Gradients are computed for every family in every
 * configuration; freezing suppresses application, never computation
 * (section 5.1: frozen is not detached). */
#include "genesis/gen_genesis.h"
#include "gen_internal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* The workspace layout (gen_bwd_ws) lives in gen_internal.h,
 * beside the trace's; this file implements its lifecycle: the
 * single-workspace primitive, the per-slot pool, and the batch
 * gradient forms that use it. */

/* Total parameter count across all families: the size of one
 * batch storage set (acc or one). Computed, never allocated. */
static size_t ws_batch_total(void) {
    size_t total = 0;
    for (int f = 0; f < GEN_FAM_COUNT; f++)
        total += gen_model_family_count(f);
    GEN_ASSERT(total > 0);
    GEN_ASSERT(total == gen_model_total_count());
    return total;
}

/* Wire one workspace's fields from its storage bases. The wiring
 * loop allocates nothing: acc[] and one[] are carved out of the
 * two backing blocks by pointer arithmetic alone. For a pooled
 * workspace the bases are that slot's slices of the pool blocks,
 * and slot 0's slices are the block bases themselves, which is
 * what gen_bwd_ws_pool_free recovers. */
static void ws_wire(gen_bwd_ws *ws, gen_trace *tr, float *dh,
                    float *dctx, float *dW, float *dWp,
                    float *acc_block, float *one_block) {
    GEN_ASSERT(ws != NULL);
    size_t off = 0;
    ws->tr = tr;
    ws->dh = dh;
    ws->dctx = dctx;
    ws->dW = dW;
    ws->dWp = dWp;
    ws->acc_block = acc_block;
    ws->one_block = one_block;
    for (int f = 0; f < GEN_FAM_COUNT; f++) {
        ws->acc[f] = acc_block ? acc_block + off : NULL;
        ws->one[f] = one_block ? one_block + off : NULL;
        off += gen_model_family_count(f);
    }
    GEN_ASSERT(off == ws_batch_total());
}

/* The backward workspace allocator primitive (Allocation
 * Discipline): every allocation sits in this function's
 * declaration block, and ownership transfers visibly to the
 * caller through the return value; the caller releases the
 * workspace with gen_bwd_ws_free at its own scope exit. */
gen_bwd_ws *gen_bwd_ws_create(void) {
    gen_bwd_ws *ws = (gen_bwd_ws *)calloc(1, sizeof(*ws));
    const size_t total = ws_batch_total();
    gen_trace *tr = ws ? gen_trace_create() : NULL;
    float *dh = ws ? (float *)calloc((size_t)GEN_CYCLES * 2 * GEN_NB
                                     * GEN_TMAX * GEN_DS,
                                     sizeof(float)) : NULL;
    float *dctx = ws ? (float *)calloc((size_t)GEN_CYCLES * 2
                                       * GEN_NB * GEN_DS,
                                       sizeof(float)) : NULL;
    float *dW = ws ? (float *)calloc(GEN_WSIZE, sizeof(float)) : NULL;
    float *dWp = ws ? (float *)calloc(GEN_WSIZE, sizeof(float)) : NULL;
    float *accb = ws ? (float *)calloc(total, sizeof(float)) : NULL;
    float *oneb = ws ? (float *)calloc(total, sizeof(float)) : NULL;
    if (!ws) return NULL;
    if (!tr || !dh || !dctx || !dW || !dWp || !accb || !oneb) {
        gen_trace_free(tr);
        free(dh); free(dctx); free(dW); free(dWp);
        free(accb); free(oneb);
        free(ws);
        return NULL;
    }
    ws_wire(ws, tr, dh, dctx, dW, dWp, accb, oneb);
    GEN_ASSERT(ws->tr != NULL && ws->dh != NULL && ws->dctx != NULL && ws->dW != NULL && ws->dWp != NULL && ws->acc_block != NULL && ws->one_block != NULL);
    return ws;
}

void gen_bwd_ws_free(gen_bwd_ws *ws) {
    if (!ws) return;
    gen_trace_free(ws->tr);
    free(ws->dh); free(ws->dctx); free(ws->dW); free(ws->dWp);
    free(ws->acc_block); free(ws->one_block);
    free(ws);
}

/* Caller-owned backward workspace pool (Power of Ten Pass 4,
 * FU-2): a fixed set of allocations at this primitive's own
 * declaration buys n workspaces, one per worker slot (slot t
 * uses pool + t); ownership of the whole pool transfers visibly
 * to the caller, who releases it with gen_bwd_ws_pool_free at
 * its own scope exit. A dispatch that computes gradients on
 * several worker slots gives each slot its own workspace from
 * one pool, so no loop and no per-example call allocates
 * backward storage. Pool slots are released only through
 * gen_bwd_ws_pool_free, never through gen_bwd_ws_free: their
 * buffers are slices of the pool's shared blocks. */
gen_bwd_ws *gen_bwd_ws_pool_create(int n) {
    gen_bwd_ws *pool = n >= 1 ? (gen_bwd_ws *)calloc((size_t)n,
                                                     sizeof(gen_bwd_ws))
                              : NULL;
    const size_t dh_n = (size_t)GEN_CYCLES * 2 * GEN_NB * GEN_TMAX
                        * GEN_DS;
    const size_t dctx_n = (size_t)GEN_CYCLES * 2 * GEN_NB * GEN_DS;
    const size_t total = ws_batch_total();
    gen_trace *traces = pool ? gen_trace_pool_create(n) : NULL;
    float *dh = pool ? (float *)calloc((size_t)n * dh_n,
                                       sizeof(float)) : NULL;
    float *dctx = pool ? (float *)calloc((size_t)n * dctx_n,
                                         sizeof(float)) : NULL;
    float *dW = pool ? (float *)calloc((size_t)n * GEN_WSIZE,
                                       sizeof(float)) : NULL;
    float *dWp = pool ? (float *)calloc((size_t)n * GEN_WSIZE,
                                        sizeof(float)) : NULL;
    float *accb = pool ? (float *)calloc((size_t)n * total,
                                         sizeof(float)) : NULL;
    float *oneb = pool ? (float *)calloc((size_t)n * total,
                                         sizeof(float)) : NULL;
    GEN_ASSERT(n >= 1);
    if (!pool) return NULL;
    if (!traces || !dh || !dctx || !dW || !dWp || !accb || !oneb) {
        gen_trace_pool_free(traces);
        free(dh); free(dctx); free(dW); free(dWp);
        free(accb); free(oneb);
        free(pool);
        return NULL;
    }
    for (int t = 0; t < n; t++)
        ws_wire(pool + t, traces + t, dh + (size_t)t * dh_n,
                dctx + (size_t)t * dctx_n, dW + (size_t)t * GEN_WSIZE,
                dWp + (size_t)t * GEN_WSIZE, accb + (size_t)t * total,
                oneb + (size_t)t * total);
    return pool;
}

void gen_bwd_ws_pool_free(gen_bwd_ws *pool) {
    if (!pool) return;
    /* Slot 0's fields hold the block bases: dh, dctx, acc_block,
     * and one_block are never reassigned after wiring, and dW and
     * dWp hold the two workspace block bases in some order
     * (backward_ws swaps the two pointers within a slot as it
     * descends; it never moves a pointer across slots). Freeing
     * both fields therefore frees each block exactly once. */
    gen_trace_pool_free(pool[0].tr);
    free(pool[0].dh); free(pool[0].dctx);
    free(pool[0].dW); free(pool[0].dWp);
    free(pool[0].acc_block); free(pool[0].one_block);
    free(pool);
}

#define DH(ws, t, s, b) \
    ((ws)->dh + (((size_t)(t) * 2 + (s)) * GEN_NB + (b)) \
     * (GEN_TMAX * GEN_DS))
#define DCTX(ws, t, s, b) \
    ((ws)->dctx + (((size_t)(t) * 2 + (s)) * GEN_NB + (b)) * GEN_DS)

/* Hemisphere backward, stage 1 (rebuild): rebuild hin and act
 * for one block exactly as the forward computed them. */
static void hemi_rebuild(const float *blk, const float *hprev,
                         const float *ctxv, const gen_trace *tr,
                         int t, int T, int d, float *hin, float *act) {
    GEN_ASSERT(blk != NULL);
    GEN_ASSERT(hprev != NULL);
    GEN_ASSERT(ctxv != NULL);
    GEN_ASSERT(tr != NULL);
    GEN_ASSERT(hin != NULL);
    GEN_ASSERT(act != NULL);
    GEN_ASSERT(T >= 1 && T <= GEN_TMAX);
    GEN_ASSERT(d == GEN_DS);
    const float *W1 = GEN_BLK_W1(blk);
    for (int s = 0; s < T; s++)
        for (int i = 0; i < d; i++) {
            float hv = hprev[s * d + i];
            if (t >= 1 && tr->comm) hv += ctxv[i];
            hin[s * d + i] = hv;
        }
    for (int s = 0; s < T; s++)
        for (int j = 0; j < d; j++) {
            float acc = GEN_BLK_B1(blk)[j];
            for (int i = 0; i < d; i++)
                acc += W1[j * d + i] * hin[s * d + i];
            act[s * d + j] = tanhf(acc);
        }
}

/* Hemisphere backward, stage 2 (output gradient): out = hin +
 * W2.act + b2, so the block output gradients dhout give dact
 * and the W2 and b2 parameter gradients, in that order. */
static void hemi_out_grad(const float *blk, const float *dhout,
                          const float *act, int T, int d,
                          float *gblk, float *dact) {
    GEN_ASSERT(blk != NULL);
    GEN_ASSERT(dhout != NULL);
    GEN_ASSERT(act != NULL);
    GEN_ASSERT(gblk != NULL);
    GEN_ASSERT(dact != NULL);
    GEN_ASSERT(T >= 1 && T <= GEN_TMAX);
    GEN_ASSERT(d == GEN_DS);
    const float *W2 = GEN_BLK_W2(blk);
    float *gW2 = GEN_BLK_W2(gblk);
    float *gb2 = GEN_BLK_B2(gblk);
    for (int s = 0; s < T; s++)
        for (int k = 0; k < d; k++) {
            float acc = 0.0f;
            for (int j = 0; j < d; j++)
                acc += dhout[s * d + j] * W2[j * d + k];
            dact[s * d + k] = acc;
        }
    for (int j = 0; j < d; j++) {
        float sb = 0.0f;
        for (int s = 0; s < T; s++) sb += dhout[s * d + j];
        gb2[j] += sb;
        for (int k = 0; k < d; k++) {
            float acc = 0.0f;
            for (int s = 0; s < T; s++)
                acc += dhout[s * d + j] * act[s * d + k];
            gW2[j * d + k] += acc;
        }
    }
}

/* Hemisphere backward, stage 3 (tanh gradient): through the
 * tanh, giving dhin and the W1 and b1 parameter gradients,
 * in that order. */
static void hemi_tanh_grad(const float *blk, const float *dhout,
                           const float *act, const float *hin,
                           int T, int d, float *gblk,
                           const float *dact, float *dhin) {
    GEN_ASSERT(blk != NULL);
    GEN_ASSERT(dhout != NULL);
    GEN_ASSERT(act != NULL);
    GEN_ASSERT(hin != NULL);
    GEN_ASSERT(gblk != NULL);
    GEN_ASSERT(dact != NULL);
    GEN_ASSERT(dhin != NULL);
    GEN_ASSERT(T >= 1 && T <= GEN_TMAX);
    GEN_ASSERT(d == GEN_DS);
    const float *W1 = GEN_BLK_W1(blk);
    float *gW1 = GEN_BLK_W1(gblk);
    float *gb1 = GEN_BLK_B1(gblk);
    /* through tanh: dpre[s][k], computed once */
    float dpre[GEN_TMAX * GEN_DS];
    for (int s = 0; s < T; s++)
        for (int k = 0; k < d; k++)
            dpre[s * d + k] = dact[s * d + k]
                              * (1.0f - act[s * d + k]
                                 * act[s * d + k]);
    for (int s = 0; s < T; s++)
        for (int i = 0; i < d; i++) {
            float acc = dhout[s * d + i];
            for (int k = 0; k < d; k++)
                acc += dpre[s * d + k] * W1[k * d + i];
            dhin[s * d + i] = acc;
        }
    for (int k = 0; k < d; k++) {
        float sb = 0.0f;
        for (int s = 0; s < T; s++) sb += dpre[s * d + k];
        gb1[k] += sb;
        for (int i = 0; i < d; i++) {
            float acc = 0.0f;
            for (int s = 0; s < T; s++)
                acc += dpre[s * d + k] * hin[s * d + i];
            gW1[k * d + i] += acc;
        }
    }
}

/* Hemisphere backward, stage 4 (handoff): the context branch
 * (the context was added at every position), then dhin to the
 * block below, or to the embeddings at block 0. */
static void hemi_handoff(gen_bwd_ws *ws, const gen_trace *tr,
                         int t, int side, int b, int T, int d,
                         const float *dhin, float *gFam) {
    GEN_ASSERT(ws != NULL);
    GEN_ASSERT(tr != NULL);
    GEN_ASSERT(dhin != NULL);
    GEN_ASSERT(gFam != NULL);
    GEN_ASSERT(side == 0 || side == 1);
    GEN_ASSERT(b >= 0 && b < GEN_NB);
    GEN_ASSERT(T >= 1 && T <= GEN_TMAX);
    GEN_ASSERT(d == GEN_DS);
    /* context branch: the context was added at every position */
    if (t >= 1 && tr->comm) {
        float *dc = DCTX(ws, t, side, b);
        for (int i = 0; i < d; i++) {
            float acc = 0.0f;
            for (int s = 0; s < T; s++) acc += dhin[s * d + i];
            dc[i] = acc;
        }
    }
    /* hand dhin to the block below, or to the embeddings */
    if (b > 0) {
        float *below = DH(ws, t, side, b - 1);
        for (int i = 0; i < T * d; i++) below[i] += dhin[i];
    } else {
        float *gE = GEN_HEMI_E(gFam);
        float *gPE = GEN_HEMI_PE(gFam);
        /* token ids are needed for the embedding rows; the trace
         * does not carry them, so gen_backward_ws passes them via
         * the trace's example copy (see below). */
        const int32_t *xs = (side == 0) ? ws->tr->xL : ws->tr->xR;
        for (int s = 0; s < T; s++)
            for (int i = 0; i < d; i++) {
                gE[xs[s] * d + i] += dhin[s * d + i];
                gPE[s * d + i] += dhin[s * d + i];
            }
    }
}

/* Hemisphere backward for one cycle and side: consumes the block
 * output gradients dh[t][side][*] (filled by the writer path),
 * produces block/embedding parameter gradients and the context
 * gradients dctx[t][side][*]. The four stages above run per
 * block, descending, in the original order. */
static void hemi_backward(const float *fam, const gen_trace *tr,
                          gen_bwd_ws *ws, int t, int side,
                          float *gFam) {
    const int d = GEN_DS;
    GEN_ASSERT(fam != NULL);
    GEN_ASSERT(tr != NULL);
    GEN_ASSERT(ws != NULL);
    GEN_ASSERT(gFam != NULL);
    GEN_ASSERT(t >= 0 && t < GEN_CYCLES);
    GEN_ASSERT(side == 0 || side == 1);
    const int T = tr->T[side];
    GEN_ASSERT(T >= 1 && T <= GEN_TMAX);
    float dhin[GEN_TMAX * GEN_DS];
    float dact[GEN_TMAX * GEN_DS];
    float hin[GEN_TMAX * GEN_DS];
    float act[GEN_TMAX * GEN_DS];
    const int32_t *x = NULL; /* set below from trace inputs */
    (void)x;
    for (int b = GEN_NB - 1; b >= 0; b--) {
        const float *blk = GEN_HEMI_BLK(fam, b);
        float *gblk = GEN_HEMI_BLK(gFam, b);
        const float *hprev = (b == 0) ? tr->emb[side]
                                      : tr->h[t][side][b - 1];
        const float *ctxv = tr->ctx[t][side][b];
        const float *dhout = DH(ws, t, side, b);
        hemi_rebuild(blk, hprev, ctxv, tr, t, T, d, hin, act);
        hemi_out_grad(blk, dhout, act, T, d, gblk, dact);
        hemi_tanh_grad(blk, dhout, act, hin, T, d, gblk, dact, dhin);
        hemi_handoff(ws, tr, t, side, b, T, d, dhin, gFam);
    }
}

/* Full backward, stage 1 (prologue): zero the gradient arrays
 * and the workspace gradient fields, run the forward trace, and
 * record the example's token ids on the trace. Returns the
 * loss. */
static float bwd_prologue(const gen_model *m, const gen_config *cfg,
                          const gen_example *ex,
                          float *grads[GEN_FAM_COUNT],
                          gen_bwd_ws *ws) {
    GEN_ASSERT(m != NULL);
    GEN_ASSERT(cfg != NULL);
    GEN_ASSERT(ex != NULL);
    GEN_ASSERT(ws != NULL);
    GEN_ASSERT(ws->tr != NULL && ws->dh != NULL && ws->dctx != NULL && ws->dW != NULL);
    for (int f = 0; f < GEN_FAM_COUNT; f++) GEN_ASSERT(grads[f] != NULL);
    for (int f = 0; f < GEN_FAM_COUNT; f++)
        memset(grads[f], 0, gen_model_family_count(f) * sizeof(float));
    memset(ws->dh, 0, (size_t)GEN_CYCLES * 2 * GEN_NB * GEN_TMAX
                      * GEN_DS * sizeof(float));
    memset(ws->dctx, 0, (size_t)GEN_CYCLES * 2 * GEN_NB * GEN_DS
                        * sizeof(float));
    memset(ws->dW, 0, GEN_WSIZE * sizeof(float));
    gen_trace *tr = ws->tr;
    float loss = gen_trace_forward(m, cfg, ex, tr);
    tr->xL = ex->xL ? ex->xL : ex->x;
    tr->xR = ex->xR ? ex->xR : ex->x;
    return loss;
}

/* Metacognate, stage 1 (softmax, P1): the softmax gradient
 * dlog, the W2 and b2 parameter gradients, and dhid, the hidden
 * layer's output gradient. */
static void meta_softmax(const gen_trace *tr, const float *tM,
                         float *gM, float *dhid) {
    GEN_ASSERT(tr != NULL);
    GEN_ASSERT(tM != NULL);
    GEN_ASSERT(gM != NULL);
    GEN_ASSERT(dhid != NULL);
    float mx = tr->logits[0];
    for (int v = 1; v < GEN_V; v++)
        if (tr->logits[v] > mx) mx = tr->logits[v];
    float sum = 0.0f;
    float dlog[GEN_V];
    for (int v = 0; v < GEN_V; v++) {
        dlog[v] = expf(tr->logits[v] - mx);
        sum += dlog[v];
    }
    for (int v = 0; v < GEN_V; v++) dlog[v] /= sum;
    dlog[tr->target] -= 1.0f;
    const float *W2 = GEN_MC_W2(tM);
    for (int o = 0; o < GEN_HM; o++) dhid[o] = 0.0f;
    for (int v = 0; v < GEN_V; v++) {
        float *gw2 = GEN_MC_W2(gM) + (size_t)v * GEN_HM;
        for (int o = 0; o < GEN_HM; o++) {
            gw2[o] += dlog[v] * tr->hid[o];
            dhid[o] += dlog[v] * W2[v * GEN_HM + o];
        }
        GEN_MC_B2(gM)[v] += dlog[v];
    }
}

/* Metacognate, stage 2 (hidden layer, P1): the W1 and b1
 * parameter gradients, the embedding gradients, and da, the
 * adapter output gradient before the bound chain. */
static void meta_hidden(const gen_trace *tr, const gen_example *ex,
                        const float *tM, float *gM,
                        const float *dhid, float *da) {
    GEN_ASSERT(tr != NULL);
    GEN_ASSERT(ex != NULL);
    GEN_ASSERT(tM != NULL);
    GEN_ASSERT(gM != NULL);
    GEN_ASSERT(dhid != NULL);
    GEN_ASSERT(da != NULL);
    const float *W1 = GEN_MC_W1(tM);
    for (int o = 0; o < GEN_DA; o++) da[o] = 0.0f;
    float *gw1 = GEN_MC_W1(gM);
    float *gb1 = GEN_MC_B1(gM);
    float *gem = GEN_MC_EM(gM);
    const int T = tr->T[0];
    GEN_ASSERT(T >= 1 && T <= GEN_TMAX);
    for (int o = 0; o < GEN_HM; o++) {
        float dpre = dhid[o] * (1.0f - tr->hid[o] * tr->hid[o]);
        gb1[o] += dpre;
        for (int k = 0; k < GEN_DM; k++)
            gw1[o * (GEN_DM + GEN_DA) + k] += dpre * tr->pM[k];
        for (int k = 0; k < GEN_DA; k++) {
            gw1[o * (GEN_DM + GEN_DA) + GEN_DM + k]
                += dpre * tr->a[k];
            da[k] += dpre * W1[o * (GEN_DM + GEN_DA) + GEN_DM + k];
        }
        for (int k = 0; k < GEN_DM; k++) {
            float dp = dpre * W1[o * (GEN_DM + GEN_DA) + k];
            for (int s = 0; s < T; s++)
                gem[ex->x[s] * GEN_DM + k] += dp / (float)T;
        }
    }
}

/* Metacognate, stage 3 (bound chain): da currently holds
 * dL/d(a_bounded); chain through the bound so it becomes
 * dL/d(a_pre) before the adapter gradients are formed.
 * Mode 1 (tanh): multiply by (1 - a^2). Mode 2 (rms norm,
 * active branch): da := s * (da - a * (a . da) / GEN_DA),
 * the transpose of the forward Jacobian s * (I - a a^T / D)
 * (the Jacobian is symmetric). */
static void meta_bound(const gen_trace *tr, float *da) {
    GEN_ASSERT(tr != NULL);
    GEN_ASSERT(da != NULL);
    if (tr->abound == 1) {
        for (int k = 0; k < GEN_DA; k++)
            da[k] *= 1.0f - tr->a[k] * tr->a[k];
    } else if (tr->abound == 2 && tr->anorm_active) {
        float adot = 0.0f;
        for (int k = 0; k < GEN_DA; k++) adot += tr->a[k] * da[k];
        float coef = adot / (float)GEN_DA;
        for (int k = 0; k < GEN_DA; k++)
            da[k] = tr->anorm_scale * (da[k] - tr->a[k] * coef);
    }
}

/* Adapter (P2) and into the final workspace (P3): the adapter
 * parameter gradients from da, and the per-cell workspace
 * gradient shares when communication ran. */
static void adapter_grads(const gen_trace *tr, const float *tA,
                          float *gA, gen_bwd_ws *ws,
                          const float *da) {
    GEN_ASSERT(tr != NULL);
    GEN_ASSERT(tA != NULL);
    GEN_ASSERT(gA != NULL);
    GEN_ASSERT(ws != NULL);
    GEN_ASSERT(da != NULL);
    float *gwa = GEN_ADA_WA(gA);
    float *gba = GEN_ADA_BA(gA);
    const float *WA = GEN_ADA_WA(tA);
    for (int o = 0; o < GEN_DA; o++) {
        gba[o] += da[o];
        for (int k = 0; k < GEN_NB * GEN_D; k++)
            gwa[o * (GEN_NB * GEN_D) + k] += da[o] * tr->cm[k];
    }
    if (tr->cycles > 0 && tr->comm) {
        for (int b = 0; b < GEN_NB; b++)
            for (int k = 0; k < GEN_D; k++) {
                float dcm = 0.0f;
                for (int o = 0; o < GEN_DA; o++)
                    dcm += da[o] * WA[o * (GEN_NB * GEN_D)
                                      + b * GEN_D + k];
                float per = dcm / (float)GEN_CELLS;
                for (int c = 0; c < GEN_CELLS; c++)
                    ws->dW[(b * GEN_CELLS + c) * GEN_D + k] += per;
            }
    }
}

/* Cycle stage 1 (merge, P4 and P7), one block: the staged
 * contributions do not depend on the cell, so they are computed
 * once per block into dAv; the cell loop then forms the merge
 * parameter gradients and the three workspace gradient shares
 * (dprev into dWp, dAv to the writers). */
static void cycle_merge_block(const gen_trace *tr, gen_bwd_ws *ws,
                              int t, int b, const float *tW,
                              float *gW, float (*dAv)[GEN_D]) {
    GEN_ASSERT(tr != NULL);
    GEN_ASSERT(ws != NULL);
    GEN_ASSERT(tW != NULL);
    GEN_ASSERT(gW != NULL);
    GEN_ASSERT(dAv != NULL);
    GEN_ASSERT(t >= 0 && t < GEN_CYCLES);
    GEN_ASSERT(b >= 0 && b < GEN_NB);
    const float *mu = GEN_MU_BLK(tW, b);
    memset(dAv, 0, 2 * GEN_D * sizeof(float));
    float alc[GEN_D], arc[GEN_D];
    for (int k = 0; k < GEN_D; k++) {
        alc[k] = tr->g[t][0][b][k] * tr->v[t][0][b][k];
        arc[k] = tr->g[t][1][b][k] * tr->v[t][1][b][k];
    }
    for (int c = 0; c < GEN_CELLS; c++) {
        float m0 = mu[c], mL = mu[64 + c], mR = mu[128 + c];
        float mm = m0;
        if (mL > mm) mm = mL;
        if (mR > mm) mm = mR;
        float e0 = expf(m0 - mm), eL = expf(mL - mm),
              eR = expf(mR - mm);
        float ssum = (e0 + eL) + eR;
        float w0 = e0 / ssum, wL = eL / ssum, wR = eR / ssum;
        const float *dout = ws->dW + (b * GEN_CELLS + c) * GEN_D;
        const float *wsrc = tr->W[t] + (b * GEN_CELLS + c) * GEN_D;
        float *dprev = ws->dWp + (b * GEN_CELLS + c) * GEN_D;
        float dw0 = 0.0f, dwL = 0.0f, dwR = 0.0f;
        for (int k = 0; k < GEN_D; k++) {
            dw0 += dout[k] * wsrc[k];
            dwL += dout[k] * alc[k];
            dwR += dout[k] * arc[k];
            dprev[k] += w0 * dout[k];
            dAv[0][k] += wL * dout[k];
            dAv[1][k] += wR * dout[k];
        }
        float tot = w0 * dw0 + wL * dwL + wR * dwR;
        float *gmu = GEN_MU_BLK(gW, b);
        gmu[c] += w0 * (dw0 - tot);
        gmu[64 + c] += wL * (dwL - tot);
        gmu[128 + c] += wR * (dwR - tot);
    }
}

/* Cycle stage 2 (writers, P5), one block, both sides: the
 * writer parameter gradients from dAv and the block output
 * gradient shares into dh for this cycle and side. */
static void cycle_writers_block(const gen_trace *tr, gen_bwd_ws *ws,
                                int t, int b, const float *tC,
                                float *gC,
                                float (*dAv)[GEN_D]) {
    GEN_ASSERT(tr != NULL);
    GEN_ASSERT(ws != NULL);
    GEN_ASSERT(tC != NULL);
    GEN_ASSERT(gC != NULL);
    GEN_ASSERT(dAv != NULL);
    GEN_ASSERT(t >= 0 && t < GEN_CYCLES);
    GEN_ASSERT(b >= 0 && b < GEN_NB);
    for (int side = 0; side < 2; side++) {
        const float *vcc = GEN_VCC_BLK(tC, b);
        const float *A = (side == 0) ? GEN_VCC_AL(vcc)
                                     : GEN_VCC_AR(vcc);
        const float *G = (side == 0) ? GEN_VCC_GL(vcc)
                                     : GEN_VCC_GR(vcc);
        float *gvcc = GEN_VCC_BLK(gC, b);
        float *gA_ = (side == 0) ? GEN_VCC_AL(gvcc)
                                 : GEN_VCC_AR(gvcc);
        float *gG_ = (side == 0) ? GEN_VCC_GL(gvcc)
                                 : GEN_VCC_GR(gvcc);
        float *gg0 = (side == 0) ? GEN_VCC_G0L(gvcc)
                                 : GEN_VCC_G0R(gvcc);
        const float *hb = tr->hbar[t][side][b];
        const int T = tr->T[side];
        float dhbar[GEN_DS];
        for (int i = 0; i < GEN_DS; i++) dhbar[i] = 0.0f;
        for (int k = 0; k < GEN_D; k++) {
            float dv = dAv[side][k] * tr->g[t][side][b][k];
            float dgp = dAv[side][k] * tr->v[t][side][b][k]
                        * tr->g[t][side][b][k]
                        * (1.0f - tr->g[t][side][b][k]);
            gg0[k] += dgp;
            for (int i = 0; i < GEN_DS; i++) {
                gA_[k * GEN_DS + i] += dv * hb[i];
                gG_[k * GEN_DS + i] += dgp * hb[i];
                dhbar[i] += dv * A[k * GEN_DS + i]
                            + dgp * G[k * GEN_DS + i];
            }
        }
        float *dhb = DH(ws, t, side, b);
        for (int s = 0; s < T; s++)
            for (int i = 0; i < GEN_DS; i++)
                dhb[s * GEN_DS + i] += dhbar[i] / (float)T;
    }
}

/* Cycle stage 3 (readers, P6), one cycle: context gradients at
 * cycle t flow into W_t, through the reader parameter gradients
 * and the per-cell shares into dWp. */
static void cycle_readers(const gen_trace *tr, gen_bwd_ws *ws,
                          int t, const float *tC, float *gC) {
    GEN_ASSERT(tr != NULL);
    GEN_ASSERT(ws != NULL);
    GEN_ASSERT(tC != NULL);
    GEN_ASSERT(gC != NULL);
    GEN_ASSERT(t >= 0 && t < GEN_CYCLES);
    for (int side = 0; side < 2; side++) {
        for (int b = 0; b < GEN_NB; b++) {
            const float *vcc = GEN_VCC_BLK(tC, b);
            const float *P = (side == 0) ? GEN_VCC_PWL(vcc)
                                         : GEN_VCC_PWR(vcc);
            float *gvcc = GEN_VCC_BLK(gC, b);
            float *gP = (side == 0) ? GEN_VCC_PWL(gvcc)
                                    : GEN_VCC_PWR(gvcc);
            const float *dc = DCTX(ws, t, side, b);
            float mean[GEN_D];
            for (int k = 0; k < GEN_D; k++) {
                float acc = 0.0f;
                for (int c = 0; c < GEN_CELLS; c++)
                    acc += tr->W[t][(b * GEN_CELLS + c) * GEN_D + k];
                mean[k] = acc / (float)GEN_CELLS;
            }
            for (int i = 0; i < GEN_DS; i++) {
                for (int k = 0; k < GEN_D; k++)
                    gP[i * GEN_D + k] += dc[i] * mean[k];
            }
            for (int k = 0; k < GEN_D; k++) {
                float dm = 0.0f;
                for (int i = 0; i < GEN_DS; i++)
                    dm += dc[i] * P[i * GEN_D + k];
                float per = dm / (float)GEN_CELLS;
                for (int c = 0; c < GEN_CELLS; c++)
                    ws->dWp[(b * GEN_CELLS + c) * GEN_D + k] += per;
            }
        }
    }
}

/* Full backward for one example. grads[f] are complete family arrays;
 * they are zeroed here and filled. Returns the loss. The stages
 * above run in the original order: prologue, metacognate (P1,
 * P2, P3), then cycles descending (P4 to P9 per cycle). */
static float backward_ws(const gen_model *m, const gen_config *cfg,
                         const gen_example *ex,
                         float *grads[GEN_FAM_COUNT], gen_bwd_ws *ws) {
    GEN_ASSERT(m != NULL);
    GEN_ASSERT(cfg != NULL);
    GEN_ASSERT(ex != NULL);
    GEN_ASSERT(ws != NULL);
    GEN_ASSERT(ws->tr != NULL && ws->dh != NULL && ws->dctx != NULL && ws->dW != NULL && ws->dWp != NULL);
    for (int f = 0; f < GEN_FAM_COUNT; f++) GEN_ASSERT(grads[f] != NULL);
    float loss = bwd_prologue(m, cfg, ex, grads, ws);
    gen_trace *tr = ws->tr;
    const float *tC = gen_model_params_const(m, GEN_FAM_THETA_C);
    const float *tW = gen_model_params_const(m, GEN_FAM_THETA_W);
    const float *tA = gen_model_params_const(m, GEN_FAM_THETA_A);
    const float *tM = gen_model_params_const(m, GEN_FAM_THETA_MCORE);
    float *gC = grads[GEN_FAM_THETA_C];
    float *gW = grads[GEN_FAM_THETA_W];
    float *gA = grads[GEN_FAM_THETA_A];
    float *gM = grads[GEN_FAM_THETA_MCORE];
    /* ---- Metacognate (P1, P2, P3) ---- */
    float dhid[GEN_HM];
    float da[GEN_DA];
    meta_softmax(tr, tM, gM, dhid);
    meta_hidden(tr, ex, tM, gM, dhid, da);
    /* Crew GH bounded-adapter diagnostic: the bound chain is
     * meta_bound, stage 3 of the metacognate above. */
    meta_bound(tr, da);
    /* adapter (P2) and into the final workspace (P3) */
    adapter_grads(tr, tA, gA, ws, da);
    /* ---- cycles, descending (P4-P8) ---- */
    for (int t = tr->cycles - 1; t >= 0; t--) {
        GEN_ASSERT(ws->dW != NULL && ws->dWp != NULL && ws->dW != ws->dWp);
        memset(ws->dWp, 0, GEN_WSIZE * sizeof(float));
        if (tr->comm) {
            /* merge backward at t (P4, P7) and writers (P5) */
            for (int b = 0; b < GEN_NB; b++) {
                float dAv[2][GEN_D];
                cycle_merge_block(tr, ws, t, b, tW, gW, dAv);
                cycle_writers_block(tr, ws, t, b, tC, gC, dAv);
            }
        }
        /* hemisphere backward at cycle t (P5b, P6 sources, P9) */
        hemi_backward(gen_model_params_const(m, GEN_FAM_THETA_L),
                      tr, ws, t, 0, grads[GEN_FAM_THETA_L]);
        hemi_backward(gen_model_params_const(m, GEN_FAM_THETA_R),
                      tr, ws, t, 1, grads[GEN_FAM_THETA_R]);
        /* readers (P6): context gradients at cycle t flow into W_t */
        if (tr->comm && t >= 1) cycle_readers(tr, ws, t, tC, gC);
        /* dWp is now the complete dW_t; it becomes the next dW */
        float *tmp = ws->dW;
        ws->dW = ws->dWp;
        ws->dWp = tmp;
    }
    return loss;
}

/* Total gradient elements over the families the caller skipped
 * (grads[f] NULL): the size of the backing block gen_backward
 * wires its own[] pointers into. Pure counting; allocates
 * nothing, so gen_backward can size its block inside its own
 * declaration block. */
static size_t bwd_skipped_total(float *const grads[GEN_FAM_COUNT]) {
    GEN_ASSERT(grads != NULL);
    size_t total = 0;
    for (int f = 0; f < GEN_FAM_COUNT; f++)
        if (!grads[f]) total += gen_model_family_count(f);
    return total;
}

void gen_backward(const gen_model *m, const gen_config *cfg,
                  const gen_example *ex,
                  float *grads[GEN_FAM_COUNT]) {
    float *tmp[GEN_FAM_COUNT];
    float *own[GEN_FAM_COUNT];
    /* One backing block for every family the caller skipped, in
     * place of the per-family callocs this function used to make
     * inside its wiring loop (Pass 4): the block is allocated in
     * this leading declaration, sized by bwd_skipped_total, the
     * wiring loop below only assigns pointers into it, and the
     * block is freed on the function's only exit path. A failed
     * allocation leaves own_block NULL, exactly as a failed
     * per-family calloc left own[f] NULL before Pass 4. */
    size_t total = bwd_skipped_total(grads);
    float *own_block = total ? (float *)calloc(total, sizeof(float))
                             : NULL;
    size_t off = 0;
    gen_bwd_ws *ws;
    for (int f = 0; f < GEN_FAM_COUNT; f++) {
        if (grads[f]) {
            own[f] = NULL;
            tmp[f] = grads[f];
        } else {
            own[f] = own_block ? own_block + off : NULL;
            off += gen_model_family_count(f);
            tmp[f] = own[f];
        }
    }
    GEN_ASSERT(m != NULL);
    GEN_ASSERT(cfg != NULL);
    GEN_ASSERT(ex != NULL);
    GEN_ASSERT(grads != NULL);
    ws = gen_bwd_ws_create();
    if (ws) {
        backward_ws(m, cfg, ex, tmp, ws);
        gen_bwd_ws_free(ws);
    }
    free(own_block);
}

float gen_batch_grad_into(const gen_model *m, const gen_config *cfg,
                          const gen_example *batch, size_t n,
                          float *grads_out[GEN_FAM_COUNT],
                          gen_bwd_ws *ws) {
    float total = 0.0f;
    GEN_ASSERT(m != NULL);
    GEN_ASSERT(cfg != NULL);
    GEN_ASSERT(batch != NULL);
    GEN_ASSERT(grads_out != NULL);
    GEN_ASSERT(ws != NULL);
    GEN_ASSERT(ws->tr != NULL && ws->acc[0] != NULL && ws->one[0] != NULL);
    /* The workspace is the caller's and is reused across calls.
     * The accumulator is zeroed here, at this function's entry,
     * so reuse is indistinguishable from the fresh callocs the
     * owning form used before this pass; backward_ws zeroes the
     * per-example arrays on every example. The arithmetic below
     * (per-example backward, accumulation in index order, one
     * division at the end) is the pre-pass sequence unchanged. */
    for (int f = 0; f < GEN_FAM_COUNT; f++)
        memset(ws->acc[f], 0,
               gen_model_family_count(f) * sizeof(float));
    for (size_t i = 0; i < n; i++) {
        total += backward_ws(m, cfg, &batch[i], ws->one, ws);
        for (int f = 0; f < GEN_FAM_COUNT; f++) {
            size_t cnt = gen_model_family_count(f);
            for (size_t k = 0; k < cnt; k++)
                ws->acc[f][k] += ws->one[f][k];
        }
    }
    if (n > 0) {
        for (int f = 0; f < GEN_FAM_COUNT; f++) {
            size_t cnt = gen_model_family_count(f);
            if (grads_out[f])
                for (size_t k = 0; k < cnt; k++)
                    grads_out[f][k] = ws->acc[f][k] / (float)n;
        }
        total /= (float)n;
    }
    return total;
}

float gen_batch_grad(const gen_model *m, const gen_config *cfg,
                     const gen_example *batch, size_t n,
                     float *grads_out[GEN_FAM_COUNT]) {
    /* Owning convenience form: creates the workspace at its
     * declaration, delegates to gen_batch_grad_into, and frees
     * the workspace on its only exit path. It allocates per call
     * and is therefore not for use inside loops; a loop that
     * evaluates many examples uses gen_batch_grad_into with a
     * caller-owned workspace instead. */
    GEN_ASSERT(m != NULL);
    GEN_ASSERT(cfg != NULL);
    GEN_ASSERT(batch != NULL);
    GEN_ASSERT(grads_out != NULL);
    gen_bwd_ws *ws = gen_bwd_ws_create();
    float total = 0.0f;
    if (ws) {
        total = gen_batch_grad_into(m, cfg, batch, n, grads_out, ws);
        gen_bwd_ws_free(ws);
    } else if (n > 0) {
        /* The pre-Pass-4 failure shape, preserved: a failed
         * workspace creation left the zeroed accumulator to be
         * divided into grads_out and a zero total to return. */
        for (int f = 0; f < GEN_FAM_COUNT; f++)
            if (grads_out[f])
                memset(grads_out[f], 0,
                       gen_model_family_count(f) * sizeof(float));
    }
    return total;
}

/* ---------------- finite differences ---------------- */

static float batch_loss(gen_model *m, const gen_config *cfg,
                        const gen_example *batch, size_t n,
                        gen_trace *tr) {
    float total = 0.0f;
    GEN_ASSERT(m != NULL);
    GEN_ASSERT(cfg != NULL);
    GEN_ASSERT(batch != NULL);
    GEN_ASSERT(tr != NULL);
    for (size_t i = 0; i < n; i++)
        total += gen_trace_forward(m, cfg, &batch[i], tr);
    return n ? total / (float)n : 0.0f;
}

float gen_fd_param_into(gen_model *m, const gen_config *cfg,
                        const gen_example *batch, size_t n,
                        int family, size_t index, float eps,
                        gen_trace *tr) {
    GEN_ASSERT(m != NULL);
    GEN_ASSERT(cfg != NULL);
    GEN_ASSERT(batch != NULL);
    GEN_ASSERT(tr != NULL);
    GEN_ASSERT(family >= 0 && family < GEN_FAM_COUNT);
    GEN_ASSERT(index < gen_model_family_count(family));
    GEN_ASSERT(eps > 0.0f);
    float *p = gen_model_params(m, family);
    GEN_ASSERT(p != NULL);
    float orig = p[index];
    p[index] = orig + eps;
    float lp = batch_loss(m, cfg, batch, n, tr);
    p[index] = orig - eps;
    float lm = batch_loss(m, cfg, batch, n, tr);
    p[index] = orig; /* restored bit-exactly */
    GEN_ASSERT(p[index] == orig);
    return (lp - lm) / (2.0f * eps);
}

/* Owning convenience form, in the tree's idiom (gen_forward over
 * gen_forward_into, gen_batch_grad over gen_batch_grad_into):
 * creates the trace at its declaration, delegates to
 * gen_fd_param_into, and frees the trace on its only exit path.
 * Callers inside loops use gen_fd_param_into with a caller-owned
 * trace instead. */
float gen_fd_param(gen_model *m, const gen_config *cfg,
                   const gen_example *batch, size_t n,
                   int family, size_t index, float eps) {
    GEN_ASSERT(m != NULL);
    GEN_ASSERT(cfg != NULL);
    GEN_ASSERT(batch != NULL);
    GEN_ASSERT(family >= 0 && family < GEN_FAM_COUNT);
    GEN_ASSERT(index < gen_model_family_count(family));
    GEN_ASSERT(eps > 0.0f);
    gen_trace *tr = gen_trace_create();
    float result = gen_fd_param_into(m, cfg, batch, n, family,
                                     index, eps, tr);
    gen_trace_free(tr);
    return result;
}

/* ---------------- optimizer and policy ---------------- */

void gen_opt_init(gen_opt *o, const int trainable[GEN_FAM_COUNT],
                  const float lr[GEN_FAM_COUNT]) {
    GEN_ASSERT(o != NULL);
    GEN_ASSERT(trainable != NULL);
    GEN_ASSERT(lr != NULL);
    for (int f = 0; f < GEN_FAM_COUNT; f++) {
        o->lr[f] = lr[f];
        o->has_state[f] = trainable[f] ? 1 : 0;
    }
}

void gen_opt_candidate(const gen_model *start, const gen_opt *o,
                       float *const grads[GEN_FAM_COUNT],
                       gen_model *candidate) {
    GEN_ASSERT(start != NULL);
    GEN_ASSERT(o != NULL);
    GEN_ASSERT(grads != NULL);
    GEN_ASSERT(candidate != NULL);
    for (int f = 0; f < GEN_FAM_COUNT; f++) GEN_ASSERT(!o->has_state[f] || grads[f] != NULL);
    for (int f = 0; f < GEN_FAM_COUNT; f++) {
        const float *s = gen_model_params_const(start, f);
        float *c = gen_model_params(candidate, f);
        size_t cnt = gen_model_family_count(f);
        if (o->has_state[f]) {
            float lr = o->lr[f];
            for (size_t k = 0; k < cnt; k++)
                c[k] = s[k] - lr * grads[f][k];
        } else {
            memcpy(c, s, cnt * sizeof(float)); /* frozen: identity */
        }
    }
}

int gen_policy_derive(gen_policy *p, const gen_config *cfg) {
    GEN_ASSERT(p != NULL);
    GEN_ASSERT(cfg != NULL);
    for (int f = 0; f < GEN_FAM_COUNT; f++) p->trainable[f] = 1;
    switch (p->freeze_config) {
    case GEN_CFG_F1:
        p->trainable[GEN_FAM_THETA_MCORE] = 0;
        /* A-21: the adapter's place in F1 is configuration. */
        p->trainable[GEN_FAM_THETA_A] =
            cfg->adapter_trainable_in_f1 ? 1 : 0;
        break;
    case GEN_CFG_F2:
        break;
    case GEN_CFG_F3:
        p->trainable[GEN_FAM_THETA_L] = 0;
        p->trainable[GEN_FAM_THETA_R] = 0;
        break;
    case GEN_CFG_F4:
        /* communication disabled; trainable set is the policy's own
         * choice among the remaining families (all, by default). */
        break;
    default:
        return -1;
    }
    return 0;
}
