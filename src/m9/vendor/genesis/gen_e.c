/* Genesis miniature: Variant E, the conventional control
 * (SHAPE-INVENTORY.md S10). A single-stream residual-MLP network,
 * width 184, 8 blocks of the same block form as the hemispheres,
 * token + position embeddings, output head. 597,760 parameters
 * (+0.34% vs the miniature's 595,712, inside the +/-5% band).
 * It has no hemispheres, workspace, or bridges. */
#include "genesis/gen_genesis.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define GE_D 184
#define GE_BLOCKS 8

struct gen_model_e {
    float *E;    /* [V][GE_D] */
    float *PE;   /* [TMAX][GE_D] */
    float *W1;   /* [GE_BLOCKS][GE_D][GE_D] */
    float *b1;
    float *W2;
    float *b2;
    float *head; /* [V][GE_D] */
    float *hb;   /* [V] head bias */
};

size_t gen_e_count(void) {
    GEN_ASSERT((size_t)GEN_V * GE_D + (size_t)GEN_TMAX * GE_D
           + (size_t)GE_BLOCKS * (2 * GE_D * GE_D + 2 * GE_D)
           + (size_t)GEN_V * GE_D + GEN_V == GEN_COUNT_VARIANT_E);
    return (size_t)GEN_V * GE_D + (size_t)GEN_TMAX * GE_D
           + (size_t)GE_BLOCKS * (2 * GE_D * GE_D + 2 * GE_D)
           + (size_t)GEN_V * GE_D + GEN_V;
}

gen_model_e *gen_e_create(void) {
    gen_model_e *m = gen_e_count() == GEN_COUNT_VARIANT_E
                         ? (gen_model_e *)calloc(1, sizeof(*m))
                         : NULL;
    size_t nb = (size_t)GE_BLOCKS * GE_D * GE_D;
    size_t nv = (size_t)GE_BLOCKS * GE_D;
    float *E = m ? (float *)calloc((size_t)GEN_V * GE_D,
                                   sizeof(float)) : NULL;
    float *PE = m ? (float *)calloc((size_t)GEN_TMAX * GE_D,
                                    sizeof(float)) : NULL;
    float *W1 = m ? (float *)calloc(nb, sizeof(float)) : NULL;
    float *W2 = m ? (float *)calloc(nb, sizeof(float)) : NULL;
    float *b1 = m ? (float *)calloc(nv, sizeof(float)) : NULL;
    float *b2 = m ? (float *)calloc(nv, sizeof(float)) : NULL;
    float *head = m ? (float *)calloc((size_t)GEN_V * GE_D,
                                      sizeof(float)) : NULL;
    float *hb = m ? (float *)calloc(GEN_V, sizeof(float)) : NULL;
    if (!m) return NULL;
    if (!E || !PE || !W1 || !W2 || !b1 || !b2 || !head || !hb) {
        free(E); free(PE); free(W1); free(W2);
        free(b1); free(b2); free(head); free(hb);
        free(m);
        return NULL;
    }
    m->E = E; m->PE = PE; m->W1 = W1; m->W2 = W2;
    m->b1 = b1; m->b2 = b2; m->head = head; m->hb = hb;
    GEN_ASSERT(m->E && m->PE && m->W1 && m->W2 && m->b1 && m->b2 && m->head && m->hb);
    return m;
}

void gen_e_free(gen_model_e *m) {
    if (!m) return;
    free(m->E); free(m->PE); free(m->W1); free(m->W2);
    free(m->b1); free(m->b2); free(m->head); free(m->hb);
    free(m);
}

static float xb(int fan_in, int fan_out) {
    GEN_ASSERT(fan_in > 0 && fan_out > 0);
    return sqrtf(6.0f / (float)(fan_in + fan_out));
}

void gen_e_init(gen_model_e *m, gen_rng *rng) {
    GEN_ASSERT(m != NULL && rng != NULL);
    GEN_ASSERT(m->E != NULL && m->PE != NULL && m->W1 != NULL && m->W2 != NULL && m->head != NULL);
    float b;
    b = xb(GEN_V, GE_D);
    for (size_t i = 0; i < (size_t)GEN_V * GE_D; i++)
        m->E[i] = gen_rng_xavier(rng, b);
    b = xb(GEN_TMAX, GE_D);
    for (size_t i = 0; i < (size_t)GEN_TMAX * GE_D; i++)
        m->PE[i] = gen_rng_xavier(rng, b);
    b = xb(GE_D, GE_D);
    for (size_t i = 0; i < (size_t)GE_BLOCKS * GE_D * GE_D; i++) {
        m->W1[i] = gen_rng_xavier(rng, b);
        m->W2[i] = gen_rng_xavier(rng, b);
    }
    b = xb(GE_D, GEN_V);
    for (size_t i = 0; i < (size_t)GEN_V * GE_D; i++)
        m->head[i] = gen_rng_xavier(rng, b);
}

/* Forward through the stream; when grads are wanted, the caller
 * passes trace buffers. This reference implementation recomputes
 * activations inside the training step instead (small and exact). */
static void e_forward(const gen_model_e *m, const int32_t *seq, int T,
                      float *logits, float *pooled) {
    GEN_ASSERT(m != NULL && seq != NULL && logits != NULL && pooled != NULL);
    GEN_ASSERT(T >= 1 && T <= GEN_TMAX);
    float h[GEN_TMAX * GE_D];
    float act[GEN_TMAX * GE_D];
    float out[GEN_TMAX * GE_D];
    for (int s = 0; s < T; s++) {
        GEN_ASSERT(seq[s] >= 0 && seq[s] < GEN_V);
        for (int i = 0; i < GE_D; i++)
            h[s * GE_D + i] = m->E[seq[s] * GE_D + i]
                              + m->PE[s * GE_D + i];
    }
    for (int b = 0; b < GE_BLOCKS; b++) {
        const float *W1 = m->W1 + (size_t)b * GE_D * GE_D;
        const float *b1 = m->b1 + (size_t)b * GE_D;
        const float *W2 = m->W2 + (size_t)b * GE_D * GE_D;
        const float *b2 = m->b2 + (size_t)b * GE_D;
        for (int s = 0; s < T; s++)
            for (int j = 0; j < GE_D; j++) {
                float acc = b1[j];
                for (int i = 0; i < GE_D; i++)
                    acc += W1[j * GE_D + i] * h[s * GE_D + i];
                act[s * GE_D + j] = tanhf(acc);
            }
        for (int s = 0; s < T; s++)
            for (int j = 0; j < GE_D; j++) {
                float acc = h[s * GE_D + j] + b2[j];
                for (int k = 0; k < GE_D; k++)
                    acc += W2[j * GE_D + k] * act[s * GE_D + k];
                out[s * GE_D + j] = acc;
            }
        memcpy(h, out, (size_t)T * GE_D * sizeof(float));
    }
    for (int i = 0; i < GE_D; i++) {
        float acc = 0.0f;
        for (int s = 0; s < T; s++) acc += h[s * GE_D + i];
        pooled[i] = acc / (float)T;
    }
    for (int v = 0; v < GEN_V; v++) {
        float acc = m->hb[v];
        for (int i = 0; i < GE_D; i++)
            acc += m->head[v * GE_D + i] * pooled[i];
        logits[v] = acc;
    }
}

static float ce(const float *logits, int target) {
    GEN_ASSERT(logits != NULL && target >= 0 && target < GEN_V);
    float mx = logits[0];
    for (int v = 1; v < GEN_V; v++)
        if (logits[v] > mx) mx = logits[v];
    float sum = 0.0f;
    for (int v = 0; v < GEN_V; v++) sum += expf(logits[v] - mx);
    GEN_ASSERT(sum > 0.f);
    return (mx + logf(sum)) - logits[target];
}

float gen_e_loss(const gen_model_e *m, const int32_t *seq, int T,
                 int target) {
    GEN_ASSERT(m != NULL && seq != NULL);
    GEN_ASSERT(T >= 1 && T <= GEN_TMAX && target >= 0 && target < GEN_V);
    float logits[GEN_V];
    float pooled[GE_D];
    e_forward(m, seq, T, logits, pooled);
    return ce(logits, target);
}

int gen_e_predict(const gen_model_e *m, const int32_t *seq, int T) {
    GEN_ASSERT(m != NULL && seq != NULL);
    GEN_ASSERT(T >= 1 && T <= GEN_TMAX);
    float logits[GEN_V];
    float pooled[GE_D];
    e_forward(m, seq, T, logits, pooled);
    int am = 0;
    for (int v = 1; v < GEN_V; v++)
        if (logits[v] > logits[am]) am = v;
    GEN_ASSERT(am >= 0 && am < GEN_V);
    return am;
}

/* Training step stages (Pass R4-d): gen_e_train_step decomposed by
 * its separable stages (forward with activations kept, softmax,
 * head update, per-block backward). Every stage runs in the
 * original order with the original accumulation order; no floating
 * point operation is reordered. */
static void e_train_forward(gen_model_e *m, const int32_t *seq, int T,
                            float h[GE_BLOCKS + 1][GEN_TMAX * GE_D],
                            float act[GE_BLOCKS][GEN_TMAX * GE_D],
                            float *pooled, float *logits) {
    GEN_ASSERT(m != NULL && seq != NULL && h != NULL && act != NULL && pooled != NULL && logits != NULL);
    GEN_ASSERT(T >= 1 && T <= GEN_TMAX);
    for (int s = 0; s < T; s++) {
        GEN_ASSERT(seq[s] >= 0 && seq[s] < GEN_V);
        for (int i = 0; i < GE_D; i++)
            h[0][s * GE_D + i] = m->E[seq[s] * GE_D + i]
                                 + m->PE[s * GE_D + i];
    }
    for (int b = 0; b < GE_BLOCKS; b++) {
        const float *W1 = m->W1 + (size_t)b * GE_D * GE_D;
        const float *b1 = m->b1 + (size_t)b * GE_D;
        const float *W2 = m->W2 + (size_t)b * GE_D * GE_D;
        const float *b2 = m->b2 + (size_t)b * GE_D;
        for (int s = 0; s < T; s++)
            for (int j = 0; j < GE_D; j++) {
                float acc = b1[j];
                for (int i = 0; i < GE_D; i++)
                    acc += W1[j * GE_D + i] * h[b][s * GE_D + i];
                act[b][s * GE_D + j] = tanhf(acc);
            }
        for (int s = 0; s < T; s++)
            for (int j = 0; j < GE_D; j++) {
                float acc = h[b][s * GE_D + j] + b2[j];
                for (int k = 0; k < GE_D; k++)
                    acc += W2[j * GE_D + k] * act[b][s * GE_D + k];
                h[b + 1][s * GE_D + j] = acc;
            }
    }
    for (int i = 0; i < GE_D; i++) {
        float acc = 0.0f;
        for (int s = 0; s < T; s++) acc += h[GE_BLOCKS][s * GE_D + i];
        pooled[i] = acc / (float)T;
    }
    for (int v = 0; v < GEN_V; v++) {
        float acc = m->hb[v];
        for (int i = 0; i < GE_D; i++)
            acc += m->head[v * GE_D + i] * pooled[i];
        logits[v] = acc;
    }
}

static void e_train_softmax(const float *logits, int target,
                            float *dlog) {
    GEN_ASSERT(logits != NULL && dlog != NULL);
    GEN_ASSERT(target >= 0 && target < GEN_V);
    float mx = logits[0];
    for (int v = 1; v < GEN_V; v++)
        if (logits[v] > mx) mx = logits[v];
    float sum = 0.0f;
    for (int v = 0; v < GEN_V; v++) {
        dlog[v] = expf(logits[v] - mx);
        sum += dlog[v];
    }
    GEN_ASSERT(sum > 0.f);
    for (int v = 0; v < GEN_V; v++) dlog[v] /= sum;
    dlog[target] -= 1.0f;
    GEN_ASSERT(dlog[target] <= 0.f);
}

static void e_train_head(gen_model_e *m, const float *pooled,
                         const float *dlog, float lr, float *dpooled) {
    GEN_ASSERT(m != NULL && pooled != NULL && dlog != NULL && dpooled != NULL);
    for (int i = 0; i < GE_D; i++) dpooled[i] = 0.0f;
    for (int v = 0; v < GEN_V; v++) {
        m->hb[v] -= lr * dlog[v];
        for (int i = 0; i < GE_D; i++) {
            dpooled[i] += dlog[v] * m->head[v * GE_D + i];
            m->head[v * GE_D + i] -= lr * dlog[v] * pooled[i];
        }
    }
}

static void e_train_block_dact(gen_model_e *m, int b, const float *dh,
                               int T, float *dact) {
    GEN_ASSERT(m != NULL && dh != NULL && dact != NULL);
    GEN_ASSERT(b >= 0 && b < GE_BLOCKS);
    float *W2 = m->W2 + (size_t)b * GE_D * GE_D;
    for (int s = 0; s < T; s++)
        for (int k = 0; k < GE_D; k++) {
            float acc = 0.0f;
            for (int j = 0; j < GE_D; j++)
                acc += dh[s * GE_D + j] * W2[j * GE_D + k];
            dact[s * GE_D + k] = acc;
        }
}

static void e_train_block_w2(gen_model_e *m, int b, const float *dh,
                             const float *actb, int T, float lr) {
    GEN_ASSERT(m != NULL && dh != NULL && actb != NULL);
    GEN_ASSERT(b >= 0 && b < GE_BLOCKS);
    float *b2 = m->b2 + (size_t)b * GE_D;
    float *W2 = m->W2 + (size_t)b * GE_D * GE_D;
    for (int j = 0; j < GE_D; j++) {
        float sb = 0.0f;
        for (int s = 0; s < T; s++) sb += dh[s * GE_D + j];
        b2[j] -= lr * sb;
        for (int k = 0; k < GE_D; k++) {
            float acc = 0.0f;
            for (int s = 0; s < T; s++)
                acc += dh[s * GE_D + j] * actb[s * GE_D + k];
            W2[j * GE_D + k] -= lr * acc;
        }
    }
}

/* The block input gradient stage: dpre and dhin are this stage's own
 * scratch, and dh is overwritten from dhin at its end, exactly where
 * the monolith copied it. */
static void e_train_block_input(gen_model_e *m, int b, float *dh,
                                const float *dact, const float *actb,
                                const float *hb_in, int T, float lr) {
    GEN_ASSERT(m != NULL && dh != NULL && dact != NULL && actb != NULL && hb_in != NULL);
    GEN_ASSERT(b >= 0 && b < GE_BLOCKS);
    GEN_ASSERT(T >= 1 && T <= GEN_TMAX);
    float *W1 = m->W1 + (size_t)b * GE_D * GE_D;
    float *b1 = m->b1 + (size_t)b * GE_D;
    float dpre[GEN_TMAX * GE_D];
    for (int s = 0; s < T; s++)
        for (int k = 0; k < GE_D; k++)
            dpre[s * GE_D + k] = dact[s * GE_D + k]
                * (1.0f - actb[s * GE_D + k]
                   * actb[s * GE_D + k]);
    float dhin[GEN_TMAX * GE_D];
    for (int s = 0; s < T; s++)
        for (int i = 0; i < GE_D; i++) {
            float acc = dh[s * GE_D + i];
            for (int k = 0; k < GE_D; k++)
                acc += dpre[s * GE_D + k] * W1[k * GE_D + i];
            dhin[s * GE_D + i] = acc;
        }
    for (int k = 0; k < GE_D; k++) {
        float sb = 0.0f;
        for (int s = 0; s < T; s++) sb += dpre[s * GE_D + k];
        b1[k] -= lr * sb;
        for (int i = 0; i < GE_D; i++) {
            float acc = 0.0f;
            for (int s = 0; s < T; s++)
                acc += dpre[s * GE_D + k] * hb_in[s * GE_D + i];
            W1[k * GE_D + i] -= lr * acc;
        }
    }
    memcpy(dh, dhin, (size_t)T * GE_D * sizeof(float));
}

static void e_train_embed_update(gen_model_e *m, const int32_t *seq,
                                 int T, const float *dh, float lr) {
    GEN_ASSERT(m != NULL && seq != NULL && dh != NULL);
    GEN_ASSERT(T >= 1 && T <= GEN_TMAX);
    for (int s = 0; s < T; s++) {
        GEN_ASSERT(seq[s] >= 0 && seq[s] < GEN_V);
        for (int i = 0; i < GE_D; i++) {
            m->E[seq[s] * GE_D + i] -= lr * dh[s * GE_D + i];
            m->PE[s * GE_D + i] -= lr * dh[s * GE_D + i];
        }
    }
}

void gen_e_train_step(gen_model_e *m, const int32_t *seq, int T,
                      int target, float lr) {
    /* Forward with activations kept, then an exact SGD step. */
    float h[GE_BLOCKS + 1][GEN_TMAX * GE_D];
    float act[GE_BLOCKS][GEN_TMAX * GE_D];
    float logits[GEN_V];
    float pooled[GE_D];
    float dlog[GEN_V];
    float dpooled[GE_D];
    float dh[GEN_TMAX * GE_D];
    float dact[GEN_TMAX * GE_D];
    GEN_ASSERT(m != NULL && seq != NULL);
    GEN_ASSERT(T >= 1 && T <= GEN_TMAX && target >= 0 && target < GEN_V);
    e_train_forward(m, seq, T, h, act, pooled, logits);
    e_train_softmax(logits, target, dlog);
    e_train_head(m, pooled, dlog, lr, dpooled);
    for (int s = 0; s < T; s++)
        for (int i = 0; i < GE_D; i++)
            dh[s * GE_D + i] = dpooled[i] / (float)T;
    for (int b = GE_BLOCKS - 1; b >= 0; b--) {
        e_train_block_dact(m, b, dh, T, dact);
        e_train_block_w2(m, b, dh, act[b], T, lr);
        e_train_block_input(m, b, dh, dact, act[b], h[b], T, lr);
    }
    e_train_embed_update(m, seq, T, dh, lr);
}

