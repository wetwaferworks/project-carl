/* Step 5: Central finite-difference gradient verification for M8-P1 modified learner:
 * 1) --action-mask-9 alone
 * 2) --action-mask-9 --elig-mask-adv combined
 * 3) Exact-zero analytic & FD gradient check for unused output-head logits 9..127
 */
#include "genesis_doom.h"
#include "genesis/gen_genesis.h"
#include "gen_internal.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { const char *name; int fam; size_t lo, hi; } grp_t;

static float clamp_rng_fd(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }

static double loss_of_weighted(gen_model *m, const gen_config *cfg,
                               const gen_example *b, const float *w, int n) {
    double s = 0.0, wsum = 0.0;
    gen_forward_result r;
    for (int i = 0; i < n; i++) {
        double wi = w ? (double)w[i] : 1.0;
        if (wi == 0.0) continue;
        gen_forward(m, cfg, &b[i], &r, NULL, NULL, NULL);
        s += wi * (double)r.loss;
        wsum += wi;
    }
    return wsum > 1e-12 ? s / wsum : 0.0;
}

static void run_fd_suite(const char *label, gen_model *m, const gen_config *cfg,
                         const gen_example *ex, const float *w, int nbatch, int per_grp, double eps) {
    float *g[GEN_FAM_COUNT], *one[GEN_FAM_COUNT];
    for (int f = 0; f < GEN_FAM_COUNT; f++) {
        g[f] = calloc(gen_model_family_count(f), sizeof(float));
        one[f] = calloc(gen_model_family_count(f), sizeof(float));
    }
    double wsum = 0.0;
    for (int i = 0; i < nbatch; i++) {
        double wi = w ? (double)w[i] : 1.0;
        wsum += wi;
        if (wi == 0.0) continue;
        gen_batch_grad(m, cfg, &ex[i], 1, one);
        for (int f = 0; f < GEN_FAM_COUNT; f++) {
            size_t cnt = gen_model_family_count(f);
            for (size_t k = 0; k < cnt; k++) g[f][k] += (float)(wi * (double)one[f][k]);
        }
    }
    if (wsum > 1e-12) {
        for (int f = 0; f < GEN_FAM_COUNT; f++) {
            size_t cnt = gen_model_family_count(f);
            for (size_t k = 0; k < cnt; k++) g[f][k] /= (float)wsum;
        }
    }

    grp_t G[] = {
      {"L.E",0,0,GEN_V*GEN_DS},{"L.PE",0,GEN_V*GEN_DS,GEN_V*GEN_DS+GEN_TMAX*GEN_DS},
      {"L.blkW1",0,GEN_V*GEN_DS+GEN_TMAX*GEN_DS,GEN_V*GEN_DS+GEN_TMAX*GEN_DS+8*2112},
      {"R.E",1,0,GEN_V*GEN_DS},{"R.PE",1,GEN_V*GEN_DS,GEN_V*GEN_DS+GEN_TMAX*GEN_DS},
      {"R.blk",1,GEN_V*GEN_DS+GEN_TMAX*GEN_DS,GEN_V*GEN_DS+GEN_TMAX*GEN_DS+8*2112},
      {"C.AL/GL",2,0,16640},{"C.AR/GR",2,16640,33280},{"C.PW",2,33280,49664},
      {"C.all",2,0,397312},
      {"W.mu",3,0,1536},
      {"A.WA",4,0,GEN_DA*(GEN_NB*GEN_D)},{"A.bA",4,GEN_DA*(GEN_NB*GEN_D),131136},
      {"M.EM",5,0,6144},{"M.W1",5,6144,13312},{"M.b1",5,13312,13376},
      {"M.W2(0..8)",5,13376,13376 + 9*GEN_HM},{"M.b2(0..8)",5,21568,21568 + 9},
    };
    int ng = (int)(sizeof G / sizeof G[0]);
    printf("\n=== %s (eps=%g, wsum=%.4f) ===\n", label, eps, wsum);
    printf("%-16s %5s %12s %12s %10s %10s\n", "group", "n", "max_rel_err", "cos_sim", "sign_agree%", "max|ana|");
    double all_dot=0, all_na=0, all_nf=0; long all_sign_ok=0, all_sign_n=0;
    for (int q = 0; q < ng; q++) {
        grp_t *gr = &G[q];
        float *p = gen_model_params(m, gr->fam);
        double dot=0, na=0, nf=0, maxrel=0, maxana=0; int sok=0, sn=0, cnt=0;
        size_t span = gr->hi - gr->lo;
        for (int j = 0; j < per_grp; j++) {
            size_t k = gr->lo + (size_t)(((uint64_t)(j + 1) * 2654435761ULL) % span);
            if (j % 2 == 1) {
                double prev = 1e30;
                for (int r = 0; r <= j/2; r++) {
                    double best=-1; size_t bk=gr->lo;
                    for (size_t t = gr->lo; t < gr->hi; t++) { double a=fabs(g[gr->fam][t]); if (a < prev && a > best) { best=a; bk=t; } }
                    k = bk; prev = best;
                }
            }
            float orig = p[k];
            p[k] = (float)((double)orig + eps); double ep_p = (double)p[k] - orig; double lp = loss_of_weighted(m, cfg, ex, w, nbatch);
            p[k] = (float)((double)orig - eps); double ep_m = orig - (double)p[k]; double lm = loss_of_weighted(m, cfg, ex, w, nbatch);
            p[k] = orig;
            double fd = (lp - lm) / (ep_p + ep_m);
            double an = g[gr->fam][k];
            dot += an * fd; na += an * an; nf += fd * fd;
            double den = fabs(an) + fabs(fd);
            if (den > 1e-7) { double rel = fabs(an - fd) / den * 2.0; if (rel > maxrel) maxrel = rel; }
            if (fabs(an) > maxana) maxana = fabs(an);
            if (fabs(an) > 1e-6 && fabs(fd) > 1e-6) { sn++; if ((an > 0) == (fd > 0)) sok++; }
            cnt++;
        }
        double cos = (na > 0 && nf > 0) ? dot / sqrt(na * nf) : 0;
        printf("%-16s %5d %12.3e %12.6f %10.1f %10.3e\n", gr->name, cnt, maxrel, cos, sn ? 100.0*sok/sn : -1.0, maxana);
        all_dot += dot; all_na += na; all_nf += nf; all_sign_ok += sok; all_sign_n += sn;
    }
    printf("%-16s %5s %12s %12.6f %10.1f\n", "ALL", "", "", all_dot/sqrt(all_na*all_nf), all_sign_n ? 100.0*all_sign_ok/all_sign_n : -1.0);

    /* Exact-zero check on unused logits 9..127 (M.W2[9..127,:] and M.b2[9..127]) */
    double max_ana_w2 = 0.0, max_ana_b2 = 0.0;
    for (size_t k = 13376 + 9 * GEN_HM; k < 21568; k++) {
        double a = fabs((double)g[GEN_FAM_THETA_MCORE][k]);
        if (a > max_ana_w2) max_ana_w2 = a;
    }
    for (size_t k = 21568 + 9; k < 21696; k++) {
        double a = fabs((double)g[GEN_FAM_THETA_MCORE][k]);
        if (a > max_ana_b2) max_ana_b2 = a;
    }
    double max_fd_w2 = 0.0, max_fd_b2 = 0.0;
    float *pm = gen_model_params(m, GEN_FAM_THETA_MCORE);
    for (int j = 0; j < 24; j++) {
        size_t kw = 13376 + 9 * GEN_HM + (size_t)(((uint64_t)(j + 1) * 2654435761ULL) % (119 * GEN_HM));
        float orig = pm[kw];
        pm[kw] = (float)((double)orig + eps); double ep_p = (double)pm[kw] - orig; double lp = loss_of_weighted(m, cfg, ex, w, nbatch);
        pm[kw] = (float)((double)orig - eps); double ep_m = orig - (double)pm[kw]; double lm = loss_of_weighted(m, cfg, ex, w, nbatch);
        pm[kw] = orig;
        double fd = fabs((lp - lm) / (ep_p + ep_m));
        if (fd > max_fd_w2) max_fd_w2 = fd;
    }
    for (int j = 0; j < 16; j++) {
        size_t kb = 21568 + 9 + (size_t)((j * 7) % 119);
        float orig = pm[kb];
        pm[kb] = (float)((double)orig + eps); double ep_p = (double)pm[kb] - orig; double lp = loss_of_weighted(m, cfg, ex, w, nbatch);
        pm[kb] = (float)((double)orig - eps); double ep_m = orig - (double)pm[kb]; double lm = loss_of_weighted(m, cfg, ex, w, nbatch);
        pm[kb] = orig;
        double fd = fabs((lp - lm) / (ep_p + ep_m));
        if (fd > max_fd_b2) max_fd_b2 = fd;
    }
    printf("UNUSED LOGITS 9..127 CHECK: max|ana W2[9..127]|=%.3e (7616 params), max|ana b2[9..127]|=%.3e (119 params), max|FD W2|=%.3e (24 sampled), max|FD b2|=%.3e (16 sampled)\n",
           max_ana_w2, max_ana_b2, max_fd_w2, max_fd_b2);

    for (int f = 0; f < GEN_FAM_COUNT; f++) { free(g[f]); free(one[f]); }
}

int main(int argc, char **argv) {
    const char *ck = argv[1];
    gd_learner_t *L = gd_learner_create("/workspace/doom-ai-exp/project-marine-m8-p1/p1_runs/fd_save", 1, 1234);
    if (gd_learner_load_weights(L, ck) != 0) { fprintf(stderr, "load fail\n"); return 1; }
    gen_model *m = (gen_model *)gd_learner_model_handle(L);
    gen_config cfg; gen_config_init(&cfg);
    cfg.action_vocab_limit = GD_NACTIONS; /* --action-mask-9 */

    int nbatch = 16;
    static int32_t tok[64][32], tokR[64][32];
    gen_example ex[64];
    float w_elig[64];
    uint64_t rs = 99;
    int elig_cnt = 0;
    for (int i = 0; i < nbatch; i++) {
        for (int t = 0; t < 27; t++) { rs = rs * 6364136223846793005ULL + 1; tok[i][t] = (int32_t)((rs >> 33) % 128); }
        for (int t = 27; t < 32; t++) { rs = rs * 6364136223846793005ULL + 1; tok[i][t] = (int32_t)((rs >> 33) % 8); }
        for (int t = 0; t < 27; t++) tokR[i][t] = tok[i][26 - t];
        for (int t = 27; t < 32; t++) tokR[i][t] = tok[i][t];
        rs = rs * 6364136223846793005ULL + 1;
        ex[i].x = tok[i]; ex[i].T = 32; ex[i].xL = tok[i]; ex[i].xR = tokR[i]; ex[i].target = (int)((rs >> 33) % 9);

        /* Synthetic advantages: half <= 0 (some with goal_done=1 to verify strict 0 mask), half > 0 */
        float adv = (i % 2 == 0) ? (-0.2f * (float)(i + 1)) : (0.15f * (float)(i + 1));
        int goal_done = (i % 4 == 0 || i % 4 == 1) ? 1 : 0;
        if (adv <= 0.0f) w_elig[i] = 0.0f;
        else { w_elig[i] = clamp_rng_fd(1.0f + 0.65f * adv + (goal_done ? 0.50f : 0.0f), 0.0f, 3.00f); elig_cnt++; }
    }
    printf("Checkpoint: %s | nbatch=%d | elig_cnt=%d/%d (explicit adv<=0 -> 0.0f, even with goal_done=1)\n", ck, nbatch, elig_cnt, nbatch);

    run_fd_suite("MODE 1: --action-mask-9 alone", m, &cfg, ex, NULL, nbatch, 8, 1e-3);
    run_fd_suite("MODE 2: --action-mask-9 --elig-mask-adv combined", m, &cfg, ex, w_elig, nbatch, 8, 1e-3);
    gd_learner_free(L);
    return 0;
}
