/* Standalone audit: analytic vs central finite-difference gradients (read-only audit). */
#include "genesis_doom.h"
#include "genesis/gen_genesis.h"
#include "gen_internal.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *fam_name[GEN_FAM_COUNT] = {"thetaL","thetaR","thetaC","thetaW","thetaA","thetaMcore"};

typedef struct { const char *name; int fam; size_t lo, hi; } grp_t;

static double loss_of(gen_model *m, const gen_config *cfg, const gen_example *b, int n) {
    double s = 0; gen_forward_result r;
    for (int i = 0; i < n; i++) { gen_forward(m, cfg, &b[i], &r, NULL, NULL, NULL); s += r.loss; }
    return s / n;
}

int main(int argc, char **argv) {
    const char *ck = argv[1];
    int per_grp = argc > 2 ? atoi(argv[2]) : 8;
    int nbatch = argc > 3 ? atoi(argv[3]) : 16;
    gd_learner_t *L = gd_learner_create("/tmp/m8_learner_audit/fd/save", 1, 1234);
    if (gd_learner_load_weights(L, ck) != 0) { fprintf(stderr, "load fail\n"); return 1; }
    gen_model *m = (gen_model *)gd_learner_model_handle(L);
    gen_config cfg; gen_config_init(&cfg);

    /* synthetic but realistic examples: 27 frame tokens 0..127, 5 goal tokens small ids, actions 0..8 */
    static int32_t tok[64][32], tokR[64][32];
    gen_example ex[64];
    uint64_t rs = 99;
    for (int i = 0; i < nbatch; i++) {
        for (int t = 0; t < 27; t++) { rs = rs * 6364136223846793005ULL + 1; tok[i][t] = (int32_t)((rs >> 33) % 128); }
        for (int t = 27; t < 32; t++) { rs = rs * 6364136223846793005ULL + 1; tok[i][t] = (int32_t)((rs >> 33) % 8); }
        for (int t = 0; t < 27; t++) tokR[i][t] = tok[i][26 - t];
        for (int t = 27; t < 32; t++) tokR[i][t] = tok[i][t];
        rs = rs * 6364136223846793005ULL + 1;
        ex[i].x = tok[i]; ex[i].T = 32; ex[i].xL = tok[i]; ex[i].xR = tokR[i]; ex[i].target = (int)((rs >> 33) % 9);
    }

    float *g[GEN_FAM_COUNT];
    for (int f = 0; f < GEN_FAM_COUNT; f++) g[f] = calloc(gen_model_family_count(f), sizeof(float));
    gen_batch_grad(m, &cfg, ex, (size_t)nbatch, g);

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
      {"M.W2(head)",5,13376,21568},{"M.b2(head bias)",5,21568,21696},
    };
    int ng = (int)(sizeof G / sizeof G[0]);
    double epsv[3] = {1e-3, 1e-4, 1e-5};
    printf("checkpoint %s, batch %d, %d params per group\n", ck, nbatch, per_grp);
    for (int e = 0; e < 3; e++) {
        double eps = epsv[e];
        printf("\n== eps=%g ==\n%-16s %5s %12s %12s %10s %10s\n", eps, "group", "n", "max_rel_err", "cos_sim", "sign_agree%", "max|ana|");
        double all_dot=0, all_na=0, all_nf=0; long all_sign_ok=0, all_sign_n=0;
        for (int q = 0; q < ng; q++) {
            grp_t *gr = &G[q];
            float *p = gen_model_params(m, gr->fam);
            double dot=0, na=0, nf=0, maxrel=0, maxana=0; int sok=0, sn=0, cnt=0;
            /* pick parameters with the largest |analytic grad| in the group plus strided ones */
            size_t span = gr->hi - gr->lo;
            for (int j = 0; j < per_grp; j++) {
                size_t k;
                k = gr->lo + (size_t)(((uint64_t)(j + 1) * 2654435761ULL) % span);
                if (j % 2 == 1) {
                    /* j-th largest */
                    double prev = 1e30;
                    for (int r = 0; r <= j/2; r++) {
                        double best=-1; size_t bk=gr->lo;
                        for (size_t t = gr->lo; t < gr->hi; t++) { double a=fabs(g[gr->fam][t]); if (a < prev && a > best) { best=a; bk=t; } }
                        k = bk; prev = best;
                    }
                }
                float orig = p[k];
                p[k] = (float)((double)orig + eps); double ep_p = (double)p[k] - orig; double lp = loss_of(m, &cfg, ex, nbatch);
                p[k] = (float)((double)orig - eps); double ep_m = orig - (double)p[k]; double lm = loss_of(m, &cfg, ex, nbatch);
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
    }
    return 0;
}
