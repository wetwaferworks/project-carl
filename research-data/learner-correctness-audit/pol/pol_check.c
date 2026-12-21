/* Standalone audit: policy divergence between parent and candidate checkpoints on gate-seed greedy eval observations.
 * Replicates main.c gd_eval_competency_seeds token pipeline (main.c:265-366, 231-262). */
#include "genesis_doom.h"
#include "genesis/gen_genesis.h"
#include "gen_internal.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void build_tok(const sensory_m6_t *m6, const goal_state_t *g, uint32_t wmode, uint32_t *rgb, int32_t obs32[32], int32_t tok[32]) {
    sensory_m6_render_obs_frame(m6, gd_doom_pixels(), gd_doom_palette(), rgb);
    sensory_m6_tokens_from_rgb32(rgb, obs32);
    sensory_m6_tokens_from_rgb27(rgb, tok);
    goal_encode_tokens(g, wmode, &tok[27]);
}

static int greedy(gd_learner_t *L, const gen_model *m, const int32_t *tok) {
    return gd_learner_act_model(L, m, tok);
}

/* logits of a model for tokens */
static void logits_of(const gen_model *m, const int32_t *tok, float *lg) {
    gen_example ex; int32_t tR[32];
    for (int i = 0; i < 27; i++) tR[i] = tok[26 - i];
    for (int i = 27; i < 32; i++) tR[i] = tok[i];
    ex.x = tok; ex.T = 32; ex.xL = tok; ex.xR = tR; ex.target = 0;
    gen_config cfg; gen_config_init(&cfg);
    gen_forward_result r; gen_forward(m, &cfg, &ex, &r, NULL, NULL, NULL);
    memcpy(lg, r.logits, sizeof r.logits);
}

static double g_comp_p, g_comp_c;

/* run greedy eval episode for model m, optionally recording observations along ITS OWN trajectory */
static float eval_episode(gd_learner_t *L, const gen_model *m, uint32_t seed, const m6_config_t *mc, wander_arm_t warm, float cw,
                          int32_t (*rec)[32], int *nrec, int maxrec) {
    wander_ctx_t ew; goal_state_t eg; sensory_m6_t em6;
    static uint32_t rgb[320*200]; int32_t obs32[32], tok[32];
    gd_doom_state_t d; int act = GD_WAIT, since = 0; int prev_hp=100, prev_ammo=50, prev_kills=0;
    wander_init(&ew, warm, cw); goal_init(&eg); sensory_m6_init(&em6, mc);
    gd_doom_reset(seed); gd_grader_reset();
    for (int t = 0; t < 1050; t++) {
        if (since == 0) {
            build_tok(&em6, &eg, ew.st.mode, rgb, obs32, tok);
            if (rec && *nrec < maxrec) { memcpy(rec[*nrec], tok, sizeof tok); (*nrec)++; }
            act = greedy(L, m, tok);
        }
        gd_doom_tic(gd_action_pad(act));
        gd_grader_tic(act);
        sensory_m6_set_controls(&em6, act==GD_FORWARD||act==GD_BACK||act==GD_STRAFE_L||act==GD_STRAFE_R, act==GD_TURN_L||act==GD_TURN_R, act==GD_USE);
        { uint32_t pf=0; const int16_t *pcm = gd_doom_audio(&pf);
          sensory_m6_tic(&em6, gd_doom_pixels(), gd_doom_palette(), pcm, pf, act==GD_FIRE, act==GD_TURN_L||act==GD_TURN_R,
             act==GD_FORWARD||act==GD_BACK||act==GD_STRAFE_L||act==GD_STRAFE_R, act==GD_STRAFE_L||act==GD_STRAFE_R, t); }
        since++; gd_doom_state(&d);
        if (since >= 4 || d.dead || d.gamestate != 0) {
            float rr = gd_grader_reward_m1();
            float fdiff = 0.0f; int x=0,y=0; gd_doom_player_xy(&x,&y);
            const gd_ep_stats_t *cur_e = gd_grader_stats();
            int is_turn = (act==GD_TURN_L||act==GD_TURN_R);
            int is_move = (act==GD_FORWARD||act==GD_BACK||act==GD_STRAFE_L||act==GD_STRAFE_R);
            int is_fire = (act==GD_FIRE);
            int threat = (em6.damage_signal > 0.05f || em6.post_attack_tics > 0);
            sensory_m6_render_obs_frame(&em6, gd_doom_pixels(), gd_doom_palette(), rgb);
            sensory_m6_tokens_from_rgb32(rgb, obs32);
            wander_step(&ew, obs32, act, is_turn, is_move, is_fire, (double)x/65536.0, (double)y/65536.0, cur_e->unique_areas, goal_wander_suppression(&eg), threat, &fdiff);
            goal_obs_t go; memset(&go,0,sizeof go);
            go.health = em6.hud.health >= 0 ? em6.hud.health : prev_hp;
            go.prev_health = prev_hp;
            go.ammo = em6.hud.ammo >= 0 ? em6.hud.ammo : prev_ammo;
            go.prev_ammo = prev_ammo;
            go.damagecount = threat ? 10 : 0; go.kills_delta = 0;
            go.action = act; go.action_is_move = is_move; go.action_is_use = (act==GD_USE);
            go.wander_mode = ew.st.mode; go.stagnation_ticks = ew.st.stagnation_ticks;
            go.novelty = ew.st.novelty; go.frame_diff = fdiff; go.step_reward = rr;
            goal_update(&eg, &go);
            prev_hp = d.health; prev_ammo = d.ammo; prev_kills = d.kills;
            since = 0;
        }
        if ((d.dead && t > 10) || d.gamestate == 1) break;
    }
    gd_doom_state(&d);
    return gd_compute_competency(gd_grader_stats(), d.dead);
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: pol parent cand [cand2 ...]\n"); return 1; }
    gd_doom_open("/workspace/doom-ai-exp/wads/DOOM.WAD", 1);
    gd_learner_t *L = gd_learner_create("/tmp/m8_learner_audit/pol/save", 1, 1234);
    m6_config_t mc; m6_config_init_default(&mc);
    mc.flags |= M6_FLAGS_SENSORY_ALL;
    gd_learner_set_m6_config(L, &mc);
    gen_model *P = gen_model_create();
    if (gd_learner_load_weights(L, argv[1])) { fprintf(stderr,"load parent fail\n"); return 1; }
    /* copy parent */
    { gen_opt id; float z[GEN_FAM_COUNT]; int n0[GEN_FAM_COUNT]; float *gg[GEN_FAM_COUNT];
      for (int f=0;f<GEN_FAM_COUNT;f++){z[f]=0;n0[f]=0;gg[f]=calloc(gen_model_family_count(f),4);}
      gen_opt_init(&id,n0,z); gen_opt_candidate((gen_model*)gd_learner_model_handle(L), &id, gg, P); }

    /* norms of parent */
    double tot=0; double famn[GEN_FAM_COUNT];
    for (int f=0;f<GEN_FAM_COUNT;f++){ double s=0; const float *p=gen_model_params_const(P,f); size_t c=gen_model_family_count(f);
        for(size_t k=0;k<c;k++) s+=(double)p[k]*p[k]; famn[f]=sqrt(s); tot+=s; }
    printf("parent ||W||2 = %.4f ; per family:", sqrt(tot));
    const char *fn[6]={"L","R","C","W","A","Mcore"};
    for (int f=0;f<GEN_FAM_COUNT;f++) printf(" %s=%.3f", fn[f], famn[f]);
    printf("\n");

    enum { MAXO = 4000 };
    static int32_t obs[MAXO][32];
    for (int ci = 2; ci < argc; ci++) {
        gen_model *C = gen_model_create();
        if (gd_learner_load_weights(L, argv[ci])) { fprintf(stderr,"load cand fail %s\n", argv[ci]); return 1; }
        { gen_opt id; float z[GEN_FAM_COUNT]; int n0[GEN_FAM_COUNT]; float *gg[GEN_FAM_COUNT];
          for (int f=0;f<GEN_FAM_COUNT;f++){z[f]=0;n0[f]=0;gg[f]=calloc(gen_model_family_count(f),4);}
          gen_opt_init(&id,n0,z); gen_opt_candidate((gen_model*)gd_learner_model_handle(L), &id, gg, C); }
        double dl2=0; double fd2[GEN_FAM_COUNT];
        for (int f=0;f<GEN_FAM_COUNT;f++){ double s=0; const float *a=gen_model_params_const(P,f), *b=gen_model_params_const(C,f); size_t c=gen_model_family_count(f);
            for(size_t k=0;k<c;k++){double dd=(double)b[k]-a[k]; s+=dd*dd;} fd2[f]=sqrt(s); dl2+=s; }
        int identical = memcmp ? 1 : 1;
        int bitexact = 1;
        for (int f=0;f<GEN_FAM_COUNT;f++) if (memcmp(gen_model_params_const(P,f), gen_model_params_const(C,f), gen_model_family_count(f)*4)) bitexact=0;
        (void)identical;

        /* observations: parent greedy trajectories on gate seeds 9001..9004 + candidate trajectories */
        int nobs = 0; double pc_p = 0, pc_c = 0;
        for (uint32_t s = 9001; s <= 9004; s++) pc_p += eval_episode(L, P, s, &mc, WANDER_ARM_W4, 0.15f, obs, &nobs, MAXO);
        int nobs_p = nobs;
        for (uint32_t s = 9001; s <= 9004; s++) pc_c += eval_episode(L, C, s, &mc, WANDER_ARM_W4, 0.15f, obs, &nobs, MAXO);
        pc_p /= 4; pc_c /= 4;

        int agree9 = 0, agree128 = 0; double kl_sum = 0, kl9_sum = 0, maxshift9 = 0, maxshift_all = 0;
        double ent_p = 0, gap_sum = 0; int flips_margin_small = 0;
        double mass_unused_p = 0, mass_unused_c = 0;
        for (int i = 0; i < nobs; i++) {
            float lp[128], lc[128];
            logits_of(P, obs[i], lp); logits_of(C, obs[i], lc);
            int bp=0, bc=0; for (int a=1;a<9;a++){ if (lp[a]>lp[bp]) bp=a; if (lc[a]>lc[bc]) bc=a; }
            int bpa=0, bca=0; for (int a=1;a<128;a++){ if (lp[a]>lp[bpa]) bpa=a; if (lc[a]>lc[bca]) bca=a; }
            if (bp==bc) agree9++; if (bpa==bca) agree128++;
            /* softmax over 9 actions (policy as used by argmax over actions) and over 128 (training loss) */
            double mp=-1e30, mc2=-1e30; for(int a=0;a<9;a++){ if(lp[a]>mp) mp=lp[a]; if(lc[a]>mc2) mc2=lc[a]; }
            double sp=0, sc=0, pp[9], pc[9];
            for(int a=0;a<9;a++){ pp[a]=exp(lp[a]-mp); sp+=pp[a]; pc[a]=exp(lc[a]-mc2); sc+=pc[a]; }
            double kl=0; for(int a=0;a<9;a++){ pp[a]/=sp; pc[a]/=sc; }
            for(int a=0;a<9;a++){ if(pp[a]>1e-12) kl += pp[a]*log(pp[a]/(pc[a]+1e-300)); }
            kl9_sum += kl;
            double MP=-1e30, MC=-1e30; for(int a=0;a<128;a++){ if(lp[a]>MP) MP=lp[a]; if(lc[a]>MC) MC=lc[a]; }
            double SP=0, SC=0; for(int a=0;a<128;a++){ SP+=exp(lp[a]-MP); SC+=exp(lc[a]-MC);} 
            double klf=0; for(int a=0;a<128;a++){ double p=exp(lp[a]-MP)/SP, q=exp(lc[a]-MC)/SC; if(p>1e-15) klf += p*log(p/(q+1e-300)); }
            kl_sum += klf;
            double mu_p=0, mu_c=0; for(int a=9;a<128;a++){ mu_p += exp(lp[a]-MP)/SP; mu_c += exp(lc[a]-MC)/SC; }
            mass_unused_p += mu_p; mass_unused_c += mu_c;
            /* centered logit shift on the 9 actions */
            double dmean=0; for(int a=0;a<9;a++) dmean += lc[a]-lp[a]; dmean/=9;
            for(int a=0;a<9;a++){ double s=fabs((lc[a]-lp[a])-dmean); if(s>maxshift9) maxshift9=s; }
            for(int a=0;a<128;a++){ double s=fabs(lc[a]-lp[a]); if(s>maxshift_all) maxshift_all=s; }
            /* margin between best and second best action (parent) */
            double best=-1e30, second=-1e30; for(int a=0;a<9;a++){ if(lp[a]>best){second=best;best=lp[a];} else if(lp[a]>second) second=lp[a]; }
            gap_sum += best-second;
        }
        printf("\nCAND %s\n", argv[ci]);
        printf("  weight_delta_l2=%.6f (%.4f%% of ||W||) bitexact_equal_parent=%d ; per-family delta:", sqrt(dl2), 100*sqrt(dl2)/sqrt(tot), bitexact);
        for (int f=0;f<GEN_FAM_COUNT;f++) printf(" %s=%.6f", fn[f], fd2[f]);
        printf("\n  obs=%d (parent traj %d + cand traj %d)\n", nobs, nobs_p, nobs-nobs_p);
        printf("  greedy agreement (argmax over 9 actions) = %.2f%% ; argmax over all 128 logits = %.2f%%\n", 100.0*agree9/nobs, 100.0*agree128/nobs);
        printf("  mean KL9(parent||cand) = %.3e ; mean KL128 = %.3e ; max centered logit shift (9 actions) = %.4f ; max abs logit shift (128) = %.4f\n", kl9_sum/nobs, kl_sum/nobs, maxshift9, maxshift_all);
        printf("  mean parent top1-top2 margin (9 actions) = %.4f ; mean prob mass on unused classes 9..127: parent %.4f cand %.4f\n", gap_sum/nobs, mass_unused_p/nobs, mass_unused_c/nobs);
        printf("  gate-seed greedy competency (approx replay, seeds 9001-9004): parent %.3f cand %.3f delta %+.3f\n", pc_p, pc_c, pc_c-pc_p);
        gen_model_free(C);
    }
    return 0;
}
