/* m5_regression_test.c - Project Marine M5.5 full automated regression suite.
 * Verifies M5.0 through M5.4 invariants and prints exact PASS/FAIL metrics. */
#include "genesis_doom.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void build_tok(const uint8_t *pix, const uint32_t *pal,
                      const goal_state_t *g, uint32_t wmode,
                      int32_t obs32[GD_TOKENS], int32_t mtok[GD_TOKENS])
{
    gd_tokens_from_frame(pix, pal, obs32);
    gd_tokens_from_frame27(pix, pal, mtok);
    goal_encode_tokens(g, wmode, &mtok[27]);
}

static float eval_single_seed(gd_learner_t *L, const void *mh, uint32_t seed,
                              int stochastic, float eval_eps, uint64_t *out_init_digest,
                              uint64_t *out_end_vhash)
{
    const int eval_tics = 350;
    const int tpa = 4;
    uint64_t eval_rng = ((uint64_t)seed * 0x9E3779B97F4A7C15ULL) ^ 0xA5A55A5AA5A55A5AULL;
    wander_ctx_t ew;
    goal_state_t eg;
    int32_t obs32[GD_TOKENS], mtok[GD_TOKENS];
    gd_doom_state_t d;
    int prev_hp = 100, prev_ammo = 50, prev_kills = 0;
    int act = GD_WAIT, since = 0;

    wander_init(&ew, WANDER_ARM_W4, 0.15f);
    goal_init(&eg);
    gd_doom_reset(seed);
    gd_grader_reset();
    if (out_init_digest) *out_init_digest = gd_doom_state_digest();

    for (int t = 0; t < eval_tics; t++) {
        if (since == 0) {
            build_tok(gd_doom_pixels(), gd_doom_palette(), &eg, ew.st.mode, obs32, mtok);
            if (stochastic) act = gd_learner_act_model_stochastic(L, mh, mtok, eval_eps, &eval_rng);
            else act = gd_learner_act_model(L, mh, mtok);
        }
        gd_doom_tic(gd_action_pad(act));
        gd_grader_tic(act);
        since++;
        gd_doom_state(&d);
        if (since >= tpa || d.dead || d.gamestate != 0) {
            float r = gd_grader_reward_m1();
            float fdiff = 0.0f;
            int x = 0, y = 0;
            gd_doom_player_xy(&x, &y);
            const gd_ep_stats_t *cur_e = gd_grader_stats();
            int is_turn = (act == GD_TURN_L || act == GD_TURN_R);
            int is_move = (act == GD_FORWARD || act == GD_BACK || act == GD_STRAFE_L || act == GD_STRAFE_R);
            int is_fire = (act == GD_FIRE);
            int threat = (d.damagecount > 0 || d.health < prev_hp);
            gd_tokens_from_frame(gd_doom_pixels(), gd_doom_palette(), obs32);
            wander_step(&ew, obs32, act, is_turn, is_move, is_fire,
                        (double)x / 65536.0, (double)y / 65536.0, cur_e->unique_areas,
                        goal_wander_suppression(&eg), threat, &fdiff);
            goal_obs_t go;
            memset(&go, 0, sizeof go);
            go.health = d.health; go.prev_health = prev_hp;
            go.ammo = d.ammo; go.prev_ammo = prev_ammo;
            go.damagecount = d.damagecount; go.kills_delta = d.kills - prev_kills;
            go.action = act; go.action_is_move = is_move; go.action_is_use = (act == GD_USE);
            go.wander_mode = ew.st.mode; go.stagnation_ticks = ew.st.stagnation_ticks;
            go.novelty = ew.st.novelty; go.frame_diff = fdiff; go.step_reward = r;
            goal_update(&eg, &go);
            prev_hp = d.health; prev_ammo = d.ammo; prev_kills = d.kills;
            since = 0;
        }
        if ((d.dead && t > 10) || d.gamestate == 1) break;
    }
    if (out_end_vhash) *out_end_vhash = gd_doom_video_hash();
    const gd_ep_stats_t *e = gd_grader_stats();
    gd_doom_state(&d);
    return gd_compute_competency(e, d.dead);
}

static float forced_rb_eval(void *ctx, gd_learner_t *L, const void *mh,
                            uint64_t *out_digests, int max_digests, int *out_n_digests)
{
    (void)ctx;
    int is_parent = (mh == gd_learner_model_handle(L));
    if (out_digests && max_digests >= 1) out_digests[0] = 0x123456789ABCDEF0ULL;
    if (out_n_digests) *out_n_digests = 1;
    return is_parent ? 10.0f : 5.0f;
}

typedef struct {
    float intr_reward;
    uint32_t novel_obs;
    uint32_t suppressed_obs;
    double dist;
    int areas;
} wander_policy_res_t;

static wander_policy_res_t run_wander_policy(int mode)
{
    /* mode 0: TURN_L_ONLY, 1: ALT_TURN_L_AND_WAIT, 2: FIRE_ONLY, 3: GENUINE_EXPLORE */
    wander_ctx_t w;
    wander_init(&w, WANDER_ARM_W4, 0.15f);
    gd_doom_reset(9001u);
    gd_grader_reset();
    int32_t obs32[GD_TOKENS];
    float intr = 0.0f;

    for (int step = 0; step < 525; step++) {
        int act = GD_WAIT;
        if (mode == 0) act = GD_TURN_L;
        else if (mode == 1) act = (step % 2 == 0) ? GD_TURN_L : GD_WAIT;
        else if (mode == 2) act = GD_FIRE;
        else {
            /* Genuine exploration: move forward with periodic steering */
            if (step % 18 == 16) act = GD_TURN_L;
            else if (step % 29 == 28) act = GD_TURN_R;
            else if (step % 25 == 24) act = GD_USE;
            else act = GD_FORWARD;
        }
        for (int t = 0; t < 4; t++) {
            gd_doom_tic(gd_action_pad(act));
            gd_grader_tic(act);
        }
        int x = 0, y = 0;
        gd_doom_player_xy(&x, &y);
        const gd_ep_stats_t *e = gd_grader_stats();
        gd_tokens_from_frame(gd_doom_pixels(), gd_doom_palette(), obs32);
        float fdiff = 0.0f;
        int is_turn = (act == GD_TURN_L || act == GD_TURN_R);
        int is_move = (act == GD_FORWARD || act == GD_BACK || act == GD_STRAFE_L || act == GD_STRAFE_R);
        int is_fire = (act == GD_FIRE);
        intr += wander_step(&w, obs32, act, is_turn, is_move, is_fire,
                            (double)x / 65536.0, (double)y / 65536.0, e->unique_areas,
                            0.0f, 0, &fdiff);
    }
    const gd_ep_stats_t *e = gd_grader_stats();
    wander_policy_res_t r;
    r.intr_reward = intr;
    r.novel_obs = w.st.novel_observations;
    r.suppressed_obs = w.st.suppressed_observations;
    r.dist = e->distance_traveled;
    r.areas = e->unique_areas;
    return r;
}

static const char *test_tmp_root(int argc, char **argv, int idx)
{
    if (argc > idx && argv[idx] && argv[idx][0]) return argv[idx];
    const char *e = getenv("TEMP");
    if (!e || !e[0]) e = getenv("TMPDIR");
    return (e && e[0]) ? e : ".";
}

int main(int argc, char **argv)
{
    const char *wad = argc > 1 ? argv[1] : "freedoom1.wad";
    const char *ckpt = argc > 2 ? argv[2] : "Baseline-A-ep35-weights.gnck";
    const char *tmp_root = test_tmp_root(argc, argv, 3);
    char dir_main[512], dir_rb[512], rb_jrn[600], rb_ckpt[600];
    snprintf(dir_main, sizeof dir_main, "%s/m5_reg_test_main", tmp_root);
    snprintf(dir_rb, sizeof dir_rb, "%s/m5_reg_test_rb", tmp_root);
    snprintf(rb_jrn, sizeof rb_jrn, "%s/genesis-doom-journal.txt", dir_rb);
    snprintf(rb_ckpt, sizeof rb_ckpt, "%s/genesis-doom-weights.gnck", dir_rb);
    int fails = 0;

    if (gd_doom_open(wad, 1) != 0) {
        fprintf(stderr, "FATAL: failed to open %s\n", wad);
        return 1;
    }

    gd_learner_t *L = gd_learner_create(dir_main, 1, 20261219u);
    gd_learner_configure(L, GD_ARM_M4, WANDER_ARM_W4, 1.0f);
    if (gd_learner_load_weights(L, ckpt) != 0) {
        fprintf(stderr, "WARN: could not load %s, using init weights\n", ckpt);
    }
    const void *mh = gd_learner_model_handle(L);

    /* ---- CHECK 1: M5.0 Reset parity after 2,100-tic episode ending with held keys ---- */
    uint64_t dig_clean = 0, dig_post = 0, vh1 = 0, vh2 = 0;
    float comp_clean = eval_single_seed(L, mh, 9001u, 0, 0.0f, &dig_clean, &vh1);
    /* Dirty 2,100-tic episode ending with FORWARD + TURN_L + FIRE held */
    gd_doom_reset(1u);
    for (int t = 0; t < 2100; t++) {
        uint32_t pad = (t > 2050) ? (gd_action_pad(GD_FORWARD) | gd_action_pad(GD_TURN_L) | gd_action_pad(GD_FIRE))
                                  : gd_action_pad(t % GD_NACTIONS);
        gd_doom_tic(pad);
    }
    float comp_post = eval_single_seed(L, mh, 9001u, 0, 0.0f, &dig_post, &vh2);
    float delta_reset = fabsf(comp_clean - comp_post);
    int c1_pass = (dig_clean == dig_post) && (delta_reset == 0.0f);
    printf("[CHECK 1] Reset Parity (post-2100-tic held keys): %s | dig_match=%d (0x%016llx vs 0x%016llx) vhash_match=%d comp=%.6f vs %.6f delta=%.6f\n",
           c1_pass ? "PASS" : "FAIL", dig_clean == dig_post,
           (unsigned long long)dig_clean, (unsigned long long)dig_post,
           vh1 == vh2, comp_clean, comp_post, delta_reset);
    if (!c1_pass) fails++;

    /* ---- CHECK 2: M5.0 Distinct eval seeds produce distinct reproducible trajectories ---- */
    uint64_t digA1 = 0, digB = 0, digA2 = 0, vhA1 = 0, vhB = 0, vhA2 = 0;
    float cA1 = eval_single_seed(L, mh, 9001u, 1, 0.15f, &digA1, &vhA1);
    float cB  = eval_single_seed(L, mh, 9002u, 1, 0.15f, &digB,  &vhB);
    float cA2 = eval_single_seed(L, mh, 9001u, 1, 0.15f, &digA2, &vhA2);
    int c2_pass = (digA1 != digB) && (digA1 == digA2) && (vhA1 != vhB) && (vhA1 == vhA2) && (cA1 == cA2);
    printf("[CHECK 2] Distinct Reproducible Eval Seeds: %s | dig(9001!=9002)=%d dig(9001==repeat)=%d vh(9001!=9002)=%d vh(repeat)=%d comp(A=%.4f, B=%.4f, A2=%.4f)\n",
           c2_pass ? "PASS" : "FAIL", digA1 != digB, digA1 == digA2, vhA1 != vhB, vhA1 == vhA2, cA1, cB, cA2);
    if (!c2_pass) fails++;

    /* ---- CHECK 3: M5.1 Contemporaneous paired null comparison + 12-seed greedy vs stochastic stats ---- */
    double g_sum = 0, g_sum2 = 0, g_min = 1e9, g_max = -1e9;
    double s_sum = 0, s_sum2 = 0, s_min = 1e9, s_max = -1e9;
    double null_greedy_max_d = 0.0, null_stoch_max_d = 0.0;
    int null_dig_mismatch = 0;
    for (int i = 0; i < 12; i++) {
        uint32_t sd = 9001u + (uint32_t)i;
        uint64_t dp = 0, dc = 0;
        float gp = eval_single_seed(L, mh, sd, 0, 0.0f, &dp, NULL);
        float gc = eval_single_seed(L, mh, sd, 0, 0.0f, &dc, NULL);
        if (dp != dc) null_dig_mismatch++;
        double dg = fabs((double)gc - (double)gp);
        if (dg > null_greedy_max_d) null_greedy_max_d = dg;
        g_sum += gp; g_sum2 += (double)gp * gp;
        if (gp < g_min) g_min = gp;
        if (gp > g_max) g_max = gp;

        float sp = eval_single_seed(L, mh, sd, 1, 0.15f, &dp, NULL);
        float sc = eval_single_seed(L, mh, sd, 1, 0.15f, &dc, NULL);
        if (dp != dc) null_dig_mismatch++;
        double ds = fabs((double)sc - (double)sp);
        if (ds > null_stoch_max_d) null_stoch_max_d = ds;
        s_sum += sp; s_sum2 += (double)sp * sp;
        if (sp < s_min) s_min = sp;
        if (sp > s_max) s_max = sp;
    }
    double g_mean = g_sum / 12.0, g_std = sqrt(fmax(0.0, g_sum2 / 12.0 - g_mean * g_mean));
    double s_mean = s_sum / 12.0, s_std = sqrt(fmax(0.0, s_sum2 / 12.0 - s_mean * s_mean));
    int c3_pass = (null_greedy_max_d == 0.0) && (null_stoch_max_d == 0.0) && (null_dig_mismatch == 0);
    printf("[CHECK 3] Paired Null & 12-Seed Distribution: %s | null_greedy_max_d=%.6f null_stoch_max_d=%.6f dig_mismatch=%d | greedy(mean=%.4f std=%.4f min=%.4f max=%.4f) stoch(mean=%.4f std=%.4f min=%.4f max=%.4f)\n",
           c3_pass ? "PASS" : "FAIL", null_greedy_max_d, null_stoch_max_d, null_dig_mismatch,
           g_mean, g_std, g_min, g_max, s_mean, s_std, s_min, s_max);
    if (!c3_pass) fails++;

    /* ---- CHECK 4: M5.2 WANDER exploit regression ---- */
    wander_policy_res_t r_turn = run_wander_policy(0);
    wander_policy_res_t r_alt  = run_wander_policy(1);
    wander_policy_res_t r_fire = run_wander_policy(2);
    wander_policy_res_t r_exp  = run_wander_policy(3);
    int c4_pass = (r_turn.intr_reward == 0.0f && r_turn.novel_obs == 0)
               && (r_alt.intr_reward == 0.0f  && r_alt.novel_obs == 0)
               && (r_fire.intr_reward == 0.0f && r_fire.novel_obs == 0)
               && (r_exp.intr_reward > 0.25f  && r_exp.novel_obs >= 10 && r_exp.dist > 150.0);
    printf("[CHECK 4] WANDER Exploit Suppression: %s | TURN_L(intr=%.4f novel=%u) ALT_TURN_WAIT(intr=%.4f novel=%u) FIRE_ONLY(intr=%.4f novel=%u) EXPLORE(intr=%.4f novel=%u dist=%.1f areas=%d)\n",
           c4_pass ? "PASS" : "FAIL",
           r_turn.intr_reward, (unsigned)r_turn.novel_obs,
           r_alt.intr_reward, (unsigned)r_alt.novel_obs,
           r_fire.intr_reward, (unsigned)r_fire.novel_obs,
           r_exp.intr_reward, (unsigned)r_exp.novel_obs, r_exp.dist, r_exp.areas);
    if (!c4_pass) fails++;

    /* ---- CHECK 5: M5.3 Goal starvation & outcome accounting regression ---- */
    goal_state_t g;
    goal_init(&g);
    int explore_steps = 0, maintain_steps = 0, cd_seen = 0;
    for (int step = 0; step < 300; step++) {
        goal_obs_t o;
        memset(&o, 0, sizeof o);
        o.health = 100; o.prev_health = 100;
        o.ammo = 0; o.prev_ammo = 0; /* depleted ammo, no pickups available */
        o.action = GD_FORWARD; o.action_is_move = 1;
        o.wander_mode = WANDER_EXPLORE;
        o.stagnation_ticks = (step % 40 > 30) ? 7u : 0u;
        o.novelty = 0.7f;
        o.frame_diff = 0.08f;
        goal_update(&g, &o);
        if (g.goal_id == GOAL_EXPLORE || g.goal_id == GOAL_NAVIGATE) explore_steps++;
        if (g.goal_id == GOAL_MAINTAIN_RESOURCES) maintain_steps++;
        if (g.maintain_res_cooldown > 0) cd_seen = 1;
    }
    /* Also trigger one explicit preemption abandonment (damage while in EXPLORE) */
    goal_obs_t o_hurt;
    memset(&o_hurt, 0, sizeof o_hurt);
    o_hurt.health = 80; o_hurt.prev_health = 100; o_hurt.ammo = 0; o_hurt.prev_ammo = 0;
    o_hurt.damagecount = 10;
    goal_update(&g, &o_hurt);

    int c5_pass = (cd_seen == 1) && (explore_steps >= 150) && (g.maintain_res_timeouts <= 3)
               && (g.goals_completed >= 1) && ((g.goals_expired + g.goals_abandoned) >= 1) && (g.goals_abandoned >= 1);
    printf("[CHECK 5] Goal Starvation & Accounting (300 steps, ammo=0): %s | explore_steps=%d maintain_steps=%d cd_seen=%d mr_to=%u completed=%u expired=%u abandoned=%u\n",
           c5_pass ? "PASS" : "FAIL", explore_steps, maintain_steps, cd_seen,
           (unsigned)g.maintain_res_timeouts, (unsigned)g.goals_completed,
           (unsigned)g.goals_expired, (unsigned)g.goals_abandoned);
    if (!c5_pass) fails++;

    /* ---- CHECK 6: M5.4 Rollback restoration (weights + M3 baseline) & telemetry & hash chain ---- */
    remove(rb_jrn); remove(rb_ckpt);
    gd_learner_t *LR = gd_learner_create(dir_rb, 1, 20261219u);
    gd_learner_configure(LR, GD_ARM_M4, WANDER_ARM_W4, 1.0f);
    gd_learner_set_eval(LR, forced_rb_eval, NULL);
    gd_learner_load_weights(LR, ckpt);

    gd_status_t st;
    memset(&st, 0, sizeof st);
    gd_learner_status(LR, &st);
    char init_digest[65];
    snprintf(init_digest, sizeof init_digest, "%s", st.weights_digest);

    int hb0 = 0; float bm0 = 0.f, bs0 = 0.f; uint32_t bc0 = 0;
    gd_learner_baseline_state(LR, &hb0, &bm0, &bs0, &bc0);

    int w_ok = 1, base_ok = 1;
    for (int ep = 0; ep < 5; ep++) {
        int32_t tok[GD_TOKENS];
        for (int s = 0; s < 24; s++) {
            for (int k = 0; k < GD_TOKENS; k++) tok[k] = (s * 7 + k * 3 + ep) % 128;
            gd_learner_record_full(LR, tok, s % GD_NACTIONS, GOAL_EXPLORE, 0.8f, 0.5f + 0.1f * ep, 0, s == 23);
        }
        gd_learner_dream(LR, &st, 5.0f, 1.0f);
        if (strcmp(st.weights_digest, init_digest) != 0) w_ok = 0;
        int hb = 0; float bm = 0.f, bs = 0.f; uint32_t bc = 0;
        gd_learner_baseline_state(LR, &hb, &bm, &bs, &bc);
        if (hb != hb0 || bm != bm0 || bs != bs0 || bc != bc0) base_ok = 0;
    }
    int j_ok = (gd_learner_verify_journal(LR) == 0);
    int roll_ok = (fabsf(st.rolling_ep_comp - 1.0f) < 1e-5f);
    int c6_pass = w_ok && base_ok && roll_ok && j_ok && (st.rollbacks == 5) && (st.keeps == 0);
    printf("[CHECK 6] Rollback & Telemetry & Hash Chain (5 forced RBs): %s | weights_exact=%d m3_base_restored=%d rolling_ep_comp=%.4f (expected 1.0000, parent_eval=%.2f) journal_verified=%d RB=%d\n",
           c6_pass ? "PASS" : "FAIL", w_ok, base_ok, st.rolling_ep_comp, st.parent_eval_comp, j_ok, st.rollbacks);
    if (!c6_pass) fails++;

    gd_learner_free(LR);
    gd_learner_free(L);
    gd_doom_close();
    printf("=== M5.5 REGRESSION SUITE: %s (%d/6 passed) ===\n", fails == 0 ? "ALL PASS" : "FAILED", 6 - fails);
    return fails == 0 ? 0 : 1;
}
