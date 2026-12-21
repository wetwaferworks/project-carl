/* ev_iso_harness.c — Priority 1.5 Evaluator Isolation verifier (EV-02 & EV-03).
 * Strictly verification infrastructure; never alters CARL's authorized sensory inputs. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#include "genesis_doom.h"
#include "genesis/gen_genesis.h"
#include "doomstat.h"
#include "d_player.h"
#include "p_mobj.h"
#include "m_random.h"

extern int prndindex;
extern int rndindex;
extern int gametic;
extern int leveltime;
extern int totalkills;
extern int bodyqueslot;
extern int validcount;

static uint64_t fnv1a_bytes(uint64_t h, const void *p, size_t n) {
    const uint8_t *b = (const uint8_t *)p;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)b[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void build_model_tokens_m6(gd_arm_t arm, const sensory_m6_t *m6,
                                  const uint8_t *pix, const uint32_t *pal,
                                  uint32_t *obs_rgb,
                                  const goal_state_t *g, uint32_t wmode,
                                  int32_t obs32[GD_TOKENS], int32_t model_tok[GD_TOKENS]) {
    sensory_m6_render_obs_frame(m6, pix, pal, obs_rgb);
    sensory_m6_tokens_from_rgb32(obs_rgb, obs32);
    if (arm >= GD_ARM_M2) {
        sensory_m6_tokens_from_rgb27(obs_rgb, model_tok);
        goal_encode_tokens(g, wmode, &model_tok[27]);
    } else {
        memcpy(model_tok, obs32, GD_TOKENS * sizeof(int32_t));
    }
}

static void eval_logits_9(const gen_model *m, const gen_config *cfg,
                          const int32_t tok[GD_TOKENS], float logits9[GD_NACTIONS], int *out_act) {
    int32_t tokR[GD_TOKENS];
    for (int i = 0; i < 27; i++) tokR[i] = tok[26 - i];
    for (int i = 27; i < GD_TOKENS; i++) tokR[i] = tok[i];
    gen_example ex;
    ex.x = tok; ex.T = GD_TOKENS; ex.xL = tok; ex.xR = tokR; ex.target = 0;
    gen_forward_result res;
    gen_forward(m, cfg, &ex, &res, NULL, NULL, NULL);
    int best = 0;
    float mx = -1e30f;
    for (int a = 0; a < GD_NACTIONS; a++) {
        logits9[a] = res.logits[a];
        if (res.logits[a] > mx) { mx = res.logits[a]; best = a; }
    }
    *out_act = best;
}

static uint64_t verifier_internal_digest(const sensory_m6_t *em6, const wander_ctx_t *ew, const goal_state_t *eg) {
    uint64_t h = 14695981039346656037ULL;
    uint64_t gd = gd_doom_state_digest();
    h = fnv1a_bytes(h, &gd, sizeof gd);
    h = fnv1a_bytes(h, &gametic, sizeof gametic);
    h = fnv1a_bytes(h, &leveltime, sizeof leveltime);
    h = fnv1a_bytes(h, &totalkills, sizeof totalkills);
    h = fnv1a_bytes(h, &bodyqueslot, sizeof bodyqueslot);
    h = fnv1a_bytes(h, &validcount, sizeof validcount);
    h = fnv1a_bytes(h, &prndindex, sizeof prndindex);
    h = fnv1a_bytes(h, &rndindex, sizeof rndindex);
    h = fnv1a_bytes(h, &em6->hud, sizeof em6->hud);
    h = fnv1a_bytes(h, &em6->radar, sizeof em6->radar);
    h = fnv1a_bytes(h, &ew->st, sizeof ew->st);
    h = fnv1a_bytes(h, eg, sizeof *eg);
    return h;
}

typedef struct {
    float mean_comp;
    float seed_comp[4];
    uint64_t init_digest[4];
    uint64_t act_hash[4];
    int steps[4];
} eval_result_t;

static void run_eval_bank(const char *label, gd_learner_t *L, const gen_model *m, const gen_config *cfg,
                          const m6_config_t *m6cfg, const uint32_t seeds[4], int n_seeds,
                          FILE *trace_fp, eval_result_t *out) {
    const int eval_tics = 1050;
    const int tpa = 4;
    double total_comp = 0.0;
    memset(out, 0, sizeof *out);

    for (int s = 0; s < n_seeds; s++) {
        uint32_t seed = seeds[s];
        uint64_t eval_rng = ((uint64_t)seed * 0x9E3779B97F4A7C15ULL) ^ 0xA5A55A5AA5A55A5AULL;
        wander_ctx_t ew;
        goal_state_t eg;
        sensory_m6_t em6;
        static uint32_t eval_obs_rgb[320 * 200];
        int32_t obs32[GD_TOKENS], mtok[GD_TOKENS];
        gd_doom_state_t d;
        int prev_hp = 100, prev_ammo = 50;
        int act = GD_WAIT, since = 0, dec_step = 0;
        uint64_t ahash = 14695981039346656037ULL;

        wander_init(&ew, WANDER_ARM_W4, 0.15f);
        goal_init(&eg);
        sensory_m6_init(&em6, m6cfg);
        gd_doom_reset(seed);
        gd_grader_reset();
        out->init_digest[s] = gd_doom_state_digest();

        for (int t = 0; t < eval_tics; t++) {
            float logits9[GD_NACTIONS];
            
            if (since == 0) {
                build_model_tokens_m6(GD_ARM_M4, &em6, gd_doom_pixels(), gd_doom_palette(),
                                      eval_obs_rgb, &eg, ew.st.mode, obs32, mtok);
                
                act = gd_learner_act_model(L, m, mtok); (void)logits9;
                uint8_t ab = (uint8_t)act;
                ahash = fnv1a_bytes(ahash, &ab, 1);
                
            }
            gd_doom_tic(gd_action_pad(act));
            gd_grader_tic(act);
            {
                uint32_t pf = 0;
                const int16_t *pcm = gd_doom_audio(&pf);
                sensory_m6_tic(&em6, gd_doom_pixels(), gd_doom_palette(), pcm, pf,
                               act == GD_FIRE,
                               act == GD_TURN_L || act == GD_TURN_R,
                               act == GD_FORWARD || act == GD_BACK || act == GD_STRAFE_L || act == GD_STRAFE_R,
                               act == GD_STRAFE_L || act == GD_STRAFE_R, t);
            }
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
                int threat = (em6.damage_signal > 0.05f || em6.post_attack_tics > 0);
                sensory_m6_render_obs_frame(&em6, gd_doom_pixels(), gd_doom_palette(), eval_obs_rgb);
                sensory_m6_tokens_from_rgb32(eval_obs_rgb, obs32);
                float intr = wander_step(&ew, obs32, act, is_turn, is_move, is_fire,
                            (double)x / 65536.0, (double)y / 65536.0, cur_e->unique_areas,
                            goal_wander_suppression(&eg), threat, &fdiff);
                goal_obs_t go;
                memset(&go, 0, sizeof go);
                int hp_obs = em6.hud.health >= 0 ? em6.hud.health : prev_hp;
                int am_obs = em6.hud.ammo >= 0 ? em6.hud.ammo : prev_ammo;
                go.health = hp_obs; go.prev_health = prev_hp;
                go.ammo = am_obs; go.prev_ammo = prev_ammo;
                go.damagecount = (em6.damage_signal > 0.05f || em6.post_attack_tics > 0) ? 10 : 0;
                go.kills_delta = 0;
                go.action = act; go.action_is_move = is_move; go.action_is_use = (act == GD_USE);
                go.wander_mode = ew.st.mode; go.stagnation_ticks = ew.st.stagnation_ticks;
                go.novelty = ew.st.novelty; go.frame_diff = fdiff; go.step_reward = r;
                goal_update(&eg, &go);

                (void)trace_fp;
                prev_hp = d.health; prev_ammo = d.ammo;
                since = 0;
                dec_step++;
                (void)intr; (void)eval_rng;
            }
            if ((d.dead && t > 10) || d.gamestate == 1) break;
        }
        const gd_ep_stats_t *e = gd_grader_stats();
        gd_doom_state(&d);
        float sc = gd_compute_competency(e, d.dead);
        out->seed_comp[s] = sc;
        out->act_hash[s] = ahash;
        out->steps[s] = dec_step;
        total_comp += (double)sc;
    }
    out->mean_comp = (float)(total_comp / (double)n_seeds);
    printf("EVAL %-14s mean=%.6f seeds=[%.6f, %.6f, %.6f, %.6f] init=[%016llx,%016llx,%016llx,%016llx] act_hash=[%016llx,%016llx,%016llx,%016llx] steps=[%d,%d,%d,%d]\n",
           label, out->mean_comp,
           out->seed_comp[0], out->seed_comp[1], out->seed_comp[2], out->seed_comp[3],
           (unsigned long long)out->init_digest[0], (unsigned long long)out->init_digest[1],
           (unsigned long long)out->init_digest[2], (unsigned long long)out->init_digest[3],
           (unsigned long long)out->act_hash[0], (unsigned long long)out->act_hash[1],
           (unsigned long long)out->act_hash[2], (unsigned long long)out->act_hash[3],
           out->steps[0], out->steps[1], out->steps[2], out->steps[3]);
    fflush(stdout);
}

/* Full decision-step tracer for EV-03 */
static void run_trace_bank(const char *label, const gen_model *m, const gen_config *cfg,
                           const m6_config_t *m6cfg, const uint32_t seeds[4], int n_seeds,
                           FILE *trace_fp) {
    const int eval_tics = 1050;
    const int tpa = 4;
    for (int s = 0; s < n_seeds; s++) {
        uint32_t seed = seeds[s];
        uint64_t eval_rng = ((uint64_t)seed * 0x9E3779B97F4A7C15ULL) ^ 0xA5A55A5AA5A55A5AULL;
        wander_ctx_t ew;
        goal_state_t eg;
        sensory_m6_t em6;
        static uint32_t eval_obs_rgb[320 * 200];
        int32_t obs32[GD_TOKENS], mtok[GD_TOKENS];
        gd_doom_state_t d;
        int prev_hp = 100, prev_ammo = 50;
        int act = GD_WAIT, since = 0, dec_step = 0;

        float saved_logits[GD_NACTIONS] = {0};
        uint64_t saved_obs = 0, saved_vid = 0, saved_ver = 0, saved_aud = 0;
        int saved_tic = 0, saved_prnd = 0, saved_rnd = 0, saved_gametic = 0, saved_leveltime = 0;

        wander_init(&ew, WANDER_ARM_W4, 0.15f);
        goal_init(&eg);
        sensory_m6_init(&em6, m6cfg);
        gd_doom_reset(seed);
        gd_grader_reset();

        for (int t = 0; t < eval_tics; t++) {
            if (since == 0) {
                uint32_t pf0 = 0;
                const int16_t *pcm0 = gd_doom_audio(&pf0);
                saved_aud = pcm0 && pf0 ? fnv1a_bytes(14695981039346656037ULL, pcm0, pf0 * 4) : 0ULL;
                build_model_tokens_m6(GD_ARM_M4, &em6, gd_doom_pixels(), gd_doom_palette(),
                                      eval_obs_rgb, &eg, ew.st.mode, obs32, mtok);
                saved_obs = fnv1a_bytes(14695981039346656037ULL, mtok, sizeof mtok);
                saved_vid = gd_doom_video_hash();
                saved_ver = verifier_internal_digest(&em6, &ew, &eg);
                saved_tic = t;
                saved_prnd = prndindex;
                saved_rnd = rndindex;
                saved_gametic = gametic;
                saved_leveltime = leveltime;
                eval_logits_9(m, cfg, mtok, saved_logits, &act);
            }
            gd_doom_tic(gd_action_pad(act));
            gd_grader_tic(act);
            {
                uint32_t pf = 0;
                const int16_t *pcm = gd_doom_audio(&pf);
                sensory_m6_tic(&em6, gd_doom_pixels(), gd_doom_palette(), pcm, pf,
                               act == GD_FIRE,
                               act == GD_TURN_L || act == GD_TURN_R,
                               act == GD_FORWARD || act == GD_BACK || act == GD_STRAFE_L || act == GD_STRAFE_R,
                               act == GD_STRAFE_L || act == GD_STRAFE_R, t);
            }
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
                int threat = (em6.damage_signal > 0.05f || em6.post_attack_tics > 0);
                sensory_m6_render_obs_frame(&em6, gd_doom_pixels(), gd_doom_palette(), eval_obs_rgb);
                sensory_m6_tokens_from_rgb32(eval_obs_rgb, obs32);
                float intr = wander_step(&ew, obs32, act, is_turn, is_move, is_fire,
                            (double)x / 65536.0, (double)y / 65536.0, cur_e->unique_areas,
                            goal_wander_suppression(&eg), threat, &fdiff);
                goal_obs_t go;
                memset(&go, 0, sizeof go);
                int hp_obs = em6.hud.health >= 0 ? em6.hud.health : prev_hp;
                int am_obs = em6.hud.ammo >= 0 ? em6.hud.ammo : prev_ammo;
                go.health = hp_obs; go.prev_health = prev_hp;
                go.ammo = am_obs; go.prev_ammo = prev_ammo;
                go.damagecount = (em6.damage_signal > 0.05f || em6.post_attack_tics > 0) ? 10 : 0;
                go.kills_delta = 0;
                go.action = act; go.action_is_move = is_move; go.action_is_use = (act == GD_USE);
                go.wander_mode = ew.st.mode; go.stagnation_ticks = ew.st.stagnation_ticks;
                go.novelty = ew.st.novelty; go.frame_diff = fdiff; go.step_reward = r;
                goal_update(&eg, &go);

                fprintf(trace_fp,
                        "%s %u %d %d %016llx %016llx %016llx %016llx %d %d %d %d %016llx %d "
                        "%.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f "
                        "%.6f %.6f %.6f %d %d %d\n",
                        label, seed, dec_step, saved_tic,
                        (unsigned long long)saved_obs, (unsigned long long)saved_vid,
                        (unsigned long long)saved_ver, (unsigned long long)saved_aud,
                        saved_prnd, saved_rnd, saved_gametic, saved_leveltime,
                        (unsigned long long)eval_rng, act,
                        saved_logits[0], saved_logits[1], saved_logits[2],
                        saved_logits[3], saved_logits[4], saved_logits[5],
                        saved_logits[6], saved_logits[7], saved_logits[8],
                        r, intr, r + intr, x, y, d.health);

                prev_hp = d.health; prev_ammo = d.ammo;
                since = 0;
                dec_step++;
            }
            if ((d.dead && t > 10) || d.gamestate == 1) break;
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <A|B|C|D|H|traceB> [trace_file]\n", argv[0]);
        return 2;
    }
    const char *mode = argv[1];
    const char *wad = "/workspace/doom-ai-exp/project-marine-m8-p1/DOOM.WAD";
    const char *ckpt = "/workspace/doom-ai-exp/current_incumbent_cc72dffa.gnck";

    if (gd_doom_open(wad, 1) != 0) {
        fprintf(stderr, "gd_doom_open failed\n");
        return 1;
    }
    gd_learner_t *L = gd_learner_create(NULL, 2, 1337ULL);
    if (L) gd_learner_configure(L, GD_ARM_M4, WANDER_ARM_W4, 1.0f);
    if (!L || gd_learner_load_weights(L, ckpt) != 0) {
        fprintf(stderr, "failed to load weights %s\n", ckpt);
        return 1;
    }
    const gen_model *m = (const gen_model *)gd_learner_model_handle(L);
    gen_config cfg;
    gen_config_init(&cfg);

    m6_config_t m6cfg;
    m6_config_init_default(&m6cfg);
    m6cfg.flags = M6_FLAGS_SENSORY_ALL;
    m6cfg.obs_schema_version = M6_OBS_SCHEMA_VERSION;

    const uint32_t gate_seeds[4] = { 9001u, 9002u, 9003u, 9004u };
    const uint32_t held_seeds[4] = { 0xC7E10000u, 0xC7E10001u, 0xC7E10002u, 0xC7E10003u };

    eval_result_t r1, r2, r3;
    if (!strcmp(mode, "A")) {
        run_eval_bank("A_Gate1", L, m, &cfg, &m6cfg, gate_seeds, 4, NULL, &r1);
        run_eval_bank("A_Gate2", L, m, &cfg, &m6cfg, gate_seeds, 4, NULL, &r2);
    } else if (!strcmp(mode, "B")) {
        run_eval_bank("B_Gate1", L, m, &cfg, &m6cfg, gate_seeds, 4, NULL, &r1);
        run_eval_bank("B_Held1", L, m, &cfg, &m6cfg, held_seeds, 4, NULL, &r2);
        run_eval_bank("B_Gate2", L, m, &cfg, &m6cfg, gate_seeds, 4, NULL, &r3);
    } else if (!strcmp(mode, "C")) {
        run_eval_bank("C_Held1", L, m, &cfg, &m6cfg, held_seeds, 4, NULL, &r1);
        run_eval_bank("C_Gate1", L, m, &cfg, &m6cfg, gate_seeds, 4, NULL, &r2);
        run_eval_bank("C_Held2", L, m, &cfg, &m6cfg, held_seeds, 4, NULL, &r3);
    } else if (!strcmp(mode, "D")) {
        run_eval_bank("D_FreshGate", L, m, &cfg, &m6cfg, gate_seeds, 4, NULL, &r1);
    } else if (!strcmp(mode, "H")) {
        run_eval_bank("H_FreshHeld", L, m, &cfg, &m6cfg, held_seeds, 4, NULL, &r1);
    } else if (!strcmp(mode, "traceB")) {
        FILE *fp = fopen(argc > 2 ? argv[2] : "p1_runs/ev03_traceB.txt", "w");
        run_trace_bank("B_Gate1", m, &cfg, &m6cfg, gate_seeds, 4, fp);
        run_eval_bank("B_Held1", L, m, &cfg, &m6cfg, held_seeds, 4, NULL, &r2);
        run_trace_bank("B_Gate2", m, &cfg, &m6cfg, gate_seeds, 4, fp);
        fclose(fp);
    } else if (!strcmp(mode, "traceA3")) {
        /* 3 back-to-back Gate runs (reproduces Priority 1 noise-floor 3x repeat) */
        run_eval_bank("A3_Gate1", L, m, &cfg, &m6cfg, gate_seeds, 4, NULL, &r1);
        run_eval_bank("A3_Gate2", L, m, &cfg, &m6cfg, gate_seeds, 4, NULL, &r2);
        run_eval_bank("A3_Gate3", L, m, &cfg, &m6cfg, gate_seeds, 4, NULL, &r3);
    }

    gd_learner_free(L);
    gd_doom_close();
    return 0;
}
