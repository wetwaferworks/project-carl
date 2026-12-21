/* main.c - Project Marine M5 trainer/viewer on Mjolnir Genesis. */
#include "genesis_doom.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif

typedef struct {
    const char *wad, *save_dir, *preview, *load_weights;
    int skill, episodes, scale, headless, threads, tpa, max_tics, eval_tics, fast, preview_at;
    gd_arm_t arm;
    wander_arm_t warm;
    int warm_explicit;
    float curiosity_weight;
    float temp;
    int learn;
    /* M5.1 evaluation protocol options */
    int eval_seeds;
    gd_eval_mode_t eval_mode;
    float eval_eps;
    float eps_comp;
    m6_config_t m6;
    int pickup_shaping; /* --pickup-shaping: OFF by default; pixel-HUD pickup bonus for training reward only */
    int wad_explicit;
} gd_args;

/* Default WAD lookup: shared DOOM.WAD, then ./DOOM.WAD, then freedoom1.wad. --wad overrides. */
static const char *default_wad(void)
{
    static const char *const cands[] = {
        "/workspace/doom-ai-exp/wads/DOOM.WAD", "DOOM.WAD", "freedoom1.wad"
    };
    for (int i = 0; i < 3; i++) {
        FILE *f = fopen(cands[i], "rb");
        if (f) { fclose(f); return cands[i]; }
    }
    return "freedoom1.wad";
}

#define PICKUP_BONUS_PER_EVENT 0.05f
#define PICKUP_BONUS_EP_CAP    1.00f

/* Gizmo directional-bias telemetry (offline only; never fed to the policy or sensory vector). */
#define DIR_LOOP_CAP 4096
typedef struct dir_telemetry {
    long n_left, n_right, decisions;
    double sum_p_left, sum_p_right;
    int have_ang0; uint32_t ang_prev; double net_ang_deg;
    long wall_contact_steps;
    int have_pos; int prev_x, prev_y;
    uint64_t loop_keys[DIR_LOOP_CAP]; int loop_n;
    uint64_t last_key; int have_key;
    long pos_loop_count;
    /* pickup shaping state (pixel-HUD deltas only) */
    pixel_hud_t pk_prev; int pk_have_prev;
    float pickup_bonus_ep; long pickup_events;
    float pickup_pending;
} dir_telemetry_t;

static const char *skill_name(int s)
{
    static const char *const n[6] = {"?", "I'M TOO YOUNG TO DIE", "HEY, NOT TOO ROUGH",
                                     "HURT ME PLENTY", "ULTRA-VIOLENCE", "NIGHTMARE!"};
    return (s >= 1 && s <= 5) ? n[s] : "?";
}

static const char *eval_mode_name(gd_eval_mode_t m)
{
    return m == GD_EVAL_STOCHASTIC ? "stochastic" : "greedy";
}

static double now_s(void)
{
#ifdef _WIN32
    return (double)GetTickCount64() / 1000.0;
#else
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

#ifdef _WIN32
static void sleep_ms(int ms) { Sleep((DWORD)ms); }
#endif

/* ---- PNG writer (stored deflate, no deps) ---- */
static uint32_t crc_upd(uint32_t c, const uint8_t *b, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        c ^= b[i];
        for (int k = 0; k < 8; k++) c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
    }
    return c;
}
static void be32(uint8_t *p, uint32_t v) { p[0] = v >> 24; p[1] = v >> 16; p[2] = v >> 8; p[3] = v; }
static void chunk(FILE *f, const char *t, const uint8_t *d, uint32_t n)
{
    uint8_t h[8], c[4];
    be32(h, n); memcpy(h + 4, t, 4); fwrite(h, 1, 8, f);
    if (n) fwrite(d, 1, n, f);
    uint32_t crc = crc_upd(0xFFFFFFFFu, (const uint8_t *)t, 4);
    if (n) crc = crc_upd(crc, d, n);
    be32(c, crc ^ 0xFFFFFFFFu); fwrite(c, 1, 4, f);
}
static int write_png(const char *path, const uint32_t *fb, int w, int h)
{
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    fwrite(sig, 1, 8, f);
    uint8_t ih[13] = {0}; be32(ih, (uint32_t)w); be32(ih + 4, (uint32_t)h); ih[8] = 8; ih[9] = 2;
    chunk(f, "IHDR", ih, 13);
    size_t rb = (size_t)w * 3 + 1, rl = rb * (size_t)h;
    uint8_t *raw = malloc(rl);
    for (int y = 0; y < h; y++) {
        raw[(size_t)y * rb] = 0;
        for (int x = 0; x < w; x++) {
            uint32_t c = fb[(size_t)y * w + x];
            uint8_t *d = raw + (size_t)y * rb + 1 + (size_t)x * 3;
            d[0] = c >> 16; d[1] = c >> 8; d[2] = c;
        }
    }
    uint32_t s1 = 1, s2 = 0;
    for (size_t i = 0; i < rl; i++) { s1 = (s1 + raw[i]) % 65521u; s2 = (s2 + s1) % 65521u; }
    size_t nb = (rl + 65534u) / 65535u, zl = 2 + rl + nb * 5 + 4, zp = 0, rp = 0;
    uint8_t *z = malloc(zl);
    z[zp++] = 0x78; z[zp++] = 0x01;
    while (rp < rl) {
        size_t n = rl - rp; if (n > 65535u) n = 65535u;
        z[zp++] = (rp + n >= rl); z[zp++] = n & 255; z[zp++] = (n >> 8) & 255;
        z[zp++] = ~n & 255; z[zp++] = (~n >> 8) & 255;
        memcpy(z + zp, raw + rp, n); zp += n; rp += n;
    }
    be32(z + zp, (s2 << 16) | s1); zp += 4;
    chunk(f, "IDAT", z, (uint32_t)zp);
    chunk(f, "IEND", NULL, 0);
    free(raw); free(z); fclose(f);
    return 0;
}

typedef struct {
    gd_args a;
    gd_learner_t *L;
    gd_status_t st;
    wander_ctx_t wander;
    goal_state_t goal;
    sensory_m6_t m6;
    uint32_t obs_rgb[320 * 200];
    int episode;
    int finished;
    int done_all;
    int surv, since_decision, action;
    int32_t obs32[GD_TOKENS];
    int32_t tok[GD_TOKENS], last_tok[GD_TOKENS];
    int prev_health, prev_ammo, prev_kills, prev_x, prev_y, have_prev;
    float ep_reward;
    float ep_reward_intrinsic;
    long total_tics;
    double t0, tics_per_sec;
    int episodes_done_reason_dead, exits;
    int n_eps;
    char csv_path[700];
    float ep_rewards[4096];
    dir_telemetry_t dir;
} gd_sim;

static void build_model_tokens(gd_arm_t arm, const uint8_t *pix, const uint32_t *pal,
                               const goal_state_t *g, uint32_t wmode,
                               int32_t obs32[GD_TOKENS], int32_t model_tok[GD_TOKENS])
{
    gd_tokens_from_frame(pix, pal, obs32);
    if (arm >= GD_ARM_M2) {
        gd_tokens_from_frame27(pix, pal, model_tok);
        goal_encode_tokens(g, wmode, &model_tok[27]);
    } else {
        memcpy(model_tok, obs32, GD_TOKENS * sizeof(int32_t));
    }
}

static void build_model_tokens_m6(gd_arm_t arm, const sensory_m6_t *m6,
                                  const uint8_t *pix, const uint32_t *pal,
                                  uint32_t *obs_rgb,
                                  const goal_state_t *g, uint32_t wmode,
                                  int32_t obs32[GD_TOKENS], int32_t model_tok[GD_TOKENS])
{
    if (!m6 || m6->cfg.flags == 0u) {
        build_model_tokens(arm, pix, pal, g, wmode, obs32, model_tok);
        return;
    }
    sensory_m6_render_obs_frame(m6, pix, pal, obs_rgb);
    sensory_m6_tokens_from_rgb32(obs_rgb, obs32);
    if (arm >= GD_ARM_M2) {
        sensory_m6_tokens_from_rgb27(obs_rgb, model_tok);
        goal_encode_tokens(g, wmode, &model_tok[27]);
    } else {
        memcpy(model_tok, obs32, GD_TOKENS * sizeof(int32_t));
    }
}

/* M5.1: Contemporaneous matched-seed competency evaluation with initial-state digest reporting. */
static float m5_eval_competency(void *ctx, gd_learner_t *L, const void *model_handle,
                                uint64_t *out_digests, int max_digests, int *out_n_digests)
{
    gd_sim *S = (gd_sim *)ctx;
    int n_seeds = S->a.eval_seeds;
    if (n_seeds < 1) n_seeds = 1;
    if (n_seeds > GD_MAX_EVAL_SEEDS) n_seeds = GD_MAX_EVAL_SEEDS;
    const int eval_tics = S->a.eval_tics;
    double total_comp = 0.0;
    int n_dig = 0;

    for (int s = 0; s < n_seeds; s++) {
        uint32_t seed = 9001u + (uint32_t)s;
        uint64_t eval_rng = ((uint64_t)seed * 0x9E3779B97F4A7C15ULL) ^ 0xA5A55A5AA5A55A5AULL;
        wander_ctx_t ew;
        goal_state_t eg;
        sensory_m6_t em6;
        static uint32_t eval_obs_rgb[320 * 200];
        int32_t obs32[GD_TOKENS], mtok[GD_TOKENS];
        gd_doom_state_t d;
        int prev_hp = 100, prev_ammo = 50, prev_kills = 0;
        int act = GD_WAIT, since = 0;

        wander_init(&ew, S->a.warm, S->a.curiosity_weight);
        goal_init(&eg);
        sensory_m6_init(&em6, &S->a.m6);
        gd_doom_reset(seed);
        gd_grader_reset();
        if (out_digests && n_dig < max_digests) {
            out_digests[n_dig++] = gd_doom_state_digest();
        }

        for (int t = 0; t < eval_tics; t++) {
            if (since == 0) {
                build_model_tokens_m6(S->a.arm, &em6, gd_doom_pixels(), gd_doom_palette(),
                                      eval_obs_rgb, &eg, ew.st.mode, obs32, mtok);
                if (S->a.eval_mode == GD_EVAL_STOCHASTIC) {
                    act = gd_learner_act_model_stochastic(L, model_handle, mtok, S->a.eval_eps, &eval_rng);
                } else {
                    act = gd_learner_act_model(L, model_handle, mtok);
                }
            }
            gd_doom_tic(gd_action_pad(act));
            gd_grader_tic(act);
            if (S->a.m6.flags != 0u) {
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
            if (since >= S->a.tpa || d.dead || d.gamestate != 0) {
                float r = gd_grader_reward_m1();
                float fdiff = 0.0f;
                int x = 0, y = 0;
                gd_doom_player_xy(&x, &y);
                const gd_ep_stats_t *cur_e = gd_grader_stats();
                int is_turn = (act == GD_TURN_L || act == GD_TURN_R);
                int is_move = (act == GD_FORWARD || act == GD_BACK || act == GD_STRAFE_L || act == GD_STRAFE_R);
                int is_fire = (act == GD_FIRE);
                int threat = (S->a.m6.flags != 0u)
                           ? (em6.damage_signal > 0.05f || em6.post_attack_tics > 0)
                           : (d.damagecount > 0 || d.health < prev_hp);
                if (S->a.m6.flags != 0u) {
                    sensory_m6_render_obs_frame(&em6, gd_doom_pixels(), gd_doom_palette(), eval_obs_rgb);
                    sensory_m6_tokens_from_rgb32(eval_obs_rgb, obs32);
                } else {
                    gd_tokens_from_frame(gd_doom_pixels(), gd_doom_palette(), obs32);
                }
                wander_step(&ew, obs32, act, is_turn, is_move, is_fire,
                            (double)x / 65536.0, (double)y / 65536.0, cur_e->unique_areas,
                            goal_wander_suppression(&eg), threat, &fdiff);
                goal_obs_t go;
                memset(&go, 0, sizeof go);
                if (S->a.m6.flags != 0u) {
                    int hp_obs = em6.hud.health >= 0 ? em6.hud.health : prev_hp;
                    int am_obs = em6.hud.ammo >= 0 ? em6.hud.ammo : prev_ammo;
                    go.health = hp_obs; go.prev_health = prev_hp;
                    go.ammo = am_obs; go.prev_ammo = prev_ammo;
                    go.damagecount = (em6.damage_signal > 0.05f || em6.post_attack_tics > 0) ? 10 : 0;
                    go.kills_delta = 0;
                } else {
                    go.health = d.health; go.prev_health = prev_hp;
                    go.ammo = d.ammo; go.prev_ammo = prev_ammo;
                    go.damagecount = d.damagecount; go.kills_delta = d.kills - prev_kills;
                }
                go.action = act; go.action_is_move = is_move; go.action_is_use = (act == GD_USE);
                go.wander_mode = ew.st.mode; go.stagnation_ticks = ew.st.stagnation_ticks;
                go.novelty = ew.st.novelty; go.frame_diff = fdiff; go.step_reward = r;
                goal_update(&eg, &go);
                prev_hp = d.health; prev_ammo = d.ammo; prev_kills = d.kills;
                since = 0;
            }
            if ((d.dead && t > 10) || d.gamestate == 1) break;
        }
        const gd_ep_stats_t *e = gd_grader_stats();
        gd_doom_state(&d);
        total_comp += (double)gd_compute_competency(e, d.dead);
    }
    if (out_n_digests) *out_n_digests = n_dig;
    return (float)(total_comp / (double)n_seeds);
}

static void sim_start_episode(gd_sim *S)
{
    gd_doom_reset((uint32_t)S->episode);
    gd_grader_reset();
    wander_reset(&S->wander);
    goal_reset(&S->goal);
    sensory_m6_reset(&S->m6);
    S->surv = 0; S->since_decision = 0; S->ep_reward = 0; S->ep_reward_intrinsic = 0;
    S->have_prev = 0;
    S->action = GD_WAIT;
    memset(&S->dir, 0, sizeof S->dir);
}

static uint64_t dir_cell_key(int x, int y, uint32_t ang)
{
    /* 64 map-unit cells, 16 orientation sectors */
    uint64_t cx = (uint64_t)(uint32_t)((x >> 16) >> 6) & 0xFFFFFFu;
    uint64_t cy = (uint64_t)(uint32_t)((y >> 16) >> 6) & 0xFFFFFFu;
    uint64_t sec = (uint64_t)(ang >> 28) & 0xFu;
    return (cx << 28) | (cy << 4) | sec | (1ULL << 63);
}

/* Called once per tic after the tic with the action CARL issued. Offline telemetry only. */
static void dir_telemetry_tic(gd_sim *S, int act, int x, int y)
{
    dir_telemetry_t *D = &S->dir;
    uint32_t ang = gd_doom_player_angle();
    if (act == GD_TURN_L || act == GD_STRAFE_L) D->n_left++;
    if (act == GD_TURN_R || act == GD_STRAFE_R) D->n_right++;
    if (D->have_ang0) {
        int32_t d = (int32_t)(ang - D->ang_prev);
        D->net_ang_deg += (double)d * (360.0 / 4294967296.0);
    }
    D->ang_prev = ang; D->have_ang0 = 1;
    int moving = (act == GD_FORWARD || act == GD_BACK || act == GD_STRAFE_L || act == GD_STRAFE_R);
    if (moving && D->have_pos) {
        double dx = (double)(x - D->prev_x) / 65536.0, dy = (double)(y - D->prev_y) / 65536.0;
        if (dx * dx + dy * dy < 0.25) D->wall_contact_steps++;
    }
    D->prev_x = x; D->prev_y = y; D->have_pos = 1;
    uint64_t key = dir_cell_key(x, y, ang);
    if (!D->have_key || key != D->last_key) {
        int seen = 0;
        for (int i = 0; i < D->loop_n; i++) if (D->loop_keys[i] == key) { seen = 1; break; }
        if (seen && D->have_key) D->pos_loop_count++;
        if (!seen && D->loop_n < DIR_LOOP_CAP) D->loop_keys[D->loop_n++] = key;
        D->last_key = key; D->have_key = 1;
    }
}

/* --pickup-shaping: detect pixel-HUD health/armor/ammo increases between consecutive
 * readable frames and accumulate a small bounded pending bonus. */
static void pickup_shaping_tic(gd_sim *S)
{
    dir_telemetry_t *D = &S->dir;
    pixel_hud_t h;
    pixel_hud_read(gd_doom_pixels(), gd_doom_palette(), &h);
    if (!h.hud_visible) return; /* UNKNOWN frames never create deltas */
    if (D->pk_have_prev && D->pk_prev.hud_visible) {
        const pixel_hud_t *p = &D->pk_prev;
        int pick = 0;
        if (h.health >= 0 && p->health >= 0 && h.health > p->health) pick = 1;
        if (h.armor >= 0 && p->armor >= 0 && h.armor > p->armor) pick = 1;
        int switched = (h.ammo_blank != p->ammo_blank) || (h.arms_mask != p->arms_mask) ||
                       (h.weapon_sig != p->weapon_sig);
        if (!switched && h.ammo >= 0 && p->ammo >= 0 && h.ammo > p->ammo) pick = 1;
        if (pick) {
            float b = PICKUP_BONUS_PER_EVENT;
            float rem = PICKUP_BONUS_EP_CAP - D->pickup_bonus_ep;
            if (b > rem) b = rem;
            if (b > 0.0f) {
                D->pickup_bonus_ep += b;
                D->pickup_pending += b;
                D->pickup_events++;
            }
        }
    }
    D->pk_prev = h;
    D->pk_have_prev = 1;
}

static void csv_write(gd_sim *S, const char *why)
{
    FILE *f = fopen(S->csv_path, "a");
    const gd_ep_stats_t *e = &S->st.ep;
    const wander_state_t *w = &S->wander.st;
    const goal_state_t *g = &S->goal;
    long sz;
    if (!f) return;
    fseek(f, 0, SEEK_END); sz = ftell(f);
    if (sz == 0)
        fprintf(f, "episode,arm,learn_enabled,seed,skill,tics,end_reason,kills,damage_dealt,damage_taken,"
                   "shots_fired,shots_hit,unique_areas,doors_opened,keys_acquired,pickups_beneficial,"
                   "distance_traveled,repetitive_detections,reward_total,reward_explore,reward_doors,"
                   "reward_keys,reward_pickups,reward_combat,reward_level,reward_penalties,hemi_agreement,"
                   "dream_outcome,dream_reason,val_loss_start,val_loss_cand,weights_sha256,journal_head,"
                   "wander_arm,active_goal,parent_goal,goals_completed,goals_expired,goals_abandoned,"
                   "maintain_res_timeouts,wander_mode,novelty,curiosity,repetition,stagnation_ticks,"
                   "novel_discoveries,suppressed_obs,reward_intrinsic,"
                   "ep_comp,rolling_ep_comp,parent_eval_comp,cand_eval_comp,eval_delta,eval_digest_mismatches,"
                   "m6_flags,obs_schema_version,sensory_cfg_hash,reward_cfg_hash,"
                   "audio_events_detected,audio_direction_confidence,audio_intensity,audio_events_expired,audio_observation_digest,"
                   "damage_events,health_lost_total,armor_lost_total,damage_signal_peak,damage_response_latency,reward_damage_penalty,"
                   "ammo_expended,ammo_acquired,ammo_remaining,shots_without_visible_enemy,shots_visibility_unknown,ammo_depletion_tic,reward_ammo_penalty,"
                   "enemies_visually_detected,enemy_detect_unknown_frames,post_attack_scans,post_attack_acquisitions,post_attack_eliminations,reward_combat_response_bonus,"
                   "turn_bias_B,net_ang_disp,p_left,p_right,wall_contact_steps,pos_loop_count,"
                   "pickup_shaping,pickup_events,reward_pickup_shaping\n");
    fprintf(f, "%d,%s,%d,%u,%d,%d,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.1f,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,%s,%s,%.6f,%.6f,%s,%s,"
               "%s,%s,%s,%u,%u,%u,%u,%s,%.4f,%.4f,%.4f,%u,%u,%u,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%d,"
               "0x%x,%u,%016llx,%016llx,"
               "%u,%.4f,%.4f,%u,%016llx,"
               "%u,%u,%u,%.4f,%.2f,%.4f,"
               "%u,%u,%d,%u,%u,%d,%.4f,"
               "%u,%u,%u,%u,%u,%.4f,"
               "%.4f,%.2f,%.4f,%.4f,%ld,%ld,%d,%ld,%.4f\n",
            S->episode, gd_arm_name(S->a.arm), S->a.learn, (unsigned)S->episode, S->a.skill, S->surv, why,
            e->kills, e->damage_dealt, e->damage_taken, e->shots_fired, e->shots_hit, e->unique_areas,
            e->doors_opened, e->keys_acquired, e->pickups_beneficial, e->distance_traveled,
            e->repetitive_detections, S->ep_reward,
            S->a.arm >= GD_ARM_M1 ? e->reward_explore : 0.f, e->reward_doors, e->reward_keys, e->reward_pickups,
            e->reward_combat, e->reward_level, e->reward_penalties,
            0.5f + 0.5f * S->st.hemi_agree, S->st.last_outcome, gd_learner_dream_reason(S->L),
            S->st.last_loss_pre, S->st.last_loss_post, S->st.weights_digest, S->st.journal_head,
            wander_arm_name(S->a.warm), goal_name(g->goal_id), goal_name(g->parent_goal_id),
            (unsigned)g->goals_completed, (unsigned)g->goals_expired, (unsigned)g->goals_abandoned,
            (unsigned)g->maintain_res_timeouts, wander_mode_name(w->mode),
            w->novelty, w->curiosity, w->repetition, (unsigned)w->stagnation_ticks,
            (unsigned)w->novel_observations, (unsigned)w->suppressed_observations, S->ep_reward_intrinsic,
            S->st.ep_comp, S->st.rolling_ep_comp, S->st.parent_eval_comp,
            S->st.cand_eval_comp, S->st.eval_delta, S->st.eval_digest_mismatches,
            (unsigned)S->a.m6.flags,
            (unsigned)((S->a.m6.flags != 0u) ? M6_OBS_SCHEMA_VERSION : 5u),
            (unsigned long long)m6_hash_sensory_config(&S->a.m6),
            (unsigned long long)m6_hash_reward_config(&S->a.m6),
            (unsigned)S->st.m6.audio_events_detected, (double)S->st.m6.audio_direction_confidence,
            (double)S->st.m6.audio_intensity, (unsigned)S->st.m6.audio_events_expired,
            (unsigned long long)S->st.m6.audio_observation_digest,
            (unsigned)S->st.m6.damage_events, (unsigned)S->st.m6.health_lost_total,
            (unsigned)S->st.m6.armor_lost_total, (double)S->st.m6.damage_signal_peak,
            (double)S->st.m6.damage_response_latency, (double)S->st.m6.reward_damage_penalty,
            (unsigned)S->st.m6.ammo_expended, (unsigned)S->st.m6.ammo_acquired,
            S->st.m6.ammo_remaining, (unsigned)S->st.m6.shots_without_visible_enemy,
            (unsigned)S->st.m6.shots_visibility_unknown, S->st.m6.ammo_depletion_tic,
            (double)S->st.m6.reward_ammo_penalty,
            (unsigned)S->st.m6.enemies_visually_detected, (unsigned)S->st.m6.enemy_detect_unknown_frames,
            (unsigned)S->st.m6.post_attack_scans, (unsigned)S->st.m6.post_attack_acquisitions,
            (unsigned)S->st.m6.post_attack_eliminations, (double)S->st.m6.reward_combat_response_bonus,
            (S->dir.n_left + S->dir.n_right) ? (double)(S->dir.n_left - S->dir.n_right) / (double)(S->dir.n_left + S->dir.n_right) : 0.0,
            S->dir.net_ang_deg,
            S->dir.decisions ? S->dir.sum_p_left / (double)S->dir.decisions : 0.0,
            S->dir.decisions ? S->dir.sum_p_right / (double)S->dir.decisions : 0.0,
            S->dir.wall_contact_steps, S->dir.pos_loop_count,
            S->a.pickup_shaping, S->dir.pickup_events, (double)S->dir.pickup_bonus_ep);
    fclose(f);
}

static void sim_end_episode(gd_sim *S, const char *why)
{
    gd_doom_state_t d;
    gd_doom_state(&d);
    S->st.ep = *gd_grader_stats();
    S->st.goal = S->goal;
    S->st.wander = S->wander.st;
    S->st.m6_flags = S->a.m6.flags;
    sensory_m6_snapshot_telemetry(&S->m6, &S->st.m6);
    S->st.ep_reward_intrinsic = S->ep_reward_intrinsic;
    float ep_comp = gd_compute_competency(&S->st.ep, d.dead);

    S->finished++;
    if (S->n_eps < 4096) S->ep_rewards[S->n_eps] = S->ep_reward;
    S->n_eps++;
    gd_learner_dream(S->L, &S->st, S->ep_reward, ep_comp);
    csv_write(S, why);
    printf("episode %d: %s after %d tics, kills %d/%d, hp %d, areas %d, ep_comp %.2f (roll %.2f), rew %.2f (intr %.2f), goals C%u/E%u/A%u | dream %d %s (%s) eval %.2f->%.2f (d=%+.2f) [K %d RB %d]\n",
           S->episode, why, S->surv, d.kills, d.totalkills, d.health, S->st.ep.unique_areas,
           S->st.ep_comp, S->st.rolling_ep_comp, S->ep_reward, S->ep_reward_intrinsic,
           (unsigned)S->goal.goals_completed, (unsigned)S->goal.goals_expired, (unsigned)S->goal.goals_abandoned,
           S->st.dreams, S->st.last_outcome, gd_learner_dream_reason(S->L),
           S->st.parent_eval_comp, S->st.cand_eval_comp, S->st.eval_delta,
           S->st.keeps, S->st.rollbacks);
    fflush(stdout);
    S->episode++;
    if (S->a.episodes > 0 && S->finished >= S->a.episodes) { S->done_all = 1; return; }
    sim_start_episode(S);
}

static void sim_tic(gd_sim *S)
{
    gd_doom_state_t d;
    if (S->done_all) return;
    if (S->since_decision == 0) {
        build_model_tokens_m6(S->a.arm, &S->m6, gd_doom_pixels(), gd_doom_palette(),
                              S->obs_rgb, &S->goal, S->wander.st.mode, S->obs32, S->tok);
        memcpy(S->last_tok, S->tok, sizeof S->tok);
        S->action = gd_learner_act(S->L, S->tok, &S->st, 1);
        S->dir.decisions++;
        S->dir.sum_p_left  += (double)S->st.probs[GD_TURN_L] + (double)S->st.probs[GD_STRAFE_L];
        S->dir.sum_p_right += (double)S->st.probs[GD_TURN_R] + (double)S->st.probs[GD_STRAFE_R];
    }
    gd_doom_tic(gd_action_pad(S->action));
    gd_grader_tic(S->action);
    {
        int tx = 0, ty = 0;
        gd_doom_player_xy(&tx, &ty);
        dir_telemetry_tic(S, S->action, tx, ty);
        if (S->a.pickup_shaping) pickup_shaping_tic(S);
    }
    if (S->a.m6.flags != 0u) {
        uint32_t pf = 0;
        const int16_t *pcm = gd_doom_audio(&pf);
        sensory_m6_tic(&S->m6, gd_doom_pixels(), gd_doom_palette(), pcm, pf,
                       S->action == GD_FIRE,
                       S->action == GD_TURN_L || S->action == GD_TURN_R,
                       S->action == GD_FORWARD || S->action == GD_BACK ||
                       S->action == GD_STRAFE_L || S->action == GD_STRAFE_R,
                       S->action == GD_STRAFE_L || S->action == GD_STRAFE_R,
                       S->surv);
    }
    S->surv++; S->total_tics++;
    S->since_decision++;
    gd_doom_state(&d);
    if (S->since_decision >= S->a.tpa || d.dead || d.gamestate != 0) {
        float r_ext = 0.02f;
        float r_intr = 0.0f;
        int x = 0, y = 0;
        gd_doom_player_xy(&x, &y);
        if (S->a.arm >= GD_ARM_M1) {
            r_ext = gd_grader_reward_m1();
        } else {
            gd_grader_discard();
            if (S->have_prev) {
                r_ext += 1.0f * (float)(d.kills - S->prev_kills);
                r_ext -= 0.02f * (float)(S->prev_health - d.health > 0 ? S->prev_health - d.health : 0);
                double dx = (double)(x - S->prev_x) / 65536.0, dy = (double)(y - S->prev_y) / 65536.0;
                double dist = dx * dx + dy * dy;
                r_ext += dist > 64.0 ? 0.03f : -0.01f;
            }
            if (d.dead) r_ext -= 2.0f;
            if (d.gamestate == 1) r_ext += 5.0f;
        }

        const gd_ep_stats_t *cur_e = gd_grader_stats();
        float fdiff = 0.0f;
        int is_turn = (S->action == GD_TURN_L || S->action == GD_TURN_R);
        int is_move = (S->action == GD_FORWARD || S->action == GD_BACK ||
                       S->action == GD_STRAFE_L || S->action == GD_STRAFE_R);
        int is_fire = (S->action == GD_FIRE);
        if (S->a.m6.flags != 0u) {
            r_ext += sensory_m6_consume_shaping_reward(&S->m6);
        }
        if (S->a.pickup_shaping) {
            r_ext += S->dir.pickup_pending; /* training reward only; ep_comp is computed from grader stats */
            S->dir.pickup_pending = 0.0f;
        }
        int threat = (S->a.m6.flags != 0u)
                   ? (S->m6.damage_signal > 0.05f || S->m6.post_attack_tics > 0)
                   : ((d.damagecount > 0) || (S->have_prev && d.health < S->prev_health));
        if (S->a.m6.flags != 0u) {
            sensory_m6_render_obs_frame(&S->m6, gd_doom_pixels(), gd_doom_palette(), S->obs_rgb);
            sensory_m6_tokens_from_rgb32(S->obs_rgb, S->obs32);
        } else {
            gd_tokens_from_frame(gd_doom_pixels(), gd_doom_palette(), S->obs32);
        }
        r_intr = wander_step(&S->wander, S->obs32, S->action, is_turn, is_move, is_fire,
                             (double)x / 65536.0, (double)y / 65536.0, cur_e->unique_areas,
                             goal_wander_suppression(&S->goal), threat, &fdiff);

        int goal_done = 0;
        if (S->a.arm >= GD_ARM_M2) {
            goal_obs_t go;
            memset(&go, 0, sizeof go);
            if (S->a.m6.flags != 0u) {
                int hp_obs = S->m6.hud.health >= 0 ? S->m6.hud.health : (S->have_prev ? S->prev_health : 100);
                int am_obs = S->m6.hud.ammo >= 0 ? S->m6.hud.ammo : (S->have_prev ? S->prev_ammo : 50);
                go.health = hp_obs; go.prev_health = S->have_prev ? S->prev_health : hp_obs;
                go.ammo = am_obs; go.prev_ammo = S->have_prev ? S->prev_ammo : am_obs;
                go.damagecount = (S->m6.damage_signal > 0.05f || S->m6.post_attack_tics > 0) ? 10 : 0;
                go.kills_delta = 0;
            } else {
                go.health = d.health; go.prev_health = S->have_prev ? S->prev_health : d.health;
                go.ammo = d.ammo; go.prev_ammo = S->have_prev ? S->prev_ammo : d.ammo;
                go.damagecount = d.damagecount;
                go.kills_delta = S->have_prev ? (d.kills - S->prev_kills) : 0;
            }
            go.action = S->action; go.action_is_move = is_move; go.action_is_use = (S->action == GD_USE);
            go.wander_mode = S->wander.st.mode;
            go.stagnation_ticks = S->wander.st.stagnation_ticks;
            go.novelty = S->wander.st.novelty;
            go.frame_diff = fdiff;
            go.step_reward = r_ext + r_intr;
            goal_done = goal_update(&S->goal, &go);
        }

        float r_tot = r_ext + r_intr;
        int terminal = (d.dead && S->surv > 10) || (d.gamestate == 1) || (S->surv >= S->a.max_tics);
        gd_learner_record_full(S->L, S->last_tok, S->action, S->goal.goal_id,
                               S->st.confidence, r_tot, goal_done, terminal);
        S->ep_reward += r_tot;
        S->ep_reward_intrinsic += r_intr;
        S->prev_health = d.health; S->prev_ammo = d.ammo; S->prev_kills = d.kills;
        S->prev_x = x; S->prev_y = y; S->have_prev = 1;
        S->since_decision = 0;
    }
    S->st.episode = S->episode;
    S->st.skill_cli = S->a.skill;
    S->st.doom = d;
    S->st.survival_tics = S->surv;
    S->st.ep_reward = S->ep_reward;
    S->st.ep_reward_intrinsic = S->ep_reward_intrinsic;
    S->st.ep = *gd_grader_stats();
    S->st.goal = S->goal;
    S->st.wander = S->wander.st;
    S->st.arm = gd_arm_name(S->a.arm);
    S->st.wander_arm = wander_arm_name(S->a.warm);
    S->st.learn_enabled = S->a.learn;
    S->st.dream_reason = gd_learner_dream_reason(S->L);
    {
        double el = now_s() - S->t0;
        S->tics_per_sec = el > 0 ? (double)S->total_tics / el : 0;
    }
    if (d.dead && S->surv > 10) { S->episodes_done_reason_dead++; sim_end_episode(S, "died"); }
    else if (d.gamestate == 1) { S->exits++; sim_end_episode(S, "level finished"); }
    else if (S->surv >= S->a.max_tics) sim_end_episode(S, "tic cap");
    else if (d.gamestate != 0 && S->surv > 35) sim_end_episode(S, "left level");
}

static void compose(gd_sim *S, gd_canvas_t *c, int scale)
{
    int dw = GD_VIEW_W * scale, dh = GD_VIEW_H * scale;
    if (S->a.m6.flags != 0u) {
        sensory_m6_render_obs_frame(&S->m6, gd_doom_pixels(), gd_doom_palette(), S->obs_rgb);
        gd_render_doom_pane_obs(c, dw, dh, S->obs_rgb);
    } else {
        gd_render_doom_pane(c, dw, dh);
    }
    gd_learner_status(S->L, &S->st);
    gd_render_panel(c, dw, 0, GD_PANEL_W, dh, &S->st, S->a.threads, S->a.wad, S->tics_per_sec);
}

static void parse(int argc, char **argv, gd_args *a)
{
    memset(a, 0, sizeof *a);
    a->wad = NULL; a->save_dir = "runs";
    a->arm = GD_ARM_M4; a->warm = WANDER_ARM_W4; a->warm_explicit = 0;
    a->curiosity_weight = 0.15f; a->temp = 1.0f; a->learn = 1;
    a->skill = 1; a->episodes = 10; a->scale = 1; a->tpa = 4; a->max_tics = 4200; /* default training episode: 2 minutes = 120 s * 35 Hz = 4200 tics (1050 steps at tpa 4) */ a->preview_at = 400; a->eval_tics = 1050; /* default dream eval: 30 s * 35 Hz = 1050 tics */
    a->eval_seeds = 4; a->eval_mode = GD_EVAL_GREEDY; a->eval_eps = 0.15f; a->eps_comp = 0.05f;
    m6_config_init_default(&a->m6);
#ifdef _WIN32
    a->threads = 8;
#else
    a->threads = 1;
#endif
    for (int i = 1; i < argc; i++) {
        const char *k = argv[i];
        int has = i + 1 < argc;
        if (!strcmp(k, "--wad") && has) { a->wad = argv[++i]; a->wad_explicit = 1; }
        else if (!strcmp(k, "--skill") && has) a->skill = atoi(argv[++i]);
        else if ((!strcmp(k, "--episodes") || !strcmp(k, "--max-episodes")) && has) a->episodes = atoi(argv[++i]);
        else if (!strcmp(k, "--scale") && has) a->scale = atoi(argv[++i]);
        else if (!strcmp(k, "--headless")) a->headless = 1;
        else if (!strcmp(k, "--save-dir") && has) a->save_dir = argv[++i];
        else if (!strcmp(k, "--threads") && has) a->threads = atoi(argv[++i]);
        else if (!strcmp(k, "--tics-per-action") && has) a->tpa = atoi(argv[++i]);
        else if (!strcmp(k, "--max-tics") && has) a->max_tics = atoi(argv[++i]);
        else if (!strcmp(k, "--ep-tics") && has) a->max_tics = atoi(argv[++i]);
        else if (!strcmp(k, "--eval-tics") && has) a->eval_tics = atoi(argv[++i]);
        else if (!strcmp(k, "--fast")) a->fast = 1;
        else if (!strcmp(k, "--preview") && has) a->preview = argv[++i];
        else if (!strcmp(k, "--preview-at") && has) a->preview_at = atoi(argv[++i]);
        else if (!strcmp(k, "--eval-seeds") && has) a->eval_seeds = atoi(argv[++i]);
        else if (!strcmp(k, "--eval-eps") && has) a->eval_eps = (float)atof(argv[++i]);
        else if (!strcmp(k, "--eps-comp") && has) a->eps_comp = (float)atof(argv[++i]);
        else if (!strcmp(k, "--eval-mode") && has) {
            const char *v = argv[++i];
            if (!strcmp(v, "greedy")) a->eval_mode = GD_EVAL_GREEDY;
            else if (!strcmp(v, "stochastic")) a->eval_mode = GD_EVAL_STOCHASTIC;
            else { fprintf(stderr, "--eval-mode must be greedy or stochastic\n"); exit(2); }
        }
        else if (!strcmp(k, "--arm") && has) {
            const char *v = argv[++i];
            if (!strcmp(v, "m0")) a->arm = GD_ARM_M0;
            else if (!strcmp(v, "m1")) a->arm = GD_ARM_M1;
            else if (!strcmp(v, "m2")) a->arm = GD_ARM_M2;
            else if (!strcmp(v, "m3")) a->arm = GD_ARM_M3;
            else if (!strcmp(v, "m4")) a->arm = GD_ARM_M4;
            else { fprintf(stderr, "--arm must be m0..m4\n"); exit(2); }
        }
        else if (!strcmp(k, "--wander") && has) {
            const char *v = argv[++i];
            a->warm_explicit = 1;
            if (!strcmp(v, "w0")) a->warm = WANDER_ARM_W0;
            else if (!strcmp(v, "w1")) a->warm = WANDER_ARM_W1;
            else if (!strcmp(v, "w2")) a->warm = WANDER_ARM_W2;
            else if (!strcmp(v, "w3")) a->warm = WANDER_ARM_W3;
            else if (!strcmp(v, "w4")) a->warm = WANDER_ARM_W4;
            else { fprintf(stderr, "--wander must be w0..w4\n"); exit(2); }
        }
        else if (!strcmp(k, "--curiosity-weight") && has) a->curiosity_weight = (float)atof(argv[++i]);
        else if (!strcmp(k, "--temp") && has) a->temp = (float)atof(argv[++i]);
        else if (!strcmp(k, "--no-learn")) a->learn = 0;
        else if (!strcmp(k, "--load-weights") && has) a->load_weights = argv[++i];
        else if (!strcmp(k, "--pickup-shaping")) a->pickup_shaping = 1;
        else if (!strcmp(k, "--sound-radar")) a->m6.flags |= M6_FLAG_SOUND_RADAR;
        else if (!strcmp(k, "--damage-obs")) a->m6.flags |= M6_FLAG_DAMAGE_OBS;
        else if (!strcmp(k, "--damage-shaping")) a->m6.flags |= M6_FLAG_DAMAGE_SHAPING;
        else if (!strcmp(k, "--ammo-obs")) a->m6.flags |= M6_FLAG_AMMO_OBS;
        else if (!strcmp(k, "--ammo-shaping")) a->m6.flags |= M6_FLAG_AMMO_SHAPING;
        else if (!strcmp(k, "--enemy-detect")) a->m6.flags |= M6_FLAG_ENEMY_DETECT;
        else if (!strcmp(k, "--combat-shaping")) a->m6.flags |= M6_FLAG_COMBAT_SHAPING;
        else if (!strcmp(k, "--sensory-all")) a->m6.flags |= M6_FLAGS_SENSORY_ALL;
        else if (!strcmp(k, "--radar-decay-tics") && has) a->m6.radar_decay_tics = atoi(argv[++i]);
        else { fprintf(stderr, "unknown or incomplete flag: %s\n", k); exit(2); }
    }
    if (!a->wad_explicit || !a->wad) a->wad = default_wad();
    if (!a->warm_explicit) {
        a->warm = (a->arm <= GD_ARM_M1) ? WANDER_ARM_W0 : WANDER_ARM_W4;
    }
    if (a->skill < 1) a->skill = 1;
    if (a->skill > 5) a->skill = 5;
    if (a->scale != 2) a->scale = 1;
    if (a->threads < 1) a->threads = 1;
    if (a->threads > GD_THREADS_MAX) a->threads = GD_THREADS_MAX;
    if (a->tpa < 1) a->tpa = 1;
    if (a->max_tics < 1) a->max_tics = 1;
    /* Refuse episode lengths whose decision count could not fit the per-episode trajectory buffer. */
    if ((a->max_tics + a->tpa - 1) / a->tpa > GD_MAX_EP_DECISIONS) {
        fprintf(stderr, "episode length %d tics exceeds the trajectory buffer (%d decision steps)\n", a->max_tics, GD_MAX_EP_DECISIONS);
        exit(2);
    }
    if (a->eval_tics < 1) a->eval_tics = 1;
    if (a->eval_seeds < 1) a->eval_seeds = 1;
    if (a->eval_seeds > GD_MAX_EVAL_SEEDS) a->eval_seeds = GD_MAX_EVAL_SEEDS;
    if (a->m6.radar_decay_tics < 1) a->m6.radar_decay_tics = 35;
    a->m6.obs_schema_version = (a->m6.flags != 0u) ? M6_OBS_SCHEMA_VERSION : 5u;
    if (a->preview) a->headless = 1;
#ifndef _WIN32
    a->headless = 1;
#endif
}

static int sim_init(gd_sim *S, gd_args *a)
{
    memset(S, 0, sizeof *S);
    S->a = *a;
    if (gd_doom_open(a->wad, a->skill) != 0) return -1;
    S->L = gd_learner_create(a->save_dir, a->threads, 20261219u);
    if (!S->L) return -1;
    gd_learner_configure(S->L, a->arm, a->warm, a->temp);
    gd_learner_set_m6_config(S->L, &a->m6);
    gd_learner_set_eps_comp(S->L, a->eps_comp);
    if (a->arm == GD_ARM_M4) gd_learner_set_eval(S->L, m5_eval_competency, S);
    if (a->load_weights) {
        if (gd_learner_load_weights(S->L, a->load_weights) != 0) {
            fprintf(stderr, "could not load weights from %s\n", a->load_weights);
            return -1;
        }
        S->st.loaded_weights = 1;
    }
    gd_learner_set_learn(S->L, a->learn);
    wander_init(&S->wander, a->warm, a->curiosity_weight);
    goal_init(&S->goal);
    sensory_m6_init(&S->m6, &a->m6);
    gd_learner_status(S->L, &S->st);
    snprintf(S->csv_path, sizeof S->csv_path, "%s/episodes.csv", a->save_dir);
    {
        char mpath[700];
        snprintf(mpath, sizeof mpath, "%s/manifest.json", a->save_dir);
        FILE *mf = fopen(mpath, "w");
        if (mf) {
            fprintf(mf,
                    "{\n"
                    "  \"project\": \"Project CARL M6 Sensory Expansion\",\n"
                    "  \"obs_schema_version\": %u,\n"
                    "  \"m6_flags\": \"0x%02x\",\n"
                    "  \"sound_radar\": %d,\n"
                    "  \"damage_obs\": %d,\n"
                    "  \"damage_shaping\": %d,\n"
                    "  \"ammo_obs\": %d,\n"
                    "  \"ammo_shaping\": %d,\n"
                    "  \"enemy_detect\": %d,\n"
                    "  \"combat_shaping\": %d,\n"
                    "  \"sensory_cfg_hash\": \"%016llx\",\n"
                    "  \"reward_cfg_hash\": \"%016llx\",\n"
                    "  \"arm\": \"%s\",\n"
                    "  \"wander_arm\": \"%s\",\n"
                    "  \"learn_enabled\": %d,\n"
                    "  \"ep_tics\": %d,\n"
                    "  \"eval_tics\": %d,\n"
                    "  \"eval_seeds\": %d,\n"
                    "  \"eval_mode\": \"%s\"\n"
                    "}\n",
                    (unsigned)a->m6.obs_schema_version, (unsigned)a->m6.flags,
                    (a->m6.flags & M6_FLAG_SOUND_RADAR) ? 1 : 0,
                    (a->m6.flags & M6_FLAG_DAMAGE_OBS) ? 1 : 0,
                    (a->m6.flags & M6_FLAG_DAMAGE_SHAPING) ? 1 : 0,
                    (a->m6.flags & M6_FLAG_AMMO_OBS) ? 1 : 0,
                    (a->m6.flags & M6_FLAG_AMMO_SHAPING) ? 1 : 0,
                    (a->m6.flags & M6_FLAG_ENEMY_DETECT) ? 1 : 0,
                    (a->m6.flags & M6_FLAG_COMBAT_SHAPING) ? 1 : 0,
                    (unsigned long long)m6_hash_sensory_config(&a->m6),
                    (unsigned long long)m6_hash_reward_config(&a->m6),
                    gd_arm_name(a->arm), wander_arm_name(a->warm),
                    a->learn, a->max_tics, a->eval_tics, a->eval_seeds,
                    eval_mode_name(a->eval_mode));
            fclose(mf);
        }
    }
    S->episode = 1;
    S->t0 = now_s();
    sim_start_episode(S);
    printf("Project CARL M6 (%s+%s, m6_flags=0x%02x, schema=v%u): wad %s, skill %d (%s), threads %d, episodes %d, learn %d, eval %s(%d seeds, eps_comp %.3f), cw %.2f, temp %.2f, Genesis params %lu\n",
           gd_arm_name(a->arm), wander_arm_name(a->warm), (unsigned)a->m6.flags, (unsigned)a->m6.obs_schema_version, a->wad, a->skill, skill_name(a->skill),
           a->threads, a->episodes, a->learn, eval_mode_name(a->eval_mode), a->eval_seeds, a->eps_comp,
           a->curiosity_weight, a->temp, (unsigned long)S->st.params);
    if (a->load_weights) printf("loaded weights: %s (digest %.16s)\n", a->load_weights, S->st.weights_digest);
    printf("episode length: %d tics (%d decision steps at %d tics per action), eval length: %d tics\n", a->max_tics, (a->max_tics + a->tpa - 1) / a->tpa, a->tpa, a->eval_tics);
    fflush(stdout);
    return 0;
}

static void summary(gd_sim *S)
{
    double el = now_s() - S->t0;
    int n = S->n_eps, k = n < 5 ? n : 5;
    float f = 0, l = 0;
    for (int i = 0; i < k; i++) { f += S->ep_rewards[i]; l += S->ep_rewards[n - 1 - i]; }
    gd_learner_status(S->L, &S->st);
    printf("--- summary ---\n");
    printf("episodes completed: %d (died %d, level finished %d)\n", S->finished, S->episodes_done_reason_dead, S->exits);
    printf("total tics: %ld, wall %.2f s, %.1f tics/s overall\n", S->total_tics, el, el > 0 ? S->total_tics / el : 0);
    printf("Genesis parameters: %lu\n", (unsigned long)S->st.params);
    if (k) printf("mean episode reward first %d: %.2f, last %d: %.2f\n", k, f / k, k, l / k);
    printf("dreams: %d, KEEP %d, ROLLBACK %d, ABORT %d, dream+eval time %.2f s\n",
           S->st.dreams, S->st.keeps, S->st.rollbacks, S->st.aborts, gd_learner_train_seconds(S->L));
    printf("last comp: ep %.2f (roll %.2f), eval parent %.2f, cand %.2f (d=%+.2f), digest mismatches %d\n",
           S->st.ep_comp, S->st.rolling_ep_comp, S->st.parent_eval_comp, S->st.cand_eval_comp,
           S->st.eval_delta, S->st.eval_digest_mismatches);
    printf("journal: %s -> %s (head %.16s)\n", gd_learner_journal_path(S->L),
           gd_learner_verify_journal(S->L) == 0 ? "VERIFIED" : "BROKEN", S->st.journal_head);
    printf("weights digest: %s\n", S->st.weights_digest);
    fflush(stdout);
}

static int run_headless(gd_sim *S)
{
    if (S->a.preview) {
        int scale = S->a.scale;
        for (int guard = 0; guard < 200000 && S->total_tics < S->a.preview_at && !S->done_all; guard++) sim_tic(S);
        gd_canvas_t c;
        c.w = GD_VIEW_W * scale + GD_PANEL_W; c.h = GD_VIEW_H * scale;
        c.px = calloc((size_t)c.w * c.h, 4);
        compose(S, &c, scale);
        int rc = write_png(S->a.preview, c.px, c.w, c.h);
        printf("preview written: %s (%dx%d)\n", S->a.preview, c.w, c.h);
        free(c.px);
        summary(S);
        return rc == 0 ? 0 : 1;
    }
    while (!S->done_all) sim_tic(S);
    summary(S);
    return 0;
}

#ifdef _WIN32
static gd_sim *g_sim;
static int g_scale;
static uint32_t *g_fb;
static BITMAPINFO g_bmi;
static int g_paused;

static void present(HWND h)
{
    gd_canvas_t c;
    int dw = GD_VIEW_W * g_scale, dh = GD_VIEW_H * g_scale;
    c.w = dw + GD_PANEL_W; c.h = dh; c.px = g_fb;
    compose(g_sim, &c, g_scale);
    InvalidateRect(h, NULL, FALSE);
}

static void resize_window(HWND h)
{
    RECT r = {0, 0, GD_VIEW_W * g_scale + GD_PANEL_W, GD_VIEW_H * g_scale};
    AdjustWindowRect(&r, (DWORD)GetWindowLongPtr(h, GWL_STYLE), FALSE);
    SetWindowPos(h, NULL, 0, 0, r.right - r.left, r.bottom - r.top, SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE);
    free(g_fb);
    g_fb = calloc((size_t)(GD_VIEW_W * g_scale + GD_PANEL_W) * GD_VIEW_H * g_scale, 4);
}

static LRESULT CALLBACK wndproc(HWND h, UINT m, WPARAM w, LPARAM l)
{
    switch (m) {
    case WM_MOUSEACTIVATE: return MA_NOACTIVATE;
    case WM_KEYDOWN:
        if (w == '1') { g_scale = 1; resize_window(h); }
        else if (w == '2') { g_scale = 2; resize_window(h); }
        else if (w == VK_SPACE) g_paused = !g_paused;
        else if (w == VK_ESCAPE) DestroyWindow(h);
        return 0;
    case WM_PAINT: {
        PAINTSTRUCT ps; HDC dc = BeginPaint(h, &ps);
        int cw = GD_VIEW_W * g_scale + GD_PANEL_W, ch = GD_VIEW_H * g_scale;
        g_bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
        g_bmi.bmiHeader.biWidth = cw; g_bmi.bmiHeader.biHeight = -ch;
        g_bmi.bmiHeader.biPlanes = 1; g_bmi.bmiHeader.biBitCount = 32; g_bmi.bmiHeader.biCompression = BI_RGB;
        StretchDIBits(dc, 0, 0, cw, ch, 0, 0, cw, ch, g_fb, &g_bmi, DIB_RGB_COLORS, SRCCOPY);
        EndPaint(h, &ps);
        return 0;
    }
    case WM_DESTROY: PostQuitMessage(0); return 0;
    }
    return DefWindowProc(h, m, w, l);
}

static int run_window(gd_sim *S)
{
    WNDCLASS wc; memset(&wc, 0, sizeof wc);
    wc.lpfnWndProc = wndproc; wc.hInstance = GetModuleHandle(NULL);
    wc.lpszClassName = "GenesisDoomWnd"; wc.hCursor = LoadCursor(NULL, IDC_ARROW);
    wc.hbrBackground = (HBRUSH)GetStockObject(BLACK_BRUSH);
    RegisterClass(&wc);
    g_sim = S; g_scale = S->a.scale;
    HWND h = CreateWindowEx(WS_EX_NOACTIVATE, wc.lpszClassName, "Project CARL M6 Sensory Expansion - Mjolnir Genesis + PCHIE",
                            WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX,
                            CW_USEDEFAULT, CW_USEDEFAULT, 100, 100, NULL, NULL, wc.hInstance, NULL);
    resize_window(h);
    ShowWindow(h, SW_SHOWNOACTIVATE);
    double next = now_s();
    for (;;) {
        MSG msg;
        while (PeekMessage(&msg, NULL, 0, 0, PM_REMOVE)) {
            if (msg.message == WM_QUIT) goto out;
            TranslateMessage(&msg); DispatchMessage(&msg);
        }
        if (!g_paused && !S->done_all) {
            double t = now_s();
            if (S->a.fast) { for (int i = 0; i < 8; i++) sim_tic(S); }
            else if (t >= next) { sim_tic(S); next += 1.0 / 35.0; if (next < t - 0.2) next = t; }
        }
        present(h);
        if (S->done_all) { DestroyWindow(h); goto out; }
        sleep_ms(S->a.fast ? 1 : 5);
    }
out:
    summary(S);
    return 0;
}
#endif

int main(int argc, char **argv)
{
    gd_args a; gd_sim S;
    parse(argc, argv, &a);
    if (sim_init(&S, &a) != 0) return 1;
    int rc;
#ifdef _WIN32
    rc = a.headless ? run_headless(&S) : run_window(&S);
#else
    rc = run_headless(&S);
#endif
    gd_learner_free(S.L);
    gd_doom_close();
    return rc;
}
