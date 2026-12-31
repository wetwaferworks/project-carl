/* main.c - Project Marine M5 trainer/viewer on Mjolnir Genesis. */
#include "genesis_doom.h"
#include "handhold.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <math.h>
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
    /* M7 options (all OFF by default; all-OFF leaves M7 scoring and logging off) */
    int m7_intrinsic_recal;  /* --m7-intrinsic-recal */
    int m7_heldout_eval;     /* --m7-heldout-eval */
    int heldout_seeds;       /* --heldout-seeds N (default 4) */
    int m7_persist_counter;  /* --m7-persist-counter */
    const char *hh_record;   /* --handhold-record <path> */
    const char *hh_train;    /* --handhold-train <path> */
    const char *hh_watch;    /* --handhold-watch <path>: watch each demo episode, then dream on it */
    int episodes_explicit;   /* --episodes/--max-episodes was given on the command line */
    float hh_mix;            /* --handhold-mix (default 0.25) */
    int hh_loaded_steps, hh_loaded_eps;
    /* M8 */
    float dream_lr;          /* --dream-lr (default 0.02) */
    float intrinsic_mult;    /* --intrinsic-mult (default 1.0) */
    int keycard_shaping;     /* --keycard-shaping (default ON) */
    int wall_awareness;      /* --wall-awareness (default ON) */
    /* M8 extended dream research (OFF unless given; OFF keeps baseline output byte-identical) */
    int xd_on;
    int xd_chrono;
    double xd_coverage;
    int xd_coverage_set;
    int xd_target_ms;
    int xd_target_set;
    int xd_opt_steps;
    int xd_archive;
    const char *xd_mode;
    /* M8-P1 */
    int action_mask_9;
    int elig_mask_adv;
    int noise_floor_pass;
} gd_args;

/* M7 held-out seed band: domain-separated high band 0xC7E10000 + i (3,353,673,728 + i).
 * Training seeds are the episode numbers (1, 2, 3, ...) and dream-gate seeds are
 * 9001..9016, so the bands cannot meet unless a campaign ran billions of episodes. */
#define M7_HELDOUT_SEED_BASE 0xC7E10000u
#define M7_MAX_HELDOUT_SEEDS 16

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
    /* M8 pixel-only keycard slots: 0 blue, 1 yellow, 2 red */
    int key_seen[3];          /* slot observed LIT at least once this episode */
    long keycard_pickups;
    int pixel_keys;           /* slots currently lit (last readable frame) */
    float keycard_pending;
    double keycard_bonus_ep;
    /* M8 wall awareness per-episode shaping sums */
    double wall_pen_ep, wall_escape_ep;
} dir_telemetry_t;

/* M7 per-episode telemetry */
typedef struct m7_state {
    int resumed;             /* 1 if this process resumed from run_state.txt */
    int episodes_before;     /* cumulative episodes completed before this process */
    float legacy_intrinsic;  /* legacy capped intrinsic total of the current episode */
    float raw_intrinsic;     /* uncapped intrinsic total of the current episode */
    int heldout_valid;
    int heldout_n;
    float heldout_parent, heldout_cand, heldout_delta;
    uint64_t heldout_digest;
    uint32_t heldout_seed0;
    int heldout_overlap;     /* held-out seeds colliding with training/gate seeds (must be 0) */
    int cum_dreams, cum_keeps, cum_rollbacks;
} m7_state_t;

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
    m7_state_t m7;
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
static float gd_eval_competency_seeds(gd_sim *S, gd_learner_t *L, const void *model_handle,
                                      const uint32_t *seeds, int n_seeds,
                                      uint64_t *out_digests, int max_digests, int *out_n_digests)
{
    const int eval_tics = S->a.eval_tics;
    double total_comp = 0.0;
    int n_dig = 0;

    for (int s = 0; s < n_seeds; s++) {
        uint32_t seed = seeds[s];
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

/* M5.1 dream-gate evaluation on the fixed seeds 9001..9001+n-1 (unchanged). */
static float m5_eval_competency(void *ctx, gd_learner_t *L, const void *model_handle,
                                 uint64_t *out_digests, int max_digests, int *out_n_digests)
{
    gd_sim *S = (gd_sim *)ctx;
    int n_seeds = S->a.eval_seeds;
    uint32_t seeds[GD_MAX_EVAL_SEEDS];
    if (n_seeds < 1) n_seeds = 1;
    if (n_seeds > GD_MAX_EVAL_SEEDS) n_seeds = GD_MAX_EVAL_SEEDS;
    for (int s = 0; s < n_seeds; s++) seeds[s] = 9001u + (uint32_t)s;
    return gd_eval_competency_seeds(S, L, model_handle, seeds, n_seeds, out_digests, max_digests, out_n_digests);
}

static uint32_t m7_heldout_seed(int i) { return M7_HELDOUT_SEED_BASE + (uint32_t)i; }

/* 1 if a held-out seed equals any training seed (episode numbers) or dream-gate seed. */
static int m7_seed_collides(uint32_t seed, uint32_t max_episode)
{
    if (seed >= 1u && seed <= max_episode) return 1;
    if (seed >= 9001u && seed < 9001u + (uint32_t)GD_MAX_EVAL_SEEDS) return 1;
    return 0;
}

/* M7 #6: evaluate parent and tested candidate on the disjoint held-out seed band. */
static void m7_heldout_eval(void *ctx, gd_learner_t *L, const void *parent_model,
                            const void *cand_model, int accepted)
{
    gd_sim *S = (gd_sim *)ctx;
    int n = S->a.heldout_seeds;
    uint32_t seeds[M7_MAX_HELDOUT_SEEDS];
    uint64_t pd[M7_MAX_HELDOUT_SEEDS], cd[M7_MAX_HELDOUT_SEEDS];
    int pn = 0, cn = 0;
    uint64_t h = 14695981039346656037ULL;
    (void)accepted;
    if (n < 1) n = 1;
    if (n > M7_MAX_HELDOUT_SEEDS) n = M7_MAX_HELDOUT_SEEDS;
    S->m7.heldout_overlap = 0;
    for (int i = 0; i < n; i++) {
        seeds[i] = m7_heldout_seed(i);
        if (m7_seed_collides(seeds[i], (uint32_t)S->episode)) S->m7.heldout_overlap++;
    }
    S->m7.heldout_parent = gd_eval_competency_seeds(S, L, parent_model, seeds, n, pd, M7_MAX_HELDOUT_SEEDS, &pn);
    S->m7.heldout_cand = gd_eval_competency_seeds(S, L, cand_model, seeds, n, cd, M7_MAX_HELDOUT_SEEDS, &cn);
    S->m7.heldout_delta = S->m7.heldout_cand - S->m7.heldout_parent;
    for (int i = 0; i < pn; i++) h = m6_fnv1a_bytes(h, &pd[i], sizeof pd[i]);
    for (int i = 0; i < cn; i++) h = m6_fnv1a_bytes(h, &cd[i], sizeof cd[i]);
    S->m7.heldout_digest = h;
    S->m7.heldout_n = n;
    S->m7.heldout_seed0 = seeds[0];
    S->m7.heldout_valid = 1;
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
    S->m7.heldout_valid = 0;
    S->m7.legacy_intrinsic = 0.0f;
    S->m7.raw_intrinsic = 0.0f;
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

/* M8 --keycard-shaping: pixel-only status-bar key slots. +5.00 shaping reward the first
 * time each slot (blue, yellow, red) turns LIT in an episode; never re-awarded. */
#define KEYCARD_BONUS 5.00f
static void keycard_shaping_tic(gd_sim *S)
{
    dir_telemetry_t *D = &S->dir;
    int slots[3];
    if (!pixel_hud_read_keys(gd_doom_pixels(), gd_doom_palette(), slots)) return; /* UNKNOWN frame */
    int lit = 0;
    for (int k = 0; k < 3; k++) {
        if (slots[k] == PIXEL_KEY_LIT) {
            lit++;
            if (!D->key_seen[k]) {
                D->key_seen[k] = 1;
                D->keycard_pickups++;
                if (S->a.keycard_shaping) {
                    D->keycard_pending += KEYCARD_BONUS;
                    D->keycard_bonus_ep += KEYCARD_BONUS;
                }
            }
        }
    }
    D->pixel_keys = lit;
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

static int m7_any(const gd_args *a)
{
    return a->m7_intrinsic_recal || a->m7_heldout_eval || a->m7_persist_counter;
}

/* ---- M7 #7 persistent run state (atomic .tmp + rename) ---- */
#ifdef _WIN32
static int m7_replace(const char *tmp, const char *dst)
{
    return MoveFileExA(tmp, dst, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) ? 0 : -1;
}
#else
static int m7_replace(const char *tmp, const char *dst) { return rename(tmp, dst); }
#endif

typedef struct m7_run_state {
    int next_episode, total_dreams, total_keeps, total_rollbacks, total_aborts;
    int episodes_completed, ep_comp_count;
    uint32_t seed_cursor;
    float rolling_ep_comp;
    char last_weight_sha256[128];
} m7_run_state_t;

static int m7_read_run_state(const char *save_dir, m7_run_state_t *rs)
{
    char path[760];
    char line[256];
    FILE *f;
    int have_next = 0;
    snprintf(path, sizeof path, "%s/run_state.txt", save_dir);
    f = fopen(path, "r");
    if (!f) return 0;
    memset(rs, 0, sizeof *rs);
    while (fgets(line, sizeof line, f)) {
        char key[64], val[128];
        if (sscanf(line, "%63[^=]=%127s", key, val) != 2) continue;
        if (!strcmp(key, "next_episode")) { rs->next_episode = atoi(val); have_next = 1; }
        else if (!strcmp(key, "total_dreams")) rs->total_dreams = atoi(val);
        else if (!strcmp(key, "total_keeps")) rs->total_keeps = atoi(val);
        else if (!strcmp(key, "total_rollbacks")) rs->total_rollbacks = atoi(val);
        else if (!strcmp(key, "total_aborts")) rs->total_aborts = atoi(val);
        else if (!strcmp(key, "episodes_completed")) rs->episodes_completed = atoi(val);
        else if (!strcmp(key, "seed_cursor")) rs->seed_cursor = (uint32_t)strtoul(val, NULL, 10);
        else if (!strcmp(key, "ep_comp_count")) rs->ep_comp_count = atoi(val);
        else if (!strcmp(key, "rolling_ep_comp")) rs->rolling_ep_comp = (float)atof(val);
        else if (!strcmp(key, "last_weight_sha256")) snprintf(rs->last_weight_sha256, sizeof rs->last_weight_sha256, "%s", val);
    }
    fclose(f);
    return (have_next && rs->next_episode >= 1) ? 1 : -1;
}

static void m7_write_run_state(gd_sim *S)
{
    char path[760], tmp[800];
    FILE *f;
    float roll = 0.0f; int cnt = 0;
    if (!S->a.m7_persist_counter) return;
    gd_learner_status(S->L, &S->st);
    gd_learner_get_rolling(S->L, &roll, &cnt);
    snprintf(path, sizeof path, "%s/run_state.txt", S->a.save_dir);
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    f = fopen(tmp, "w");
    if (!f) return;
    fprintf(f, "version=m7\n");
    fprintf(f, "next_episode=%d\n", S->episode);
    fprintf(f, "seed_cursor=%u\n", (unsigned)S->episode);
    fprintf(f, "episodes_completed=%d\n", S->episode - 1);
    fprintf(f, "total_dreams=%d\n", S->st.dreams);
    fprintf(f, "total_keeps=%d\n", S->st.keeps);
    fprintf(f, "total_rollbacks=%d\n", S->st.rollbacks);
    fprintf(f, "total_aborts=%d\n", S->st.aborts);
    fprintf(f, "rolling_ep_comp=%.6f\n", (double)roll);
    fprintf(f, "ep_comp_count=%d\n", cnt);
    fprintf(f, "last_weight_sha256=%s\n", S->st.weights_digest);
    fflush(f);
    fclose(f);
    m7_replace(tmp, path);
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
    if (sz == 0) {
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
                   "pickup_shaping,pickup_events,reward_pickup_shaping");
        fprintf(f, ",dream_lr,weight_delta_l2,intrinsic_mult,keycard_shaping,pixel_keys,keycard_pickups,reward_keycard_shaping,"
                   "wall_awareness,wall_stare_tics,wall_stare_pen,wall_escape_bonus");
        if (S->a.hh_train)
            fprintf(f, ",handhold_review_steps,handhold_review_windows");
        if (S->a.hh_train || m7_any(&S->a))
            fprintf(f, ",pchie_stability,pchie_coverage,pchie_mood,pchie_affect,idx_conf,idx_agree,idx_reward,idx_calm,pchie_top1,pchie_top1_p,pchie_top2,pchie_top2_p,pchie_top3,pchie_top3_p");
        if (S->a.hh_train)
            fprintf(f, ",handhold_active,handhold_demo_steps_loaded,handhold_batch_samples");
        if (m7_any(&S->a))
            fprintf(f, ",m7_intrinsic_recal,reward_intrinsic_legacy,reward_intrinsic_uncapped,"
                       "m7_heldout_eval,heldout_seeds,heldout_seed_first,heldout_parent_comp,"
                       "heldout_eval_comp,heldout_eval_delta,heldout_eval_digest,heldout_seed_overlap,"
                       "m7_persist_counter,cum_dreams,cum_keeps,cum_rollbacks");
        if (S->a.xd_on)
            fprintf(f, ",dream_mode,dream_chronological,dream_target_ms,dream_elapsed_ms,dream_prep_ms,dream_opt_ms,dream_eval_ms,"
                       "experience_steps_total,buffer_steps_total,experience_steps_reviewed,experience_unique_steps_reviewed,"
                       "experience_coverage_pct,dream_windows_processed,dream_passes_completed,optimizer_steps,train_n,val_n,"
                       "dream_lr_used,gradient_l2,weight_delta_l2_dream,val_loss_start_dream,val_loss_cand_dream,"
                       "parent_eval_comp_dream,cand_eval_comp_dream,heldout_parent_comp_dream,heldout_eval_comp_dream,"
                       "candidate_sha256,parent_sha256,committed_weights_sha256,dream_outcome_ext,rollback_reason,"
                       "repeat_rejected_candidate,rollback_restored,"
                       "action_mask_9,elig_mask_adv,elig_rule_version,elig_count,elig_total,elig_frac,elig_weight_mean,elig_weight_sum,"
                       "train_batch_hash,train_batch_ret_mean,"
                       "train_l128_before,train_l128_after,train_l9_before,train_l9_after,"
                       "train_p_valid_before,train_p_valid_after,train_neg_ln_pvalid_before,train_neg_ln_pvalid_after,"
                       "val_l128_before,val_l128_after,val_l9_before,val_l9_after,"
                       "val_p_valid_before,val_p_valid_after,val_neg_ln_pvalid_before,val_neg_ln_pvalid_after,decomp_max_abs_err,"
                       "argmax_flip_rate,kl9_mean,parent_margin_mean,parent_margin_p10,parent_margin_median,cand_margin_mean,p_valid_mean");
        fprintf(f, "\n");
    }
    fprintf(f, "%d,%s,%d,%u,%d,%d,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.1f,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,%s,%s,%.6f,%.6f,%s,%s,"
               "%s,%s,%s,%u,%u,%u,%u,%s,%.4f,%.4f,%.4f,%u,%u,%u,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%d,"
               "0x%x,%u,%016llx,%016llx,"
               "%u,%.4f,%.4f,%u,%016llx,"
               "%u,%u,%u,%.4f,%.2f,%.4f,"
               "%u,%u,%d,%u,%u,%d,%.4f,"
               "%u,%u,%u,%u,%u,%.4f,"
               "%.4f,%.2f,%.4f,%.4f,%ld,%ld,%d,%ld,%.4f",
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
    fprintf(f, ",%.6f,%.6f,%.4f,%d,%d,%ld,%.2f,%d,%ld,%.4f,%.4f",
            (double)gd_learner_dream_lr(S->L), gd_learner_weight_delta_l2(S->L), (double)S->a.intrinsic_mult,
            S->a.keycard_shaping, S->dir.pixel_keys, S->dir.keycard_pickups, S->dir.keycard_bonus_ep,
            S->a.wall_awareness, S->m6.ws_stare_tics, S->dir.wall_pen_ep, S->dir.wall_escape_ep);
    if (S->a.hh_train)
        fprintf(f, ",%ld,%d", gd_learner_handhold_review_steps(S->L), gd_learner_handhold_review_windows(S->L));
    if (S->a.hh_train || m7_any(&S->a)) {
        int top[3] = {-1, -1, -1};
        int used[34]; memset(used, 0, sizeof used);
        for (int k = 0; k < 3; k++) {
            int best = -1;
            for (int i = 0; i < 34; i++) if (!used[i] && (best < 0 || S->st.probe_abs[i] > S->st.probe_abs[best])) best = i;
            if (best < 0 || S->st.probe_abs[best] <= 0.0) break;
            used[best] = 1; top[k] = best;
        }
        fprintf(f, ",%.4f,%.4f,%d,%s", (double)S->st.stability, S->st.probe_coverage, S->st.probe_top,
                S->st.affect ? S->st.affect : "-");
        fprintf(f, ",%.4f,%.4f,%.4f,%.4f", (double)S->st.idx_conf, (double)S->st.idx_agree,
                (double)S->st.idx_reward, (double)S->st.idx_calm);
        for (int k = 0; k < 3; k++) {
            if (top[k] >= 0) fprintf(f, ",%d,%.4f", top[k], S->st.probe_abs[top[k]]);
            else fprintf(f, ",,");
        }
    }
    if (S->a.hh_train)
        fprintf(f, ",%d,%d,%ld", 1, S->a.hh_loaded_steps, gd_learner_handhold_batch_samples(S->L));
    if (m7_any(&S->a)) {
        fprintf(f, ",%d,%.3f,%.3f,%d", S->a.m7_intrinsic_recal,
                S->a.m7_intrinsic_recal ? (double)S->m7.legacy_intrinsic : (double)S->ep_reward_intrinsic,
                S->a.m7_intrinsic_recal ? (double)S->m7.raw_intrinsic : (double)S->ep_reward_intrinsic,
                S->a.m7_heldout_eval);
        if (S->a.m7_heldout_eval && S->m7.heldout_valid)
            fprintf(f, ",%d,%u,%.3f,%.3f,%.3f,%016llx,%d",
                    S->m7.heldout_n, (unsigned)S->m7.heldout_seed0, (double)S->m7.heldout_parent,
                    (double)S->m7.heldout_cand, (double)S->m7.heldout_delta,
                    (unsigned long long)S->m7.heldout_digest, S->m7.heldout_overlap);
        else
            fprintf(f, ",%d,,,,,%s,", S->a.m7_heldout_eval ? S->a.heldout_seeds : 0, "");
        fprintf(f, ",%d,%d,%d,%d", S->a.m7_persist_counter, S->st.dreams, S->st.keeps, S->st.rollbacks);
    }
    if (S->a.xd_on) {
        const gd_dream_telemetry_t *T = gd_learner_dream_telemetry(S->L);
        int hv = S->a.m7_heldout_eval && S->m7.heldout_valid;
        fprintf(f, ",%s,%d,%d,%.1f,%.1f,%.1f,%.1f,%ld,%ld,%ld,%ld,%.3f,%d,%d,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.3f,%.3f,",
                S->a.xd_mode ? S->a.xd_mode : (S->a.xd_chrono ? "coverage" : "telemetry"),
                T->chronological, T->dream_target_ms, T->dream_elapsed_ms, T->dream_prep_ms, T->dream_opt_ms, T->dream_eval_ms,
                T->experience_steps_total, T->buffer_steps_total, T->experience_steps_reviewed, T->experience_unique_steps_reviewed,
                T->experience_coverage_pct, T->dream_windows_processed, T->dream_passes_completed, T->optimizer_steps,
                T->train_n, T->val_n, (double)T->dream_lr, T->gradient_l2, T->weight_delta_l2,
                (double)T->val_loss_start, (double)T->val_loss_cand, (double)T->parent_eval_comp, (double)T->cand_eval_comp);
        if (hv) fprintf(f, "%.3f,%.3f,", (double)S->m7.heldout_parent, (double)S->m7.heldout_cand);
        else fprintf(f, ",,");
        fprintf(f, "%s,%s,%s,%s,%s,%d,%d,"
                   "%d,%d,%s,%d,%d,%.6f,%.6f,%.6f,%016llx,%.6f,"
                   "%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,"
                   "%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.3e,"
                   "%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f",
                T->candidate_sha256[0] ? T->candidate_sha256 : "-",
                T->parent_sha256[0] ? T->parent_sha256 : "-",
                T->committed_weights_sha256[0] ? T->committed_weights_sha256 : "-",
                T->dream_outcome ? T->dream_outcome : "-", T->rollback_reason,
                T->repeat_rejected, T->rollback_restored,
                T->action_mask_9, T->elig_mask_adv,
                T->elig_rule_version[0] ? T->elig_rule_version : "-",
                T->elig_count, T->elig_total, T->elig_frac, T->elig_weight_mean, T->elig_weight_sum,
                (unsigned long long)T->train_batch_hash, T->train_batch_ret_mean,
                T->train_l128_before, T->train_l128_after, T->train_l9_before, T->train_l9_after,
                T->train_p_valid_before, T->train_p_valid_after, T->train_neg_ln_pvalid_before, T->train_neg_ln_pvalid_after,
                T->val_l128_before, T->val_l128_after, T->val_l9_before, T->val_l9_after,
                T->val_p_valid_before, T->val_p_valid_after, T->val_neg_ln_pvalid_before, T->val_neg_ln_pvalid_after,
                T->decomp_max_abs_err,
                T->argmax_flip_rate, T->kl9_mean, T->parent_margin_mean, T->parent_margin_p10,
                T->parent_margin_median, T->cand_margin_mean, T->p_valid_mean);
    }
    fprintf(f, "\n");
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
    if (S->a.m7_intrinsic_recal) {
        S->m7.legacy_intrinsic = S->wander.legacy_reward_sum;
        S->m7.raw_intrinsic = S->wander.raw_reward_sum;
    }
    gd_learner_dream(S->L, &S->st, S->ep_reward, ep_comp);
    gd_learner_status(S->L, &S->st);
    csv_write(S, why);
    printf("episode %d: %s after %d tics, kills %d/%d, hp %d, areas %d, ep_comp %.2f (roll %.2f), rew %.2f (intr %.2f), goals C%u/E%u/A%u | dream %d %s (%s) eval %.2f->%.2f (d=%+.2f) [K %d RB %d]\n",
           S->episode, why, S->surv, d.kills, d.totalkills, d.health, S->st.ep.unique_areas,
           S->st.ep_comp, S->st.rolling_ep_comp, S->ep_reward, S->ep_reward_intrinsic,
           (unsigned)S->goal.goals_completed, (unsigned)S->goal.goals_expired, (unsigned)S->goal.goals_abandoned,
           S->st.dreams, S->st.last_outcome, gd_learner_dream_reason(S->L),
           S->st.parent_eval_comp, S->st.cand_eval_comp, S->st.eval_delta,
           S->st.keeps, S->st.rollbacks);
    if (S->a.m7_intrinsic_recal)
        printf("  m7 intrinsic: recal %.3f (legacy capped %.3f, uncapped %.3f)\n",
               (double)S->ep_reward_intrinsic, (double)S->m7.legacy_intrinsic, (double)S->m7.raw_intrinsic);
    if (S->a.m7_heldout_eval && S->m7.heldout_valid)
        printf("  m7 held-out (%d seeds from %u): parent %.2f cand %.2f delta %+.2f digest %016llx overlap %d\n",
               S->m7.heldout_n, (unsigned)S->m7.heldout_seed0, (double)S->m7.heldout_parent,
               (double)S->m7.heldout_cand, (double)S->m7.heldout_delta,
               (unsigned long long)S->m7.heldout_digest, S->m7.heldout_overlap);
    fflush(stdout);
    S->episode++;
    m7_write_run_state(S);
    if (S->a.m7_persist_counter) {
        /* --max-episodes is the cumulative target across restarts */
        if (S->a.episodes > 0 && S->episode > S->a.episodes) { S->done_all = 1; return; }
    } else if (S->a.episodes > 0 && S->finished >= S->a.episodes) { S->done_all = 1; return; }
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
        keycard_shaping_tic(S);
        sensory_m6_set_controls(&S->m6,
                                S->action == GD_FORWARD || S->action == GD_BACK ||
                                S->action == GD_STRAFE_L || S->action == GD_STRAFE_R,
                                S->action == GD_TURN_L || S->action == GD_TURN_R,
                                S->action == GD_USE);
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
        /* M8 shaping (training reward only; ep_comp / eval_comp untouched) */
        r_ext += S->dir.keycard_pending;
        S->dir.keycard_pending = 0.0f;
        {
            float wd = sensory_m6_wall_decision(&S->m6, fdiff);
            r_ext += wd;
            if (wd < 0.0f) S->dir.wall_pen_ep += wd; else S->dir.wall_escape_ep += wd;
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
        /* M7: goal layer keeps receiving the legacy capped intrinsic step so goal
         * decisions (and therefore ep_comp) stay identical to M6. */
        float r_intr_goal = S->a.m7_intrinsic_recal ? wander_last_legacy_step(&S->wander) : r_intr;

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
            go.step_reward = r_ext + r_intr_goal;
            goal_done = goal_update(&S->goal, &go);
        }

        r_intr *= S->a.intrinsic_mult; /* M8 --intrinsic-mult: scales curiosity reward only */
        float r_tot = r_ext + r_intr;
        int terminal = (d.dead && S->surv > 10) || (d.gamestate == 1) || (S->surv >= S->a.max_tics);
        gd_learner_record_full(S->L, S->last_tok, S->action, S->goal.goal_id,
                               S->st.confidence, r_tot, goal_done, terminal);
        if (S->a.m7_intrinsic_recal)
            gd_learner_set_last_legacy_reward(S->L, r_ext + r_intr_goal);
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
    int oy = (c->h - dh) / 2;   /* M8: Doom viewport vertically centered in the left pane */
    if (oy < 0) oy = 0;
    for (int i = 0; i < c->w * c->h; i++) c->px[i] = 0x0B0E14u;
    if (S->a.m6.flags != 0u) {
        sensory_m6_render_obs_frame(&S->m6, gd_doom_pixels(), gd_doom_palette(), S->obs_rgb);
        gd_render_doom_pane_obs(c, dw, dh, S->obs_rgb);
    } else {
        gd_render_doom_pane(c, dw, dh);
    }
    if (oy > 0) {
        for (int y = dh - 1; y >= 0; y--)
            memmove(&c->px[(y + oy) * c->w], &c->px[y * c->w], (size_t)dw * sizeof(uint32_t));
        for (int y = 0; y < oy; y++) for (int x = 0; x < dw; x++) c->px[y * c->w + x] = 0x0B0E14u;
        for (int y = oy + dh; y < c->h; y++) for (int x = 0; x < dw; x++) c->px[y * c->w + x] = 0x0B0E14u;
    }
    gd_learner_status(S->L, &S->st);
    gd_render_panel(c, dw, 0, GD_PANEL_W, c->h, &S->st, S->a.threads, S->a.wad, S->tics_per_sec);
    gd_render_mood_panel(c, dw + GD_PANEL_W, 0, GD_MOOD_W, c->h, &S->st);
}

static void parse(int argc, char **argv, gd_args *a)
{
    memset(a, 0, sizeof *a);
    a->wad = NULL; a->save_dir = "runs";
    a->arm = GD_ARM_M4; a->warm = WANDER_ARM_W4; a->warm_explicit = 0;
    a->curiosity_weight = 0.15f; a->temp = 1.0f; a->learn = 1;
    a->skill = 1; a->episodes = 10; a->scale = 1; a->tpa = 4; a->max_tics = 4200; /* default training episode: 2 minutes = 120 s * 35 Hz = 4200 tics (1050 steps at tpa 4) */ a->preview_at = 400; a->eval_tics = 1050; /* default dream eval: 30 s * 35 Hz = 1050 tics */
    a->hh_mix = 0.25f;
    a->dream_lr = 0.02f; a->intrinsic_mult = 1.0f; a->keycard_shaping = 1; a->wall_awareness = 1;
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
        else if ((!strcmp(k, "--episodes") || !strcmp(k, "--max-episodes")) && has) { a->episodes = atoi(argv[++i]); a->episodes_explicit = 1; }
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
        else if (!strcmp(k, "--dream-lr")) {
            if (!has) {
                fprintf(stderr, "error: --dream-lr requires a finite float value >= 0.0\n");
                exit(2);
            }
            const char *arg = argv[++i];
            char *end = NULL;
            errno = 0;
            float v = strtof(arg, &end);
            if (!arg[0] || end == arg || *end != '\0' || errno == ERANGE || !isfinite(v) || v < 0.0f) {
                fprintf(stderr, "error: invalid --dream-lr '%s' (must be finite float >= 0.0)\n", arg);
                exit(2);
            }
            a->dream_lr = v;
        }
        else if (!strcmp(k, "--action-mask-9")) a->action_mask_9 = 1;
        else if (!strcmp(k, "--elig-mask-adv")) a->elig_mask_adv = 1;
        else if (!strcmp(k, "--noise-floor-pass")) a->noise_floor_pass = 1;
        else if (!strcmp(k, "--intrinsic-mult") && has) a->intrinsic_mult = (float)atof(argv[++i]);
        else if (!strcmp(k, "--keycard-shaping")) a->keycard_shaping = 1;
        else if (!strcmp(k, "--no-keycard-shaping")) a->keycard_shaping = 0;
        else if (!strcmp(k, "--wall-awareness")) a->wall_awareness = 1;
        else if (!strcmp(k, "--no-wall-awareness")) a->wall_awareness = 0;
        else if (!strcmp(k, "--load-weights") && has) a->load_weights = argv[++i];
        else if (!strcmp(k, "--pickup-shaping")) a->pickup_shaping = 1;
        else if (!strcmp(k, "--m7-intrinsic-recal")) a->m7_intrinsic_recal = 1;
        else if (!strcmp(k, "--m7-heldout-eval")) a->m7_heldout_eval = 1;
        else if (!strcmp(k, "--heldout-seeds") && has) a->heldout_seeds = atoi(argv[++i]);
        else if (!strcmp(k, "--m7-persist-counter")) a->m7_persist_counter = 1;
        else if (!strcmp(k, "--handhold-record") && has) a->hh_record = argv[++i];
        else if (!strcmp(k, "--handhold-train") && has) a->hh_train = argv[++i];
        else if (!strcmp(k, "--handhold-watch") && has) a->hh_watch = argv[++i];
        else if (!strcmp(k, "--handhold-mix") && has) a->hh_mix = (float)atof(argv[++i]);
        else if (!strcmp(k, "--m7-all")) { a->m7_intrinsic_recal = 1; a->m7_heldout_eval = 1; a->m7_persist_counter = 1; }
        else if (!strcmp(k, "--sound-radar")) a->m6.flags |= M6_FLAG_SOUND_RADAR;
        else if (!strcmp(k, "--damage-obs")) a->m6.flags |= M6_FLAG_DAMAGE_OBS;
        else if (!strcmp(k, "--damage-shaping")) a->m6.flags |= M6_FLAG_DAMAGE_SHAPING;
        else if (!strcmp(k, "--ammo-obs")) a->m6.flags |= M6_FLAG_AMMO_OBS;
        else if (!strcmp(k, "--ammo-shaping")) a->m6.flags |= M6_FLAG_AMMO_SHAPING;
        else if (!strcmp(k, "--enemy-detect")) a->m6.flags |= M6_FLAG_ENEMY_DETECT;
        else if (!strcmp(k, "--combat-shaping")) a->m6.flags |= M6_FLAG_COMBAT_SHAPING;
        else if (!strcmp(k, "--sensory-all")) a->m6.flags |= M6_FLAGS_SENSORY_ALL;
        else if (!strcmp(k, "--radar-decay-tics") && has) a->m6.radar_decay_tics = atoi(argv[++i]);
        else if (!strcmp(k, "--dream-mode") && has) {
            const char *v = argv[++i];
            a->xd_on = 1; a->xd_mode = v;
            if (!strcmp(v, "baseline") || !strcmp(v, "d30")) { if (!a->xd_coverage_set) { a->xd_chrono = 0; a->xd_coverage = 0.0; } }
            else if (!strcmp(v, "d60")) { if (!a->xd_coverage_set) { a->xd_chrono = 1; a->xd_coverage = 0.5; } }
            else if (!strcmp(v, "d120")) { if (!a->xd_coverage_set) { a->xd_chrono = 1; a->xd_coverage = 1.0; } }
            else { fprintf(stderr, "--dream-mode must be baseline, d30, d60 or d120\n"); exit(2); }
        }
        else if (!strcmp(k, "--dream-target-ms") && has) { a->xd_on = 1; a->xd_target_ms = atoi(argv[++i]); a->xd_target_set = 1; }
        else if (!strcmp(k, "--dream-coverage") && has) {
            const char *v = argv[++i];
            a->xd_on = 1; a->xd_coverage_set = 1;
            a->xd_coverage = !strcmp(v, "full") ? 1.0 : atof(v);
            if (!(a->xd_coverage > 0.0) || a->xd_coverage > 1.0) { fprintf(stderr, "--dream-coverage must be in (0, 1] or full\n"); exit(2); }
            a->xd_chrono = 1;
        }
        else if (!strcmp(k, "--dream-opt-steps") && has) { a->xd_on = 1; a->xd_opt_steps = atoi(argv[++i]); }
        else if (!strcmp(k, "--dream-archive-rejected") && has) { a->xd_on = 1; a->xd_archive = atoi(argv[++i]); }
        else { fprintf(stderr, "unknown or incomplete flag: %s\n", k); exit(2); }
    }
    if (a->xd_on) {
        if (!a->xd_target_set) {
            if (a->xd_chrono && a->xd_coverage >= 1.0) a->xd_target_ms = 120000;
            else if (a->xd_chrono) a->xd_target_ms = 60000;
            else a->xd_target_ms = 30000;
        }
        if (a->xd_target_ms < 0) { fprintf(stderr, "--dream-target-ms must be >= 0\n"); exit(2); }
        if (a->xd_opt_steps < 0) { fprintf(stderr, "--dream-opt-steps must be >= 0\n"); exit(2); }
        if (a->xd_archive < 0 || a->xd_archive > 64) { fprintf(stderr, "--dream-archive-rejected must be 0..64\n"); exit(2); }
        if (a->xd_opt_steps > 0 && !a->xd_chrono) {
            fprintf(stderr, "--dream-opt-steps needs a chronological dream (--dream-mode d60|d120 or --dream-coverage)\n");
            exit(2);
        }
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
    if (a->hh_record) a->max_tics = 2000000000; /* M8: hand-hold recording has no time limit */
    if (!a->hh_record && (a->max_tics + a->tpa - 1) / a->tpa > GD_MAX_EP_DECISIONS) {
        fprintf(stderr, "episode length %d tics exceeds the trajectory buffer (%d decision steps)\n", a->max_tics, GD_MAX_EP_DECISIONS);
        exit(2);
    }
    if (a->eval_tics < 1) a->eval_tics = 1;
    if (a->eval_seeds < 1) a->eval_seeds = 1;
    if (a->eval_seeds > GD_MAX_EVAL_SEEDS) a->eval_seeds = GD_MAX_EVAL_SEEDS;
    if (a->heldout_seeds == 0) a->heldout_seeds = 4;
    if (a->heldout_seeds < 1 || a->heldout_seeds > M7_MAX_HELDOUT_SEEDS) {
        fprintf(stderr, "--heldout-seeds must be 1..%d\n", M7_MAX_HELDOUT_SEEDS);
        exit(2);
    }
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
    if (gd_learner_set_dream_lr(S->L, a->dream_lr) != 0) {
        fprintf(stderr, "error: gd_learner_set_dream_lr rejected lr=%g\n", (double)a->dream_lr);
        return -1;
    }
    gd_learner_set_action_mask_9(S->L, a->action_mask_9);
    gd_learner_set_elig_mask_adv(S->L, a->elig_mask_adv);
    if (a->xd_on) {
        gd_learner_set_extended_dream(S->L, 1, a->xd_chrono, a->xd_coverage, a->xd_target_ms, a->xd_opt_steps, a->xd_archive);
        printf("extended dream: mode %s, %s, coverage %.3f, target %d ms (budget label; work is set by coverage and passes), opt-steps %d, archive-rejected %d\n",
               a->xd_mode ? a->xd_mode : "(none)",
               a->xd_chrono ? "chronological replay of the latest episode" : "legacy sampled dream",
               a->xd_coverage, a->xd_target_ms, a->xd_opt_steps, a->xd_archive);
    }
    if (a->hh_train) {
        hh_step_t *demos = NULL; int deps = 0; char herr[160];
        int n = hh_load(a->hh_train, &demos, &deps, herr, sizeof herr);
        if (n < 0) { fprintf(stderr, "hand-hold: %s\n", herr); return -1; }
        a->hh_loaded_steps = n; a->hh_loaded_eps = deps;
        S->a.hh_loaded_steps = n; S->a.hh_loaded_eps = deps;
        gd_learner_set_handhold(S->L, demos, n, a->hh_mix);
        printf("hand-hold: loaded %d demonstration steps from %d episode(s) in %s (mix %.2f)\n", n, deps, a->hh_train, (double)a->hh_mix);
    }
    wander_init(&S->wander, a->warm, a->curiosity_weight);
    if (a->m7_intrinsic_recal) wander_set_intrinsic_recal(&S->wander, 1);
    if (a->m7_intrinsic_recal) gd_learner_set_legacy_parity(S->L, 1);
    if (a->m7_heldout_eval && a->arm == GD_ARM_M4) gd_learner_set_heldout(S->L, m7_heldout_eval, S);
    goal_init(&S->goal);
    sensory_m6_init(&S->m6, &a->m6);
    sensory_m6_set_wall_awareness(&S->m6, a->wall_awareness);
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
    if (a->m7_persist_counter) {
        m7_run_state_t rs;
        int have = m7_read_run_state(a->save_dir, &rs);
        if (have < 0) {
            fprintf(stderr, "run_state.txt in %s is unreadable or invalid; refusing to restart from episode 1\n", a->save_dir);
            return -1;
        }
        if (have > 0) {
            S->m7.resumed = 1;
            S->episode = rs.next_episode;
            S->m7.episodes_before = rs.next_episode - 1;
            gd_learner_restore_counters(S->L, rs.total_dreams, rs.total_keeps, rs.total_rollbacks,
                                        rs.total_aborts, rs.rolling_ep_comp, rs.ep_comp_count);
            if (!a->load_weights) {
                const char *ck = gd_learner_ckpt_path(S->L);
                FILE *cf = fopen(ck, "rb");
                if (cf) {
                    fclose(cf);
                    if (gd_learner_load_weights(S->L, ck) != 0) {
                        fprintf(stderr, "could not reload weights from %s\n", ck);
                        return -1;
                    }
                    S->st.loaded_weights = 1;
                }
            }
            gd_learner_status(S->L, &S->st);
            if (rs.last_weight_sha256[0] && strcmp(rs.last_weight_sha256, S->st.weights_digest) != 0)
                printf("warning: loaded weights digest %.16s differs from run_state last_weight_sha256 %.16s\n",
                       S->st.weights_digest, rs.last_weight_sha256);
            printf("m7 persist-counter: resuming at episode %d (seed %u), cumulative dreams %d, KEEP %d, ROLLBACK %d\n",
                   S->episode, (unsigned)S->episode, rs.total_dreams, rs.total_keeps, rs.total_rollbacks);
        }
    }
    S->t0 = now_s();
    if (a->m7_persist_counter && a->episodes > 0 && S->episode > a->episodes) {
        printf("m7 persist-counter: cumulative target of %d episodes already reached (next episode %d); nothing to run\n",
               a->episodes, S->episode);
        S->done_all = 1;
        return 0;
    }
    sim_start_episode(S);
    printf("Project CARL M8 (%s+%s, m6_flags=0x%02x, schema=v%u): wad %s, skill %d (%s), threads %d, episodes %d, learn %d, eval %s(%d seeds, eps_comp %.3f), cw %.2f, temp %.2f, Genesis params %lu\n",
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
    /* ep_rewards[] holds at most 4096 entries; never index past what was stored. */
    int stored = S->n_eps < 4096 ? S->n_eps : 4096;
    int n = stored, k = n < 5 ? n : 5;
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
        c.w = GD_CANVAS_W(scale); c.h = GD_CANVAS_H(scale);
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
    int dw = GD_VIEW_W * g_scale;
    c.w = dw + GD_SIDE_W; c.h = GD_CANVAS_H(g_scale); c.px = g_fb;
    compose(g_sim, &c, g_scale);
    InvalidateRect(h, NULL, FALSE);
}

static void resize_window(HWND h)
{
    RECT r = {0, 0, GD_CANVAS_W(g_scale), GD_CANVAS_H(g_scale)};
    AdjustWindowRect(&r, (DWORD)GetWindowLongPtr(h, GWL_STYLE), FALSE);
    SetWindowPos(h, NULL, 0, 0, r.right - r.left, r.bottom - r.top, SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE);
    free(g_fb);
    g_fb = calloc((size_t)GD_CANVAS_W(g_scale) * GD_CANVAS_H(g_scale), 4);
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
        int cw = GD_CANVAS_W(g_scale), ch = GD_CANVAS_H(g_scale);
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
    HWND h = CreateWindowEx(WS_EX_NOACTIVATE, wc.lpszClassName, "Project CARL M8 - Mjolnir Genesis + PCHIE",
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


/* ================= M7 hand-hold: human demonstration recording ================= */
enum { HHK_FWD = 1, HHK_BACK = 2, HHK_TL = 4, HHK_TR = 8, HHK_SL = 16, HHK_SR = 32,
       HHK_FIRE = 64, HHK_USE = 128, HHK_STOP = 256 };

static int hh_map_keys(int k)
{
    if (k & HHK_FIRE) return GD_FIRE;
    if (k & HHK_USE) return GD_USE;
    if (k & HHK_TL) return GD_TURN_L;
    if (k & HHK_TR) return GD_TURN_R;
    if (k & HHK_SL) return GD_STRAFE_L;
    if (k & HHK_SR) return GD_STRAFE_R;
    if (k & HHK_FWD) return GD_FORWARD;
    if (k & HHK_BACK) return GD_BACK;
    return GD_WAIT;
}

static void hh_print_legend(const gd_args *a)
{
    printf("=== Project CARL M8 HAND-HOLD RECORD ===\n");
    printf("  W / Up arrow      forward          S / Down arrow   backward\n");
    printf("  A                 strafe left      D                strafe right\n");
    printf("  Left arrow        turn left        Right arrow      turn right\n");
    printf("  Ctrl / J / F      fire             Space / E        use / open door\n");
    printf("  Esc / F10         stop and save    (closing the window also saves)\n");
    printf("  demo file: %s    wad: %s    skill: %d\n", a->hh_record, a->wad, a->skill);
    printf("  Click the window first so it has keyboard focus.\n");
    fflush(stdout);
}

#ifdef _WIN32
typedef struct { HWND h; uint32_t *fb; BITMAPINFO bmi; int closed; int scale; } hh_win_t;
static LRESULT CALLBACK hh_wndproc(HWND h, UINT m, WPARAM w, LPARAM l)
{
    if (m == WM_CLOSE) { hh_win_t *W = (hh_win_t *)GetWindowLongPtr(h, GWLP_USERDATA); if (W) W->closed = 1; DestroyWindow(h); return 0; }
    if (m == WM_PAINT) {
        PAINTSTRUCT ps; HDC dc = BeginPaint(h, &ps);
        hh_win_t *W = (hh_win_t *)GetWindowLongPtr(h, GWLP_USERDATA);
        if (W && W->fb) {
            int cw = GD_VIEW_W * W->scale, ch = GD_VIEW_H * W->scale;
            W->bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
            W->bmi.bmiHeader.biWidth = cw; W->bmi.bmiHeader.biHeight = -ch;
            W->bmi.bmiHeader.biPlanes = 1; W->bmi.bmiHeader.biBitCount = 32; W->bmi.bmiHeader.biCompression = BI_RGB;
            StretchDIBits(dc, 0, 0, cw, ch, 0, 0, cw, ch, W->fb, &W->bmi, DIB_RGB_COLORS, SRCCOPY);
        }
        EndPaint(h, &ps);
        return 0;
    }
    return DefWindowProc(h, m, w, l);
}
static int hh_win_open(hh_win_t *W, int scale)
{
    memset(W, 0, sizeof *W);
    W->scale = scale < 1 ? 1 : scale;
    WNDCLASS wc; memset(&wc, 0, sizeof wc);
    wc.lpfnWndProc = hh_wndproc; wc.hInstance = GetModuleHandle(NULL);
    wc.lpszClassName = "GenesisDoomHandHold"; wc.hCursor = LoadCursor(NULL, IDC_ARROW);
    wc.hbrBackground = (HBRUSH)GetStockObject(BLACK_BRUSH);
    RegisterClass(&wc);
    RECT r = {0, 0, GD_VIEW_W * W->scale, GD_VIEW_H * W->scale};
    AdjustWindowRect(&r, WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX, FALSE);
    W->h = CreateWindowEx(0, wc.lpszClassName, "Project CARL M8 - HAND-HOLD RECORD (click here, then play)",
                          WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX,
                          CW_USEDEFAULT, CW_USEDEFAULT, r.right - r.left, r.bottom - r.top, NULL, NULL, wc.hInstance, NULL);
    if (!W->h) return -1;
    SetWindowLongPtr(W->h, GWLP_USERDATA, (LONG_PTR)W);
    W->fb = calloc((size_t)(GD_VIEW_W * W->scale * GD_VIEW_H * W->scale), 4);
    ShowWindow(W->h, SW_SHOW);
    SetForegroundWindow(W->h);
    SetFocus(W->h);
    return 0;
}
static int hh_win_poll(hh_win_t *W)
{
    MSG msg;
    while (PeekMessage(&msg, NULL, 0, 0, PM_REMOVE)) {
        TranslateMessage(&msg); DispatchMessage(&msg);
    }
    if (W->closed || !IsWindow(W->h)) return HHK_STOP;
    if (GetForegroundWindow() != W->h) return 0;
    int k = 0;
    #define DN(vk) ((GetAsyncKeyState(vk) & 0x8000) != 0)
    if (DN('W') || DN(VK_UP)) k |= HHK_FWD;
    if (DN('S') || DN(VK_DOWN)) k |= HHK_BACK;
    if (DN(VK_LEFT)) k |= HHK_TL;
    if (DN(VK_RIGHT)) k |= HHK_TR;
    if (DN('A')) k |= HHK_SL;
    if (DN('D')) k |= HHK_SR;
    if (DN(VK_CONTROL) || DN('J') || DN('F')) k |= HHK_FIRE;
    if (DN(VK_SPACE) || DN('E')) k |= HHK_USE;
    if (DN(VK_ESCAPE) || DN(VK_F10)) k |= HHK_STOP;
    #undef DN
    return k;
}
static void hh_win_present(hh_win_t *W, gd_sim *S)
{
    gd_canvas_t c;
    int dw = GD_VIEW_W * W->scale, dh = GD_VIEW_H * W->scale;
    c.w = dw; c.h = dh; c.px = W->fb;
    if (S->a.m6.flags != 0u) {
        sensory_m6_render_obs_frame(&S->m6, gd_doom_pixels(), gd_doom_palette(), S->obs_rgb);
        gd_render_doom_pane_obs(&c, dw, dh, S->obs_rgb);
    } else {
        gd_render_doom_pane(&c, dw, dh);
    }
    InvalidateRect(W->h, NULL, FALSE);
    UpdateWindow(W->h);
}
static void hh_win_close(hh_win_t *W) { if (W->h && IsWindow(W->h)) DestroyWindow(W->h); free(W->fb); }
#else
#include <dlfcn.h>
typedef unsigned long hh_xid;
typedef struct hh_win { void *dpy; hh_xid win; int closed; int scale; uint32_t *fb; void *img; void *gc; void *xlib; } hh_win_t;
static void *(*p_XOpenDisplay)(const char *);
static int (*p_XDefaultScreen)(void *);
static hh_xid (*p_XRootWindow)(void *, int);
static unsigned long (*p_XBlackPixel)(void *, int);
static hh_xid (*p_XCreateSimpleWindow)(void *, hh_xid, int, int, unsigned, unsigned, unsigned, unsigned long, unsigned long);
static int (*p_XStoreName)(void *, hh_xid, const char *);
static int (*p_XSelectInput)(void *, hh_xid, long);
static int (*p_XMapRaised)(void *, hh_xid);
static int (*p_XPending)(void *);
static int (*p_XNextEvent)(void *, void *);
static int (*p_XQueryKeymap)(void *, char *);
static int (*p_XKeysymToKeycode)(void *, unsigned long);
static void *(*p_XCreateGC)(void *, hh_xid, unsigned long, void *);
static void *(*p_XDefaultVisual)(void *, int);
static int (*p_XDefaultDepth)(void *, int);
static void *(*p_XCreateImage)(void *, void *, unsigned, int, int, char *, unsigned, unsigned, int, int);
static int (*p_XPutImage)(void *, hh_xid, void *, void *, int, int, int, int, unsigned, unsigned);
static int (*p_XFlush)(void *);
static int (*p_XCloseDisplay)(void *);

static int hh_win_open(hh_win_t *W, int scale)
{
    memset(W, 0, sizeof *W);
    W->scale = scale < 1 ? 1 : scale;
    W->xlib = dlopen("libX11.so.6", RTLD_NOW);
    if (!W->xlib) { fprintf(stderr, "hand-hold: libX11 not available; cannot open a window\n"); return -1; }
    *(void **)(&p_XOpenDisplay) = dlsym(W->xlib, "XOpenDisplay");
    *(void **)(&p_XDefaultScreen) = dlsym(W->xlib, "XDefaultScreen");
    *(void **)(&p_XRootWindow) = dlsym(W->xlib, "XRootWindow");
    *(void **)(&p_XBlackPixel) = dlsym(W->xlib, "XBlackPixel");
    *(void **)(&p_XCreateSimpleWindow) = dlsym(W->xlib, "XCreateSimpleWindow");
    *(void **)(&p_XStoreName) = dlsym(W->xlib, "XStoreName");
    *(void **)(&p_XSelectInput) = dlsym(W->xlib, "XSelectInput");
    *(void **)(&p_XMapRaised) = dlsym(W->xlib, "XMapRaised");
    *(void **)(&p_XPending) = dlsym(W->xlib, "XPending");
    *(void **)(&p_XNextEvent) = dlsym(W->xlib, "XNextEvent");
    *(void **)(&p_XQueryKeymap) = dlsym(W->xlib, "XQueryKeymap");
    *(void **)(&p_XKeysymToKeycode) = dlsym(W->xlib, "XKeysymToKeycode");
    *(void **)(&p_XCreateGC) = dlsym(W->xlib, "XCreateGC");
    *(void **)(&p_XDefaultVisual) = dlsym(W->xlib, "XDefaultVisual");
    *(void **)(&p_XDefaultDepth) = dlsym(W->xlib, "XDefaultDepth");
    *(void **)(&p_XCreateImage) = dlsym(W->xlib, "XCreateImage");
    *(void **)(&p_XPutImage) = dlsym(W->xlib, "XPutImage");
    *(void **)(&p_XFlush) = dlsym(W->xlib, "XFlush");
    *(void **)(&p_XCloseDisplay) = dlsym(W->xlib, "XCloseDisplay");
    W->dpy = p_XOpenDisplay(NULL);
    if (!W->dpy) { fprintf(stderr, "hand-hold: cannot open X display (set DISPLAY)\n"); return -1; }
    int scr = p_XDefaultScreen(W->dpy);
    W->win = p_XCreateSimpleWindow(W->dpy, p_XRootWindow(W->dpy, scr), 0, 0,
                                   (unsigned)(GD_VIEW_W * W->scale), (unsigned)(GD_VIEW_H * W->scale), 0,
                                   p_XBlackPixel(W->dpy, scr), p_XBlackPixel(W->dpy, scr));
    p_XStoreName(W->dpy, W->win, "Project CARL M8 - HAND-HOLD RECORD (click here, then play)");
    p_XSelectInput(W->dpy, W->win, (1L << 17));
    p_XMapRaised(W->dpy, W->win);
    p_XFlush(W->dpy);
    W->fb = calloc((size_t)(GD_VIEW_W * W->scale * GD_VIEW_H * W->scale), 4);
    return 0;
}
static int hh_win_poll(hh_win_t *W)
{
    union { long l; char pad[256]; } ev;
    while (p_XPending(W->dpy) > 0) {
        p_XNextEvent(W->dpy, &ev);
        if (*(int *)&ev == 17) W->closed = 1;
    }
    if (W->closed) return HHK_STOP;
    char km[32];
    p_XQueryKeymap(W->dpy, km);
    int k = 0;
    #define KEY(ks, bit) do { int kc = p_XKeysymToKeycode(W->dpy, (unsigned long)(ks)); if (kc > 0 && (km[kc >> 3] & (1 << (kc & 7)))) k |= (bit); } while (0)
    KEY(0x77, HHK_FWD); KEY(0xff52, HHK_FWD);
    KEY(0x73, HHK_BACK); KEY(0xff54, HHK_BACK);
    KEY(0xff51, HHK_TL); KEY(0xff53, HHK_TR);
    KEY(0x61, HHK_SL); KEY(0x64, HHK_SR);
    KEY(0xffe3, HHK_FIRE); KEY(0xffe4, HHK_FIRE); KEY(0x6a, HHK_FIRE); KEY(0x66, HHK_FIRE);
    KEY(0x20, HHK_USE); KEY(0x65, HHK_USE);
    KEY(0xff1b, HHK_STOP); KEY(0xffc7, HHK_STOP);
    #undef KEY
    return k;
}
static void hh_win_present(hh_win_t *W, gd_sim *S)
{
    gd_canvas_t c;
    int dw = GD_VIEW_W * W->scale, dh = GD_VIEW_H * W->scale;
    c.w = dw; c.h = dh; c.px = W->fb;
    if (S->a.m6.flags != 0u) {
        sensory_m6_render_obs_frame(&S->m6, gd_doom_pixels(), gd_doom_palette(), S->obs_rgb);
        gd_render_doom_pane_obs(&c, dw, dh, S->obs_rgb);
    } else {
        gd_render_doom_pane(&c, dw, dh);
    }
    int scr = p_XDefaultScreen(W->dpy);
    if (!W->img) {
        W->img = p_XCreateImage(W->dpy, p_XDefaultVisual(W->dpy, scr), (unsigned)p_XDefaultDepth(W->dpy, scr),
                                2, 0, (char *)W->fb, (unsigned)dw, (unsigned)dh, 32, 0);
        W->gc = p_XCreateGC(W->dpy, W->win, 0, NULL);
    }
    if (W->img) p_XPutImage(W->dpy, W->win, W->gc, W->img, 0, 0, 0, 0, (unsigned)dw, (unsigned)dh);
    p_XFlush(W->dpy);
}
static void hh_win_close(hh_win_t *W) { if (W->dpy) p_XCloseDisplay(W->dpy); free(W->fb); }
#endif

static double hh_now(void)
{
#ifdef _WIN32
    return (double)GetTickCount64() / 1000.0;
#else
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

static int run_handhold_record(gd_sim *S)
{
    gd_args *a = &S->a;
    hh_writer_t wr;
    hh_win_t W;
    if (hh_writer_open(&wr, a->hh_record, a->wad, a->m6.flags, (uint32_t)a->skill, (uint32_t)a->tpa) != 0) {
        fprintf(stderr, "hand-hold: cannot create %s\n", a->hh_record);
        return 1;
    }
    hh_print_legend(a);
    if (hh_win_open(&W, a->scale) != 0) { hh_writer_close(&wr); return 1; }

    int ep = 1, stop = 0;
    while (!stop) {
        S->episode = ep;
        sim_start_episode(S);
        int since = 0, act = GD_WAIT, ep_start = 1, steps = 0;
        /* Same per-episode "previous state" tracking as sim_tic, so the goal layer
         * sees the same inputs it sees during autonomous play. */
        int hh_prev_health = 0, hh_prev_ammo = 0, hh_prev_kills = 0, hh_have_prev = 0;
        double next = hh_now();
        for (;;) {
            int keys = hh_win_poll(&W);
            if (keys & HHK_STOP) stop = 1;
            if (since == 0) {
                build_model_tokens_m6(a->arm, &S->m6, gd_doom_pixels(), gd_doom_palette(),
                                      S->obs_rgb, &S->goal, S->wander.st.mode, S->obs32, S->tok);
                memcpy(S->last_tok, S->tok, sizeof S->tok);
                act = stop ? GD_WAIT : hh_map_keys(keys);
            }
            gd_doom_tic(gd_action_pad(act));
            gd_grader_tic(act);
            if (a->m6.flags != 0u) {
                uint32_t pf = 0;
                const int16_t *pcm = gd_doom_audio(&pf);
                sensory_m6_tic(&S->m6, gd_doom_pixels(), gd_doom_palette(), pcm, pf,
                               act == GD_FIRE,
                               act == GD_TURN_L || act == GD_TURN_R,
                               act == GD_FORWARD || act == GD_BACK || act == GD_STRAFE_L || act == GD_STRAFE_R,
                               act == GD_STRAFE_L || act == GD_STRAFE_R, S->surv);
            }
            S->surv++;
            since++;
            gd_doom_state_t d;
            gd_doom_state(&d);
            hh_win_present(&W, S);
            if (since >= a->tpa || d.dead || d.gamestate != 0 || stop) {
                float r = gd_grader_reward_m1();
                int terminal = stop || (d.dead && S->surv > 10) || d.gamestate == 1; /* M8: no tic cap while recording */
                /* Advance WANDER and the goal layer exactly as autonomous play does
                 * (sim_tic), so the recorded goal/WANDER tokens [27..31] follow the
                 * same trajectory the policy sees during training. Without this the
                 * recorded demonstrations carried frozen initial goal tokens. */
                {
                    float fdiff = 0.0f;
                    int x = 0, y = 0;
                    gd_doom_player_xy(&x, &y);
                    const gd_ep_stats_t *cur_e = gd_grader_stats();
                    int is_turn = (act == GD_TURN_L || act == GD_TURN_R);
                    int is_move = (act == GD_FORWARD || act == GD_BACK ||
                                   act == GD_STRAFE_L || act == GD_STRAFE_R);
                    int is_fire = (act == GD_FIRE);
                    float r_ext = (a->arm >= GD_ARM_M1) ? r : 0.0f;
                    if (a->m6.flags != 0u) r_ext += sensory_m6_consume_shaping_reward(&S->m6);
                    int threat = (a->m6.flags != 0u)
                               ? (S->m6.damage_signal > 0.05f || S->m6.post_attack_tics > 0)
                               : ((d.damagecount > 0) || (hh_have_prev && d.health < hh_prev_health));
                    if (a->m6.flags != 0u) {
                        sensory_m6_render_obs_frame(&S->m6, gd_doom_pixels(), gd_doom_palette(), S->obs_rgb);
                        sensory_m6_tokens_from_rgb32(S->obs_rgb, S->obs32);
                    } else {
                        gd_tokens_from_frame(gd_doom_pixels(), gd_doom_palette(), S->obs32);
                    }
                    float r_intr = wander_step(&S->wander, S->obs32, act, is_turn, is_move, is_fire,
                                               (double)x / 65536.0, (double)y / 65536.0, cur_e->unique_areas,
                                               goal_wander_suppression(&S->goal), threat, &fdiff);
                    float r_intr_goal = a->m7_intrinsic_recal ? wander_last_legacy_step(&S->wander) : r_intr;
                    if (a->arm >= GD_ARM_M2) {
                        goal_obs_t go;
                        memset(&go, 0, sizeof go);
                        if (a->m6.flags != 0u) {
                            int hp_obs = S->m6.hud.health >= 0 ? S->m6.hud.health : (hh_have_prev ? hh_prev_health : 100);
                            int am_obs = S->m6.hud.ammo >= 0 ? S->m6.hud.ammo : (hh_have_prev ? hh_prev_ammo : 50);
                            go.health = hp_obs; go.prev_health = hh_have_prev ? hh_prev_health : hp_obs;
                            go.ammo = am_obs; go.prev_ammo = hh_have_prev ? hh_prev_ammo : am_obs;
                            go.damagecount = (S->m6.damage_signal > 0.05f || S->m6.post_attack_tics > 0) ? 10 : 0;
                            go.kills_delta = 0;
                        } else {
                            go.health = d.health; go.prev_health = hh_have_prev ? hh_prev_health : d.health;
                            go.ammo = d.ammo; go.prev_ammo = hh_have_prev ? hh_prev_ammo : d.ammo;
                            go.damagecount = d.damagecount;
                            go.kills_delta = hh_have_prev ? (d.kills - hh_prev_kills) : 0;
                        }
                        go.action = act; go.action_is_move = is_move; go.action_is_use = (act == GD_USE);
                        go.wander_mode = S->wander.st.mode;
                        go.stagnation_ticks = S->wander.st.stagnation_ticks;
                        go.novelty = S->wander.st.novelty;
                        go.frame_diff = fdiff;
                        go.step_reward = (a->arm >= GD_ARM_M1) ? (r_ext + r_intr_goal) : r_intr_goal;
                        goal_update(&S->goal, &go);
                    }
                    hh_prev_health = d.health; hh_prev_ammo = d.ammo; hh_prev_kills = d.kills; hh_have_prev = 1;
                }
                hh_step_t hs;
                memset(&hs, 0, sizeof hs);
                memcpy(hs.tok, S->last_tok, sizeof hs.tok);
                hs.action = act;
                hs.goal_id = S->goal.goal_id;
                hs.reward = r;
                hs.done = (uint8_t)(terminal ? 1 : 0);
                hs.ep_start = (uint8_t)ep_start;
                hs.episode = (uint16_t)ep;
                hh_writer_step(&wr, &hs);
                ep_start = 0; steps++;
                since = 0;
                if (terminal) {
                    hh_writer_end_episode(&wr);
                    printf("hand-hold: episode %d recorded, %d steps, %d tics%s\n", ep, steps, S->surv, stop ? " (stopped by user)" : "");
                    fflush(stdout);
                    break;
                }
            }
            double t = hh_now();
            next += 1.0 / 35.0;
            if (next > t) {
#ifdef _WIN32
                Sleep((DWORD)((next - t) * 1000.0));
#else
                struct timespec rq; rq.tv_sec = (time_t)(next - t); rq.tv_nsec = (long)((next - t - (double)rq.tv_sec) * 1e9);
                nanosleep(&rq, NULL);
#endif
            } else if (next < t - 0.2) next = t;
        }
        ep++;
    }
    hh_win_close(&W);
    int rc = hh_writer_close(&wr);
    printf("hand-hold: saved %u steps in %u episode(s) to %s%s\n", wr.steps, wr.episodes, a->hh_record, rc ? " (write error)" : "");
    fflush(stdout);
    return rc ? 1 : 0;
}


/* ================= M8 hand-hold watch: watch each recorded episode, then dream on it ================= */
#define HH_WATCH_MIN_STEPS 32

static int run_handhold_watch(gd_sim *S)
{
    hh_step_t *demo = NULL; int deps = 0; char herr[160];
    int n = hh_load(S->a.hh_watch, &demo, &deps, herr, sizeof herr);
    if (n < 0) { fprintf(stderr, "hand-hold watch: %s\n", herr); return 1; }
    if (n == 0) { fprintf(stderr, "hand-hold watch: %s has no recorded steps\n", S->a.hh_watch); free(demo); return 1; }
    if (S->a.hh_train) fprintf(stderr, "hand-hold watch: --handhold-train is ignored in watch mode\n");

    /* Split strictly on episode boundaries: a new episode starts at ep_start, when the
     * recorded episode index changes, or right after a done step. */
    int *start = calloc((size_t)n + 1, sizeof(int));
    int *len = calloc((size_t)n + 1, sizeof(int));
    int neps = 0;
    for (int i = 0; i < n; i++) {
        if (i == 0 || demo[i].ep_start || demo[i].episode != demo[i - 1].episode || demo[i - 1].done) {
            start[neps] = i; len[neps] = 0; neps++;
        }
        len[neps - 1]++;
    }
    int limit = neps;
    if (S->a.episodes_explicit && S->a.episodes > 0 && S->a.episodes < neps) limit = S->a.episodes;
    printf("hand-hold watch: loaded %d steps in %d episode(s) from %s; processing %d episode(s), dream lr %.6f\n",
           n, neps, S->a.hh_watch, limit, (double)gd_learner_dream_lr(S->L));
    fflush(stdout);

    /* CSV gets the hand-hold review columns, as --handhold-train does. */
    const char *saved_hh_train = S->a.hh_train;
    int saved_loaded = S->a.hh_loaded_steps;

    int watched = 0, skipped = 0, keeps = 0, rbs = 0, cands = 0;
    long steps_watched = 0;
    for (int e = 0; e < limit; e++) {
        int off = start[e], L_ = len[e];
        if (L_ < HH_WATCH_MIN_STEPS) {
            printf("hand-hold watch: skipping episode %d (%d steps < %d min)\n", e + 1, L_, HH_WATCH_MIN_STEPS);
            fflush(stdout);
            skipped++;
            continue;
        }
        /* Watch phase: reset per-episode state, then replay every recorded step in order. */
        sim_start_episode(S);
        gd_learner_handhold_watch_begin(S->L);
        sensory_m6_reset(&S->m6);
        double agree_human = 0.0;
        float ep_reward = 0.0f;
        for (int i = 0; i < L_; i++) {
            const hh_step_t *d = &demo[off + i];
            int32_t tok[GD_TOKENS];
            memcpy(tok, d->tok, sizeof tok);
            int carl = gd_learner_act(S->L, tok, &S->st, 0); /* CARL sees the human's view */
            if (carl == d->action) agree_human += 1.0;
            gd_learner_record_full(S->L, tok, d->action, d->goal_id, S->st.confidence, d->reward,
                                   0, (i == L_ - 1) || d->done);
            ep_reward += d->reward;
        }
        watched++;
        steps_watched += L_;
        printf("hand-hold watch ep %d/%d: watched %d steps (recorded episode %u), CARL agreed with the human on %.1f%% of steps, reward %.2f\n",
               e + 1, neps, L_, (unsigned)demo[off].episode, 100.0 * agree_human / (double)L_, (double)ep_reward);

        /* Dream phase: sequential review over 100% of this episode's steps only. */
        char cpath[760];
        snprintf(cpath, sizeof cpath, "%s/cand_ep%d.gnck", S->a.save_dir, e + 1);
        gd_learner_set_handhold(S->L, demo + off, L_, S->a.hh_mix);
        gd_learner_set_candidate_save(S->L, cpath);
        S->a.hh_train = S->a.hh_watch;
        S->a.hh_loaded_steps = L_;
        S->ep_reward = ep_reward;
        S->st.ep = *gd_grader_stats();
        gd_learner_dream(S->L, &S->st, ep_reward, 0.0f);
        gd_learner_status(S->L, &S->st);
        gd_learner_set_candidate_save(S->L, NULL);
        csv_write(S, "handhold_watch");
        FILE *cf = fopen(cpath, "rb");
        if (cf) { fclose(cf); cands++; }
        const char *out = S->st.last_outcome ? S->st.last_outcome : "-";
        if (!strcmp(out, "KEEP")) keeps++; else if (!strcmp(out, "ROLLBACK")) rbs++;
        printf("hand-hold watch ep %d/%d: %d steps -> dream %s (%s), gate %.3f->%.3f",
               e + 1, neps, L_, out, gd_learner_dream_reason(S->L),
               (double)S->st.parent_eval_comp, (double)S->st.cand_eval_comp);
        if (S->a.m7_heldout_eval && S->m7.heldout_valid)
            printf(", heldout %.3f->%.3f", (double)S->m7.heldout_parent, (double)S->m7.heldout_cand);
        else
            printf(", heldout n/a");
        printf(", wL2 %.6f, review %ld steps in %d windows, candidate %s\n",
               gd_learner_weight_delta_l2(S->L), gd_learner_handhold_review_steps(S->L),
               gd_learner_handhold_review_windows(S->L), cpath);
        fflush(stdout);
        S->finished++;
        S->episode++;
        m7_write_run_state(S);
    }
    S->a.hh_train = saved_hh_train;
    S->a.hh_loaded_steps = saved_loaded;
    gd_learner_status(S->L, &S->st);
    printf("--- hand-hold watch summary ---\n");
    printf("episodes watched: %d of %d (skipped %d short), steps watched: %ld, dreams: %d, KEEP %d, ROLLBACK %d, candidates saved %d\n",
           watched, neps, skipped, steps_watched, S->st.dreams, keeps, rbs, cands);
    printf("final weights digest: %s\n", S->st.weights_digest);
    fflush(stdout);
    free(start); free(len); free(demo);
    return 0;
}

static int run_noise_floor_pass(gd_sim *S)
{
    const void *mh = gd_learner_model_handle(S->L);
    printf("=== M8-P1 FROZEN-WEIGHT EVALUATOR NOISE-FLOOR PASS ===\n");
    printf("weights_digest=%s eval_tics=%d eval_mode=%s\n",
           S->st.weights_digest, S->a.eval_tics,
           S->a.eval_mode == GD_EVAL_STOCHASTIC ? "stochastic" : "greedy");

    /* 1. Back-to-back repeatability on gate seeds 9001..9004 (3 repeats) */
    uint32_t g4[4] = {9001u, 9002u, 9003u, 9004u};
    printf("\n[1] Repeatability: Gate seeds 9001..9004 (3 back-to-back runs)\n");
    for (int r = 0; r < 3; r++) {
        uint64_t dig[4]; int nd = 0;
        float sc = gd_eval_competency_seeds(S, S->L, mh, g4, 4, dig, 4, &nd);
        printf("  gate_rep_%d=%.6f dig0=%016llx\n", r + 1, (double)sc, (unsigned long long)dig[0]);
    }

    /* 2. Back-to-back repeatability on held-out seeds 0xC7E10000..+3 (3 repeats) */
    uint32_t h4[4];
    for (int i = 0; i < 4; i++) h4[i] = m7_heldout_seed(i);
    printf("\n[2] Repeatability: Held-out seeds 0xC7E10000..+3 (3 back-to-back runs)\n");
    for (int r = 0; r < 3; r++) {
        uint64_t dig[4]; int nd = 0;
        float sc = gd_eval_competency_seeds(S, S->L, mh, h4, 4, dig, 4, &nd);
        printf("  heldout_rep_%d=%.6f dig0=%016llx\n", r + 1, (double)sc, (unsigned long long)dig[0]);
    }

    /* 3. Per-seed evaluation across full 16 gate seeds (9001..9016) */
    printf("\n[3] Full Gate Seed Bank (16 seeds: 9001..9016)\n");
    double gscores[16], gsum = 0.0, geven = 0.0, godd = 0.0;
    for (int i = 0; i < 16; i++) {
        uint32_t sd = 9001u + (uint32_t)i;
        uint64_t dig = 0; int nd = 0;
        float sc = gd_eval_competency_seeds(S, S->L, mh, &sd, 1, &dig, 1, &nd);
        gscores[i] = (double)sc;
        gsum += sc;
        if (sd % 2 == 0) geven += sc; else godd += sc;
        printf("  seed=%u comp=%.6f dig=%016llx\n", sd, (double)sc, (unsigned long long)dig);
    }
    double gmean = gsum / 16.0, gvar = 0.0;
    for (int i = 0; i < 16; i++) gvar += (gscores[i] - gmean) * (gscores[i] - gmean);
    double gsd = sqrt(gvar / 15.0);
    double gse16 = gsd / sqrt(16.0);
    double gse4 = gsd / sqrt(4.0);
    printf("  GATE_16: mean=%.6f sd=%.6f se16=%.6f ci95_16=%.6f se4=%.6f ci95_4=%.6f even8=%.6f odd8=%.6f parity_diff=%.6f\n",
           gmean, gsd, gse16, 1.96 * gse16, gse4, 1.96 * gse4, geven / 8.0, godd / 8.0, (geven - godd) / 8.0);

    /* 4. Per-seed evaluation across full 16 held-out seeds (0xC7E10000..+15) */
    printf("\n[4] Full Held-out Seed Bank (16 seeds: 0xC7E10000..+15)\n");
    double hscores[16], hsum = 0.0, heven = 0.0, hodd = 0.0;
    for (int i = 0; i < 16; i++) {
        uint32_t sd = m7_heldout_seed(i);
        uint64_t dig = 0; int nd = 0;
        float sc = gd_eval_competency_seeds(S, S->L, mh, &sd, 1, &dig, 1, &nd);
        hscores[i] = (double)sc;
        hsum += sc;
        if (i % 2 == 0) heven += sc; else hodd += sc;
        printf("  seed=0x%08x comp=%.6f dig=%016llx\n", sd, (double)sc, (unsigned long long)dig);
    }
    double hmean = hsum / 16.0, hvar = 0.0;
    for (int i = 0; i < 16; i++) hvar += (hscores[i] - hmean) * (hscores[i] - hmean);
    double hsd = sqrt(hvar / 15.0);
    double hse16 = hsd / sqrt(16.0);
    double hse4 = hsd / sqrt(4.0);
    printf("  HELDOUT_16: mean=%.6f sd=%.6f se16=%.6f ci95_16=%.6f se4=%.6f ci95_4=%.6f even8=%.6f odd8=%.6f parity_diff=%.6f\n",
           hmean, hsd, hse16, 1.96 * hse16, hse4, 1.96 * hse4, heven / 8.0, hodd / 8.0, (heven - hodd) / 8.0);
    fflush(stdout);
    return 0;
}

int main(int argc, char **argv)
{
    gd_args a; gd_sim S;
    parse(argc, argv, &a);
    if (sim_init(&S, &a) != 0) return 1;
    int rc;
    if (a.noise_floor_pass) {
        rc = run_noise_floor_pass(&S);
        gd_learner_free(S.L);
        gd_doom_close();
        return rc;
    }
    if (a.hh_watch) {
        rc = run_handhold_watch(&S);
        gd_learner_free(S.L);
        gd_doom_close();
        return rc;
    }
    if (a.hh_record) {
        rc = run_handhold_record(&S);
        gd_learner_free(S.L);
        gd_doom_close();
        return rc;
    }
#ifdef _WIN32
    rc = a.headless ? run_headless(&S) : run_window(&S);
#else
    rc = run_headless(&S);
#endif
    gd_learner_free(S.L);
    gd_doom_close();
    return rc;
}
