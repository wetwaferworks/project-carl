/* genesis_doom.h - shared types for Project Marine M5 on Mjolnir Genesis.
 * Clean-room experiment by Wet Wafer Works. Uses unmodified copies of
 * Mjolnir Genesis (MIT), Bolt PCHIE emotion probe (MIT) and hs-doom
 * (GPL-2.0-only, derived from id Software DOOM) kept under vendor/. */
#ifndef GENESIS_DOOM_H
#define GENESIS_DOOM_H

#include <stddef.h>
#include <stdint.h>

#include "wander.h"
#include "goal_layer.h"
#include "m6_config.h"
#include "sensory_m6.h"

#define GD_VIEW_W 320
#define GD_VIEW_H 240
#define GD_PANEL_W 320
#define GD_MAX_EP_DECISIONS 8192
#define GD_TOKENS 32          /* Genesis GEN_TMAX = 32 */
#define GD_GRID_X 8
#define GD_GRID_Y 4
#define GD_THREADS_MAX 32
#define GD_MAX_EVAL_SEEDS 16

typedef enum {
    GD_ARM_M0 = 0, /* Baseline A reward, raw 32 frame tokens, val-loss gate */
    GD_ARM_M1,     /* M1 anti-farming reward, raw 32 frame tokens, val-loss gate */
    GD_ARM_M2,     /* + Goal Signal Layer (27 frame + 5 goal/WANDER tokens) */
    GD_ARM_M3,     /* + Temporal credit assignment (advantage weighting + temp/entropy) */
    GD_ARM_M4      /* + Contemporaneous paired competency dream gate (M5 repaired) */
} gd_arm_t;

typedef enum {
    GD_EVAL_GREEDY = 0,
    GD_EVAL_STOCHASTIC = 1
} gd_eval_mode_t;

enum gd_action {
    GD_FORWARD = 0, GD_BACK, GD_TURN_L, GD_TURN_R, GD_STRAFE_L, GD_STRAFE_R,
    GD_FIRE, GD_USE, GD_WAIT, GD_NACTIONS
};

typedef struct gd_doom_state {
    int health, armor, ammo, kills, totalkills;
    int episode, map, skill, leveltime;
    int gamestate, playerstate, dead, menuactive;
    int damagecount;
} gd_doom_state_t;

/* Doom environment (single instance per process: classic Doom globals). */
int  gd_doom_open(const char *wad_path, int skill /* 1..5 */);
void gd_doom_close(void);
int  gd_doom_reset(uint32_t seed);              /* starts E1M1 cleanly with deterministic seed */
uint64_t gd_doom_state_digest(void);            /* M5.0 post-reset initial-state digest */
void gd_doom_tic(uint32_t pad);                 /* one 35 Hz tic */
void gd_doom_state(gd_doom_state_t *out);
int  gd_doom_player_xy(int *x, int *y);         /* fixed_t coordinates for grading/gating only */
uint32_t gd_doom_player_angle(void);              /* BAM angle, offline directional-bias telemetry only */
const uint8_t *gd_doom_pixels(void);            /* 320x200 indexed, FRONT slot */
const uint32_t *gd_doom_palette(void);          /* 256 XRGB8888 */
const int16_t  *gd_doom_audio(uint32_t *out_frames); /* 48 kHz stereo PCM, FRONT slot */
uint64_t gd_doom_video_hash(void);
uint32_t gd_action_pad(int action);
const char *gd_action_name(int action);

/* Downsample 320x200 frame to 32 brightness tokens (8x4, 0..127) or 27 tokens (9x3, 0..127). */
void gd_tokens_from_frame(const uint8_t *pix, const uint32_t *pal, int32_t tok[GD_TOKENS]);
void gd_tokens_from_frame27(const uint8_t *pix, const uint32_t *pal, int32_t tok27[27]);

/* ---- Project Marine grader (scoring only; never feeds the policy) ---- */
typedef struct gd_ep_stats {
    int tics, kills, damage_dealt, damage_taken, shots_fired, shots_hit;
    int unique_areas, doors_opened, keys_acquired, pickups_beneficial, repetitive_detections;
    int completed;
    double distance_traveled;
    float reward_explore, reward_doors, reward_keys, reward_pickups, reward_combat;
    float reward_level, reward_penalties;
} gd_ep_stats_t;
void gd_grader_reset(void);
void gd_grader_tic(int action);
float gd_grader_reward_m1(void);
void gd_grader_discard(void);
const gd_ep_stats_t *gd_grader_stats(void);

/* Shared competency formula (used for both gameplay ep_comp and paired dream evals). */
static inline float gd_compute_competency(const gd_ep_stats_t *e, int dead)
{
    return 1.5f * (float)e->unique_areas
         + 2.5f * (float)e->doors_opened
         + 4.0f * (float)e->keys_acquired
         + 1.0f * (float)e->pickups_beneficial
         + 0.08f * (float)e->damage_dealt
         + 6.0f * (float)e->kills
         + 50.0f * (float)e->completed
         + 0.002f * (float)e->distance_traveled
         - 0.15f * (float)e->repetitive_detections
         - (dead ? 3.0f : 0.0f);
}

typedef struct gd_status {
    int episode;             /* 1-based */
    int skill_cli;           /* 1..5 */
    int dreams, keeps, rollbacks, aborts;
    int step;                /* decisions so far */
    float last_loss_pre, last_loss_post;
    float loss_hist[64]; int loss_hist_n;
    float reward_hist[64]; int reward_hist_n;
    const char *last_outcome;   /* "KEEP", "ROLLBACK", "ABORT", "SKIP", "-" */
    char journal_head[65];
    char weights_digest[65];
    size_t params;
    /* action */
    int action; float confidence; float probs[GD_NACTIONS];
    float hemi_agree;        /* cosine of final-cycle L/R block outputs, -1..1 */
    /* numeric affect indices (pure Genesis, not language) */
    float stability;         /* 0..1 */
    float stability_trend;   /* change vs previous */
    const char *affect;      /* numeric affect state label */
    float idx_conf, idx_agree, idx_reward, idx_calm;  /* 0..1 components */
    /* PCHIE probe result on the mapped distribution */
    int probe_determined;
    double probe_coverage;
    int probe_top;
    uint8_t probe_rel[34];
    double probe_abs[34];
    /* doom */
    gd_doom_state_t doom;
    int survival_tics;
    float ep_reward;
    float ep_reward_intrinsic;
    /* Project Marine M5 + WANDER panel & telemetry fields */
    const char *arm;         /* "m0".."m4" */
    const char *wander_arm;  /* "w0".."w4" */
    int learn_enabled;
    int loaded_weights;
    const char *dream_reason;
    /* M5.4 separated competency telemetry */
    float ep_comp;           /* actual gameplay episode competency */
    float rolling_ep_comp;   /* true rolling EMA of actual gameplay ep_comp */
    float parent_eval_comp;  /* contemporaneous parent eval score */
    float cand_eval_comp;    /* contemporaneous candidate eval score */
    float eval_delta;        /* cand_eval_comp - parent_eval_comp */
    int   eval_digest_mismatches;
    gd_ep_stats_t ep;        /* live episode stats from the grader */
    goal_state_t goal;       /* M5.3 goal state */
    wander_state_t wander;   /* M5.2 WANDER telemetry state */
    /* M6 sensory expansion telemetry */
    uint32_t m6_flags;
    m6_telemetry_t m6;
} gd_status_t;

typedef struct gd_learner gd_learner_t;
typedef float (*gd_comp_eval_fn)(void *ctx, gd_learner_t *L, const void *model_handle,
                                 uint64_t *out_digests, int max_digests, int *out_n_digests);

gd_learner_t *gd_learner_create(const char *save_dir, int threads, uint64_t seed);
void gd_learner_configure(gd_learner_t *L, gd_arm_t arm, wander_arm_t warm, float temp);
void gd_learner_set_eps_comp(gd_learner_t *L, float eps_comp);
void gd_learner_set_eval(gd_learner_t *L, gd_comp_eval_fn fn, void *ctx);
void gd_learner_set_m6_config(gd_learner_t *L, const m6_config_t *cfg);
int  gd_learner_save_weights(gd_learner_t *L, const char *path);
int  gd_learner_load_weights(gd_learner_t *L, const char *path);
int  gd_learner_load_weights_checked(gd_learner_t *L, const char *path, int strict_schema, m6_ckpt_meta_t *out_meta);
void gd_learner_set_learn(gd_learner_t *L, int enabled);
/* M7 hand-hold: demonstration steps (hh_step_t array) mixed into dream training batches. */
void gd_learner_set_handhold(gd_learner_t *L, const void *steps, int n, float mix);
long gd_learner_handhold_batch_samples(const gd_learner_t *L);
long gd_learner_handhold_batch_total(const gd_learner_t *L);
const char *gd_learner_dream_reason(gd_learner_t *L);
void gd_learner_free(gd_learner_t *L);

/* Choose action from tokens (split_idx = 27 when goal tokens occupy [27..31], else 32). */
int  gd_learner_act(gd_learner_t *L, const int32_t tok[GD_TOKENS], gd_status_t *st, int explore);
/* Deterministic greedy forward pass for M5 competency evaluation on a candidate or parent model. */
int  gd_learner_act_model(gd_learner_t *L, const void *model_handle, const int32_t tok[GD_TOKENS]);
/* Deterministic seeded stochastic (epsilon-greedy) forward pass for M5 stochastic eval protocol. */
int  gd_learner_act_model_stochastic(gd_learner_t *L, const void *model_handle,
                                     const int32_t tok[GD_TOKENS], float eps, uint64_t *rng_state);

void gd_learner_record_full(gd_learner_t *L, const int32_t tok[GD_TOKENS], int action,
                            uint32_t goal_id, float hemi_conf, float imm_reward,
                            int goal_done, int terminal);

void gd_learner_dream(gd_learner_t *L, gd_status_t *st, float episode_reward, float ep_comp);

/* M7 priority #6: held-out evaluation hook, called inside each dream gate with the
 * parent model and the tested candidate before the candidate is kept or freed. */
typedef void (*gd_heldout_eval_fn)(void *ctx, gd_learner_t *L, const void *parent_model,
                                  const void *cand_model, int accepted);
void gd_learner_set_legacy_parity(gd_learner_t *L, int enabled);
void gd_learner_set_last_legacy_reward(gd_learner_t *L, float legacy_total);
void gd_learner_set_heldout(gd_learner_t *L, gd_heldout_eval_fn fn, void *ctx);

/* M7 priority #7: persistent counters across restarts. */
void gd_learner_restore_counters(gd_learner_t *L, int dreams, int keeps, int rollbacks, int aborts,
                                 float rolling_ep_comp, int ep_comp_count);
void gd_learner_get_rolling(const gd_learner_t *L, float *rolling_ep_comp, int *ep_comp_count);
const char *gd_learner_ckpt_path(const gd_learner_t *L);
void gd_learner_status(gd_learner_t *L, gd_status_t *st);
int  gd_learner_verify_journal(gd_learner_t *L);
const char *gd_learner_journal_path(gd_learner_t *L);
double gd_learner_train_seconds(gd_learner_t *L);

/* M5.4/M5.5 inspection helpers for regression testing */
const void *gd_learner_model_handle(const gd_learner_t *L);
void gd_learner_baseline_state(const gd_learner_t *L, int *has_base, float *mean, float *std, uint32_t *count);

const char *gd_arm_name(gd_arm_t arm);

/* ---- rendering ---- */
typedef struct gd_canvas { uint32_t *px; int w, h; } gd_canvas_t;
void gd_render_doom_pane(gd_canvas_t *c, int dw, int dh);
void gd_render_doom_pane_obs(gd_canvas_t *c, int dw, int dh, const uint32_t *obs_rgb320x200);
void gd_render_panel(gd_canvas_t *c, int x0, int y0, int pw, int ph, const gd_status_t *st,
                     int threads, const char *wad_name, double tics_per_sec);

#endif
