/* genesis_doom.h - shared types for the Genesis Nightmare Doom experiment.
 * Clean-room experiment by Wet Wafer Works. Uses unmodified copies of
 * Mjolnir Genesis (MIT), Bolt PCHIE emotion probe (MIT) and hs-doom
 * (GPL-2.0-only, derived from id Software DOOM) kept under vendor/. */
#ifndef GENESIS_DOOM_H
#define GENESIS_DOOM_H

#include <stddef.h>
#include <stdint.h>

#define GD_VIEW_W 320
#define GD_VIEW_H 240
#define GD_PANEL_W 320
#define GD_MAX_EP_DECISIONS 8192
#define GD_TOKENS 32          /* 8x4 downsampled cells of the 320x200 frame */
#define GD_GRID_X 8
#define GD_GRID_Y 4
#define GD_THREADS_MAX 32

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
int  gd_doom_reset(uint32_t episode_index);     /* starts E1M1 at the chosen skill */
void gd_doom_tic(uint32_t pad);                   /* one 35 Hz tic */
void gd_doom_state(gd_doom_state_t *out);
const uint8_t *gd_doom_pixels(void);              /* 320x200 indexed, FRONT slot */
const uint32_t *gd_doom_palette(void);           /* 256 XRGB8888 */
uint64_t gd_doom_video_hash(void);
uint32_t gd_action_pad(int action);
const char *gd_action_name(int action);

/* Downsample the 320x200 frame to 32 brightness tokens (0..127). */
void gd_tokens_from_frame(const uint8_t *pix, const uint32_t *pal, int32_t tok[GD_TOKENS]);

/* ---- Genesis learner ---- */
/* ---- Project Marine M1 grader (scoring only; never feeds the policy) ---- */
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

typedef struct gd_status {
    int episode;             /* 1-based */
    int skill_cli;           /* 5 = Nightmare */
    int dreams, keeps, rollbacks, aborts;
    int step;                /* decisions so far */
    float last_loss_pre, last_loss_post;
    float loss_hist[64]; int loss_hist_n;
    float reward_hist[64]; int reward_hist_n;
    const char *last_outcome;   /* "KEEP", "ROLLBACK", "ABORT", "-" */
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
    /* Project Marine M1 panel fields */
    const char *arm;         /* "m0" or "m1" */
    int learn_enabled;
    int loaded_weights;
    const char *dream_reason;
    gd_ep_stats_t ep;        /* live episode stats from the M1 grader */
} gd_status_t;

typedef struct gd_learner gd_learner_t;
gd_learner_t *gd_learner_create(const char *save_dir, int threads, uint64_t seed);
/* load an existing .gnck checkpoint into the model (0 on success) */
int  gd_learner_load_weights(gd_learner_t *L, const char *path);
/* skip dream learning (learning-disabled twin control) */
void gd_learner_set_learn(gd_learner_t *L, int enabled);
const char *gd_learner_dream_reason(gd_learner_t *L);
void gd_learner_free(gd_learner_t *L);
/* choose action from tokens; fills status action/confidence/probs/hemi/affect */
int  gd_learner_act(gd_learner_t *L, const int32_t tok[GD_TOKENS], gd_status_t *st, int explore);
void gd_learner_record(gd_learner_t *L, const int32_t tok[GD_TOKENS], int action, float reward);
/* end of episode: run dreams (learn transactions) and journal them */
void gd_learner_dream(gd_learner_t *L, gd_status_t *st, float episode_reward);
void gd_learner_status(gd_learner_t *L, gd_status_t *st);
int  gd_learner_verify_journal(gd_learner_t *L);
const char *gd_learner_journal_path(gd_learner_t *L);
double gd_learner_train_seconds(gd_learner_t *L);

/* ---- rendering ---- */
typedef struct gd_canvas { uint32_t *px; int w, h; } gd_canvas_t;
/* left pane dw x dh (320x240 or 640x480), panel to its right at panel_w. */
void gd_render_doom_pane(gd_canvas_t *c, int dw, int dh);
void gd_render_panel(gd_canvas_t *c, int x0, int y0, int pw, int ph, const gd_status_t *st,
                     int threads, const char *wad_name, double tics_per_sec);

#endif
