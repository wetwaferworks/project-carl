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
int  gd_doom_tic(uint32_t pad);                   /* one 35 Hz tic; 0 ok, -1 error */
int  gd_doom_error(void);                         /* non-zero if Doom core recorded an error */
void gd_doom_state(gd_doom_state_t *out);
const uint8_t *gd_doom_pixels(void);              /* 320x200 indexed, FRONT slot */
const uint32_t *gd_doom_palette(void);           /* 256 XRGB8888 */
uint64_t gd_doom_video_hash(void);
uint32_t gd_action_pad(int action);
const char *gd_action_name(int action);

/* Downsample the 320x200 frame to 32 brightness tokens (0..127). */
void gd_tokens_from_frame(const uint8_t *pix, const uint32_t *pal, int32_t tok[GD_TOKENS]);

/* ---- Genesis learner ---- */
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
} gd_status_t;

typedef struct gd_learner gd_learner_t;
#define GD_DIR_STRICT    0
#define GD_DIR_RESUME    1
#define GD_DIR_OVERWRITE 2
gd_learner_t *gd_learner_create(const char *save_dir, int threads, uint64_t seed);
gd_learner_t *gd_learner_create_ex(const char *save_dir, int threads, uint64_t seed, int dir_mode);
int  gd_learner_save_checkpoint(gd_learner_t *L);
/* Optional UDEC16 headroom initialization for fresh runs (off by
 * default). Only the UDEC16 learner acts on it; the FP32 learner ignores it. */
void gd_learner_use_u16_headroom(int on);
/* Train/validation split rule: 1 when decision i of n in episode ep_id
 * is a validation decision. */
int  gd_decision_is_val(uint32_t ep_id, int i, int n);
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
