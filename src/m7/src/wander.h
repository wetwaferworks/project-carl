/* wander.h - WANDER: Weighted Adaptive Novelty-Driven Environmental Reconnaissance.
 * Project Marine M5: windowed spatial progress gating & transient render-flash suppression.
 * Pure C11, bounded memory, deterministic init/reset, zero mutexes.
 * Clean-room implementation by Wet Wafer Works (Gizmo spec, Cortana impl). */
#ifndef WANDER_H
#define WANDER_H

#include <stdint.h>

typedef enum {
    WANDER_IDLE = 0,
    WANDER_EXPLORE,
    WANDER_INVESTIGATE,
    WANDER_NAVIGATE,
    WANDER_ENGAGE,
    WANDER_RECOVER
} wander_mode_t;

typedef enum {
    WANDER_ARM_W0 = 0, /* WANDER off (curiosity weight 0) */
    WANDER_ARM_W1,     /* Random exploration control (higher temp/eps, no novelty reward) */
    WANDER_ARM_W2,     /* Observation novelty rewards only */
    WANDER_ARM_W3,     /* Novelty + windowed spatial progress & flash suppression */
    WANDER_ARM_W4      /* Full WANDER with goal priority integration */
} wander_arm_t;

typedef struct {
    uint32_t mode;
    uint32_t ticks_in_mode;

    uint32_t observations_seen;
    uint32_t novel_observations;
    uint32_t repeated_observations;
    uint32_t suppressed_observations;
    uint32_t stagnation_ticks;

    float novelty;
    float curiosity;
    float repetition;
    float progress;
    float exploration_weight;
    float exploration_reward;
} wander_state_t;

#define WANDER_HIST_SIZE 512
#define WANDER_RECENT_RING 16
#define WANDER_PROG_WINDOW 12
#define WANDER_OBS_LEN 32

typedef struct {
    uint64_t sig;
    uint16_t count;
    uint16_t last_step;
} wander_hist_entry_t;

typedef struct {
    wander_state_t st;
    wander_arm_t arm;
    float base_weight;
    float episode_cap;
    float episode_reward_sum;

    wander_hist_entry_t hist[WANDER_HIST_SIZE];
    uint64_t recent_sigs[WANDER_RECENT_RING];
    int recent_actions[WANDER_RECENT_RING];
    int recent_pos;
    int recent_fill;

    /* M5.2: Windowed spatial progress ring (grading/gating only, never exposed to policy) */
    double win_x[WANDER_PROG_WINDOW];
    double win_y[WANDER_PROG_WINDOW];
    int win_areas[WANDER_PROG_WINDOW];
    int win_pos;
    int win_fill;
    double last_x, last_y;
    int have_last_pos;
    int no_progress_streak;
    int fire_cooldown;

    int32_t last_obs[WANDER_OBS_LEN];
    int have_last;
    int last_action;
    int same_action_streak;
    int low_diff_streak;
    int oscillation_hits;

    /* M7 priority #5: intrinsic reward recalibration (--m7-intrinsic-recal, OFF by default) */
    int intrinsic_recal;
    float legacy_reward_sum;   /* M5/M6 capped intrinsic sum (episode_cap = 8.0) */
    float raw_reward_sum;      /* uncapped intrinsic sum before any cap or curve */
    float recal_reward_sum;    /* smooth recalibrated intrinsic sum */
    float last_legacy_step;    /* legacy (capped) step reward, fed to the goal layer for parity */
    float last_raw_step;       /* uncapped step reward */
} wander_ctx_t;

void wander_set_intrinsic_recal(wander_ctx_t *w, int enabled);
float wander_last_legacy_step(const wander_ctx_t *w);

void wander_init(wander_ctx_t *w, wander_arm_t arm, float curiosity_weight);
void wander_reset(wander_ctx_t *w);

/* Advance WANDER by one decision step.
 * player_x, player_y (Doom map units) and unique_areas are used strictly for
 * M5.2 windowed spatial progress gating and are never fed to the policy network.
 * action_is_fire: 1 if GD_FIRE was chosen this step. */
float wander_step(wander_ctx_t *w, const int32_t obs[WANDER_OBS_LEN], int action,
                  int action_is_turn, int action_is_move, int action_is_fire,
                  double player_x, double player_y, int unique_areas,
                  float goal_priority_suppress, int threat_active,
                  float *out_frame_diff);

const char *wander_mode_name(uint32_t mode);
const char *wander_arm_name(wander_arm_t arm);

#endif
