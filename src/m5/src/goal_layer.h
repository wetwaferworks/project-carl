/* goal_layer.h - Project Marine M5.3 Goal Signal Layer.
 * Compact numeric goal hierarchy driven strictly by observable state (no map leakage).
 * Includes bounded persistence, MAINTAIN_RES cooldown, fallback exploration, and
 * explicit completion / expiration / abandonment accounting.
 * Pure C11, bounded memory, deterministic. */
#ifndef GOAL_LAYER_H
#define GOAL_LAYER_H

#include <stdint.h>

typedef enum {
    /* Primary */
    GOAL_COMPLETE_LEVEL = 0,
    /* Intermediate */
    GOAL_EXPLORE,
    GOAL_NAVIGATE,
    GOAL_OPERATE_DOOR,
    GOAL_LOCATE_EXIT,
    GOAL_ACQUIRE_KEY,
    GOAL_MAINTAIN_RESOURCES,
    GOAL_OVERCOME_ENCOUNTER,
    /* Immediate */
    GOAL_AVOID_OBSTRUCTION,
    GOAL_ESCAPE_LOOP,
    GOAL_INTERACT_NEARBY,
    GOAL_RESPOND_THREAT,
    GOAL_COUNT
} goal_id_t;

typedef struct {
    uint32_t goal_id;
    uint32_t parent_goal_id;
    uint32_t elapsed_steps;
    uint32_t timeout_steps;
    float priority;
    float progress;
    float confidence;
    uint8_t active;
    uint8_t completed;
    uint8_t expired;
    uint8_t abandoned;
    /* M5.3 terminal outcome counters */
    uint32_t goals_completed;
    uint32_t goals_expired;
    uint32_t goals_abandoned;
    uint32_t maintain_res_timeouts;
    /* M5.3 MAINTAIN_RES cooldown & deficit tracking */
    uint32_t maintain_res_cooldown;
    uint32_t no_res_progress_steps;
    int last_res_health;
    int last_res_ammo;
    uint8_t res_recovered_since_cd;
} goal_state_t;

typedef struct {
    int health;
    int prev_health;
    int ammo;
    int prev_ammo;
    int damagecount;
    int kills_delta;
    int action;
    int action_is_move;
    int action_is_use;
    uint32_t wander_mode;
    uint32_t stagnation_ticks;
    float novelty;
    float frame_diff;
    float step_reward;
} goal_obs_t;

void goal_init(goal_state_t *g);
void goal_reset(goal_state_t *g);

/* Update goal state from observable signals only. Returns 1 if a goal completed this step. */
int  goal_update(goal_state_t *g, const goal_obs_t *obs);

/* Priority suppression for WANDER (0.0 = full exploration, up to 0.85 = focus on high-priority goal). */
float goal_wander_suppression(const goal_state_t *g);

/* Pack 5 compact numeric goal/WANDER tokens into tail slots [27..31] (all in 0..127). */
void goal_encode_tokens(const goal_state_t *g, uint32_t wander_mode, int32_t out5[5]);

const char *goal_name(uint32_t id);

#endif
