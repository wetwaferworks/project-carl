/* goal_layer.c - Project Marine M5.3 Goal Signal Layer.
 * Calibrated MAINTAIN_RES persistence (max 60 steps) + 120-step cooldown with
 * fallback exploration and explicit completed / expired / abandoned accounting. */
#include "goal_layer.h"
#include "wander.h"

#include <string.h>

#define GOAL_MAINTAIN_RES_TIMEOUT   60u
#define GOAL_MAINTAIN_RES_COOLDOWN 120u
#define GOAL_MAINTAIN_RES_STALL     24u

static float g_clampf(float x, float lo, float hi)
{
    return x < lo ? lo : (x > hi ? hi : x);
}

static void set_goal(goal_state_t *g, uint32_t id, uint32_t parent, uint32_t timeout, float prio)
{
    g->goal_id = id;
    g->parent_goal_id = parent;
    g->elapsed_steps = 0;
    g->timeout_steps = timeout;
    g->priority = prio;
    g->progress = 0.0f;
    g->confidence = 0.5f;
    g->active = 1;
    g->completed = 0;
    g->expired = 0;
    g->abandoned = 0;
    g->no_res_progress_steps = 0;
}

static void preempt_goal(goal_state_t *g, uint32_t id, uint32_t parent, uint32_t timeout, float prio)
{
    if (g->active && !g->completed && !g->expired && !g->abandoned && g->goal_id != id) {
        g->abandoned = 1;
        g->goals_abandoned++;
        if (g->goal_id == GOAL_MAINTAIN_RESOURCES) {
            g->maintain_res_cooldown = GOAL_MAINTAIN_RES_COOLDOWN;
            g->res_recovered_since_cd = 0;
        }
    }
    set_goal(g, id, parent, timeout, prio);
}

void goal_init(goal_state_t *g)
{
    memset(g, 0, sizeof(*g));
    g->last_res_health = 100;
    g->last_res_ammo = 50;
    set_goal(g, GOAL_EXPLORE, GOAL_COMPLETE_LEVEL, 80, 0.50f);
}

void goal_reset(goal_state_t *g)
{
    goal_init(g);
}

int goal_update(goal_state_t *g, const goal_obs_t *o)
{
    int just_completed = 0;
    int just_expired = 0;
    int just_abandoned = 0;
    g->completed = 0;
    g->expired = 0;
    g->abandoned = 0;
    g->elapsed_steps++;

    /* Track cooldown & upward resource recovery for re-arming MAINTAIN_RES */
    if (g->maintain_res_cooldown > 0) {
        g->maintain_res_cooldown--;
        if (o->health > o->prev_health || o->ammo > o->prev_ammo) {
            g->res_recovered_since_cd = 1;
        }
    }

    int hurt = (o->damagecount > 0) || (o->health < o->prev_health);
    int critical_hp = (o->health < 25);
    int low_res = (o->health < 45) || (o->ammo < 6);
    int new_deficit_after_recovery = g->res_recovered_since_cd
        && ((o->health < g->last_res_health && o->health < 45)
         || (o->ammo < g->last_res_ammo && o->ammo < 6));
    int allow_maintain_res = low_res && (g->maintain_res_cooldown == 0 || critical_hp || new_deficit_after_recovery);

    int loop_stuck = (o->wander_mode == WANDER_RECOVER) || (o->stagnation_ticks >= 10);
    int obstructed = (o->action_is_move && o->frame_diff < 0.022f);

    /* 1. Check completion / abandonment / expiration of active goal */
    switch (g->goal_id) {
    case GOAL_RESPOND_THREAT:
        if (o->kills_delta > 0) { g->progress = 1.0f; just_completed = 1; }
        else if (!hurt && g->elapsed_steps >= 8) { g->progress = 1.0f; just_completed = 1; }
        else g->progress = g_clampf((float)g->elapsed_steps / 12.0f, 0.0f, 0.9f);
        break;
    case GOAL_MAINTAIN_RESOURCES:
        if (o->health > o->prev_health || o->ammo > o->prev_ammo || !low_res) {
            g->progress = 1.0f; just_completed = 1;
            g->no_res_progress_steps = 0;
        } else {
            if (o->novelty > 0.5f && o->frame_diff > 0.04f) {
                g->progress = g_clampf(g->progress + 0.05f, 0.0f, 0.9f);
                g->no_res_progress_steps = 0;
            } else {
                g->no_res_progress_steps++;
            }
            /* Abandon MAINTAIN_RES early if no resource pickup progress and stagnating */
            if (!critical_hp && g->no_res_progress_steps >= GOAL_MAINTAIN_RES_STALL && o->stagnation_ticks >= 6) {
                just_abandoned = 1;
            }
        }
        break;
    case GOAL_ESCAPE_LOOP:
        if (o->stagnation_ticks <= 2 && o->frame_diff >= 0.06f) {
            g->progress = 1.0f; just_completed = 1;
        } else {
            g->progress = g_clampf(o->frame_diff * 4.0f, 0.0f, 0.85f);
        }
        break;
    case GOAL_AVOID_OBSTRUCTION:
        if (o->frame_diff >= 0.06f) { g->progress = 1.0f; just_completed = 1; }
        else g->progress = g_clampf(o->frame_diff * 8.0f, 0.0f, 0.8f);
        break;
    case GOAL_OPERATE_DOOR:
    case GOAL_INTERACT_NEARBY:
        if (o->frame_diff >= 0.09f || o->step_reward >= 0.5f) { g->progress = 1.0f; just_completed = 1; }
        else g->progress = g_clampf((float)g->elapsed_steps / 15.0f, 0.0f, 0.8f);
        break;
    case GOAL_EXPLORE:
    case GOAL_NAVIGATE:
    default:
        if (o->novelty > 0.6f && o->frame_diff > 0.04f) g->progress += 0.14f;
        else if (o->frame_diff > 0.04f) g->progress += 0.04f;
        if (g->progress >= 1.0f) { g->progress = 1.0f; just_completed = 1; }
        break;
    }

    if (just_completed) {
        g->completed = 1;
        g->goals_completed++;
    } else if (just_abandoned) {
        g->abandoned = 1;
        g->goals_abandoned++;
        if (g->goal_id == GOAL_MAINTAIN_RESOURCES) {
            g->maintain_res_timeouts++;
            g->maintain_res_cooldown = GOAL_MAINTAIN_RES_COOLDOWN;
            g->res_recovered_since_cd = 0;
        }
    } else if (g->timeout_steps > 0 && g->elapsed_steps >= g->timeout_steps) {
        just_expired = 1;
        g->expired = 1;
        g->goals_expired++;
        if (g->goal_id == GOAL_MAINTAIN_RESOURCES) {
            g->maintain_res_timeouts++;
            g->maintain_res_cooldown = GOAL_MAINTAIN_RES_COOLDOWN;
            g->res_recovered_since_cd = 0;
        }
    }

    /* Recompute allow_maintain_res after any cooldown just started */
    allow_maintain_res = low_res && (g->maintain_res_cooldown == 0 || critical_hp || new_deficit_after_recovery);

    /* 2. Priority-ordered goal selection / preemption with fallback exploration */
    int terminal = just_completed || just_expired || just_abandoned;
    if (hurt && g->goal_id != GOAL_RESPOND_THREAT) {
        if (terminal) set_goal(g, GOAL_RESPOND_THREAT, GOAL_OVERCOME_ENCOUNTER, 25, 0.95f);
        else preempt_goal(g, GOAL_RESPOND_THREAT, GOAL_OVERCOME_ENCOUNTER, 25, 0.95f);
    } else if (terminal) {
        if (hurt) set_goal(g, GOAL_RESPOND_THREAT, GOAL_OVERCOME_ENCOUNTER, 25, 0.95f);
        else if (allow_maintain_res) {
            g->res_recovered_since_cd = 0;
            set_goal(g, GOAL_MAINTAIN_RESOURCES, GOAL_COMPLETE_LEVEL, GOAL_MAINTAIN_RES_TIMEOUT, 0.85f);
        } else if (loop_stuck) set_goal(g, GOAL_ESCAPE_LOOP, GOAL_EXPLORE, 30, 0.80f);
        else if (g->goal_id == GOAL_EXPLORE) set_goal(g, GOAL_NAVIGATE, GOAL_LOCATE_EXIT, 70, 0.55f);
        else set_goal(g, GOAL_EXPLORE, GOAL_COMPLETE_LEVEL, 80, 0.50f);
    } else if (allow_maintain_res && g->priority < 0.85f) {
        g->res_recovered_since_cd = 0;
        preempt_goal(g, GOAL_MAINTAIN_RESOURCES, GOAL_COMPLETE_LEVEL, GOAL_MAINTAIN_RES_TIMEOUT, 0.85f);
    } else if (loop_stuck && g->priority < 0.80f) {
        preempt_goal(g, GOAL_ESCAPE_LOOP, GOAL_EXPLORE, 30, 0.80f);
    } else if (obstructed && g->priority < 0.70f) {
        preempt_goal(g, GOAL_AVOID_OBSTRUCTION, GOAL_NAVIGATE, 16, 0.70f);
    } else if (o->action_is_use && g->priority < 0.65f) {
        preempt_goal(g, GOAL_OPERATE_DOOR, GOAL_NAVIGATE, 20, 0.65f);
    }

    g->last_res_health = o->health;
    g->last_res_ammo = o->ammo;
    g->confidence = g_clampf(0.35f + 0.55f * g->progress + 0.10f * o->novelty, 0.0f, 1.0f);
    return just_completed;
}

float goal_wander_suppression(const goal_state_t *g)
{
    switch (g->goal_id) {
    case GOAL_RESPOND_THREAT:
    case GOAL_OVERCOME_ENCOUNTER:
        return 0.85f;
    case GOAL_MAINTAIN_RESOURCES:
        return 0.55f; /* allow some exploration to locate pickups */
    case GOAL_COMPLETE_LEVEL:
    case GOAL_OPERATE_DOOR:
    case GOAL_ACQUIRE_KEY:
        return 0.50f;
    case GOAL_ESCAPE_LOOP:
    case GOAL_AVOID_OBSTRUCTION:
        return 0.0f;
    default:
        return 0.0f;
    }
}

void goal_encode_tokens(const goal_state_t *g, uint32_t wander_mode, int32_t out5[5])
{
    out5[0] = (int32_t)(g->goal_id % 128u);
    out5[1] = (int32_t)(g->parent_goal_id % 128u);
    out5[2] = (int32_t)(g_clampf(g->priority, 0.0f, 1.0f) * 127.0f + 0.5f);
    out5[3] = (int32_t)(g_clampf(g->progress, 0.0f, 1.0f) * 127.0f + 0.5f);
    out5[4] = (int32_t)((wander_mode % 16u) * 8u);
}

const char *goal_name(uint32_t id)
{
    static const char *const names[GOAL_COUNT] = {
        "COMPLETE_LEVEL",
        "EXPLORE",
        "NAVIGATE",
        "OPERATE_DOOR",
        "LOCATE_EXIT",
        "ACQUIRE_KEY",
        "MAINTAIN_RES",
        "OVERCOME_ENC",
        "AVOID_OBSTRUCT",
        "ESCAPE_LOOP",
        "INTERACT_NEAR",
        "RESPOND_THREAT"
    };
    return id < GOAL_COUNT ? names[id] : "?";
}
