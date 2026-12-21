/* m6_config.h - Project CARL M6 Sensory Expansion configuration, schema versioning,
 * and deterministic config hashing.
 * Strictly zero Doom engine includes. Pure C11, deterministic. */
#ifndef M6_CONFIG_H
#define M6_CONFIG_H

#include <stddef.h>
#include <stdint.h>

#define M6_OBS_SCHEMA_VERSION 6u
#define M6_CKPT_MAGIC         0x364D4350u /* "PCM6" */

/* Independently configurable M6 feature flags (all default OFF = 0) */
enum {
    M6_FLAG_SOUND_RADAR    = 1u << 0,
    M6_FLAG_DAMAGE_OBS     = 1u << 1,
    M6_FLAG_DAMAGE_SHAPING = 1u << 2,
    M6_FLAG_AMMO_OBS       = 1u << 3,
    M6_FLAG_AMMO_SHAPING   = 1u << 4,
    M6_FLAG_ENEMY_DETECT   = 1u << 5,
    M6_FLAG_COMBAT_SHAPING = 1u << 6
};

#define M6_FLAGS_SENSORY_ALL (M6_FLAG_SOUND_RADAR | M6_FLAG_DAMAGE_OBS |                               M6_FLAG_AMMO_OBS    | M6_FLAG_ENEMY_DETECT)

typedef struct m6_config {
    uint32_t flags;                  /* bitmask of M6_FLAG_* (default 0) */
    uint32_t obs_schema_version;     /* M6_OBS_SCHEMA_VERSION when flags!=0, else 5 */
    int      radar_decay_tics;       /* default 35 (1.0s at 35 Hz) */
    int      damage_decay_tics;      /* default 35 (1.0s) */
    int      post_attack_window_tics;/* default 140 (4.0s) */
    /* Bounded reward-shaping parameters */
    float    damage_penalty_scale;   /* default 0.02 per HP lost */
    float    damage_penalty_step_cap;/* default 0.50 max penalty per step */
    float    damage_penalty_ep_cap;  /* default 3.00 max penalty per episode */
    float    ammo_waste_penalty;     /* default 0.05 per confirmed wasteful shot */
    float    ammo_penalty_ep_cap;    /* default 1.50 max penalty per episode */
    float    combat_acq_bonus;       /* default 0.35 per post-attack acquisition */
    float    combat_elim_bonus;      /* default 1.00 per post-attack elimination */
    float    combat_bonus_ep_cap;    /* default 4.00 max combat bonus per episode */
} m6_config_t;

/* Checkpoint compatibility metadata stored in Genesis .gnck extra payload */
typedef struct m6_ckpt_meta {
    uint32_t magic;                  /* M6_CKPT_MAGIC */
    uint32_t obs_schema_version;     /* 5 (M5 parity) or 6 (M6 sensory) */
    uint32_t feature_flags;          /* M6_FLAG_* active when saved */
    uint32_t token_dim;              /* GD_TOKENS (32) */
    uint64_t sensory_cfg_hash;
    uint64_t reward_cfg_hash;
} m6_ckpt_meta_t;

static inline void m6_config_init_default(m6_config_t *c)
{
    c->flags                   = 0u;
    c->obs_schema_version      = 5u; /* M5 parity when all flags OFF */
    c->radar_decay_tics        = 35;
    c->damage_decay_tics       = 35;
    c->post_attack_window_tics = 140;
    c->damage_penalty_scale    = 0.02f;
    c->damage_penalty_step_cap = 0.50f;
    c->damage_penalty_ep_cap   = 3.00f;
    c->ammo_waste_penalty      = 0.05f;
    c->ammo_penalty_ep_cap     = 1.50f;
    c->combat_acq_bonus        = 0.35f;
    c->combat_elim_bonus       = 1.00f;
    c->combat_bonus_ep_cap     = 4.00f;
}

static inline uint64_t m6_fnv1a_bytes(uint64_t h, const void *p, size_t n)
{
    const uint8_t *b = (const uint8_t *)p;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)b[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static inline uint64_t m6_hash_sensory_config(const m6_config_t *c)
{
    uint64_t h = 14695981039346656037ULL;
    uint32_t sf = c->flags & M6_FLAGS_SENSORY_ALL;
    uint32_t sv = (c->flags != 0u) ? M6_OBS_SCHEMA_VERSION : 5u;
    h = m6_fnv1a_bytes(h, &sv, sizeof(sv));
    h = m6_fnv1a_bytes(h, &sf, sizeof(sf));
    h = m6_fnv1a_bytes(h, &c->radar_decay_tics, sizeof(c->radar_decay_tics));
    h = m6_fnv1a_bytes(h, &c->damage_decay_tics, sizeof(c->damage_decay_tics));
    h = m6_fnv1a_bytes(h, &c->post_attack_window_tics, sizeof(c->post_attack_window_tics));
    return h;
}

static inline uint64_t m6_hash_reward_config(const m6_config_t *c)
{
    uint64_t h = 14695981039346656037ULL;
    uint32_t rf = c->flags & (M6_FLAG_DAMAGE_SHAPING | M6_FLAG_AMMO_SHAPING | M6_FLAG_COMBAT_SHAPING);
    h = m6_fnv1a_bytes(h, &rf, sizeof(rf));
    h = m6_fnv1a_bytes(h, &c->damage_penalty_scale, sizeof(c->damage_penalty_scale));
    h = m6_fnv1a_bytes(h, &c->damage_penalty_step_cap, sizeof(c->damage_penalty_step_cap));
    h = m6_fnv1a_bytes(h, &c->damage_penalty_ep_cap, sizeof(c->damage_penalty_ep_cap));
    h = m6_fnv1a_bytes(h, &c->ammo_waste_penalty, sizeof(c->ammo_waste_penalty));
    h = m6_fnv1a_bytes(h, &c->ammo_penalty_ep_cap, sizeof(c->ammo_penalty_ep_cap));
    h = m6_fnv1a_bytes(h, &c->combat_acq_bonus, sizeof(c->combat_acq_bonus));
    h = m6_fnv1a_bytes(h, &c->combat_elim_bonus, sizeof(c->combat_elim_bonus));
    h = m6_fnv1a_bytes(h, &c->combat_bonus_ep_cap, sizeof(c->combat_bonus_ep_cap));
    return h;
}

#endif /* M6_CONFIG_H */
