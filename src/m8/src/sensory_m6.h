/* sensory_m6.h - Project CARL M6 Sensory Expansion engine.
 * Combines:
 *   1. Visual Sound Radar (stereo PCM output only)
 *   2. Synthetic Nociception / Damage Awareness (pixel-HUD only)
 *   3. Ammunition Conservation (pixel-HUD + control data only)
 *   4. Pixel-Only Enemy Detection & Post-Attack Threat-Scan/Elimination
 *
 * STRICTLY ZERO DOOM ENGINE ACCESS: consumes ONLY 320x200 rendered pixels,
 * 48 kHz stereo PCM audio output, and CARL's own control actions.
 * Pure C11, zero mutexes, deterministic tick-based operation. */
#ifndef SENSORY_M6_H
#define SENSORY_M6_H

#include <stdint.h>

#include "m6_config.h"
#include "sound_radar.h"
#include "pixel_hud.h"

typedef enum {
    ENEMY_VIS_NONE = 0,
    ENEMY_VIS_LEFT,
    ENEMY_VIS_CENTER,
    ENEMY_VIS_RIGHT,
    ENEMY_VIS_UNKNOWN
} enemy_vis_t;

typedef struct m6_telemetry {
    /* Sound radar */
    uint32_t audio_events_detected;
    float    audio_direction_confidence;
    float    audio_intensity;
    uint32_t audio_events_expired;
    uint64_t audio_observation_digest;
    /* Synthetic nociception / damage awareness */
    uint32_t damage_events;
    uint32_t health_lost_total;
    uint32_t armor_lost_total;
    float    damage_signal_peak;
    float    damage_response_latency; /* mean tics to responsive action, -1 if none */
    float    reward_damage_penalty;   /* <= 0 */
    /* Ammunition conservation */
    uint32_t ammo_expended;
    uint32_t ammo_acquired;
    int      ammo_remaining;          /* last observed HUD ammo, -1 if unknown */
    uint32_t shots_without_visible_enemy;
    uint32_t shots_visibility_unknown;
    int      ammo_depletion_tic;      /* first tic ammo reached 0, -1 if never */
    float    reward_ammo_penalty;     /* <= 0 */
    /* Pixel-only enemy detection & post-attack combat response */
    uint32_t enemies_visually_detected;
    uint32_t enemy_detect_unknown_frames;
    uint32_t post_attack_scans;
    uint32_t post_attack_acquisitions;
    uint32_t post_attack_eliminations;
    float    reward_combat_response_bonus; /* >= 0 */
    /* M7 telemetry */
    uint32_t eliminations_rejected_turnaway; /* disappearance candidates rejected: turned/strafed away */
    uint32_t eliminations_rejected_flash;    /* disappearance candidates rejected: muzzle-flash decay */
    uint32_t ammo_live_drops;                /* HUD ammo decreases counted as live-ammo expenditure */
    uint32_t ammo_waste_rounds;              /* live rounds spent without a verified central-cone threat */
} m6_telemetry_t;

typedef struct sensory_m6 {
    m6_config_t   cfg;
    sound_radar_t radar;
    pixel_hud_t   hud;
    /* Damage awareness state */
    int           have_prev_hud;
    int           prev_health;
    int           prev_armor;
    float         damage_signal;       /* 0..1 decaying nociception signal */
    int           awaiting_response;
    int           damage_tic;
    double        latency_sum;
    uint32_t      latency_count;
    /* Ammo state */
    int           prev_ammo;
    int           prev_ammo_blank;
    uint8_t       prev_arms_mask;
    uint32_t      prev_weapon_sig;
    int           prev_fire_tics;      /* countdown for recent fire command */
    /* Enemy detector state (80x42 downsampled previous viewport luma) */
    uint8_t       prev_view[80 * 42];
    int           have_prev_view;
    enemy_vis_t   enemy_vis;
    float         enemy_conf;
    float         sector_scores[3];    /* L, C, R */
    /* Post-attack threat-scan & elimination window */
    int           post_attack_tics;
    int           attack_scan_counted;
    int           attack_acq_counted;
    int           elim_watch_tics;
    float         elim_watch_base_score;
    int           elim_counted_this_window;
    /* M7 fix A: forward-cone continuity + weapon-sprite (muzzle flash) state during the watch */
    int           elim_turned_away;
    uint32_t      elim_watch_wsig;
    /* M7 fix B: recent pre-flash threat history (enemy_vis ring, last 12 tics) */
    uint8_t       vis_hist[12];
    int           vis_hist_n;
    uint32_t      ammo_live_drops;
    uint32_t      ammo_waste_rounds;
    /* Per-step shaping deltas (accumulated between decisions, consumed once per step) */
    float         pending_dmg_penalty;
    float         pending_ammo_penalty;
    float         pending_combat_bonus;
    /* Episode telemetry */
    m6_telemetry_t tel;
    /* M8 wall awareness (pixel-only) */
    int    ws_enabled;
    int    ws_key_move, ws_key_turn, ws_key_use; /* control keys held at this tic */
    int    ws_dec_move, ws_dec_turn, ws_dec_use, ws_dec_tics; /* keys seen during the current decision */
    uint8_t ws_prev[40 * 28];
    int    ws_have_prev;
    double ws_flow_sum;
    int    ws_flow_n;
    int    ws_streak;          /* consecutive fixated decision steps */
    int    ws_grace_used;      /* decision steps of grace already consumed in this streak */
    int    ws_cooldown;        /* decision steps until another escape bonus is allowed */
    float  ws_pending;         /* shaping delta accumulated since last decision */
    long   ws_stare_tics;      /* tics inside penalized fixation */
    double ws_penalty_total;   /* sum of penalties (<= 0) */
    double ws_escape_total;    /* sum of escape bonuses */
    long   ws_escape_count;
    int    ws_last_decision_penalized;
} sensory_m6_t;

/* M8: enable/disable wall-awareness shaping (default OFF inside the struct; runner sets it). */
void sensory_m6_set_wall_awareness(sensory_m6_t *m, int enabled);
/* M8: record CARL's control keys for the tic about to be simulated (move = forward/back/strafe). */
void sensory_m6_set_controls(sensory_m6_t *m, int key_move, int key_turn, int key_use);
/* M8: called once per decision step. Updates the fixation streak and returns the bounded
 * shaping delta for this decision (penalty <= 0, escape bonus >= 0). */
float sensory_m6_wall_decision(sensory_m6_t *m, float center_flow);

void sensory_m6_init(sensory_m6_t *m, const m6_config_t *cfg);
void sensory_m6_reset(sensory_m6_t *m);

/* Advance M6 sensory pipeline by 1 simulation tic using STRICTLY:
 * - 320x200 rendered framebuffer pixels + palette
 * - 48 kHz stereo PCM audio output
 * - CARL's own control action flags
 * - simulation tic index */
void sensory_m6_tic(sensory_m6_t *m,
                    const uint8_t *pix320x200, const uint32_t *pal256,
                    const int16_t *pcm_stereo, uint32_t pcm_frames,
                    int action_is_fire, int action_is_turn,
                    int action_is_move, int action_is_strafe,
                    int current_tic);

/* Consume and return the bounded M6 reward shaping delta for the current decision step.
 * Returns 0.0f whenever all shaping flags are OFF. */
float sensory_m6_consume_shaping_reward(sensory_m6_t *m);

/* Finalize/refresh snapshot of episode telemetry struct. */
void sensory_m6_snapshot_telemetry(const sensory_m6_t *m, m6_telemetry_t *out);

/* Render 320x200 XRGB8888 observational framebuffer with enabled M6 visual overlays
 * (sound radar, damage/ammo/enemy indicator bars). */
void sensory_m6_render_obs_frame(const sensory_m6_t *m,
                                 const uint8_t *pix320x200, const uint32_t *pal256,
                                 uint32_t *out_rgb320x200);

/* Downsample 320x200 XRGB8888 observational framebuffer to 32 (8x4) or 27 (9x3) brightness tokens. */
void sensory_m6_tokens_from_rgb32(const uint32_t *rgb320x200, int32_t tok[32]);
void sensory_m6_tokens_from_rgb27(const uint32_t *rgb320x200, int32_t tok27[27]);

const char *sensory_m6_enemy_vis_name(enemy_vis_t v);

#endif /* SENSORY_M6_H */
