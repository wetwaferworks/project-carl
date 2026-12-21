/* sensory_m6.c - Project CARL M6 Sensory Expansion engine.
 * Pure C11, STRICTLY ZERO Doom engine headers, zero mutexes, deterministic.
 * Operates exclusively on rendered 320x200 pixels, stereo PCM audio, and control data. */
#include "sensory_m6.h"

#include <math.h>
#include <stddef.h>
#include <string.h>

static void ws_tic(sensory_m6_t *m, const uint8_t *pix, const uint32_t *pal);
static float clampf(float v, float lo, float hi)
{
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

void sensory_m6_init(sensory_m6_t *m, const m6_config_t *cfg)
{
    memset(m, 0, sizeof(*m));
    if (cfg) m->cfg = *cfg;
    else m6_config_init_default(&m->cfg);
    sound_radar_init(&m->radar, m->cfg.radar_decay_tics);
    sensory_m6_reset(m);
}

void sensory_m6_reset(sensory_m6_t *m)
{
    m6_config_t saved = m->cfg;
    int ws_keep = m->ws_enabled; /* M8: wall-awareness setting survives episode resets */
    memset(m, 0, sizeof(*m));
    m->cfg = saved;
    sound_radar_init(&m->radar, m->cfg.radar_decay_tics);
    m->prev_health = -1;
    m->prev_armor  = -1;
    m->prev_ammo   = -1;
    m->tel.ammo_remaining = -1;
    m->tel.ammo_depletion_tic = -1;
    m->tel.damage_response_latency = -1.0f;
    m->ws_enabled = ws_keep;
}

/* Pixel-only enemy detector over the 320x168 gameplay viewport (excludes bottom-center weapon sprite).
 * Combines warm/organic/blood/muzzle foreground color saliency with ego-motion-aware temporal motion. */
static void update_enemy_detector(sensory_m6_t *m,
                                  const uint8_t *pix, const uint32_t *pal,
                                  int action_is_turn, int action_is_move)
{
    /* Downsample 320x168 -> 80x42 luma and accumulate per-sector cues (L:0..26, C:27..52, R:53..79) */
    uint8_t cur_view[80 * 42];
    int color_hits[3] = {0, 0, 0};
    int blood_hits[3] = {0, 0, 0};
    int sector_px[3]  = {0, 0, 0};
    long diff_sum[3]  = {0, 0, 0};
    int diff_cnt[3]   = {0, 0, 0};

    for (int gy = 0; gy < 42; gy++) {
        int y = gy * 4 + 2; /* 2..166 */
        for (int gx = 0; gx < 80; gx++) {
            int x = gx * 4 + 2; /* 2..318 */
            uint32_t c = pal[pix[y * 320 + x]];
            int r = (int)((c >> 16) & 255u);
            int g = (int)((c >> 8) & 255u);
            int b = (int)(c & 255u);
            uint8_t luma = (uint8_t)((r * 77 + g * 150 + b * 29) >> 8);
            cur_view[gy * 80 + gx] = luma;

            /* Restrict foreground detection to mid-viewport band (y=44..148)
             * and exclude CARL's own weapon sprite (x=112..208, y=104..167). */
            if (y < 44 || y > 148) continue;
            if (y >= 104 && x >= 112 && x <= 208) continue;

            int sec = (gx < 27) ? 0 : (gx < 53 ? 1 : 2);
            sector_px[sec]++;

            /* Foreground monster/blood/muzzle color contrast cues (suppressed during heavy pain flash) */
            if (m->hud.pain_flash < 0.30f) {
                /* Warm red/blood/imp-fireball/muzzle-flash contrast against grey/tan walls */
                if ((r > g + 26 && r > b + 32 && r > 75) ||
                    (r > 205 && g > 165 && b < 115)) {
                    color_hits[sec]++;
                    if (r > g + 55 && r > b + 55 && r > 110) blood_hits[sec]++;
                }
            }

            if (m->have_prev_view) {
                int d = (int)luma - (int)m->prev_view[gy * 80 + gx];
                if (d < 0) d = -d;
                diff_sum[sec] += d;
                diff_cnt[sec]++;
            }
        }
    }

    memcpy(m->prev_view, cur_view, sizeof(cur_view));
    m->have_prev_view = 1;

    float motion[3] = {0.0f, 0.0f, 0.0f};
    float mean_motion = 0.0f;
    for (int s = 0; s < 3; s++) {
        motion[s] = diff_cnt[s] ? ((float)diff_sum[s] / (float)diff_cnt[s]) / 45.0f : 0.0f;
        mean_motion += motion[s];
    }
    mean_motion /= 3.0f;

    /* Compute per-sector saliency scores */
    float scores[3] = {0.0f, 0.0f, 0.0f};
    for (int s = 0; s < 3; s++) {
        float c_ratio = sector_px[s] ? (float)color_hits[s] / (float)sector_px[s] : 0.0f;
        float b_ratio = sector_px[s] ? (float)blood_hits[s] / (float)sector_px[s] : 0.0f;
        float color_score = clampf(c_ratio * 9.0f + b_ratio * 12.0f, 0.0f, 1.0f);

        /* Ego-motion suppression: turning pans the entire viewport, so only
         * localized excess motion above the frame mean counts as sprite motion. */
        float local_motion = motion[s] - mean_motion * (action_is_turn ? 1.15f : (action_is_move ? 0.85f : 0.35f));
        if (local_motion < 0.0f) local_motion = 0.0f;
        float motion_weight = action_is_turn ? 0.25f : 0.55f;
        float motion_score = clampf(local_motion * 1.8f, 0.0f, 1.0f);

        scores[s] = clampf(0.65f * color_score + motion_weight * motion_score, 0.0f, 1.0f);
        m->sector_scores[s] = scores[s];
    }

    int best_s = 0;
    float best_v = scores[0];
    float second_v = 0.0f;
    for (int s = 1; s < 3; s++) {
        if (scores[s] > best_v) {
            second_v = best_v;
            best_v = scores[s];
            best_s = s;
        } else if (scores[s] > second_v) {
            second_v = scores[s];
        }
    }

    /* Honest uncertainty classification */
    if (!m->hud.hud_visible || m->hud.pain_flash >= 0.55f) {
        m->enemy_vis = ENEMY_VIS_UNKNOWN;
        m->enemy_conf = 0.0f;
        m->tel.enemy_detect_unknown_frames++;
    } else if (best_v >= 0.42f && (best_v - second_v >= 0.08f || best_v >= 0.65f)) {
        m->enemy_vis = (best_s == 0) ? ENEMY_VIS_LEFT :
                       (best_s == 1) ? ENEMY_VIS_CENTER : ENEMY_VIS_RIGHT;
        m->enemy_conf = best_v;
        m->tel.enemies_visually_detected++;
    } else if (best_v >= 0.18f || (action_is_turn && mean_motion > 0.35f)) {
        m->enemy_vis = ENEMY_VIS_UNKNOWN;
        m->enemy_conf = best_v;
        m->tel.enemy_detect_unknown_frames++;
    } else {
        m->enemy_vis = ENEMY_VIS_NONE;
        m->enemy_conf = 1.0f - best_v;
    }
}

void sensory_m6_tic(sensory_m6_t *m,
                    const uint8_t *pix320x200, const uint32_t *pal256,
                    const int16_t *pcm_stereo, uint32_t pcm_frames,
                    int action_is_fire, int action_is_turn,
                    int action_is_move, int action_is_strafe,
                    int current_tic)
{
    if (!m) return;

    /* 1. Visual Sound Radar (strictly stereo PCM output) */
    sound_radar_tic(&m->radar, pcm_stereo, pcm_frames);

    /* 2. Pixel-Only HUD Reader (strictly 320x200 framebuffer pixels) */
    pixel_hud_read(pix320x200, pal256, &m->hud);

    /* 3. Pixel-Only Enemy Detector (strictly 320x168 viewport pixels + control data) */
    update_enemy_detector(m, pix320x200, pal256, action_is_turn, action_is_move);
    ws_tic(m, pix320x200, pal256);

    /* Decay nociception signal deterministically per simulation tic */
    float decay_step = (m->cfg.damage_decay_tics > 0)
                     ? (1.0f / (float)m->cfg.damage_decay_tics) : (1.0f / 35.0f);
    m->damage_signal -= decay_step;
    if (m->damage_signal < 0.0f) m->damage_signal = 0.0f;

    if (m->post_attack_tics > 0) m->post_attack_tics--;
    if (m->elim_watch_tics > 0) m->elim_watch_tics--;
    if (action_is_fire) m->prev_fire_tics = 12;
    else if (m->prev_fire_tics > 0) m->prev_fire_tics--;

    /* 4. Synthetic Nociception (Damage Awareness) & Armor Tracking */
    if (m->hud.hud_visible && m->hud.health >= 0) {
        if (m->have_prev_hud && m->prev_health >= 0) {
            if (m->hud.health < m->prev_health) {
                int lost = m->prev_health - m->hud.health;
                m->tel.damage_events++;
                m->tel.health_lost_total += (uint32_t)lost;

                /* Update decaying nociception signal */
                m->damage_signal = clampf(m->damage_signal + (float)lost / 50.0f, 0.0f, 1.0f);
                if (m->damage_signal > m->tel.damage_signal_peak) {
                    m->tel.damage_signal_peak = m->damage_signal;
                }

                /* Start response latency & post-attack threat-scan window */
                if (!m->awaiting_response) {
                    m->awaiting_response = 1;
                    m->damage_tic = current_tic;
                }
                m->post_attack_tics = m->cfg.post_attack_window_tics;
                m->attack_scan_counted = 0;
                m->attack_acq_counted = 0;
                m->elim_counted_this_window = 0;

                /* Optional bounded damage reward shaping */
                if (m->cfg.flags & M6_FLAG_DAMAGE_SHAPING) {
                    float pen = -(float)lost * m->cfg.damage_penalty_scale;
                    if (pen < -m->cfg.damage_penalty_step_cap) pen = -m->cfg.damage_penalty_step_cap;
                    float rem = -m->cfg.damage_penalty_ep_cap - m->tel.reward_damage_penalty;
                    if (rem < 0.0f) {
                        if (pen < rem) pen = rem;
                        m->tel.reward_damage_penalty += pen;
                        m->pending_dmg_penalty += pen;
                    }
                }
            }
            /* Pickups (health > prev_health) are explicitly ignored as non-damage. */
        }
        m->prev_health = m->hud.health;
    }

    if (m->hud.hud_visible && m->hud.armor >= 0) {
        if (m->have_prev_hud && m->prev_armor >= 0 && m->hud.armor < m->prev_armor) {
            m->tel.armor_lost_total += (uint32_t)(m->prev_armor - m->hud.armor);
        }
        m->prev_armor = m->hud.armor;
    }

    /* Measure response latency to first responsive action after observed damage */
    if (m->awaiting_response) {
        if (action_is_turn || action_is_strafe || action_is_fire || action_is_move) {
            int lat = current_tic - m->damage_tic;
            if (lat < 0) lat = 0;
            m->latency_sum += (double)lat;
            m->latency_count++;
            m->tel.damage_response_latency = (float)(m->latency_sum / (double)m->latency_count);
            m->awaiting_response = 0;
        } else if (current_tic - m->damage_tic > m->cfg.post_attack_window_tics) {
            m->awaiting_response = 0;
        }
    }

    /* 5. Ammunition Conservation (pixel-HUD + control data only) */
    if (m->hud.hud_visible) {
        if (m->hud.ammo >= 0) m->tel.ammo_remaining = m->hud.ammo;
        if (m->have_prev_hud) {
            int weapon_switched = 0;
            if (m->hud.ammo_blank != m->prev_ammo_blank) {
                weapon_switched = 1;
            } else if (m->hud.arms_mask != m->prev_arms_mask &&
                       m->hud.ammo >= 0 && m->prev_ammo >= 0 &&
                       m->hud.ammo != m->prev_ammo && m->prev_fire_tics == 0) {
                /* Picked up new weapon & auto-switched to a different ammo pool */
                weapon_switched = 1;
            } else if (m->hud.weapon_sig != m->prev_weapon_sig &&
                       m->prev_fire_tics == 0 &&
                       m->hud.ammo >= 0 && m->prev_ammo >= 0 &&
                       m->hud.ammo < m->prev_ammo) {
                /* Ammo dropped without any recent fire button -> weapon switch */
                weapon_switched = 1;
            }

            if (!weapon_switched && !m->hud.ammo_blank &&
                m->hud.ammo >= 0 && m->prev_ammo >= 0) {
                if (m->hud.ammo < m->prev_ammo) {
                    int spent = m->prev_ammo - m->hud.ammo;
                    m->tel.ammo_expended += (uint32_t)spent;
                    if (m->hud.ammo == 0 && m->tel.ammo_depletion_tic < 0) {
                        m->tel.ammo_depletion_tic = current_tic;
                    }
                    /* Classify shot target visibility honestly.
                     * M7 fix B: the HUD ammo digit updates on the same tic the muzzle
                     * flash / firing sprite lights up the central cone, so the current
                     * frame's enemy_vis reads CENTER for almost every live shot. Judge
                     * the threat from the preceding tics (before the flash) instead, and
                     * only a verified CENTER threat counts as a justified shot. Melee
                     * (ammo blank) never reaches this branch because it spends no ammo. */
                    int prior_center = 0;
                    {
                        int avail = m->vis_hist_n < 12 ? m->vis_hist_n : 12;
                        for (int k = 1; k <= avail && k <= 10; k++) {
                            int idx = (m->vis_hist_n - k) % 12;
                            if (idx < 0) idx += 12;
                            if (m->vis_hist[idx] == (uint8_t)ENEMY_VIS_CENTER) { prior_center = 1; break; }
                        }
                    }
                    m->tel.ammo_live_drops++;
                    if (!prior_center) {
                        m->tel.shots_without_visible_enemy++;
                        m->tel.ammo_waste_rounds += (uint32_t)spent;
                        if (m->cfg.flags & M6_FLAG_AMMO_SHAPING) {
                            float pen = -m->cfg.ammo_waste_penalty * (float)spent;
                            float rem = -m->cfg.ammo_penalty_ep_cap - m->tel.reward_ammo_penalty;
                            if (rem < 0.0f) {
                                if (pen < rem) pen = rem;
                                m->tel.reward_ammo_penalty += pen;
                                m->pending_ammo_penalty += pen;
                            }
                        }
                    }
                    (void)0;
                } else if (m->hud.ammo > m->prev_ammo) {
                    m->tel.ammo_acquired += (uint32_t)(m->hud.ammo - m->prev_ammo);
                }
            }
        }
        if (m->hud.ammo >= 0) m->prev_ammo = m->hud.ammo;
        m->prev_ammo_blank = m->hud.ammo_blank;
        m->prev_arms_mask  = m->hud.arms_mask;
        m->prev_weapon_sig = m->hud.weapon_sig;
        m->have_prev_hud = 1;
    }

    /* 6. Post-Attack Threat-Scan & Elimination Reward Tracking (pixel-only + control data) */
    if (m->post_attack_tics > 0) {
        if (action_is_turn && !m->attack_scan_counted) {
            m->tel.post_attack_scans++;
            m->attack_scan_counted = 1;
        }
        if (m->enemy_vis == ENEMY_VIS_CENTER && !m->attack_acq_counted) {
            m->tel.post_attack_acquisitions++;
            m->attack_acq_counted = 1;
            if (m->cfg.flags & M6_FLAG_COMBAT_SHAPING) {
                float bon = m->cfg.combat_acq_bonus;
                float rem = m->cfg.combat_bonus_ep_cap - m->tel.reward_combat_response_bonus;
                if (rem > 0.0f) {
                    if (bon > rem) bon = rem;
                    m->tel.reward_combat_response_bonus += bon;
                    m->pending_combat_bonus += bon;
                }
            }
        }
        /* Start pixel-only elimination watch when firing at a visually acquired center threat */
        if (action_is_fire && m->enemy_vis == ENEMY_VIS_CENTER && !m->elim_counted_this_window) {
            if (m->elim_watch_tics == 0) {
                m->elim_turned_away = 0;
                m->elim_watch_wsig = m->hud.weapon_sig;
            }
            m->elim_watch_tics = 16;
            if (m->sector_scores[1] > m->elim_watch_base_score) {
                m->elim_watch_base_score = m->sector_scores[1];
            }
        }
        /* M7 fix A: a turn or strafe during the watch moves the view off the target
         * azimuth, so a later disappearance is not evidence of elimination. */
        if (m->elim_watch_tics > 0 && (action_is_turn || action_is_strafe)) {
            m->elim_turned_away = 1;
        }
        /* Confirm elimination if center foreground target collapses after firing */
        if (m->elim_watch_tics > 0 && !m->elim_counted_this_window &&
            m->elim_watch_base_score >= 0.42f &&
            m->sector_scores[1] <= m->elim_watch_base_score * 0.45f &&
            m->enemy_vis == ENEMY_VIS_NONE) {
            /* M7 fix A: reject disappearances caused by turning/strafing away, and
             * muzzle-flash decay (the firing weapon sprite differs from the resting
             * sprite seen once the flash ends), and require the target not to have
             * slid into a side sector (forward-cone continuity). */
            int side_took_target = (m->sector_scores[0] >= 0.42f || m->sector_scores[2] >= 0.42f);
            int flash_decay = (m->hud.weapon_sig != m->elim_watch_wsig);
            if (m->elim_turned_away || side_took_target) {
                m->tel.eliminations_rejected_turnaway++;
                m->elim_counted_this_window = 1;
                m->elim_watch_tics = 0;
                m->elim_watch_base_score = 0.0f;
            } else if (flash_decay) {
                m->tel.eliminations_rejected_flash++;
                m->elim_counted_this_window = 1;
                m->elim_watch_tics = 0;
                m->elim_watch_base_score = 0.0f;
            } else {
            m->tel.post_attack_eliminations++;
            m->elim_counted_this_window = 1;
            m->elim_watch_tics = 0;
            m->elim_watch_base_score = 0.0f;
            if (m->cfg.flags & M6_FLAG_COMBAT_SHAPING) {
                float bon = m->cfg.combat_elim_bonus;
                float rem = m->cfg.combat_bonus_ep_cap - m->tel.reward_combat_response_bonus;
                if (rem > 0.0f) {
                    if (bon > rem) bon = rem;
                    m->tel.reward_combat_response_bonus += bon;
                    m->pending_combat_bonus += bon;
                }
            }
            }
        }
    }

    /* M7 fix B: remember this tic's pixel-only enemy visibility for the next tics. */
    m->vis_hist[m->vis_hist_n % 12] = (uint8_t)m->enemy_vis;
    m->vis_hist_n++;
}

float sensory_m6_consume_shaping_reward(sensory_m6_t *m)
{
    if (!m) return 0.0f;
    float r = m->pending_dmg_penalty + m->pending_ammo_penalty + m->pending_combat_bonus;
    m->pending_dmg_penalty  = 0.0f;
    m->pending_ammo_penalty = 0.0f;
    m->pending_combat_bonus = 0.0f;
    return r;
}

void sensory_m6_snapshot_telemetry(const sensory_m6_t *m, m6_telemetry_t *out)
{
    if (!m || !out) return;
    *out = m->tel;
    out->audio_events_detected      = m->radar.audio_events_detected;
    out->audio_direction_confidence = sound_radar_mean_confidence(&m->radar);
    out->audio_intensity            = sound_radar_mean_intensity(&m->radar);
    out->audio_events_expired       = m->radar.audio_events_expired;
    out->audio_observation_digest   = m->radar.audio_observation_digest;
}

static void fill_bar(uint32_t *fb, int x0, int y0, int w, int h, float frac, uint32_t fg, uint32_t bg)
{
    frac = clampf(frac, 0.0f, 1.0f);
    int fw = (int)((float)w * frac);
    for (int y = y0; y < y0 + h; y++) {
        if (y < 0 || y >= 200) continue;
        for (int x = x0; x < x0 + w; x++) {
            if (x < 0 || x >= 320) continue;
            fb[y * 320 + x] = (x - x0 < fw) ? fg : bg;
        }
    }
}

void sensory_m6_render_obs_frame(const sensory_m6_t *m,
                                 const uint8_t *pix320x200, const uint32_t *pal256,
                                 uint32_t *out_rgb320x200)
{
    for (int i = 0; i < 320 * 200; i++) {
        out_rgb320x200[i] = pal256[pix320x200[i]] & 0xFFFFFFu;
    }
    if (!m) return;

    /* 1. Visual Sound Radar overlay (top-center) */
    if (m->cfg.flags & M6_FLAG_SOUND_RADAR) {
        sound_radar_render_overlay(&m->radar, out_rgb320x200, 320, 200);
    }

    /* 2. Synthetic Nociception damage-awareness bar (top-left) */
    if (m->cfg.flags & M6_FLAG_DAMAGE_OBS) {
        fill_bar(out_rgb320x200, 4, 2, 42, 8, m->damage_signal, 0xF04848u, 0x181014u);
    }

    /* 3. Ammunition availability bar (next to damage bar) */
    if (m->cfg.flags & M6_FLAG_AMMO_OBS) {
        float ammo_f = (m->hud.ammo >= 0) ? clampf((float)m->hud.ammo / 50.0f, 0.0f, 1.0f) : 0.0f;
        uint32_t col = (m->hud.ammo < 0) ? 0x606878u : 0xF0C040u;
        fill_bar(out_rgb320x200, 50, 2, 42, 8, ammo_f, col, 0x141820u);
    }

    /* 4. Pixel-only enemy sector indicator (top-right: L / C / R / ?) */
    if (m->cfg.flags & M6_FLAG_ENEMY_DETECT) {
        uint32_t cL = (m->enemy_vis == ENEMY_VIS_LEFT)   ? 0xFF5040u : 0x182028u;
        uint32_t cC = (m->enemy_vis == ENEMY_VIS_CENTER) ? 0xFF3020u : 0x182028u;
        uint32_t cR = (m->enemy_vis == ENEMY_VIS_RIGHT)  ? 0xFF5040u : 0x182028u;
        uint32_t cU = (m->enemy_vis == ENEMY_VIS_UNKNOWN)? 0xE8B838u : 0x182028u;
        fill_bar(out_rgb320x200, 232, 2, 20, 8, 1.0f, cL, cL);
        fill_bar(out_rgb320x200, 254, 2, 20, 8, 1.0f, cC, cC);
        fill_bar(out_rgb320x200, 276, 2, 20, 8, 1.0f, cR, cR);
        fill_bar(out_rgb320x200, 298, 2, 18, 8, 1.0f, cU, cU);
    }
}

void sensory_m6_tokens_from_rgb32(const uint32_t *rgb320x200, int32_t tok[32])
{
    const int cw = 320 / 8; /* 40 */
    const int ch = 200 / 4; /* 50 */
    for (int gy = 0; gy < 4; gy++) {
        for (int gx = 0; gx < 8; gx++) {
            unsigned long sum = 0, n = 0;
            for (int y = gy * ch; y < (gy + 1) * ch; y += 2) {
                for (int x = gx * cw; x < (gx + 1) * cw; x += 2) {
                    uint32_t c = rgb320x200[y * 320 + x];
                    unsigned r = (c >> 16) & 255u, g = (c >> 8) & 255u, b = c & 255u;
                    sum += (r * 77u + g * 150u + b * 29u) >> 8;
                    n++;
                }
            }
            tok[gy * 8 + gx] = (int32_t)((sum / n) >> 1);
        }
    }
}

void sensory_m6_tokens_from_rgb27(const uint32_t *rgb320x200, int32_t tok27[27])
{
    for (int gy = 0; gy < 3; gy++) {
        int y0 = gy * 200 / 3, y1 = (gy + 1) * 200 / 3;
        for (int gx = 0; gx < 9; gx++) {
            int x0 = gx * 320 / 9, x1 = (gx + 1) * 320 / 9;
            unsigned long sum = 0, n = 0;
            for (int y = y0; y < y1; y += 2) {
                for (int x = x0; x < x1; x += 2) {
                    uint32_t c = rgb320x200[y * 320 + x];
                    unsigned r = (c >> 16) & 255u, g = (c >> 8) & 255u, b = c & 255u;
                    sum += (r * 77u + g * 150u + b * 29u) >> 8;
                    n++;
                }
            }
            tok27[gy * 9 + gx] = n ? (int32_t)((sum / n) >> 1) : 0;
        }
    }
}

const char *sensory_m6_enemy_vis_name(enemy_vis_t v)
{
    switch (v) {
    case ENEMY_VIS_LEFT:    return "LEFT";
    case ENEMY_VIS_CENTER:  return "CENTER";
    case ENEMY_VIS_RIGHT:   return "RIGHT";
    case ENEMY_VIS_UNKNOWN: return "UNKNOWN";
    default:                return "NONE";
    }
}


/* ---- M8 WALL_AWARENESS: pixel-only wall-fixation detector ----
 * Center-viewport inter-frame luma flow over the 80x42 downsampled view
 * (gx 20..59, gy 6..33 => x ~82..238, y ~26..134), excluding the weapon sprite box.
 * A decision step counts as "fixated" only when CARL kept trying to MOVE
 * (forward/back/strafe held) while the center view barely changed, and he was
 * neither turning (rotation is not fixation) nor pressing USE (door/switch work)
 * nor standing still (stationary observation is never penalized). */
#define WS_LOW_FLOW     0.024f  /* mean |dluma|/255 per tic-pair below this = stagnant view */
#define WS_GRACE_STEPS  4       /* fixated decision steps allowed before penalties start */
#define WS_PENALTY      0.02f   /* per penalized decision step */
#define WS_ESCAPE_BONUS 0.05f
#define WS_ESCAPE_COOLDOWN 35   /* decision steps (~4 s) between escape bonuses */
#define WS_EP_ESCAPE_CAP 0.50f

void sensory_m6_set_wall_awareness(sensory_m6_t *m, int enabled) { if (m) m->ws_enabled = enabled ? 1 : 0; }

void sensory_m6_set_controls(sensory_m6_t *m, int key_move, int key_turn, int key_use)
{
    if (!m) return;
    m->ws_key_move = key_move ? 1 : 0;
    m->ws_key_turn = key_turn ? 1 : 0;
    m->ws_key_use = key_use ? 1 : 0;
}

static void ws_tic(sensory_m6_t *m, const uint8_t *pix, const uint32_t *pal)
{
    /* Runs after update_enemy_detector stored the current view in prev_view, so keep
     * our own previous copy. */
    uint8_t cur[40 * 28];
    int k = 0;
    for (int gy = 6; gy < 34; gy++) {
        int y = gy * 4 + 2;
        for (int gx = 20; gx < 60; gx++) {
            int x = gx * 4 + 2;
            uint32_t c = pal[pix[y * 320 + x]];
            int r = (int)((c >> 16) & 255u), g = (int)((c >> 8) & 255u), b = (int)(c & 255u);
            cur[k++] = (uint8_t)((r * 77 + g * 150 + b * 29) >> 8);
        }
    }
    if (m->ws_flow_n >= 0 && m->have_prev_view && m->ws_have_prev) {
        long sum = 0;
        for (int i = 0; i < 40 * 28; i++) {
            int d = (int)cur[i] - (int)m->ws_prev[i];
            sum += d < 0 ? -d : d;
        }
        m->ws_flow_sum += (double)sum / (double)(40 * 28 * 255);
        m->ws_flow_n++;
    }
    memcpy(m->ws_prev, cur, sizeof cur);
    m->ws_have_prev = 1;
    m->ws_dec_tics++;
    if (m->ws_key_move) m->ws_dec_move++;
    if (m->ws_key_turn) m->ws_dec_turn++;
    if (m->ws_key_use) m->ws_dec_use++;
}

float sensory_m6_wall_decision(sensory_m6_t *m, float center_flow)
{
    if (!m) return 0.0f;
    float flow = center_flow;
    if (m->ws_flow_n > 0) flow = (float)(m->ws_flow_sum / (double)m->ws_flow_n);
    int tics = m->ws_dec_tics > 0 ? m->ws_dec_tics : 1;
    int attempted_move = m->ws_dec_move * 2 >= tics;   /* movement held for most of the step */
    int turning = m->ws_dec_turn > 0;
    int using = m->ws_dec_use > 0;
    int fixated = attempted_move && !turning && !using && m->ws_flow_n > 0 && flow < WS_LOW_FLOW;
    float delta = 0.0f;
    if (m->ws_cooldown > 0) m->ws_cooldown--;
    if (fixated) {
        m->ws_streak++;
        if (m->ws_streak > WS_GRACE_STEPS) {
            delta = -WS_PENALTY;
            m->ws_stare_tics += tics;
            m->ws_penalty_total += (double)delta;
        }
    } else {
        /* Breaking out: only a turn or fresh translational flow after a penalized streak pays,
         * and only outside the cooldown, capped per episode. */
        if (m->ws_streak > WS_GRACE_STEPS && (turning || flow >= WS_LOW_FLOW * 3.0f) && m->ws_cooldown == 0) {
            float b = WS_ESCAPE_BONUS;
            if (m->ws_escape_total + b > WS_EP_ESCAPE_CAP) b = (float)(WS_EP_ESCAPE_CAP - m->ws_escape_total);
            if (b > 0.0f) {
                delta = b;
                m->ws_escape_total += (double)b;
                m->ws_escape_count++;
            }
            m->ws_cooldown = WS_ESCAPE_COOLDOWN;
        }
        m->ws_streak = 0;
    }
    m->ws_flow_sum = 0.0;
    m->ws_flow_n = 0;
    m->ws_dec_move = m->ws_dec_turn = m->ws_dec_use = m->ws_dec_tics = 0;
    if (!m->ws_enabled) return 0.0f;
    return delta;
}
