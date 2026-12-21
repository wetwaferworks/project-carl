/* sound_radar.c - Project CARL M6 Visual Sound Radar.
 * Pure C11, zero Doom engine headers, zero mutexes, deterministic tick-based decay.
 * Consumes ONLY player-audible stereo int16 PCM output. */
#include "sound_radar.h"

#include <math.h>
#include <string.h>

static uint64_t sr_fnv1a_u32(uint64_t h, uint32_t v)
{
    for (int i = 0; i < 4; i++) {
        h ^= (uint64_t)((v >> (i * 8)) & 0xFFu);
        h *= 1099511628211ULL;
    }
    return h;
}

static float clamp01(float v)
{
    if (v < 0.0f) return 0.0f;
    if (v > 1.0f) return 1.0f;
    return v;
}

void sound_radar_init(sound_radar_t *sr, int decay_tics)
{
    memset(sr, 0, sizeof(*sr));
    sr->decay_tics = (decay_tics > 0) ? decay_tics : 35;
    sr->audio_observation_digest = 14695981039346656037ULL;
}

void sound_radar_reset(sound_radar_t *sr)
{
    int dt = sr->decay_tics > 0 ? sr->decay_tics : 35;
    sound_radar_init(sr, dt);
}

static void add_blip(sound_radar_t *sr, sr_dir_t dir, float pan, float intensity, float conf)
{
    int slot = -1;
    int oldest_age = -1;
    for (int i = 0; i < SR_MAX_BLIPS; i++) {
        if (!sr->blips[i].active) { slot = i; break; }
        if (sr->blips[i].age_tics > oldest_age) {
            oldest_age = sr->blips[i].age_tics;
            slot = i;
        }
    }
    if (slot < 0) slot = 0;
    sr->blips[slot].active     = 1u;
    sr->blips[slot].dir        = dir;
    sr->blips[slot].pan        = pan;
    sr->blips[slot].intensity  = clamp01(intensity);
    sr->blips[slot].confidence = clamp01(conf);
    sr->blips[slot].age_tics   = 0;
    sr->blips[slot].max_tics   = sr->decay_tics;
}

void sound_radar_tic(sound_radar_t *sr, const int16_t *pcm_stereo, uint32_t n_frames)
{
    /* 1. Age and expire existing blips deterministically by tick */
    for (int i = 0; i < SR_MAX_BLIPS; i++) {
        if (!sr->blips[i].active) continue;
        sr->blips[i].age_tics++;
        if (sr->blips[i].age_tics >= sr->blips[i].max_tics) {
            sr->blips[i].active = 0u;
            sr->audio_events_expired++;
        }
    }
    if (sr->onset_cooldown > 0) sr->onset_cooldown--;

    /* 2. Analyze player-audible stereo PCM mix */
    double sum_l = 0.0, sum_r = 0.0, sum_side = 0.0;
    if (pcm_stereo && n_frames > 0u) {
        for (uint32_t i = 0; i < n_frames; i++) {
            double l = (double)pcm_stereo[i * 2u + 0u] / 32768.0;
            double r = (double)pcm_stereo[i * 2u + 1u] / 32768.0;
            double side = 0.5 * (l - r);
            sum_l += l * l;
            sum_r += r * r;
            sum_side += side * side;
        }
    }
    float rms_l = (n_frames > 0u) ? (float)sqrt(sum_l / (double)n_frames) : 0.0f;
    float rms_r = (n_frames > 0u) ? (float)sqrt(sum_r / (double)n_frames) : 0.0f;
    float total_rms = 0.5f * (rms_l + rms_r);
    /* Scale RMS into perceptual [0,1] intensity (Doom SFX typical RMS 0.02..0.45) */
    float intensity = clamp01(total_rms * 2.8f);

    /* Audible event onset detection */
    const float audible_thresh = 0.03f;
    int is_onset = (intensity >= audible_thresh) &&
                   ((intensity > sr->prev_rms * 1.35f + 0.025f) ||
                    (sr->prev_rms < audible_thresh && sr->onset_cooldown == 0));

    /* M7 fix C: stereo-differential (side) energy |L-R|/2 is immune to CARL's own
     * centered self-action sounds (weapon, footsteps: L == R), which only add to the
     * common-mode (L+R)/2. Direction and confidence are derived from the side signal,
     * so an off-center sound stays localizable underneath loud centered self-noise. */
    float side_rms = (n_frames > 0u) ? (float)sqrt(sum_side / (double)n_frames) : 0.0f;
    float side_level = clamp01(side_rms * 2.8f * 2.0f);
    if (intensity >= audible_thresh || side_level >= 0.012f) {
        float denom = rms_l + rms_r + 1e-6f;
        float pan_mix = (rms_r - rms_l) / denom; /* -1 (left) .. +1 (right) */
        /* Side fraction relative to the louder channel recovers the pan of the
         * panned component; bounded to [-1, 1]. */
        float louder = rms_l > rms_r ? rms_l : rms_r;
        float pan_side = (rms_r >= rms_l ? 1.0f : -1.0f) * (louder > 1e-6f ? (2.0f * side_rms / louder) : 0.0f);
        if (pan_side > 1.0f) pan_side = 1.0f;
        if (pan_side < -1.0f) pan_side = -1.0f;
        float pan = fabsf(pan_side) > fabsf(pan_mix) ? pan_side : pan_mix;
        float abs_pan = fabsf(pan);
        if (intensity < audible_thresh) intensity = side_level;
        float snr = clamp01((intensity - audible_thresh) / 0.25f);
        /* Honest uncertainty: mono/equal L-R or very weak signal cannot reliably
         * resolve horizontal direction (and stereo can never resolve front vs back). */
        sr_dir_t dir;
        float conf;
        float side_snr = clamp01(side_level / 0.06f);
        if (side_rms < 0.0008f || abs_pan < 0.06f) {
            dir = SR_DIR_UNKNOWN;
            conf = clamp01(abs_pan * 2.0f * snr * (side_rms < 0.0008f ? 0.25f : 1.0f));
            pan = 0.0f;
        } else if (snr < 0.15f && side_snr < 0.15f) {
            dir = SR_DIR_UNKNOWN;
            conf = clamp01(abs_pan * 2.0f * snr);
            pan = 0.0f;
        } else {
            if (snr < side_snr) snr = side_snr;
            conf = clamp01((0.30f + 0.70f * clamp01((abs_pan - 0.06f) / 0.45f)) * (0.4f + 0.6f * snr));
            if (pan <= -0.30f)      dir = SR_DIR_LEFT;
            else if (pan < -0.06f)  dir = SR_DIR_CENTER_LEFT;
            else if (pan >= 0.30f)  dir = SR_DIR_RIGHT;
            else                    dir = SR_DIR_CENTER_RIGHT;
        }

        if (is_onset && sr->onset_cooldown == 0) {
            add_blip(sr, dir, pan, intensity, conf);
            sr->audio_events_detected++;
            sr->onset_cooldown = 4; /* ~114ms refractory to avoid double-counting one sound */
        }
        sr->conf_sum += (double)conf;
        sr->conf_samples++;
        sr->intensity_sum += (double)intensity;
        sr->intensity_samples++;
    }
    sr->prev_rms = intensity;

    /* 3. Aggregate decayed sector energies across active blips */
    float s_l = 0.0f, s_c = 0.0f, s_r = 0.0f, s_u = 0.0f;
    float best_w = 0.0f;
    sr_dir_t best_dir = SR_DIR_NONE;
    float best_conf = 0.0f;
    float max_int = 0.0f;

    for (int i = 0; i < SR_MAX_BLIPS; i++) {
        const sr_blip_t *b = &sr->blips[i];
        if (!b->active) continue;
        float recency = 1.0f - (float)b->age_tics / (float)(b->max_tics > 0 ? b->max_tics : 1);
        if (recency < 0.0f) recency = 0.0f;
        float w = b->intensity * recency;
        if (w > max_int) max_int = w;
        if (w > best_w) {
            best_w = w;
            best_dir = b->dir;
            best_conf = b->confidence * recency;
        }
        switch (b->dir) {
        case SR_DIR_LEFT:         s_l = clamp01(s_l + w); break;
        case SR_DIR_CENTER_LEFT:  s_l = clamp01(s_l + 0.5f * w); s_c = clamp01(s_c + 0.6f * w); break;
        case SR_DIR_CENTER_RIGHT: s_r = clamp01(s_r + 0.5f * w); s_c = clamp01(s_c + 0.6f * w); break;
        case SR_DIR_RIGHT:        s_r = clamp01(s_r + w); break;
        case SR_DIR_UNKNOWN:      s_u = clamp01(s_u + w); break;
        default: break;
        }
    }

    sr->sector_left    = s_l;
    sr->sector_center  = s_c;
    sr->sector_right   = s_r;
    sr->sector_unknown = s_u;
    sr->cur_dir        = best_dir;
    sr->cur_intensity  = max_int;
    sr->cur_confidence = best_conf;

    /* 4. Deterministic observation digest over quantized radar state */
    uint32_t q = ((uint32_t)(s_l * 255.0f) & 0xFFu)
               | (((uint32_t)(s_c * 255.0f) & 0xFFu) << 8)
               | (((uint32_t)(s_r * 255.0f) & 0xFFu) << 16)
               | (((uint32_t)(s_u * 255.0f) & 0xFFu) << 24);
    sr->audio_observation_digest = sr_fnv1a_u32(sr->audio_observation_digest, q);
}

static void sr_fill_rect(uint32_t *fb, int w, int h, int x0, int y0, int rw, int rh, uint32_t col)
{
    for (int y = y0; y < y0 + rh; y++) {
        if (y < 0 || y >= h) continue;
        for (int x = x0; x < x0 + rw; x++) {
            if (x < 0 || x >= w) continue;
            fb[y * w + x] = col;
        }
    }
}

static uint32_t sr_scale_rgb(uint8_t r, uint8_t g, uint8_t b, float f)
{
    f = clamp01(f);
    uint32_t rr = (uint32_t)((float)r * f);
    uint32_t gg = (uint32_t)((float)g * f);
    uint32_t bb = (uint32_t)((float)b * f);
    return (rr << 16) | (gg << 8) | bb;
}

void sound_radar_render_overlay(const sound_radar_t *sr, uint32_t *rgb_fb, int w, int h)
{
    if (!sr || !rgb_fb || w < 120 || h < 24) return;
    /* Compact top-center radar bar: 96x12 at (w/2 - 48, 2).
     * 4 visual blocks: [LEFT] [CENTER] [RIGHT] [UNK?] */
    int ox = (w - 96) / 2;
    int oy = 2;
    sr_fill_rect(rgb_fb, w, h, ox, oy, 96, 12, 0x0C1018u);
    /* Border */
    sr_fill_rect(rgb_fb, w, h, ox, oy, 96, 1, 0x384860u);
    sr_fill_rect(rgb_fb, w, h, ox, oy + 11, 96, 1, 0x384860u);

    /* Left sector (cyan/blue) */
    uint32_t col_l = sr_scale_rgb(80, 220, 255, 0.12f + 0.88f * sr->sector_left);
    sr_fill_rect(rgb_fb, w, h, ox + 2, oy + 2, 24, 8, col_l);

    /* Center sector (green) */
    uint32_t col_c = sr_scale_rgb(90, 245, 130, 0.12f + 0.88f * sr->sector_center);
    sr_fill_rect(rgb_fb, w, h, ox + 28, oy + 2, 24, 8, col_c);

    /* Right sector (cyan/blue) */
    uint32_t col_r = sr_scale_rgb(80, 220, 255, 0.12f + 0.88f * sr->sector_right);
    sr_fill_rect(rgb_fb, w, h, ox + 54, oy + 2, 24, 8, col_r);

    /* Unknown-direction indicator (amber) */
    uint32_t col_u = sr_scale_rgb(255, 190, 50, 0.10f + 0.90f * sr->sector_unknown);
    sr_fill_rect(rgb_fb, w, h, ox + 80, oy + 2, 14, 8, col_u);
}

float sound_radar_mean_confidence(const sound_radar_t *sr)
{
    if (!sr || sr->conf_samples == 0u) return 0.0f;
    return (float)(sr->conf_sum / (double)sr->conf_samples);
}

float sound_radar_mean_intensity(const sound_radar_t *sr)
{
    if (!sr || sr->intensity_samples == 0u) return 0.0f;
    return (float)(sr->intensity_sum / (double)sr->intensity_samples);
}

const char *sound_radar_dir_name(sr_dir_t d)
{
    switch (d) {
    case SR_DIR_LEFT:         return "LEFT";
    case SR_DIR_CENTER_LEFT:  return "C_LEFT";
    case SR_DIR_CENTER_RIGHT: return "C_RIGHT";
    case SR_DIR_RIGHT:        return "RIGHT";
    case SR_DIR_UNKNOWN:      return "UNKNOWN";
    default:                  return "NONE";
    }
}
