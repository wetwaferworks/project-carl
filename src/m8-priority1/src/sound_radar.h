/* sound_radar.h - Project CARL M6 Visual Sound Radar.
 * Operates STRICTLY on player-audible stereo PCM output (no Doom engine access).
 * Zero mutexes, deterministic tick-based decay, headless-compatible overlay. */
#ifndef SOUND_RADAR_H
#define SOUND_RADAR_H

#include <stddef.h>
#include <stdint.h>

#define SR_MAX_BLIPS 8

typedef enum {
    SR_DIR_NONE = 0,
    SR_DIR_LEFT,
    SR_DIR_CENTER_LEFT,
    SR_DIR_CENTER_RIGHT,
    SR_DIR_RIGHT,
    SR_DIR_UNKNOWN
} sr_dir_t;

typedef struct sr_blip {
    uint8_t  active;
    sr_dir_t dir;
    float    pan;          /* -1.0 (left) .. +1.0 (right), 0.0 when UNKNOWN */
    float    intensity;    /* 0.0 .. 1.0 */
    float    confidence;   /* 0.0 .. 1.0 (low -> SR_DIR_UNKNOWN) */
    int      age_tics;
    int      max_tics;
} sr_blip_t;

typedef struct sound_radar {
    int       decay_tics;
    sr_blip_t blips[SR_MAX_BLIPS];
    float     prev_rms;
    int       onset_cooldown;
    /* Current instantaneous summary */
    sr_dir_t  cur_dir;
    float     cur_intensity;
    float     cur_confidence;
    float     sector_left;    /* 0..1 decayed energy */
    float     sector_center;  /* 0..1 decayed energy */
    float     sector_right;   /* 0..1 decayed energy */
    float     sector_unknown; /* 0..1 decayed energy */
    /* Episode telemetry */
    uint32_t  audio_events_detected;
    uint32_t  audio_events_expired;
    double    conf_sum;
    uint32_t  conf_samples;
    double    intensity_sum;
    uint32_t  intensity_samples;
    uint64_t  audio_observation_digest;
} sound_radar_t;

void sound_radar_init(sound_radar_t *sr, int decay_tics);
void sound_radar_reset(sound_radar_t *sr);

/* Advance sound radar by one simulation tic using strictly player-audible stereo int16 PCM. */
void sound_radar_tic(sound_radar_t *sr, const int16_t *pcm_stereo, uint32_t n_frames);

/* Render deterministic visual radar overlay onto a 320x200 XRGB8888 observational framebuffer. */
void sound_radar_render_overlay(const sound_radar_t *sr, uint32_t *rgb_fb, int w, int h);

/* Summary helpers for telemetry */
float sound_radar_mean_confidence(const sound_radar_t *sr);
float sound_radar_mean_intensity(const sound_radar_t *sr);
const char *sound_radar_dir_name(sr_dir_t d);

#endif /* SOUND_RADAR_H */
