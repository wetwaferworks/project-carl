/* SPDX-License-Identifier: GPL-2.0-only
 * hs_doom.h — Native HandshakeOS pure-C zero-mutex Doom core ABI.
 *
 * Derived from id Software's DOOM (linuxdoom-1.10, GPL-2.0).
 * HandshakeOS 3-phase zero-mutex contract (aligned with hs_core.h):
 *
 *   Phase 0 (Core 0): hs_doom_step_cpu_phase()   advances 1 Doom tic (35 Hz),
 *                     updates game logic + software 320x200 render + SFX mix
 *                     into the BACK snapshot slot.
 *   Barrier (1 core): hs_doom_commit_phase()     publishes BACK -> FRONT.
 *   Phase 1 (Core 1): hs_doom_render_video_phase() reads ONLY FRONT video
 *                     snapshot and stretches 320x200 -> 640x480 XRGB8888
 *                     edge-to-edge (pure integer, no floats).
 *   Phase 2 (Core 2): hs_doom_synth_audio_phase() reads ONLY FRONT audio
 *                     snapshot and emits 48 kHz stereo int16 PCM.
 *
 * No mutexes, no threads, no wall clock, no sockets, no OSS/ALSA.
 */
#ifndef HS_DOOM_H
#define HS_DOOM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HS_DOOM_NATIVE_W       320u
#define HS_DOOM_NATIVE_H       200u
#define HS_DOOM_FB_W           640u
#define HS_DOOM_FB_H           480u
#define HS_DOOM_TICRATE        35u
#define HS_DOOM_AUDIO_RATE     48000u
#define HS_DOOM_AUDIO_MAX      1536u  /* >= ceil(48000/35) = 1372 stereo frames */

/* Unified HandshakeOS pad bits (identical layout to hs_core.h / emu_sys.h). */
enum {
    HS_DOOM_BTN_UP     = 1u << 0,
    HS_DOOM_BTN_DOWN   = 1u << 1,
    HS_DOOM_BTN_LEFT   = 1u << 2,
    HS_DOOM_BTN_RIGHT  = 1u << 3,
    HS_DOOM_BTN_A      = 1u << 4,  /* East  : Fire / Menu Confirm */
    HS_DOOM_BTN_B      = 1u << 5,  /* South : Use / Open / Menu Back */
    HS_DOOM_BTN_X      = 1u << 6,  /* North : Run (Speed) */
    HS_DOOM_BTN_Y      = 1u << 7,  /* West  : Next Weapon */
    HS_DOOM_BTN_L      = 1u << 8,  /* L1    : Strafe Left */
    HS_DOOM_BTN_R      = 1u << 9,  /* R1    : Strafe Right */
    HS_DOOM_BTN_L2     = 1u << 10, /* L2    : Prev Weapon */
    HS_DOOM_BTN_R2     = 1u << 11, /* R2    : Fire (alternate) */
    HS_DOOM_BTN_START  = 1u << 14, /* Start : Menu / Enter */
    HS_DOOM_BTN_SELECT = 1u << 15  /* Select: Automap */
};

typedef enum hs_doom_scale {
    HS_DOOM_SCALE_SHARP   = 0, /* 640x480 edge-to-edge area-weighted sharp bilinear */
    HS_DOOM_SCALE_NEAREST = 1  /* 640x480 edge-to-edge nearest neighbour */
} hs_doom_scale_t;

typedef struct hs_doom_config {
    const char    *wad_path;   /* Path to IWAD (.wad), or NULL if using wad_data */
    const uint8_t *wad_data;   /* Borrowed in-memory IWAD bytes (must outlive core) */
    size_t         wad_len;    /* Byte length of wad_data */
    const char    *pwad_path;  /* Optional PWAD path, or NULL */
    int            zone_mb;    /* Zone memory size in MiB (0 = default 8 MiB) */
    int            quiet;      /* Non-zero suppresses stdout startup chatter */
} hs_doom_config_t;

/* Immutable committed snapshot for one 35 Hz Doom tic (double-buffered). */
typedef struct hs_doom_slot {
    uint8_t  pixels[HS_DOOM_NATIVE_W * HS_DOOM_NATIVE_H]; /* 320x200 indexed */
    uint32_t palette[256];                                /* XRGB8888 LUT    */
    int16_t  pcm[HS_DOOM_AUDIO_MAX * 2u];                 /* 48 kHz stereo   */
    uint32_t pcm_frames;
    uint32_t tic_no;
    uint8_t  gamestate;
    uint8_t  menuactive;
    uint8_t  _pad[2];
} hs_doom_slot_t;

typedef struct hs_doom {
    hs_doom_slot_t slots[2];
    uint32_t       back_idx;
    uint32_t       front_idx;
    uint32_t       prev_pad;
    uint32_t       tic_count;
    uint32_t       audio_err;  /* Bresenham remainder for 48000/35 = 1371 + 3/7 */
    int            cur_weapon;
    int            initialized;
    int            error_code;
    char           error_msg[256];
    /* Precomputed vertical 200 -> 480 integer LUT (horizontal 320 -> 640 is 2x) */
    uint16_t       y0[HS_DOOM_FB_H];
    uint8_t        yw[HS_DOOM_FB_H];
} hs_doom_t;

/* Initialise Doom core and load IWAD (from file path or borrowed memory).
 * Returns 0 on success, non-zero on error (check core->error_msg). */
int  hs_doom_init(hs_doom_t *core, const hs_doom_config_t *cfg);
void hs_doom_shutdown(hs_doom_t *core);

/* Phase 0 (Core 0): advance 1 deterministic Doom tic (35 Hz) into BACK slot. */
void hs_doom_step_cpu_phase(hs_doom_t *core, uint32_t input_bits, int64_t rtc_epoch_sec);

/* Barrier (single thread, phases quiescent): publish BACK -> FRONT. */
void hs_doom_commit_phase(hs_doom_t *core);

/* Phase 1 (Core 1): read-only over FRONT video snapshot -> 640x480 XRGB8888. */
void hs_doom_render_video_phase(const hs_doom_t *core, uint32_t *fb_xrgb8888,
                                size_t fb_stride, hs_doom_scale_t mode);

/* Phase 2 (Core 2): read-only over FRONT audio snapshot -> 48 kHz stereo int16. */
uint32_t hs_doom_synth_audio_phase(const hs_doom_t *core, int16_t *pcm_stereo_i16,
                                   uint32_t max_frames);

/* Deterministic FNV-1a 64 hashes of the committed FRONT snapshots. */
void hs_doom_hash_state(const hs_doom_t *core, uint64_t *video_hash, uint64_t *audio_hash);

/* Convenience single-threaded step: Phase 0 -> Commit -> Phase 1 -> Phase 2. */
void hs_doom_step(hs_doom_t *core, uint32_t input_bits,
                  uint32_t *fb_xrgb8888, hs_doom_scale_t mode,
                  int16_t *pcm_stereo_i16, uint32_t max_pcm_frames,
                  uint32_t *out_pcm_frames);

#ifdef __cplusplus
}
#endif
#endif /* HS_DOOM_H */
