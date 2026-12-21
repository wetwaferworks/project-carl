/* SPDX-License-Identifier: GPL-2.0-only
 * hs_doom.c — HandshakeOS pure-C zero-mutex Doom core implementation.
 */
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hs_doom.h"

/* Upstream Doom headers (pure C) */
#include "doomdef.h"
#include "doomstat.h"
#include "d_event.h"
#include "d_main.h"
#include "m_argv.h"
#include "i_system.h"
#include "i_video.h"
#include "i_sound.h"

/* Internal hooks implemented in i_system.c, i_video.c, i_sound.c, d_main.c, w_wad.c */
extern jmp_buf g_hs_doom_err_jmp;
extern int     g_hs_doom_err_armed;
extern char    g_hs_doom_err_msg[256];

extern void hs_doom_sys_reset_clock(void);
extern void hs_doom_sys_advance_tic(void);
extern void hs_doom_sys_set_quiet(int quiet);
extern void hs_doom_sys_free_zone(void);
extern void hs_doom_video_get_frame(uint8_t *dst_pixels, uint32_t *dst_palette);
extern void hs_doom_sound_mix(int16_t *pcm_stereo, uint32_t n_frames);
extern void hs_doom_register_mem_wad(const uint8_t *data, size_t len);
extern void hs_doom_set_iwad_override(const char *path);
extern void D_DoomMainInit(void);
extern void D_DoomLoopStep(void);

#define HS_FNV64_OFFSET 0xcbf29ce484222325ull
#define HS_FNV64_PRIME  0x00000100000001b3ull

static uint64_t fnv1a64(uint64_t h, const void *data, size_t n)
{
    const uint8_t *p = (const uint8_t *)data;
    size_t i;
    for (i = 0; i < n; i++) {
        h ^= p[i];
        h *= HS_FNV64_PRIME;
    }
    return h;
}

static void init_vertical_lut(hs_doom_t *core)
{
    uint32_t y;
    for (y = 0; y < HS_DOOM_FB_H; y++) {
        /* Exact integer 200 -> 480 mapping in 8.8 fixed point */
        uint32_t pos_fp = ((y * 2u + 1u) * HS_DOOM_NATIVE_H * 256u) / (HS_DOOM_FB_H * 2u);
        if (pos_fp < 128u) pos_fp = 0;
        else pos_fp -= 128u;
        uint32_t y0 = pos_fp >> 8;
        uint32_t w  = pos_fp & 0xFFu;
        if (y0 >= HS_DOOM_NATIVE_H - 1u) {
            y0 = HS_DOOM_NATIVE_H - 1u;
            w  = 0;
        }
        core->y0[y] = (uint16_t)y0;
        core->yw[y] = (uint8_t)w;
    }
}

static void post_key(int key, int down)
{
    event_t ev;
    ev.type  = down ? ev_keydown : ev_keyup;
    ev.data1 = key;
    ev.data2 = 0;
    ev.data3 = 0;
    D_PostEvent(&ev);
}

static void feed_pad_events(hs_doom_t *core, uint32_t pad)
{
    uint32_t prev    = core->prev_pad;
    uint32_t changed = pad ^ prev;
    uint32_t pressed = changed & pad;
    uint32_t released = changed & ~pad;

    /* D-pad: always arrows (works in both menus and gameplay) */
    if (changed & HS_DOOM_BTN_UP)    post_key(KEY_UPARROW,    (pad & HS_DOOM_BTN_UP) != 0);
    if (changed & HS_DOOM_BTN_DOWN)  post_key(KEY_DOWNARROW,  (pad & HS_DOOM_BTN_DOWN) != 0);
    if (changed & HS_DOOM_BTN_LEFT)  post_key(KEY_LEFTARROW,  (pad & HS_DOOM_BTN_LEFT) != 0);
    if (changed & HS_DOOM_BTN_RIGHT) post_key(KEY_RIGHTARROW, (pad & HS_DOOM_BTN_RIGHT) != 0);

    if (menuactive) {
        /* Menu navigation: A or START confirms, B backs out */
        if (pressed  & (HS_DOOM_BTN_A | HS_DOOM_BTN_START)) post_key(KEY_ENTER, 1);
        if (released & (HS_DOOM_BTN_A | HS_DOOM_BTN_START)) post_key(KEY_ENTER, 0);
        if (pressed  & HS_DOOM_BTN_B) post_key(KEY_ESCAPE, 1);
        if (released & HS_DOOM_BTN_B) post_key(KEY_ESCAPE, 0);
    } else if (gamestate != GS_LEVEL) {
        /* Title / demo screen: START or A opens menu */
        if (pressed  & (HS_DOOM_BTN_START | HS_DOOM_BTN_A)) post_key(KEY_ENTER, 1);
        if (released & (HS_DOOM_BTN_START | HS_DOOM_BTN_A)) post_key(KEY_ENTER, 0);
    } else {
        /* Gameplay (RG35XX 2024 layout) */
        if (changed & HS_DOOM_BTN_START)  post_key(KEY_ESCAPE, (pad & HS_DOOM_BTN_START) != 0);
        if (changed & HS_DOOM_BTN_SELECT) post_key(KEY_TAB,    (pad & HS_DOOM_BTN_SELECT) != 0);
        if (changed & (HS_DOOM_BTN_A | HS_DOOM_BTN_R2)) {
            int fire = ((pad & (HS_DOOM_BTN_A | HS_DOOM_BTN_R2)) != 0);
            post_key(KEY_RCTRL, fire);
        }
        if (changed & HS_DOOM_BTN_B) post_key(' ',        (pad & HS_DOOM_BTN_B) != 0);
        if (changed & HS_DOOM_BTN_X) post_key(KEY_RSHIFT, (pad & HS_DOOM_BTN_X) != 0);
        if (changed & HS_DOOM_BTN_L) post_key(',',        (pad & HS_DOOM_BTN_L) != 0);
        if (changed & HS_DOOM_BTN_R) post_key('.',        (pad & HS_DOOM_BTN_R) != 0);

        /* Weapon cycle on Y (next) / L2 (prev) */
        if (pressed & HS_DOOM_BTN_Y) {
            core->cur_weapon = (core->cur_weapon % 7) + 1;
            post_key('0' + core->cur_weapon, 1);
            post_key('0' + core->cur_weapon, 0);
        }
        if (pressed & HS_DOOM_BTN_L2) {
            core->cur_weapon = ((core->cur_weapon + 5) % 7) + 1;
            post_key('0' + core->cur_weapon, 1);
            post_key('0' + core->cur_weapon, 0);
        }
    }

    core->prev_pad = pad;
}

static char *g_argv_storage[8];

int hs_doom_init(hs_doom_t *core, const hs_doom_config_t *cfg)
{
    int argc = 0;
    int jmp_rc;

    if (!core || !cfg) return -1;
    memset(core, 0, sizeof(*core));
    core->back_idx   = 0;
    core->front_idx  = 1;
    core->cur_weapon = 2; /* pistol */
    init_vertical_lut(core);

    if (cfg->zone_mb > 0) {
        extern int mb_used;
        mb_used = cfg->zone_mb;
    }

    hs_doom_sys_set_quiet(cfg->quiet);
    hs_doom_sys_reset_clock();

    if (cfg->wad_data && cfg->wad_len >= 12u) {
        hs_doom_register_mem_wad(cfg->wad_data, cfg->wad_len);
        hs_doom_set_iwad_override("@memwad.wad");
    } else if (cfg->wad_path && cfg->wad_path[0]) {
        hs_doom_register_mem_wad(NULL, 0);
        hs_doom_set_iwad_override(cfg->wad_path);
    } else {
        snprintf(core->error_msg, sizeof(core->error_msg), "no WAD path or memory buffer provided");
        core->error_code = -1;
        return -1;
    }

    g_argv_storage[argc++] = "hs-doom";
    if (cfg->pwad_path && cfg->pwad_path[0]) {
        g_argv_storage[argc++] = "-file";
        g_argv_storage[argc++] = (char *)cfg->pwad_path;
    }
    myargc = argc;
    myargv = g_argv_storage;

    g_hs_doom_err_msg[0] = '\0';
    g_hs_doom_err_armed = 1;
    jmp_rc = setjmp(g_hs_doom_err_jmp);
    if (jmp_rc != 0) {
        g_hs_doom_err_armed = 0;
        core->error_code = jmp_rc;
        snprintf(core->error_msg, sizeof(core->error_msg), "%s", g_hs_doom_err_msg);
        return -1;
    }

    D_DoomMainInit();
    g_hs_doom_err_armed = 0;

    /* Capture initial palette/frame into both slots so FRONT is valid */
    hs_doom_video_get_frame(core->slots[0].pixels, core->slots[0].palette);
    memcpy(&core->slots[1], &core->slots[0], sizeof(hs_doom_slot_t));

    core->initialized = 1;
    return 0;
}

void hs_doom_shutdown(hs_doom_t *core)
{
    if (!core) return;
    if (core->initialized) {
        I_ShutdownSound();
        I_ShutdownMusic();
        I_ShutdownGraphics();
        hs_doom_sys_free_zone();
        core->initialized = 0;
    }
}

void hs_doom_step_cpu_phase(hs_doom_t *core, uint32_t input_bits, int64_t rtc_epoch_sec)
{
    hs_doom_slot_t *slot;
    uint32_t n_pcm;
    int jmp_rc;

    (void)rtc_epoch_sec;
    if (!core || !core->initialized) return;

    slot = &core->slots[core->back_idx];

    g_hs_doom_err_armed = 1;
    jmp_rc = setjmp(g_hs_doom_err_jmp);
    if (jmp_rc != 0) {
        g_hs_doom_err_armed = 0;
        core->error_code = jmp_rc;
        snprintf(core->error_msg, sizeof(core->error_msg), "%s", g_hs_doom_err_msg);
        return;
    }

    feed_pad_events(core, input_bits);
    hs_doom_sys_advance_tic();
    D_DoomLoopStep();
    g_hs_doom_err_armed = 0;

    /* Snapshot 320x200 indexed pixels + 256-color XRGB8888 palette */
    hs_doom_video_get_frame(slot->pixels, slot->palette);

    /* Deterministic 48000 / 35 = 1371 + 3/7 stereo frames per tic */
    n_pcm = 1371u;
    core->audio_err += 3u;
    if (core->audio_err >= 7u) {
        core->audio_err -= 7u;
        n_pcm++;
    }
    if (n_pcm > HS_DOOM_AUDIO_MAX) n_pcm = HS_DOOM_AUDIO_MAX;
    hs_doom_sound_mix(slot->pcm, n_pcm);

    slot->pcm_frames = n_pcm;
    slot->tic_no     = ++core->tic_count;
    slot->gamestate  = (uint8_t)gamestate;
    slot->menuactive = (uint8_t)(menuactive ? 1 : 0);
}

void hs_doom_commit_phase(hs_doom_t *core)
{
    uint32_t tmp;
    if (!core) return;
    tmp = core->front_idx;
    core->front_idx = core->back_idx;
    core->back_idx  = tmp;
}

static inline uint32_t blend_xrgb(uint32_t c0, uint32_t c1, uint32_t w)
{
    uint32_t iw = 256u - w;
    uint32_t r  = (((c0 >> 16) & 0xFFu) * iw + ((c1 >> 16) & 0xFFu) * w) >> 8;
    uint32_t g  = (((c0 >>  8) & 0xFFu) * iw + ((c1 >>  8) & 0xFFu) * w) >> 8;
    uint32_t b  = (( c0        & 0xFFu) * iw + ( c1        & 0xFFu) * w) >> 8;
    return 0xFF000000u | (r << 16) | (g << 8) | b;
}

void hs_doom_render_video_phase(const hs_doom_t *core, uint32_t *fb_xrgb8888,
                                size_t fb_stride, hs_doom_scale_t mode)
{
    const hs_doom_slot_t *slot;
    const uint32_t *pal;
    uint32_t y, x;

    if (!core || !fb_xrgb8888) return;
    if (fb_stride < HS_DOOM_FB_W) fb_stride = HS_DOOM_FB_W;

    slot = &core->slots[core->front_idx];
    pal  = slot->palette;

    for (y = 0; y < HS_DOOM_FB_H; y++) {
        uint32_t *dst = fb_xrgb8888 + (size_t)y * fb_stride;
        uint32_t  y0  = core->y0[y];
        uint32_t  w   = core->yw[y];
        const uint8_t *row0 = slot->pixels + (size_t)y0 * HS_DOOM_NATIVE_W;

        if (mode == HS_DOOM_SCALE_NEAREST || w == 0 || y0 + 1u >= HS_DOOM_NATIVE_H) {
            for (x = 0; x < HS_DOOM_NATIVE_W; x++) {
                uint32_t c = pal[row0[x]];
                dst[x * 2u + 0u] = c;
                dst[x * 2u + 1u] = c;
            }
        } else {
            const uint8_t *row1 = row0 + HS_DOOM_NATIVE_W;
            for (x = 0; x < HS_DOOM_NATIVE_W; x++) {
                uint32_t c0 = pal[row0[x]];
                uint32_t c1 = pal[row1[x]];
                uint32_t c  = (c0 == c1) ? c0 : blend_xrgb(c0, c1, w);
                dst[x * 2u + 0u] = c;
                dst[x * 2u + 1u] = c;
            }
        }
    }
}

uint32_t hs_doom_synth_audio_phase(const hs_doom_t *core, int16_t *pcm_stereo_i16,
                                   uint32_t max_frames)
{
    const hs_doom_slot_t *slot;
    uint32_t n;

    if (!core || !pcm_stereo_i16 || max_frames == 0) return 0;
    slot = &core->slots[core->front_idx];
    n = slot->pcm_frames;
    if (n > max_frames) n = max_frames;
    memcpy(pcm_stereo_i16, slot->pcm, (size_t)n * 2u * sizeof(int16_t));
    return n;
}

void hs_doom_hash_state(const hs_doom_t *core, uint64_t *video_hash, uint64_t *audio_hash)
{
    const hs_doom_slot_t *slot;
    if (!core) return;
    slot = &core->slots[core->front_idx];
    if (video_hash) {
        uint64_t h = fnv1a64(HS_FNV64_OFFSET, slot->pixels, sizeof(slot->pixels));
        h = fnv1a64(h, slot->palette, sizeof(slot->palette));
        *video_hash = h;
    }
    if (audio_hash) {
        *audio_hash = fnv1a64(HS_FNV64_OFFSET, slot->pcm,
                              (size_t)slot->pcm_frames * 2u * sizeof(int16_t));
    }
}

void hs_doom_step(hs_doom_t *core, uint32_t input_bits,
                  uint32_t *fb_xrgb8888, hs_doom_scale_t mode,
                  int16_t *pcm_stereo_i16, uint32_t max_pcm_frames,
                  uint32_t *out_pcm_frames)
{
    uint32_t n_pcm = 0;
    hs_doom_step_cpu_phase(core, input_bits, 0);
    hs_doom_commit_phase(core);
    if (fb_xrgb8888) {
        hs_doom_render_video_phase(core, fb_xrgb8888, HS_DOOM_FB_W, mode);
    }
    if (pcm_stereo_i16 && max_pcm_frames > 0) {
        n_pcm = hs_doom_synth_audio_phase(core, pcm_stereo_i16, max_pcm_frames);
    }
    if (out_pcm_frames) *out_pcm_frames = n_pcm;
}
