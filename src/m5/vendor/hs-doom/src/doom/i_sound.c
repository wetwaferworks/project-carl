/* SPDX-License-Identifier: GPL-2.0-only
 * i_sound.c — Pure-C zero-mutex software SFX mixer for HandshakeOS Doom.
 * Mixes up to 8 active Doom DMX SFX channels and resamples deterministically
 * to 48000 Hz stereo int16 PCM (no OSS, no ALSA, no sndserver, no threads).
 */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "z_zone.h"
#include "i_system.h"
#include "i_sound.h"
#include "w_wad.h"
#include "doomdef.h"

#define HS_SFX_CHANNELS 8
#define HS_OUT_RATE     48000u

typedef struct hs_sfx_chan {
    const uint8_t *data;      /* unsigned 8-bit PCM samples */
    uint32_t       len;       /* sample count               */
    uint32_t       pos_fp;    /* 16.16 fixed-point position */
    uint32_t       step_fp;   /* 16.16 fixed-point step     */
    int            leftvol;   /* 0..127                     */
    int            rightvol;  /* 0..127                     */
    int            handle;
    int            id;
    int            active;
} hs_sfx_chan_t;

static hs_sfx_chan_t g_chans[HS_SFX_CHANNELS];
static int           g_next_handle = 1;
static int           g_sfx_lengths[NUMSFX];
static void         *g_sfx_data[NUMSFX];

static void load_sfx_lump(int sfxid)
{
    char namebuf[20];
    int  lump;
    int  size;
    byte *raw;

    if (sfxid <= 0 || sfxid >= NUMSFX) return;
    if (g_sfx_data[sfxid]) return;

    snprintf(namebuf, sizeof(namebuf), "ds%s", S_sfx[sfxid].name);
    if (W_CheckNumForName(namebuf) == -1) {
        lump = W_CheckNumForName("dspistol");
        if (lump == -1) return;
    } else {
        lump = W_GetNumForName(namebuf);
    }

    size = W_LumpLength(lump);
    if (size <= 8) return;

    raw = (byte *)W_CacheLumpNum(lump, PU_STATIC);
    g_sfx_data[sfxid] = raw;
    g_sfx_lengths[sfxid] = size;
}

void I_SetChannels(void)
{
    memset(g_chans, 0, sizeof(g_chans));
}

int I_GetSfxLumpNum(sfxinfo_t *sfx)
{
    char namebuf[20];
    snprintf(namebuf, sizeof(namebuf), "ds%s", sfx->name);
    if (W_CheckNumForName(namebuf) == -1) {
        int fallback = W_CheckNumForName("dspistol");
        return fallback >= 0 ? fallback : 0;
    }
    return W_GetNumForName(namebuf);
}

static void set_chan_vol(hs_sfx_chan_t *c, int vol, int sep)
{
    int left, right;
    if (vol < 0) vol = 0;
    if (vol > 15) vol = 15;
    if (sep < 0) sep = 0;
    if (sep > 255) sep = 255;

    /* Standard Doom stereo separation curve (integer) */
    sep += 1;
    left  = vol * 8 - ((vol * 8 * sep * sep) >> 16);
    sep   = sep - 257;
    right = vol * 8 - ((vol * 8 * sep * sep) >> 16);
    if (left < 0) left = 0;
    if (left > 127) left = 127;
    if (right < 0) right = 0;
    if (right > 127) right = 127;
    c->leftvol  = left;
    c->rightvol = right;
}

int I_StartSound(int id, int vol, int sep, int pitch, int priority)
{
    int i, slot = -1;
    const uint8_t *raw;
    uint32_t sample_rate = 11025u;
    uint32_t sample_len;
    uint32_t step;

    (void)priority;
    if (id <= 0 || id >= NUMSFX) return -1;

    load_sfx_lump(id);
    if (!g_sfx_data[id] || g_sfx_lengths[id] <= 8) return -1;

    raw = (const uint8_t *)g_sfx_data[id];
    /* DMX sound header: uint16 format(3), uint16 rate, uint32 samples */
    if (raw[0] == 3 && raw[1] == 0) {
        uint32_t hdr_rate = (uint32_t)raw[2] | ((uint32_t)raw[3] << 8);
        uint32_t hdr_len  = (uint32_t)raw[4] | ((uint32_t)raw[5] << 8) |
                            ((uint32_t)raw[6] << 16) | ((uint32_t)raw[7] << 24);
        if (hdr_rate >= 4000u && hdr_rate <= 48000u) sample_rate = hdr_rate;
        sample_len = (uint32_t)(g_sfx_lengths[id] - 8);
        if (hdr_len > 0 && hdr_len < sample_len) sample_len = hdr_len;
        raw += 8;
    } else {
        sample_len = (uint32_t)g_sfx_lengths[id];
    }

    if (sample_len == 0) return -1;

    /* Find free slot or steal oldest */
    for (i = 0; i < HS_SFX_CHANNELS; i++) {
        if (!g_chans[i].active) { slot = i; break; }
    }
    if (slot < 0) slot = 0;

    /* Pitch adjustment around 128 */
    if (pitch < 64) pitch = 64;
    if (pitch > 192) pitch = 192;
    step = (uint32_t)((((uint64_t)sample_rate * (uint64_t)pitch) << 16) /
                      ((uint64_t)HS_OUT_RATE * 128ull));
    if (step == 0) step = 1;

    g_chans[slot].data    = raw;
    g_chans[slot].len     = sample_len;
    g_chans[slot].pos_fp  = 0;
    g_chans[slot].step_fp = step;
    g_chans[slot].id      = id;
    g_chans[slot].active  = 1;
    g_chans[slot].handle  = g_next_handle++;
    if (g_next_handle <= 0) g_next_handle = 1;
    set_chan_vol(&g_chans[slot], vol, sep);
    return g_chans[slot].handle;
}

void I_StopSound(int handle)
{
    int i;
    for (i = 0; i < HS_SFX_CHANNELS; i++) {
        if (g_chans[i].active && g_chans[i].handle == handle) {
            g_chans[i].active = 0;
        }
    }
}

int I_SoundIsPlaying(int handle)
{
    int i;
    for (i = 0; i < HS_SFX_CHANNELS; i++) {
        if (g_chans[i].active && g_chans[i].handle == handle) {
            return 1;
        }
    }
    return 0;
}

void I_UpdateSoundParams(int handle, int vol, int sep, int pitch)
{
    int i;
    (void)pitch;
    for (i = 0; i < HS_SFX_CHANNELS; i++) {
        if (g_chans[i].active && g_chans[i].handle == handle) {
            set_chan_vol(&g_chans[i], vol, sep);
        }
    }
}

/* Mix n_frames of 48 kHz stereo int16 PCM directly into caller buffer */
void hs_doom_sound_mix(int16_t *pcm_stereo, uint32_t n_frames)
{
    uint32_t f;
    int i;
    for (f = 0; f < n_frames; f++) {
        int32_t l = 0, r = 0;
        for (i = 0; i < HS_SFX_CHANNELS; i++) {
            hs_sfx_chan_t *c = &g_chans[i];
            if (!c->active) continue;
            uint32_t idx = c->pos_fp >> 16;
            if (idx >= c->len) {
                c->active = 0;
                continue;
            }
            int32_t s = (int32_t)c->data[idx] - 128; /* -128..127 */
            l += s * c->leftvol;
            r += s * c->rightvol;
            c->pos_fp += c->step_fp;
        }
        /* Scale & clamp to int16 */
        l <<= 1;
        r <<= 1;
        if (l > 32767) l = 32767; else if (l < -32768) l = -32768;
        if (r > 32767) r = 32767; else if (r < -32768) r = -32768;
        pcm_stereo[f * 2u + 0u] = (int16_t)l;
        pcm_stereo[f * 2u + 1u] = (int16_t)r;
    }
}

void I_UpdateSound(void) {}
void I_SubmitSound(void) {}

void I_InitSound(void)
{
    memset(g_chans, 0, sizeof(g_chans));
    memset(g_sfx_data, 0, sizeof(g_sfx_data));
    memset(g_sfx_lengths, 0, sizeof(g_sfx_lengths));
}

void I_ShutdownSound(void)
{
    memset(g_chans, 0, sizeof(g_chans));
}

/* Music stubs (MUS/MIDI synth optional future enhancement; zero mutexes) */
void I_InitMusic(void) {}
void I_ShutdownMusic(void) {}
void I_SetMusicVolume(int volume) { (void)volume; }
void I_PauseSong(int handle) { (void)handle; }
void I_ResumeSong(int handle) { (void)handle; }
int  I_RegisterSong(void *data) { (void)data; return 1; }
void I_PlaySong(int handle, int looping) { (void)handle; (void)looping; }
void I_StopSong(int handle) { (void)handle; }
void I_UnRegisterSong(int handle) { (void)handle; }
