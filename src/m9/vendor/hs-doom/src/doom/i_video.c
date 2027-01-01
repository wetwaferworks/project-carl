/* SPDX-License-Identifier: GPL-2.0-only
 * i_video.c — Zero-mutex headless framebuffer capture for HandshakeOS Doom.
 * Captures Doom's 320x200 indexed screens[0] and 256-entry RGB palette
 * directly into the core's BACK snapshot slot (no X11, no SDL, no locks).
 */
#include <stdint.h>
#include <string.h>

#include "doomstat.h"
#include "i_system.h"
#include "v_video.h"
#include "m_argv.h"
#include "d_main.h"
#include "i_video.h"

static uint32_t g_palette_xrgb[256];
static uint8_t  g_frame_idx[SCREENWIDTH * SCREENHEIGHT];
static int      g_frame_ready = 0;

void hs_doom_video_get_frame(uint8_t *dst_pixels, uint32_t *dst_palette)
{
    if (dst_pixels) {
        memcpy(dst_pixels, g_frame_idx, sizeof(g_frame_idx));
    }
    if (dst_palette) {
        memcpy(dst_palette, g_palette_xrgb, sizeof(g_palette_xrgb));
    }
}

void I_InitGraphics(void)
{
    memset(g_frame_idx, 0, sizeof(g_frame_idx));
    g_frame_ready = 0;
}

void I_ShutdownGraphics(void) {}

void I_StartFrame(void) {}

void I_StartTic(void) {}

void I_UpdateNoBlit(void) {}

void I_FinishUpdate(void)
{
    if (screens[0]) {
        memcpy(g_frame_idx, screens[0], sizeof(g_frame_idx));
        g_frame_ready = 1;
    }
}

void I_ReadScreen(byte *scr)
{
    memcpy(scr, screens[0], SCREENWIDTH * SCREENHEIGHT);
}

void I_SetPalette(byte *palette)
{
    int i;
    const byte *gamma = gammatable[usegamma];
    for (i = 0; i < 256; i++) {
        uint32_t r = gamma[palette[0]];
        uint32_t g = gamma[palette[1]];
        uint32_t b = gamma[palette[2]];
        g_palette_xrgb[i] = 0xFF000000u | (r << 16) | (g << 8) | b;
        palette += 3;
    }
}
