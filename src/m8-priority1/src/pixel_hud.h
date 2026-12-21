/* pixel_hud.h - Project CARL M6 Pixel-Only HUD Reader.
 * Reads player-visible Ammo, Health, Armor, Owned Weapons (ARMS), active weapon
 * silhouette signature, and viewport pain-flash STRICTLY from the 320x200
 * rendered Doom framebuffer pixels.
 * ZERO Doom engine internal access. Pure C11, deterministic. */
#ifndef PIXEL_HUD_H
#define PIXEL_HUD_H

#include <stdint.h>

typedef struct pixel_hud {
    int      hud_visible;     /* 1 if gameplay status bar is visible, 0 otherwise */
    int      health;          /* 0..999, or -1 if UNKNOWN/unreadable */
    int      armor;           /* 0..999, or -1 if UNKNOWN/unreadable */
    int      ammo;            /* 0..999, or -1 if UNKNOWN/unreadable or melee blank */
    int      ammo_blank;      /* 1 if AMMO counter is intentionally blank (melee/fist) */
    uint8_t  arms_mask;       /* bit 0..5 = weapons 2..7 yellow-lit in ARMS box */
    uint32_t weapon_sig;      /* coarse pixel-only signature of bottom-center weapon sprite */
    float    pain_flash;      /* 0.0..1.0 red palette shift measured from pixels */
    float    min_digit_conf;  /* lowest F1 template confidence among decoded digits */
} pixel_hud_t;

/* Extract player-visible HUD state strictly from 320x200 indexed pixels + 256-entry XRGB8888 palette. */
void pixel_hud_read(const uint8_t *pix320x200, const uint32_t *pal256, pixel_hud_t *out);

/* M8: key slot states (pixel-only). */
#define PIXEL_KEY_UNKNOWN (-1)
#define PIXEL_KEY_EMPTY   0
#define PIXEL_KEY_LIT     1
/* Reads the blue/yellow/red key slots from the status bar pixels.
 * out_slots[0..2] = PIXEL_KEY_*; returns 1 if the HUD is visible, else 0 (all UNKNOWN). */
int pixel_hud_read_keys(const uint8_t *pix320x200, const uint32_t *pal256, int out_slots[3]);

#endif /* PIXEL_HUD_H */
