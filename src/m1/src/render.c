/* render.c - software compositor: Doom pane + right-hand PCHIE/Genesis panel.
 * Pure C, no libraries. 5x7 bitmap font (ASCII 32..95). */
#include "genesis_doom.h"

#include <stdio.h>
#include <string.h>

#include "pchie_c/pet_emotion_probe.h"

/* 5x7 glyphs, 5 columns, bit 0 = top row. */
static const uint8_t FONT[64][5] = {
{0,0,0,0,0},{0,0,0x5F,0,0},{0,7,0,7,0},{0x14,0x7F,0x14,0x7F,0x14},{0x24,0x2A,0x7F,0x2A,0x12},
{0x23,0x13,8,0x64,0x62},{0x36,0x49,0x55,0x22,0x50},{0,5,3,0,0},{0,0x1C,0x22,0x41,0},{0,0x41,0x22,0x1C,0},
{0x14,8,0x3E,8,0x14},{8,8,0x3E,8,8},{0,0x50,0x30,0,0},{8,8,8,8,8},{0,0x60,0x60,0,0},{0x20,0x10,8,4,2},
{0x3E,0x51,0x49,0x45,0x3E},{0,0x42,0x7F,0x40,0},{0x42,0x61,0x51,0x49,0x46},{0x21,0x41,0x45,0x4B,0x31},
{0x18,0x14,0x12,0x7F,0x10},{0x27,0x45,0x45,0x45,0x39},{0x3C,0x4A,0x49,0x49,0x30},{1,0x71,9,5,3},
{0x36,0x49,0x49,0x49,0x36},{6,0x49,0x49,0x29,0x1E},{0,0x36,0x36,0,0},{0,0x56,0x36,0,0},{8,0x14,0x22,0x41,0},
{0x14,0x14,0x14,0x14,0x14},{0,0x41,0x22,0x14,8},{2,1,0x51,9,6},{0x32,0x49,0x79,0x41,0x3E},
{0x7E,0x11,0x11,0x11,0x7E},{0x7F,0x49,0x49,0x49,0x36},{0x3E,0x41,0x41,0x41,0x22},{0x7F,0x41,0x41,0x22,0x1C},
{0x7F,0x49,0x49,0x49,0x41},{0x7F,9,9,9,1},{0x3E,0x41,0x49,0x49,0x7A},{0x7F,8,8,8,0x7F},{0,0x41,0x7F,0x41,0},
{0x20,0x40,0x41,0x3F,1},{0x7F,8,0x14,0x22,0x41},{0x7F,0x40,0x40,0x40,0x40},{0x7F,2,0x0C,2,0x7F},
{0x7F,4,8,0x10,0x7F},{0x3E,0x41,0x41,0x41,0x3E},{0x7F,9,9,9,6},{0x3E,0x41,0x51,0x21,0x5E},
{0x7F,9,0x19,0x29,0x46},{0x46,0x49,0x49,0x49,0x31},{1,1,0x7F,1,1},{0x3F,0x40,0x40,0x40,0x3F},
{0x1F,0x20,0x40,0x20,0x1F},{0x3F,0x40,0x38,0x40,0x3F},{0x63,0x14,8,0x14,0x63},{7,8,0x70,8,7},
{0x61,0x51,0x49,0x45,0x43},{0,0x7F,0x41,0x41,0},{2,4,8,0x10,0x20},{0,0x41,0x41,0x7F,0},{4,2,1,2,4},{0x40,0x40,0x40,0x40,0x40}
};

static const char *const EMO[34] = {
    "Adoration","Admiration","Aesthetic Appreciation","Amusement","Anger","Anxiety","Awe",
    "Awkwardness","Boredom","Calmness","Confusion","Contempt","Craving","Disappointment",
    "Disgust","Empathic Pain","Entrancement","Envy","Excitement","Fear","Guilt",
    "Horror","Interest","Joy","Nostalgia","Pride","Relief","Romance",
    "Sadness","Satisfaction","Sexual Desire","Surprise","Sympathy","Triumph"};

static void px(gd_canvas_t *c, int x, int y, uint32_t col)
{
    if (x >= 0 && y >= 0 && x < c->w && y < c->h) c->px[y * c->w + x] = col;
}

static void rect(gd_canvas_t *c, int x, int y, int w, int h, uint32_t col)
{
    for (int j = 0; j < h; j++) for (int i = 0; i < w; i++) px(c, x + i, y + j, col);
}

static void glyph(gd_canvas_t *c, int x, int y, char ch, int s, uint32_t col)
{
    unsigned u = (unsigned char)ch;
    if (u >= 'a' && u <= 'z') u -= 32;
    if (u < 32 || u > 95) u = '?';
    const uint8_t *g = FONT[u - 32];
    for (int i = 0; i < 5; i++)
        for (int j = 0; j < 7; j++)
            if (g[i] & (1u << j)) rect(c, x + i * s, y + j * s, s, s, col);
}

static void text(gd_canvas_t *c, int x, int y, const char *t, int s, uint32_t col)
{
    for (; *t; t++, x += 6 * s) glyph(c, x, y, *t, s, col);
}

#define COL_BG     0x10141Cu
#define COL_FG     0xD8E0EAu
#define COL_DIM    0x7E8A9Au
#define COL_HEAD   0x6CC4F0u
#define COL_GOOD   0x62D26Fu
#define COL_BAD    0xF0605Au
#define COL_WARN   0xF0C040u
#define COL_BAR    0x3A8FD0u
#define COL_LINE   0x2A3342u

void gd_render_doom_pane(gd_canvas_t *c, int dw, int dh)
{
    const uint8_t *p = gd_doom_pixels();
    const uint32_t *pal = gd_doom_palette();
    for (int y = 0; y < dh; y++) {
        int sy = y * 200 / dh;
        for (int x = 0; x < dw; x++) {
            int sx = x * 320 / dw;
            if (x < c->w && y < c->h) c->px[y * c->w + x] = pal[p[sy * 320 + sx]] & 0xFFFFFFu;
        }
    }
}

static void bar(gd_canvas_t *c, int x, int y, int w, int h, float v, uint32_t col)
{
    if (v < 0) v = 0;
    if (v > 1) v = 1;
    rect(c, x, y, w, h, 0x202838u);
    rect(c, x, y, (int)(w * v), h, col);
}

static void spark(gd_canvas_t *c, int x, int y, int w, int h, const float *v, int n, uint32_t col)
{
    float lo = 1e30f, hi = -1e30f;
    rect(c, x, y, w, h, 0x181E2Au);
    if (n < 2) return;
    for (int i = 0; i < n; i++) { if (v[i] < lo) lo = v[i]; if (v[i] > hi) hi = v[i]; }
    for (int i = 0; i < n; i++) {
        int bx = x + i * w / n;
        float f = hi > lo ? (v[i] - lo) / (hi - lo) : 0.5f;
        int bh = 1 + (int)(f * (h - 2));
        rect(c, bx, y + h - bh, w / n > 1 ? w / n - 1 : 1, bh, col);
    }
}

void gd_render_panel(gd_canvas_t *c, int x0, int y0, int pw, int ph, const gd_status_t *st,
                     int threads, const char *wad_name, double tics_per_sec)
{
    char b[160];
    int x = x0 + 6, y = y0 + 3;
    int s = 1; /* panel stays 320 px wide at both window scales */
    int lh = 8;
    const gd_ep_stats_t *e = &st->ep;
    static const char *const sn[6] = {"?", "I'M TOO YOUNG TO DIE", "HEY NOT TOO ROUGH", "HURT ME PLENTY", "ULTRA-VIOLENCE", "NIGHTMARE!"};
    int sk = st->skill_cli >= 1 && st->skill_cli <= 5 ? st->skill_cli : 0;
    (void)wad_name;
    rect(c, x0, y0, pw, ph, COL_BG);
    rect(c, x0, y0, 1, ph, COL_LINE);

    /* ---- Project Marine ---- */
    snprintf(b, sizeof b, "PROJECT MARINE %s%s", st->arm && !strcmp(st->arm, "m0") ? "M0" : "M1",
             st->learn_enabled ? "" : "  (NO-LEARN TWIN)");
    text(c, x, y, b, s, COL_HEAD);
    snprintf(b, sizeof b, "%.0f T/S", tics_per_sec);
    text(c, x0 + pw - 6 - 6 * (int)strlen(b), y, b, s, COL_DIM); y += lh;
    snprintf(b, sizeof b, "SKILL %d %s", st->skill_cli, sn[sk]);
    text(c, x, y, b, s, COL_FG); y += lh;
    snprintf(b, sizeof b, "EP %d  TICS %d  E%dM%d  HP %d", st->episode, st->survival_tics,
             st->doom.episode, st->doom.map, st->doom.health);
    text(c, x, y, b, s, st->doom.health < 30 ? COL_BAD : COL_FG); y += lh;
    snprintf(b, sizeof b, "KILLS %d/%d  DMG DEALT %d  TAKEN %d", st->doom.kills, st->doom.totalkills,
             e->damage_dealt, e->damage_taken);
    text(c, x, y, b, s, COL_FG); y += lh;
    snprintf(b, sizeof b, "SHOTS HIT/FIRED %d/%d  AREAS %d", e->shots_hit, e->shots_fired, e->unique_areas);
    text(c, x, y, b, s, COL_FG); y += lh;
    snprintf(b, sizeof b, "DOORS %d  KEYS %d  PICKUPS %d  REPEAT %d", e->doors_opened, e->keys_acquired,
             e->pickups_beneficial, e->repetitive_detections);
    text(c, x, y, b, s, COL_FG); y += lh;
    snprintf(b, sizeof b, "REWARD %.2f  ACT %-8s %.2f", st->ep_reward, gd_action_name(st->action), st->confidence);
    text(c, x, y, b, s, COL_WARN); y += lh;
    if (st->arm && !strcmp(st->arm, "m0"))
        snprintf(b, sizeof b, "M0 BASELINE A REWARD (SURVIVAL BONUS)");
    else
        snprintf(b, sizeof b, "EXP %.2f DOOR %.2f KEY %.2f PICK %.2f", e->reward_explore, e->reward_doors,
                 e->reward_keys, e->reward_pickups);
    text(c, x, y, b, s, COL_DIM); y += lh;
    if (!(st->arm && !strcmp(st->arm, "m0"))) {
        snprintf(b, sizeof b, "COMBAT %.2f LEVEL %.2f PEN %.2f", e->reward_combat, e->reward_level, e->reward_penalties);
        text(c, x, y, b, s, COL_DIM);
    }
    y += lh;
    snprintf(b, sizeof b, "HEMISPHERE AGREEMENT %5.1f%%", 50.0f + 50.0f * st->hemi_agree);
    text(c, x, y, b, s, COL_FG); y += lh;
    y += 1; rect(c, x, y, pw - 12, 1, COL_LINE); y += 3;

    /* ---- PCHIE numeric affect (mapped) ---- */
    text(c, x, y, "PCHIE PROBE: NUMERIC AFFECT (MAPPED)", s, COL_WARN); y += lh;
    text(c, x, y, "COMPUTATIONAL STATE - NO LANGUAGE MODEL", s, COL_DIM); y += lh;
    if (st->probe_determined && st->probe_top >= 0)
        snprintf(b, sizeof b, "MOOD: %s", EMO[st->probe_top]);
    else
        snprintf(b, sizeof b, "MOOD: UNDETERMINED");
    text(c, x, y, b, s, st->probe_determined ? COL_GOOD : COL_WARN);
    snprintf(b, sizeof b, "COV %.3f", st->probe_coverage);
    text(c, x0 + pw - 6 - 6 * (int)strlen(b), y, b, s, COL_FG); y += lh;
    snprintf(b, sizeof b, "AFFECT: %s  STAB %.2f (%+.3f)", st->affect ? st->affect : "-", st->stability, st->stability_trend);
    text(c, x, y, b, s, COL_FG); y += lh;
    bar(c, x, y, pw - 14, 3, st->stability, COL_GOOD); y += 5;
    {
        int used[34]; memset(used, 0, sizeof used);
        for (int k = 0; k < 3; k++) {
            int best = -1;
            for (int i = 0; i < 34; i++) if (!used[i] && (best < 0 || st->probe_abs[i] > st->probe_abs[best])) best = i;
            if (best < 0) break;
            used[best] = 1;
            snprintf(b, sizeof b, "%-14.14s", EMO[best]);
            text(c, x, y, b, s, COL_DIM);
            bar(c, x + 15 * 6, y, pw - 14 - 15 * 6 - 34, 5, (float)(st->probe_abs[best] * 4.0), COL_BAR);
            y += lh;
        }
    }
    y += 1; rect(c, x, y, pw - 12, 1, COL_LINE); y += 3;

    /* ---- Mjolnir Genesis learning ---- */
    snprintf(b, sizeof b, "GENESIS %lu PARAMS  THR %d  STEP %d", (unsigned long)st->params, threads, st->step);
    text(c, x, y, b, s, COL_HEAD); y += lh;
    snprintf(b, sizeof b, "DREAM %d: %s - %s", st->dreams, st->last_outcome, st->dream_reason ? st->dream_reason : "-");
    text(c, x, y, b, s, strcmp(st->last_outcome, "KEEP") == 0 ? COL_GOOD : COL_WARN); y += lh;
    snprintf(b, sizeof b, "KEEP %d ROLLBACK %d  VAL %.4f>%.4f", st->keeps, st->rollbacks, st->last_loss_pre, st->last_loss_post);
    text(c, x, y, b, s, COL_FG); y += lh;
    spark(c, x, y, (pw - 18) / 2, 8, st->loss_hist, st->loss_hist_n, COL_HEAD);
    spark(c, x + (pw - 18) / 2 + 6, y, (pw - 18) / 2, 8, st->reward_hist, st->reward_hist_n, COL_GOOD); y += 10;
    snprintf(b, sizeof b, "JOURNAL %.16s", st->journal_head);
    text(c, x, y, b, s, COL_DIM); y += lh;
    snprintf(b, sizeof b, "WEIGHTS %.16s%s", st->weights_digest, st->loaded_weights ? " (CARRIED)" : "");
    text(c, x, y, b, s, COL_DIM);
}
