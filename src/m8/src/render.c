/* render.c - software compositor: Doom pane + telemetry panel + 34-mood PCHIE panel (Project CARL M8). */
#include "genesis_doom.h"

#include <stdio.h>
#include <string.h>

#include "pchie_c/pet_emotion_probe.h"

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
#define COL_CYAN   0x58E0D8u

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

void gd_render_doom_pane_obs(gd_canvas_t *c, int dw, int dh, const uint32_t *obs_rgb320x200)
{
    if (!obs_rgb320x200) { gd_render_doom_pane(c, dw, dh); return; }
    for (int y = 0; y < dh; y++) {
        int sy = y * 200 / dh;
        for (int x = 0; x < dw; x++) {
            int sx = x * 320 / dw;
            if (x < c->w && y < c->h) c->px[y * c->w + x] = obs_rgb320x200[sy * 320 + sx] & 0xFFFFFFu;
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
    int x = x0 + 6, y = y0 + 2;
    int s = 1, lh = 8;
    const gd_ep_stats_t *e = &st->ep;
    const wander_state_t *w = &st->wander;
    const goal_state_t *g = &st->goal;
    static const char *const sn[6] = {"?", "I'M TOO YOUNG TO DIE", "HEY NOT TOO ROUGH", "HURT ME PLENTY", "ULTRA-VIOLENCE", "NIGHTMARE!"};
    int sk = st->skill_cli >= 1 && st->skill_cli <= 5 ? st->skill_cli : 0;
    (void)wad_name;

    rect(c, x0, y0, pw, ph, COL_BG);
    rect(c, x0, y0, 1, ph, COL_LINE);

    snprintf(b, sizeof b, "PROJECT CARL M8 %s+%s%s",
             st->arm ? st->arm : "M4", st->wander_arm ? st->wander_arm : "W4",
             st->learn_enabled ? "" : " (NO-LEARN)");
    text(c, x, y, b, s, COL_HEAD);
    snprintf(b, sizeof b, "%.0f T/S", tics_per_sec);
    text(c, x0 + pw - 6 - 6 * (int)strlen(b), y, b, s, COL_DIM); y += lh;

    snprintf(b, sizeof b, "SKILL %d %s", st->skill_cli, sn[sk]);
    text(c, x, y, b, s, COL_FG); y += lh;

    snprintf(b, sizeof b, "EP %d  TICS %d  HP %d  AREAS %d",
             st->episode, st->survival_tics, st->doom.health, e->unique_areas);
    text(c, x, y, b, s, st->doom.health < 30 ? COL_BAD : COL_FG); y += lh;

    snprintf(b, sizeof b, "KILLS %d/%d  DMG %d/%d  H/S %d/%d",
             st->doom.kills, st->doom.totalkills, e->damage_dealt, e->damage_taken,
             e->shots_hit, e->shots_fired);
    text(c, x, y, b, s, COL_FG); y += lh;

    snprintf(b, sizeof b, "DOORS %d KEYS %d PICK %d  REW %.2f",
             e->doors_opened, e->keys_acquired, e->pickups_beneficial, st->ep_reward);
    text(c, x, y, b, s, COL_WARN); y += lh;

    snprintf(b, sizeof b, "ACT %-8s %.2f  HEMI %5.1f%%",
             gd_action_name(st->action), st->confidence, 50.0f + 50.0f * st->hemi_agree);
    text(c, x, y, b, s, COL_FG); y += lh;

    y += 1; rect(c, x, y, pw - 12, 1, COL_LINE); y += 2;

    snprintf(b, sizeof b, "WANDER CORE   MODE: %s", wander_mode_name(w->mode));
    text(c, x, y, b, s, w->mode == WANDER_RECOVER ? COL_WARN : COL_CYAN); y += lh;

    snprintf(b, sizeof b, "NOVELTY %.2f  CURIOSITY %.2f", w->novelty, w->curiosity);
    text(c, x, y, b, s, COL_FG); y += lh;

    snprintf(b, sizeof b, "REPEAT  %.2f  STAGNATION %u", w->repetition, (unsigned)w->stagnation_ticks);
    text(c, x, y, b, s, w->stagnation_ticks >= 10 ? COL_WARN : COL_FG); y += lh;

    snprintf(b, sizeof b, "DISCOVERIES %-4u INTRINSIC %.2f", (unsigned)w->novel_observations, w->exploration_reward);
    text(c, x, y, b, s, COL_FG); y += lh;

    snprintf(b, sizeof b, "ACTIVE GOAL: %s", goal_name(g->goal_id));
    text(c, x, y, b, s, COL_GOOD); y += lh;

    snprintf(b, sizeof b, "DONE %u EXP %u ABN %u CD %u",
             (unsigned)g->goals_completed, (unsigned)g->goals_expired, (unsigned)g->goals_abandoned, (unsigned)g->maintain_res_cooldown);
    text(c, x, y, b, s, COL_DIM); y += lh;

    y += 1; rect(c, x, y, pw - 12, 1, COL_LINE); y += 2;

    text(c, x, y, "PCHIE: NUMERIC AFFECT (MAPPED)", s, COL_WARN); y += lh;
    text(c, x, y, "COMPUTATIONAL STATE - NO LLM", s, COL_DIM); y += lh;
    if (st->probe_determined && st->probe_top >= 0)
        snprintf(b, sizeof b, "MOOD: %s", EMO[st->probe_top]);
    else
        snprintf(b, sizeof b, "MOOD: UNDETERMINED");
    text(c, x, y, b, s, st->probe_determined ? COL_GOOD : COL_WARN);
    snprintf(b, sizeof b, "COV %.3f", st->probe_coverage);
    text(c, x0 + pw - 6 - 6 * (int)strlen(b), y, b, s, COL_FG); y += lh;

    snprintf(b, sizeof b, "AFFECT: %-9s STAB %.2f(%+.2f)",
             st->affect ? st->affect : "-", st->stability, st->stability_trend);
    text(c, x, y, b, s, COL_FG); y += lh;
    bar(c, x, y, pw - 14, 3, st->stability, COL_GOOD); y += 4;
    {
        int used[34]; memset(used, 0, sizeof used);
        for (int k = 0; k < 3; k++) {
            int best = -1;
            for (int i = 0; i < 34; i++) if (!used[i] && (best < 0 || st->probe_abs[i] > st->probe_abs[best])) best = i;
            if (best < 0) break;
            used[best] = 1;
            if (st->probe_abs[best] <= 0.0) {
                /* No further active channel: do not list a 0.000 filler channel. */
                snprintf(b, sizeof b, "%-14.14s", "-");
                text(c, x, y, b, s, COL_DIM);
                y += lh;
                continue;
            }
            snprintf(b, sizeof b, "%-14.14s", EMO[best]);
            text(c, x, y, b, s, COL_DIM);
            bar(c, x + 15 * 6, y, pw - 14 - 15 * 6 - 34, 5, (float)(st->probe_abs[best] * 4.0), COL_BAR);
            snprintf(b, sizeof b, "%.3f", st->probe_abs[best]);
            text(c, x + pw - 12 - 6 * (int)strlen(b), y, b, s, COL_FG);
            y += lh;
        }
    }

    y += 1; rect(c, x, y, pw - 12, 1, COL_LINE); y += 2;

    snprintf(b, sizeof b, "GENESIS %luP  THR %d  STEP %d", (unsigned long)st->params, threads, st->step);
    text(c, x, y, b, s, COL_HEAD); y += lh;

    snprintf(b, sizeof b, "DREAM %d: %s - %s", st->dreams, st->last_outcome,
             st->dream_reason ? st->dream_reason : "-");
    text(c, x, y, b, s, strcmp(st->last_outcome, "KEEP") == 0 ? COL_GOOD : COL_WARN); y += lh;

    snprintf(b, sizeof b, "EVAL P>C %.2f>%.2f  K %d RB %d",
             st->parent_eval_comp, st->cand_eval_comp, st->keeps, st->rollbacks);
    text(c, x, y, b, s, COL_FG); y += lh;

    snprintf(b, sizeof b, "VAL %.4f>%.4f  EP_R %.2f",
             st->last_loss_pre, st->last_loss_post, st->rolling_ep_comp);
    text(c, x, y, b, s, COL_DIM); y += lh;

    spark(c, x, y, (pw - 18) / 2, 8, st->loss_hist, st->loss_hist_n, COL_HEAD);
    spark(c, x + (pw - 18) / 2 + 6, y, (pw - 18) / 2, 8, st->reward_hist, st->reward_hist_n, COL_GOOD); y += 10;

    snprintf(b, sizeof b, "JRNL %.16s  W %.12s%s",
             st->journal_head, st->weights_digest, st->loaded_weights ? "+" : "");
    text(c, x, y, b, s, COL_DIM);
}

/* M8: all 34 PCHIE moods, two columns of 17, in the extra panel right of the telemetry column. */
static const char *const EMO_SHORT[34] = {
    "ADORATION","ADMIRATION","AESTH APPREC","AMUSEMENT","ANGER","ANXIETY","AWE",
    "AWKWARDNESS","BOREDOM","CALMNESS","CONFUSION","CONTEMPT","CRAVING","DISAPPOINT",
    "DISGUST","EMPATHIC PAIN","ENTRANCEMENT","ENVY","EXCITEMENT","FEAR","GUILT",
    "HORROR","INTEREST","JOY","NOSTALGIA","PRIDE","RELIEF","ROMANCE",
    "SADNESS","SATISFACTION","SEXUAL DESIRE","SURPRISE","SYMPATHY","TRIUMPH"};

void gd_render_mood_panel(gd_canvas_t *c, int x0, int y0, int pw, int ph, const gd_status_t *st)
{
    char b[64];
    int top = -1;
    double mx = 0.0, sum = 0.0;
    rect(c, x0, y0, pw, ph, COL_BG);
    rect(c, x0, y0, 1, ph, COL_LINE);
    for (int i = 0; i < 34; i++) {
        if (top < 0 || st->probe_abs[i] > st->probe_abs[top]) top = i;
        if (st->probe_abs[i] > mx) mx = st->probe_abs[i];
        sum += st->probe_abs[i];
    }
    text(c, x0 + 6, y0 + 4, "PCHIE MOODS - ALL 34 CHANNELS", 1, COL_HEAD);
    if (top >= 0 && mx > 0.0) snprintf(b, sizeof b, "TOP: %s %.3f", EMO[top], st->probe_abs[top]);
    else snprintf(b, sizeof b, "TOP: UNDETERMINED");
    text(c, x0 + 6, y0 + 15, b, 1, COL_WARN);
    snprintf(b, sizeof b, "SUM %.3f", sum);
    text(c, x0 + pw - 6 - 6 * (int)strlen(b), y0 + 15, b, 1, COL_DIM);
    rect(c, x0 + 6, y0 + 26, pw - 12, 1, COL_LINE);

    int colw = (pw - 12) / 2;
    int y_start = y0 + 32;
    int rh = (ph - 36) / 17;
    if (rh > 16) rh = 16;
    if (rh < 9) rh = 9;
    for (int i = 0; i < 34; i++) {
        int col = i / 17, row = i % 17;
        int x = x0 + 6 + col * colw;
        int y = y_start + row * rh;
        int is_top = (i == top && mx > 0.0);
        uint32_t tc = is_top ? COL_WARN : (st->probe_abs[i] > 0.01 ? COL_FG : COL_DIM);
        snprintf(b, sizeof b, "%-13.13s", EMO_SHORT[i]);
        text(c, x, y, b, 1, tc);
        int bx = x + 13 * 6 + 2;
        int bw = colw - (13 * 6 + 2) - 6 * 5 - 8;
        double pr = st->probe_abs[i];
        bar(c, bx, y + 1, bw, 5, mx > 0.0 ? (float)(pr / mx) : 0.0f, is_top ? COL_WARN : COL_BAR);
        snprintf(b, sizeof b, "%.3f", pr);
        text(c, x + colw - 6 - 6 * (int)strlen(b), y, b, 1, tc);
    }
}
