/* pixel_hud.c - Project CARL M6 Pixel-Only HUD Reader.
 * Pure C11, zero Doom engine headers, deterministic.
 * Reads ONLY from the 320x200 rendered framebuffer + 256-color palette.
 *
 * DOOM.WAD (primary) and freedoom1.wad (fallback) status-bar fonts are both
 * calibrated (digit + '%' masks, slot widths 14 and 13). A frame is only read
 * when BOTH pixel-only gates agree that the gameplay status bar is fully drawn:
 *   1. the static status-bar landmark (palette-index match on bar pixels that
 *      never change during live play) is >= 95% intact, and
 *   2. both '%' glyphs match the chosen font with F1 >= 0.85.
 * Title, menu, intermission and screen-melt/respawn transition frames fail the
 * landmark gate and return honest UNKNOWN (-1, hud_visible = 0). */
#include "pixel_hud.h"
#include "pixel_hud_tables.h"

#include <stddef.h>
#include <string.h>

#define LM_THR_PCT   95    /* landmark intact percentage required */
#define PCT_THR      0.85f /* minimum '%' glyph F1 for both HEALTH and ARMOR */
#define BLANK_THR    9     /* foreground pixels <= this => blank slot */
#define F1_THR       0.86f /* minimum digit F1 */
#define MARGIN_THR   0.04f /* minimum best-vs-second digit F1 margin */

typedef struct hud_font {
    int             width;
    const uint16_t (*digits)[16];
    const uint16_t *pct;
    int             lm_n;
    const uint16_t *lm_off;
    const uint8_t  *lm_val;
} hud_font_t;

static const hud_font_t FONTS[2] = {
    { 14, DOOM_DIGITS, DOOM_PCT, DOOM_LM_N, DOOM_LM_OFF, DOOM_LM_VAL },
    { 13, FREE_DIGITS, FREE_PCT, FREE_LM_N, FREE_LM_OFF, FREE_LM_VAL }
};

static int popcnt16(uint16_t v)
{
    int c = 0;
    while (v) { v &= (uint16_t)(v - 1u); c++; }
    return c;
}

static inline void rgb_at(const uint8_t *pix, const uint32_t *pal, int x, int y,
                          int *r, int *g, int *b)
{
    uint32_t c = pal[pix[y * 320 + x]];
    *r = (int)((c >> 16) & 255u);
    *g = (int)((c >> 8) & 255u);
    *b = (int)(c & 255u);
}

/* Static status-bar landmark: percentage (0..100) of landmark pixels whose
 * palette index equals the calibrated reference. Palette indices are immune to
 * damage/pickup palette flashes, but screen melts, titles and menus destroy it. */
static int landmark_pct(const uint8_t *pix, const hud_font_t *f)
{
    int same = 0;
    for (int i = 0; i < f->lm_n; i++) {
        if (pix[f->lm_off[i]] == f->lm_val[i]) same++;
    }
    return (int)(((long)same * 100L) / (long)f->lm_n);
}

/* Foreground (dark red ink) mask over the status bar, as in proto.py:
 * gb = G + B; threshold = p02 + 0.45 * (median - p02) over rows 168..199. */
static void build_fg_mask(const uint8_t *pix, const uint32_t *pal, uint8_t *fg)
{
    static uint16_t hist[512];
    memset(hist, 0, sizeof hist);
    const int n = 32 * 320;
    for (int y = 168; y < 200; y++) {
        for (int x = 0; x < 320; x++) {
            int r, g, b;
            rgb_at(pix, pal, x, y, &r, &g, &b);
            int gb = g + b;

            hist[gb]++;
        }
    }
    int idx_p02 = (int)(0.02 * (double)n);
    int p02 = 0, m1 = 0, m2 = 0, cum = 0;
    int i1 = n / 2 - 1, i2 = n / 2; /* even count: median averages the two middle values */
    int seen1 = 0, seen2 = 0, seenp = 0;
    for (int v = 0; v < 512; v++) {
        int next = cum + hist[v];
        if (!seenp && idx_p02 < next) { p02 = v; seenp = 1; }
        if (!seen1 && i1 < next) { m1 = v; seen1 = 1; }
        if (!seen2 && i2 < next) { m2 = v; seen2 = 1; }
        cum = next;
    }
    double med = 0.5 * (double)(m1 + m2);
    double thr = (double)p02 + 0.45 * (med - (double)p02);
    for (int y = 168; y < 200; y++) {
        for (int x = 0; x < 320; x++) {
            int r, g, b;
            rgb_at(pix, pal, x, y, &r, &g, &b);
            fg[y * 320 + x] = ((double)(g + b) <= thr) ? 1u : 0u;
        }
    }
}

/* Pack a W x 16 foreground cell at (x0, y0) into row bitmasks (bit x = column x). */
static void cell_bits(const uint8_t *fg, int x0, int y0, int W, uint16_t *rows)
{
    for (int y = 0; y < 16; y++) {
        uint16_t m = 0;
        int py = y0 + y;
        if (py >= 0 && py < 200) {
            for (int x = 0; x < W; x++) {
                int px = x0 + x;
                if (px >= 0 && px < 320 && fg[py * 320 + px]) m |= (uint16_t)(1u << x);
            }
        }
        rows[y] = m;
    }
}

static int cell_count(const uint16_t *rows)
{
    int c = 0;
    for (int y = 0; y < 16; y++) c += popcnt16(rows[y]);
    return c;
}

static float cell_f1(const uint16_t *cell, int cc, const uint16_t *t)
{
    int inter = 0, tc = 0;
    for (int y = 0; y < 16; y++) {
        inter += popcnt16((uint16_t)(cell[y] & t[y]));
        tc += popcnt16(t[y]);
    }
    return (cc + tc > 0) ? (2.0f * (float)inter / (float)(cc + tc)) : 0.0f;
}

/* Returns 0..9 confident digit, -2 blank slot, -1 UNKNOWN. */
static int match_digit(const uint16_t *cell, const hud_font_t *f, float *conf)
{
    int fgc = cell_count(cell);
    if (fgc <= BLANK_THR) { if (conf) *conf = 1.0f; return -2; }
    float sc[10];
    uint16_t mask = (uint16_t)((1u << f->width) - 1u);
    for (int d = 0; d < 10; d++) {
        float best = 0.0f;
        for (int dx = -1; dx <= 1; dx++) {
            uint16_t ts[16];
            int tc = 0, inter = 0;
            for (int y = 0; y < 16; y++) {
                uint16_t t = f->digits[d][y];
                ts[y] = (dx < 0) ? (uint16_t)(t >> 1) : (dx > 0) ? (uint16_t)((t << 1) & mask) : t;
                inter += popcnt16((uint16_t)(cell[y] & ts[y]));
                tc += popcnt16(ts[y]);
            }
            float f1 = (fgc + tc > 0) ? (2.0f * (float)inter / (float)(fgc + tc)) : 0.0f;
            if (f1 > best) best = f1;
        }
        sc[d] = best;
    }
    int b = 0;
    for (int d = 1; d < 10; d++) if (sc[d] > sc[b]) b = d;
    float s2 = 0.0f;
    for (int d = 0; d < 10; d++) if (d != b && sc[d] > s2) s2 = sc[d];
    if (conf) *conf = sc[b];
    if (sc[b] < F1_THR || sc[b] - s2 < MARGIN_THR) return -1;
    return b;
}

/* Decode up to 3 right-aligned digits ending at x_right. >=0 value, -2 blank, -1 UNKNOWN. */
static int read_number(const uint8_t *fg, int x_right, const hud_font_t *f, float *min_conf)
{
    int val = 0, mult = 1, any = 0;
    for (int slot = 0; slot < 3; slot++) {
        uint16_t cell[16];
        float conf = 1.0f;
        cell_bits(fg, x_right - (slot + 1) * f->width, 171, f->width, cell);
        int d = match_digit(cell, f, &conf);
        if (d == -1) {
            if (min_conf && conf < *min_conf) *min_conf = conf;
            return -1;
        }
        if (d == -2) {
            if (!any) return -2;
            break;
        }
        if (min_conf && conf < *min_conf) *min_conf = conf;
        val += d * mult;
        mult *= 10;
        any = 1;
    }
    return any ? val : -2;
}

void pixel_hud_read(const uint8_t *pix320x200, const uint32_t *pal256, pixel_hud_t *out)
{
    memset(out, 0, sizeof(*out));
    out->health = -1;
    out->armor  = -1;
    out->ammo   = -1;
    out->min_digit_conf = 1.0f;

    if (!pix320x200 || !pal256) return;

    /* Pain-flash estimate from the neutral top border strips of the bar (telemetry only). */
    long sum_r = 0, sum_g = 0, n_bg = 0;
    for (int y = 168; y <= 170; y++) {
        for (int k = 0; k < 2; k++) {
            int xa = k ? 148 : 48;
            for (int x = xa; x < xa + 8; x++) {
                int r, g, b;
                rgb_at(pix320x200, pal256, x, y, &r, &g, &b);
                sum_r += r; sum_g += g; n_bg++;
            }
        }
    }
    float rg_shift = n_bg ? (float)(sum_r - sum_g) / (140.0f * (float)n_bg) : 0.0f;
    if (rg_shift < 0.0f) rg_shift = 0.0f;
    if (rg_shift > 1.0f) rg_shift = 1.0f;
    out->pain_flash = rg_shift;

    /* Gate 1: static status-bar landmark picks the WAD font and rejects
     * title/menu/intermission/melt frames. */
    int lm0 = landmark_pct(pix320x200, &FONTS[0]);
    int lm1 = landmark_pct(pix320x200, &FONTS[1]);
    int fi = (lm0 >= lm1) ? 0 : 1;
    int lm = (lm0 >= lm1) ? lm0 : lm1;
    if (lm < LM_THR_PCT) {
        out->hud_visible = 0;
        return;
    }
    const hud_font_t *f = &FONTS[fi];

    uint8_t fg[320 * 200];
    memset(fg, 0, sizeof fg);
    build_fg_mask(pix320x200, pal256, fg);

    /* Gate 2: both '%' glyphs must match the chosen font. */
    uint16_t pc[16];
    cell_bits(fg, 90, 171, f->width, pc);
    float ph = cell_f1(pc, cell_count(pc), f->pct);
    cell_bits(fg, 221, 171, f->width, pc);
    float pa = cell_f1(pc, cell_count(pc), f->pct);
    if (ph < PCT_THR || pa < PCT_THR) {
        out->hud_visible = 0;
        return;
    }
    out->hud_visible = 1;

    float mc = 1.0f;
    int h  = read_number(fg, 90, f, &mc);
    int ar = read_number(fg, 221, f, &mc);
    int am = read_number(fg, 44, f, &mc);

    out->health = (h >= 0) ? h : -1;
    out->armor  = (ar >= 0) ? ar : -1;
    if (am == -2) {
        out->ammo = -1;
        out->ammo_blank = 1;
    } else if (am >= 0) {
        out->ammo = am;
        out->ammo_blank = 0;
    } else {
        out->ammo = -1;
        out->ammo_blank = 0;
    }
    out->min_digit_conf = mc;

    /* ARMS owned weapon indicators (weapons 2..7 at ST_ARMSX=111, ST_ARMSY=172) */
    uint8_t arms = 0;
    for (int i = 0; i < 6; i++) {
        int ax = 111 + (i % 3) * 12;
        int ay = 172 + (i / 3) * 10;
        int yellow_px = 0;
        for (int dy = 0; dy < 6; dy++) {
            for (int dx = 0; dx < 4; dx++) {
                int r, g, b;
                rgb_at(pix320x200, pal256, ax + dx, ay + dy, &r, &g, &b);
                if (r > 125 && g > 105 && (r - b) > 50 && (g - b) > 35) yellow_px++;
            }
        }
        if (yellow_px >= 3) arms |= (uint8_t)(1u << i);
    }
    out->arms_mask = arms;

    /* Coarse pixel-only signature of bottom-center weapon sprite */
    uint32_t wsig = out->ammo_blank ? 0x80000000u : 0u;
    for (int by = 0; by < 2; by++) {
        for (int bx = 0; bx < 4; bx++) {
            long lsum = 0, n = 0;
            int y0 = 136 + by * 15, x0 = 128 + bx * 16;
            for (int y = y0; y < y0 + 15; y += 3) {
                for (int x = x0; x < x0 + 16; x += 4) {
                    int r, g, b;
                    rgb_at(pix320x200, pal256, x, y, &r, &g, &b);
                    lsum += (r * 77 + g * 150 + b * 29) >> 8;
                    n++;
                }
            }
            uint32_t q = n ? (uint32_t)((lsum / n) >> 5) : 0u;
            wsig |= (q & 7u) << ((by * 4 + bx) * 3);
        }
    }
    out->weapon_sig = wsig;
}

/* ---- M8: pixel-only keycard / skull-key slot reader ----
 * Doom draws the three key icons on the right of the status bar at x=239,
 * rows y=171 (blue), y=181 (yellow), y=191 (red); cards are 7x5, skull keys 7x7.
 * Each slot box is x=239..245, 7 rows tall. A slot is LIT when enough pixels in
 * its box carry that key's colour, EMPTY otherwise, UNKNOWN on frames where the
 * status bar landmark says the HUD is not shown (honest UNKNOWN, never guessed). */
#define KEY_BOX_X0 239
#define KEY_BOX_X1 245
#define KEY_MIN_PIXELS 6

int pixel_hud_read_keys(const uint8_t *pix320x200, const uint32_t *pal256, int out_slots[3])
{
    static const int y0[3] = {171, 181, 191};
    out_slots[0] = out_slots[1] = out_slots[2] = PIXEL_KEY_UNKNOWN;
    int lm0 = landmark_pct(pix320x200, &FONTS[0]);
    int lm1 = landmark_pct(pix320x200, &FONTS[1]);
    if ((lm0 >= lm1 ? lm0 : lm1) < LM_THR_PCT) return 0;
    for (int s = 0; s < 3; s++) {
        int hits = 0;
        for (int y = y0[s]; y < y0[s] + 7 && y < 200; y++) {
            for (int x = KEY_BOX_X0; x <= KEY_BOX_X1; x++) {
                /* M8 fix: match palette INDICES, not RGB. The runtime palette turns red
                 * during damage flashes, which made the grey slot background (indices
                 * 100-109) look red and falsely lit the red slot. Indices never change. */
                (void)pal256;
                int ix = pix320x200[y * 320 + x];
                if (s == 0 && ix >= 192 && ix <= 207) hits++;                         /* blue card / skull */
                if (s == 1 && ((ix >= 160 && ix <= 167) || (ix >= 208 && ix <= 239))) hits++; /* yellow card / skull gold-orange */
                if (s == 2 && ix >= 168 && ix <= 191) hits++;                         /* red card / skull */
            }
        }
        out_slots[s] = hits >= KEY_MIN_PIXELS ? PIXEL_KEY_LIT : PIXEL_KEY_EMPTY;
    }
    return 1;
}
