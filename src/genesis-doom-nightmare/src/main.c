/* main.c - Genesis Doom trainer/viewer: headless on Linux, live Win32 window on Windows.
 * Flags: --wad PATH --skill 1..5 (default 1) --episodes N (0 = continuous,
 *        still bounded by GD_HEADLESS_TIC_CEILING in run_headless)
 *        --scale 1|2 --headless --save-dir DIR --threads N --tics-per-action N
 *        --max-tics N (per episode cap) --fast (no real-time pacing)
 *        --preview FILE.png (write one composite frame and exit) --preview-at N */
#include "genesis_doom.h"
#include "genesis/gen_genesis.h"

#include <stdio.h>
#include <errno.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif

/* Rule 2 tic ceiling for run_headless (Gate 5, closing the DQ3
 * continuous mode hole): with --episodes 0 done_all never sets, so
 * this counter is what provably terminates the headless loop. The
 * value sits far above any configured run of record: the defaults
 * are 10 episodes at a 2100 tic per episode cap (21,000 tics) and
 * the battery runs 3 episodes (6,300 tics), so no run of record
 * comes near it and no battery value moves. */
#define GD_HEADLESS_TIC_CEILING 100000000L

/* GZ-06: the process exit code for a headless run that ended by
 * tic-ceiling exhaustion instead of completion, so a supervising
 * script can tell a truncated run from a finished one. Exit 0
 * remains normal completion; 1 is setup failure and 2 is a bad
 * flag (both already in use in this file). */
#define GD_EXIT_TIC_CEILING 3

typedef struct {
    const char *wad, *save_dir, *preview;
    int skill, episodes, scale, headless, threads, tpa, max_tics, fast, preview_at, dir_mode;
} gd_args;

static const char *skill_name(int s)
{
    static const char *const n[6] = {"?", "I'M TOO YOUNG TO DIE", "HEY, NOT TOO ROUGH",
                                     "HURT ME PLENTY", "ULTRA-VIOLENCE", "NIGHTMARE!"};
    return (s >= 1 && s <= 5) ? n[s] : "?";
}

static double now_s(void)
{
#ifdef _WIN32
    return (double)GetTickCount64() / 1000.0;
#else
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
#endif
}

#ifdef _WIN32
static void sleep_ms(int ms) { Sleep((DWORD)ms); }
#endif

/* ---- PNG writer (stored deflate, no deps) ---- */
static uint32_t crc_upd(uint32_t c, const uint8_t *b, size_t n)
{
    GEN_ASSERT(b != NULL || n == 0);
    for (size_t i = 0; i < n; i++) {
        c ^= b[i];
        for (int k = 0; k < 8; k++) c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
    }
    return c;
}
static void be32(uint8_t *p, uint32_t v)
{
    GEN_ASSERT(p != NULL);
    p[0] = v >> 24; p[1] = v >> 16; p[2] = v >> 8; p[3] = v;
}
static int chunk(FILE *f, const char *t, const uint8_t *d, uint32_t n)
{
    GEN_ASSERT(f != NULL && t != NULL);
    GEN_ASSERT(d != NULL || n == 0);
    uint8_t h[8], c[4];
    be32(h, n); memcpy(h + 4, t, 4);
    int ok = fwrite(h, 1, 8, f) == 8;
    if (ok && n) ok = fwrite(d, 1, n, f) == n;
    uint32_t crc = crc_upd(0xFFFFFFFFu, (const uint8_t *)t, 4);
    if (n) crc = crc_upd(crc, d, n);
    be32(c, crc ^ 0xFFFFFFFFu);
    if (ok) ok = fwrite(c, 1, 4, f) == 4;
    return ok ? 0 : -1;
}
static int write_png(const char *path, const uint32_t *fb, int w, int h)
{
    size_t rb = (size_t)w * 3 + 1, rl = rb * (size_t)h;
    size_t nb = (rl + 65534u) / 65535u, zl = 2 + rl + nb * 5 + 4, zp = 0, rp = 0;
    uint8_t *raw = (uint8_t *)malloc(rl);
    uint8_t *z = (uint8_t *)malloc(zl);
    FILE *f = NULL;
    GEN_ASSERT(path != NULL && fb != NULL);
    GEN_ASSERT(w > 0 && h > 0);
    if (!raw || !z) { free(raw); free(z); return -1; }
    f = fopen(path, "wb");
    if (!f) { free(raw); free(z); return -1; }
    static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    int ok = fwrite(sig, 1, 8, f) == 8;
    uint8_t ih[13] = {0}; be32(ih, (uint32_t)w); be32(ih + 4, (uint32_t)h); ih[8] = 8; ih[9] = 2;
    if (ok) ok = chunk(f, "IHDR", ih, 13) == 0;
    for (int y = 0; y < h; y++) {
        raw[(size_t)y * rb] = 0;
        for (int x = 0; x < w; x++) {
            uint32_t c = fb[(size_t)y * w + x];
            uint8_t *d = raw + (size_t)y * rb + 1 + (size_t)x * 3;
            d[0] = c >> 16; d[1] = c >> 8; d[2] = c;
        }
    }
    uint32_t s1 = 1, s2 = 0;
    for (size_t i = 0; i < rl; i++) { s1 = (s1 + raw[i]) % 65521u; s2 = (s2 + s1) % 65521u; }
    z[zp++] = 0x78; z[zp++] = 0x01;
    while (rp < rl) {
        GEN_ASSERT(rp <= rl && zp <= zl);
        size_t n = rl - rp; if (n > 65535u) n = 65535u;
        z[zp++] = (rp + n >= rl); z[zp++] = n & 255; z[zp++] = (n >> 8) & 255;
        z[zp++] = ~n & 255; z[zp++] = (~n >> 8) & 255;
        memcpy(z + zp, raw + rp, n); zp += n; rp += n;
    }
    GEN_ASSERT(rp == rl);
    be32(z + zp, (s2 << 16) | s1); zp += 4;
    GEN_ASSERT(zp == zl);
    if (ok) ok = chunk(f, "IDAT", z, (uint32_t)zp) == 0;
    if (ok) ok = chunk(f, "IEND", NULL, 0) == 0;
    free(raw); free(z);
    int cres = fclose(f);
    if (!ok || cres != 0) return -1;
    return 0;
}

/* ---- simulation ---- */
typedef struct {
    gd_args a;
    gd_learner_t *L;
    gd_status_t st;
    int episode;         /* 1-based current */
    int finished;        /* episodes completed */
    int done_all, fatal_err;
    int surv, since_decision, action;
    int32_t tok[GD_TOKENS], last_tok[GD_TOKENS];
    int prev_health, prev_kills, prev_x, prev_y, have_prev;
    float ep_reward;
    long total_tics;
    double t0, tics_per_sec;
    int episodes_done_reason_dead, exits;
    int n_eps;
    /* GZ-03: the summary needs only the first five rewards and
     * the most recent five. ep_first holds the first five in
     * order; ep_last is a circular buffer of the most recent
     * five, written at ep_last_pos (the next write slot). No
     * full history is retained, so no episode count can index
     * beyond what was stored. */
    float ep_first[5];
    float ep_last[5];
    int ep_last_pos;
} gd_sim;

extern int gd_doom_player_xy(int *x, int *y);

static int sim_start_episode(gd_sim *S)
{
    GEN_ASSERT(S != NULL);
    if (gd_doom_reset((uint32_t)S->episode) != 0) {
        fprintf(stderr, "gd_doom_reset failed at episode %d\n", S->episode);
        S->fatal_err = 1;
        S->done_all = 1;
        return -1;
    }
    S->surv = 0; S->since_decision = 0; S->ep_reward = 0; S->have_prev = 0;
    S->action = GD_WAIT;
    GEN_ASSERT(S->action == GD_WAIT && S->surv == 0);
    return 0;
}

static void sim_end_episode(gd_sim *S, const char *why)
{
    GEN_ASSERT(S != NULL && why != NULL && S->L != NULL);
    S->finished++;
    if (S->n_eps < 5) S->ep_first[S->n_eps] = S->ep_reward;
    S->ep_last[S->ep_last_pos] = S->ep_reward;
    S->ep_last_pos = (S->ep_last_pos + 1) % 5;
    S->n_eps++;
    GEN_ASSERT(S->finished == S->n_eps);
    gd_learner_dream(S->L, &S->st, S->ep_reward);
    gd_doom_state_t d; gd_doom_state(&d);
    printf("episode %d: %s after %d tics, kills %d/%d, health %d, reward %.2f | dream %d %s, val %.4f -> %.4f, keep %d rollback %d\n",
           S->episode, why, S->surv, d.kills, d.totalkills, d.health, S->ep_reward,
           S->st.dreams, S->st.last_outcome, S->st.last_loss_pre, S->st.last_loss_post, S->st.keeps, S->st.rollbacks);
    fflush(stdout);
    S->episode++;
    if (S->a.episodes > 0 && S->finished >= S->a.episodes) { S->done_all = 1; return; }
    sim_start_episode(S);
    GEN_ASSERT(S->action == GD_WAIT);
}

/* advance one Doom tic; returns 0 normally */
static void sim_tic(gd_sim *S)
{
    gd_doom_state_t d;
    GEN_ASSERT(S != NULL);
    if (S->done_all) return;
    GEN_ASSERT(S->episode >= 1);
    if (S->since_decision == 0) {
        gd_tokens_from_frame(gd_doom_pixels(), gd_doom_palette(), S->tok);
        memcpy(S->last_tok, S->tok, sizeof S->tok);
        S->action = gd_learner_act(S->L, S->tok, &S->st, 1);
        GEN_ASSERT(S->action >= 0 && S->action < GD_NACTIONS);
    }
    if (gd_doom_tic(gd_action_pad(S->action)) != 0) {
        S->fatal_err = 1;
        S->done_all = 1;
        return;
    }
    S->surv++; S->total_tics++;
    S->since_decision++;
    gd_doom_state(&d);
    if (S->since_decision >= S->a.tpa || d.dead || d.gamestate != 0) {
        float r = 0.02f; /* small survival reward per decision */
        int x = 0, y = 0;
        gd_doom_player_xy(&x, &y);
        if (S->have_prev) {
            r += 1.0f * (float)(d.kills - S->prev_kills);
            r -= 0.02f * (float)(S->prev_health - d.health > 0 ? S->prev_health - d.health : 0);
            double dx = (double)(x - S->prev_x) / 65536.0, dy = (double)(y - S->prev_y) / 65536.0;
            double dist = dx * dx + dy * dy;
            r += dist > 64.0 ? 0.03f : -0.01f;   /* moved more than 8 map units */
        }
        if (d.dead) r -= 2.0f;
        if (d.gamestate == 1) r += 5.0f;          /* GS_INTERMISSION: level finished */
        gd_learner_record(S->L, S->last_tok, S->action, r);
        S->ep_reward += r;
        S->prev_health = d.health; S->prev_kills = d.kills; S->prev_x = x; S->prev_y = y; S->have_prev = 1;
        S->since_decision = 0;
    }
    S->st.episode = S->episode;
    S->st.skill_cli = S->a.skill;
    S->st.doom = d;
    S->st.survival_tics = S->surv;
    S->st.ep_reward = S->ep_reward;
    {
        double el = now_s() - S->t0;
        S->tics_per_sec = el > 0 ? (double)S->total_tics / el : 0;
    }
    if (d.dead && S->surv > 10) { S->episodes_done_reason_dead++; sim_end_episode(S, "died"); }
    else if (d.gamestate == 1) { S->exits++; sim_end_episode(S, "level finished"); }
    else if (S->surv >= S->a.max_tics) sim_end_episode(S, "tic cap");
    else if (d.gamestate != 0 && S->surv > 35) sim_end_episode(S, "left level");
}

static void compose(gd_sim *S, gd_canvas_t *c, int scale)
{
    GEN_ASSERT(S != NULL && c != NULL);
    GEN_ASSERT(S->L != NULL);
    GEN_ASSERT(scale == 1 || scale == 2);
    int dw = GD_VIEW_W * scale, dh = GD_VIEW_H * scale;
    gd_render_doom_pane(c, dw, dh);
    gd_learner_status(S->L, &S->st);
    gd_render_panel(c, dw, 0, GD_PANEL_W, dh, &S->st, S->a.threads, S->a.wad, S->tics_per_sec);
}

static int parse_int(const char *flag, const char *val, int min_v, int max_v)
{
    char *end = NULL;
    long v;
    if (!val || val[0] == '\0') {
        fprintf(stderr, "invalid integer for %s: empty\n", flag);
        exit(2);
    }
    errno = 0;
    v = strtol(val, &end, 10);
    if (errno != 0 || !end || *end != '\0' || v < (long)min_v || v > (long)max_v) {
        fprintf(stderr, "invalid integer for %s: '%s' (expected %d..%d)\n",
                flag, val, min_v, max_v);
        exit(2);
    }
    return (int)v;
}

static void parse(int argc, char **argv, gd_args *a)
{
    GEN_ASSERT(a != NULL && argv != NULL && argc >= 1);
    memset(a, 0, sizeof *a);
    a->wad = "freedoom1.wad"; a->save_dir = "runs";
    a->skill = 1; a->episodes = 10; a->scale = 1; a->tpa = 4; a->max_tics = 2100; a->preview_at = 400;
    a->dir_mode = GD_DIR_STRICT;
#ifdef _WIN32
    a->threads = 10;
#else
    a->threads = 1;
#endif
    int seen_resume = 0, seen_overwrite = 0;
    for (int i = 1; i < argc; i++) {
        const char *k = argv[i];
        int has = i + 1 < argc;
        if (!strcmp(k, "--wad") && has) a->wad = argv[++i];
        else if (!strcmp(k, "--skill") && has) a->skill = parse_int(k, argv[++i], 1, 5);
        else if (!strcmp(k, "--episodes") && has) a->episodes = parse_int(k, argv[++i], 0, 1000000);
        else if (!strcmp(k, "--scale") && has) a->scale = parse_int(k, argv[++i], 1, 2);
        else if (!strcmp(k, "--headless")) a->headless = 1;
        else if (!strcmp(k, "--save-dir") && has) a->save_dir = argv[++i];
        else if (!strcmp(k, "--resume")) { a->dir_mode = GD_DIR_RESUME; seen_resume = 1; }
        else if (!strcmp(k, "--overwrite")) { a->dir_mode = GD_DIR_OVERWRITE; seen_overwrite = 1; }
        else if (!strcmp(k, "--u16-headroom")) gd_learner_use_u16_headroom(1);
        else if (!strcmp(k, "--threads") && has) a->threads = parse_int(k, argv[++i], 1, GD_THREADS_MAX);
        else if (!strcmp(k, "--tics-per-action") && has) a->tpa = parse_int(k, argv[++i], 1, 1000);
        else if (!strcmp(k, "--max-tics") && has) a->max_tics = parse_int(k, argv[++i], 1, 10000000);
        else if (!strcmp(k, "--fast")) a->fast = 1;
        else if (!strcmp(k, "--preview") && has) a->preview = argv[++i];
        else if (!strcmp(k, "--preview-at") && has) a->preview_at = parse_int(k, argv[++i], 1, 200000);
        else { fprintf(stderr, "unknown or incomplete flag: %s\n", k); exit(2); }
    }
    if (seen_resume && seen_overwrite) {
        fprintf(stderr, "--resume and --overwrite cannot be used together\n");
        exit(2);
    }
    if (strlen(a->save_dir) == 0 || strlen(a->save_dir) >= 480) {
        fprintf(stderr, "invalid --save-dir path length\n");
        exit(2);
    }
    GEN_ASSERT(a->skill >= 1 && a->skill <= 5);
    GEN_ASSERT(a->scale == 1 || a->scale == 2);
    GEN_ASSERT(a->threads >= 1 && a->threads <= GD_THREADS_MAX);
    GEN_ASSERT(a->wad != NULL && a->save_dir != NULL);
    if (a->preview) a->headless = 1;
#ifndef _WIN32
    a->headless = 1; /* Linux build is headless (preview writes a PNG) */
#endif
}

static int sim_init(gd_sim *S, gd_args *a)
{
    GEN_ASSERT(S != NULL && a != NULL);
    GEN_ASSERT(a->wad != NULL && a->save_dir != NULL);
    memset(S, 0, sizeof *S);
    S->a = *a;
    if (gd_doom_open(a->wad, a->skill) != 0) return -1;
    S->L = gd_learner_create_ex(a->save_dir, a->threads, 20261219u, a->dir_mode);
    if (S->L) gd_learner_status(S->L, &S->st);
    if (!S->L) return -1;
    S->episode = 1;
    S->t0 = now_s();
    if (sim_start_episode(S) != 0) return -1;
    printf("Genesis Doom: wad %s, skill %d (%s), threads %d, episodes %d, Genesis params %lu\n",
           a->wad, a->skill, skill_name(a->skill), a->threads, a->episodes, (unsigned long)S->st.params);
    GEN_ASSERT(S->L != NULL && S->episode == 1);
    return 0;
}

static void summary(gd_sim *S)
{
    GEN_ASSERT(S != NULL && S->L != NULL);
    double el = now_s() - S->t0;
    int n = S->n_eps, k = n < 5 ? n : 5;
    GEN_ASSERT(S->finished == S->n_eps);
    float f = 0, l = 0;
    /* First five in order from ep_first; last five newest-first
     * from the circular buffer: the i-th most recent reward sits
     * at (n - 1 - i) mod 5. Same values, same summation order as
     * the retired full-history indexing. */
    for (int i = 0; i < k; i++) { f += S->ep_first[i]; l += S->ep_last[(n - 1 - i) % 5]; }
    gd_learner_status(S->L, &S->st);
    printf("--- summary ---\n");
    printf("episodes completed: %d (died %d, level finished %d)\n", S->finished, S->episodes_done_reason_dead, S->exits);
    printf("total tics: %ld, wall %.2f s, %.1f tics/s overall\n", S->total_tics, el, el > 0 ? S->total_tics / el : 0);
    printf("Genesis parameters: %lu\n", (unsigned long)S->st.params);
    if (k) printf("mean episode reward first %d: %.2f, last %d: %.2f\n", k, f / k, k, l / k);
    printf("dreams: %d, KEEP %d, ROLLBACK %d, ABORT %d, dream time %.2f s\n", S->st.dreams, S->st.keeps, S->st.rollbacks, S->st.aborts, gd_learner_train_seconds(S->L));
    printf("journal: %s -> %s (head %.16s)\n", gd_learner_journal_path(S->L), gd_learner_verify_journal(S->L) == 0 ? "VERIFIED" : "BROKEN", S->st.journal_head);
    if (gd_learner_save_checkpoint(S->L) != 0) S->fatal_err = 1;
    printf("weights digest: %s\n", S->st.weights_digest);
}

static int run_preview(gd_sim *S, int scale)
{
    int cw = GD_VIEW_W * scale + GD_PANEL_W;
    int ch = GD_VIEW_H * scale;
    uint32_t *px = (uint32_t *)calloc((size_t)cw * ch, 4);
    GEN_ASSERT(S != NULL);
    GEN_ASSERT(cw > 0 && ch > 0);
    if (!px) { summary(S); return 1; }
    for (int guard = 0; guard < 200000 && S->total_tics < S->a.preview_at && !S->done_all; guard++) sim_tic(S);
    gd_canvas_t c;
    c.w = cw; c.h = ch; c.px = px;
    compose(S, &c, scale);
    int rc = write_png(S->a.preview, c.px, c.w, c.h);
    printf("preview written: %s (%dx%d)\n", S->a.preview, c.w, c.h);
    free(px);
    summary(S);
    return (rc == 0 && !S->fatal_err) ? 0 : 1;
}

static int run_headless(gd_sim *S)
{
    GEN_ASSERT(S != NULL);
    if (S->a.preview) return run_preview(S, S->a.scale);
    long tics = 0;
    while (!S->done_all && tics < GD_HEADLESS_TIC_CEILING) { sim_tic(S); tics++; }
    GEN_ASSERT(tics <= GD_HEADLESS_TIC_CEILING);
    summary(S);
    /* GZ-06: completion returns 0; ceiling exhaustion returns
     * GD_EXIT_TIC_CEILING, so the two endings are distinguishable
     * from outside the process. */
    if (S->fatal_err) return 1;
    return S->done_all ? 0 : GD_EXIT_TIC_CEILING;
}

#ifdef _WIN32
static gd_sim *g_sim;
static int g_scale;
static uint32_t *g_fb;
static BITMAPINFO g_bmi;
static int g_paused;

static void present(HWND h)
{
    gd_canvas_t c;
    GEN_ASSERT(g_sim != NULL && g_fb != NULL);
    GEN_ASSERT(g_scale == 1 || g_scale == 2);
    int dw = GD_VIEW_W * g_scale, dh = GD_VIEW_H * g_scale;
    c.w = dw + GD_PANEL_W; c.h = dh; c.px = g_fb;
    compose(g_sim, &c, g_scale);
    InvalidateRect(h, NULL, FALSE);
}

static void resize_window(HWND h)
{
    uint32_t *fb = (uint32_t *)calloc((size_t)(GD_VIEW_W * g_scale + GD_PANEL_W) * GD_VIEW_H * g_scale, 4);
    GEN_ASSERT(g_scale == 1 || g_scale == 2);
    GEN_ASSERT(h != NULL);
    RECT r = {0, 0, GD_VIEW_W * g_scale + GD_PANEL_W, GD_VIEW_H * g_scale};
    AdjustWindowRect(&r, (DWORD)GetWindowLongPtr(h, GWL_STYLE), FALSE);
    SetWindowPos(h, NULL, 0, 0, r.right - r.left, r.bottom - r.top, SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE);
    free(g_fb);
    g_fb = fb;
    /* Draw into the new framebuffer now; while paused the loop
     * skips redraws, which would otherwise leave the window blank. */
    if (g_fb && g_sim) present(h);
}

static LRESULT CALLBACK wndproc(HWND h, UINT m, WPARAM w, LPARAM l)
{
    switch (m) {
    case WM_MOUSEACTIVATE: return MA_NOACTIVATE;
    case WM_KEYDOWN:
        if (w == '1') { g_scale = 1; resize_window(h); }
        else if (w == '2') { g_scale = 2; resize_window(h); }
        else if (w == VK_SPACE) g_paused = !g_paused;
        else if (w == VK_ESCAPE) DestroyWindow(h);
        return 0;
    case WM_PAINT: {
        PAINTSTRUCT ps; HDC dc = BeginPaint(h, &ps);
        int cw = GD_VIEW_W * g_scale + GD_PANEL_W, ch = GD_VIEW_H * g_scale;
        g_bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
        g_bmi.bmiHeader.biWidth = cw; g_bmi.bmiHeader.biHeight = -ch;
        g_bmi.bmiHeader.biPlanes = 1; g_bmi.bmiHeader.biBitCount = 32; g_bmi.bmiHeader.biCompression = BI_RGB;
        StretchDIBits(dc, 0, 0, cw, ch, 0, 0, cw, ch, g_fb, &g_bmi, DIB_RGB_COLORS, SRCCOPY);
        EndPaint(h, &ps);
        return 0;
    }
    case WM_DESTROY: PostQuitMessage(0); return 0;
    }
    return DefWindowProc(h, m, w, l);
}

static int run_window(gd_sim *S)
{
    GEN_ASSERT(S != NULL);
    WNDCLASS wc; memset(&wc, 0, sizeof wc);
    wc.lpfnWndProc = wndproc; wc.hInstance = GetModuleHandle(NULL);
    wc.lpszClassName = "GenesisDoomWnd"; wc.hCursor = LoadCursor(NULL, IDC_ARROW);
    wc.hbrBackground = (HBRUSH)GetStockObject(BLACK_BRUSH);
    RegisterClass(&wc);
    g_sim = S; g_scale = S->a.scale;
    HWND h = CreateWindowEx(WS_EX_NOACTIVATE, wc.lpszClassName, "Genesis Doom - Mjolnir Genesis + PCHIE status",
                            WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX,
                            CW_USEDEFAULT, CW_USEDEFAULT, 100, 100, NULL, NULL, wc.hInstance, NULL);
    resize_window(h);
    ShowWindow(h, SW_SHOWNOACTIVATE);
    double next = now_s();
    double next_draw = 0.0;
    int quit = 0;
    while (!quit) {
        MSG msg;
        while (PeekMessage(&msg, NULL, 0, 0, PM_REMOVE)) {
            if (msg.message == WM_QUIT) { quit = 1; break; }
            TranslateMessage(&msg); DispatchMessage(&msg);
        }
        if (!quit) {
            double t = now_s();
            if (!g_paused && !S->done_all) {
                if (S->a.fast) { for (int i = 0; i < 8; i++) sim_tic(S); }
                else if (t >= next) { sim_tic(S); next += 1.0 / 35.0; if (next < t - 0.2) next = t; }
            }
            if ((!g_paused || next_draw == 0.0) && t >= next_draw) {
                present(h);
                next_draw = t + (1.0 / 30.0);
            }
            sleep_ms(S->a.fast ? 1 : 5);
        }
    }
    GEN_ASSERT(quit == 1);
    summary(S);
    return S->fatal_err ? 1 : 0;
}
#endif

int main(int argc, char **argv)
{
    gd_args a; gd_sim S;
    parse(argc, argv, &a);
    if (sim_init(&S, &a) != 0) return 1;
    int rc;
#ifdef _WIN32
    rc = a.headless ? run_headless(&S) : run_window(&S);
#else
    rc = run_headless(&S);
#endif
    gd_learner_free(S.L);
    gd_doom_close();
    return rc;
}
