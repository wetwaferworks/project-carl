/* main.c - Genesis Doom trainer/viewer: headless on Linux, live Win32 window on Windows.
 * Flags: --wad PATH --skill 1..5 (default 1) --episodes N (0 = continuous)
 *        --scale 1|2 --headless --save-dir DIR --threads N --tics-per-action N
 *        --max-tics N (per episode cap) --fast (no real-time pacing)
 *        --preview FILE.png (write one composite frame and exit) --preview-at N
 * Project Marine M1:
 *        --arm m0|m1 (default m1; m0 = Baseline A reward)
 *        --no-learn (learning-disabled twin: dreams skipped, learn_enabled=0)
 *        --load-weights FILE.gnck (start from an existing Genesis checkpoint)
 * Writes --save-dir/episodes.csv, one row per finished episode. */
#include "genesis_doom.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif

typedef struct {
    const char *wad, *save_dir, *preview, *load_weights;
    int skill, episodes, scale, headless, threads, tpa, max_tics, fast, preview_at;
    int arm_m1, learn;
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
    for (size_t i = 0; i < n; i++) {
        c ^= b[i];
        for (int k = 0; k < 8; k++) c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
    }
    return c;
}
static void be32(uint8_t *p, uint32_t v) { p[0] = v >> 24; p[1] = v >> 16; p[2] = v >> 8; p[3] = v; }
static void chunk(FILE *f, const char *t, const uint8_t *d, uint32_t n)
{
    uint8_t h[8], c[4];
    be32(h, n); memcpy(h + 4, t, 4); fwrite(h, 1, 8, f);
    if (n) fwrite(d, 1, n, f);
    uint32_t crc = crc_upd(0xFFFFFFFFu, (const uint8_t *)t, 4);
    if (n) crc = crc_upd(crc, d, n);
    be32(c, crc ^ 0xFFFFFFFFu); fwrite(c, 1, 4, f);
}
static int write_png(const char *path, const uint32_t *fb, int w, int h)
{
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    fwrite(sig, 1, 8, f);
    uint8_t ih[13] = {0}; be32(ih, (uint32_t)w); be32(ih + 4, (uint32_t)h); ih[8] = 8; ih[9] = 2;
    chunk(f, "IHDR", ih, 13);
    size_t rb = (size_t)w * 3 + 1, rl = rb * (size_t)h;
    uint8_t *raw = malloc(rl);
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
    size_t nb = (rl + 65534u) / 65535u, zl = 2 + rl + nb * 5 + 4, zp = 0, rp = 0;
    uint8_t *z = malloc(zl);
    z[zp++] = 0x78; z[zp++] = 0x01;
    while (rp < rl) {
        size_t n = rl - rp; if (n > 65535u) n = 65535u;
        z[zp++] = (rp + n >= rl); z[zp++] = n & 255; z[zp++] = (n >> 8) & 255;
        z[zp++] = ~n & 255; z[zp++] = (~n >> 8) & 255;
        memcpy(z + zp, raw + rp, n); zp += n; rp += n;
    }
    be32(z + zp, (s2 << 16) | s1); zp += 4;
    chunk(f, "IDAT", z, (uint32_t)zp);
    chunk(f, "IEND", NULL, 0);
    free(raw); free(z); fclose(f);
    return 0;
}

/* ---- simulation ---- */
typedef struct {
    gd_args a;
    gd_learner_t *L;
    gd_status_t st;
    int episode;         /* 1-based current */
    int finished;        /* episodes completed */
    int done_all;
    int surv, since_decision, action;
    int32_t tok[GD_TOKENS], last_tok[GD_TOKENS];
    int prev_health, prev_kills, prev_x, prev_y, have_prev;
    float ep_reward;
    long total_tics;
    double t0, tics_per_sec;
    int episodes_done_reason_dead, exits;
    int n_eps;
    char csv_path[700];
    float ep_rewards[4096];
} gd_sim;

extern int gd_doom_player_xy(int *x, int *y);

static void sim_start_episode(gd_sim *S)
{
    gd_doom_reset((uint32_t)S->episode);
    gd_grader_reset();
    S->surv = 0; S->since_decision = 0; S->ep_reward = 0; S->have_prev = 0;
    S->action = GD_WAIT;
}

static void csv_write(gd_sim *S, const char *why)
{
    FILE *f = fopen(S->csv_path, "a");
    const gd_ep_stats_t *e = gd_grader_stats();
    long sz;
    if (!f) return;
    fseek(f, 0, SEEK_END); sz = ftell(f);
    if (sz == 0)
        fprintf(f, "episode,arm,learn_enabled,seed,skill,tics,end_reason,kills,damage_dealt,damage_taken,"
                   "shots_fired,shots_hit,unique_areas,doors_opened,keys_acquired,pickups_beneficial,"
                   "distance_traveled,repetitive_detections,reward_total,reward_explore,reward_doors,"
                   "reward_keys,reward_pickups,reward_combat,reward_level,reward_penalties,hemi_agreement,"
                   "dream_outcome,dream_reason,val_loss_start,val_loss_cand,weights_sha256,journal_head\n");
    fprintf(f, "%d,%s,%d,%u,%d,%d,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.1f,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,%s,%s,%.6f,%.6f,%s,%s\n",
            S->episode, S->a.arm_m1 ? "m1" : "m0", S->a.learn, 20261219u, S->a.skill, S->surv, why,
            e->kills, e->damage_dealt, e->damage_taken, e->shots_fired, e->shots_hit, e->unique_areas,
            e->doors_opened, e->keys_acquired, e->pickups_beneficial, e->distance_traveled,
            e->repetitive_detections, S->ep_reward,
            S->a.arm_m1 ? e->reward_explore : 0.f, e->reward_doors, e->reward_keys, e->reward_pickups,
            e->reward_combat, e->reward_level, e->reward_penalties,
            0.5f + 0.5f * S->st.hemi_agree, S->st.last_outcome, gd_learner_dream_reason(S->L),
            S->st.last_loss_pre, S->st.last_loss_post, S->st.weights_digest, S->st.journal_head);
    fclose(f);
}

static void sim_end_episode(gd_sim *S, const char *why)
{
    S->finished++;
    if (S->n_eps < 4096) S->ep_rewards[S->n_eps] = S->ep_reward;
    S->n_eps++;
    gd_learner_dream(S->L, &S->st, S->ep_reward);
    csv_write(S, why);
    gd_doom_state_t d; gd_doom_state(&d);
    printf("episode %d: %s after %d tics, kills %d/%d, health %d, reward %.2f | dream %d %s, val %.4f -> %.4f, keep %d rollback %d\n",
           S->episode, why, S->surv, d.kills, d.totalkills, d.health, S->ep_reward,
           S->st.dreams, S->st.last_outcome, S->st.last_loss_pre, S->st.last_loss_post, S->st.keeps, S->st.rollbacks);
    fflush(stdout);
    S->episode++;
    if (S->a.episodes > 0 && S->finished >= S->a.episodes) { S->done_all = 1; return; }
    sim_start_episode(S);
}

/* advance one Doom tic; returns 0 normally */
static void sim_tic(gd_sim *S)
{
    gd_doom_state_t d;
    if (S->done_all) return;
    if (S->since_decision == 0) {
        gd_tokens_from_frame(gd_doom_pixels(), gd_doom_palette(), S->tok);
        memcpy(S->last_tok, S->tok, sizeof S->tok);
        S->action = gd_learner_act(S->L, S->tok, &S->st, 1);
    }
    gd_doom_tic(gd_action_pad(S->action));
    gd_grader_tic(S->action);
    S->surv++; S->total_tics++;
    S->since_decision++;
    gd_doom_state(&d);
    if (S->since_decision >= S->a.tpa || d.dead || d.gamestate != 0) {
        float r = 0.02f; /* small survival reward per decision (Baseline A / m0 only) */
        int x = 0, y = 0;
        gd_doom_player_xy(&x, &y);
        if (S->a.arm_m1) {
            r = gd_grader_reward_m1();   /* M1 table, no per-tic survival bonus */
        } else {
        gd_grader_discard();
        if (S->have_prev) {
            r += 1.0f * (float)(d.kills - S->prev_kills);
            r -= 0.02f * (float)(S->prev_health - d.health > 0 ? S->prev_health - d.health : 0);
            double dx = (double)(x - S->prev_x) / 65536.0, dy = (double)(y - S->prev_y) / 65536.0;
            double dist = dx * dx + dy * dy;
            r += dist > 64.0 ? 0.03f : -0.01f;   /* moved more than 8 map units */
        }
        if (d.dead) r -= 2.0f;
        if (d.gamestate == 1) r += 5.0f;          /* GS_INTERMISSION: level finished */
        }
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
    S->st.ep = *gd_grader_stats();
    S->st.arm = S->a.arm_m1 ? "m1" : "m0";
    S->st.learn_enabled = S->a.learn;
    S->st.dream_reason = gd_learner_dream_reason(S->L);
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
    int dw = GD_VIEW_W * scale, dh = GD_VIEW_H * scale;
    gd_render_doom_pane(c, dw, dh);
    gd_learner_status(S->L, &S->st);
    gd_render_panel(c, dw, 0, GD_PANEL_W, dh, &S->st, S->a.threads, S->a.wad, S->tics_per_sec);
}

static void parse(int argc, char **argv, gd_args *a)
{
    memset(a, 0, sizeof *a);
    a->wad = "freedoom1.wad"; a->save_dir = "runs";
    a->arm_m1 = 1; a->learn = 1;
    a->skill = 1; a->episodes = 10; a->scale = 1; a->tpa = 4; a->max_tics = 2100; a->preview_at = 400;
#ifdef _WIN32
    a->threads = 10;
#else
    a->threads = 1;
#endif
    for (int i = 1; i < argc; i++) {
        const char *k = argv[i];
        int has = i + 1 < argc;
        if (!strcmp(k, "--wad") && has) a->wad = argv[++i];
        else if (!strcmp(k, "--skill") && has) a->skill = atoi(argv[++i]);
        else if (!strcmp(k, "--episodes") && has) a->episodes = atoi(argv[++i]);
        else if (!strcmp(k, "--scale") && has) a->scale = atoi(argv[++i]);
        else if (!strcmp(k, "--headless")) a->headless = 1;
        else if (!strcmp(k, "--save-dir") && has) a->save_dir = argv[++i];
        else if (!strcmp(k, "--threads") && has) a->threads = atoi(argv[++i]);
        else if (!strcmp(k, "--tics-per-action") && has) a->tpa = atoi(argv[++i]);
        else if (!strcmp(k, "--max-tics") && has) a->max_tics = atoi(argv[++i]);
        else if (!strcmp(k, "--fast")) a->fast = 1;
        else if (!strcmp(k, "--preview") && has) a->preview = argv[++i];
        else if (!strcmp(k, "--preview-at") && has) a->preview_at = atoi(argv[++i]);
        else if (!strcmp(k, "--arm") && has) {
            const char *v = argv[++i];
            if (!strcmp(v, "m0")) a->arm_m1 = 0;
            else if (!strcmp(v, "m1")) a->arm_m1 = 1;
            else { fprintf(stderr, "--arm must be m0 or m1\n"); exit(2); }
        }
        else if (!strcmp(k, "--no-learn")) a->learn = 0;
        else if (!strcmp(k, "--load-weights") && has) a->load_weights = argv[++i];
        else { fprintf(stderr, "unknown or incomplete flag: %s\n", k); exit(2); }
    }
    if (a->skill < 1) a->skill = 1;
    if (a->skill > 5) a->skill = 5;
    if (a->scale != 2) a->scale = 1;
    if (a->threads < 1) a->threads = 1;
    if (a->threads > GD_THREADS_MAX) a->threads = GD_THREADS_MAX;
    if (a->tpa < 1) a->tpa = 1;
    if (a->preview) a->headless = 1;
#ifndef _WIN32
    a->headless = 1; /* Linux build is headless (preview writes a PNG) */
#endif
}

static int sim_init(gd_sim *S, gd_args *a)
{
    memset(S, 0, sizeof *S);
    S->a = *a;
    if (gd_doom_open(a->wad, a->skill) != 0) return -1;
    S->L = gd_learner_create(a->save_dir, a->threads, 20261219u);
    if (!S->L) return -1;
    if (a->load_weights) {
        if (gd_learner_load_weights(S->L, a->load_weights) != 0) {
            fprintf(stderr, "could not load weights from %s\n", a->load_weights);
            return -1;
        }
        S->st.loaded_weights = 1;
    }
    gd_learner_set_learn(S->L, a->learn);
    gd_learner_status(S->L, &S->st);
    snprintf(S->csv_path, sizeof S->csv_path, "%s/episodes.csv", a->save_dir);
    S->episode = 1;
    S->t0 = now_s();
    sim_start_episode(S);
    printf("Project Marine %s: wad %s, skill %d (%s), threads %d, episodes %d, learn %d, Genesis params %lu\n",
           a->arm_m1 ? "M1" : "M0", a->wad, a->skill, skill_name(a->skill), a->threads, a->episodes, a->learn, (unsigned long)S->st.params);
    if (a->load_weights) printf("loaded weights: %s (digest %.16s)\n", a->load_weights, S->st.weights_digest);
    return 0;
}

static void summary(gd_sim *S)
{
    double el = now_s() - S->t0;
    int n = S->n_eps, k = n < 5 ? n : 5;
    float f = 0, l = 0;
    for (int i = 0; i < k; i++) { f += S->ep_rewards[i]; l += S->ep_rewards[n - 1 - i]; }
    gd_learner_status(S->L, &S->st);
    printf("--- summary ---\n");
    printf("episodes completed: %d (died %d, level finished %d)\n", S->finished, S->episodes_done_reason_dead, S->exits);
    printf("total tics: %ld, wall %.2f s, %.1f tics/s overall\n", S->total_tics, el, el > 0 ? S->total_tics / el : 0);
    printf("Genesis parameters: %lu\n", (unsigned long)S->st.params);
    if (k) printf("mean episode reward first %d: %.2f, last %d: %.2f\n", k, f / k, k, l / k);
    printf("dreams: %d, KEEP %d, ROLLBACK %d, ABORT %d, dream time %.2f s\n", S->st.dreams, S->st.keeps, S->st.rollbacks, S->st.aborts, gd_learner_train_seconds(S->L));
    printf("journal: %s -> %s (head %.16s)\n", gd_learner_journal_path(S->L), gd_learner_verify_journal(S->L) == 0 ? "VERIFIED" : "BROKEN", S->st.journal_head);
    printf("weights digest: %s\n", S->st.weights_digest);
}

static int run_headless(gd_sim *S)
{
    if (S->a.preview) {
        int scale = S->a.scale;
        for (int guard = 0; guard < 200000 && S->total_tics < S->a.preview_at && !S->done_all; guard++) sim_tic(S);
        gd_canvas_t c;
        c.w = GD_VIEW_W * scale + GD_PANEL_W; c.h = GD_VIEW_H * scale;
        c.px = calloc((size_t)c.w * c.h, 4);
        compose(S, &c, scale);
        int rc = write_png(S->a.preview, c.px, c.w, c.h);
        printf("preview written: %s (%dx%d)\n", S->a.preview, c.w, c.h);
        free(c.px);
        summary(S);
        return rc == 0 ? 0 : 1;
    }
    while (!S->done_all) sim_tic(S);
    summary(S);
    return 0;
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
    int dw = GD_VIEW_W * g_scale, dh = GD_VIEW_H * g_scale;
    c.w = dw + GD_PANEL_W; c.h = dh; c.px = g_fb;
    compose(g_sim, &c, g_scale);
    InvalidateRect(h, NULL, FALSE);
}

static void resize_window(HWND h)
{
    RECT r = {0, 0, GD_VIEW_W * g_scale + GD_PANEL_W, GD_VIEW_H * g_scale};
    AdjustWindowRect(&r, (DWORD)GetWindowLongPtr(h, GWL_STYLE), FALSE);
    SetWindowPos(h, NULL, 0, 0, r.right - r.left, r.bottom - r.top, SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE);
    free(g_fb);
    g_fb = calloc((size_t)(GD_VIEW_W * g_scale + GD_PANEL_W) * GD_VIEW_H * g_scale, 4);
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
    for (;;) {
        MSG msg;
        while (PeekMessage(&msg, NULL, 0, 0, PM_REMOVE)) {
            if (msg.message == WM_QUIT) goto out;
            TranslateMessage(&msg); DispatchMessage(&msg);
        }
        if (!g_paused && !S->done_all) {
            double t = now_s();
            if (S->a.fast) { for (int i = 0; i < 8; i++) sim_tic(S); }
            else if (t >= next) { sim_tic(S); next += 1.0 / 35.0; if (next < t - 0.2) next = t; }
        }
        present(h);
        sleep_ms(S->a.fast ? 1 : 5);
    }
out:
    summary(S);
    return 0;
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
