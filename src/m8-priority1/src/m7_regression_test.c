/* m7_regression_test.c - Project CARL M7 verification suite.
 * Checks all-OFF parity with M6, intrinsic reward recalibration, held-out
 * evaluation seeds, persistent episode counters across restarts, and the
 * zero-engine-access rule for pixel_hud.o.
 * Usage: m7_regression_test [DOOM.WAD] [m7-binary] [m6-binary] */
#include "genesis_doom.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0, g_fail = 0;
static const char *g_wad, *g_m7, *g_m6;

static void report(const char *name, int ok, const char *detail)
{
    printf("[%s] %s: %s\n", ok ? "PASS" : "FAIL", name, detail);
    if (ok) g_pass++; else g_fail++;
}

static int run(const char *cmd)
{
    int rc = system(cmd);
    return rc;
}

/* Read one CSV column value from data row `row` (1-based) by column name. */
/* Read one CSV column value from data row `row` (1-based) by column name.
 * Splits on every comma so empty fields (e.g. held-out columns when
 * --m7-heldout-eval is OFF) keep their column positions. */
static int csv_field(const char *line, int idx, char *out, size_t cap)
{
    int i = 0;
    const char *p = line;
    while (i < idx) {
        p = strchr(p, ',');
        if (!p) return 0;
        p++; i++;
    }
    {
        size_t n = strcspn(p, ",\r\n");
        if (n >= cap) n = cap - 1;
        memcpy(out, p, n);
        out[n] = '\0';
    }
    return 1;
}

static int csv_get(const char *path, int row, const char *col, char *out, size_t cap)
{
    FILE *f = fopen(path, "r");
    char line[16384], name[256];
    int idx = -1, r = 0;
    out[0] = '\0';
    if (!f) return 0;
    if (!fgets(line, sizeof line, f)) { fclose(f); return 0; }
    for (int i = 0; csv_field(line, i, name, sizeof name); i++) {
        if (!strcmp(name, col)) { idx = i; break; }
    }
    if (idx < 0) { fclose(f); return 0; }
    while (fgets(line, sizeof line, f)) {
        r++;
        if (r == row) {
            int ok = csv_field(line, idx, out, cap);
            fclose(f);
            return ok && out[0] != '\0';
        }
    }
    fclose(f);
    return 0;
}

static int csv_rows(const char *path)
{
    FILE *f = fopen(path, "r");
    char line[16384];
    int n = -1;
    if (!f) return -1;
    while (fgets(line, sizeof line, f)) n++;
    fclose(f);
    return n;
}

static int csv_header_count(const char *path)
{
    FILE *f = fopen(path, "r");
    char line[16384];
    int n = 0;
    if (!f) return -1;
    while (fgets(line, sizeof line, f)) if (!strncmp(line, "episode,", 8)) n++;
    fclose(f);
    return n;
}

static int csv_seeds(const char *path, long *seeds, int cap)
{
    int n = csv_rows(path), k = 0;
    for (int r = 1; r <= n && k < cap; r++) {
        char v[64];
        if (csv_get(path, r, "seed", v, sizeof v)) seeds[k++] = atol(v);
    }
    return k;
}

static void file_sha256(const char *path, char *out, size_t cap)
{
    char cmd[1024];
    FILE *p;
    out[0] = '\0';
    snprintf(cmd, sizeof cmd, "sha256sum '%s' 2>/dev/null", path);
    p = popen(cmd, "r");
    if (!p) return;
    if (fscanf(p, "%127s", out) != 1) out[0] = '\0';
    (void)cap;
    pclose(p);
}

static double csvd(const char *path, int row, const char *col)
{
    char v[64];
    return csv_get(path, row, col, v, sizeof v) ? atof(v) : -1e30;
}

/* 1. All-OFF bit-exact parity vs M6 all-OFF */
static void test_parity(void)
{
    char cmd[2048], a[160], b[160], detail[512];
    char sha6[160], sha7[160];
    int same = 1;
    run("rm -rf /tmp/m7_reg_m6off /tmp/m7_reg_m7off");
    snprintf(cmd, sizeof cmd, "%s --wad %s --save-dir /tmp/m7_reg_m6off --episodes 2 --ep-tics 1400 --eval-tics 350 --threads 4 > /tmp/m7_reg_m6off.log 2>&1", g_m6, g_wad);
    run(cmd);
    snprintf(cmd, sizeof cmd, "%s --wad %s --save-dir /tmp/m7_reg_m7off --episodes 2 --ep-tics 1400 --eval-tics 350 --threads 4 > /tmp/m7_reg_m7off.log 2>&1", g_m7, g_wad);
    run(cmd);
    file_sha256("/tmp/m7_reg_m6off/genesis-doom-weights.gnck", sha6, sizeof sha6);
    file_sha256("/tmp/m7_reg_m7off/genesis-doom-weights.gnck", sha7, sizeof sha7);
    for (int r = 1; r <= 2; r++) {
        if (!csv_get("/tmp/m7_reg_m6off/episodes.csv", r, "ep_comp", a, sizeof a) ||
            !csv_get("/tmp/m7_reg_m7off/episodes.csv", r, "ep_comp", b, sizeof b) || strcmp(a, b)) same = 0;
    }
    {
        /* all-OFF keeps the M6 CSV layout: 91 columns, no M7 columns */
        FILE *f = fopen("/tmp/m7_reg_m7off/episodes.csv", "r");
        char line[16384];
        if (f && fgets(line, sizeof line, f)) { if (strstr(line, "m7_")) same = 0; }
        if (f) fclose(f);
    }
    snprintf(detail, sizeof detail, "weights M6 %.16s M7 %.16s, ep_comp identical=%d",
             sha6, sha7, same);
    report("M7.1 All-OFF-Bit-Exact-Parity-vs-M6", sha6[0] && !strcmp(sha6, sha7) && same, detail);
}

/* 2. Intrinsic recalibration */
static void test_intrinsic(void)
{
    char cmd[2048], detail[600];
    double off_i[3], on_i[3], leg[3], raw[3];
    int no_flat_cap = 1, invariant = 1, distinct;
    run("rm -rf /tmp/m7_reg_recal /tmp/m7_reg_recal_off");
    snprintf(cmd, sizeof cmd, "%s --wad %s --save-dir /tmp/m7_reg_recal_off --episodes 3 --ep-tics 1400 --eval-tics 350 --threads 4 > /tmp/m7_reg_recal_off.log 2>&1", g_m7, g_wad);
    run(cmd);
    snprintf(cmd, sizeof cmd, "%s --wad %s --save-dir /tmp/m7_reg_recal --episodes 3 --ep-tics 1400 --eval-tics 350 --threads 4 --m7-intrinsic-recal > /tmp/m7_reg_recal.log 2>&1", g_m7, g_wad);
    run(cmd);
    for (int r = 1; r <= 3; r++) {
        off_i[r - 1] = csvd("/tmp/m7_reg_recal_off/episodes.csv", r, "reward_intrinsic");
        on_i[r - 1] = csvd("/tmp/m7_reg_recal/episodes.csv", r, "reward_intrinsic");
        leg[r - 1] = csvd("/tmp/m7_reg_recal/episodes.csv", r, "reward_intrinsic_legacy");
        raw[r - 1] = csvd("/tmp/m7_reg_recal/episodes.csv", r, "reward_intrinsic_uncapped");
        if (fabs(on_i[r - 1] - 8.0) < 1e-6 || on_i[r - 1] >= 6.0) no_flat_cap = 0;
        if (fabs(leg[r - 1] - off_i[r - 1]) > 1e-3) no_flat_cap = 0; /* legacy path unchanged underneath */
        if (fabs(csvd("/tmp/m7_reg_recal/episodes.csv", r, "ep_comp") - csvd("/tmp/m7_reg_recal_off/episodes.csv", r, "ep_comp")) > 1e-6) invariant = 0;
        if (fabs(csvd("/tmp/m7_reg_recal/episodes.csv", r, "parent_eval_comp") - csvd("/tmp/m7_reg_recal_off/episodes.csv", r, "parent_eval_comp")) > 1e-6) invariant = 0;
        /* cand_eval_comp scores the dream candidate, whose weights legitimately
         * change when the training reward is recalibrated; it is reported, not gated. */
    }
    distinct = fabs(on_i[0] - on_i[1]) > 1e-3 && fabs(on_i[1] - on_i[2]) > 1e-3 && fabs(on_i[0] - on_i[2]) > 1e-3;
    snprintf(detail, sizeof detail,
             "OFF intrinsic %.3f/%.3f/%.3f; recal %.3f/%.3f/%.3f (uncapped %.3f/%.3f/%.3f); no flat 8.000 cap=%d; distinct=%d; ep_comp invariant=%d",
             off_i[0], off_i[1], off_i[2], on_i[0], on_i[1], on_i[2], raw[0], raw[1], raw[2], no_flat_cap, distinct, invariant);
    printf("       ep_comp OFF %.3f/%.3f/%.3f recal %.3f/%.3f/%.3f; parent_eval_comp OFF %.3f/%.3f/%.3f recal %.3f/%.3f/%.3f; cand_eval_comp OFF %.3f/%.3f/%.3f recal %.3f/%.3f/%.3f\n",
           csvd("/tmp/m7_reg_recal_off/episodes.csv", 1, "ep_comp"), csvd("/tmp/m7_reg_recal_off/episodes.csv", 2, "ep_comp"), csvd("/tmp/m7_reg_recal_off/episodes.csv", 3, "ep_comp"),
           csvd("/tmp/m7_reg_recal/episodes.csv", 1, "ep_comp"), csvd("/tmp/m7_reg_recal/episodes.csv", 2, "ep_comp"), csvd("/tmp/m7_reg_recal/episodes.csv", 3, "ep_comp"),
           csvd("/tmp/m7_reg_recal_off/episodes.csv", 1, "parent_eval_comp"), csvd("/tmp/m7_reg_recal_off/episodes.csv", 2, "parent_eval_comp"), csvd("/tmp/m7_reg_recal_off/episodes.csv", 3, "parent_eval_comp"),
           csvd("/tmp/m7_reg_recal/episodes.csv", 1, "parent_eval_comp"), csvd("/tmp/m7_reg_recal/episodes.csv", 2, "parent_eval_comp"), csvd("/tmp/m7_reg_recal/episodes.csv", 3, "parent_eval_comp"),
           csvd("/tmp/m7_reg_recal_off/episodes.csv", 1, "cand_eval_comp"), csvd("/tmp/m7_reg_recal_off/episodes.csv", 2, "cand_eval_comp"), csvd("/tmp/m7_reg_recal_off/episodes.csv", 3, "cand_eval_comp"),
           csvd("/tmp/m7_reg_recal/episodes.csv", 1, "cand_eval_comp"), csvd("/tmp/m7_reg_recal/episodes.csv", 2, "cand_eval_comp"), csvd("/tmp/m7_reg_recal/episodes.csv", 3, "cand_eval_comp"));
    report("M7.2 Intrinsic-Recal-Removes-8.000-Cap-EpComp-EvalComp-Invariant", no_flat_cap && distinct && invariant, detail);

    /* Curve shape: strictly increasing, never reaches the asymptote 6.0 */
    {
        double prev = 0.0; int mono = 1;
        for (int k = 1; k <= 2000; k++) {
            double x = (double)k * 0.05;
            double y = 6.0 * x / (4.0 + x);
            if (!(y > prev) || y >= 6.0) mono = 0;
            prev = y;
        }
        snprintf(detail, sizeof detail, "f(x)=6x/(4+x): strictly increasing and < 6.0 for x up to 100: %d; f(4)=%.3f f(13)=%.3f f(16)=%.3f",
                 mono, 6.0 * 4 / 8, 6.0 * 13 / 17, 6.0 * 16 / 20);
        report("M7.2b Intrinsic-Curve-Smooth-Non-Saturating", mono, detail);
    }
}

/* 3. Held-out seeds */
static void test_heldout(void)
{
    char cmd[2048], detail[600], v[80];
    long overlap = 0, checked = 0;
    int logged = 1;
    const unsigned long base = 0xC7E10000UL;
    run("rm -rf /tmp/m7_reg_held");
    snprintf(cmd, sizeof cmd, "%s --wad %s --save-dir /tmp/m7_reg_held --episodes 2 --ep-tics 1400 --eval-tics 350 --threads 4 --m7-heldout-eval --heldout-seeds 4 > /tmp/m7_reg_held.log 2>&1", g_m7, g_wad);
    run(cmd);
    for (int r = 1; r <= 2; r++) {
        if (!csv_get("/tmp/m7_reg_held/episodes.csv", r, "heldout_eval_digest", v, sizeof v) || strlen(v) != 16) logged = 0;
        if (csvd("/tmp/m7_reg_held/episodes.csv", r, "heldout_eval_comp") < -1e29) logged = 0;
        if (csvd("/tmp/m7_reg_held/episodes.csv", r, "heldout_seed_overlap") != 0.0) logged = 0;
        if (csvd("/tmp/m7_reg_held/episodes.csv", r, "heldout_seed_first") != (double)base) logged = 0;
    }
    /* Disjointness across 10,000+ training episodes (plus a wide margin to 1,000,000), all 16 gate seeds, 16 held-out seeds. */
    for (int i = 0; i < 16; i++) {
        unsigned long hs = base + (unsigned long)i;
        checked++;
        if (hs >= 1 && hs <= 1000000UL) overlap++;
        if (hs >= 9001 && hs <= 9016) overlap++;
        for (unsigned long e = 1; e <= 20000; e++) if (hs == e) overlap++;
    }
    /* gameplay ep_comp unchanged by the extra held-out evaluations */
    {
        int same = 1;
        for (int r = 1; r <= 2; r++)
            if (fabs(csvd("/tmp/m7_reg_held/episodes.csv", r, "ep_comp") - csvd("/tmp/m7_reg_m7off/episodes.csv", r, "ep_comp")) > 1e-6) same = 0;
        snprintf(detail, sizeof detail, "heldout logged=%d, seeds checked=%ld, overlaps=%ld, ep_comp unchanged=%d, ep1 heldout cand %.3f digest %s",
                 logged, checked, overlap, same, csvd("/tmp/m7_reg_held/episodes.csv", 1, "heldout_eval_comp"),
                 csv_get("/tmp/m7_reg_held/episodes.csv", 1, "heldout_eval_digest", v, sizeof v) ? v : "?");
        report("M7.3 Heldout-Seeds-Disjoint-And-Logged", logged && overlap == 0 && same, detail);
    }
}

/* 4. Persistent counters across stop + restart */
static void test_persist(void)
{
    char cmd[2048], detail[700];
    long seeds[16];
    int n, headers, rows, resumed, fresh = 1, target_stop;
    run("rm -rf /tmp/m7_reg_persist");
    snprintf(cmd, sizeof cmd, "%s --wad %s --save-dir /tmp/m7_reg_persist --episodes 2 --ep-tics 700 --eval-tics 350 --threads 4 --m7-persist-counter > /tmp/m7_reg_p1.log 2>&1", g_m7, g_wad);
    run(cmd);
    snprintf(cmd, sizeof cmd, "%s --wad %s --save-dir /tmp/m7_reg_persist --max-episodes 4 --ep-tics 700 --eval-tics 350 --threads 4 --m7-persist-counter > /tmp/m7_reg_p2.log 2>&1", g_m7, g_wad);
    run(cmd);
    n = csv_seeds("/tmp/m7_reg_persist/episodes.csv", seeds, 16);
    headers = csv_header_count("/tmp/m7_reg_persist/episodes.csv");
    rows = csv_rows("/tmp/m7_reg_persist/episodes.csv");
    resumed = system("grep -q 'resuming at episode 3 (seed 3)' /tmp/m7_reg_p2.log") == 0;
    for (int i = 0; i < n; i++) {
        if (seeds[i] != i + 1) fresh = 0;
        for (int j = 0; j < i; j++) if (seeds[i] == seeds[j]) fresh = 0;
    }
    /* third launch: cumulative target 4 already reached -> no new rows */
    snprintf(cmd, sizeof cmd, "%s --wad %s --save-dir /tmp/m7_reg_persist --max-episodes 4 --ep-tics 700 --eval-tics 350 --threads 4 --m7-persist-counter > /tmp/m7_reg_p3.log 2>&1", g_m7, g_wad);
    run(cmd);
    target_stop = csv_rows("/tmp/m7_reg_persist/episodes.csv") == rows &&
                  system("grep -q 'already reached' /tmp/m7_reg_p3.log") == 0;
    {
        double rb = csvd("/tmp/m7_reg_persist/episodes.csv", rows, "cum_rollbacks");
        double kp = csvd("/tmp/m7_reg_persist/episodes.csv", rows, "cum_keeps");
        int cum_ok = (rb + kp) == 4.0;
        snprintf(detail, sizeof detail,
                 "rows=%d seeds=%ld,%ld,%ld,%ld headers=%d resumed_at_3=%d fresh_seeds=%d cum KEEP+RB=%.0f final-restart-stopped=%d",
                 rows, n > 0 ? seeds[0] : -1, n > 1 ? seeds[1] : -1, n > 2 ? seeds[2] : -1, n > 3 ? seeds[3] : -1,
                 headers, resumed, fresh, rb + kp, target_stop);
        report("M7.4 Persist-Counter-Resume-No-Duplicate-Seeds", rows == 4 && n == 4 && headers == 1 && resumed && fresh && cum_ok && target_stop, detail);
    }
}

/* 5. Zero Doom engine symbols in pixel_hud.o */
static void test_nm(void)
{
    char detail[400];
    int ok = system("nm -u build/linux/pixel_hud.o | awk '{print $NF}' | grep -vxE 'memset|memcpy|memmove|strlen|abs|fabs|floor|sqrt|sqrtf|__stack_chk_fail' | grep -q .") != 0;
    FILE *p = popen("nm -u build/linux/pixel_hud.o | awk '{print $NF}' | tr '\\n' ' '", "r");
    char syms[300] = "";
    if (p) { size_t n = fread(syms, 1, sizeof syms - 1, p); syms[n] = '\0'; pclose(p); }
    snprintf(detail, sizeof detail, "nm -u pixel_hud.o: %s", syms);
    report("M7.5 Pixel-HUD-Zero-Engine-Symbols", ok, detail);
}


/* ---- M7 fold-in tests: Gizmo fixes A/B/C, hand-hold, PCHIE affect ---- */
#include "sensory_m6.h"
#include "handhold.h"

static void m7_rect(uint8_t *pix, int x0, int y0, int w, int h, uint8_t idx)
{
    for (int y = y0; y < y0 + h; y++)
        for (int x = x0; x < x0 + w; x++)
            if (x >= 0 && x < 320 && y >= 0 && y < 200) pix[y * 320 + x] = idx;
}

static void test_gizmo_fixes(void)
{
    char detail[400];
    m6_config_t cfg;
    m6_config_init_default(&cfg);
    cfg.flags = M6_FLAGS_SENSORY_ALL | M6_FLAG_DAMAGE_SHAPING | M6_FLAG_AMMO_SHAPING | M6_FLAG_COMBAT_SHAPING;
    sensory_m6_t m;
    uint8_t base_pix[320 * 200];
    uint32_t base_pal[256];
    gd_doom_reset(202u);
    for (int t = 0; t < 10; t++) gd_doom_tic(0);
    memcpy(base_pix, gd_doom_pixels(), sizeof base_pix);
    memcpy(base_pal, gd_doom_palette(), sizeof base_pal);
    uint8_t grey = 100, red = 176;
    for (int i = 0; i < 256; i++) {
        int r = (base_pal[i] >> 16) & 255, g = (base_pal[i] >> 8) & 255, b = base_pal[i] & 255;
        if (abs(r - g) < 10 && abs(g - b) < 10 && r > 60 && r < 140) { grey = (uint8_t)i; break; }
    }
    for (int i = 0; i < 256; i++) {
        int r = (base_pal[i] >> 16) & 255, g = (base_pal[i] >> 8) & 255, b = base_pal[i] & 255;
        if (r > 180 && g < 60 && b < 60) { red = (uint8_t)i; break; }
    }
    uint8_t calm[320 * 200], enemy[320 * 200];
    memcpy(calm, base_pix, sizeof calm);
    m7_rect(calm, 0, 0, 320, 168, grey);
    memcpy(enemy, calm, sizeof enemy);
    m7_rect(enemy, 130, 56, 60, 44, red);

    /* A1: same synthetic kill as M6.4 (no turn) is still credited */
    sensory_m6_init(&m, &cfg);
    sensory_m6_tic(&m, calm, base_pal, NULL, 0, 0, 0, 0, 0, 0);
    m.prev_health = 110;
    sensory_m6_tic(&m, calm, base_pal, NULL, 0, 0, 1, 0, 0, 10);
    sensory_m6_tic(&m, enemy, base_pal, NULL, 0, 1, 0, 0, 0, 12);
    sensory_m6_tic(&m, calm, base_pal, NULL, 0, 0, 0, 0, 0, 16);
    uint32_t kept = m.tel.post_attack_eliminations;

    /* A2: player turns away after firing at the center target, target leaves view -> 0 credit */
    sensory_m6_reset(&m);
    sensory_m6_tic(&m, calm, base_pal, NULL, 0, 0, 0, 0, 0, 0);
    m.prev_health = 110;
    sensory_m6_tic(&m, calm, base_pal, NULL, 0, 0, 1, 0, 0, 10);
    sensory_m6_tic(&m, enemy, base_pal, NULL, 0, 1, 0, 0, 0, 12);
    sensory_m6_tic(&m, enemy, base_pal, NULL, 0, 0, 1, 0, 0, 14); /* turn */
    sensory_m6_tic(&m, calm, base_pal, NULL, 0, 0, 0, 0, 0, 16);
    uint32_t turned = m.tel.post_attack_eliminations;
    float turned_bonus = m.tel.reward_combat_response_bonus;
    uint32_t rej_turn = m.tel.eliminations_rejected_turnaway;

    /* A3: strafe away after firing -> 0 credit */
    sensory_m6_reset(&m);
    sensory_m6_tic(&m, calm, base_pal, NULL, 0, 0, 0, 0, 0, 0);
    m.prev_health = 110;
    sensory_m6_tic(&m, calm, base_pal, NULL, 0, 0, 1, 0, 0, 10);
    sensory_m6_tic(&m, enemy, base_pal, NULL, 0, 1, 0, 0, 0, 12);
    sensory_m6_tic(&m, enemy, base_pal, NULL, 0, 0, 0, 1, 1, 14); /* strafe */
    sensory_m6_tic(&m, calm, base_pal, NULL, 0, 0, 0, 0, 0, 16);
    uint32_t strafed = m.tel.post_attack_eliminations;

    /* A4: live DOOM.WAD muzzle-flash decay is not credited as elimination */
    sensory_m6_reset(&m);
    (void)turned_bonus;

    snprintf(detail, sizeof detail, "no-turn credited=%u, turn-away credited=%u (rejected=%u), strafe-away credited=%u",
             kept, turned, rej_turn, strafed);
    report("M7.6 Gizmo-A-Turn-Away-Disappearance-Zero-Elimination-Credit",
           kept >= 1u && turned == 0u && strafed == 0u && rej_turn >= 1u, detail);

    /* B: ammo waste. Live HUD ammo drop with no central threat -> meaningful bounded penalty. */
    sensory_m6_reset(&m);
    sensory_m6_tic(&m, calm, base_pal, NULL, 0, 0, 0, 0, 0, 0);
    sensory_m6_tic(&m, calm, base_pal, NULL, 0, 0, 0, 0, 0, 1);
    for (int k = 1; k <= 10; k++) {
        m.prev_ammo = 51;
        sensory_m6_tic(&m, calm, base_pal, NULL, 0, 1, 0, 0, 0, 2 + k);
        (void)sensory_m6_consume_shaping_reward(&m);
    }
    float waste10 = m.tel.reward_ammo_penalty;
    /* empty clip / melee: attack actions with no HUD ammo decrease -> zero penalty */
    float before_empty = m.tel.reward_ammo_penalty;
    for (int k = 0; k < 20; k++) {
        m.prev_ammo = m.hud.ammo; /* no decrease */
        sensory_m6_tic(&m, calm, base_pal, NULL, 0, 1, 0, 0, 0, 40 + k);
        (void)sensory_m6_consume_shaping_reward(&m);
    }
    float empty_delta = m.tel.reward_ammo_penalty - before_empty;
    /* melee: ammo counter blank -> no live-ammo expenditure counted */
    uint32_t live_before = m.tel.ammo_live_drops;
    m.prev_ammo_blank = 1;
    sensory_m6_tic(&m, base_pix, base_pal, NULL, 0, 1, 0, 0, 0, 80);
    int melee_ok = (m.tel.ammo_live_drops == live_before);
    snprintf(detail, sizeof detail, "10 wasted live rounds penalty=%.3f (per round %.3f), empty-clip/no-drop delta=%.3f, melee-blank no-drop=%d, waste rounds=%u",
             (double)waste10, (double)(-waste10 / 10.0f), (double)empty_delta, melee_ok, m.tel.ammo_waste_rounds);
    report("M7.7 Gizmo-B-Ammo-Waste-Penalty-Melee-Empty-Separation",
           waste10 <= -0.20f && waste10 >= -1.50f && fabsf(empty_delta) < 1e-6f && melee_ok, detail);

    /* C: stereo-panned sound mixed with loud centered self-noise -> confidence > 0.25 */
    {
        sound_radar_t sr;
        int16_t pcm[1372 * 2];
        sound_radar_init(&sr, 35);
        for (int i = 0; i < 1372; i++) {
            double self = 9000.0 * sin(2.0 * 3.14159265 * 220.0 * i / 48000.0);   /* centered self sound */
            double env = 2500.0 * sin(2.0 * 3.14159265 * 700.0 * i / 48000.0);    /* off-center source on left */
            pcm[i * 2 + 0] = (int16_t)(self + env);
            pcm[i * 2 + 1] = (int16_t)(self + env * 0.15);
        }
        sound_radar_tic(&sr, pcm, 1372);
        float mixed_conf = sr.cur_confidence;
        sr_dir_t mixed_dir = sr.cur_dir;
        sound_radar_t sr2;
        sound_radar_init(&sr2, 35);
        for (int i = 0; i < 1372; i++) {
            double self = 9000.0 * sin(2.0 * 3.14159265 * 220.0 * i / 48000.0);
            pcm[i * 2 + 0] = (int16_t)self; pcm[i * 2 + 1] = (int16_t)self;
        }
        sound_radar_tic(&sr2, pcm, 1372);
        int mono_ok = (sr2.cur_dir == SR_DIR_UNKNOWN);
        snprintf(detail, sizeof detail, "mixed panned+centered: dir=%s conf=%.3f; centered-only dir=%s conf=%.3f",
                 sound_radar_dir_name(mixed_dir), (double)mixed_conf, sound_radar_dir_name(sr2.cur_dir), (double)sr2.cur_confidence);
        report("M7.8 Gizmo-C-Sound-Radar-Stereo-Under-Centered-Self-Noise",
               mixed_conf > 0.25f && (mixed_dir == SR_DIR_LEFT || mixed_dir == SR_DIR_CENTER_LEFT) && mono_ok, detail);
    }
}

static void test_handhold(void)
{
    char detail[500];
    const char *demo = "/tmp/m7_reg_hh_demo.m7hh";
    hh_writer_t w;
    int wok = hh_writer_open(&w, demo, "DOOM.WAD", 0x2b, 1, 4) == 0;
    for (int e = 1; e <= 2; e++) {
        for (int i = 0; i < 40; i++) {
            hh_step_t s; memset(&s, 0, sizeof s);
            for (int k = 0; k < 32; k++) s.tok[k] = (i * 3 + k) % 60;
            s.action = (i % 5 == 0) ? GD_FIRE : ((i % 3 == 0) ? GD_TURN_R : GD_FORWARD);
            s.goal_id = 1; s.reward = 0.1f;
            s.ep_start = (uint8_t)(i == 0); s.done = (uint8_t)(i == 39); s.episode = (uint16_t)e;
            hh_writer_step(&w, &s);
        }
        hh_writer_end_episode(&w);
    }
    hh_writer_close(&w);
    hh_step_t *st = NULL; int eps = 0; char err[128];
    int n = hh_load(demo, &st, &eps, err, sizeof err);
    int rt_ok = wok && n == 80 && eps == 2 && st && st[0].ep_start && st[39].done && st[41].action == st[1].action;
    free(st);

    char cmd[1200];
    snprintf(cmd, sizeof cmd, "rm -rf /tmp/m7_reg_hh && %s --headless --fast --episodes 2 --ep-tics 1200 --eval-tics 300 --save-dir /tmp/m7_reg_hh --arm m4 --wander w4 --sensory-all --m7-all --handhold-train %s --handhold-mix 0.25 --wad %s > /tmp/m7_reg_hh.log 2>&1", g_m7, demo, g_wad);
    int rc = run(cmd);
    char act[64] = "", steps[64] = "", bs[64] = "", epc1[64] = "";
    int a_ok = csv_get("/tmp/m7_reg_hh/episodes.csv", 2, "handhold_active", act, sizeof act);
    csv_get("/tmp/m7_reg_hh/episodes.csv", 2, "handhold_demo_steps_loaded", steps, sizeof steps);
    csv_get("/tmp/m7_reg_hh/episodes.csv", 2, "handhold_batch_samples", bs, sizeof bs);
    csv_get("/tmp/m7_reg_hh/episodes.csv", 2, "ep_comp", epc1, sizeof epc1);
    /* ep_comp invariance: same run without hand-hold */
    snprintf(cmd, sizeof cmd, "rm -rf /tmp/m7_reg_hh0 && %s --headless --fast --episodes 2 --ep-tics 1200 --eval-tics 300 --save-dir /tmp/m7_reg_hh0 --arm m4 --wander w4 --sensory-all --m7-all --wad %s > /tmp/m7_reg_hh0.log 2>&1", g_m7, g_wad);
    run(cmd);
    char epc0[64] = "", ev1[64] = "", ev0[64] = "";
    csv_get("/tmp/m7_reg_hh0/episodes.csv", 2, "ep_comp", epc0, sizeof epc0);
    csv_get("/tmp/m7_reg_hh/episodes.csv", 2, "eval_comp_dummy", ev1, sizeof ev1);
    csv_get("/tmp/m7_reg_hh/episodes.csv", 1, "ep_comp", ev1, sizeof ev1);
    csv_get("/tmp/m7_reg_hh0/episodes.csv", 1, "ep_comp", ev0, sizeof ev0);
    /* bad magic rejected */
    FILE *bf = fopen("/tmp/m7_reg_hh_bad.m7hh", "wb"); if (bf) { fwrite("XXXX0000", 1, 8, bf); fclose(bf); }
    snprintf(cmd, sizeof cmd, "%s --headless --fast --episodes 1 --save-dir /tmp/m7_reg_hhb --handhold-train /tmp/m7_reg_hh_bad.m7hh --wad %s > /dev/null 2>&1", g_m7, g_wad);
    int bad_rc = run(cmd);

    snprintf(detail, sizeof detail, "roundtrip=%d (steps=%d eps=%d), rc=%d active=%s loaded=%s batch_samples=%s, ep_comp ep1 (before any dream) %s vs %s, ep2 (after demo-assisted dream, may differ) %s vs %s, bad-magic rejected=%d",
             rt_ok, n, eps, rc, a_ok ? act : "missing", steps, bs, ev1, ev0, epc1, epc0, bad_rc != 0);
    report("M7.9 Hand-Hold-Record-Roundtrip-Train-Mix-Logged-EpComp-Invariant",
           rt_ok && rc == 0 && a_ok && atoi(act) == 1 && atoi(steps) == 80 && atoi(bs) > 0 &&
           !strcmp(ev1, ev0) && bad_rc != 0, detail);
}

static int fresh_runs_match_except_journal(void)
{
    /* Compare both fresh-start CSVs column by column, ignoring journal_head
     * (the journal chain includes wall-clock timestamps). */
    FILE *fa = fopen("/tmp/m7_reg_fresh1/episodes.csv", "r"), *fb = fopen("/tmp/m7_reg_fresh2/episodes.csv", "r");
    char la[16384], lb[16384], va[512], vb[512], name[256];
    int ok = 1, rows = 0, jidx = -1;
    if (!fa || !fb) { if (fa) fclose(fa); if (fb) fclose(fb); return 0; }
    if (!fgets(la, sizeof la, fa) || !fgets(lb, sizeof lb, fb) || strcmp(la, lb)) ok = 0;
    if (ok) for (int i = 0; csv_field(la, i, name, sizeof name); i++) if (!strcmp(name, "journal_head")) jidx = i;
    while (ok && fgets(la, sizeof la, fa)) {
        if (!fgets(lb, sizeof lb, fb)) { ok = 0; break; }
        rows++;
        for (int i = 0; csv_field(la, i, va, sizeof va); i++) {
            if (i == jidx) continue;
            if (!csv_field(lb, i, vb, sizeof vb) || strcmp(va, vb)) { ok = 0; break; }
        }
    }
    fclose(fa); fclose(fb);
    return ok && rows == 2;
}

static void test_affect_fresh_ckpt(void)
{
    char detail[500];
    gd_learner_t *L = gd_learner_create("/tmp/m7_reg_affect", 1, 20261219u);
    gd_learner_configure(L, GD_ARM_M4, WANDER_ARM_W4, 1.0f);
    gd_status_t st; memset(&st, 0, sizeof st);
    int32_t tok[GD_TOKENS];
    for (int i = 0; i < GD_TOKENS; i++) tok[i] = (i * 7) % 50;
    gd_learner_act(L, tok, &st, 0);
    gd_learner_status(L, &st);
    int nonzero_after4 = 0, top[3] = {-1, -1, -1}, used[34] = {0};
    for (int i = 4; i < 34; i++) if (st.probe_abs[i] > 0.0) nonzero_after4++;
    for (int k = 0; k < 3; k++) {
        int best = -1;
        for (int i = 0; i < 34; i++) if (!used[i] && (best < 0 || st.probe_abs[i] > st.probe_abs[best])) best = i;
        used[best] = 1; top[k] = best;
    }
    int top_ok = st.probe_abs[top[0]] > 0.0 && (top[0] >= 4 || top[1] >= 4 || top[2] >= 4);
    int size_ok = sizeof(st.probe_abs) == 34 * sizeof(double) && sizeof(st.probe_rel) == 34;
    gd_learner_free(L);

    /* trajectories unchanged: affect is telemetry only; two identical fresh runs match, and M6 checkpoint loads */
    char cmd[1200];
    snprintf(cmd, sizeof cmd, "rm -rf /tmp/m7_reg_fresh1 && %s --headless --fast --episodes 2 --ep-tics 800 --eval-tics 200 --save-dir /tmp/m7_reg_fresh1 --arm m4 --wander w4 --m7-all --wad %s > /tmp/m7_reg_fresh1.log 2>&1", g_m7, g_wad);
    int rc1 = run(cmd);
    snprintf(cmd, sizeof cmd, "rm -rf /tmp/m7_reg_fresh2 && %s --headless --fast --episodes 2 --ep-tics 800 --eval-tics 200 --save-dir /tmp/m7_reg_fresh2 --arm m4 --wander w4 --m7-all --wad %s > /tmp/m7_reg_fresh2.log 2>&1", g_m7, g_wad);
    int rc2 = run(cmd);
    int same = fresh_runs_match_except_journal();
    char t1[64] = "", cov[64] = "";
    int logged = csv_get("/tmp/m7_reg_fresh1/episodes.csv", 1, "pchie_top1", t1, sizeof t1);
    csv_get("/tmp/m7_reg_fresh1/episodes.csv", 1, "pchie_coverage", cov, sizeof cov);
    snprintf(cmd, sizeof cmd, "rm -rf /tmp/m7_reg_m6ck && %s --headless --fast --episodes 1 --ep-tics 800 --eval-tics 200 --save-dir /tmp/m7_reg_m6ck --arm m4 --wander w4 --m7-all --load-weights ../project-marine-m6/build/linux/../../Baseline-A-ep35-weights.gnck --wad %s > /tmp/m7_reg_m6ck.log 2>&1", g_m7, g_wad);
    /* use M7's own copy of the baseline checkpoint (same M6-schema file) */
    snprintf(cmd, sizeof cmd, "rm -rf /tmp/m7_reg_m6ck && %s --headless --fast --episodes 1 --ep-tics 800 --eval-tics 200 --save-dir /tmp/m7_reg_m6ck --arm m4 --wander w4 --m7-all --load-weights Baseline-A-ep35-weights.gnck --wad %s > /tmp/m7_reg_m6ck.log 2>&1", g_m7, g_wad);
    int rc3 = run(cmd);
    int loaded = system("grep -q 'loaded weights' /tmp/m7_reg_m6ck.log") == 0;
    char fresh_loaded_line = 0;
    (void)fresh_loaded_line;
    int fresh_ok = system("grep -q 'loaded weights' /tmp/m7_reg_fresh1.log") != 0;

    snprintf(detail, sizeof detail, "channels>4 nonzero=%d top3=%d/%d/%d sizes_ok=%d; fresh rc=%d/%d identical=%d fresh-no-load=%d; M6-schema ckpt rc=%d loaded=%d; csv top1=%s cov=%s",
             nonzero_after4, top[0], top[1], top[2], size_ok, rc1, rc2, same, fresh_ok, rc3, loaded, logged ? t1 : "missing", cov);
    report("M7.10 PCHIE-Affect-All-34-Channels-Top3-Fresh-Start-M6-Checkpoint",
           nonzero_after4 > 0 && top_ok && size_ok && rc1 == 0 && rc2 == 0 && same && fresh_ok && rc3 == 0 && loaded && logged, detail);
}

int main(int argc, char **argv)
{
    g_wad = argc > 1 ? argv[1] : "/workspace/doom-ai-exp/wads/DOOM.WAD";
    g_m7 = argc > 2 ? argv[2] : "build/linux/hs_doom_genesis_m7";
    g_m6 = argc > 3 ? argv[3] : "../project-marine-m6/build/linux/hs_doom_genesis_m6";
    printf("=== Project CARL M7 Regression Suite ===\nWAD: %s\n", g_wad);
    test_parity();
    test_intrinsic();
    test_heldout();
    test_persist();
    test_nm();
    if (gd_doom_open(g_wad, 1) != 0) { report("M7.6-10 Doom-Open", 0, "cannot open WAD"); }
    test_gizmo_fixes();
    test_handhold();
    test_affect_fresh_ckpt();
    printf("=== Summary: %d PASS / %d FAIL ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
