/* test_learner_and_render.c - Automated tests for render.c, learner.c,
 * and doom_env.c (overwrite safety, emotion copy, disjoint splits,
 * thread-count determinism, and Priority 1.5 evaluator isolation). */
#include "genesis_doom.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, name) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL: %s (%s:%d)\n", name, __FILE__, __LINE__); } \
} while (0)

static void test_render_and_tokens(void)
{
    uint8_t pix[320 * 200];
    uint32_t pal[256];
    int32_t tok[GD_TOKENS];
    memset(pal, 0, sizeof pal);
    pal[0] = 0x00000000u;
    pal[1] = 0x00FFFFFFu;
    memset(pix, 0, sizeof pix);
    gd_tokens_from_frame(pix, pal, tok);
    int all_zero = 1;
    for (int i = 0; i < GD_TOKENS; i++) if (tok[i] != 0) all_zero = 0;
    CHECK(all_zero, "gd_tokens_from_frame black frame -> all 0");

    memset(pix, 1, sizeof pix);
    gd_tokens_from_frame(pix, pal, tok);
    int all_high = 1;
    for (int i = 0; i < GD_TOKENS; i++) if (tok[i] < 120 || tok[i] > 127) all_high = 0;
    CHECK(all_high, "gd_tokens_from_frame white frame -> 120..127");

    uint32_t *buf = (uint32_t *)calloc(640 * 240, sizeof(uint32_t));
    CHECK(buf != NULL, "canvas alloc");
    if (buf) {
        gd_canvas_t c = { buf, 640, 240 };
        gd_status_t st;
        memset(&st, 0, sizeof st);
        st.episode = 1; st.skill_cli = 1; st.last_outcome = "KEEP"; st.affect = "STEADY";
        st.probe_determined = 1; st.probe_coverage = 0.9;
        for (int i = 0; i < 34; i++) { st.probe_abs[i] = 0.01 * (double)i; st.probe_rel[i] = (uint8_t)(i * 3); }
        gd_render_panel(&c, 320, 0, 320, 240, &st, 4, "DOOM.WAD", 35.0);
        int nz = 0;
        for (int i = 0; i < 640 * 240; i++) if (buf[i] != 0) nz++;
        CHECK(nz > 1000, "gd_render_panel draws visible panel pixels");
        free(buf);
    }
}

static void run_synthetic_learner(const char *dir, int threads, char digest_out[65])
{
    gd_learner_t *L = gd_learner_create_ex(dir, threads, 20261219u, GD_DIR_OVERWRITE);
    CHECK(L != NULL, "gd_learner_create_ex OVERWRITE");
    if (!L) { digest_out[0] = '\0'; return; }

    gd_status_t st;
    memset(&st, 0, sizeof st);
    int32_t tok[GD_TOKENS];
    for (int ep = 0; ep < 3; ep++) {
        for (int step = 0; step < 24; step++) {
            for (int k = 0; k < GD_TOKENS; k++) tok[k] = (step * 7 + k * 3 + ep * 11) & 127;
            int act = gd_learner_act(L, tok, &st, 1);
            CHECK(act >= 0 && act < GD_NACTIONS, "gd_learner_act valid action");
            gd_learner_record(L, tok, act, (step % 3 == 0) ? 1.0f : -0.1f);
        }
        gd_learner_dream(L, &st, (float)(ep + 1));
    }
    CHECK(gd_learner_save_checkpoint(L) == 0, "gd_learner_save_checkpoint");
    gd_learner_status(L, &st);
    memcpy(digest_out, st.weights_digest, 65);
    CHECK(st.dreams >= 1, "synthetic learner ran >= 1 dream");
    CHECK(gd_learner_verify_journal(L) == 0, "synthetic learner journal verified");
    /* P2-3: check all 34 probe_abs values are finite & non-negative */
    int ok_abs = 1;
    for (int i = 0; i < 34; i++)
        if (!isfinite(st.probe_abs[i]) || st.probe_abs[i] < 0.0) ok_abs = 0;
    CHECK(ok_abs, "P2-3 all 34 probe_abs finite and non-negative");
    gd_learner_free(L);
}

static void test_learner_safety_and_determinism(const char *tmp)
{
    char d1[512], d4[512];
    snprintf(d1, sizeof d1, "%s/carl_ut_t1", tmp);
    snprintf(d4, sizeof d4, "%s/carl_ut_t4", tmp);

    char dig1[65], dig4[65];
    run_synthetic_learner(d1, 1, dig1);
    run_synthetic_learner(d4, 4, dig4);
    CHECK(strlen(dig1) == 64 && strcmp(dig1, dig4) == 0,
          "P2-4/P2-8 1-thread vs 4-thread synthetic learner bit-identical weights");

    /* P1-4: GD_DIR_STRICT must refuse existing run directory */
    gd_learner_t *Lstrict = gd_learner_create_ex(d1, 1, 20261219u, GD_DIR_STRICT);
    CHECK(Lstrict == NULL, "P1-4 GD_DIR_STRICT refuses existing run dir");
    if (Lstrict) gd_learner_free(Lstrict);

    /* P1-4: GD_DIR_RESUME must load saved weights with exact digest match */
    gd_learner_t *Lres = gd_learner_create_ex(d1, 1, 20261219u, GD_DIR_RESUME);
    CHECK(Lres != NULL, "P1-4 GD_DIR_RESUME loads existing checkpoint");
    if (Lres) {
        gd_status_t st;
        memset(&st, 0, sizeof st);
        gd_learner_status(Lres, &st);
        CHECK(strcmp(st.weights_digest, dig1) == 0, "P1-4 resumed weights digest matches saved");
        gd_learner_free(Lres);
    }

    /* P1-4: GD_DIR_RESUME on empty dir must fail */
    char dempty[512];
    snprintf(dempty, sizeof dempty, "%s/carl_ut_missing_dir_xyz", tmp);
    gd_learner_t *Lmiss = gd_learner_create_ex(dempty, 1, 20261219u, GD_DIR_RESUME);
    CHECK(Lmiss == NULL, "P1-4 GD_DIR_RESUME refuses missing checkpoint");
    if (Lmiss) gd_learner_free(Lmiss);
}

extern int gd_doom_player_xy(int *x, int *y);

static void test_doom_env(const char *wad)
{
    for (int a = 0; a < GD_NACTIONS; a++) {
        CHECK(gd_action_name(a) != NULL && strlen(gd_action_name(a)) > 0, "gd_action_name non-empty");
    }
    if (!wad || !wad[0]) return;

    uint8_t view_a1[320 * 168], view_a1_post[320 * 168];
    uint8_t view_a2[320 * 168], view_a2_post[320 * 168];
    gd_doom_state_t s1, s1_post, s2, s2_post;
    int x1 = 0, y1 = 0, x1p = 0, y1p = 0, x2 = 0, y2 = 0, x2p = 0, y2p = 0;

    CHECK(gd_doom_open(wad, 1) == 0, "P1-1 gd_doom_open loads WAD in binary mode");
    CHECK(gd_doom_reset(7u) == 0, "gd_doom_reset seed 7 (first)");
    memcpy(view_a1, gd_doom_pixels(), sizeof view_a1);
    gd_doom_state(&s1);
    gd_doom_player_xy(&x1, &y1);
    for (int t = 0; t < 20; t++) {
        CHECK(gd_doom_tic(gd_action_pad(GD_FORWARD) | gd_action_pad(GD_FIRE)) == 0, "gd_doom_tic ok");
    }
    memcpy(view_a1_post, gd_doom_pixels(), sizeof view_a1_post);
    gd_doom_state(&s1_post);
    gd_doom_player_xy(&x1p, &y1p);

    /* Reset to another seed, stir input/audio state, then reset back to seed 7 */
    CHECK(gd_doom_reset(99u) == 0, "gd_doom_reset seed 99");
    for (int t = 0; t < 15; t++) gd_doom_tic(gd_action_pad(GD_TURN_L) | gd_action_pad(GD_FIRE));

    CHECK(gd_doom_reset(7u) == 0, "gd_doom_reset seed 7 (second)");
    memcpy(view_a2, gd_doom_pixels(), sizeof view_a2);
    gd_doom_state(&s2);
    gd_doom_player_xy(&x2, &y2);
    for (int t = 0; t < 20; t++) {
        CHECK(gd_doom_tic(gd_action_pad(GD_FORWARD) | gd_action_pad(GD_FIRE)) == 0, "gd_doom_tic ok (2nd)");
    }
    memcpy(view_a2_post, gd_doom_pixels(), sizeof view_a2_post);
    gd_doom_state(&s2_post);
    gd_doom_player_xy(&x2p, &y2p);

    CHECK(memcmp(view_a1, view_a2, sizeof view_a1) == 0 && x1 == x2 && y1 == y2 && s1.leveltime == s2.leveltime,
          "P1-3 evaluator isolation: reset 3D viewport and player pose identical after noisy episode");
    CHECK(memcmp(view_a1_post, view_a2_post, sizeof view_a1_post) == 0 && x1p == x2p && y1p == y2p && s1_post.ammo == s2_post.ammo,
          "P1-3 evaluator isolation: post-20-tic 3D viewport, pose, and ammo identical");
    gd_doom_close();
}

int main(int argc, char **argv)
{
    const char *wad = (argc > 1 && argv[1][0]) ? argv[1] : NULL;
    const char *tmp = (argc > 2 && argv[2][0]) ? argv[2] : getenv("TEMP");
    if (!tmp || !tmp[0]) tmp = ".";
    test_render_and_tokens();
    test_learner_safety_and_determinism(tmp);
    test_doom_env(wad);
    printf("test_learner_and_render: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
