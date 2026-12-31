/* test_m8_runtime.c - Automated tests for the M8 learner, renderer,
 * Doom environment, and command line. */
#include "genesis_doom.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0, g_fail = 0;

#define CHECK(cond, name) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL: %s (%s:%d)\n", name, __FILE__, __LINE__); } \
} while (0)

static int run_cmd(const char *cmd)
{
    int rc = system(cmd);
#ifdef _WIN32
    return rc;
#else
    if (rc == -1) return -1;
    return (rc >> 8) & 0xff;
#endif
}

static void test_learner(const char *tmp)
{
    char dir[512], ckpt[600], loaded[600];
    gd_learner_t *L;
    gd_status_t st;
    int32_t tok[GD_TOKENS];
    char before[65], after[65];
    snprintf(dir, sizeof dir, "%s/carl_m8_learner", tmp);
    snprintf(ckpt, sizeof ckpt, "%s/saved.gnck", tmp);
    snprintf(loaded, sizeof loaded, "%s/loaded.gnck", tmp);
    L = gd_learner_create(dir, 2, 20261219u);
    CHECK(L != NULL, "M8 gd_learner_create");
    if (!L) return;
    memset(&st, 0, sizeof st);
    for (int ep = 0; ep < 2; ep++) {
        for (int step = 0; step < 12; step++) {
            for (int k = 0; k < GD_TOKENS; k++) tok[k] = (step * 3 + k + ep) & 127;
            int act = gd_learner_act(L, tok, &st, 1);
            CHECK(act >= 0 && act < GD_NACTIONS, "M8 learner action in range");
            gd_learner_record_full(L, tok, act, 0u, st.confidence, (step % 3 == 0) ? 1.0f : -0.1f, 0, step == 11);
        }
        gd_learner_dream(L, &st, 1.0f, 0.5f);
    }
    gd_learner_status(L, &st);
    memcpy(before, st.weights_digest, 65);
    CHECK(strlen(before) == 64, "M8 learner digest length");
    CHECK(gd_learner_save_weights(L, ckpt) == 0, "M8 gd_learner_save_weights");
    CHECK(gd_learner_verify_journal(L) == 0, "M8 learner journal verified");
    gd_learner_free(L);

    L = gd_learner_create(dir, 1, 1u);
    CHECK(L != NULL, "M8 learner create for load");
    if (!L) return;
    CHECK(gd_learner_load_weights(L, ckpt) == 0, "M8 gd_learner_load_weights");
    gd_learner_status(L, &st);
    memcpy(after, st.weights_digest, 65);
    CHECK(strcmp(before, after) == 0, "M8 loaded weights match saved digest");
    CHECK(gd_learner_save_weights(L, loaded) == 0, "M8 save loaded weights");
    gd_learner_free(L);
}

static void test_render(void)
{
    uint8_t pix[320 * 200];
    uint32_t pal[256];
    int32_t tok[GD_TOKENS];
    memset(pal, 0, sizeof pal);
    pal[1] = 0x00FFFFFFu;
    memset(pix, 0, sizeof pix);
    gd_tokens_from_frame(pix, pal, tok);
    {
        int zero = 1;
        for (int i = 0; i < GD_TOKENS; i++) if (tok[i] != 0) zero = 0;
        CHECK(zero, "M8 black frame tokens are zero");
    }
    uint32_t *buf = (uint32_t *)calloc(640 * 240, sizeof(uint32_t));
    CHECK(buf != NULL, "M8 canvas alloc");
    if (buf) {
        gd_canvas_t c;
        gd_status_t st;
        int nz = 0;
        c.px = buf; c.w = 640; c.h = 240;
        memset(&st, 0, sizeof st);
        st.episode = 1; st.last_outcome = "-"; st.affect = "STEADY";
        gd_render_panel(&c, 320, 0, 320, 240, &st, 2, "DOOM.WAD", 35.0);
        for (int i = 0; i < 640 * 240; i++) if (buf[i] != 0) nz++;
        CHECK(nz > 100, "M8 gd_render_panel draws panel pixels");
        free(buf);
    }
}

static void test_doom(const char *wad)
{
    if (!wad || !wad[0]) {
        CHECK(0, "M8 Doom test needs a WAD path");
        return;
    }
    CHECK(gd_doom_open(wad, 1) == 0, "M8 gd_doom_open");
    CHECK(gd_doom_reset(7u) == 0, "M8 gd_doom_reset");
    {
        uint64_t a = gd_doom_state_digest();
        for (int t = 0; t < 10; t++) gd_doom_tic(gd_action_pad(GD_FORWARD));
        CHECK(gd_doom_reset(7u) == 0, "M8 gd_doom_reset again");
        CHECK(gd_doom_state_digest() == a, "M8 reset restores the initial state digest");
    }
    CHECK(gd_doom_pixels() != NULL && gd_doom_palette() != NULL, "M8 Doom frame buffers available");
    gd_doom_close();
}

static void test_cli(const char *exe)
{
    char cmd[1200];
    if (!exe || !exe[0]) return;
    snprintf(cmd, sizeof cmd, "\"%s\" --not-a-flag > m8_cli_out.txt 2>&1", exe);
    CHECK(run_cmd(cmd) == 2, "M8 unknown flag exits 2");
    snprintf(cmd, sizeof cmd, "\"%s\" --skill > m8_cli_out.txt 2>&1", exe);
    CHECK(run_cmd(cmd) == 2, "M8 missing --skill value exits 2");
}

int main(int argc, char **argv)
{
    const char *tmp = (argc > 1 && argv[1][0]) ? argv[1] : getenv("TEMP");
    const char *wad = (argc > 2 && argv[2][0]) ? argv[2] : NULL;
    const char *exe = (argc > 3 && argv[3][0]) ? argv[3] : NULL;
    if (!tmp || !tmp[0]) tmp = ".";
    test_learner(tmp);
    test_render();
    test_doom(wad);
    test_cli(exe);
    printf("test_m8_runtime: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
