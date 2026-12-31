/* test_m8_modules.c - Automated unit tests for M8 modules:
 * wander, goal_layer, handhold, sound_radar, pixel_hud, sensory_m6. */
#include "wander.h"
#include "goal_layer.h"
#include "handhold.h"
#include "sound_radar.h"
#include "pixel_hud.h"
#include "sensory_m6.h"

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

static void test_wander(void)
{
    wander_ctx_t w;
    wander_init(&w, WANDER_ARM_W4, 0.25f);
    int32_t obs[WANDER_OBS_LEN];
    for (int i = 0; i < WANDER_OBS_LEN; i++) obs[i] = (i * 4) & 127;
    float fdiff = -1.0f;
    float r1 = wander_step(&w, obs, 0, 0, 1, 0, 0.0, 0.0, 1, 0.0f, 0, &fdiff);
    CHECK(isfinite(r1) && isfinite(fdiff), "wander_step returns finite reward and frame_diff");
    CHECK(wander_mode_name(w.st.mode) != NULL, "wander_mode_name non-null");
    CHECK(wander_arm_name(WANDER_ARM_W4) != NULL, "wander_arm_name non-null");
    wander_reset(&w);
    CHECK(w.st.observations_seen == 0, "wander_reset clears observations_seen");
}

static void test_goal_layer(void)
{
    goal_state_t g;
    goal_init(&g);
    goal_obs_t obs;
    memset(&obs, 0, sizeof obs);
    obs.health = 100; obs.prev_health = 100;
    obs.ammo = 50; obs.prev_ammo = 50;
    obs.action_is_move = 1; obs.novelty = 0.8f; obs.frame_diff = 0.2f;
    int comp = goal_update(&g, &obs);
    CHECK(comp == 0 || comp == 1, "goal_update valid return");
    float sup = goal_wander_suppression(&g);
    CHECK(isfinite(sup) && sup >= 0.0f && sup <= 1.0f, "goal_wander_suppression in [0,1]");
    goal_reset(&g);
    CHECK(g.elapsed_steps == 0, "goal_reset clears elapsed_steps");
}

static void test_handhold(const char *tmp)
{
    char path[512], err[256];
    snprintf(path, sizeof path, "%s/test_m8_hh.m7hh", tmp);
    hh_writer_t w;
    CHECK(hh_writer_open(&w, path, "DOOM.WAD", 0u, 1u, 4u) == 0, "hh_writer_open");
    hh_step_t s;
    memset(&s, 0, sizeof s);
    for (int i = 0; i < HH_TOKENS; i++) s.tok[i] = i;
    s.action = 0; s.goal_id = 1; s.reward = 0.5f; s.ep_start = 1; s.done = 1; s.episode = 1;
    CHECK(hh_writer_step(&w, &s) == 0, "hh_writer_step");
    hh_writer_end_episode(&w);
    CHECK(hh_writer_close(&w) == 0, "hh_writer_close");

    hh_step_t *loaded = NULL;
    int eps = 0;
    int n = hh_load(path, &loaded, &eps, err, sizeof err);
    CHECK(n == 1 && eps == 1 && loaded != NULL, "hh_load round-trip");
    if (loaded) {
        CHECK(loaded[0].action == 0 && loaded[0].tok[5] == 5, "hh_load payload match");
        free(loaded);
    }
    remove(path);
}

static void test_sound_radar(void)
{
    sound_radar_t sr;
    sound_radar_init(&sr, 12);
    int16_t pcm[2 * 1372];
    memset(pcm, 0, sizeof pcm);
    /* Loud right-channel impulse */
    for (int i = 0; i < 1372; i++) {
        pcm[2 * i] = 0;
        pcm[2 * i + 1] = (int16_t)((i % 8 < 4) ? 16000 : -16000);
    }
    sound_radar_tic(&sr, pcm, 1372);
    CHECK(sr.audio_events_detected >= 1, "sound_radar detects loud stereo onset");
    CHECK(sound_radar_dir_name(sr.cur_dir) != NULL, "sound_radar_dir_name non-null");
    sound_radar_reset(&sr);
    CHECK(sr.audio_events_detected == 0, "sound_radar_reset clears events");
}

static void test_pixel_hud_and_sensory(void)
{
    uint8_t pix[320 * 200];
    uint32_t pal[256];
    uint32_t rgb[320 * 200];
    int16_t pcm[2 * 1372];
    memset(pix, 0, sizeof pix);
    memset(pal, 0, sizeof pal);
    memset(pcm, 0, sizeof pcm);

    pixel_hud_t hud;
    pixel_hud_read(pix, pal, &hud);
    CHECK(hud.hud_visible == 0, "pixel_hud_read blank frame -> hud_visible=0");
    int keys[3] = {0, 0, 0};
    CHECK(pixel_hud_read_keys(pix, pal, keys) == 0, "pixel_hud_read_keys blank frame -> 0");

    m6_config_t cfg;
    memset(&cfg, 0, sizeof cfg);
    sensory_m6_t sm;
    sensory_m6_init(&sm, &cfg);
    sensory_m6_tic(&sm, pix, pal, pcm, 1372, 0, 0, 1, 0, 1);
    float rew = sensory_m6_consume_shaping_reward(&sm);
    CHECK(rew == 0.0f, "sensory_m6 shaping reward is 0 when flags OFF");
    sensory_m6_render_obs_frame(&sm, pix, pal, rgb);
    int32_t tok32[32], tok27[27];
    sensory_m6_tokens_from_rgb32(rgb, tok32);
    sensory_m6_tokens_from_rgb27(rgb, tok27);
    CHECK(tok32[0] == 0 && tok27[0] == 0, "sensory_m6 token downsampling deterministic");
    CHECK(sensory_m6_enemy_vis_name(ENEMY_VIS_NONE) != NULL, "sensory_m6_enemy_vis_name non-null");
}

int main(int argc, char **argv)
{
    const char *tmp = (argc > 1 && argv[1][0]) ? argv[1] : getenv("TEMP");
    if (!tmp || !tmp[0]) tmp = ".";
    test_wander();
    test_goal_layer();
    test_handhold(tmp);
    test_sound_radar();
    test_pixel_hud_and_sensory();
    printf("test_m8_modules: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
