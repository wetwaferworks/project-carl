/* m6_regression_test.c - Project CARL M6 Sensory Expansion verification suite. */
#include "genesis_doom.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0, g_fail = 0;

static void report(const char *name, int ok, const char *detail)
{
    printf("[%s] %s: %s\n", ok ? "PASS" : "FAIL", name, detail);
    if (ok) g_pass++;
    else g_fail++;
}

/* 1. M5 Core Reset Parity & Distinct Reproducible Seeds */
static void test_m5_reset_and_seeds(void)
{
    gd_doom_reset(9001u);
    uint64_t d1 = gd_doom_state_digest();
    for (int t = 0; t < 200; t++) {
        gd_doom_tic(gd_action_pad(t % 2 ? GD_FORWARD : GD_TURN_L));
    }
    gd_doom_reset(9001u);
    uint64_t d2 = gd_doom_state_digest();
    gd_doom_reset(9002u);
    uint64_t d3 = gd_doom_state_digest();

    int ok = (d1 == d2) && (d1 != d3);
    char buf[200];
    snprintf(buf, sizeof buf, "d9001=0x%016llx repeat=0x%016llx d9002=0x%016llx",
             (unsigned long long)d1, (unsigned long long)d2, (unsigned long long)d3);
    report("M6.1 M5-Reset-Parity-And-Distinct-Seeds", ok, buf);
}

/* 2. Pixel-HUD Accuracy on Live Doom Gameplay + Occluded Frame Honesty */
static void test_pixel_hud_accuracy(void)
{
    gd_doom_reset(101u);
    int total = 0, hp_ok = 0, ar_ok = 0, am_ok = 0, unk_frames = 0;
    for (int t = 0; t < 400; t++) {
        int act = GD_WAIT;
        if (t < 60) act = (t % 12 < 4) ? GD_FIRE : GD_WAIT;
        else if (t < 200) act = (t % 20 < 14) ? GD_FORWARD : GD_TURN_R;
        else if (t < 320) act = (t % 16 < 6) ? GD_FIRE : GD_FORWARD;
        else act = GD_STRAFE_L;

        gd_doom_tic(gd_action_pad(act));
        gd_doom_state_t gt;
        gd_doom_state(&gt);
        pixel_hud_t hud;
        pixel_hud_read(gd_doom_pixels(), gd_doom_palette(), &hud);

        if (gt.gamestate == 0 && !gt.menuactive) {
            total++;
            if (!hud.hud_visible || hud.health < 0 || hud.armor < 0 || hud.ammo < 0) {
                unk_frames++;
            } else {
                if (hud.health == gt.health) hp_ok++;
                if (hud.armor  == gt.armor)  ar_ok++;
                if (hud.ammo   == gt.ammo)   am_ok++;
            }
        }
    }

    uint8_t blank[320 * 200];
    uint32_t pal[256];
    memset(blank, 0, sizeof blank);
    memset(pal, 0, sizeof pal);
    pixel_hud_t occl;
    pixel_hud_read(blank, pal, &occl);
    int occl_ok = (occl.hud_visible == 0 && occl.health == -1 && occl.armor == -1 && occl.ammo == -1);

    double hp_acc = total ? 100.0 * hp_ok / total : 0.0;
    double ar_acc = total ? 100.0 * ar_ok / total : 0.0;
    double am_acc = total ? 100.0 * am_ok / total : 0.0;
    int ok = (total >= 350 && hp_acc >= 99.0 && ar_acc >= 99.0 && am_acc >= 99.0 && occl_ok);
    char buf[240];
    snprintf(buf, sizeof buf, "frames=%d hp=%.2f%% ar=%.2f%% am=%.2f%% unk=%d occluded_honest=%d",
             total, hp_acc, ar_acc, am_acc, unk_frames, occl_ok);
    report("M6.2 Pixel-HUD-Accuracy-And-Occluded-Honesty", ok, buf);
}

/* 3. Visual Sound Radar: Live PCM, L/R Pan, Mono->UNKNOWN, Tick Decay, Overlay */
static void test_sound_radar(void)
{
    sound_radar_t sr;
    sound_radar_init(&sr, 35);
    int16_t pcm_l[1372 * 2], pcm_r[1372 * 2], pcm_m[1372 * 2], pcm_z[1372 * 2];
    memset(pcm_z, 0, sizeof pcm_z);
    for (int i = 0; i < 1372; i++) {
        int16_t s = (int16_t)(10000.0 * sin(2.0 * 3.14159265 * 440.0 * i / 48000.0));
        pcm_l[i * 2 + 0] = s; pcm_l[i * 2 + 1] = (int16_t)(s / 8);
        pcm_r[i * 2 + 0] = (int16_t)(s / 8); pcm_r[i * 2 + 1] = s;
        pcm_m[i * 2 + 0] = s; pcm_m[i * 2 + 1] = s;
    }

    sound_radar_tic(&sr, pcm_l, 1372);
    int left_ok = (sr.cur_dir == SR_DIR_LEFT && sr.sector_left > 0.3f && sr.cur_confidence > 0.4f);

    for (int t = 0; t < 35; t++) sound_radar_tic(&sr, pcm_z, 1372);
    int decay_ok = (sr.audio_events_expired >= 1u && sr.sector_left == 0.0f && sr.cur_dir == SR_DIR_NONE);

    sound_radar_tic(&sr, pcm_r, 1372);
    int right_ok = (sr.cur_dir == SR_DIR_RIGHT && sr.sector_right > 0.3f);
    for (int t = 0; t < 35; t++) sound_radar_tic(&sr, pcm_z, 1372);

    sound_radar_tic(&sr, pcm_m, 1372);
    int mono_unk_ok = (sr.cur_dir == SR_DIR_UNKNOWN && sr.sector_unknown > 0.3f);

    uint32_t fb[320 * 200];
    memset(fb, 0, sizeof fb);
    sound_radar_render_overlay(&sr, fb, 320, 200);
    int overlay_nonzero = 0;
    for (int y = 2; y < 14; y++)
        for (int x = 112; x < 208; x++)
            if (fb[y * 320 + x] != 0u) overlay_nonzero++;

    uint64_t dig[2] = {0, 0};
    uint32_t ev[2] = {0, 0};
    for (int run = 0; run < 2; run++) {
        sound_radar_t live_sr;
        sound_radar_init(&live_sr, 35);
        gd_doom_reset(777u);
        for (int t = 0; t < 60; t++) {
            gd_doom_tic(gd_action_pad(t < 8 ? GD_FIRE : GD_WAIT));
            uint32_t nf = 0;
            const int16_t *pcm = gd_doom_audio(&nf);
            sound_radar_tic(&live_sr, pcm, nf);
        }
        dig[run] = live_sr.audio_observation_digest;
        ev[run]  = live_sr.audio_events_detected;
    }
    int live_ok = (ev[0] >= 1u && ev[0] == ev[1] && dig[0] == dig[1]);

    int ok = left_ok && right_ok && mono_unk_ok && decay_ok && (overlay_nonzero > 500) && live_ok;
    char buf[260];
    snprintf(buf, sizeof buf, "L=%d R=%d mono_unk=%d decay=%d overlay_px=%d live_ev=%u dig_match=%d (0x%016llx)",
             left_ok, right_ok, mono_unk_ok, decay_ok, overlay_nonzero,
             (unsigned)ev[0], (dig[0] == dig[1]), (unsigned long long)dig[0]);
    report("M6.3 Sound-Radar-PCM-Uncertainty-Decay-Overlay", ok, buf);
}

static void synth_draw_rect(uint8_t *pix, int x0, int y0, int w, int h, uint8_t idx)
{
    for (int y = y0; y < y0 + h; y++)
        for (int x = x0; x < x0 + w; x++)
            if (x >= 0 && x < 320 && y >= 0 && y < 200) pix[y * 320 + x] = idx;
}

/* 4. Damage, Ammo, Weapon Switch, Caps, and Pixel-Only Enemy Detection */
static void test_damage_ammo_enemy_and_caps(void)
{
    m6_config_t cfg;
    m6_config_init_default(&cfg);
    cfg.flags = M6_FLAGS_SENSORY_ALL | M6_FLAG_DAMAGE_SHAPING |
                M6_FLAG_AMMO_SHAPING | M6_FLAG_COMBAT_SHAPING;

    sensory_m6_t m;
    sensory_m6_init(&m, &cfg);

    gd_doom_reset(202u);
    int start_ammo = -1;
    for (int t = 0; t < 50; t++) {
        int fire = (t >= 4 && t < 24);
        gd_doom_tic(gd_action_pad(fire ? GD_FIRE : GD_WAIT));
        uint32_t nf = 0;
        const int16_t *pcm = gd_doom_audio(&nf);
        sensory_m6_tic(&m, gd_doom_pixels(), gd_doom_palette(), pcm, nf, fire, 0, 0, 0, t);
        if (t == 0) start_ammo = m.hud.ammo;
    }
    int live_ammo_ok = (start_ammo == 50 && m.tel.ammo_expended >= 1u &&
                        m.tel.ammo_remaining == 50 - (int)m.tel.ammo_expended &&
                        m.tel.damage_events == 0u);

    sensory_m6_reset(&m);
    gd_doom_reset(203u);
    uint32_t nf0 = 0;
    const int16_t *pcm0 = gd_doom_audio(&nf0);
    sensory_m6_tic(&m, gd_doom_pixels(), gd_doom_palette(), pcm0, nf0, 0, 0, 0, 0, 0);
    int reset_clean = (m.tel.damage_events == 0u && m.tel.ammo_expended == 0u && m.tel.ammo_acquired == 0u);

    uint8_t base_pix[320 * 200];
    uint32_t base_pal[256];
    memcpy(base_pix, gd_doom_pixels(), sizeof base_pix);
    memcpy(base_pal, gd_doom_palette(), sizeof base_pal);

    sensory_m6_reset(&m);
    sensory_m6_tic(&m, base_pix, base_pal, NULL, 0, 0, 0, 0, 0, 0);
    float max_step_pen = 0.0f;
    for (int k = 1; k <= 20; k++) {
        m.prev_health = 200;
        sensory_m6_tic(&m, base_pix, base_pal, NULL, 0, 0, 1, 0, 0, k * 5);
        float step_r = sensory_m6_consume_shaping_reward(&m);
        if (step_r < max_step_pen) max_step_pen = step_r;
    }
    int dmg_cap_ok = (fabsf(max_step_pen - (-cfg.damage_penalty_step_cap)) < 1e-4f) &&
                     (fabsf(m.tel.reward_damage_penalty - (-cfg.damage_penalty_ep_cap)) < 1e-4f) &&
                     (m.tel.damage_events == 20u && m.tel.health_lost_total == 2000u);

    uint32_t ev_before = m.tel.damage_events;
    m.prev_health = 50;
    sensory_m6_tic(&m, base_pix, base_pal, NULL, 0, 0, 0, 0, 0, 200);
    int pickup_ok = (m.tel.damage_events == ev_before);

    uint32_t ae_before = m.tel.ammo_expended, aa_before = m.tel.ammo_acquired;
    m.prev_ammo_blank = 1;
    sensory_m6_tic(&m, base_pix, base_pal, NULL, 0, 0, 0, 0, 0, 205);
    int wswitch_ok = (m.tel.ammo_expended == ae_before && m.tel.ammo_acquired == aa_before);

    sensory_m6_reset(&m);
    uint8_t calm_pix[320 * 200];
    memcpy(calm_pix, base_pix, sizeof calm_pix);
    uint8_t grey_idx = 100;
    for (int i = 0; i < 256; i++) {
        int r = (base_pal[i] >> 16) & 255, g = (base_pal[i] >> 8) & 255, b = base_pal[i] & 255;
        if (abs(r - g) < 10 && abs(g - b) < 10 && r > 60 && r < 140) { grey_idx = (uint8_t)i; break; }
    }
    synth_draw_rect(calm_pix, 0, 0, 320, 168, grey_idx);
    sensory_m6_tic(&m, calm_pix, base_pal, NULL, 0, 0, 0, 0, 0, 0);
    sensory_m6_tic(&m, calm_pix, base_pal, NULL, 0, 0, 0, 0, 0, 1);
    for (int k = 1; k <= 100; k++) {
        m.prev_ammo = 51;
        sensory_m6_tic(&m, calm_pix, base_pal, NULL, 0, 1, 0, 0, 0, 2 + k);
        (void)sensory_m6_consume_shaping_reward(&m);
    }
    int ammo_cap_ok = (m.tel.shots_without_visible_enemy == 100u) &&
                      (fabsf(m.tel.reward_ammo_penalty - (-cfg.ammo_penalty_ep_cap)) < 1e-4f);

    sensory_m6_reset(&m);
    uint8_t enemy_pix[320 * 200];
    memcpy(enemy_pix, calm_pix, sizeof enemy_pix);
    uint8_t red_idx = 176;
    for (int i = 0; i < 256; i++) {
        int r = (base_pal[i] >> 16) & 255, g = (base_pal[i] >> 8) & 255, b = base_pal[i] & 255;
        if (r > 180 && g < 60 && b < 60) { red_idx = (uint8_t)i; break; }
    }
    synth_draw_rect(enemy_pix, 130, 56, 60, 44, red_idx);
    sensory_m6_tic(&m, calm_pix, base_pal, NULL, 0, 0, 0, 0, 0, 0);
    for (int cyc = 0; cyc < 10; cyc++) {
        int base_t = 10 + cyc * 30;
        m.prev_health = 110;
        sensory_m6_tic(&m, calm_pix, base_pal, NULL, 0, 0, 1, 0, 0, base_t);
        sensory_m6_tic(&m, enemy_pix, base_pal, NULL, 0, 1, 0, 0, 0, base_t + 2);
        sensory_m6_tic(&m, calm_pix, base_pal, NULL, 0, 0, 0, 0, 0, base_t + 6);
        (void)sensory_m6_consume_shaping_reward(&m);
    }
    int combat_ok = (m.tel.post_attack_scans == 10u) &&
                    (m.tel.post_attack_acquisitions == 10u) &&
                    (m.tel.post_attack_eliminations == 10u) &&
                    (fabsf(m.tel.reward_combat_response_bonus - cfg.combat_bonus_ep_cap) < 1e-4f);

    int ok = live_ammo_ok && reset_clean && dmg_cap_ok && pickup_ok && wswitch_ok && ammo_cap_ok && combat_ok;
    char buf[280];
    snprintf(buf, sizeof buf, "live_am=%d rst=%d dmg_cap=%.2f(step=%.2f) pkp=%d wsw=%d am_cap=%.2f combat=(S%u/A%u/E%u,bon=%.2f)",
             live_ammo_ok, reset_clean, m.tel.reward_damage_penalty, max_step_pen,
             pickup_ok, wswitch_ok, -cfg.ammo_penalty_ep_cap,
             (unsigned)m.tel.post_attack_scans, (unsigned)m.tel.post_attack_acquisitions,
             (unsigned)m.tel.post_attack_eliminations, m.tel.reward_combat_response_bonus);
    report("M6.4 Damage-Ammo-Enemy-Immunity-And-Bounded-Caps", ok, buf);
}

/* 5. Checkpoint Schema Compatibility & Journal Recovery */
static void test_checkpoint_and_journal(void)
{
    m6_config_t cfg_on, cfg_off;
    m6_config_init_default(&cfg_on);
    m6_config_init_default(&cfg_off);
    cfg_on.flags = M6_FLAGS_SENSORY_ALL;
    cfg_on.obs_schema_version = M6_OBS_SCHEMA_VERSION;

    const char *tr = getenv("TEMP"); if (!tr || !tr[0]) tr = getenv("TMPDIR"); if (!tr || !tr[0]) tr = "."; char dir[512], dir2[512]; snprintf(dir, sizeof dir, "%s/m6_reg_ckpt_test", tr); snprintf(dir2, sizeof dir2, "%s/m6_reg_ckpt_test2", tr);
    gd_learner_t *L1 = gd_learner_create(dir, 1, 20261219u);
    gd_learner_configure(L1, GD_ARM_M4, WANDER_ARM_W4, 1.0f);
    gd_learner_set_m6_config(L1, &cfg_on);

    m6_ckpt_meta_t meta;
    int warm_rc = gd_learner_load_weights_checked(L1, "Baseline-A-ep35-weights.gnck", 0, &meta);
    int warm_ok = (warm_rc == 0 && meta.obs_schema_version == 5u && meta.feature_flags == 0u);

    gd_learner_set_learn(L1, 0);
    gd_status_t st; memset(&st, 0, sizeof st);
    gd_learner_dream(L1, &st, 1.0f, 10.0f);
    (void)gd_learner_save_weights(L1, NULL);
    int jrn_ok = (gd_learner_verify_journal(L1) == 0);
    gd_learner_free(L1);

    char ckpt_path[256];
    snprintf(ckpt_path, sizeof ckpt_path, "%s/genesis-doom-weights.gnck", dir);
    gd_learner_t *L2 = gd_learner_create(dir2, 1, 20261219u);
    gd_learner_set_m6_config(L2, &cfg_on);
    int match_rc = gd_learner_load_weights_checked(L2, ckpt_path, 1, &meta);
    int match_ok = (match_rc == 0 && meta.obs_schema_version == M6_OBS_SCHEMA_VERSION &&
                    meta.feature_flags == cfg_on.flags &&
                    meta.sensory_cfg_hash == m6_hash_sensory_config(&cfg_on));

    gd_learner_set_m6_config(L2, &cfg_off);
    int mism_rc = gd_learner_load_weights_checked(L2, ckpt_path, 1, &meta);
    int mism_ok = (mism_rc == -2);
    gd_learner_free(L2);

    int ok = warm_ok && jrn_ok && match_ok && mism_ok;
    char buf[220];
    snprintf(buf, sizeof buf, "warm_m5=%d(rc=%d) journal=%d strict_match=%d(rc=%d) strict_reject=%d(rc=%d)",
             warm_ok, warm_rc, jrn_ok, match_ok, match_rc, mism_ok, mism_rc);
    report("M6.5 Checkpoint-Schema-Compat-And-Journal-Verify", ok, buf);
}


/* 6. E.L.F.I.E. degraded-candidate rejection: a candidate whose dream-eval competency
 * regresses by more than eps_comp must be rolled back and the parent weights kept. */
static const void *g_parent_handle = NULL;
static float degraded_eval(void *ctx, gd_learner_t *L, const void *model_handle,
                           uint64_t *out_digests, int max_digests, int *out_n_digests)
{
    (void)ctx; (void)L;
    int n = max_digests < 4 ? max_digests : 4;
    for (int i = 0; i < n; i++) out_digests[i] = 0x1234u + (uint64_t)i; /* matched seeds */
    if (out_n_digests) *out_n_digests = n;
    if (g_parent_handle == NULL) g_parent_handle = model_handle;
    /* Parent scores 10.0; any other model (the candidate) is the deliberately degraded one. */
    return (model_handle == g_parent_handle) ? 10.0f : 10.0f - 0.75f;
}

static void record_episode(gd_learner_t *L, int ep)
{
    int32_t tok[GD_TOKENS];
    for (int sidx = 0; sidx < 24; sidx++) {
        for (int k = 0; k < GD_TOKENS; k++) tok[k] = (sidx * 7 + k * 3 + ep) % 128;
        gd_learner_record_full(L, tok, sidx % GD_NACTIONS, GOAL_EXPLORE, 0.8f, 0.5f + 0.1f * ep, 0, sidx == 23);
    }
}

static void test_degraded_candidate_rejection(void)
{
    const char *tr = getenv("TEMP"); if (!tr || !tr[0]) tr = getenv("TMPDIR"); if (!tr || !tr[0]) tr = "."; char dir[512]; snprintf(dir, sizeof dir, "%s/m6_reg_degraded_test", tr);
    gd_learner_t *L = gd_learner_create(dir, 1, 20261219u);
    gd_learner_configure(L, GD_ARM_M4, WANDER_ARM_W4, 1.0f);
    gd_learner_set_eps_comp(L, 0.05f);
    gd_learner_set_eval(L, degraded_eval, NULL);
    gd_learner_load_weights(L, "Baseline-A-ep35-weights.gnck");
    gd_status_t st; memset(&st, 0, sizeof st);
    gd_learner_status(L, &st);
    char before[80];
    snprintf(before, sizeof before, "%s", st.weights_digest);
    int rb_ok = 1;
    for (int ep = 0; ep < 3; ep++) {
        record_episode(L, ep);
        gd_learner_dream(L, &st, 5.0f, 1.0f);
        if (strcmp(st.last_outcome, "ROLLBACK") != 0) rb_ok = 0;
        if (strcmp(st.weights_digest, before) != 0) rb_ok = 0;
    }
    int counts_ok = (st.rollbacks == 3 && st.keeps == 0);
    int delta_ok = (st.eval_delta < -0.05f - 1e-6f) || (st.cand_eval_comp < st.parent_eval_comp - 0.05f);
    int reason_ok = !strcmp(gd_learner_dream_reason(L), "COMP REGRESSED");
    int j_ok = (gd_learner_verify_journal(L) == 0);
    gd_learner_free(L);
    int ok = rb_ok && counts_ok && delta_ok && reason_ok && j_ok;
    char buf[260];
    snprintf(buf, sizeof buf, "rollback=%d weights_kept=%d RB=%d K=%d parent_eval=%.2f cand_eval=%.2f delta=%+.2f reason=%s journal=%d",
             rb_ok, rb_ok, st.rollbacks, st.keeps, st.parent_eval_comp, st.cand_eval_comp, st.eval_delta,
             reason_ok ? "COMP REGRESSED" : "other", j_ok);
    report("M6.6 ELFIE-Degraded-Candidate-Rejected-And-Rolled-Back", ok, buf);
}

/* 7. Pixel-HUD pickup detection used by --pickup-shaping, from pixel-HUD deltas only. */
static void test_pickup_shaping_pixel_deltas(void)
{
    gd_doom_reset(303u);
    int readable = 0, total = 0, hp_prev = -1, increases = 0, false_from_unknown = 0;
    int prev_valid = 0;
    for (int t = 0; t < 1200; t++) {
        int act = (t % 40 < 28) ? GD_FORWARD : ((t % 40 < 34) ? GD_TURN_R : GD_USE);
        if (t % 90 < 6) act = GD_FIRE;
        gd_doom_tic(gd_action_pad(act));
        pixel_hud_t h;
        pixel_hud_read(gd_doom_pixels(), gd_doom_palette(), &h);
        total++;
        int valid = h.hud_visible && h.health >= 0;
        if (valid) readable++;
        if (valid && prev_valid && hp_prev >= 0 && h.health > hp_prev) increases++;
        if (valid && !prev_valid && hp_prev >= 0 && h.health > hp_prev) false_from_unknown++;
        if (valid) { hp_prev = h.health; prev_valid = 1; }
        else prev_valid = 0;
    }
    /* UNKNOWN frames must never be treated as pickups: blank frame reads UNKNOWN. */
    uint8_t blank[320 * 200]; uint32_t pal[256];
    memset(blank, 0, sizeof blank); memset(pal, 0, sizeof pal);
    pixel_hud_t u; pixel_hud_read(blank, pal, &u);
    int unk_ok = (!u.hud_visible && u.health == -1 && u.armor == -1 && u.ammo == -1);
    int ok = readable > total / 2 && unk_ok && false_from_unknown == 0;
    char buf[220];
    snprintf(buf, sizeof buf, "tics=%d readable=%d pixel_health_increases=%d deltas_across_unknown=%d unknown_frame_honest=%d",
             total, readable, increases, false_from_unknown, unk_ok);
    report("M6.7 Pickup-Shaping-Pixel-HUD-Deltas-And-Unknown-Honesty", ok, buf);
}

static const char *test_default_wad(void)
{
    static const char *const cands[] = { "DOOM.WAD", "freedoom1.wad" };
    for (size_t i = 0; i < sizeof cands / sizeof cands[0]; i++) {
        FILE *f = fopen(cands[i], "rb");
        if (f) { fclose(f); return cands[i]; }
    }
    return "freedoom1.wad";
}

int main(int argc, char **argv)
{
    printf("=== Project CARL M6 Regression Suite ===\n");
    const char *wad = argc > 1 ? argv[1] : test_default_wad();
    printf("WAD: %s\n", wad);
    if (gd_doom_open(wad, 1) != 0) {
        fprintf(stderr, "Failed to open %s\n", wad);
        return 1;
    }
    test_m5_reset_and_seeds();
    test_pixel_hud_accuracy();
    test_sound_radar();
    test_damage_ammo_enemy_and_caps();
    test_checkpoint_and_journal();
    test_degraded_candidate_rejection();
    test_pickup_shaping_pixel_deltas();
    gd_doom_close();

    printf("=== Summary: %d PASS / %d FAIL ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
