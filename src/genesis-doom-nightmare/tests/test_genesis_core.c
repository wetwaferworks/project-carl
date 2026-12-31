/* test_genesis_core.c - Automated unit tests for Mjolnir, Genesis, UDEC16,
 * Journal, Tasks, E-metric, and PCHIE emotion probe modules. */
#include "genesis/gen_genesis.h"
#include "genesis/gen_audit.h"
#include "mjolnir/mj_common.h"
#include "mjolnir/mj_par.h"
#include "genesis/gen_journal.h"
#include "genesis/gen_tasks.h"
#include "genesis/gen_udec16.h"
#include "genesis/gen_u16train.h"
#include "gen_internal.h"
#include "mjolnir/mj_hash.h"
#include "pchie_c/pet_emotion_probe.h"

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

static void test_mj_hash(void)
{
    char hex[65];
    mj_sha256_hex("", 0, hex);
    CHECK(strcmp(hex, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") == 0,
          "mj_sha256 empty NIST vector");
    mj_sha256_hex("abc", 3, hex);
    CHECK(strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0,
          "mj_sha256 abc NIST vector");
}

static void test_gen_model_and_checkpoints(const char *tmp)
{
    gen_model *m = gen_model_create();
    gen_model *m2 = gen_model_create();
    CHECK(m != NULL && m2 != NULL, "gen_model_create");
    if (!m || !m2) { gen_model_free(m); gen_model_free(m2); return; }

    gen_rng rng;
    gen_rng_seed(&rng, 20261219u);
    gen_model_init(m, &rng);
    char d1[65], d2[65];
    gen_model_digest(m, -1, d1);
    CHECK(strcmp(d1, "938b2bdd195a8a1329f49ffd3248eafb5a868781f0f983b901c2f8bd8020aa01") == 0,
          "gen_model_init canonical digest");

    char p1[512], p2[512], pbad[512];
    snprintf(p1, sizeof p1, "%s/test_m1.gnck", tmp);
    snprintf(p2, sizeof p2, "%s/test_m2.gnck2", tmp);
    snprintf(pbad, sizeof pbad, "%s/test_bad.gnck", tmp);

    /* GNCK1 save, atomic replace over existing file, and load round-trip */
    const char extra_in[8] = "CARL001";
    char extra_out[16];
    size_t elen = 0;
    CHECK(gen_checkpoint_save(m, extra_in, sizeof extra_in, p1) == 0, "GNCK1 save initial");
    CHECK(gen_checkpoint_save(m, extra_in, sizeof extra_in, p1) == 0, "GNCK1 atomic overwrite");
    CHECK(gen_checkpoint_load(m2, extra_out, sizeof extra_out, &elen, p1) == 0, "GNCK1 load");
    gen_model_digest(m2, -1, d2);
    CHECK(strcmp(d1, d2) == 0 && elen == sizeof extra_in && memcmp(extra_in, extra_out, elen) == 0,
          "GNCK1 bit-exact round-trip + extra");

    /* GNCK2 save & load */
    CHECK(gen_checkpoint_save_udec16(m, extra_in, sizeof extra_in, p2) == 0, "GNCK2 save");
    CHECK(gen_checkpoint_load(m2, extra_out, sizeof extra_out, &elen, p2) == 0, "GNCK2 load");
    CHECK(elen == sizeof extra_in && memcmp(extra_in, extra_out, elen) == 0, "GNCK2 extra round-trip");

    /* P2-2: Reject saving a model with NaN */
    float saved0 = gen_model_params(m, GEN_FAM_THETA_L)[0];
    gen_model_params(m, GEN_FAM_THETA_L)[0] = 0.0f / 0.0f;
    CHECK(gen_checkpoint_save(m, NULL, 0, pbad) != 0, "GNCK1 save rejects NaN");
    CHECK(gen_checkpoint_save_udec16(m, NULL, 0, pbad) != 0, "GNCK2 save rejects NaN");
    gen_model_params(m, GEN_FAM_THETA_L)[0] = saved0;

    /* P2-2: Truncated checkpoint load fails AND leaves caller model m2 untouched */
    gen_model_digest(m2, -1, d2);
    {
        FILE *f = fopen(pbad, "wb");
        if (f) { fwrite("GNCK1\x01\x00\x00\x00", 1, 9, f); fclose(f); }
    }
    CHECK(gen_checkpoint_load(m2, NULL, 0, NULL, pbad) != 0, "truncated GNCK1 rejected");
    char d2_after[65];
    gen_model_digest(m2, -1, d2_after);
    CHECK(strcmp(d2, d2_after) == 0, "failed load leaves destination model intact");

    /* P2-2: Trailing garbage bytes rejected */
    {
        FILE *f = fopen(p1, "ab");
        if (f) { fputc('X', f); fclose(f); }
    }
    CHECK(gen_checkpoint_load(m2, extra_out, sizeof extra_out, &elen, p1) != 0,
          "GNCK1 with trailing garbage rejected");

    /* P2-2: Corrupted NaN weight in GNCK1 rejected without modifying m2 */
    CHECK(gen_checkpoint_save(m, NULL, 0, pbad) == 0, "save clean GNCK1 for corruption test");
    {
        FILE *f = fopen(pbad, "r+b");
        if (f) {
            uint32_t qnan = 0x7fc00000u;
            fseek(f, 5 + 4 + 8, SEEK_SET);
            fwrite(&qnan, 4, 1, f);
            fclose(f);
        }
    }
    CHECK(gen_checkpoint_load(m2, NULL, 0, NULL, pbad) != 0, "GNCK1 with NaN weight rejected");
    gen_model_digest(m2, -1, d2_after);
    CHECK(strcmp(d2, d2_after) == 0, "NaN load leaves destination model intact");

    /* P2-2: Corrupted negative scale in GNCK2 rejected */
    CHECK(gen_checkpoint_save_udec16(m, NULL, 0, pbad) == 0, "save clean GNCK2 for corruption test");
    {
        FILE *f = fopen(pbad, "r+b");
        if (f) {
            float neg = -1.0f;
            fseek(f, 5 + 4 + 8 + 8, SEEK_SET);
            fwrite(&neg, 4, 1, f);
            fclose(f);
        }
    }
    CHECK(gen_checkpoint_load(m2, NULL, 0, NULL, pbad) != 0, "GNCK2 with negative scale rejected");

    remove(p1); remove(p2); remove(pbad);
    gen_model_free(m);
    gen_model_free(m2);
}

static void test_udec16_and_u16train(const char *tmp)
{
    float src[32], dec[32];
    uint8_t codes[GEN_UDEC16_GROUP * 2];
    float scales[1];
    for (int i = 0; i < 32; i++) src[i] = (float)(i - 16) * 0.05f;
    gen_udec16_quant_row(src, 32, codes, scales);
    gen_udec16_decode_row(codes, scales, 32, dec);
    float max_err = 0.0f;
    for (int i = 0; i < 32; i++) {
        float e = fabsf(src[i] - dec[i]);
        if (e > max_err) max_err = e;
    }
    CHECK(max_err < 1e-4f, "gen_udec16 quant/decode accuracy");

    /* NaN guard in gen_udec16_quant_row */
    src[0] = 0.0f / 0.0f;
    gen_udec16_quant_row(src, 32, codes, scales);
    gen_udec16_decode_row(codes, scales, 32, dec);
    CHECK(isfinite(scales[0]) && isfinite(dec[0]), "gen_udec16 NaN guard produces finite output");

    /* P3-2: headroom initializer gives non-zero scales for zero groups and room to grow */
    gen_model *m = gen_model_create();
    gen_u16state *s = gen_u16state_create();
    gen_u16state *c = gen_u16state_create();
    CHECK(m && s && c, "u16train create");
    if (m && s && c) {
        gen_rng rng;
        gen_rng_seed(&rng, 20261219u);
        gen_model_init(m, &rng);
        gen_u16state_init_from_model_headroom(s, m, 2.0f, 1e-3f);
        int zsg = 0;
        for (int f = 0; f < GEN_FAM_COUNT; f++) {
            int ng = gen_u16state_groups(s, f);
            for (int g = 0; g < ng; g++)
                if (!(gen_u16state_scale(s, f, g) > 0.0f)) zsg++;
        }
        CHECK(zsg == 0, "gen_u16state_init_from_model_headroom eliminates zero-scale groups");

        char pu[512];
        snprintf(pu, sizeof pu, "%s/test_u16s.gnck2", tmp);
        CHECK(gen_u16state_save(s, NULL, 0, pu) == 0, "gen_u16state_save");
        CHECK(gen_checkpoint_load(m, NULL, 0, NULL, pu) == 0, "gen_u16state_save loads back via gen_checkpoint_load");
        remove(pu);
    }
    gen_model_free(m);
    gen_u16state_free(s);
    gen_u16state_free(c);
}

static void test_forward_backward_learn_tasks_journal(const char *tmp)
{
    gen_model *m = gen_model_create();
    gen_trace *tr = gen_trace_create();
    gen_bwd_ws *bwd = gen_bwd_ws_create();
    gen_learn_ws *lws = gen_learn_ws_create();
    CHECK(m && tr && bwd && lws, "forward/backward/learn workspace create");
    if (!m || !tr || !bwd || !lws) return;

    gen_rng rng;
    gen_rng_seed(&rng, 12345u);
    gen_model_init(m, &rng);
    gen_config cfg;
    gen_config_init(&cfg);

    /* Tasks generation */
    gen_dataset ds_tr, ds_va;
    CHECK(gen_dataset_generate(&ds_tr, GEN_TASK_T1, GEN_SPLIT_TRAIN, 6, 16, 42u) == 0, "gen_dataset_generate T1 train");
    CHECK(gen_dataset_generate(&ds_va, GEN_TASK_T1, GEN_SPLIT_VAL, 4, 16, 43u) == 0, "gen_dataset_generate T1 val");

    /* Forward consistency: gen_trace_forward == gen_forward_into */
    float l_tr = gen_trace_forward(m, &cfg, &ds_tr.ex[0], tr);
    gen_forward_result fr;
    gen_forward_into(m, &cfg, &ds_tr.ex[0], &fr, NULL, NULL, NULL, tr);
    CHECK(isfinite(l_tr) && fabsf(l_tr - fr.loss) < 1e-6f, "gen_trace_forward matches gen_forward_into loss");

    /* Backward + P2-4 gradient validation */
    float *grads[GEN_FAM_COUNT];
    for (int f = 0; f < GEN_FAM_COUNT; f++)
        grads[f] = (float *)calloc(gen_model_family_count(f), sizeof(float));
    float gloss = gen_batch_grad_into(m, &cfg, ds_tr.ex, ds_tr.n, grads, bwd);
    CHECK(isfinite(gloss), "gen_batch_grad_into finite loss");

    gen_policy pol;
    memset(&pol, 0, sizeof pol);
    pol.freeze_config = GEN_CFG_F2;
    for (int f = 0; f < GEN_FAM_COUNT; f++) pol.lr[f] = 0.01f;
    pol.eps_tol = 0.0f;
    pol.grad_norm_bound = 1e6f;
    pol.policy_id = "unit-test";
    pol.external = 1;
    CHECK(gen_policy_derive(&pol, &cfg) == 0, "gen_policy_derive");
    CHECK(gen_learn_validate_grad_into(m, &cfg, &pol, ds_tr.ex, ds_tr.n, grads, lws) == 1,
          "gen_learn_validate_grad_into passes valid gradient");

    /* P2-4 negative test: NaN gradient rejected */
    float g0 = grads[0][0];
    grads[0][0] = 0.0f / 0.0f;
    CHECK(gen_learn_validate_grad_into(m, &cfg, &pol, ds_tr.ex, ds_tr.n, grads, lws) == 0,
          "gen_learn_validate_grad_into rejects NaN gradient");
    grads[0][0] = g0;

    /* P2-4 negative test: tight grad_norm_bound rejected */
    pol.grad_norm_bound = 1e-9f;
    CHECK(gen_learn_validate_grad_into(m, &cfg, &pol, ds_tr.ex, ds_tr.n, grads, lws) == 0,
          "gen_learn_validate_grad_into rejects norm exceedance");
    pol.grad_norm_bound = 0.0f;

    /* Journal + gen_learn_into */
    char pj[512];
    snprintf(pj, sizeof pj, "%s/test_journal.txt", tmp);
    remove(pj);
    gen_journal *j = gen_journal_open(pj);
    CHECK(j != NULL, "gen_journal_open");
    if (j) {
        gen_learn_result lr;
        memset(&lr, 0, sizeof lr);
        gen_learn_into(m, &cfg, &pol, ds_tr.ex, ds_tr.n,
                       ds_va.ex, ds_va.n, j, "ut-txn-1", &lr, lws);
        CHECK(lr.grad_validated == 1, "gen_learn_into grad_validated");
        gen_journal_close(j);
        CHECK(gen_journal_verify_file(pj) == 0, "gen_journal_verify_file passes");

        /* Tamper detection */
        FILE *tf = fopen(pj, "ab");
        if (tf) { fputs("tampered line\n", tf); fclose(tf); }
        CHECK(gen_journal_verify_file(pj) != 0, "gen_journal_verify_file detects tamper");
        remove(pj);
    }

    for (int f = 0; f < GEN_FAM_COUNT; f++) free(grads[f]);
    gen_dataset_free(&ds_tr);
    gen_dataset_free(&ds_va);
    gen_learn_ws_free(lws);
    gen_bwd_ws_free(bwd);
    gen_trace_free(tr);
    gen_model_free(m);
}

static void test_pchie_emotion_probe(void)
{
    double lp[34];
    uint32_t ids[34];
    for (int i = 0; i < 34; i++) {
        lp[i] = log(i == 0 ? 0.5 : 0.5 / 33.0);
        ids[i] = (uint32_t)(i + 1);
    }
    pchie_pet_emotion_probe_result pr;
    memset(&pr, 0, sizeof pr);
    int ok = pchie_pet_emotion_probe(lp, ids, &pr);
    CHECK(ok != 0, "pchie_pet_emotion_probe returns ok");
    CHECK(isfinite(pr.coverage) && pr.coverage >= 0.0 && pr.coverage <= 1.0001, "pchie probe coverage in [0,1]");
    int all_fin = 1;
    for (int i = 0; i < 34; i++) if (!isfinite(pr.absolute_probability[i])) all_fin = 0;
    CHECK(all_fin, "pchie probe all 34 absolute_probability finite");
}


static void test_audit_formulas(void)
{
    double s = 1.0;
    size_t n_a = 4;
    double sigma = s / sqrt((double)n_a);
    double rate = sigma * sqrt(2.0 / 3.14159265358979323846);
    long expect_k = (long)floor(2.0 / rate);
    CHECK(gen_audit_kmax(s, n_a, 2.0) == expect_k, "gen_audit_kmax matches the protocol formula");
    CHECK(gen_audit_kmax(0.0, n_a, 2.0) == 0, "gen_audit_kmax is 0 when s is not positive");
    CHECK(gen_audit_n_acc(s, n_a, 0.5, 0) >= 1, "gen_audit_n_acc is at least 1");
    CHECK(gen_audit_n_acc(s, n_a, 1000.0, 7) == 7, "gen_audit_n_acc respects the cap");
    CHECK(gen_audit_verdict_fn(0.0, 0.0, 0.0, 0.0, 0.1, 0) == GEN_AUDIT_PASS, "audit verdict PASS when z_G is small");
    CHECK(gen_audit_verdict_fn(1.0, 2.5, 0.0, -3.0, 0.1, 0) == GEN_AUDIT_WARN, "audit verdict WARN for inflated claims");
    CHECK(gen_audit_verdict_fn(1.0, 2.5, 0.0, -3.0, 0.1, 1) == GEN_AUDIT_FREEZE, "second larger WARN freezes");
    CHECK(gen_audit_verdict_fn(1.0, 3.5, 0.0, 0.0, 0.1, 0) == GEN_AUDIT_FREEZE, "audit verdict FREEZE when z_G exceeds 3");
    CHECK(gen_audit_verdict_fn(1.0, 2.5, 0.0, 0.0, 0.1, 0) == GEN_AUDIT_WARN, "unnamed audit cell returns WARN");
}

static void test_gen_e(void)
{
    gen_model_e *m = gen_e_create();
    gen_rng rng;
    int32_t seq[8];
    float before, after;
    CHECK(m != NULL, "gen_e_create");
    if (!m) return;
    CHECK(gen_e_count() > 0, "gen_e_count positive");
    gen_rng_seed(&rng, 42u);
    gen_e_init(m, &rng);
    for (int i = 0; i < 8; i++) seq[i] = (i * 3) % GEN_V;
    before = gen_e_loss(m, seq, 8, 5);
    CHECK(isfinite(before) && before > 0.0f, "gen_e_loss finite and positive");
    CHECK(gen_e_predict(m, seq, 8) >= 0 && gen_e_predict(m, seq, 8) < GEN_V, "gen_e_predict in vocabulary");
    for (int step = 0; step < 40; step++) gen_e_train_step(m, seq, 8, 5, 0.05f);
    after = gen_e_loss(m, seq, 8, 5);
    CHECK(isfinite(after) && after < before, "gen_e_train_step reduces loss on a repeated example");
    gen_e_free(m);
}

static volatile uint32_t g_par_hits[64];

static void mark_range(void *ctx, uint32_t lo, uint32_t hi)
{
    (void)ctx;
    for (uint32_t i = lo; i < hi; i++) g_par_hits[i]++;
}

static void test_mj_common_and_par(void)
{
    mj_budget b;
    void *p;
    uint8_t raw[3] = { 0x0a, 0xbc, 0xff };
    char hex[7];
    uint8_t back[3];
    uint64_t v = 0;
    mj_budget_init(&b, 64);
    p = mj_balloc(&b, 16);
    CHECK(p != NULL, "mj_balloc within budget");
    CHECK(mj_balloc(&b, 128) == NULL, "mj_balloc refuses to exceed the budget");
    if (p) mj_bfree(&b, p, 16);
    CHECK(mj_status_name(MJ_OK) != NULL, "mj_status_name");
    mj_hex_encode(raw, 3, hex);
    CHECK(strcmp(hex, "0abcff") == 0, "mj_hex_encode");
    CHECK(mj_hex_decode(hex, 6, back) == 1 && memcmp(back, raw, 3) == 0, "mj_hex_decode round trip");
    CHECK(mj_parse_u64("12345", 5, &v) == 1 && v == 12345u, "mj_parse_u64");
    CHECK(mj_id_valid("abc_1") == 1, "mj_id_valid accepts a simple id");
    CHECK(mj_par_cpus() >= 1, "mj_par_cpus at least 1");
    for (int i = 0; i < 64; i++) g_par_hits[i] = 0;
    mj_par_for(64, 4, mark_range, NULL);
    {
        int once = 1;
        for (int i = 0; i < 64; i++) if (g_par_hits[i] != 1) once = 0;
        CHECK(once, "mj_par_for visits every index exactly once");
    }
}

int main(int argc, char **argv)
{
    const char *tmp = (argc > 1 && argv[1][0]) ? argv[1] : getenv("TEMP");
    if (!tmp || !tmp[0]) tmp = ".";
    test_mj_hash();
    test_gen_model_and_checkpoints(tmp);
    test_udec16_and_u16train(tmp);
    test_forward_backward_learn_tasks_journal(tmp);
    test_pchie_emotion_probe();
    test_audit_formulas();
    test_gen_e();
    test_mj_common_and_par();
    printf("test_genesis_core: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
