/* test_u16_learner.c - Automated tests for the UDEC16 learner
 * (learner_u16.c): checkpoint save, resume without training leaving
 * the checkpoint bit-identical, stored-scale restore, strict and
 * overwrite directory modes, and thread-count determinism. */
#include "genesis_doom.h"
#include "genesis/gen_u16train.h"
#include "genesis/gen_genesis.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0, g_fail = 0;

#define CHECK(cond, name) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL: %s (%s:%d)\n", name, __FILE__, __LINE__); } \
} while (0)

static int read_all(const char *path, unsigned char **out, size_t *n)
{
    FILE *f = fopen(path, "rb");
    long sz;
    if (!f) return -1;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    sz = ftell(f);
    if (sz < 0) { fclose(f); return -1; }
    rewind(f);
    *out = (unsigned char *)malloc((size_t)sz + 1);
    if (!*out) { fclose(f); return -1; }
    *n = fread(*out, 1, (size_t)sz, f);
    fclose(f);
    return *n == (size_t)sz ? 0 : -1;
}

static int same_file(const char *a, const char *b)
{
    unsigned char *ba = NULL, *bb = NULL;
    size_t na = 0, nb = 0;
    int same = 0;
    if (read_all(a, &ba, &na) == 0 && read_all(b, &bb, &nb) == 0)
        same = na == nb && memcmp(ba, bb, na) == 0;
    free(ba);
    free(bb);
    return same;
}

static void digest_of(gd_learner_t *L, char out[65])
{
    gd_status_t st;
    memset(&st, 0, sizeof st);
    gd_learner_status(L, &st);
    memcpy(out, st.weights_digest, 65);
}

static void train_a_little(gd_learner_t *L)
{
    gd_status_t st;
    int32_t tok[GD_TOKENS];
    memset(&st, 0, sizeof st);
    for (int ep = 0; ep < 2; ep++) {
        for (int step = 0; step < 16; step++) {
            for (int k = 0; k < GD_TOKENS; k++) tok[k] = (step * 5 + k * 3 + ep * 7) & 127;
            int act = gd_learner_act(L, tok, &st, 1);
            CHECK(act >= 0 && act < GD_NACTIONS, "UDEC16 action in range");
            gd_learner_record(L, tok, act, (step % 4 == 0) ? 1.0f : -0.2f);
        }
        gd_learner_dream(L, &st, (float)(ep + 1));
    }
}

static void copy_file(const char *from, const char *to)
{
    unsigned char *buf = NULL;
    size_t n = 0;
    FILE *c;
    if (read_all(from, &buf, &n) != 0) return;
    c = fopen(to, "wb");
    if (c) { fwrite(buf, 1, n, c); fclose(c); }
    free(buf);
}

static void test_resume_bit_identical(const char *tmp)
{
    char dir[512], ckpt[600], copy[600];
    char d0[65], d1[65], d2[65];
    gd_learner_t *L;
    snprintf(dir, sizeof dir, "%s/carl_u16_resume", tmp);
    snprintf(ckpt, sizeof ckpt, "%s/genesis-doom-weights.gnck2", dir);
    snprintf(copy, sizeof copy, "%s/before.gnck2", tmp);

    L = gd_learner_create_ex(dir, 2, 20261219u, GD_DIR_OVERWRITE);
    CHECK(L != NULL, "UDEC16 fresh create");
    if (!L) return;
    train_a_little(L);
    CHECK(gd_learner_save_checkpoint(L) == 0, "UDEC16 save after training");
    digest_of(L, d0);
    gd_learner_free(L);
    copy_file(ckpt, copy);
    CHECK(same_file(ckpt, copy), "saved a copy of the trained checkpoint");

    /* Resume and exit without any learning step. The dirty flag skips
     * the final write, so also compare the digest of the loaded state. */
    L = gd_learner_create_ex(dir, 2, 20261219u, GD_DIR_RESUME);
    CHECK(L != NULL, "UDEC16 resume create");
    if (!L) return;
    digest_of(L, d1);
    CHECK(strcmp(d0, d1) == 0, "UDEC16 resume keeps the weight digest");
    CHECK(gd_learner_save_checkpoint(L) == 0, "UDEC16 save after resume with no training");
    gd_learner_free(L);
    CHECK(same_file(ckpt, copy), "UDEC16 resume with no training leaves the checkpoint bit-identical");

    L = gd_learner_create_ex(dir, 4, 99u, GD_DIR_RESUME);
    CHECK(L != NULL, "UDEC16 second resume");
    if (L) {
        digest_of(L, d2);
        CHECK(strcmp(d0, d2) == 0, "UDEC16 second resume keeps the weight digest");
        gd_learner_free(L);
    }
    CHECK(same_file(ckpt, copy), "UDEC16 checkpoint still bit-identical after second resume");

    {
        gen_u16state *s = gen_u16state_create();
        char again[600];
        CHECK(s && gen_u16state_load(s, ckpt) == 0, "gen_u16state_load reads the saved GNCK2");
        snprintf(again, sizeof again, "%s/roundtrip.gnck2", tmp);
        if (s) {
            CHECK(gen_u16state_save(s, NULL, 0, again) == 0, "gen_u16state_save after direct load");
            CHECK(same_file(again, copy), "direct load and save preserves stored codes and scales");
            remove(again);
            gen_u16state_free(s);
        }
    }
}

static void test_directory_modes(const char *tmp)
{
    char dir[512];
    gd_learner_t *L;
    snprintf(dir, sizeof dir, "%s/carl_u16_modes", tmp);

    L = gd_learner_create_ex(dir, 1, 7u, GD_DIR_OVERWRITE);
    CHECK(L != NULL, "UDEC16 overwrite create");
    if (!L) return;
    CHECK(gd_learner_save_checkpoint(L) == 0, "UDEC16 initial save");
    gd_learner_free(L);

    L = gd_learner_create_ex(dir, 1, 7u, GD_DIR_STRICT);
    CHECK(L == NULL, "UDEC16 strict mode refuses an existing run");
    if (L) gd_learner_free(L);

    L = gd_learner_create_ex(dir, 1, 7u, GD_DIR_RESUME);
    CHECK(L != NULL, "UDEC16 resume existing run");
    if (L) gd_learner_free(L);

    L = gd_learner_create_ex(dir, 1, 8u, GD_DIR_OVERWRITE);
    CHECK(L != NULL, "UDEC16 overwrite replaces the previous run");
    if (L) gd_learner_free(L);
}

static void test_thread_determinism(const char *tmp)
{
    char d1[512], d4[512], a[65], b[65];
    gd_learner_t *L;
    snprintf(d1, sizeof d1, "%s/carl_u16_t1", tmp);
    snprintf(d4, sizeof d4, "%s/carl_u16_t4", tmp);
    L = gd_learner_create_ex(d1, 1, 20261219u, GD_DIR_OVERWRITE);
    CHECK(L != NULL, "UDEC16 1-thread create");
    if (!L) return;
    train_a_little(L);
    digest_of(L, a);
    CHECK(gd_learner_verify_journal(L) == 0, "UDEC16 1-thread journal verified");
    gd_learner_free(L);

    L = gd_learner_create_ex(d4, 4, 20261219u, GD_DIR_OVERWRITE);
    CHECK(L != NULL, "UDEC16 4-thread create");
    if (!L) return;
    train_a_little(L);
    digest_of(L, b);
    CHECK(gd_learner_verify_journal(L) == 0, "UDEC16 4-thread journal verified");
    gd_learner_free(L);
    CHECK(strlen(a) == 64 && strcmp(a, b) == 0, "UDEC16 1-thread and 4-thread digests match");
}

int main(int argc, char **argv)
{
    const char *tmp = (argc > 1 && argv[1][0]) ? argv[1] : getenv("TEMP");
    if (!tmp || !tmp[0]) tmp = ".";
    test_resume_bit_identical(tmp);
    test_directory_modes(tmp);
    test_thread_determinism(tmp);
    printf("test_u16_learner: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
