/* Genesis miniature: RNG, model storage, initialization, digests,
 * checkpoints. See gen_genesis.h and genesis/docs/SHAPE-INVENTORY.md. */
#include "genesis/gen_genesis.h"
#include "genesis/gen_udec16.h"
#include "gen_internal.h"

#include "mjolnir/mj_hash.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* ---------------- RNG: splitmix64 ---------------- */

void gen_rng_seed(gen_rng *r, uint64_t seed) {
    GEN_ASSERT(r != NULL);
    r->s = seed;
}

uint64_t gen_rng_next(gen_rng *r) {
    GEN_ASSERT(r != NULL);
    uint64_t z = (r->s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

float gen_rng_uniform(gen_rng *r) {
    GEN_ASSERT(r != NULL);
    /* top 24 bits -> [0,1), exactly representable steps in FP32 */
    float u = (float)(gen_rng_next(r) >> 40) * (1.0f / 16777216.0f);
    GEN_ASSERT(u >= 0.0f && u < 1.0f);
    return u;
}

float gen_rng_xavier(gen_rng *r, float bound) {
    GEN_ASSERT(r != NULL);
    GEN_ASSERT(bound >= 0.0f);
    float v = (2.0f * gen_rng_uniform(r) - 1.0f) * bound;
    GEN_ASSERT(v >= -bound && v <= bound);
    return v;
}

/* ---------------- config ---------------- */

void gen_config_init(gen_config *c) {
    GEN_ASSERT(c != NULL);
    c->workspace_persistent = 0;    /* A-19: stateless (adopted) */
    c->adapter_trainable_in_f1 = 1; /* A-21: thetaA trainable (adopted) */
    c->cycles = GEN_CYCLES;
    c->comm_disabled = 0;
    c->abort_after_cycle = -1;
    c->adapter_bound_diag = 0;
    GEN_ASSERT(c->cycles == GEN_CYCLES && c->workspace_persistent == 0); /* Crew GH diagnostic; off by default */
}

int gen_logical_block_layer(int l_phys, int b) {
    if (l_phys < 1 || b < 0 || b >= GEN_NB) return -1;
    int e = ((b + 1) * l_phys) / GEN_NB - 1;
    if (e < 0) e = 0;
    if (e > l_phys - 1) e = l_phys - 1;
    GEN_ASSERT(e >= 0 && e <= l_phys - 1);
    return e;
}

/* ---------------- model storage ---------------- */

struct gen_model {
    float *fam[GEN_FAM_COUNT];
};

static const size_t gen_counts[GEN_FAM_COUNT] = {
    GEN_COUNT_THETA_L, GEN_COUNT_THETA_R, GEN_COUNT_THETA_C,
    GEN_COUNT_THETA_W, GEN_COUNT_THETA_A, GEN_COUNT_THETA_MCORE
};

size_t gen_model_family_count(int family) {
    if (family < 0 || family >= GEN_FAM_COUNT) return 0;
    return gen_counts[family];
}

size_t gen_model_total_count(void) {
    size_t t = 0;
    for (int f = 0; f < GEN_FAM_COUNT; f++) t += gen_counts[f];
    GEN_ASSERT(t == GEN_COUNT_TOTAL);
    return t;
}

gen_model *gen_model_create(void) {
    /* Allocation Discipline (Pass R3-c): both allocations sit in
     * this declaration block, one backing block for all six
     * families, and the wiring loop below allocates nothing;
     * gen_model_free releases the block as a block. The layout
     * must reproduce the inventory exactly (595,712). The checks
     * free both allocations on failure, so a failed create
     * returns NULL holding nothing, the same observable outcome
     * the per-family form produced at every failure point. */
    size_t total = gen_model_total_count();
    gen_model *m = (gen_model *)calloc(1, sizeof(*m));
    float *block = (float *)calloc(total, sizeof(float));
    if (!m || !block) {
        free(m);
        free(block);
        return NULL;
    }
    if (total != GEN_COUNT_TOTAL
        || GEN_V * GEN_DS + GEN_TMAX * GEN_DS + GEN_NB * 2112
            != GEN_COUNT_THETA_L
        || GEN_NB * 49664 != GEN_COUNT_THETA_C
        || GEN_NB * 192 != GEN_COUNT_THETA_W
        || GEN_DA * (GEN_NB * GEN_D) + GEN_DA != GEN_COUNT_THETA_A
        || GEN_V * GEN_DM + GEN_HM * (GEN_DM + GEN_DA) + GEN_HM
            + GEN_V * GEN_HM + GEN_V != GEN_COUNT_THETA_MCORE) {
        free(m);
        free(block);
        return NULL;
    }
    {
        size_t off = 0;
        for (int f = 0; f < GEN_FAM_COUNT; f++) {
            m->fam[f] = block + off;
            off += gen_counts[f];
        }
        GEN_ASSERT(off == total);
    }
    GEN_ASSERT(m->fam[0] != NULL);
    GEN_ASSERT(m->fam[GEN_FAM_COUNT - 1] != NULL);
    return m;
}

void gen_model_free(gen_model *m) {
    if (!m) return;
    free(m->fam[0]);    /* the one backing block, carved by fam[] */
    free(m);
}

float *gen_model_params(gen_model *m, int family) {
    if (!m || family < 0 || family >= GEN_FAM_COUNT) return NULL;
    return m->fam[family];
}

const float *gen_model_params_const(const gen_model *m, int family) {
    if (!m || family < 0 || family >= GEN_FAM_COUNT) return NULL;
    return m->fam[family];
}

/* ---------------- initialization (charter S2) ---------------- */

static float xavier_bound(int fan_in, int fan_out) {
    GEN_ASSERT(fan_in + fan_out > 0);
    return sqrtf(6.0f / (float)(fan_in + fan_out));
}

static void fill_xavier(gen_rng *r, float *p, size_t n, float bound) {
    GEN_ASSERT(r != NULL);
    GEN_ASSERT(p != NULL);
    for (size_t i = 0; i < n; i++) p[i] = gen_rng_xavier(r, bound);
}

static void init_hemi(gen_rng *r, float *fam) {
    GEN_ASSERT(r != NULL);
    GEN_ASSERT(fam != NULL);
    const int d = GEN_DS;
    fill_xavier(r, GEN_HEMI_E(fam), (size_t)GEN_V * d,
                xavier_bound(GEN_V, d));
    fill_xavier(r, GEN_HEMI_PE(fam), (size_t)GEN_TMAX * d,
                xavier_bound(GEN_TMAX, d));
    for (int b = 0; b < GEN_NB; b++) {
        float *blk = GEN_HEMI_BLK(fam, b);
        float bd = xavier_bound(d, d);
        fill_xavier(r, GEN_BLK_W1(blk), (size_t)d * d, bd);
        fill_xavier(r, GEN_BLK_W2(blk), (size_t)d * d, bd);
        /* b1, b2 stay zero (calloc) */
    }
}

void gen_model_init(gen_model *m, gen_rng *rng) {
    GEN_ASSERT(m != NULL);
    GEN_ASSERT(rng != NULL);
    init_hemi(rng, m->fam[GEN_FAM_THETA_L]);
    init_hemi(rng, m->fam[GEN_FAM_THETA_R]);
    float *tc = m->fam[GEN_FAM_THETA_C];
    for (int b = 0; b < GEN_NB; b++) {
        float *blk = GEN_VCC_BLK(tc, b);
        float bw = xavier_bound(GEN_D, GEN_DS);
        fill_xavier(rng, GEN_VCC_AL(blk), (size_t)GEN_D * GEN_DS, bw);
        fill_xavier(rng, GEN_VCC_AR(blk), (size_t)GEN_D * GEN_DS, bw);
        /* gates: Xavier scaled by 0.1, biases zero (charter S2) */
        fill_xavier(rng, GEN_VCC_GL(blk), (size_t)GEN_D * GEN_DS,
                    0.1f * bw);
        fill_xavier(rng, GEN_VCC_GR(blk), (size_t)GEN_D * GEN_DS,
                    0.1f * bw);
        float br = xavier_bound(GEN_DS, GEN_D);
        fill_xavier(rng, GEN_VCC_PWL(blk), (size_t)GEN_DS * GEN_D, br);
        fill_xavier(rng, GEN_VCC_PWR(blk), (size_t)GEN_DS * GEN_D, br);
    }
    /* thetaW merge logits stay zero: initial merge is exactly
     * (1/3, 1/3, 1/3) per cell (charter S2). */
    float *ta = m->fam[GEN_FAM_THETA_A];
    fill_xavier(rng, GEN_ADA_WA(ta), (size_t)GEN_DA * (GEN_NB * GEN_D),
                0.1f * xavier_bound(GEN_NB * GEN_D, GEN_DA));
    /* b_A stays zero. */
    float *tm = m->fam[GEN_FAM_THETA_MCORE];
    fill_xavier(rng, GEN_MC_EM(tm), (size_t)GEN_V * GEN_DM,
                xavier_bound(GEN_V, GEN_DM));
    fill_xavier(rng, GEN_MC_W1(tm), (size_t)GEN_HM * (GEN_DM + GEN_DA),
                xavier_bound(GEN_DM + GEN_DA, GEN_HM));
    fill_xavier(rng, GEN_MC_W2(tm), (size_t)GEN_V * GEN_HM,
                xavier_bound(GEN_HM, GEN_V));
    /* b_M1, b_M2 stay zero. */
}

/* ---------------- digests ---------------- */

void gen_model_digest(const gen_model *m, int family, char out[65]) {
    GEN_ASSERT(m != NULL);
    GEN_ASSERT(out != NULL);
    GEN_ASSERT(family >= -1 && family < GEN_FAM_COUNT);
    mj_sha256_ctx c;
    mj_sha256_init(&c);
    if (family >= 0) {
        mj_sha256_update(&c, m->fam[family],
                         gen_counts[family] * sizeof(float));
    } else {
        for (int f = 0; f < GEN_FAM_COUNT; f++)
            mj_sha256_update(&c, m->fam[f],
                             gen_counts[f] * sizeof(float));
    }
    uint8_t dig[MJ_SHA256_LEN];
    mj_sha256_final(&c, dig);
    static const char hexd[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        out[2 * i] = hexd[dig[i] >> 4];
        out[2 * i + 1] = hexd[dig[i] & 15];
    }
    out[64] = '\0';
    GEN_ASSERT(strlen(out) == 64);
}

/* Named maximum chunk count for the digest read below (Rule 2,
 * DQ2). The cap is on the chunk count rather than on lines (this
 * reader is byte-oriented, not line-oriented): 1,250,000 chunks of
 * 8192 bytes is 10,240,000,000 bytes, more than four thousand
 * times the roughly 2.4 MB checkpoint files this function digests
 * in the tree's use. Past the cap the read stops and the digest
 * takes this function's existing failure shape, the empty string
 * it already returns when the file cannot be opened. */
#define GEN_MODEL_DIGEST_CHUNKS_MAX ((size_t)1250000)

void gen_model_digest_file(const char *path, char out[65]) {
    GEN_ASSERT(path != NULL);
    GEN_ASSERT(out != NULL);
    FILE *f = fopen(path, "rb");
    if (!f) {
        out[0] = '\0';
        return;
    }
    mj_sha256_ctx c;
    mj_sha256_init(&c);
    uint8_t buf[8192];
    size_t n;
    size_t chunks = 0;
    int over = 0;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) {
        if (++chunks > GEN_MODEL_DIGEST_CHUNKS_MAX) {
            over = 1;
            break;
        }
        mj_sha256_update(&c, buf, n);
    }
    fclose(f);
    if (over) {
        out[0] = '\0';
        return;
    }
    uint8_t dig[MJ_SHA256_LEN];
    mj_sha256_final(&c, dig);
    static const char hexd[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        out[2 * i] = hexd[dig[i] >> 4];
        out[2 * i + 1] = hexd[dig[i] & 15];
    }
    out[64] = '\0';
    GEN_ASSERT(strlen(out) == 64);
}

/* ---------------- checkpoints ("GNCK1") ---------------- */

/* Rename a completed temporary checkpoint over its destination
 * (GZ-10). POSIX rename replaces an existing destination
 * atomically. The Windows CRT rename refuses an existing target,
 * so on that refusal the destination is removed and the rename
 * retried; on POSIX the first rename fails only where the remove
 * would fail as well, so a previous checkpoint is never given up
 * for a rename that cannot then succeed. */
/* Atomic replacement: on POSIX rename(2) replaces atomically; on Windows
 * win_compat.h maps rename() to MoveFileExA(REPLACE_EXISTING | WRITE_THROUGH).
 * Never delete the existing checkpoint before a rename succeeds. */
static int gen_ckpt_replace(const char *from, const char *to) {
    return rename(from, to) == 0 ? 0 : -1;
}

static unsigned long gen_ckpt_seq = 0;

static int gen_model_all_finite(const gen_model *m) {
    for (int fam = 0; fam < GEN_FAM_COUNT; fam++) {
        size_t cnt = gen_counts[fam];
        for (size_t k = 0; k < cnt; k++) {
            if (!isfinite(m->fam[fam][k])) return 0;
        }
    }
    return 1;
}

/* Bound on a checkpoint path for the transactional save's
 * temporary-path buffer (the platform PATH_MAX). The tree's own
 * path buffers are 600 bytes; this bound is far above them. */
#define GEN_CKPT_PATH_MAX 4096

#define GEN_CKPT_MAGIC "GNCK1"
#define GEN_CKPT_VERSION 1u
#define GEN_CKPT2_MAGIC "GNCK2"
#define GEN_CKPT2_VERSION 2u

int gen_checkpoint_save(const gen_model *m, const void *extra,
                        size_t extra_len, const char *path) {
    /* GZ-10: the save is transactional. The byte stream below is
     * written to a temporary file in the destination's directory
     * and renamed over the destination only after every write,
     * the flush, and the close have succeeded, so a failed save
     * leaves the previous checkpoint at path byte-identical
     * instead of truncated. The temporary path sits in a fixed
     * stack buffer, not an allocation: this writer is reachable
     * from the training loop, so the Allocation Discipline
     * forbids an acquiring call anywhere in it. A path too long
     * for the buffer fails the save; every path the tree itself
     * builds is bounded by its 600-byte path buffers. */
    char tmp[GEN_CKPT_PATH_MAX];
    GEN_ASSERT(m != NULL);
    GEN_ASSERT(path != NULL);
    GEN_ASSERT(extra != NULL || extra_len == 0);
    if (!gen_model_all_finite(m)) return -1;
    FILE *f = NULL;
    {
        /* The name carries the process id, a sequence number and a
         * retry counter. Exclusive create ("wxb") never truncates a
         * temporary file that already exists, for example one another
         * process is writing or one left by an earlier crash; the next
         * counter is tried instead. */
        FILE *opened = NULL;
        for (unsigned attempt = 0; attempt < 32; attempt++) {
            int n = snprintf(tmp, sizeof tmp, "%s.%lu.%lu.%u.tmp", path,
                             (unsigned long)getpid(), ++gen_ckpt_seq, attempt);
            if (n < 0 || (size_t)n >= sizeof tmp) break;
            opened = fopen(tmp, "wxb");
            if (opened) break;
        }
        if (!opened) return -1;
        f = opened;
    }
    int rc = -1;
    uint32_t ver = GEN_CKPT_VERSION;
    uint64_t elen = (uint64_t)extra_len;
    /* Rule 1 (Pass R3-c): the cleanup idiom restructured to a
     * status flag and a single exit. Every write is gated on the
     * success of the writes before it, so the byte stream on
     * every failure path is the received code's exactly; the
     * close-and-settle block runs once, at the end, as before. */
    int ok = fwrite(GEN_CKPT_MAGIC, 1, 5, f) == 5;
    if (ok) ok = fwrite(&ver, sizeof ver, 1, f) == 1;
    for (int fam = 0; fam < GEN_FAM_COUNT && ok; fam++) {
        uint64_t cnt = (uint64_t)gen_counts[fam];
        ok = fwrite(&cnt, sizeof cnt, 1, f) == 1
            && fwrite(m->fam[fam], sizeof(float), gen_counts[fam], f)
                == gen_counts[fam];
    }
    if (ok) ok = fwrite(&elen, sizeof elen, 1, f) == 1;
    if (ok && elen > 0)
        ok = fwrite(extra, 1, (size_t)elen, f) == (size_t)elen;
    if (ok) ok = fflush(f) == 0;
    if (ok) {
        int cres = fclose(f);
        f = NULL;
        if (cres == 0 && gen_ckpt_replace(tmp, path) == 0) rc = 0;
    }
    if (f) fclose(f);
    if (rc != 0) remove(tmp);
    return rc;
}

/* Largest per-family UDEC16 group count in the model. The GNCK2
 * save and load buffers are sized once from this at their
 * functions' declaration scope (Allocation Discipline, Pass
 * R3-c), replacing the per-family allocations inside the loops. */
static size_t gen_ckpt_buf_groups(void) {
    size_t mx = 0;
    for (int f = 0; f < GEN_FAM_COUNT; f++) {
        size_t g = (size_t)gen_udec16_groups((int)gen_counts[f]);
        if (g > mx) mx = g;
    }
    GEN_ASSERT(mx > 0);
    return mx;
}

/* ---------------- checkpoints ("GNCK2", Item 3) ----------------
 * Layout mirrors GNCK1 field for field, with the weight payload
 * replaced: per family a u64 count, a u64 group count, that many
 * fp32 group scales, then the UDEC16 code stream (GEN_UDEC16_GROUP
 * uint16 codes per group, short last group zero-code padded). The
 * extra state blob follows verbatim, as in GNCK1. */

int gen_checkpoint_save_udec16(const gen_model *m, const void *extra,
                               size_t extra_len, const char *path) {
    size_t ngr_max = gen_ckpt_buf_groups();
    uint8_t *codes = (uint8_t *)malloc(ngr_max * GEN_UDEC16_GROUP * 2);
    float *scales = (float *)malloc(ngr_max * sizeof(float));
    /* GZ-10: the temporary path is this function's third acquiring
     * call, in the same declaration block as the two above. The
     * save is transactional, as in gen_checkpoint_save: the byte
     * stream is written to the temporary file and renamed over
     * the destination only on full success. The length is taken
     * under a NULL guard (GZ-C11 triage, sibling of T5): the
     * assertions cannot move above the declaration without moving
     * the acquiring call out of the declaration block, so the
     * guard is what a NULL path meets first, and the assertion
     * below states the contract on a path that was never
     * dereferenced. */
    const size_t plen = path ? strlen(path) : 0;
    char *tmp = (char *)malloc(plen + 64);
    GEN_ASSERT(m != NULL);
    GEN_ASSERT(path != NULL);
    GEN_ASSERT(extra != NULL || extra_len == 0);
    if (!tmp || !gen_model_all_finite(m)) {
        free(codes);
        free(scales);
        free(tmp);
        return -1;
    }
    /* Process id, sequence and retry counter, as in gen_checkpoint_save. */
    FILE *f = NULL;
    for (unsigned attempt = 0; attempt < 32 && !f; attempt++) {
        snprintf(tmp, plen + 64, "%s.%lu.%lu.%u.tmp", path,
                 (unsigned long)getpid(), ++gen_ckpt_seq, attempt);
        f = fopen(tmp, "wxb");
    }
    if (!f) {
        free(codes);
        free(scales);
        free(tmp);
        return -1;
    }
    int rc = -1;
    uint32_t ver = GEN_CKPT2_VERSION;
    uint64_t elen = (uint64_t)extra_len;
    /* Rule 1 (Pass R3-c): status flag and single exit, as in
     * gen_checkpoint_save. The buffer check keeps its received
     * position, after the header writes. Before GZ-10, an
     * allocation failure at this check left a 9-byte stub where
     * the previous checkpoint stood; the header now lands on the
     * temporary file, which the failure path removes, and the
     * destination keeps the previous checkpoint. */
    int ok = fwrite(GEN_CKPT2_MAGIC, 1, 5, f) == 5;
    if (ok) ok = fwrite(&ver, sizeof ver, 1, f) == 1;
    if (ok) ok = codes != NULL && scales != NULL;
    for (int fam = 0; fam < GEN_FAM_COUNT && ok; fam++) {
        uint64_t cnt = (uint64_t)gen_counts[fam];
        uint64_t ngr = (uint64_t)gen_udec16_groups((int)gen_counts[fam]);
        gen_udec16_quant_row(m->fam[fam], (int)gen_counts[fam], codes, scales);
        ok = fwrite(&cnt, sizeof cnt, 1, f) == 1
            && fwrite(&ngr, sizeof ngr, 1, f) == 1
            && fwrite(scales, sizeof(float), (size_t)ngr, f) == (size_t)ngr
            && fwrite(codes, 1, (size_t)ngr * GEN_UDEC16_GROUP * 2, f)
                == (size_t)ngr * GEN_UDEC16_GROUP * 2;
    }
    if (ok) ok = fwrite(&elen, sizeof elen, 1, f) == 1;
    if (ok && elen > 0)
        ok = fwrite(extra, 1, (size_t)elen, f) == (size_t)elen;
    if (ok) ok = fflush(f) == 0;
    if (ok) {
        int cres = fclose(f);
        f = NULL;
        if (cres == 0 && gen_ckpt_replace(tmp, path) == 0) rc = 0;
    }
    free(codes);
    free(scales);
    if (f) fclose(f);
    if (rc != 0) remove(tmp);
    free(tmp);
    return rc;
}

static int gen_udec16_validate_row(const uint8_t *codes, const float *scales,
                                   size_t ngr) {
    for (size_t g = 0; g < ngr; g++) {
        if (!isfinite(scales[g]) || scales[g] < 0.0f) return 0;
        const uint8_t *gp = codes + g * (GEN_UDEC16_GROUP * 2);
        for (int k = 0; k < GEN_UDEC16_GROUP; k++) {
            unsigned c = (unsigned)gp[2 * k] | ((unsigned)gp[2 * k + 1] << 8);
            if (c > 2u * (unsigned)GEN_UDEC16_HMAX) return 0;
        }
    }
    return 1;
}

static int gen_checkpoint_load_gnck2(FILE *f, gen_model *m, void *extra,
                                     size_t extra_cap, size_t *extra_len) {
    size_t ngr_max = gen_ckpt_buf_groups();
    uint8_t *codes = (uint8_t *)malloc(ngr_max * GEN_UDEC16_GROUP * 2);
    float *scales = (float *)malloc(ngr_max * sizeof(float));
    GEN_ASSERT(f != NULL);
    GEN_ASSERT(m != NULL);
    GEN_ASSERT(extra != NULL || extra_cap == 0);
    int rc = -1;
    uint32_t ver = 0;
    int ok = codes != NULL && scales != NULL;
    if (ok) ok = fread(&ver, sizeof ver, 1, f) == 1;
    if (ok) ok = ver == GEN_CKPT2_VERSION;
    for (int fam = 0; fam < GEN_FAM_COUNT && ok; fam++) {
        uint64_t cnt = 0;
        uint64_t ngr = 0;
        ok = fread(&cnt, sizeof cnt, 1, f) == 1
            && cnt == (uint64_t)gen_counts[fam]
            && fread(&ngr, sizeof ngr, 1, f) == 1
            && ngr == (uint64_t)gen_udec16_groups((int)gen_counts[fam]);
        if (ok) {
            ok = fread(scales, sizeof(float), (size_t)ngr, f)
                    == (size_t)ngr
                && fread(codes, 1, (size_t)ngr * GEN_UDEC16_GROUP * 2, f)
                    == (size_t)ngr * GEN_UDEC16_GROUP * 2
                && gen_udec16_validate_row(codes, scales, (size_t)ngr);
            if (ok) {
                gen_udec16_decode_row(codes, scales, (int)gen_counts[fam],
                                      m->fam[fam]);
                for (size_t k = 0; k < gen_counts[fam] && ok; k++) {
                    if (!isfinite(m->fam[fam][k])) ok = 0;
                }
            }
        }
    }
    if (ok) {
        uint64_t elen = 0;
        ok = fread(&elen, sizeof elen, 1, f) == 1
            && elen <= (uint64_t)extra_cap
            && (elen == 0
                || fread(extra, 1, (size_t)elen, f) == (size_t)elen)
            && fgetc(f) == EOF;
        if (ok && extra_len) *extra_len = (size_t)elen;
    }
    if (ok) rc = 0;
    free(codes);
    free(scales);
    return rc;
}

int gen_checkpoint_load(gen_model *m, void *extra, size_t extra_cap,
                        size_t *extra_len, const char *path) {
    gen_model *tmp_m = gen_model_create();
    uint8_t *tmp_extra = (extra && extra_cap > 0)
        ? (uint8_t *)malloc(extra_cap) : NULL;
    GEN_ASSERT(m != NULL);
    GEN_ASSERT(path != NULL);
    GEN_ASSERT(extra != NULL || extra_cap == 0);
    if (!tmp_m || (extra && extra_cap > 0 && !tmp_extra)) {
        gen_model_free(tmp_m);
        free(tmp_extra);
        return -1;
    }
    FILE *f = fopen(path, "rb");
    if (!f) {
        gen_model_free(tmp_m);
        free(tmp_extra);
        return -1;
    }
    int rc = -1;
    size_t tmp_elen = 0;
    char magic[5];
    uint32_t ver = 0;
    int ok = fread(magic, 1, 5, f) == 5;
    if (ok && memcmp(magic, GEN_CKPT2_MAGIC, 5) == 0) {
        rc = gen_checkpoint_load_gnck2(f, tmp_m, tmp_extra,
                                       extra ? extra_cap : 0, &tmp_elen);
    } else if (ok) {
        ok = memcmp(magic, GEN_CKPT_MAGIC, 5) == 0
            && fread(&ver, sizeof ver, 1, f) == 1
            && ver == GEN_CKPT_VERSION;
        for (int fam = 0; fam < GEN_FAM_COUNT && ok; fam++) {
            uint64_t cnt = 0;
            ok = fread(&cnt, sizeof cnt, 1, f) == 1
                && cnt == (uint64_t)gen_counts[fam]
                && fread(tmp_m->fam[fam], sizeof(float), gen_counts[fam], f)
                    == gen_counts[fam];
            for (size_t k = 0; k < gen_counts[fam] && ok; k++) {
                if (!isfinite(tmp_m->fam[fam][k])) ok = 0;
            }
        }
        if (ok) {
            uint64_t elen = 0;
            ok = fread(&elen, sizeof elen, 1, f) == 1
                && elen <= (uint64_t)(extra ? extra_cap : 0)
                && (elen == 0
                    || fread(tmp_extra, 1, (size_t)elen, f) == (size_t)elen)
                && fgetc(f) == EOF;
            if (ok) tmp_elen = (size_t)elen;
        }
        if (ok) rc = 0;
    }
    if (fclose(f) != 0) rc = -1;
    if (rc == 0) {
        for (int fam = 0; fam < GEN_FAM_COUNT; fam++)
            memcpy(m->fam[fam], tmp_m->fam[fam],
                   gen_counts[fam] * sizeof(float));
        if (extra && tmp_elen > 0) memcpy(extra, tmp_extra, tmp_elen);
        if (extra_len) *extra_len = tmp_elen;
    }
    gen_model_free(tmp_m);
    free(tmp_extra);
    return rc;
}
