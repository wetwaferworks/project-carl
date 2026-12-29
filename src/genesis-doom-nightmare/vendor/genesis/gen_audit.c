/* Genesis miniature: validation-reuse and independent-audit
 * protocol implementation. Design: genesis/docs/AUDIT-PROTOCOL.md;
 * format: genesis/docs/JOURNAL-MAPPING.md S4 (the GREG1 companion
 * registry journal). See gen_audit.h for the contract summary.
 *
 * The companion journal is hash-chained exactly as GJN1 is: hash =
 * SHA-256 of every byte before the final "|hash"; prev = the
 * previous line's hash (64 zeros on line 1); appends verify the
 * existing chain first and refuse on a broken chain. Every record
 * cross-links to the GJN1 chain by (gjn_seq, gjn_hash) of the GJN1
 * record it belongs to ("0" / "-" when there is none) and carries
 * the originating implementation version and the acceptance-policy
 * version (GZ-01). */
#define _POSIX_C_SOURCE 200809L /* gmtime_r */
#include "genesis/gen_audit.h"
#include "genesis/gen_tasks.h"

#include "mjolnir/mj_hash.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const char GREG_ZERO_HASH[65] =
    "0000000000000000000000000000000000000000000000000000000000000000";

/* Named maximum line length for registry and journal reads in
 * this file (Rule 2's bound, and the Allocation Discipline's fixed
 * read buffers). GREG1 records are the long-line case: a dataset
 * registration carries one 64-character hash per example in a CSV
 * field, so a record for n examples runs about 65n bytes. This
 * bound covers registrations of roughly 250,000 examples, far
 * beyond miniature scale; a longer line fails verification closed
 * instead of allocating inside a read loop. */
#define GEN_AUDIT_LINE_MAX ((size_t)16 * 1024 * 1024)

/* Named maximum line count for registry and journal reads in this
 * file (Rule 2, DQ2): a file past this many lines fails through
 * the readers' existing error returns instead of reading on to
 * EOF. The calibration is the completion plan's: the largest
 * observed campaign journal is 282 lines, and the cap sits more
 * than four orders of magnitude past it. */
#define GEN_AUDIT_LINES_MAX ((size_t)10000000)

/* Read one line into buf (capacity bufsz), without its trailing
 * newline. Returns 1 and sets *len_out when a line was read, 0 at
 * end of file (a read error ends the file exactly as getline's -1
 * return did), and -1 when the line exceeds the buffer. buf is
 * NUL-terminated whenever 1 is returned. */
static int greg_read_line(FILE *f, char *buf, size_t bufsz,
                          size_t *len_out) {
    GEN_ASSERT(f != NULL);
    GEN_ASSERT(buf != NULL);
    GEN_ASSERT(bufsz > 0);
    GEN_ASSERT(len_out != NULL);
    if (!fgets(buf, (int)bufsz, f)) return 0;
    size_t len = strlen(buf);
    if (len > 0 && buf[len - 1] == '\n') {
        buf[--len] = '\0';
        *len_out = len;
        GEN_ASSERT(*len_out < bufsz);
        return 1;
    }
    if (feof(f)) {
        *len_out = len;
        GEN_ASSERT(*len_out < bufsz);
        return 1;
    }
    return -1;
}

/* ---------------- small helpers ---------------- */

static void now_utc(char out[21]) {
    GEN_ASSERT(out != NULL);
    time_t t = time(NULL);
    struct tm tmv;
    gmtime_r(&t, &tmv);
    strftime(out, 21, "%Y-%m-%dT%H:%M:%SZ", &tmv);
    GEN_ASSERT(strlen(out) == 20);
}

static int field_ok(const char *s) {
    if (!s) return 0;
    for (const char *p = s; *p; p++)
        if (*p == '|' || *p == '\n' || *p == '\r') return 0;
    return 1;
}

static void hex_of(const uint8_t dig[MJ_SHA256_LEN], char out[65]) {
    GEN_ASSERT(dig != NULL);
    GEN_ASSERT(out != NULL);
    static const char hexd[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        out[2 * i] = hexd[dig[i] >> 4];
        out[2 * i + 1] = hexd[dig[i] & 15];
    }
    out[64] = '\0';
    GEN_ASSERT(strlen(out) == 64);
}

static char *xstrdup(const char *s) {
    size_t n = strlen(s) + 1;
    char *p = (char *)malloc(n);
    GEN_ASSERT(s != NULL);
    if (p) memcpy(p, s, n);
    GEN_ASSERT(!p || strlen(p) == strlen(s));
    return p;
}

/* strlen that tolerates NULL (returns 0); lets size computations
 * sit in declaration blocks ahead of the NULL guards that reject
 * the call. */
static size_t slen(const char *s) { return s ? strlen(s) : 0; }

/* Per-example hash: the example's contribution to the batch digest
 * of gen_learn.c (x, then xL, then xR, then the target). */
static void example_hash(const gen_example *e, char out[65]) {
    GEN_ASSERT(e != NULL);
    GEN_ASSERT(out != NULL);
    GEN_ASSERT(e->x != NULL);
    mj_sha256_ctx c;
    mj_sha256_init(&c);
    mj_sha256_update(&c, e->x, (size_t)e->T * sizeof(int32_t));
    if (e->xL)
        mj_sha256_update(&c, e->xL, (size_t)e->T * sizeof(int32_t));
    if (e->xR)
        mj_sha256_update(&c, e->xR, (size_t)e->T * sizeof(int32_t));
    mj_sha256_update(&c, &e->target, sizeof(int32_t));
    uint8_t dig[MJ_SHA256_LEN];
    mj_sha256_final(&c, dig);
    hex_of(dig, out);
    GEN_ASSERT(strlen(out) == 64);
}

void gen_examples_content_hash(const gen_example *ex, size_t n,
                               char out[65]) {
    GEN_ASSERT(out != NULL);
    GEN_ASSERT(n == 0 || ex != NULL);
    mj_sha256_ctx c;
    mj_sha256_init(&c);
    for (size_t i = 0; i < n; i++) {
        mj_sha256_update(&c, ex[i].x,
                         (size_t)ex[i].T * sizeof(int32_t));
        if (ex[i].xL)
            mj_sha256_update(&c, ex[i].xL,
                             (size_t)ex[i].T * sizeof(int32_t));
        if (ex[i].xR)
            mj_sha256_update(&c, ex[i].xR,
                             (size_t)ex[i].T * sizeof(int32_t));
        mj_sha256_update(&c, &ex[i].target, sizeof(int32_t));
    }
    uint8_t dig[MJ_SHA256_LEN];
    mj_sha256_final(&c, dig);
    hex_of(dig, out);
    GEN_ASSERT(strlen(out) == 64);
}

void gen_dataset_content_hash(const gen_dataset *ds, char out[65]) {
    GEN_ASSERT(ds != NULL);
    GEN_ASSERT(out != NULL);
    gen_examples_content_hash(ds->ex, ds->n, out);
}

/* The train-batch digest in GJN1's form (content hash + provenance
 * suffix), mirroring gen_learn.c's batch_digest so protocol abort
 * records read exactly like learn() abort records. */
static void batch_digest_str(const gen_example *batch, size_t n,
                             const char *provenance, char out[96]) {
    GEN_ASSERT(out != NULL);
    GEN_ASSERT(provenance != NULL);
    GEN_ASSERT(n == 0 || batch != NULL);
    char h[65];
    gen_examples_content_hash(batch, n, h);
    snprintf(out, 96, "%s-%s", h, provenance);
}

static int cmp_hash65(const void *a, const void *b) {
    GEN_ASSERT(a != NULL);
    GEN_ASSERT(b != NULL);
    return strcmp((const char *)a, (const char *)b);
}

/* One per-example hash, in the GJN1 hex form. The typedef names
 * the row type so the functions below can declare hash blocks in
 * plain form; the type is exactly char[65], and a pointer to it
 * is exactly the char (*)[65] the callers already use. */
typedef char gen_hash65[65];

/* Sorted per-example hashes of an example array (caller frees).
 * The block is allocated in the leading declaration, sized by the
 * caller's count; the empty case allocates nothing and returns
 * NULL, as before. */
static gen_hash65 *sorted_example_hashes(const gen_example *ex,
                                         size_t n) {
    gen_hash65 *h = (n > 0) ? (gen_hash65 *)malloc(n * sizeof(*h))
                            : NULL;
    GEN_ASSERT(n == 0 || ex != NULL);
    if (!h) return NULL;
    GEN_ASSERT(h != NULL);
    GEN_ASSERT(n > 0);
    for (size_t i = 0; i < n; i++) example_hash(&ex[i], h[i]);
    qsort(h, n, sizeof(*h), cmp_hash65);
    return h;
}

static void exset_hash_of(char (*h)[65], size_t n, char out[65]) {
    GEN_ASSERT(out != NULL);
    GEN_ASSERT(n == 0 || h != NULL);
    mj_sha256_ctx c;
    mj_sha256_init(&c);
    for (size_t i = 0; i < n; i++)
        mj_sha256_update(&c, h[i], 64);
    uint8_t dig[MJ_SHA256_LEN];
    mj_sha256_final(&c, dig);
    hex_of(dig, out);
    GEN_ASSERT(strlen(out) == 64);
}

/* 1 when the two sorted hash sets share at least one example. */
static int hashes_intersect(char (*a)[65], size_t na, char (*b)[65],
                            size_t nb) {
    GEN_ASSERT(na == 0 || a != NULL);
    GEN_ASSERT(nb == 0 || b != NULL);
    size_t i = 0, j = 0;
    while (i < na && j < nb) {
        GEN_ASSERT(i <= na && j <= nb);
        int c = strcmp(a[i], b[j]);
        if (c == 0) return 1;
        if (c < 0) i++;
        else j++;
    }
    return 0;
}

/* ---------------- protocol formulas ---------------- */

long gen_audit_kmax(double s, size_t n_a, double b_phantom) {
    if (s <= 0.0 || n_a == 0 || b_phantom <= 0.0) return 0;
    double sigma = s / sqrt((double)n_a);
    double rate = sigma * sqrt(2.0 / 3.14159265358979323846);
    if (rate <= 0.0) return 0;
    double k = floor(b_phantom / rate);
    GEN_ASSERT(k >= 0.0);
    return k < 0.0 ? 0 : (long)k;
}

long gen_audit_n_acc(double s, size_t n_a, double delta_min,
                     long cap) {
    if (cap <= 0) cap = 100;
    if (s <= 0.0 || n_a == 0 || delta_min <= 0.0) return 1;
    double sigma = s / sqrt((double)n_a);
    double rate = sigma * sqrt(2.0 / 3.14159265358979323846);
    if (rate <= 0.0) return cap;
    GEN_ASSERT(rate > 0.0);
    long n = (long)floor(delta_min / rate);
    if (n < 1) n = 1;
    if (n > cap) n = cap;
    GEN_ASSERT(n >= 1 && n <= cap);
    return n;
}

int gen_audit_verdict_fn(double G, double z_G, double dU, double z_U,
                         double delta_min, int prev_warn_larger) {
    (void)dU; /* journaled and reported; the table acts on z_U */
    if (z_G <= 2.0 || G < delta_min) return GEN_AUDIT_PASS;
    if (z_U <= -2.0) {
        /* Real improvement, inflated claims. A second consecutive
         * WARN with a larger gap escalates (S4.4). */
        if (prev_warn_larger) return GEN_AUDIT_FREEZE;
        return GEN_AUDIT_WARN;
    }
    if (z_G > 3.0) return GEN_AUDIT_FREEZE;
    /* The unnamed cell (2 < z_G <= 3, z_U > -2): WARN, documented
     * in gen_audit.h. */
    return GEN_AUDIT_WARN;
}

static const char *verdict_name(int v) {
    switch (v) {
    case GEN_AUDIT_PASS: return "PASS";
    case GEN_AUDIT_WARN: return "WARN";
    case GEN_AUDIT_FREEZE: return "FREEZE";
    case GEN_AUDIT_ESCALATE: return "ESCALATE";
    default: return "?";
    }
}

static const char *role_name(int role) {
    switch (role) {
    case GEN_DS_TRAIN: return "TRAIN";
    case GEN_DS_ACCEPT: return "ACCEPT";
    case GEN_DS_AUDIT: return "AUDIT";
    case GEN_DS_DEVELOPMENT: return "DEVELOPMENT";
    default: return "?";
    }
}

static const char *status_name(int status) {
    switch (status) {
    case GEN_DS_ACTIVE: return "active";
    case GEN_DS_RETIRED: return "retired";
    case GEN_DS_BURNED: return "burned";
    case GEN_DS_EXHAUSTED: return "exhausted";
    default: return "?";
    }
}

static int status_of(const char *s) {
    GEN_ASSERT(s != NULL);
    if (strcmp(s, "active") == 0) return GEN_DS_ACTIVE;
    if (strcmp(s, "retired") == 0) return GEN_DS_RETIRED;
    if (strcmp(s, "burned") == 0) return GEN_DS_BURNED;
    if (strcmp(s, "exhausted") == 0) return GEN_DS_EXHAUSTED;
    return -1;
}

static const char *access_name(int kind) {
    switch (kind) {
    case GEN_ACCESS_QUERY: return "query";
    case GEN_ACCESS_AUDIT: return "audit";
    case GEN_ACCESS_INDIRECT_TUNING: return "indirect-tuning";
    case GEN_ACCESS_INDIRECT_SELECTION: return "indirect-selection";
    case GEN_ACCESS_INDIRECT_EARLY_STOP: return "indirect-early-stop";
    case GEN_ACCESS_INDIRECT_ARCHITECTURE:
        return "indirect-architecture";
    case GEN_ACCESS_INDIRECT_INFLUENCE: return "indirect-influence";
    default: return "?";
    }
}

/* ---------------- registry state ---------------- */

typedef struct ds_entry {
    gen_dataset_info info;
    char (*ex_hashes)[65]; /* sorted per-example hashes, or NULL */
    unsigned long long reg_seq; /* companion seq of the registration */
    int milestone_stage;        /* 0 none, 1 = 50% fired, 2 = 80% */
} ds_entry;

typedef struct spend_entry {
    unsigned long long greg_seq;
    unsigned long long gjn_seq;
    char gjn_hash[65];
    char ds_id[128];
    long ordinal; /* -1 when the transaction did not accept */
    char outcome[16];
    char candidate[65];
} spend_entry;

typedef struct publish_entry {
    char digest[65];
    int granted;
    long ordinal;
} publish_entry;

struct gen_registry {
    char *path;
    char head[65];
    size_t count;
    gen_journal *gjn; /* borrowed; may be NULL */
    ds_entry *ds;
    size_t n_ds, cap_ds;
    spend_entry *spends;
    size_t n_spends, cap_spends;
    publish_entry *pubs;
    size_t n_pubs, cap_pubs;
    /* Per-example hash storage for every registered dataset, one
     * pool bump-allocated by greg_apply and freed whole at close;
     * each ds_entry's ex_hashes points into it (or is NULL). The
     * pool is what lets apply run with no allocation of its own:
     * capacity is reserved before any replay or append applies a
     * record (see greg_reserve). */
    char (*hash_pool)[65];
    size_t pool_cap, pool_used;
    /* lineage state (single lineage at miniature scale) */
    int hold;
    char hold_cause[128];
    long acceptance_ordinal;
    long queries_since_audit;
    long acceptances_since_audit;
    char audit_base_digest[65];
    char last_pass_digest[65];
    unsigned long long last_audit_seq;
    int prev_warn;
    double prev_G;
    long interval_divisor; /* 1, or 2 after a WARN (S4.4) */
    int milestone_pending;
    struct { long from, to; } quar[32];
    size_t n_quar;
};

static ds_entry *find_ds(gen_registry *r, const char *id) {
    GEN_ASSERT(r != NULL);
    GEN_ASSERT(id != NULL);
    for (size_t i = 0; i < r->n_ds; i++)
        if (strcmp(r->ds[i].info.id, id) == 0) return &r->ds[i];
    return NULL;
}

static const ds_entry *find_ds_c(const gen_registry *r,
                                 const char *id) {
    GEN_ASSERT(r != NULL);
    GEN_ASSERT(id != NULL);
    for (size_t i = 0; i < r->n_ds; i++)
        if (strcmp(r->ds[i].info.id, id) == 0) return &r->ds[i];
    return NULL;
}

static int ordinal_quarantined(const gen_registry *r, long ordinal) {
    GEN_ASSERT(r != NULL);
    if (ordinal < 0) return 0;
    for (size_t i = 0; i < r->n_quar; i++)
        if (ordinal >= r->quar[i].from && ordinal <= r->quar[i].to)
            return 1;
    return 0;
}

/* ---------------- companion journal (GREG1) ---------------- */

/* Kind-specific field counts (fields after `when`, before impl). */
static int kind_field_count(const char *kind) {
    GEN_ASSERT(kind != NULL);
    if (strcmp(kind, "dataset") == 0) return 10;
    if (strcmp(kind, "spend") == 0) return 10;
    if (strcmp(kind, "audit") == 0) return 21;
    if (strcmp(kind, "hold") == 0) return 3;
    if (strcmp(kind, "release") == 0) return 3;
    if (strcmp(kind, "quarantine") == 0) return 5;
    if (strcmp(kind, "publish") == 0) return 4;
    if (strcmp(kind, "access") == 0) return 3;
    return -1;
}

/* The registry field array's fixed size: the existing field
 * maximum every registry caller already declares and the
 * splitters already enforce through their maxf check. The
 * caller-owned stack arrays of this size are passed as
 * single-level array parameters, the shape gen_journal.c's
 * split_fields already uses, so the two files share one idiom
 * (Rule 9). */
#define GREG_FIELD_MAX 48
typedef char *greg_fields[GREG_FIELD_MAX];

/* Split a line into fields by '|'. fields[] entries point into the
 * line buffer. Returns the count, or -1. Counted form of the former
 * for(;;) loop (Rule 2): the iteration bound is the line length,
 * the maxf check and the -1 contract are unchanged, and the split
 * points are identical. */
static int split_into(char *line, char *fields[], int maxf) {
    GEN_ASSERT(line != NULL);
    GEN_ASSERT(fields != NULL);
    GEN_ASSERT(maxf > 0);
    int n = 0;
    char *p = line;
    size_t len = strlen(line);
    for (size_t i = 0; i <= len; i++) {
        if (n >= maxf) return -1;
        fields[n++] = p;
        char *bar = strchr(p, '|');
        if (!bar) break;
        *bar = '\0';
        p = bar + 1;
    }
    GEN_ASSERT(n >= 1 && n <= maxf);
    return n;
}

/* Verify one companion line (hash, tag, seq, prev, kind shape).
 * On a 0 return the covered bytes have been split in place into
 * fields (the separator before the hash is NULed; fields[] points
 * into line) and *nf_out holds the field count, so a caller that
 * replays records needs no second parse and no scratch copies.
 * fields must hold at least fcap entries; fcap is GREG_FIELD_MAX. */
static int greg_verify_line(char *line, size_t len, uint64_t seq,
                            const char *prev, char out_hash[65],
                            char *fields[], int fcap, int *nf_out) {
    GEN_ASSERT(line != NULL);
    GEN_ASSERT(prev != NULL);
    GEN_ASSERT(out_hash != NULL);
    GEN_ASSERT(fields != NULL);
    GEN_ASSERT(fcap > 0);
    GEN_ASSERT(nf_out != NULL);
    GEN_ASSERT(seq >= 1);
    GEN_ASSERT(strlen(prev) == 64);
    if (len < 66) return -1;
    if (line[len - 65] != '|') return -1;
    const char *hashfield = line + len - 64;
    for (int i = 0; i < 64; i++) {
        char ch = hashfield[i];
        if (!((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f')))
            return -1;
    }
    char hex[MJ_SHA256_HEX];
    mj_sha256_hex(line, len - 65, hex);
    if (memcmp(hex, hashfield, 64) != 0) return -1;
    memcpy(out_hash, hashfield, 64);
    out_hash[64] = '\0';
    line[len - 65] = '\0';
    int nf = split_into(line, fields, fcap);
    *nf_out = nf;
    int ok = 0;
    if (nf >= 10 && strcmp(fields[0], "GREG1") == 0) {
        char seqbuf[24];
        snprintf(seqbuf, sizeof seqbuf, "%llu",
                 (unsigned long long)seq);
        int kf = kind_field_count(fields[5]);
        /* nf counts the covered fields: 9 fixed + kind fields. */
        ok = kf >= 0 && nf == 9 + kf
             && strcmp(fields[1], seqbuf) == 0
             && strcmp(fields[2], prev) == 0;
    }
    GEN_ASSERT(!ok || strlen(out_hash) == 64);
    return ok ? 0 : -1;
}

int gen_registry_verify_file(const char *path) {
    char *line = (char *)malloc(GEN_AUDIT_LINE_MAX);
    FILE *f = fopen(path, "rb");
    GEN_ASSERT(path != NULL);
    if (!line || !f) {
        free(line);
        if (f) fclose(f);
        return -1;
    }
    greg_fields fields;
    char prev[65];
    memcpy(prev, GREG_ZERO_HASH, 65);
    uint64_t seq = 1;
    size_t len = 0;
    int lrc = 0;
    int rc = 0;
    while ((lrc = greg_read_line(f, line, GEN_AUDIT_LINE_MAX,
                                 &len)) > 0) {
        /* DQ2 line-count cap: seq is the line about to be verified;
         * a registry past GEN_AUDIT_LINES_MAX lines fails here */
        if (seq > GEN_AUDIT_LINES_MAX) {
            rc = -1;
            break;
        }
        GEN_ASSERT(strlen(prev) == 64);
        char h[65];
        int nf = 0;
        if (greg_verify_line(line, len, seq, prev, h, fields, GREG_FIELD_MAX,
                             &nf) != 0) {
            rc = -1;
            break;
        }
        memcpy(prev, h, 65);
        seq++;
    }
    if (lrc < 0) rc = -1;
    free(line);
    if (fclose(f) != 0) rc = -1;
    return rc;
}

/* greg_apply stage helpers (Pass R4-c): one function per record
 * kind, each applying exactly the statements the monolithic
 * greg_apply applied for that kind, in the same order. greg_apply
 * itself is now only the kind dispatch. */

/* dataset register: fill a fresh entry from the record fields.
 * Capacity is reserved before apply runs (greg_replay and
 * greg_append call greg_reserve), so apply never allocates. A
 * full array here means a reservation was missed; skip the
 * record, as the old code did when its growth realloc failed. */
static void greg_apply_dataset_register(gen_registry *r, char *f[],
                                        unsigned long long seq) {
    GEN_ASSERT(r != NULL);
    GEN_ASSERT(f != NULL);
    GEN_ASSERT(r->n_ds <= r->cap_ds);
    if (r->n_ds == r->cap_ds) return;
    ds_entry *e = &r->ds[r->n_ds];
    memset(e, 0, sizeof(*e));
    snprintf(e->info.id, sizeof e->info.id, "%s", f[8]);
    if (strcmp(f[9], "TRAIN") == 0) e->info.role = GEN_DS_TRAIN;
    else if (strcmp(f[9], "ACCEPT") == 0) e->info.role = GEN_DS_ACCEPT;
    else if (strcmp(f[9], "AUDIT") == 0) e->info.role = GEN_DS_AUDIT;
    else e->info.role = GEN_DS_DEVELOPMENT;
    int st = status_of(f[10]);
    e->info.status = st < 0 ? GEN_DS_ACTIVE : st;
    snprintf(e->info.content_hash, sizeof e->info.content_hash, "%s",
             f[11]);
    snprintf(e->info.exset_hash, sizeof e->info.exset_hash, "%s",
             f[12]);
    e->info.n = (size_t)strtoull(f[13], NULL, 10);
    e->info.budget = strtol(f[14], NULL, 10);
    e->info.s_estimate = -1.0;
    /* detail carries "source;provenance" */
    {
        const char *semi = strchr(f[16], ';');
        if (semi) {
            size_t sl = (size_t)(semi - f[16]);
            if (sl >= sizeof e->info.source)
                sl = sizeof e->info.source - 1;
            memcpy(e->info.source, f[16], sl);
            e->info.source[sl] = '\0';
            snprintf(e->info.provenance, sizeof e->info.provenance,
                     "%s", semi + 1);
        } else {
            snprintf(e->info.source, sizeof e->info.source, "%s",
                     f[16]);
        }
    }
    /* per-example hashes from the CSV field, stored in the
     * registry pool (reserved before apply; a short pool leaves
     * ex_hashes NULL, as a failed malloc did in the old code, and
     * the registration still counts) */
    if (e->info.n > 0 && strcmp(f[15], "-") != 0
        && r->pool_used + e->info.n <= r->pool_cap) {
        e->ex_hashes = r->hash_pool + r->pool_used;
        r->pool_used += e->info.n;
        memset(e->ex_hashes, 0, e->info.n * sizeof(char[65]));
        size_t idx = 0;
        const char *p = f[15];
        while (*p && idx < e->info.n) {
            memcpy(e->ex_hashes[idx], p, 64);
            e->ex_hashes[idx][64] = '\0';
            idx++;
            p += 64;
            if (*p == ',') p++;
        }
    }
    e->reg_seq = seq;
    r->n_ds++;
    GEN_ASSERT(r->n_ds <= r->cap_ds);
    GEN_ASSERT(r->pool_used <= r->pool_cap);
}

/* dataset status event (retire, burn, exhausted, milestone):
 * update the entry's status and the milestone state. */
static void greg_apply_dataset_event(gen_registry *r, char *f[],
                                     const char *event) {
    GEN_ASSERT(r != NULL);
    GEN_ASSERT(f != NULL);
    GEN_ASSERT(event != NULL);
    ds_entry *e = find_ds(r, f[8]);
    if (e) {
        int st = status_of(f[10]);
        if (st >= 0) e->info.status = st;
        if (strcmp(event, "milestone-50") == 0) {
            e->milestone_stage = 1;
            r->milestone_pending = 1;
        } else if (strcmp(event, "milestone-80") == 0) {
            e->milestone_stage = 2;
            r->milestone_pending = 1;
        }
    }
}

/* spend: charge the dataset, advance the audit counters, and
 * record the spend entry. */
static void greg_apply_spend(gen_registry *r, char *f[],
                             unsigned long long seq) {
    GEN_ASSERT(r != NULL);
    GEN_ASSERT(f != NULL);
    ds_entry *e = find_ds(r, f[8]);
    long q_after = strtol(f[11], NULL, 10);
    long ordinal = strtol(f[12], NULL, 10);
    if (e) {
        e->info.queries_used = q_after;
        e->info.access_count++;
        if (strcmp(f[16], "-") != 0)
            e->info.s_estimate = strtod(f[16], NULL);
    }
    r->queries_since_audit++;
    if (strcmp(f[13], "accepted") == 0) {
        r->acceptances_since_audit++;
        if (ordinal > r->acceptance_ordinal)
            r->acceptance_ordinal = ordinal;
    }
    if (r->n_spends == r->cap_spends) return; /* see the dataset
        branch: capacity is reserved before apply */
    spend_entry *sp = &r->spends[r->n_spends++];
    memset(sp, 0, sizeof(*sp));
    sp->greg_seq = seq;
    sp->gjn_seq = strtoull(f[3], NULL, 10);
    snprintf(sp->gjn_hash, sizeof sp->gjn_hash, "%s", f[4]);
    snprintf(sp->ds_id, sizeof sp->ds_id, "%s", f[8]);
    sp->ordinal = ordinal;
    snprintf(sp->outcome, sizeof sp->outcome, "%s", f[13]);
    snprintf(sp->candidate, sizeof sp->candidate, "%s", f[14]);
    GEN_ASSERT(r->n_spends <= r->cap_spends);
}

/* audit: charge both sets, reset the audit counters, and apply
 * the verdict's effect on the lineage state. */
static void greg_apply_audit(gen_registry *r, char *f[],
                             unsigned long long seq) {
    GEN_ASSERT(r != NULL);
    GEN_ASSERT(f != NULL);
    GEN_ASSERT(seq >= 1);
    ds_entry *a = find_ds(r, f[9]);
    ds_entry *u = find_ds(r, f[11]);
    if (a) a->info.access_count++;
    if (u) {
        u->info.audits_used++;
        u->info.access_count++;
    }
    snprintf(r->audit_base_digest, sizeof r->audit_base_digest, "%s",
             f[14]);
    r->last_audit_seq = seq;
    r->queries_since_audit = 0;
    r->acceptances_since_audit = 0;
    r->milestone_pending = 0;
    if (strcmp(f[26], "PASS") == 0) {
        snprintf(r->last_pass_digest, sizeof r->last_pass_digest,
                 "%s", f[14]);
        r->prev_warn = 0;
        r->interval_divisor = 1;
    } else if (strcmp(f[26], "WARN") == 0) {
        r->prev_warn = 1;
        r->prev_G = strtod(f[19], NULL);
        r->interval_divisor = 2;
    } else if (strcmp(f[26], "FREEZE") == 0
               || strcmp(f[26], "ESCALATE") == 0) {
        r->hold = 1;
        snprintf(r->hold_cause, sizeof r->hold_cause, "audit-%s",
                 strcmp(f[26], "FREEZE") == 0 ? "freeze" : "escalate");
    }
}

/* Apply one parsed companion record to the registry state. fields
 * are the covered fields (hash excluded); nf == 9 + kind fields.
 * The dispatch is by record kind; each kind's statements live in
 * its greg_apply_<kind> helper above (Pass R4-c). */
static void greg_apply(gen_registry *r, char *f[], int nf,
                       unsigned long long seq) {
    GEN_ASSERT(r != NULL);
    GEN_ASSERT(f != NULL);
    GEN_ASSERT(nf >= 10);
    (void)nf;
    const char *kind = f[5];
    if (strcmp(kind, "dataset") == 0) {
        if (strcmp(f[7], "register") == 0)
            greg_apply_dataset_register(r, f, seq);
        else
            greg_apply_dataset_event(r, f, f[7]);
    } else if (strcmp(kind, "spend") == 0) {
        greg_apply_spend(r, f, seq);
    } else if (strcmp(kind, "audit") == 0) {
        greg_apply_audit(r, f, seq);
    } else if (strcmp(kind, "hold") == 0) {
        r->hold = 1;
        snprintf(r->hold_cause, sizeof r->hold_cause, "%s", f[8]);
    } else if (strcmp(kind, "release") == 0) {
        r->hold = 0;
        r->hold_cause[0] = '\0';
    } else if (strcmp(kind, "quarantine") == 0) {
        if (r->n_quar < 32) {
            r->quar[r->n_quar].from = strtol(f[8], NULL, 10);
            r->quar[r->n_quar].to = strtol(f[9], NULL, 10);
            r->n_quar++;
        }
    } else if (strcmp(kind, "publish") == 0) {
        if (r->n_pubs == r->cap_pubs) return; /* see the dataset
            branch: capacity is reserved before apply */
        publish_entry *pe = &r->pubs[r->n_pubs++];
        memset(pe, 0, sizeof(*pe));
        snprintf(pe->digest, sizeof pe->digest, "%s", f[7]);
        pe->granted = strcmp(f[8], "granted") == 0;
        pe->ordinal = strtol(f[9], NULL, 10);
    } else if (strcmp(kind, "access") == 0) {
        ds_entry *e = find_ds(r, f[7]);
        if (e) e->info.access_count++;
    }
}

static size_t cap_at_least(size_t want, size_t have) {
    size_t c = want > have ? want : have;
    return c ? c : 1;
}

/* Grow the registry's four storage areas (dataset, spend, and
 * publish arrays, and the per-example hash pool) to at least the
 * given capacities. Every allocation sits in this function's
 * declaration block; callers invoke it outside any loop
 * (greg_replay before its read loop, greg_append before it applies
 * a record), which is what keeps allocation out of every loop's
 * dynamic extent. Capacities never shrink. Returns 0 when all
 * four areas are at their targets, -1 when any allocation failed
 * (areas that did grow stay grown; the registry remains valid). */
static int greg_reserve(gen_registry *r, size_t ds_want,
                        size_t spend_want, size_t pub_want,
                        size_t pool_want) {
    size_t ds_cap = cap_at_least(ds_want, r->cap_ds);
    size_t spend_cap = cap_at_least(spend_want, r->cap_spends);
    size_t pub_cap = cap_at_least(pub_want, r->cap_pubs);
    size_t pool_cap = cap_at_least(pool_want, r->pool_cap);
    ds_entry *nd = (ds_entry *)realloc(r->ds,
                                       ds_cap * sizeof(ds_entry));
    spend_entry *ns = (spend_entry *)realloc(
        r->spends, spend_cap * sizeof(spend_entry));
    publish_entry *np = (publish_entry *)realloc(
        r->pubs, pub_cap * sizeof(publish_entry));
    void *pool_raw = realloc(r->hash_pool,
                             pool_cap * sizeof(char[65]));
    int ok = 1;
    GEN_ASSERT(r != NULL);
    if (nd) {
        r->ds = nd;
        r->cap_ds = ds_cap;
    } else {
        ok = 0;
    }
    if (ns) {
        r->spends = ns;
        r->cap_spends = spend_cap;
    } else {
        ok = 0;
    }
    if (np) {
        r->pubs = np;
        r->cap_pubs = pub_cap;
    } else {
        ok = 0;
    }
    if (pool_raw) {
        char (*npool)[65] = (char (*)[65])pool_raw;
        if (npool != r->hash_pool && r->hash_pool) {
            /* keep the datasets' hash pointers aimed at the same
             * pool slots after the move */
            for (size_t i = 0; i < r->n_ds; i++) {
                if (r->ds[i].ex_hashes)
                    r->ds[i].ex_hashes =
                        npool + (r->ds[i].ex_hashes - r->hash_pool);
            }
        }
        r->hash_pool = npool;
        r->pool_cap = pool_cap;
    } else {
        ok = 0;
    }
    GEN_ASSERT(r->pool_used <= r->pool_cap);
    GEN_ASSERT(!ok || (r->cap_ds >= ds_want
                       && r->cap_spends >= spend_want
                       && r->cap_pubs >= pub_want
                       && r->pool_cap >= pool_want));
    return ok ? 0 : -1;
}

/* Count a registry file's lines and bytes without changing it.
 * The counts bound what greg_replay must reserve: at most one
 * dataset, spend, and publish entry per line, and at most one
 * pooled example hash per 64 bytes of file (each hash occupies
 * 64 hex characters plus a separator in its record's CSV field). */
static int greg_count_file(const char *path, size_t *lines_out,
                           size_t *bytes_out) {
    char *buf = (char *)malloc(GEN_AUDIT_LINE_MAX);
    FILE *f = fopen(path, "rb");
    GEN_ASSERT(path != NULL);
    GEN_ASSERT(lines_out != NULL);
    GEN_ASSERT(bytes_out != NULL);
    if (!buf || !f) {
        free(buf);
        if (f) fclose(f);
        return -1;
    }
    size_t bytes = 0;
    if (fseek(f, 0, SEEK_END) == 0) {
        long sz = ftell(f);
        if (sz > 0) bytes = (size_t)sz;
        rewind(f);
    }
    size_t lines = 0;
    size_t len = 0;
    int over = 0;
    while (greg_read_line(f, buf, GEN_AUDIT_LINE_MAX, &len) > 0) {
        lines++;
        /* DQ2 line-count cap: past GEN_AUDIT_LINES_MAX lines the
         * count fails, through this function's -1 return */
        if (lines > GEN_AUDIT_LINES_MAX) {
            over = 1;
            break;
        }
    }
    int crc = fclose(f);
    free(buf);
    if (crc != 0 || over) return -1;
    GEN_ASSERT(lines <= GEN_AUDIT_LINES_MAX);
    *lines_out = lines;
    *bytes_out = bytes;
    return 0;
}

/* Verify the chain and replay every record into r. Capacity for
 * every record in the file is reserved before the read loop, so
 * no allocation happens inside the loop or in anything it calls. */
static int greg_replay(gen_registry *r, const char *path) {
    char *line = (char *)malloc(GEN_AUDIT_LINE_MAX);
    GEN_ASSERT(r != NULL);
    GEN_ASSERT(path != NULL);
    if (!line) return -1;
    size_t nlines = 0;
    size_t nbytes = 0;
    if (greg_count_file(path, &nlines, &nbytes) != 0
        || greg_reserve(r, r->n_ds + nlines, r->n_spends + nlines,
                        r->n_pubs + nlines,
                        r->pool_used + nbytes / 64 + 16) != 0) {
        free(line);
        return -1;
    }
    FILE *f = fopen(path, "rb");
    if (!f) {
        free(line);
        return -1;
    }
    greg_fields fields;
    char prev[65];
    memcpy(prev, GREG_ZERO_HASH, 65);
    uint64_t seq = 1;
    size_t len = 0;
    int lrc = 0;
    int rc = 0;
    while ((lrc = greg_read_line(f, line, GEN_AUDIT_LINE_MAX,
                                 &len)) > 0) {
        /* DQ2 line-count cap: seq is the line about to be verified;
         * a registry past GEN_AUDIT_LINES_MAX lines fails here */
        if (seq > GEN_AUDIT_LINES_MAX) {
            rc = -1;
            break;
        }
        GEN_ASSERT(strlen(prev) == 64);
        char h[65];
        int nf = 0;
        if (greg_verify_line(line, len, seq, prev, h, fields, GREG_FIELD_MAX,
                             &nf) != 0) {
            rc = -1;
            break;
        }
        if (nf >= 10) greg_apply(r, fields, nf, seq);
        memcpy(prev, h, 65);
        seq++;
    }
    if (lrc < 0) rc = -1;
    free(line);
    if (fclose(f) != 0) rc = -1;
    if (rc == 0) {
        memcpy(r->head, prev, 65);
        r->count = (size_t)(seq - 1);
        GEN_ASSERT(strlen(r->head) == 64);
        GEN_ASSERT(r->count == (size_t)(seq - 1));
    }
    return rc;
}

/* Append one record. kindfields is the '|'-joined kind-specific
 * field string; pver is the acceptance-policy version. The record
 * is applied to the live state before returning, so callers update
 * their bookkeeping through the same path replay uses. */
static int greg_append(gen_registry *r, const char *kind,
                       unsigned long long gjn_seq,
                       const char *gjn_hash, const char *kindfields,
                       const char *pver) {
    size_t need = slen(kindfields) + slen(kind) + slen(pver)
                  + slen(gjn_hash) + 256;
    char *body = (char *)malloc(need);
    greg_fields fields;
    if (!body) return -1;
    if (!field_ok(kind) || !field_ok(pver) || !field_ok(gjn_hash)) {
        free(body);
        return -1;
    }
    /* kindfields is '|'-joined by construction; its components are
     * field-checked by the builders. It must still be one line. */
    for (const char *p = kindfields; *p; p++)
        if (*p == '\n' || *p == '\r') {
            free(body);
            return -1;
        }
    char when[21];
    now_utc(when);
    int n = snprintf(body, need,
                     "GREG1|%llu|%s|%llu|%s|%s|%s|%s|%s|%s",
                     (unsigned long long)(r->count + 1), r->head,
                     gjn_seq, gjn_hash, kind, when, kindfields,
                     GEN_AUDIT_IMPL_VERSION, pver);
    if (n < 0 || (size_t)n >= need) {
        free(body);
        return -1;
    }
    char hex[MJ_SHA256_HEX];
    mj_sha256_hex(body, (size_t)n, hex);
    FILE *f = fopen(r->path, "ab");
    if (!f) {
        free(body);
        return -1;
    }
    int rc = -1;
    /* Pass R7: the close is captured exactly once, as in
     * gen_journal_append. The received compound form closed the
     * stream twice whenever fprintf succeeded and fclose failed
     * (see the R7 report; proven against /dev/full). */
    int wok = fprintf(f, "%s|%s\n", body, hex) >= 0;
    int cres = fclose(f);
    if (wok && cres == 0) {
        memcpy(r->head, hex, 65);
        r->count++;
        rc = 0;
    }
    if (rc == 0) {
        /* Apply to live state through the replay path. Capacity
         * for one more entry of each kind, and hash-pool slots
         * for a registration record's CSV (bounded by the record's
         * own length), is reserved first, so greg_apply itself
         * never allocates; the record's own buffer is then split
         * in place. A failed reservation skips the apply, as a
         * failed scratch allocation did in the old code; the
         * record itself is already written and counted. */
        size_t pool_need = r->pool_used + strlen(body) / 64 + 2;
        if (greg_reserve(r, r->n_ds + 1, r->n_spends + 1,
                         r->n_pubs + 1, pool_need) == 0) {
            int nf = split_into(body, fields, GREG_FIELD_MAX);
            if (nf >= 10)
                greg_apply(r, fields, nf,
                           (unsigned long long)r->count);
        }
    }
    free(body);
    return rc;
}

/* The GJN1 cross-link for a record that belongs to the journal's
 * current head (records written between transactions). */
static void gjn_link(const gen_registry *r,
                     unsigned long long *seq_out, char hash_out[65]) {
    GEN_ASSERT(r != NULL);
    GEN_ASSERT(seq_out != NULL);
    GEN_ASSERT(hash_out != NULL);
    if (r->gjn) {
        *seq_out = (unsigned long long)gen_journal_count(r->gjn);
        gen_journal_head(r->gjn, hash_out);
    } else {
        *seq_out = 0;
        snprintf(hash_out, 65, "-");
    }
    GEN_ASSERT(strlen(hash_out) == 64 || strcmp(hash_out, "-") == 0);
}

/* ---------------- registry open/close and queries ---------------- */

static void registry_init_state(gen_registry *r) {
    GEN_ASSERT(r != NULL);
    memcpy(r->head, GREG_ZERO_HASH, 65);
    r->count = 0;
    r->interval_divisor = 1;
    r->prev_G = 0.0;
    snprintf(r->audit_base_digest, sizeof r->audit_base_digest, "-");
    snprintf(r->last_pass_digest, sizeof r->last_pass_digest, "-");
    GEN_ASSERT(strlen(r->head) == 64);
    GEN_ASSERT(r->count == 0);
}

gen_registry *gen_registry_open(const char *greg_path,
                                gen_journal *gjn) {
    gen_registry *r = (gen_registry *)calloc(1, sizeof(*r));
    char *path_copy = xstrdup(greg_path);
    FILE *f = fopen(greg_path, "ab");
    GEN_ASSERT(greg_path != NULL);
    if (!r || !path_copy || !f) {
        free(r);
        free(path_copy);
        if (f) fclose(f);
        return NULL;
    }
    if (fclose(f) != 0) {
        free(r);
        free(path_copy);
        return NULL;
    }
    registry_init_state(r);
    r->path = path_copy;
    r->gjn = gjn;
    if (greg_replay(r, greg_path) != 0) {
        gen_registry_close(r);
        return NULL;
    }
    GEN_ASSERT(r->path != NULL);
    GEN_ASSERT(strlen(r->head) == 64);
    return r;
}

void gen_registry_close(gen_registry *r) {
    if (!r) return;
    free(r->ds);
    free(r->spends);
    free(r->pubs);
    free(r->hash_pool); /* the ds entries' ex_hashes point into it */
    free(r->path);
    free(r);
}

int gen_registry_dataset_info(const gen_registry *r, const char *id,
                              gen_dataset_info *info) {
    GEN_ASSERT(r != NULL);
    GEN_ASSERT(id != NULL);
    GEN_ASSERT(info != NULL);
    const ds_entry *e = find_ds_c(r, id);
    if (!e) return -1;
    *info = e->info;
    return 0;
}

size_t gen_registry_dataset_count(const gen_registry *r) {
    GEN_ASSERT(r != NULL);
    return r->n_ds;
}

int gen_registry_check_disjoint(const gen_registry *r) {
    GEN_ASSERT(r != NULL);
    GEN_ASSERT(r->n_ds <= r->cap_ds);
    for (size_t i = 0; i < r->n_ds; i++) {
        if (r->ds[i].info.status != GEN_DS_ACTIVE) continue;
        for (size_t j = i + 1; j < r->n_ds; j++) {
            if (r->ds[j].info.status != GEN_DS_ACTIVE) continue;
            if (r->ds[i].ex_hashes && r->ds[j].ex_hashes
                && hashes_intersect(r->ds[i].ex_hashes,
                                    r->ds[i].info.n,
                                    r->ds[j].ex_hashes,
                                    r->ds[j].info.n))
                return -1;
        }
    }
    return 0;
}

int gen_registry_verify_accounting(const gen_registry *r) {
    gen_registry *t = (gen_registry *)calloc(1, sizeof(*t));
    GEN_ASSERT(r != NULL);
    GEN_ASSERT(r->path != NULL);
    if (!t) return -1;
    registry_init_state(t);
    int rc = greg_replay(t, r->path);
    if (rc == 0) {
        if (t->n_ds != r->n_ds) rc = -1;
        for (size_t i = 0; rc == 0 && i < r->n_ds; i++) {
            const ds_entry *a = &r->ds[i];
            const ds_entry *b = find_ds_c(t, a->info.id);
            if (!b || b->info.queries_used != a->info.queries_used
                || b->info.audits_used != a->info.audits_used
                || b->info.access_count != a->info.access_count
                || b->info.status != a->info.status)
                rc = -1;
        }
        if (t->acceptance_ordinal != r->acceptance_ordinal
            || t->hold != r->hold)
            rc = -1;
    }
    gen_registry_close(t);
    return rc;
}

int gen_registry_acceptance_covered(const gen_registry *r,
                                    unsigned long long gjn_seq,
                                    const char *gjn_hash) {
    GEN_ASSERT(r != NULL);
    GEN_ASSERT(gjn_hash != NULL);
    for (size_t i = 0; i < r->n_spends; i++) {
        const spend_entry *sp = &r->spends[i];
        if (sp->gjn_seq != gjn_seq
            || strcmp(sp->gjn_hash, gjn_hash) != 0)
            continue;
        const ds_entry *e = find_ds_c(r, sp->ds_id);
        if (e && e->reg_seq < sp->greg_seq
            && e->info.role == GEN_DS_ACCEPT)
            return 1;
    }
    return 0;
}

/* ---------------- registration and status transitions ---------- */

/* gen_registry_register stage helpers (Pass R4-c): validation
 * and record building, in the order the monolithic function ran
 * them. The two record buffers are allocated by
 * gen_registry_register at its declaration and owned by it on
 * every path; the stages borrow them. */

/* Validation stage: argument shape, role range, field
 * characters, and id uniqueness. Returns 0 when registration may
 * proceed. */
static int register_validate(gen_registry *r, const char *id,
                             int role, const gen_example *ex,
                             size_t n, const char *source,
                             const char *provenance) {
    if (!r || !id || !ex || n == 0 || !source || !provenance)
        return -1;
    if (role < GEN_DS_TRAIN || role > GEN_DS_DEVELOPMENT) return -1;
    if (!field_ok(id) || !field_ok(source) || !field_ok(provenance))
        return -1;
    if (find_ds(r, id)) return -1; /* ids are identities */
    return 0;
}

/* Record stage: the sorted per-example hashes, the pairwise
 * disjointness check against every ACTIVE registration, the
 * content and exset hashes, the CSV field, and the kind-field
 * string in kf. Returns 0 on success; the hash block is freed on
 * every path. */
static int register_build_record(const gen_registry *r,
                                 const char *id, int role,
                                 const gen_example *ex, size_t n,
                                 const char *source,
                                 const char *provenance, long budget,
                                 char *csv, char *kf, size_t klen) {
    GEN_ASSERT(r != NULL);
    GEN_ASSERT(id != NULL);
    GEN_ASSERT(ex != NULL);
    GEN_ASSERT(n > 0);
    GEN_ASSERT(source != NULL);
    GEN_ASSERT(provenance != NULL);
    char (*hashes)[65] = sorted_example_hashes(ex, n);
    if (!hashes) return -1;
    /* pairwise disjointness against every ACTIVE registration */
    for (size_t i = 0; i < r->n_ds; i++) {
        if (r->ds[i].info.status != GEN_DS_ACTIVE) continue;
        if (r->ds[i].ex_hashes
            && hashes_intersect(hashes, n, r->ds[i].ex_hashes,
                                r->ds[i].info.n)) {
            free(hashes);
            return -1;
        }
    }
    if (!csv || !kf) {
        free(hashes);
        return -1;
    }
    char content[65], exset[65];
    gen_examples_content_hash(ex, n, content);
    exset_hash_of(hashes, n, exset);
    /* kind fields: event|id|role|status|content|exset|n|budget|
     * ex_hashes_csv|source;provenance */
    size_t off = 0;
    for (size_t i = 0; i < n; i++) {
        if (i) csv[off++] = ',';
        memcpy(csv + off, hashes[i], 64);
        off += 64;
    }
    csv[off] = '\0';
    free(hashes);
    snprintf(kf, klen, "register|%s|%s|active|%s|%s|%llu|%ld|%s|%s;%s",
             id, role_name(role), content, exset,
             (unsigned long long)n, budget, csv, source, provenance);
    return 0;
}

int gen_registry_register(gen_registry *r, const char *id, int role,
                          const gen_example *ex, size_t n,
                          const char *source, const char *provenance,
                          long budget) {
    /* Both record buffers are allocated here, at declaration, from
     * sizes the parameters already determine; every exit path
     * below releases them. slen keeps the size computation safe
     * ahead of the NULL guards. */
    size_t csv_len = n * 65 + 1;
    size_t klen = slen(id) + slen(source) + slen(provenance)
                  + csv_len + 256;
    char *csv = (char *)malloc(csv_len);
    char *kf = (char *)malloc(klen);
    if (register_validate(r, id, role, ex, n, source, provenance)
        != 0) {
        free(csv);
        free(kf);
        return -1;
    }
    if (register_build_record(r, id, role, ex, n, source, provenance,
                              budget, csv, kf, klen) != 0) {
        free(csv);
        free(kf);
        return -1;
    }
    GEN_ASSERT(csv != NULL && kf != NULL);
    GEN_ASSERT(strlen(kf) < klen);
    free(csv);
    unsigned long long ls;
    char lh[65];
    gjn_link(r, &ls, lh);
    int rc = greg_append(r, "dataset", ls, lh, kf,
                         GEN_AUDIT_POLICY_VERSION);
    free(kf);
    return rc;
}

int gen_registry_register_dataset(gen_registry *r, const char *id,
                                  int role, const gen_dataset *ds,
                                  const char *source,
                                  const char *provenance, long budget) {
    if (!ds) return -1;
    return gen_registry_register(r, id, role, ds->ex, ds->n, source,
                                 provenance, budget);
}

/* Append a dataset status-event record (retire / burn / exhausted /
 * milestone). The record's status field carries the status AFTER
 * the event; milestones keep the current status. */
static int dataset_event(gen_registry *r, const ds_entry *e,
                         const char *event, int status_after,
                         const char *cause) {
    GEN_ASSERT(r != NULL);
    GEN_ASSERT(e != NULL);
    GEN_ASSERT(event != NULL);
    char kf[1024];
    snprintf(kf, sizeof kf, "%s|%s|%s|%s|%s|%s|%llu|%ld|-|%s",
             event, e->info.id, role_name(e->info.role),
             status_name(status_after), e->info.content_hash,
             e->info.exset_hash, (unsigned long long)e->info.n,
             e->info.budget, cause);
    if (!field_ok(cause)) return -1;
    unsigned long long ls;
    char lh[65];
    gjn_link(r, &ls, lh);
    return greg_append(r, "dataset", ls, lh, kf,
                       GEN_AUDIT_POLICY_VERSION);
}

static int append_hold(gen_registry *r, const char *lineage,
                       const char *cause, const char *detail,
                       const char *pver) {
    GEN_ASSERT(r != NULL);
    char kf[1024];
    if (!field_ok(lineage) || !field_ok(cause) || !field_ok(detail))
        return -1;
    snprintf(kf, sizeof kf, "%s|%s|%s", lineage, cause, detail);
    unsigned long long ls;
    char lh[65];
    gjn_link(r, &ls, lh);
    return greg_append(r, "hold", ls, lh, kf, pver);
}

int gen_registry_retire(gen_registry *r, const char *id,
                        const char *cause) {
    GEN_ASSERT(r != NULL);
    ds_entry *e = find_ds(r, id);
    if (!e || !cause) return -1;
    return dataset_event(r, e, "retire", GEN_DS_RETIRED, cause);
}

int gen_registry_burn(gen_registry *r, const char *id,
                      const char *cause) {
    GEN_ASSERT(r != NULL);
    ds_entry *e = find_ds(r, id);
    if (!e || !cause) return -1;
    int role = e->info.role;
    if (dataset_event(r, e, "burn", GEN_DS_BURNED, cause) != 0)
        return -1;
    if (role == GEN_DS_AUDIT) {
        /* S7.1: audits since contamination could have begun are
         * void; the lineage freezes pending review. */
        return append_hold(r, "-", "audit-set-burned", cause,
                           GEN_AUDIT_POLICY_VERSION);
    }
    return 0;
}

int gen_registry_record_access(gen_registry *r, const char *id,
                               int access_kind, const char *detail) {
    GEN_ASSERT(r != NULL);
    ds_entry *e = find_ds(r, id);
    if (!e || !detail || !field_ok(detail)) return -1;
    if (access_kind < GEN_ACCESS_QUERY
        || access_kind > GEN_ACCESS_INDIRECT_INFLUENCE)
        return -1;
    char kf[1024];
    snprintf(kf, sizeof kf, "%s|%s|%s", id, access_name(access_kind),
             detail);
    unsigned long long ls;
    char lh[65];
    gjn_link(r, &ls, lh);
    if (greg_append(r, "access", ls, lh, kf,
                    GEN_AUDIT_POLICY_VERSION) != 0)
        return -1;
    if (access_kind == GEN_ACCESS_INDIRECT_INFLUENCE
        && e->info.role == GEN_DS_AUDIT
        && e->info.status == GEN_DS_ACTIVE) {
        /* S7.1: an AUDIT set shown to have influenced a decision is
         * burned, and the lineage freezes pending review. */
        return gen_registry_burn(r, id,
                                 "indirect-influence-access");
    }
    return 0;
}

/* ---------------- the audited learn() ---------------- */

const char *gen_protocol_audit_due(const gen_registry *r,
                                   const gen_audit_policy *ap) {
    GEN_ASSERT(r != NULL);
    GEN_ASSERT(r->interval_divisor == 1 || r->interval_divisor == 2);
    if (!ap) return NULL;
    if (r->milestone_pending) return "budget-milestone";
    long na = ap->n_acc > 0 ? ap->n_acc : 1;
    long eff = na / (r->interval_divisor > 0 ? r->interval_divisor
                                             : 1);
    if (eff < 1) eff = 1;
    if (r->acceptances_since_audit >= eff)
        return "acceptance-interval";
    if (ap->q_max > 0 && r->queries_since_audit >= ap->q_max)
        return "query-interval";
    return NULL;
}

/* Per-example losses of a model on a dataset, through the public
 * forward (the same objective learn() evaluates). Caller frees.
 * The forward's trace is caller-owned (Allocation Discipline):
 * created once here, at this function's declaration, reused for
 * every example, and freed before return, so the per-example
 * loop allocates nothing. */
static float *losses_on(const gen_model *m, const gen_config *cfg,
                        const gen_dataset *ds) {
    float *out = (float *)malloc(ds->n * sizeof(float));
    gen_trace *tr = gen_trace_create();
    GEN_ASSERT(m != NULL);
    GEN_ASSERT(cfg != NULL);
    GEN_ASSERT(ds != NULL);
    if (!out || !tr) {
        free(out);
        gen_trace_free(tr);
        return NULL;
    }
    GEN_ASSERT(out != NULL && tr != NULL);
    gen_forward_result fr;
    for (size_t i = 0; i < ds->n; i++) {
        gen_forward_into(m, cfg, &ds->ex[i], &fr, NULL, NULL, NULL,
                         tr);
        out[i] = fr.loss;
    }
    gen_trace_free(tr);
    return out;
}

/* Journal a protocol admission abort into GJN1, in exactly the
 * shape gen_learn.c's own aborts take. */
static void protocol_abort(gen_registry *r, const gen_policy *policy,
                           const gen_model *live,
                           const gen_example *train_batch,
                           size_t n_train, const char *txn_id,
                           const char *cause, gen_learn_result *res) {
    GEN_ASSERT(r != NULL);
    GEN_ASSERT(live != NULL);
    GEN_ASSERT(res != NULL);
    GEN_ASSERT(n_train == 0 || train_batch != NULL);
    memset(res, 0, sizeof(*res));
    res->loss_val_start = -1.0f;
    res->loss_post = -1.0f;
    res->final_state = GEN_LS_ABORTED;
    res->abort_state = GEN_LS_POLICY_VERIFIED; /* S2 */
    GEN_ASSERT(res->final_state == GEN_LS_ABORTED);
    gen_model_digest(live, -1, res->start_digest);
    if (!r->gjn) return;
    char when[21];
    now_utc(when);
    char bdig[96];
    batch_digest_str(train_batch, n_train, "actual", bdig);
    char notes[512];
    snprintf(notes, sizeof notes, "aborted at state S%d; cause %s",
             GEN_LS_POLICY_VERIFIED, cause);
    gen_journal_record rec;
    rec.txn = txn_id ? txn_id : "-";
    rec.when = when;
    rec.kind = "learn";
    rec.policy = (policy && policy->policy_id) ? policy->policy_id
                                              : "-";
    rec.grader = "acceptance-rule";
    rec.batch = bdig;
    rec.start = res->start_digest;
    rec.candidate = "-";
    rec.update = "-";
    rec.loss_pre = "-";
    rec.loss_post = "-";
    rec.shift = "-";
    rec.gates = "-";
    rec.outcome = "aborted";
    rec.notes = notes;
    gen_journal_append(r->gjn, &rec);
}

/* gen_learn_audited stage helpers (Pass R4-c): the admission
 * checks, the s estimate, and the spend publication, in the
 * order the monolithic function ran them. No stage reorders any
 * floating point operation: the s estimate's two accumulation
 * loops stay together, in their original order, inside
 * audited_s_estimate. */

/* Admission stage: the acceptance set's eligibility. Returns the
 * abort cause, or NULL when the set may be spent from. */
static const char *audited_accept_cause(const ds_entry *A) {
    if (!A) return "acceptance-set-invalid";
    if (A->info.role != GEN_DS_ACCEPT)
        return "acceptance-set-ineligible";
    if (A->info.status == GEN_DS_EXHAUSTED
        || (A->info.budget >= 0
            && A->info.queries_used >= A->info.budget))
        return "acceptance-set-exhausted";
    if (A->info.status == GEN_DS_RETIRED)
        return "acceptance-set-retired";
    if (A->info.status == GEN_DS_BURNED) return "acceptance-set-burned";
    if (A->info.status != GEN_DS_ACTIVE)
        return "acceptance-set-invalid";
    return NULL;
}

/* Admission stage: the hold and the audit-due gate. When an
 * audit is due and no valid audit set exists, the fail-closed
 * hold is appended here (S7.2) and the cause names the audit
 * set; when an audit is due and can run, the cause defers the
 * transaction to the audit. Returns NULL when neither applies. */
static const char *audited_due_cause(gen_registry *r,
                                     const gen_audit_policy *ap,
                                     const ds_entry *U,
                                     const char *pver) {
    GEN_ASSERT(r != NULL);
    GEN_ASSERT(ap != NULL);
    if (r->hold) return "audit-hold";
    if (!gen_protocol_audit_due(r, ap)) return NULL;
    int u_ok = U && U->info.role == GEN_DS_AUDIT
               && U->info.status == GEN_DS_ACTIVE;
    if (u_ok) return "audit-due";
    /* S7.2 fail-closed: an audit is due and cannot run. The hold
     * is set now; this attempt names the root cause, later
     * attempts name the hold. */
    append_hold(r, ap->lineage_id ? ap->lineage_id : "-",
                "audit-set-invalid",
                "audit due with no valid audit set; "
                "fail-closed (S7.2)",
                pver);
    return "audit-set-invalid";
}

/* Admission stage: a named set's role and status eligibility,
 * shared by the audit and training sets, whose causes differ
 * only in their set names. */
static const char *audited_set_cause(const ds_entry *e, int role,
                                     const char *invalid,
                                     const char *ineligible) {
    if (!e) return invalid;
    if (e->info.role != role) return ineligible;
    if (e->info.status != GEN_DS_ACTIVE) return invalid;
    return NULL;
}

/* Admission stage: the train and acceptance batches must hash
 * to the registered content hashes of their sets. */
static const char *audited_match_cause(const gen_example *train_batch,
                                       size_t n_train,
                                       const ds_entry *T,
                                       const gen_dataset *accept_ds,
                                       const ds_entry *A) {
    GEN_ASSERT(train_batch != NULL);
    GEN_ASSERT(T != NULL);
    GEN_ASSERT(accept_ds != NULL);
    GEN_ASSERT(A != NULL);
    char h[65];
    gen_examples_content_hash(train_batch, n_train, h);
    if (strcmp(h, T->info.content_hash) != 0)
        return "training-set-mismatch";
    gen_dataset_content_hash(accept_ds, h);
    if (strcmp(h, A->info.content_hash) != 0)
        return "acceptance-set-mismatch";
    return NULL;
}

/* The first-use s estimate (S2.1): the standard deviation of the
 * per-example loss differences between the start state (pre)
 * and the accepted candidate (post), formatted into sest. The
 * two accumulation loops run in their original order. */
static void audited_s_estimate(const gen_model *live,
                               const gen_config *cfg,
                               const gen_dataset *accept_ds,
                               const float *pre_losses, char sest[32]) {
    GEN_ASSERT(live != NULL);
    GEN_ASSERT(cfg != NULL);
    GEN_ASSERT(accept_ds != NULL);
    GEN_ASSERT(pre_losses != NULL);
    GEN_ASSERT(accept_ds->n > 1);
    float *post = losses_on(live, cfg, accept_ds);
    if (!post) return;
    double mean = 0.0;
    for (size_t i = 0; i < accept_ds->n; i++)
        mean += (double)post[i] - pre_losses[i];
    mean /= (double)accept_ds->n;
    double var = 0.0;
    for (size_t i = 0; i < accept_ds->n; i++) {
        double d = (double)post[i] - pre_losses[i] - mean;
        var += d * d;
    }
    var /= (double)(accept_ds->n - 1);
    snprintf(sest, 32, "%.6f", sqrt(var));
    free(post);
}

/* Publish stage: journal the spend record for an evaluated
 * transaction (S3.1) and fire the budget milestones and
 * exhaustion events from the updated state (S3.2). */
static void audited_publish_spend(gen_registry *r,
                                  const gen_audit_policy *ap,
                                  const ds_entry *A,
                                  const ds_entry *U,
                                  const gen_learn_result *res,
                                  const char *sest, const char *pver) {
    GEN_ASSERT(r != NULL);
    GEN_ASSERT(ap != NULL);
    GEN_ASSERT(A != NULL);
    GEN_ASSERT(res != NULL);
    long q_before = A->info.queries_used;
    long ordinal = -1;
    if (res->final_state == GEN_LS_ACCEPTED)
        ordinal = r->acceptance_ordinal + 1;
    GEN_ASSERT(res->final_state != GEN_LS_ACCEPTED
               || ordinal == r->acceptance_ordinal + 1);
    const char *outcome =
        res->final_state == GEN_LS_ACCEPTED    ? "accepted"
        : res->final_state == GEN_LS_ROLLED_BACK ? "rolled-back"
                                                 : "aborted";
    char aref[320];
    if (U)
        snprintf(aref, sizeof aref, "%s:%s:%llu", U->info.id,
                 U->info.content_hash,
                 (unsigned long long)r->last_audit_seq);
    else
        snprintf(aref, sizeof aref, "-");
    char cand[65];
    snprintf(cand, sizeof cand, "%s",
             res->candidate_digest[0] ? res->candidate_digest : "-");
    char kf[1024];
    snprintf(kf, sizeof kf, "%s|%s|%s|%ld|%ld|%ld|%s|%s|%s|%s",
             ap->lineage_id ? ap->lineage_id : "-",
             A->info.id, A->info.content_hash, q_before,
             q_before + 1, ordinal, outcome, cand, aref, sest);
    unsigned long long ls;
    char lh[65];
    gjn_link(r, &ls, lh); /* the learn record just appended */
    greg_append(r, "spend", ls, lh, kf, pver);
    /* Milestones and exhaustion (S3.2), from the updated state. */
    ds_entry *A2 = find_ds(r, ap->accept_id);
    if (A2 && A2->info.budget > 0) {
        long b = A2->info.budget, q = A2->info.queries_used;
        if (A2->milestone_stage < 1 && q * 2 >= b)
            dataset_event(r, A2, "milestone-50", A2->info.status,
                          "budget-milestone-50");
        if (A2->milestone_stage < 2 && q * 5 >= b * 4)
            dataset_event(r, A2, "milestone-80", A2->info.status,
                          "budget-milestone-80");
        if (q >= b && A2->info.status == GEN_DS_ACTIVE)
            dataset_event(r, A2, "exhausted", GEN_DS_EXHAUSTED,
                          "acceptance-budget-exhausted");
    }
}

int gen_learn_audited(gen_registry *r, const gen_audit_policy *ap,
                      gen_model *live, const gen_config *cfg,
                      const gen_policy *policy,
                      const gen_example *train_batch, size_t n_train,
                      const gen_dataset *accept_ds,
                      const char *txn_id, gen_learn_result *res) {
    if (!r || !ap || !live || !cfg || !policy || !train_batch
        || !accept_ds || !res)
        return -1;
    const char *pver = ap->policy_version ? ap->policy_version
                                         : GEN_AUDIT_POLICY_VERSION;
    GEN_ASSERT(pver != NULL);
    ds_entry *A = find_ds(r, ap->accept_id);
    ds_entry *U = find_ds(r, ap->audit_id);
    ds_entry *T = find_ds(r, ap->train_id);
    const char *cause = audited_accept_cause(A);
    if (!cause) cause = audited_due_cause(r, ap, U, pver);
    if (!cause)
        cause = audited_set_cause(U, GEN_DS_AUDIT, "audit-set-invalid",
                                  "audit-set-ineligible");
    if (!cause)
        cause = audited_set_cause(T, GEN_DS_TRAIN,
                                  "training-set-invalid",
                                  "training-set-ineligible");
    if (!cause)
        cause = audited_match_cause(train_batch, n_train, T, accept_ds,
                                    A);
    if (cause) {
        protocol_abort(r, policy, live, train_batch, n_train, txn_id,
                       cause, res);
        return 0;
    }

    /* First-use s estimation (S2.1): the start state's per-example
     * losses on A, differenced against the accepted candidate's at
     * the spend below. */
    int want_s = A->info.s_estimate < 0;
    float *pre_losses = want_s ? losses_on(live, cfg, accept_ds)
                               : NULL;

    int rc = gen_learn(live, cfg, policy, train_batch, n_train,
                       accept_ds->ex, accept_ds->n, r->gjn, txn_id,
                       res);
    if (rc != 0) {
        free(pre_losses);
        return rc;
    }

    if (res->loss_post != -1.0f) {
        GEN_ASSERT(A != NULL);
        /* S9 was evaluated: one query, journaled (S3.1). Rolled-back
         * and S9-aborted transactions spend exactly as accepted
         * ones do; selection acts on evaluated candidates. */
        char sest[32];
        snprintf(sest, sizeof sest, "-");
        if (want_s && pre_losses
            && res->final_state == GEN_LS_ACCEPTED
            && accept_ds->n > 1)
            audited_s_estimate(live, cfg, accept_ds, pre_losses, sest);
        audited_publish_spend(r, ap, A, U, res, sest, pver);
    }
    free(pre_losses);
    return rc;
}

/* ---------------- the audit ---------------- */

static double mean_f(const float *v, size_t n) {
    GEN_ASSERT(n == 0 || v != NULL);
    double s = 0.0;
    for (size_t i = 0; i < n; i++) s += v[i];
    return n ? s / (double)n : 0.0;
}

/* Variance of the per-example differences (a - b). */
static double var_diff(const float *a, const float *b, size_t n) {
    GEN_ASSERT(n < 2 || (a != NULL && b != NULL));
    if (n < 2) return 0.0;
    double mean = 0.0;
    for (size_t i = 0; i < n; i++) mean += (double)a[i] - b[i];
    mean /= (double)n;
    double var = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = (double)a[i] - b[i] - mean;
        var += d * d;
    }
    return var / (double)(n - 1);
}

/* gen_audit_run stage helpers (Pass R4-c): admission, the
 * statistics stage, and publication, in the order the monolithic
 * function ran them. The statistics stage's floating point
 * operations keep their original order exactly: the three mean
 * differences, then the three variances, then the derived
 * statistics in their original sequence. */

/* The audit statistics: the values the publication stage
 * journals and the caller returns. */
typedef struct audit_stats {
    double dA, dU, dP, G, se_g, z_g, z_u;
    int probe_ok, low_power, verdict;
} audit_stats;

/* Admission stage: the acceptance and audit sets must exist
 * with their roles, the audit set must be active, and both
 * datasets must hash to their registered content hashes. When
 * the audit set is unusable and no hold stands, the fail-closed
 * hold is appended here (S7.2). Returns 0 when the audit may
 * run, with *A_out holding the acceptance entry. */
static int audit_admit(gen_registry *r, const gen_audit_policy *ap,
                       const gen_dataset *accept_ds,
                       const gen_dataset *audit_ds, const char *pver,
                       ds_entry **A_out) {
    GEN_ASSERT(r != NULL);
    GEN_ASSERT(ap != NULL);
    GEN_ASSERT(accept_ds != NULL);
    GEN_ASSERT(audit_ds != NULL);
    GEN_ASSERT(A_out != NULL);
    ds_entry *A = find_ds(r, ap->accept_id);
    ds_entry *U = find_ds(r, ap->audit_id);
    int u_ok = U && U->info.role == GEN_DS_AUDIT
               && U->info.status == GEN_DS_ACTIVE;
    if (!A || A->info.role != GEN_DS_ACCEPT || !u_ok) {
        if (!u_ok && !r->hold)
            append_hold(r, ap->lineage_id ? ap->lineage_id : "-",
                        "audit-set-invalid",
                        "audit due with no valid audit set; "
                        "fail-closed (S7.2)",
                        pver);
        return -1;
    }
    char h[65];
    gen_dataset_content_hash(accept_ds, h);
    if (strcmp(h, A->info.content_hash) != 0) return -1;
    gen_dataset_content_hash(audit_ds, h);
    if (strcmp(h, U->info.content_hash) != 0) return -1;
    *A_out = A;
    GEN_ASSERT(*A_out != NULL);
    return 0;
}

/* Statistics stage: evaluate both models on all three datasets
 * and reduce the losses to the audit statistics, in the original
 * operation order. Returns 0 and fills *st on success. */
static int audit_stats_compute(gen_registry *r,
                               const gen_audit_policy *ap,
                               const gen_model *theta_base,
                               const gen_model *theta_now,
                               const gen_config *cfg,
                               const gen_dataset *accept_ds,
                               const gen_dataset *audit_ds,
                               const gen_dataset *probe_ds,
                               audit_stats *st) {
    GEN_ASSERT(r != NULL);
    GEN_ASSERT(theta_base != NULL);
    GEN_ASSERT(theta_now != NULL);
    GEN_ASSERT(accept_ds != NULL && accept_ds->n > 0 && audit_ds != NULL && audit_ds->n > 0 && probe_ds != NULL && probe_ds->n > 0);
    float *bA = losses_on(theta_base, cfg, accept_ds);
    float *nA = losses_on(theta_now, cfg, accept_ds);
    float *bU = losses_on(theta_base, cfg, audit_ds);
    float *nU = losses_on(theta_now, cfg, audit_ds);
    float *bP = losses_on(theta_base, cfg, probe_ds);
    float *nP = losses_on(theta_now, cfg, probe_ds);
    if (!bA || !nA || !bU || !nU || !bP || !nP) {
        free(bA); free(nA); free(bU); free(nU); free(bP); free(nP);
        return -1;
    }
    size_t na = accept_ds->n, nu = audit_ds->n, np = probe_ds->n;
    double dA = mean_f(nA, na) - mean_f(bA, na);
    double dU = mean_f(nU, nu) - mean_f(bU, nu);
    double dP = mean_f(nP, np) - mean_f(bP, np);
    double varA = var_diff(nA, bA, na);
    double varU = var_diff(nU, bU, nu);
    double varP = var_diff(nP, bP, np);
    free(bA); free(nA); free(bU); free(nU); free(bP); free(nP);

    double G = dU - dA;
    double se_g = sqrt(varA / (double)na + varU / (double)nu);
    double se_u = sqrt(varU / (double)nu);
    double z_g = se_g > 0.0 ? G / se_g
                            : (G > 0.0 ? 1e9 : (G < 0.0 ? -1e9 : 0.0));
    double z_u = se_u > 0.0 ? dU / se_u
                            : (dU < 0.0 ? -1e9 : (dU > 0.0 ? 1e9 : 0.0));
    double se_diff = sqrt(varU / (double)nu + varP / (double)np);
    int probe_ok = se_diff > 0.0 ? fabs(dU - dP) <= 3.0 * se_diff
                                 : (dU == dP);
    st->low_power = se_g > ap->delta_min ? 1 : 0;
    if (!probe_ok)
        st->verdict = GEN_AUDIT_ESCALATE;
    else
        st->verdict = gen_audit_verdict_fn(
            G, z_g, dU, z_u, ap->delta_min,
            (r->prev_warn && G > r->prev_G) ? 1 : 0);
    st->dA = dA;
    st->dU = dU;
    st->dP = dP;
    st->G = G;
    st->se_g = se_g;
    st->z_g = z_g;
    st->z_u = z_u;
    st->probe_ok = probe_ok;
    return 0;
}

/* Publication stage: journal the audit record, retire a spent
 * audit set (S3.5), and fill the caller's result. Returns 0 on
 * success. */
static int audit_publish(gen_registry *r, const gen_audit_policy *ap,
                         const gen_model *theta_base,
                         const gen_model *theta_now,
                         const ds_entry *A, size_t na, size_t nu,
                         const audit_stats *st, const char *trigger,
                         const char *pver, gen_audit_result *out) {
    GEN_ASSERT(r != NULL);
    GEN_ASSERT(ap != NULL);
    GEN_ASSERT(A != NULL);
    GEN_ASSERT(st != NULL);
    GEN_ASSERT(trigger != NULL);
    GEN_ASSERT(out != NULL);
    const ds_entry *U = find_ds_c(r, ap->audit_id);
    char base_d[65], now_d[65];
    gen_model_digest(theta_base, -1, base_d);
    gen_model_digest(theta_now, -1, now_d);
    int hold_after = r->hold || st->verdict == GEN_AUDIT_FREEZE
                     || st->verdict == GEN_AUDIT_ESCALATE;
    char kf[2048];
    snprintf(kf, sizeof kf,
             "%s|%s|%s|%s|%s|%s|%s|%s|%llu|%llu|%.6f|%.6f|%.6f|%.6g|"
             "%.6f|%.6f|%.6f|%s|%s|%s|%s",
             ap->lineage_id ? ap->lineage_id : "-", trigger,
             A->info.id, A->info.content_hash, U->info.id,
             U->info.content_hash, base_d, now_d,
             (unsigned long long)na, (unsigned long long)nu, st->dA,
             st->dU, st->G, st->se_g, st->z_g, st->z_u, st->dP,
             st->probe_ok ? "ok" : "suspect",
             st->low_power ? "low-power" : "-", verdict_name(st->verdict),
             hold_after ? "held" : "clear");
    unsigned long long ls;
    char lh[65];
    gjn_link(r, &ls, lh);
    if (greg_append(r, "audit", ls, lh, kf, pver) != 0) return -1;
    /* The AUDIT set's own budget (S3.5): spent audits retire it. */
    ds_entry *U2 = find_ds(r, ap->audit_id);
    if (U2 && U2->info.budget > 0
        && U2->info.audits_used >= U2->info.budget
        && U2->info.status == GEN_DS_ACTIVE)
        dataset_event(r, U2, "retire", GEN_DS_RETIRED,
                      "audit-budget-exhausted");

    out->dA = st->dA;
    out->dU = st->dU;
    out->G = st->G;
    out->se_g = st->se_g;
    out->z_g = st->z_g;
    out->z_u = st->z_u;
    out->dP = st->dP;
    out->probe_ok = st->probe_ok;
    out->low_power = st->low_power;
    out->verdict = st->verdict;
    GEN_ASSERT(out->verdict == st->verdict);
    return 0;
}

int gen_audit_run(gen_registry *r, const gen_audit_policy *ap,
                  const gen_model *theta_base,
                  const gen_model *theta_now, const gen_config *cfg,
                  const gen_dataset *accept_ds,
                  const gen_dataset *audit_ds,
                  const gen_dataset *probe_ds, const char *trigger,
                  gen_audit_result *out) {
    if (!r || !ap || !theta_base || !theta_now || !cfg || !accept_ds
        || !audit_ds || !probe_ds || !trigger || !out)
        return -1;
    if (!field_ok(trigger)) return -1;
    const char *pver = ap->policy_version ? ap->policy_version
                                         : GEN_AUDIT_POLICY_VERSION;
    GEN_ASSERT(pver != NULL);
    ds_entry *A = NULL;
    if (audit_admit(r, ap, accept_ds, audit_ds, pver, &A) != 0)
        return -1;
    GEN_ASSERT(A != NULL);
    audit_stats st;
    if (audit_stats_compute(r, ap, theta_base, theta_now, cfg,
                            accept_ds, audit_ds, probe_ds, &st) != 0)
        return -1;
    return audit_publish(r, ap, theta_base, theta_now, A, accept_ds->n,
                         audit_ds->n, &st, trigger, pver, out);
}

int gen_audit_satisfies_promotion(const gen_audit_result *res) {
    return res && res->verdict == GEN_AUDIT_PASS && !res->low_power;
}

/* ---------------- hold, release, quarantine ---------------- */

int gen_protocol_hold(const gen_registry *r) {
    GEN_ASSERT(r != NULL);
    return r->hold;
}

int gen_protocol_release(gen_registry *r, const char *authority,
                         const char *detail) {
    if (!r || !authority || !detail || !field_ok(authority)
        || !field_ok(detail))
        return -1;
    if (!r->hold) return -1;
    char kf[1024];
    snprintf(kf, sizeof kf, "-|%s|%s", authority, detail);
    unsigned long long ls;
    char lh[65];
    gjn_link(r, &ls, lh);
    return greg_append(r, "release", ls, lh, kf,
                       GEN_AUDIT_POLICY_VERSION);
}

int gen_protocol_quarantine(gen_registry *r, long seg_from,
                            long seg_to, const char *reverted_digest,
                            const char *decision) {
    if (!r || !reverted_digest || !decision || !field_ok(decision))
        return -1;
    if (seg_from < 1 || seg_to < seg_from
        || seg_to > r->acceptance_ordinal)
        return -1;
    if (strcmp(r->last_pass_digest, "-") == 0
        || strcmp(reverted_digest, r->last_pass_digest) != 0)
        return -1; /* the revert target is the last PASS state */
    char kf[1024];
    snprintf(kf, sizeof kf, "-|%ld|%ld|%s|%s", seg_from, seg_to,
             reverted_digest, decision);
    unsigned long long ls;
    char lh[65];
    gjn_link(r, &ls, lh);
    return greg_append(r, "quarantine", ls, lh, kf,
                       GEN_AUDIT_POLICY_VERSION);
}

long gen_protocol_acceptance_ordinal(const gen_registry *r) {
    GEN_ASSERT(r != NULL);
    return r->acceptance_ordinal;
}

void gen_protocol_last_pass_digest(const gen_registry *r,
                                   char out[65]) {
    GEN_ASSERT(r != NULL);
    GEN_ASSERT(out != NULL);
    snprintf(out, 65, "%s", r->last_pass_digest);
}

void gen_protocol_audit_base_digest(const gen_registry *r,
                                    char out[65]) {
    GEN_ASSERT(r != NULL);
    GEN_ASSERT(out != NULL);
    snprintf(out, 65, "%s", r->audit_base_digest);
}

/* ---------------- the publication layer ---------------- */

static int checkpoint_param_digest(const char *path, char out[65]) {
    void *extra = malloc((size_t)1u << 16);
    gen_model *m = gen_model_create();
    GEN_ASSERT(path != NULL);
    GEN_ASSERT(out != NULL);
    if (!extra || !m) {
        free(extra);
        if (m) gen_model_free(m);
        return -1;
    }
    size_t cap = (size_t)1u << 16;
    size_t elen = 0;
    int rc = gen_checkpoint_load(m, extra, cap, &elen, path);
    if (rc == 0) gen_model_digest(m, -1, out);
    free(extra);
    gen_model_free(m);
    return rc;
}

static int append_publish(gen_registry *r, const char *digest,
                          const char *result, long ordinal,
                          const char *detail) {
    GEN_ASSERT(r != NULL);
    GEN_ASSERT(digest != NULL);
    GEN_ASSERT(result != NULL);
    GEN_ASSERT(detail != NULL);
    char kf[1024];
    if (!field_ok(detail)) return -1;
    snprintf(kf, sizeof kf, "%s|%s|%ld|%s", digest, result, ordinal,
             detail);
    unsigned long long ls;
    char lh[65];
    gjn_link(r, &ls, lh);
    return greg_append(r, "publish", ls, lh, kf,
                       GEN_AUDIT_POLICY_VERSION);
}

int gen_publish_checkpoint(gen_registry *r, const char *path) {
    if (!r || !path) return 1;
    char d[65];
    if (checkpoint_param_digest(path, d) != 0) {
        append_publish(r, "-", "refused", -1,
                       "checkpoint unreadable or malformed");
        return 1;
    }
    GEN_ASSERT(strlen(d) == 64);
    const spend_entry *found = NULL;
    for (size_t i = 0; i < r->n_spends; i++) {
        if (strcmp(r->spends[i].candidate, d) == 0
            && strcmp(r->spends[i].outcome, "accepted") == 0)
            found = &r->spends[i];
    }
    if (!found) {
        append_publish(r, d, "refused", -1,
                       "no accepted protocol transaction produced "
                       "this checkpoint; it remains research");
        return 1;
    }
    if (ordinal_quarantined(r, found->ordinal)) {
        append_publish(r, d, "refused", found->ordinal,
                       "producing acceptance is quarantined; "
                       "checkpoint is non-promotable");
        return 1;
    }
    append_publish(r, d, "granted", found->ordinal,
                   "candidate of an accepted protocol transaction");
    return 0;
}

int gen_checkpoint_kind(gen_registry *r, const char *path) {
    if (!r || !path) return GEN_CKPT_RESEARCH;
    char d[65];
    if (checkpoint_param_digest(path, d) != 0)
        return GEN_CKPT_RESEARCH;
    GEN_ASSERT(strlen(d) == 64);
    for (size_t i = 0; i < r->n_pubs; i++) {
        if (r->pubs[i].granted
            && strcmp(r->pubs[i].digest, d) == 0
            && !ordinal_quarantined(r, r->pubs[i].ordinal))
            return GEN_CKPT_PRODUCTION;
    }
    return GEN_CKPT_RESEARCH;
}

/* ---------------- journal classification (GZ-01) ---------------- */

static int parse_float_field(const char *s) {
    GEN_ASSERT(s != NULL);
    if (strcmp(s, "-") == 0) return 1;
    if (!*s) return 0;
    char *end = NULL;
    (void)strtod(s, &end);
    return end && *end == '\0';
}

/* gen_journal_classify stage helpers (Pass R4-c): one function
 * per validity family (structural, historical, authorization),
 * run in the monolithic function's original order. The accepted
 * records the historical scan collects are the authorization
 * stage's input, carried in classify_accepted. */
typedef struct classify_accepted {
    unsigned long long seq[512];
    char hash[512][65];
    size_t n;
} classify_accepted;

/* Structural stage: both chains must verify. */
static int classify_structural(const char *gjn_path,
                               const char *greg_path) {
    GEN_ASSERT(gjn_path != NULL);
    int gjn_ok = gen_journal_verify_file(gjn_path) == 0;
    int greg_ok = 1;
    if (greg_path) greg_ok = gen_registry_verify_file(greg_path) == 0;
    return (gjn_ok && greg_ok) ? 1 : 0;
}

/* Historical stage: scan the journal, parse every record under
 * its era's vocabulary, and collect the accepted learn records
 * into acc. The line buffer is allocated here, at declaration,
 * and freed on every path, as in the monolithic function.
 * Returns 1 when every record parses, 0 when one does not, and
 * -1 when the journal cannot be opened or the buffer cannot be
 * allocated. */
static int classify_historical(const char *gjn_path,
                               classify_accepted *acc) {
    char *line = (char *)malloc(GEN_AUDIT_LINE_MAX);
    GEN_ASSERT(gjn_path != NULL);
    GEN_ASSERT(acc != NULL);
    if (!line) return -1;
    FILE *f = fopen(gjn_path, "rb");
    if (!f) {
        free(line);
        return -1;
    }
    int hist = 1;
    char *fields[24];
    size_t len = 0;
    int lrc = 0;
    size_t nlines = 0;
    while ((lrc = greg_read_line(f, line, GEN_AUDIT_LINE_MAX, &len))
           > 0) {
        /* DQ2 line-count cap: past GEN_AUDIT_LINES_MAX lines the
         * scan reports not-historically-valid, this function's
         * failure value for a scan it cannot complete */
        if (++nlines > GEN_AUDIT_LINES_MAX) {
            hist = 0;
            break;
        }
        /* split in place; the fields are consumed before the
         * next read overwrites the buffer */
        int nf = split_into(line, fields, 24);
        if (nf != 19) {
            hist = 0;
        } else {
            const char *kind = fields[5];
            const char *outcome = fields[16];
            if (strcmp(kind, "ponder") != 0
                && strcmp(kind, "learn") != 0)
                hist = 0;
            if (strcmp(outcome, "accepted") != 0
                && strcmp(outcome, "rolled-back") != 0
                && strcmp(outcome, "aborted") != 0
                && strcmp(outcome, "ponder") != 0)
                hist = 0;
            if (!parse_float_field(fields[12])
                || !parse_float_field(fields[13])
                || !parse_float_field(fields[14]))
                hist = 0;
            if (hist && strcmp(kind, "learn") == 0
                && strcmp(outcome, "accepted") == 0) {
                if (acc->n < 512) {
                    acc->seq[acc->n] = strtoull(fields[1], NULL, 10);
                    snprintf(acc->hash[acc->n], 65, "%s", fields[18]);
                    acc->n++;
                } else {
                    hist = 0;
                }
            }
        }
        if (!hist) break;
    }
    if (lrc < 0) hist = 0;
    free(line);
    if (fclose(f) != 0) hist = 0;
    return hist;
}

/* Authorization stage: every accepted record must be covered by
 * versioned protocol provenance in the companion registry.
 * Writes the outcome into out and returns the classify return
 * value (always 0: an authorization failure is a verdict, not
 * an error). */
static int classify_authorization(const char *greg_path,
                                  const classify_accepted *acc,
                                  gen_journal_class *out) {
    GEN_ASSERT(acc != NULL);
    GEN_ASSERT(out != NULL);
    if (acc->n == 0) {
        out->authorization_valid = 1;
        snprintf(out->reason, sizeof out->reason,
                 "no acceptances recorded; no authorization was "
                 "exercised");
        return 0;
    }
    if (!greg_path) {
        out->authorization_valid = 0;
        snprintf(out->reason, sizeof out->reason,
                 "acceptances carry no implementation or policy "
                 "version (pre-provenance era; the pre-F-01 S9 rule "
                 "era): structurally and historically valid, "
                 "authorization validity NOT granted; the decisions "
                 "stand as made under the superseded policy");
        return 0;
    }
    gen_registry *r = gen_registry_open(greg_path, NULL);
    if (!r) {
        out->authorization_valid = 0;
        snprintf(out->reason, sizeof out->reason,
                 "the companion registry journal does not open; "
                 "authorization validity cannot be established");
        return 0;
    }
    for (size_t i = 0; i < acc->n; i++) {
        if (!gen_registry_acceptance_covered(r, acc->seq[i],
                                             acc->hash[i])) {
            snprintf(out->reason, sizeof out->reason,
                     "acceptance at GJN1 seq %llu has no protocol "
                     "provenance; it does not inherit authorization "
                     "validity",
                     acc->seq[i]);
            gen_registry_close(r);
            return 0;
        }
    }
    gen_registry_close(r);
    out->authorization_valid = 1;
    snprintf(out->reason, sizeof out->reason,
             "every acceptance is covered by versioned protocol "
             "provenance (implementation %s %s)",
             GEN_AUDIT_IMPL_ID, GEN_AUDIT_IMPL_VERSION);
    return 0;
}

int gen_journal_classify(const char *gjn_path, const char *greg_path,
                         gen_journal_class *out) {
    if (!gjn_path || !out) return -1;
    memset(out, 0, sizeof(*out));
    out->structural_valid = classify_structural(gjn_path, greg_path);
    if (!out->structural_valid) {
        snprintf(out->reason, sizeof out->reason,
                 "a journal chain does not verify; the record is "
                 "structurally invalid");
        return 0;
    }
    /* Historical validity: every record parses under its era's
     * vocabulary. Accepted records are collected for the
     * authorization pass. */
    classify_accepted acc;
    acc.n = 0;
    int hist = classify_historical(gjn_path, &acc);
    if (hist < 0) return -1;
    out->historical_valid = hist;
    if (!hist) {
        snprintf(out->reason, sizeof out->reason,
                 "the chain verifies but a record does not parse "
                 "under its era's vocabulary");
        return 0;
    }
    return classify_authorization(greg_path, &acc, out);
}
