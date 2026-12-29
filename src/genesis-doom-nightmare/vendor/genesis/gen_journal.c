/* Genesis journal (GJN1) implementation: see gen_journal.h and
 * genesis/docs/JOURNAL-MAPPING.md S3. The hash is the SHA-256 of
 * every byte before the final "|hash"; prev is the previous line's
 * hash (64 zeros on line 1). */
#define _POSIX_C_SOURCE 200809L /* POSIX declarations */
#include "genesis/gen_journal.h"
#include "genesis/gen_genesis.h"

#include "mjolnir/mj_hash.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct gen_journal {
    char *path;
    char head[65];
    size_t count;
};

static const char GEN_ZERO_HASH[65] =
    "0000000000000000000000000000000000000000000000000000000000000000";

/* Named maximum line length for journal reads (Rule 2's bound, and
 * the Allocation Discipline's fixed read buffer). The writer side
 * composes each record into an 8192-byte body buffer and appends
 * "|<64 hex>", so a line this implementation can produce is at most
 * 8191 + 1 + 64 bytes plus the newline. The read bound is twice
 * that; a longer line cannot have been written by this code and is
 * treated as a failed read (a verification failure), never as a
 * reason to allocate inside the read loop. */
#define GEN_JOURNAL_LINE_MAX 16384

/* Named maximum line count for journal reads (Rule 2, DQ2): a
 * journal past this many lines fails verification and fails open,
 * through the readers' existing error returns, instead of reading
 * on to EOF. The calibration is the completion plan's: the largest
 * observed campaign journal is 282 lines, and the cap sits more
 * than four orders of magnitude past it, so no journal any writer
 * in this tree produces can reach it. */
#define GEN_JOURNAL_LINES_MAX ((size_t)10000000)

/* Read one line into buf (capacity bufsz), without its trailing
 * newline. Returns 1 and sets *len_out when a line was read, 0 at
 * end of file (a read error ends the file exactly as getline's -1
 * return did), and -1 when the line exceeds the buffer. buf is
 * NUL-terminated whenever 1 is returned. */
static int journal_read_line(FILE *f, char *buf, size_t bufsz,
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

/* Split a line into fields by '|'. Returns the field count, or -1.
 * Counted form of the former for(;;) loop (Rule 2): the iteration
 * bound is the line length, the maxf check and the -1 contract are
 * unchanged, and the split points are identical. */
static int split_fields(char *line, char *fields[], int maxf) {
    GEN_ASSERT(line != NULL);
    GEN_ASSERT(fields != NULL);
    GEN_ASSERT(maxf > 0);
    int n = 0;
    char *p = line;
    size_t len = strlen(line);
    for (size_t i = 0; i <= len; i++) {
        GEN_ASSERT(n <= maxf);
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

/* Verify one line against the expected seq and prev; on success copy
 * its hash into out_hash. The covered bytes are split in place (the
 * separator before the hash is NULed and fields[] points into line),
 * so the caller must not rely on line's covered bytes afterwards.
 * fields must hold at least maxf entries; maxf is 20. */
static int verify_line(char *line, size_t len, uint64_t seq,
                       const char *prev, char out_hash[65],
                       char *fields[], int maxf) {
    GEN_ASSERT(maxf > 0);
    GEN_ASSERT(line != NULL);
    GEN_ASSERT(prev != NULL);
    GEN_ASSERT(out_hash != NULL);
    GEN_ASSERT(fields != NULL);
    GEN_ASSERT(seq >= 1);
    /* chain linkage: prev is always a complete hash, never a
     * fragment (the zero hash on line 1, the previous line's hash
     * thereafter) */
    GEN_ASSERT(strlen(prev) == 64);
    /* the hash covers every byte before the final "|hash" */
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
    /* structural check on the covered bytes, split in place */
    line[len - 65] = '\0';
    int nf = split_fields(line, fields, maxf);
    int ok = (nf == 18); /* the covered fields; hash is the 19th */
    if (ok && strcmp(fields[0], "GJN1") != 0) ok = 0;
    if (ok) {
        char seqbuf[24];
        snprintf(seqbuf, sizeof seqbuf, "%llu",
                 (unsigned long long)seq);
        if (strcmp(fields[1], seqbuf) != 0) ok = 0;
        if (strcmp(fields[2], prev) != 0) ok = 0;
    }
    GEN_ASSERT(!ok || strlen(out_hash) == 64);
    return ok ? 0 : -1;
}

int gen_journal_verify_file(const char *path) {
    char *line = (char *)malloc(GEN_JOURNAL_LINE_MAX);
    FILE *f = path ? fopen(path, "rb") : NULL;
    GEN_ASSERT(path != NULL);
    if (!line || !f) {
        free(line);
        if (f) fclose(f);
        return -1;
    }
    char *fields[20];
    char prev[65];
    memcpy(prev, GEN_ZERO_HASH, 65);
    uint64_t seq = 1;
    size_t len = 0;
    int lrc = 0;
    int rc = 0;
    while ((lrc = journal_read_line(f, line, GEN_JOURNAL_LINE_MAX,
                                    &len)) > 0) {
        /* DQ2 line-count cap: seq is the line about to be verified;
         * a journal past GEN_JOURNAL_LINES_MAX lines fails here */
        if (seq > GEN_JOURNAL_LINES_MAX) {
            rc = -1;
            break;
        }
        /* loop invariant: prev holds the previous line's complete
         * hash (the zero hash before line 1), and seq is that
         * line's number plus one */
        GEN_ASSERT(strlen(prev) == 64);
        char h[65];
        if (verify_line(line, len, seq, prev, h, fields, 20) != 0) {
            rc = -1;
            break;
        }
        memcpy(prev, h, 65);
        seq++;
    }
    GEN_ASSERT(strlen(prev) == 64);
    if (lrc < 0) rc = -1;
    free(line);
    if (fclose(f) != 0) rc = -1;
    return rc;
}

gen_journal *gen_journal_open(const char *path) {
    gen_journal *j = (gen_journal *)calloc(1, sizeof(*j));
    char *path_copy = path ? (char *)malloc(strlen(path) + 1) : NULL;
    char *line = (char *)malloc(GEN_JOURNAL_LINE_MAX);
    FILE *f = path ? fopen(path, "ab") : NULL;
    GEN_ASSERT(path != NULL);
    if (!j || !path_copy || !line || !f) {
        free(j);
        free(path_copy);
        free(line);
        if (f) fclose(f);
        return NULL;
    }
    if (fclose(f) != 0) {
        free(j);
        free(path_copy);
        free(line);
        return NULL;
    }
    f = NULL;
    if (gen_journal_verify_file(path) != 0) {
        free(j);
        free(path_copy);
        free(line);
        return NULL;
    }
    memcpy(path_copy, path, strlen(path) + 1);
    j->path = path_copy;
    /* recover head and count */
    memcpy(j->head, GEN_ZERO_HASH, 65);
    j->count = 0;
    f = fopen(path, "rb");
    if (f) {
        size_t len = 0;
        int over = 0;
        while (journal_read_line(f, line, GEN_JOURNAL_LINE_MAX,
                                 &len) > 0) {
            if (len >= 64) {
                memcpy(j->head, line + len - 64, 64);
                j->head[64] = '\0';
                GEN_ASSERT(strlen(j->head) == 64);
            }
            j->count++;
            /* DQ2 cap: past GEN_JOURNAL_LINES_MAX the open fails */
            if (j->count > GEN_JOURNAL_LINES_MAX) { over = 1; break; }
        }
        if (fclose(f) != 0 || over) {
            free(j);
            free(path_copy);
            free(line);
            return NULL;
        }
    }
    free(line);
    /* handle shape: an opened journal always owns its path copy,
     * and its head is a complete hash (the zero hash when empty) */
    GEN_ASSERT(j->path != NULL);
    GEN_ASSERT(strlen(j->head) == 64);
    return j;
}

void gen_journal_close(gen_journal *j) {
    /* NULL is a legitimate argument here (callers close
     * conditionally); a live handle always owns its path copy */
    GEN_ASSERT(!j || j->path != NULL);
    if (!j) return;
    free(j->path);
    free(j);
}

static int field_ok(const char *s) {
    if (!s) return 0;
    for (const char *p = s; *p; p++)
        if (*p == '|' || *p == '\n' || *p == '\r') return 0;
    return 1;
}

int gen_journal_append(gen_journal *j, const gen_journal_record *r) {
    GEN_ASSERT(j != NULL);
    GEN_ASSERT(j->path != NULL);
    GEN_ASSERT(r != NULL);
    /* the record about to be written chains onto a complete hash:
     * its seq is j->count + 1 and its prev is j->head */
    GEN_ASSERT(strlen(j->head) == 64);
    const char *fields[16] = {
        r->txn, r->when, r->kind, r->policy, r->grader, r->batch,
        r->start, r->candidate, r->update, r->loss_pre, r->loss_post,
        r->shift, r->gates, r->outcome, r->notes, NULL
    };
    for (int i = 0; i < 15; i++)
        if (!field_ok(fields[i])) return -1;
    char body[8192];
    int n = snprintf(body, sizeof body, "GJN1|%llu|%s",
                     (unsigned long long)(j->count + 1), j->head);
    if (n < 0) return -1;
    for (int i = 0; i < 15; i++) {
        int w = snprintf(body + n, sizeof body - (size_t)n, "|%s",
                         fields[i]);
        if (w < 0 || (size_t)(n + w) >= sizeof body) return -1;
        n += w;
    }
    /* record shape: the composed body fits its buffer, with the
     * separator and hash still to be appended by the write below */
    GEN_ASSERT(n > 0 && (size_t)n < sizeof body);
    char hex[MJ_SHA256_HEX];
    mj_sha256_hex(body, (size_t)n, hex);
    FILE *f = fopen(j->path, "ab");
    if (!f) return -1;
    int rc = -1;
    /* Pass R7: the close is captured exactly once. The received
     * compound form (fprintf >= 0 && fclose == 0, then a guarded
     * second close) closed the stream twice whenever fprintf
     * succeeded and fclose failed: the second fclose ran on a
     * closed stream, which glibc aborts on (proven by the R7
     * write-failure driver against /dev/full). The R10 analyzer
     * disposition for this site covered the success and
     * fprintf-failure paths only. */
    int wok = fprintf(f, "%s|%s\n", body, hex) >= 0;
    int cres = fclose(f);
    if (wok && cres == 0) {
        memcpy(j->head, hex, 65);
        j->count++;
        GEN_ASSERT(strlen(j->head) == 64);
        rc = 0;
    }
    return rc;
}

void gen_journal_head(const gen_journal *j, char out[65]) {
    GEN_ASSERT(j != NULL);
    GEN_ASSERT(out != NULL);
    memcpy(out, j->head, 65);
    GEN_ASSERT(strlen(out) == 64);
}

size_t gen_journal_count(const gen_journal *j) {
    GEN_ASSERT(j != NULL);
    return j->count;
}
