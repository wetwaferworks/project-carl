/* handhold.c - Project CARL M7 hand-hold demo file reader/writer. */
#include "handhold.h"

#include <stdlib.h>
#include <string.h>

static void put_u32(uint8_t *p, uint32_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24); }
static uint32_t get_u32(const uint8_t *p) { return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24); }

#define HH_HEADER_BYTES 96
/* header layout:
 *  0  4  magic "M7HH"
 *  4  4  version
 *  8  4  m6 flags active while recording
 * 12  4  skill
 * 16  4  tics per decision
 * 20  4  episodes
 * 24  4  steps
 * 28  4  token dim (32)
 * 32 64  wad name */

static void write_header(FILE *f, const hh_writer_t *w)
{
    uint8_t h[HH_HEADER_BYTES];
    memset(h, 0, sizeof h);
    h[0] = 'M'; h[1] = '7'; h[2] = 'H'; h[3] = 'H';
    put_u32(h + 4, HH_VERSION);
    put_u32(h + 8, w->flags);
    put_u32(h + 12, w->skill);
    put_u32(h + 16, w->tpa);
    put_u32(h + 20, w->episodes);
    put_u32(h + 24, w->steps);
    put_u32(h + 28, HH_TOKENS);
    memcpy(h + 32, w->wad, 63);
    fwrite(h, 1, sizeof h, f);
}

int hh_writer_open(hh_writer_t *w, const char *path, const char *wad, uint32_t flags, uint32_t skill, uint32_t tpa)
{
    memset(w, 0, sizeof *w);
    w->f = fopen(path, "wb");
    if (!w->f) return -1;
    snprintf(w->path, sizeof w->path, "%s", path);
    snprintf(w->wad, sizeof w->wad, "%s", wad ? wad : "");
    w->flags = flags; w->skill = skill; w->tpa = tpa;
    write_header(w->f, w);
    fflush(w->f);
    return 0;
}

int hh_writer_step(hh_writer_t *w, const hh_step_t *s)
{
    uint8_t b[HH_TOKENS * 4 + 16];
    if (!w->f) return -1;
    for (int i = 0; i < HH_TOKENS; i++) put_u32(b + i * 4, (uint32_t)s->tok[i]);
    put_u32(b + 128, (uint32_t)s->action);
    put_u32(b + 132, s->goal_id);
    uint32_t rv; memcpy(&rv, &s->reward, 4);
    put_u32(b + 136, rv);
    b[140] = s->done; b[141] = s->ep_start; b[142] = (uint8_t)s->episode; b[143] = (uint8_t)(s->episode >> 8);
    if (fwrite(b, 1, sizeof b, w->f) != sizeof b) return -1;
    w->steps++;
    fflush(w->f);
    return 0;
}

void hh_writer_end_episode(hh_writer_t *w) { w->episodes++; }

int hh_writer_close(hh_writer_t *w)
{
    if (!w->f) return 0;
    fflush(w->f);
    rewind(w->f);
    write_header(w->f, w);
    int rc = fclose(w->f) == 0 ? 0 : -1;
    w->f = NULL;
    return rc;
}

int hh_load(const char *path, hh_step_t **out_steps, int *out_episodes, char *err, size_t err_len)
{
    FILE *f = fopen(path, "rb");
    uint8_t h[HH_HEADER_BYTES];
    *out_steps = NULL; *out_episodes = 0;
    if (!f) { snprintf(err, err_len, "cannot open %s", path); return -1; }
    if (fread(h, 1, sizeof h, f) != sizeof h) { fclose(f); snprintf(err, err_len, "truncated header"); return -1; }
    if (h[0] != 'M' || h[1] != '7' || h[2] != 'H' || h[3] != 'H') { fclose(f); snprintf(err, err_len, "bad magic (not an M7HH demo file)"); return -1; }
    if (get_u32(h + 4) != HH_VERSION) { fclose(f); snprintf(err, err_len, "unsupported demo version %u", get_u32(h + 4)); return -1; }
    if (get_u32(h + 28) != HH_TOKENS) { fclose(f); snprintf(err, err_len, "token dim %u != 32", get_u32(h + 28)); return -1; }
    uint32_t n = get_u32(h + 24);
    if (n > HH_MAX_STEPS) { fclose(f); snprintf(err, err_len, "too many steps"); return -1; }
    hh_step_t *st = calloc(n ? n : 1, sizeof(hh_step_t));
    if (!st) { fclose(f); snprintf(err, err_len, "out of memory"); return -1; }
    int eps = 0;
    for (uint32_t i = 0; i < n; i++) {
        uint8_t b[HH_TOKENS * 4 + 16];
        if (fread(b, 1, sizeof b, f) != sizeof b) { free(st); fclose(f); snprintf(err, err_len, "truncated record %u", i); return -1; }
        for (int k = 0; k < HH_TOKENS; k++) st[i].tok[k] = (int32_t)get_u32(b + k * 4);
        st[i].action = (int32_t)get_u32(b + 128);
        st[i].goal_id = get_u32(b + 132);
        uint32_t rv = get_u32(b + 136); memcpy(&st[i].reward, &rv, 4);
        st[i].done = b[140]; st[i].ep_start = b[141];
        st[i].episode = (uint16_t)(b[142] | (b[143] << 8));
        if (st[i].action < 0 || st[i].action >= 9) { snprintf(err, err_len, "record %u has invalid action %d", i, st[i].action); free(st); fclose(f); return -1; }
        if (st[i].ep_start) eps++;
    }
    fclose(f);
    if (eps == 0 && n > 0) eps = 1;
    *out_steps = st; *out_episodes = eps;
    return (int)n;
}
