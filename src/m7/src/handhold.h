/* handhold.h - Project CARL M7 human-demonstration ("hand-hold") demo files.
 * Versioned binary format "M7HH": header + fixed-size step records
 * (tok[32], action, goal_id, reward, done). Pure C11, little-endian on disk. */
#ifndef HANDHOLD_H
#define HANDHOLD_H

#include <stdint.h>
#include <stdio.h>

#define HH_MAGIC0 'M'
#define HH_VERSION 1u
#define HH_TOKENS 32
#define HH_MAX_STEPS 400000

typedef struct hh_step {
    int32_t  tok[HH_TOKENS];
    int32_t  action;
    uint32_t goal_id;
    float    reward;
    uint8_t  done;        /* 1 = last step of an episode */
    uint8_t  ep_start;    /* 1 = first step of an episode */
    uint16_t episode;     /* 1-based demo episode index */
} hh_step_t;

typedef struct hh_writer {
    FILE *f;
    char path[512];
    uint32_t flags, skill, tpa;
    uint32_t episodes, steps;
    char wad[64];
} hh_writer_t;

int  hh_writer_open(hh_writer_t *w, const char *path, const char *wad, uint32_t flags, uint32_t skill, uint32_t tpa);
int  hh_writer_step(hh_writer_t *w, const hh_step_t *s);
void hh_writer_end_episode(hh_writer_t *w);
int  hh_writer_close(hh_writer_t *w); /* rewrites header counts, returns 0 on success */

/* Loads and validates a demo file. Returns step count (>=0) or -1 on error (message in err). */
int  hh_load(const char *path, hh_step_t **out_steps, int *out_episodes, char *err, size_t err_len);

#endif
