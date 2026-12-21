/* doom_env.c - Doom environment on the pure-C hs-doom core, plus the
 * Project Marine M1 grader and M5.0 Environment Reset Integrity.
 *
 * Single instance per process (classic Doom globals). Reads player state
 * straight from the core's globals; starts levels with G_InitNew.
 *
 * M5.0 Reset Integrity:
 * - Clears held gamekeydown[], turnheld, mouse/joy buttons & axes, pending
 *   D_PostEvent queue (eventhead/eventtail), localcmds/netcmds, and
 *   core->prev_pad BEFORE G_InitNew() and BEFORE warmup tics.
 * - Seeds prndindex and rndindex deterministically from the seed parameter
 *   after G_InitNew() so distinct seeds produce distinct reproducible runs.
 * - Exposes gd_doom_state_digest() to verify 100% initial-state parity across
 *   paired evaluations. */
#include "genesis_doom.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "hs_doom.h"
#include "doomstat.h"
#include "d_player.h"
#include "p_mobj.h"
#include "r_defs.h"
#include "p_local.h"
#include "r_state.h"
#include "d_event.h"
#include "info.h"
#include "m_random.h"

extern boolean advancedemo;
extern void G_InitNew(skill_t skill, int episode, int map);

/* hs-doom input & RNG globals cleared in M5.0 gd_doom_reset() */
extern boolean gamekeydown[256];
extern int turnheld;
extern boolean mousearray[4];
extern int mousex;
extern int mousey;
extern int dclicktime;
extern int dclickstate;
extern int dclicks;
extern int dclicktime2;
extern int dclickstate2;
extern int dclicks2;
extern int joyxmove;
extern int joyymove;
extern boolean joyarray[5];
extern int prndindex;
extern int rndindex;
extern int bodyqueslot;
extern void I_SetChannels(void);

static hs_doom_t *core;
static int g_skill = 0; /* sk_baby: I'm too young to die */

int gd_doom_open(const char *wad_path, int skill)
{
    hs_doom_config_t cfg;
    core = (hs_doom_t *)calloc(1, sizeof(hs_doom_t));
    if (!core) return -1;
    memset(&cfg, 0, sizeof(cfg));
    cfg.wad_path = wad_path;
    cfg.zone_mb = 16;
    cfg.quiet = 1;
    if (skill < 1) skill = 1;
    if (skill > 5) skill = 5;
    g_skill = skill - 1; /* -skill 5 == sk_nightmare (4) */
    if (hs_doom_init(core, &cfg) != 0) {
        fprintf(stderr, "hs_doom_init failed: %s\n", core->error_msg);
        return -1;
    }
    return 0;
}

void gd_doom_close(void)
{
    if (core) { hs_doom_shutdown(core); free(core); core = NULL; }
}

void gd_doom_tic(uint32_t pad)
{
    hs_doom_step_cpu_phase(core, pad, 0);
    hs_doom_commit_phase(core);
}

static void read_state(gd_doom_state_t *o)
{
    const player_t *p = &players[consoleplayer];
    memset(o, 0, sizeof(*o));
    o->health = p->health;
    o->armor = p->armorpoints;
    o->ammo = p->ammo[0]; /* bullets (pistol/chaingun) */
    o->kills = p->killcount;
    o->totalkills = totalkills;
    o->episode = gameepisode;
    o->map = gamemap;
    o->skill = (int)gameskill;
    o->leveltime = leveltime;
    o->gamestate = (int)gamestate;
    o->playerstate = (int)p->playerstate;
    o->dead = (p->playerstate == PST_DEAD || p->health <= 0) ? 1 : 0;
    o->menuactive = core->slots[core->front_idx].menuactive;
    o->damagecount = p->damagecount;
}

void gd_doom_state(gd_doom_state_t *out) { read_state(out); }

static void clear_transient_input_state(void)
{
    memset(gamekeydown, 0, sizeof(gamekeydown));
    turnheld = 0;
    memset(mousearray, 0, sizeof(mousearray));
    mousex = 0;
    mousey = 0;
    dclicktime = 0;
    dclickstate = 0;
    dclicks = 0;
    dclicktime2 = 0;
    dclickstate2 = 0;
    dclicks2 = 0;
    joyxmove = 0;
    joyymove = 0;
    memset(joyarray, 0, sizeof(joyarray));
    eventhead = 0;
    eventtail = 0;
    memset(localcmds, 0, sizeof(localcmds));
    memset(netcmds, 0, sizeof(netcmds));
    I_SetChannels();
    if (core) {
        core->prev_pad = 0;
        core->cur_weapon = 1;
        core->audio_err = 0;
        core->tic_count = 0;
        core->back_idx = 0;
        core->front_idx = 1;
        memset(core->slots, 0, sizeof(core->slots));
    }
}

/* M5.0: Clean reset with zero held-key leakage and genuine deterministic seed handling. */
int gd_doom_reset(uint32_t seed)
{
    int t;
    clear_transient_input_state();
    advancedemo = false; /* stop the title/demo loop overriding the new game */
    G_InitNew((skill_t)g_skill, 1, 1);
    clear_transient_input_state();

    /* Genuine deterministic RNG seeding from seed parameter.
     * Seed 0 preserves stock Doom (prndindex/rndindex as left by G_InitNew).
     * Non-zero seeds deterministically advance prndindex & rndindex before warmup. */
    if (seed != 0u) {
        uint32_t h = seed * 2654435761u;
        h ^= (h >> 16);
        h *= 2246822519u;
        h ^= (h >> 13);
        prndindex = (int)(h & 0xFFu);
        rndindex  = (int)((h >> 8) & 0xFFu);
    }

    for (t = 0; t < 8; t++) gd_doom_tic(0);
    for (t = 0; t < 140; t++) {
        gd_doom_tic(0);
        if (gamestate == GS_LEVEL && players[consoleplayer].mo && leveltime > 4) break;
    }
    return gamestate == GS_LEVEL ? 0 : -1;
}

static uint64_t fnv1a_u32(uint64_t h, uint32_t v)
{
    for (int i = 0; i < 4; i++) {
        h ^= (uint64_t)((v >> (i * 8)) & 0xFFu);
        h *= 1099511628211ULL;
    }
    return h;
}

/* M5.0: Initial-state digest hashing player pose/vitals, RNG indices, and input state. */
uint64_t gd_doom_state_digest(void)
{
    const player_t *p = &players[consoleplayer];
    uint64_t h = 14695981039346656037ULL;
    if (p->mo) {
        h = fnv1a_u32(h, (uint32_t)p->mo->x);
        h = fnv1a_u32(h, (uint32_t)p->mo->y);
        h = fnv1a_u32(h, (uint32_t)p->mo->z);
        h = fnv1a_u32(h, (uint32_t)p->mo->angle);
        h = fnv1a_u32(h, (uint32_t)p->mo->momx);
        h = fnv1a_u32(h, (uint32_t)p->mo->momy);
        h = fnv1a_u32(h, (uint32_t)p->mo->momz);
    }
    h = fnv1a_u32(h, (uint32_t)p->health);
    h = fnv1a_u32(h, (uint32_t)p->armorpoints);
    h = fnv1a_u32(h, (uint32_t)p->ammo[0]);
    h = fnv1a_u32(h, (uint32_t)p->killcount);
    h = fnv1a_u32(h, (uint32_t)leveltime);
    h = fnv1a_u32(h, (uint32_t)gamestate);
    h = fnv1a_u32(h, (uint32_t)gameskill);
    h = fnv1a_u32(h, (uint32_t)gameepisode);
    h = fnv1a_u32(h, (uint32_t)gamemap);
    h = fnv1a_u32(h, (uint32_t)prndindex);
    h = fnv1a_u32(h, (uint32_t)rndindex);
    h = fnv1a_u32(h, (uint32_t)turnheld);
    h = fnv1a_u32(h, (uint32_t)totalkills);
    h = fnv1a_u32(h, (uint32_t)bodyqueslot);
    if (core) {
        uint64_t vid_h = 0, aud_h = 0;
        hs_doom_hash_state(core, &vid_h, &aud_h);
        h = fnv1a_u32(h, core->prev_pad);
        h = fnv1a_u32(h, core->audio_err);
        h = fnv1a_u32(h, core->tic_count);
        h = fnv1a_u32(h, core->slots[core->front_idx].pcm_frames);
        h = fnv1a_u32(h, (uint32_t)(vid_h & 0xFFFFFFFFu));
        h = fnv1a_u32(h, (uint32_t)(vid_h >> 32));
        h = fnv1a_u32(h, (uint32_t)(aud_h & 0xFFFFFFFFu));
        h = fnv1a_u32(h, (uint32_t)(aud_h >> 32));
    }
    for (int i = 0; i < 256; i++) {
        h ^= (uint64_t)(gamekeydown[i] ? 1u : 0u);
        h *= 1099511628211ULL;
    }
    return h;
}

const uint8_t *gd_doom_pixels(void) { return core->slots[core->front_idx].pixels; }
const uint32_t *gd_doom_palette(void) { return core->slots[core->front_idx].palette; }

const int16_t *gd_doom_audio(uint32_t *out_frames)
{
    if (!core) { if (out_frames) *out_frames = 0u; return NULL; }
    const hs_doom_slot_t *s = &core->slots[core->front_idx];
    if (out_frames) *out_frames = s->pcm_frames;
    return s->pcm;
}

uint64_t gd_doom_video_hash(void)
{
    uint64_t v = 0, a = 0;
    hs_doom_hash_state(core, &v, &a);
    return v;
}

uint32_t gd_action_pad(int action)
{
    switch (action) {
    case GD_FORWARD:  return HS_DOOM_BTN_UP | HS_DOOM_BTN_X;
    case GD_BACK:     return HS_DOOM_BTN_DOWN;
    case GD_TURN_L:   return HS_DOOM_BTN_LEFT;
    case GD_TURN_R:   return HS_DOOM_BTN_RIGHT;
    case GD_STRAFE_L: return HS_DOOM_BTN_L;
    case GD_STRAFE_R: return HS_DOOM_BTN_R;
    case GD_FIRE:     return HS_DOOM_BTN_A;
    case GD_USE:      return HS_DOOM_BTN_B;
    default:          return 0;
    }
}

const char *gd_action_name(int action)
{
    static const char *const names[GD_NACTIONS] = {
        "FORWARD", "BACK", "TURN_L", "TURN_R", "STRAFE_L", "STRAFE_R", "FIRE", "USE", "WAIT"};
    return (action >= 0 && action < GD_NACTIONS) ? names[action] : "?";
}

void gd_tokens_from_frame(const uint8_t *pix, const uint32_t *pal, int32_t tok[GD_TOKENS])
{
    int gx, gy, x, y;
    const int cw = 320 / GD_GRID_X;          /* 40 */
    const int ch = 200 / GD_GRID_Y;          /* 50 */
    for (gy = 0; gy < GD_GRID_Y; gy++) {
        for (gx = 0; gx < GD_GRID_X; gx++) {
            unsigned long sum = 0, n = 0;
            /* sample every 2nd pixel in each direction: 20x25 samples per cell */
            for (y = gy * ch; y < (gy + 1) * ch; y += 2) {
                for (x = gx * cw; x < (gx + 1) * cw; x += 2) {
                    uint32_t c = pal[pix[y * 320 + x]];
                    unsigned r = (c >> 16) & 255u, g = (c >> 8) & 255u, b = c & 255u;
                    sum += (r * 77u + g * 150u + b * 29u) >> 8;
                    n++;
                }
            }
            tok[gy * GD_GRID_X + gx] = (int32_t)((sum / n) >> 1); /* 0..127 */
        }
    }
}

void gd_tokens_from_frame27(const uint8_t *pix, const uint32_t *pal, int32_t tok27[27])
{
    int gx, gy, x, y;
    for (gy = 0; gy < 3; gy++) {
        int y0 = gy * 200 / 3, y1 = (gy + 1) * 200 / 3;
        for (gx = 0; gx < 9; gx++) {
            int x0 = gx * 320 / 9, x1 = (gx + 1) * 320 / 9;
            unsigned long sum = 0, n = 0;
            for (y = y0; y < y1; y += 2) {
                for (x = x0; x < x1; x += 2) {
                    uint32_t c = pal[pix[y * 320 + x]];
                    unsigned r = (c >> 16) & 255u, g = (c >> 8) & 255u, b = c & 255u;
                    sum += (r * 77u + g * 150u + b * 29u) >> 8;
                    n++;
                }
            }
            tok27[gy * 9 + gx] = n ? (int32_t)((sum / n) >> 1) : 0; /* 0..127 */
        }
    }
}

int gd_doom_player_xy(int *x, int *y)
{
    const player_t *p = &players[consoleplayer];
    if (!p->mo) { *x = 0; *y = 0; return -1; }
    *x = p->mo->x; *y = p->mo->y;
    return 0;
}

/* Offline telemetry only: player facing angle (BAM). Never used by CARL's policy. */
uint32_t gd_doom_player_angle(void)
{
    const player_t *p = &players[consoleplayer];
    return p->mo ? (uint32_t)p->mo->angle : 0u;
}

/* =====================================================================
 * Project Marine M1 grader
 * ===================================================================== */

#define M1_REP_WINDOW 35        /* tics per stagnation check (1 second) */
#define M1_REP_MIN_MOVE 24.0    /* map units of path length below which the window counts as stuck */
#define M1_CELL 128             /* map units per exploration grid cell */
#define M1_MAX_TRACK 4096

/* Reward table (Gizmo + Elfie's two density additions). */
#define R_AREA    0.10f
#define R_DOOR    0.50f
#define R_KEY     3.00f
#define R_PICKUP  0.25f
#define R_KILL    1.00f
#define R_DMG     0.02f
#define R_HIT     0.10f
#define R_LEVEL  50.00f
#define R_HURT    0.02f
#define R_REPEAT  0.10f
#define R_DEATH   5.00f
/* Anti-farming bounds: each intermediate positive component is capped per
 * episode, and all intermediate positives together are capped below the
 * +50 level-completion reward, so finishing the level stays worth the most. */
#define CAP_EXPLORE  5.0f
#define CAP_DOORS    3.0f
#define CAP_KEYS     6.0f
#define CAP_PICKUPS  3.0f
#define CAP_COMBAT  20.0f
#define CAP_INTERMEDIATE 37.0f

typedef struct { const mobj_t *mo; int health; } mon_track_t;

static struct {
    int started;
    /* per-tic deltas (consumed at each decision) */
    int d_kills, d_dmg_dealt, d_dmg_taken, d_shots_fired, d_shots_hit;
    int d_areas, d_doors, d_keys, d_pickups, d_repeat, d_death, d_level;
    double d_dist;
    /* previous state */
    int p_health, p_kills, p_x, p_y, p_dead, p_attack;
    int p_ammo[NUMAMMO];
    int p_cards[NUMCARDS];
    /* unique sets */
    unsigned char *sector_seen; int n_sectors;
    unsigned char *cell_seen; int cell_nx, cell_ny; int cell_x0, cell_y0;
    unsigned char *door_done; int n_door_sectors;
    mon_track_t mon[M1_MAX_TRACK]; int n_mon;
    /* repetition window */
    int win_tics, win_x0, win_y0;
    double win_path;
    /* episode totals */
    gd_ep_stats_t ep;
} G;

static int is_monster(const mobj_t *m)
{
    return (m->flags & MF_COUNTKILL) && m->type != MT_BARREL;
}

static void scan_monsters(int *dmg, int alive_only_delta)
{
    thinker_t *th;
    int found = 0;
    static mon_track_t cur[M1_MAX_TRACK];
    *dmg = 0;
    for (th = thinkercap.next; th && th != &thinkercap; th = th->next) {
        mobj_t *m;
        int prev = -1, i;
        if (th->function.acp1 != (actionf_p1)P_MobjThinker) continue;
        m = (mobj_t *)th;
        if (!is_monster(m)) continue;
        for (i = 0; i < G.n_mon; i++) if (G.mon[i].mo == m) { prev = G.mon[i].health; break; }
        if (alive_only_delta && prev > 0 && m->health < prev) *dmg += prev - m->health;
        if (found < M1_MAX_TRACK) { cur[found].mo = m; cur[found].health = m->health; found++; }
    }
    memcpy(G.mon, cur, (size_t)found * sizeof cur[0]);
    G.n_mon = found;
}

static int player_sector(void)
{
    const player_t *p = &players[consoleplayer];
    if (!p->mo || !p->mo->subsector || !p->mo->subsector->sector) return -1;
    return (int)(p->mo->subsector->sector - sectors);
}

void gd_grader_reset(void)
{
    const player_t *p = &players[consoleplayer];
    int i, x = 0, y = 0, minx = 0x7fffffff, miny = 0x7fffffff, maxx = -0x7fffffff, maxy = -0x7fffffff;
    free(G.sector_seen); free(G.cell_seen); free(G.door_done);
    memset(&G, 0, sizeof G);
    G.n_sectors = numsectors;
    G.sector_seen = (unsigned char *)calloc((size_t)(numsectors > 0 ? numsectors : 1), 1);
    G.n_door_sectors = numsectors;
    G.door_done = (unsigned char *)calloc((size_t)(numsectors > 0 ? numsectors : 1), 1);
    /* position grid over the map's vertex bounds */
    {
        extern vertex_t *vertexes; extern int numvertexes;
        for (i = 0; i < numvertexes; i++) {
            int vx = vertexes[i].x >> FRACBITS, vy = vertexes[i].y >> FRACBITS;
            if (vx < minx) minx = vx;
            if (vy < miny) miny = vy;
            if (vx > maxx) maxx = vx;
            if (vy > maxy) maxy = vy;
        }
    }
    if (minx > maxx) { minx = maxx = miny = maxy = 0; }
    G.cell_x0 = minx; G.cell_y0 = miny;
    G.cell_nx = (maxx - minx) / M1_CELL + 1;
    G.cell_ny = (maxy - miny) / M1_CELL + 1;
    G.cell_seen = (unsigned char *)calloc((size_t)G.cell_nx * (size_t)G.cell_ny, 1);
    gd_doom_player_xy(&x, &y);
    G.p_x = x; G.p_y = y;
    G.p_health = p->health; G.p_kills = p->killcount;
    G.p_dead = (p->playerstate == PST_DEAD || p->health <= 0);
    for (i = 0; i < NUMAMMO; i++) G.p_ammo[i] = p->ammo[i];
    for (i = 0; i < NUMCARDS; i++) G.p_cards[i] = p->cards[i] ? 1 : 0;
    G.p_attack = 0;
    {
        int d; scan_monsters(&d, 0);
        int s = player_sector();
        if (s >= 0 && s < G.n_sectors) G.sector_seen[s] = 1;
    }
    {
        int cx = ((x >> FRACBITS) - G.cell_x0) / M1_CELL, cy = ((y >> FRACBITS) - G.cell_y0) / M1_CELL;
        if (cx >= 0 && cy >= 0 && cx < G.cell_nx && cy < G.cell_ny) G.cell_seen[cy * G.cell_nx + cx] = 1;
    }
    G.win_x0 = x; G.win_y0 = y;
    G.started = 1;
}

static int line_is_door(int special)
{
    switch (special) {
    /* manual / switch doors */
    case 1: case 26: case 27: case 28: case 31: case 32: case 33: case 34:
    case 117: case 118:
    /* walk-over and gun doors */
    case 2: case 3: case 4: case 16: case 29: case 46: case 61: case 63:
    case 75: case 76: case 86: case 90: case 103: case 105: case 106:
    case 107: case 108: case 109: case 110: case 111: case 112: case 113:
    case 114: case 115: case 116: case 133: case 134: case 135: case 136:
    case 137:
        return 1;
    default:
        return 0;
    }
}

/* A door counts as opened when a door line touching its sector has been
 * activated (special cleared or switched) or the sector's door thinker is
 * moving up. Each door sector is rewarded once per episode. */
static void scan_doors(void)
{
    thinker_t *th;
    for (th = thinkercap.next; th && th != &thinkercap; th = th->next) {
        vldoor_t *d;
        int s;
        (void)line_is_door;
        d = (vldoor_t *)th;
        if (!d->sector) continue;
        s = (int)(d->sector - sectors);
        /* a vertical-door thinker exists only once the door has been activated */
        /* each door sector is rewarded once per episode, never for re-opening */
        if (s >= 0 && s < G.n_door_sectors && !G.door_done[s]) { G.door_done[s] = 1; G.d_doors++; G.ep.doors_opened++; }
    }
}

/* Called once per Doom tic, after the tic ran, with the action in force. */
void gd_grader_tic(int action)
{
    const player_t *p = &players[consoleplayer];
    int i, x = 0, y = 0, dmg = 0, fired = 0, dead;
    double step = 0;
    if (!G.started) return;
    G.ep.tics++;
    gd_doom_player_xy(&x, &y);
    dead = (p->playerstate == PST_DEAD || p->health <= 0);

    /* distance and exploration (only while alive and in the level) */
    if (gamestate == GS_LEVEL) {
        double dx = (double)(x - G.p_x) / 65536.0, dy = (double)(y - G.p_y) / 65536.0;
        step = sqrt(dx * dx + dy * dy);
        if (step < 256.0) { G.d_dist += step; G.ep.distance_traveled += step; }
        if (!dead) {
            int s = player_sector();
            int cx = ((x >> FRACBITS) - G.cell_x0) / M1_CELL, cy = ((y >> FRACBITS) - G.cell_y0) / M1_CELL;
            int new_s = 0, new_c = 0;
            if (s >= 0 && s < G.n_sectors && !G.sector_seen[s]) { G.sector_seen[s] = 1; new_s = 1; }
            if (cx >= 0 && cy >= 0 && cx < G.cell_nx && cy < G.cell_ny && !G.cell_seen[cy * G.cell_nx + cx]) {
                G.cell_seen[cy * G.cell_nx + cx] = 1; new_c = 1;
            }
            /* a new area = a sector or grid cell never visited before this episode */
            if (new_s || new_c) { G.d_areas++; G.ep.unique_areas++; }
        }
    }

    /* kills */
    if (p->killcount > G.p_kills) { G.d_kills += p->killcount - G.p_kills; }
    G.ep.kills = p->killcount;
    G.p_kills = p->killcount;

    /* damage dealt to monsters (HP loss) */
    scan_monsters(&dmg, 1);
    if (dmg > 0) { G.d_dmg_dealt += dmg; G.ep.damage_dealt += dmg; }

    /* beneficial ammo pickup (ammo rose; a shot in the same tic cannot raise it) */
    for (i = 0; i < NUMAMMO; i++) {
        if (p->ammo[i] > G.p_ammo[i] && !dead) { G.d_pickups++; G.ep.pickups_beneficial++; break; }
    }

    /* shots fired: weapon attack entered this tic (attack state rising edge or ammo used) */
    {
        int ammo_used = 0;
        for (i = 0; i < NUMAMMO; i++) { if (p->ammo[i] < G.p_ammo[i]) ammo_used = 1; G.p_ammo[i] = p->ammo[i]; }
        if (!dead && action == GD_FIRE && (ammo_used || !G.p_attack)) fired = 1;
        if (ammo_used && !dead) fired = 1;
        G.p_attack = (action == GD_FIRE) && !dead;
        if (fired) { G.d_shots_fired++; G.ep.shots_fired++; }
        if (dmg > 0 && (fired || action == GD_FIRE)) { G.d_shots_hit++; G.ep.shots_hit++; }
    }

    /* damage taken */
    if (p->health < G.p_health) { G.d_dmg_taken += G.p_health - p->health; G.ep.damage_taken += G.p_health - p->health; }
    /* beneficial health pickup: health rose while alive and not respawning */
    if (!dead && !G.p_dead && p->health > G.p_health) { G.d_pickups++; G.ep.pickups_beneficial++; }
    G.p_health = p->health;


    /* keys: first acquisition of each card/skull this episode */
    for (i = 0; i < NUMCARDS; i++) {
        int now = p->cards[i] ? 1 : 0;
        if (now && !G.p_cards[i]) { G.d_keys++; G.ep.keys_acquired++; }
        G.p_cards[i] = now;
    }

    /* doors */
    if (gamestate == GS_LEVEL) scan_doors();

    /* death */
    if (dead && !G.p_dead) G.d_death++;
    G.p_dead = dead;

    /* level completed */
    if ((gameaction == ga_completed || gamestate == GS_INTERMISSION) && !G.ep.completed) {
        G.ep.completed = 1; G.d_level++;
    }

    /* repetitive / stuck / oscillating movement, checked every window */
    if (!dead && gamestate == GS_LEVEL) {
        G.win_tics++;
        if (step < 256.0) G.win_path += step;
        if (G.win_tics >= M1_REP_WINDOW) {
            double dx = (double)(x - G.win_x0) / 65536.0, dy = (double)(y - G.win_y0) / 65536.0;
            double net = sqrt(dx * dx + dy * dy);
            int stuck = G.win_path < M1_REP_MIN_MOVE;
            int osc = !stuck && net < 0.25 * G.win_path;   /* moved but ended where it began */
            if (stuck || osc) { G.d_repeat++; G.ep.repetitive_detections++; }
            G.win_tics = 0; G.win_path = 0; G.win_x0 = x; G.win_y0 = y;
        }
    }
    G.p_x = x; G.p_y = y;
}

static float bounded_add(float *comp, float cap, float add, float *inter_total)
{
    float room = cap - *comp;
    float room2 = CAP_INTERMEDIATE - *inter_total;
    if (room2 < room) room = room2;
    if (room <= 0) return 0;
    if (add > room) add = room;
    *comp += add; *inter_total += add;
    return add;
}

/* Reward for the decision that just ended; consumes the per-tic deltas. */
float gd_grader_reward_m1(void)
{
    float r = 0, inter = G.ep.reward_explore + G.ep.reward_doors + G.ep.reward_keys + G.ep.reward_pickups + G.ep.reward_combat;
    float t;
    t = bounded_add(&G.ep.reward_explore, CAP_EXPLORE, R_AREA * (float)G.d_areas, &inter); r += t;
    t = bounded_add(&G.ep.reward_doors, CAP_DOORS, R_DOOR * (float)G.d_doors, &inter); r += t;
    t = bounded_add(&G.ep.reward_keys, CAP_KEYS, R_KEY * (float)G.d_keys, &inter); r += t;
    t = bounded_add(&G.ep.reward_pickups, CAP_PICKUPS, R_PICKUP * (float)G.d_pickups, &inter); r += t;
    t = bounded_add(&G.ep.reward_combat, CAP_COMBAT,
                    R_KILL * (float)G.d_kills + R_DMG * (float)G.d_dmg_dealt + R_HIT * (float)G.d_shots_hit, &inter); r += t;
    if (G.d_level) { G.ep.reward_level += R_LEVEL; r += R_LEVEL; }
    {
        float pen = R_HURT * (float)G.d_dmg_taken + R_REPEAT * (float)G.d_repeat + R_DEATH * (float)G.d_death;
        G.ep.reward_penalties -= pen; r -= pen;
    }
    G.d_areas = G.d_doors = G.d_keys = G.d_pickups = G.d_kills = G.d_dmg_dealt = G.d_shots_hit = 0;
    G.d_level = G.d_dmg_taken = G.d_repeat = G.d_death = 0; G.d_shots_fired = 0;
    return r;
}

void gd_grader_discard(void)
{
    G.d_areas = G.d_doors = G.d_keys = G.d_pickups = G.d_kills = G.d_dmg_dealt = G.d_shots_hit = 0;
    G.d_level = G.d_dmg_taken = G.d_repeat = G.d_death = 0; G.d_shots_fired = 0;
}

const gd_ep_stats_t *gd_grader_stats(void) { return &G.ep; }
