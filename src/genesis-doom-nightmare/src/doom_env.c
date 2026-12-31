/* doom_env.c - Nightmare Doom environment on the pure-C hs-doom core.
 * Single instance per process (classic Doom globals). Reads player state
 * straight from the core's globals; starts levels with G_DeferedInitNew. */
#include "genesis_doom.h"
#include "genesis/gen_genesis.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hs_doom.h"
#include "doomstat.h"
#include "d_player.h"
#include "p_mobj.h"
#include "d_event.h"
#include "m_random.h"

extern boolean advancedemo;
extern void G_InitNew(skill_t skill, int episode, int map);

/* hs-doom input, audio, and RNG globals cleared on reset (Priority 1.5 isolation) */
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
extern void I_SetChannels(void);

static hs_doom_t *core;
static int g_skill = 4; /* sk_nightmare */

int gd_doom_open(const char *wad_path, int skill)
{
    hs_doom_t *fresh = (hs_doom_t *)calloc(1, sizeof(hs_doom_t));
    hs_doom_config_t cfg;
    GEN_ASSERT(wad_path != NULL);
    GEN_ASSERT(core == NULL);
    if (!fresh) return -1;
    core = fresh;
    memset(&cfg, 0, sizeof(cfg));
    cfg.wad_path = wad_path;
    cfg.zone_mb = 16;
    cfg.quiet = 1;
    if (skill < 1) skill = 1;
    if (skill > 5) skill = 5;
    g_skill = skill - 1; /* -skill 5 == sk_nightmare (4) */
    GEN_ASSERT(g_skill >= 0 && g_skill <= 4);
    if (hs_doom_init(core, &cfg) != 0) {
        fprintf(stderr, "hs_doom_init failed: %s\n", core->error_msg);
        free(core);
        core = NULL;
        return -1;
    }
    GEN_ASSERT(core != NULL);
    return 0;
}

void gd_doom_close(void)
{
    if (core) { hs_doom_shutdown(core); free(core); core = NULL; }
    GEN_ASSERT(core == NULL);
}

int gd_doom_tic(uint32_t pad)
{
    GEN_ASSERT(core != NULL);
    hs_doom_step_cpu_phase(core, pad, 0);
    hs_doom_commit_phase(core);
    GEN_ASSERT(core->front_idx == 0 || core->front_idx == 1);
    if (core->error_code != 0) {
        fprintf(stderr, "hs_doom error %d: %s\n", core->error_code, core->error_msg);
        return -1;
    }
    return 0;
}

int gd_doom_error(void)
{
    return core ? core->error_code : -1;
}

static void read_state(gd_doom_state_t *o)
{
    GEN_ASSERT(o != NULL);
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
    GEN_ASSERT(o->dead == 0 || o->dead == 1);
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

/* Clean reset with Priority 1.5 input/audio/mixer isolation and deterministic seeding. */
int gd_doom_reset(uint32_t episode_index)
{
    int t;
    GEN_ASSERT(core != NULL);
    clear_transient_input_state();
    advancedemo = false; /* stop the title/demo loop overriding the new game */
    G_InitNew((skill_t)g_skill, 1, 1);
    clear_transient_input_state();
    if (episode_index != 0u) {
        uint32_t h = episode_index * 2654435761u;
        h ^= (h >> 16);
        h *= 2246822519u;
        h ^= (h >> 13);
        prndindex = (int)(h & 0xFFu);
        rndindex  = (int)((h >> 8) & 0xFFu);
    }
    for (t = 0; t < 8; t++) {
        if (gd_doom_tic(0) != 0) return -1;
    }
    for (t = 0; t < 140; t++) {
        if (gd_doom_tic(0) != 0) return -1;
        if (gamestate == GS_LEVEL && players[consoleplayer].mo && leveltime > 4) break;
    }
    GEN_ASSERT(t <= 140);
    return (gamestate == GS_LEVEL && core->error_code == 0) ? 0 : -1;
}

const uint8_t *gd_doom_pixels(void)
{
    GEN_ASSERT(core != NULL);
    return core->slots[core->front_idx].pixels;
}
const uint32_t *gd_doom_palette(void)
{
    GEN_ASSERT(core != NULL);
    return core->slots[core->front_idx].palette;
}

uint64_t gd_doom_video_hash(void)
{
    GEN_ASSERT(core != NULL);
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
    GEN_ASSERT(pix != NULL && pal != NULL && tok != NULL);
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
            GEN_ASSERT(n > 0);
            tok[gy * GD_GRID_X + gx] = (int32_t)((sum / n) >> 1); /* 0..127 */
            GEN_ASSERT(tok[gy * GD_GRID_X + gx] >= 0 && tok[gy * GD_GRID_X + gx] <= 127);
        }
    }
}

int gd_doom_player_xy(int *x, int *y)
{
    GEN_ASSERT(x != NULL && y != NULL);
    const player_t *p = &players[consoleplayer];
    if (!p->mo) { *x = 0; *y = 0; return -1; }
    *x = p->mo->x; *y = p->mo->y;
    return 0;
}
