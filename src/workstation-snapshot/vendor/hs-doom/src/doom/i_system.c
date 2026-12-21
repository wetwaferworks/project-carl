/* SPDX-License-Identifier: GPL-2.0-only
 * i_system.c — Zero-mutex deterministic HandshakeOS system layer for Doom.
 * Replaces X11/Unix gettimeofday/usleep/exit with virtual tic clock and
 * clean zone allocation.
 */
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <setjmp.h>

#include "doomdef.h"
#include "m_misc.h"
#include "i_video.h"
#include "i_sound.h"
#include "d_net.h"
#include "g_game.h"
#include "i_system.h"

int mb_used = 8;

/* Deterministic virtual tic clock driven strictly by hs_doom_step_cpu_phase */
static int      g_virtual_tic = 0;
static byte    *g_zone_ptr    = NULL;
static int      g_quiet       = 0;

/* Optional error recovery jump buffer so I_Error never kills HandshakeOS PID 1 */
jmp_buf  g_hs_doom_err_jmp;
int      g_hs_doom_err_armed = 0;
char     g_hs_doom_err_msg[256] = {0};

void hs_doom_sys_reset_clock(void)
{
    g_virtual_tic = 0;
}

void hs_doom_sys_advance_tic(void)
{
    g_virtual_tic++;
}

void hs_doom_sys_set_quiet(int quiet)
{
    g_quiet = quiet;
}

void hs_doom_sys_free_zone(void)
{
    if (g_zone_ptr) {
        free(g_zone_ptr);
        g_zone_ptr = NULL;
    }
}

void I_Tactile(int on, int off, int total)
{
    (void)on; (void)off; (void)total;
}

ticcmd_t emptycmd;
ticcmd_t *I_BaseTiccmd(void)
{
    return &emptycmd;
}

int I_GetHeapSize(void)
{
    return mb_used * 1024 * 1024;
}

byte *I_ZoneBase(int *size)
{
    *size = mb_used * 1024 * 1024;
    if (g_zone_ptr) {
        free(g_zone_ptr);
        g_zone_ptr = NULL;
    }
    g_zone_ptr = (byte *)malloc((size_t)(*size));
    if (!g_zone_ptr) {
        I_Error("I_ZoneBase: failed to allocate %d MiB", mb_used);
    }
    memset(g_zone_ptr, 0, (size_t)(*size));
    return g_zone_ptr;
}

int I_GetTime(void)
{
    return g_virtual_tic;
}

void I_Init(void)
{
    I_InitSound();
}

void I_Quit(void)
{
    D_QuitNetGame();
    I_ShutdownSound();
    I_ShutdownMusic();
    I_ShutdownGraphics();
    if (g_hs_doom_err_armed) {
        snprintf(g_hs_doom_err_msg, sizeof(g_hs_doom_err_msg), "I_Quit called");
        longjmp(g_hs_doom_err_jmp, 2);
    }
}

void I_WaitVBL(int count)
{
    (void)count;
}

void I_BeginRead(void) {}
void I_EndRead(void) {}

byte *I_AllocLow(int length)
{
    byte *mem = (byte *)malloc((size_t)length);
    if (mem) memset(mem, 0, (size_t)length);
    return mem;
}

void I_Error(char *error, ...)
{
    va_list argptr;
    va_start(argptr, error);
    vsnprintf(g_hs_doom_err_msg, sizeof(g_hs_doom_err_msg), error, argptr);
    va_end(argptr);

    if (!g_quiet) {
        fprintf(stderr, "hs-doom Error: %s\n", g_hs_doom_err_msg);
    }

    if (g_hs_doom_err_armed) {
        longjmp(g_hs_doom_err_jmp, 1);
    }
    exit(-1);
}
