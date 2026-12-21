/* SPDX-License-Identifier: GPL-2.0-only
 * hs_doom_rg35.c - Live Linux frontend for the hs-doom core on the RG35XX.
 *
 * Runs the pure-C hs-doom core at the authentic 35 Hz Doom tic rate and shows
 * it on the Linux framebuffer (/dev/fb0), reads the handheld controls from
 * /dev/input/event*, and plays sound through OSS (/dev/dsp) or the kernel
 * ALSA interface (/dev/snd/pcmC*D*p). Uses only libc and Linux kernel calls,
 * so it can be linked statically and does not depend on SDL or ALSA libraries.
 *
 * Usage:
 *   hs_doom_rg35 [path/to/IWAD.wad] [--headless-test N] [--wad path]
 *   In a build with an IWAD linked in, the WAD path is optional.
 *
 * Exit: hold SELECT and START together, or press the Menu (MODE) button.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/fb.h>
#include <linux/input.h>
#include <linux/soundcard.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "hs_doom.h"

#ifdef HS_DOOM_EMBEDDED_WAD
extern const unsigned char hs_embedded_wad[];
extern const unsigned long hs_embedded_wad_len;
#endif

/* ---------------- ALSA kernel ABI (subset, no libasound) ---------------- */
struct hs_mask { uint32_t bits[8]; };            /* 256 bits */
struct hs_interval { uint32_t min, max; uint32_t flags; };
struct hs_hw_params {
    uint32_t flags;
    struct hs_mask masks[3];
    struct hs_mask mres[5];
    struct hs_interval intervals[12];
    struct hs_interval ires[9];
    uint32_t rmask, cmask, info, msbits, rate_num, rate_den;
    uint64_t fifo_size;
    unsigned char reserved[64];
};
struct hs_sw_params {
    int32_t tstamp_mode;
    uint32_t period_step;
    uint32_t sleep_min;
    uint64_t avail_min;
    uint64_t xfer_align;
    uint64_t start_threshold;
    uint64_t stop_threshold;
    uint64_t silence_threshold;
    uint64_t silence_size;
    uint64_t boundary;
    uint64_t proto_or_pads;
    unsigned char reserved[56];
};
struct hs_xferi { int64_t result; void *buf; uint64_t frames; };
#define HS_ALSA_HW_REFINE   _IOWR('A', 0x10, struct hs_hw_params)
#define HS_ALSA_HW_PARAMS   _IOWR('A', 0x11, struct hs_hw_params)
#define HS_ALSA_SW_PARAMS   _IOWR('A', 0x13, struct hs_sw_params)
#define HS_ALSA_PREPARE     _IO('A', 0x40)
#define HS_ALSA_DROP        _IO('A', 0x43)
#define HS_ALSA_WRITEI      _IOW('A', 0x50, struct hs_xferi)
/* interval indexes: 8 sample bits, 9 frame bits, 10 channels, 11 rate, 12 period size, 13 buffer size */
#define HS_IV(n) ((n) - 8)
/* mask indexes: 0 access, 1 format, 2 subformat */
#define HS_ACCESS_RW_INTERLEAVED 3
#define HS_FORMAT_S16_LE 2

/* ---------------- globals ---------------- */
static volatile sig_atomic_t g_quit = 0;
static void on_signal(int s) { (void)s; g_quit = 1; }

/* framebuffer */
static int fb_fd = -1;
static uint8_t *fb_mem = NULL;
static size_t fb_map_len = 0;
static struct fb_var_screeninfo vinfo;
static struct fb_fix_screeninfo finfo;
static int fb_pages = 1;
static int fb_page = 0;
static uint32_t out_x0, out_y0, out_w, out_h;   /* destination rectangle */

/* audio */
static int aud_fd = -1;
static int aud_alsa = 0;

/* input */
#define MAX_DEVS 16
static int in_fd[MAX_DEVS];
static int in_count = 0;
static uint32_t key_bits = 0;     /* buttons from EV_KEY */
static uint32_t hat_bits = 0;     /* D-pad from ABS_HAT */
static uint32_t stick_bits = 0;   /* D-pad from left analog stick */
static int sel_down = 0, start_down = 0;

static uint64_t now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

/* ---------------- framebuffer ---------------- */
static int fb_open(void)
{
    fb_fd = open("/dev/fb0", O_RDWR);
    if (fb_fd < 0) { fprintf(stderr, "video: cannot open /dev/fb0: %s\n", strerror(errno)); return -1; }
    if (ioctl(fb_fd, FBIOGET_VSCREENINFO, &vinfo) < 0 || ioctl(fb_fd, FBIOGET_FSCREENINFO, &finfo) < 0) {
        fprintf(stderr, "video: framebuffer query failed: %s\n", strerror(errno));
        close(fb_fd); fb_fd = -1; return -1;
    }
    if (vinfo.bits_per_pixel != 32 && vinfo.bits_per_pixel != 16) {
        fprintf(stderr, "video: unsupported %u bpp framebuffer\n", vinfo.bits_per_pixel);
        close(fb_fd); fb_fd = -1; return -1;
    }
    fb_map_len = finfo.smem_len ? finfo.smem_len : (size_t)finfo.line_length * vinfo.yres_virtual;
    fb_mem = mmap(NULL, fb_map_len, PROT_READ | PROT_WRITE, MAP_SHARED, fb_fd, 0);
    if (fb_mem == MAP_FAILED) {
        fprintf(stderr, "video: framebuffer mmap failed: %s\n", strerror(errno));
        fb_mem = NULL; close(fb_fd); fb_fd = -1; return -1;
    }
    fb_pages = (vinfo.yres_virtual >= 2 * vinfo.yres) ? 2 : 1;
    fb_page = 0;

    /* Fit 640x480 into the screen, keeping 4:3, centered. 1:1 on 640x480. */
    if (vinfo.xres == HS_DOOM_FB_W && vinfo.yres == HS_DOOM_FB_H) {
        out_w = HS_DOOM_FB_W; out_h = HS_DOOM_FB_H;
    } else {
        uint32_t w = vinfo.xres;
        uint32_t h = w * 3u / 4u;
        if (h > vinfo.yres) { h = vinfo.yres; w = h * 4u / 3u; }
        out_w = w ? w : 1; out_h = h ? h : 1;
    }
    out_x0 = (vinfo.xres - out_w) / 2u;
    out_y0 = (vinfo.yres - out_h) / 2u;
    printf("video: /dev/fb0 %ux%u %u bpp stride %u, %s buffering, draw area %ux%u at %u,%u\n",
           vinfo.xres, vinfo.yres, vinfo.bits_per_pixel, finfo.line_length,
           fb_pages == 2 ? "double" : "single", out_w, out_h, out_x0, out_y0);
    return 0;
}

static inline uint32_t pack_pixel(uint32_t xrgb)
{
    uint32_t r = (xrgb >> 16) & 0xFFu, g = (xrgb >> 8) & 0xFFu, b = xrgb & 0xFFu;
    if (vinfo.bits_per_pixel == 16) {
        return ((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3);
    }
    return ((r >> (8u - vinfo.red.length)) << vinfo.red.offset) |
           ((g >> (8u - vinfo.green.length)) << vinfo.green.offset) |
           ((b >> (8u - vinfo.blue.length)) << vinfo.blue.offset);
}

static void fb_present(const uint32_t *src)
{
    if (!fb_mem) return;
    uint32_t bpp = vinfo.bits_per_pixel / 8u;
    uint32_t page_y = (fb_pages == 2) ? (uint32_t)(1 - fb_page) * vinfo.yres : (uint32_t)vinfo.yoffset;
    uint32_t xoff = (fb_pages == 2) ? 0u : (uint32_t)vinfo.xoffset;
    int scaled = !(out_w == HS_DOOM_FB_W && out_h == HS_DOOM_FB_H);

    /* clear borders when the picture does not fill the screen */
    if (out_w != vinfo.xres || out_h != vinfo.yres) {
        for (uint32_t y = 0; y < vinfo.yres; y++)
            memset(fb_mem + (size_t)(page_y + y) * finfo.line_length + (size_t)xoff * bpp, 0, (size_t)vinfo.xres * bpp);
    }

    for (uint32_t y = 0; y < out_h; y++) {
        uint32_t sy = scaled ? (uint32_t)((uint64_t)y * HS_DOOM_FB_H / out_h) : y;
        const uint32_t *srow = src + (size_t)sy * HS_DOOM_FB_W;
        uint8_t *drow = fb_mem + (size_t)(page_y + out_y0 + y) * finfo.line_length + (size_t)(xoff + out_x0) * bpp;
        if (!scaled && vinfo.bits_per_pixel == 32 &&
            vinfo.red.offset == 16 && vinfo.green.offset == 8 && vinfo.blue.offset == 0 &&
            vinfo.red.length == 8) {
            memcpy(drow, srow, (size_t)HS_DOOM_FB_W * 4u);   /* XRGB8888 == memory B,G,R,X */
            continue;
        }
        for (uint32_t x = 0; x < out_w; x++) {
            uint32_t sx = scaled ? (uint32_t)((uint64_t)x * HS_DOOM_FB_W / out_w) : x;
            uint32_t p = pack_pixel(srow[sx]);
            if (bpp == 4) memcpy(drow + (size_t)x * 4u, &p, 4);
            else { uint16_t p16 = (uint16_t)p; memcpy(drow + (size_t)x * 2u, &p16, 2); }
        }
    }

    if (fb_pages == 2) {
        struct fb_var_screeninfo pan = vinfo;
        pan.xoffset = 0;
        pan.yoffset = (uint32_t)(1 - fb_page) * vinfo.yres;
        if (ioctl(fb_fd, FBIOPAN_DISPLAY, &pan) == 0) fb_page = 1 - fb_page;
    }
}

static void fb_close(void)
{
    if (fb_mem) { munmap(fb_mem, fb_map_len); fb_mem = NULL; }
    if (fb_fd >= 0) { close(fb_fd); fb_fd = -1; }
}

/* ---------------- input ---------------- */
static int test_bit(const unsigned long *arr, int bit)
{
    return (arr[bit / (8 * (int)sizeof(unsigned long))] >> (bit % (8 * (int)sizeof(unsigned long)))) & 1;
}

static void input_open(void)
{
    char path[64];
    for (int i = 0; i < 16 && in_count < MAX_DEVS; i++) {
        snprintf(path, sizeof(path), "/dev/input/event%d", i);
        int fd = open(path, O_RDONLY | O_NONBLOCK);
        if (fd < 0) continue;
        unsigned long evbits[(EV_MAX + 1) / (8 * sizeof(unsigned long)) + 1];
        memset(evbits, 0, sizeof(evbits));
        if (ioctl(fd, EVIOCGBIT(0, sizeof(evbits)), evbits) < 0 ||
            !(test_bit(evbits, EV_KEY) || test_bit(evbits, EV_ABS))) {
            close(fd);
            continue;
        }
        char name[128] = "?";
        ioctl(fd, EVIOCGNAME(sizeof(name)), name);
        printf("input: %s \"%s\"\n", path, name);
        in_fd[in_count++] = fd;
    }
    if (!in_count) fprintf(stderr, "input: no readable /dev/input/event* devices\n");
}

static void set_bit_state(uint32_t *bits, uint32_t mask, int down)
{
    if (down) *bits |= mask; else *bits &= ~mask;
}

static void input_key(unsigned code, int down)
{
    switch (code) {
    case KEY_UP: case BTN_DPAD_UP: set_bit_state(&key_bits, HS_DOOM_BTN_UP, down); break;
    case KEY_DOWN: case BTN_DPAD_DOWN: set_bit_state(&key_bits, HS_DOOM_BTN_DOWN, down); break;
    case KEY_LEFT: case BTN_DPAD_LEFT: set_bit_state(&key_bits, HS_DOOM_BTN_LEFT, down); break;
    case KEY_RIGHT: case BTN_DPAD_RIGHT: set_bit_state(&key_bits, HS_DOOM_BTN_RIGHT, down); break;
    case BTN_SOUTH: case KEY_LEFTCTRL: set_bit_state(&key_bits, HS_DOOM_BTN_A, down); break;  /* A: fire */
    case BTN_EAST: case KEY_LEFTALT: set_bit_state(&key_bits, HS_DOOM_BTN_B, down); break;    /* B: use */
    case BTN_NORTH: case KEY_LEFTSHIFT: set_bit_state(&key_bits, HS_DOOM_BTN_X, down); break; /* X: run */
    case BTN_WEST: case KEY_SPACE: set_bit_state(&key_bits, HS_DOOM_BTN_Y, down); break;      /* Y: next weapon */
    case BTN_TL: case KEY_Q: set_bit_state(&key_bits, HS_DOOM_BTN_L, down); break;
    case BTN_TR: case KEY_E: set_bit_state(&key_bits, HS_DOOM_BTN_R, down); break;
    case BTN_TL2: set_bit_state(&key_bits, HS_DOOM_BTN_L2, down); break;
    case BTN_TR2: set_bit_state(&key_bits, HS_DOOM_BTN_R2, down); break;
    case BTN_START: case KEY_ENTER: set_bit_state(&key_bits, HS_DOOM_BTN_START, down); start_down = down; break;
    case BTN_SELECT: case KEY_TAB: set_bit_state(&key_bits, HS_DOOM_BTN_SELECT, down); sel_down = down; break;
    case BTN_MODE: case KEY_ESC: if (down) g_quit = 1; break;
    default: break;
    }
}

static int32_t abs_center_zone(int fd, unsigned code, int32_t value, int *dir)
{
    struct input_absinfo ai;
    *dir = 0;
    if (ioctl(fd, EVIOCGABS(code), &ai) < 0) return 0;
    int32_t mid = (ai.minimum + ai.maximum) / 2;
    int32_t zone = (ai.maximum - ai.minimum) / 4;
    if (zone <= 0) zone = 1;
    if (value < mid - zone) *dir = -1;
    else if (value > mid + zone) *dir = 1;
    return 0;
}

static void input_poll(void)
{
    struct input_event ev;
    for (int d = 0; d < in_count; d++) {
        while (read(in_fd[d], &ev, sizeof(ev)) == (ssize_t)sizeof(ev)) {
            if (ev.type == EV_KEY) {
                input_key(ev.code, ev.value != 0);
            } else if (ev.type == EV_ABS) {
                int dir = 0;
                if (ev.code == ABS_HAT0X) {
                    set_bit_state(&hat_bits, HS_DOOM_BTN_LEFT, ev.value < 0);
                    set_bit_state(&hat_bits, HS_DOOM_BTN_RIGHT, ev.value > 0);
                } else if (ev.code == ABS_HAT0Y) {
                    set_bit_state(&hat_bits, HS_DOOM_BTN_UP, ev.value < 0);
                    set_bit_state(&hat_bits, HS_DOOM_BTN_DOWN, ev.value > 0);
                } else if (ev.code == ABS_X) {
                    abs_center_zone(in_fd[d], ABS_X, ev.value, &dir);
                    set_bit_state(&stick_bits, HS_DOOM_BTN_LEFT, dir < 0);
                    set_bit_state(&stick_bits, HS_DOOM_BTN_RIGHT, dir > 0);
                } else if (ev.code == ABS_Y) {
                    abs_center_zone(in_fd[d], ABS_Y, ev.value, &dir);
                    set_bit_state(&stick_bits, HS_DOOM_BTN_UP, dir < 0);
                    set_bit_state(&stick_bits, HS_DOOM_BTN_DOWN, dir > 0);
                }
            }
        }
    }
    if (sel_down && start_down) g_quit = 1;
}

static void input_close(void)
{
    for (int d = 0; d < in_count; d++) close(in_fd[d]);
    in_count = 0;
}

/* ---------------- audio ---------------- */
static void alsa_setup_hw(struct hs_hw_params *p)
{
    memset(p, 0, sizeof(*p));
    memset(p->masks, 0xFF, sizeof(p->masks));
    for (int i = 0; i < 12; i++) { p->intervals[i].min = 0; p->intervals[i].max = 0xFFFFFFFFu; }
    p->rmask = ~0u;
    p->cmask = 0;
    p->info = ~0u;
}

static void mask_only(struct hs_mask *m, unsigned bit)
{
    memset(m, 0, sizeof(*m));
    m->bits[bit / 32] = 1u << (bit % 32);
}

static void iv_only(struct hs_interval *iv, uint32_t v)
{
    iv->min = v; iv->max = v; iv->flags = 4u; /* integer */
}

static int alsa_open(void)
{
    char path[64];
    for (int card = 0; card < 2; card++) {
        for (int dev = 0; dev < 2; dev++) {
            snprintf(path, sizeof(path), "/dev/snd/pcmC%dD%dp", card, dev);
            int fd = open(path, O_WRONLY | O_NONBLOCK);
            if (fd < 0) continue;
            struct hs_hw_params hw;
            alsa_setup_hw(&hw);
            mask_only(&hw.masks[0], HS_ACCESS_RW_INTERLEAVED);
            mask_only(&hw.masks[1], HS_FORMAT_S16_LE);
            mask_only(&hw.masks[2], 0);
            iv_only(&hw.intervals[HS_IV(10)], 2);      /* stereo */
            iv_only(&hw.intervals[HS_IV(11)], 48000);  /* 48 kHz */
            hw.intervals[HS_IV(12)].min = 256;  hw.intervals[HS_IV(12)].max = 2048;
            hw.intervals[HS_IV(13)].min = 2048; hw.intervals[HS_IV(13)].max = 16384;
            if (ioctl(fd, HS_ALSA_HW_PARAMS, &hw) < 0) {
                fprintf(stderr, "audio: %s rejected 48 kHz stereo S16_LE: %s\n", path, strerror(errno));
                close(fd);
                continue;
            }
            struct hs_sw_params sw;
            memset(&sw, 0, sizeof(sw));
            sw.avail_min = 1;
            sw.start_threshold = 1372 * 2;
            sw.stop_threshold = 16384;
            sw.boundary = 0x40000000ull;
            ioctl(fd, HS_ALSA_SW_PARAMS, &sw);
            ioctl(fd, HS_ALSA_PREPARE);
            aud_fd = fd; aud_alsa = 1;
            printf("audio: %s (ALSA, 48 kHz stereo)\n", path);
            return 0;
        }
    }
    return -1;
}

static int oss_open(void)
{
    int fd = open("/dev/dsp", O_WRONLY | O_NONBLOCK);
    if (fd < 0) return -1;
    int v = AFMT_S16_LE;
    if (ioctl(fd, SNDCTL_DSP_SETFMT, &v) < 0 || v != AFMT_S16_LE) { close(fd); return -1; }
    v = 2;
    if (ioctl(fd, SNDCTL_DSP_CHANNELS, &v) < 0 || v != 2) { close(fd); return -1; }
    v = 48000;
    if (ioctl(fd, SNDCTL_DSP_SPEED, &v) < 0) { close(fd); return -1; }
    aud_fd = fd; aud_alsa = 0;
    printf("audio: /dev/dsp (OSS, %d Hz stereo)\n", v);
    return 0;
}

static void audio_open(void)
{
    if (oss_open() == 0) return;
    if (alsa_open() == 0) return;
    printf("audio: no usable sound device, running silent\n");
}

static void audio_write(const int16_t *pcm, uint32_t frames)
{
    if (aud_fd < 0 || !frames) return;
    if (aud_alsa) {
        struct hs_xferi x;
        x.result = 0; x.buf = (void *)pcm; x.frames = frames;
        if (ioctl(aud_fd, HS_ALSA_WRITEI, &x) < 0 && errno == EPIPE) {
            ioctl(aud_fd, HS_ALSA_PREPARE);   /* underrun: restart */
        }
    } else {
        ssize_t n = write(aud_fd, pcm, (size_t)frames * 4u);
        (void)n;   /* non-blocking: drop if the buffer is full */
    }
}

static void audio_close(void)
{
    if (aud_fd >= 0) {
        if (aud_alsa) ioctl(aud_fd, HS_ALSA_DROP);
        close(aud_fd);
        aud_fd = -1;
    }
}

/* ---------------- main ---------------- */
static void usage(const char *me)
{
    fprintf(stderr, "Usage: %s [path/to/IWAD.wad] [--headless-test N] [--wad path]\n", me);
}

int main(int argc, char **argv)
{
    const char *wad_path = NULL;
    long headless = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--headless-test") == 0 && i + 1 < argc) headless = atol(argv[++i]);
        else if (strcmp(argv[i], "--wad") == 0 && i + 1 < argc) wad_path = argv[++i];
        else if (argv[i][0] != '-' && !wad_path) wad_path = argv[i];
        else { usage(argv[0]); return 1; }
    }

    hs_doom_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    uint8_t *wad_copy = NULL;
#ifdef HS_DOOM_EMBEDDED_WAD
    if (!wad_path) {
        wad_copy = (uint8_t *)malloc(hs_embedded_wad_len);
        if (!wad_copy) { fprintf(stderr, "out of memory for embedded WAD\n"); return 1; }
        memcpy(wad_copy, hs_embedded_wad, hs_embedded_wad_len);
        cfg.wad_data = wad_copy;
        cfg.wad_len = hs_embedded_wad_len;
        printf("wad: embedded (%lu bytes)\n", hs_embedded_wad_len);
    } else
#endif
    if (wad_path) {
        cfg.wad_path = wad_path;
        printf("wad: %s\n", wad_path);
    } else {
        usage(argv[0]);
        return 1;
    }
    cfg.zone_mb = 8;
    cfg.quiet = headless > 0;

    hs_doom_t *core = (hs_doom_t *)calloc(1, sizeof(hs_doom_t));
    uint32_t *fb = (uint32_t *)calloc(HS_DOOM_FB_W * HS_DOOM_FB_H, sizeof(uint32_t));
    int16_t pcm[HS_DOOM_AUDIO_MAX * 2u];
    if (!core || !fb) { fprintf(stderr, "out of memory\n"); return 1; }

    if (hs_doom_init(core, &cfg) != 0) {
        fprintf(stderr, "hs_doom_init failed: %s\n", core->error_msg);
        return 1;
    }

    if (headless > 0) {
        uint64_t t0 = now_ns();
        for (long f = 0; f < headless; f++) {
            uint32_t n = 0;
            hs_doom_step(core, 0, fb, HS_DOOM_SCALE_SHARP, pcm, HS_DOOM_AUDIO_MAX, &n);
        }
        uint64_t vh = 0, ah = 0;
        hs_doom_hash_state(core, &vh, &ah);
        uint32_t nonblack = 0;
        for (uint32_t i = 0; i < HS_DOOM_FB_W * HS_DOOM_FB_H; i++) if (fb[i] & 0x00FFFFFFu) nonblack++;
        printf("HEADLESS frames=%ld ms=%.1f nonblack=%u/%u vhash=%016llx ahash=%016llx\n",
               headless, (double)(now_ns() - t0) / 1e6, nonblack, HS_DOOM_FB_W * HS_DOOM_FB_H,
               (unsigned long long)vh, (unsigned long long)ah);
        hs_doom_shutdown(core);
        free(fb); free(core); free(wad_copy);
        return nonblack ? 0 : 2;
    }

    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    signal(SIGHUP, on_signal);

    if (fb_open() != 0) { hs_doom_shutdown(core); return 1; }
    input_open();
    audio_open();

    const uint64_t tic_ns = 1000000000ull / HS_DOOM_TICRATE;
    uint64_t next = now_ns();
    uint64_t frames = 0, late = 0;
    while (!g_quit) {
        input_poll();
        uint32_t pad = key_bits | hat_bits | stick_bits;
        uint32_t n = 0;
        hs_doom_step(core, pad, fb, HS_DOOM_SCALE_SHARP, pcm, HS_DOOM_AUDIO_MAX, &n);
        fb_present(fb);
        audio_write(pcm, n);
        frames++;

        next += tic_ns;
        uint64_t t = now_ns();
        if (t < next) {
            struct timespec req;
            req.tv_sec = (time_t)((next - t) / 1000000000ull);
            req.tv_nsec = (long)((next - t) % 1000000000ull);
            nanosleep(&req, NULL);
        } else if (t > next + 4u * tic_ns) {
            next = t;   /* fell far behind (e.g. resume): resync instead of sprinting */
            late++;
        }
    }

    printf("exit: %llu frames, %llu resyncs\n", (unsigned long long)frames, (unsigned long long)late);
    audio_close();
    input_close();
    fb_close();
    hs_doom_shutdown(core);
    free(fb); free(core); free(wad_copy);
    return 0;
}
