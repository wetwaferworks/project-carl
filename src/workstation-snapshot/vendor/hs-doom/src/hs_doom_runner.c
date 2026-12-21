/* SPDX-License-Identifier: GPL-2.0-only
 * hs_doom_runner.c — Standalone headless verification runner for hs-doom.
 * Loads a WAD, runs deterministic frames (with optional synthetic menu->E1M1
 * demo sequence), measures timing, computes FNV-1a ledger hashes, and writes
 * 640x480 PNG + PPM frames for visual verification.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "hs_doom.h"

/* ---- Minimal pure-C PNG writer (stored deflate blocks, zero deps) ------ */
static uint32_t crc32_update(uint32_t c, const uint8_t *buf, size_t len)
{
    static uint32_t tbl[256];
    static int init = 0;
    size_t i;
    if (!init) {
        uint32_t n, k;
        for (n = 0; n < 256; n++) {
            uint32_t v = n;
            for (k = 0; k < 8; k++) v = (v & 1u) ? (0xEDB88320u ^ (v >> 1)) : (v >> 1);
            tbl[n] = v;
        }
        init = 1;
    }
    for (i = 0; i < len; i++) c = tbl[(c ^ buf[i]) & 0xFFu] ^ (c >> 8);
    return c;
}

static void put_be32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v >> 24); p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >>  8); p[3] = (uint8_t)(v);
}

static void write_chunk(FILE *f, const char type[4], const uint8_t *data, uint32_t len)
{
    uint8_t hdr[8], crcbuf[4];
    uint32_t crc;
    put_be32(hdr, len);
    memcpy(hdr + 4, type, 4);
    fwrite(hdr, 1, 8, f);
    if (len) fwrite(data, 1, len, f);
    crc = crc32_update(0xFFFFFFFFu, (const uint8_t *)type, 4);
    if (len) crc = crc32_update(crc, data, len);
    put_be32(crcbuf, crc ^ 0xFFFFFFFFu);
    fwrite(crcbuf, 1, 4, f);
}

static int write_png_xrgb(const char *path, const uint32_t *fb, uint32_t w, uint32_t h)
{
    FILE *f = fopen(path, "wb");
    if (!f) return -1;

    static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    fwrite(sig, 1, 8, f);

    uint8_t ihdr[13];
    put_be32(ihdr + 0, w);
    put_be32(ihdr + 4, h);
    ihdr[8] = 8; ihdr[9] = 2; ihdr[10] = 0; ihdr[11] = 0; ihdr[12] = 0;
    write_chunk(f, "IHDR", ihdr, 13);

    size_t row_bytes = (size_t)w * 3u + 1u;
    size_t raw_len   = row_bytes * (size_t)h;
    uint8_t *raw     = (uint8_t *)malloc(raw_len);
    if (!raw) { fclose(f); return -1; }

    uint32_t y, x;
    uint32_t s1 = 1u, s2 = 0u;
    for (y = 0; y < h; y++) {
        uint8_t *dst = raw + (size_t)y * row_bytes;
        dst[0] = 0; /* filter: None */
        for (x = 0; x < w; x++) {
            uint32_t c = fb[(size_t)y * w + x];
            dst[1u + x * 3u + 0u] = (uint8_t)((c >> 16) & 0xFFu);
            dst[1u + x * 3u + 1u] = (uint8_t)((c >>  8) & 0xFFu);
            dst[1u + x * 3u + 2u] = (uint8_t)( c        & 0xFFu);
        }
    }
    for (size_t i = 0; i < raw_len; i++) {
        s1 = (s1 + raw[i]) % 65521u;
        s2 = (s2 + s1) % 65521u;
    }

    size_t nblocks = (raw_len + 65534u) / 65535u;
    size_t zlen = 2u + raw_len + nblocks * 5u + 4u;
    uint8_t *zbuf = (uint8_t *)malloc(zlen);
    if (!zbuf) { free(raw); fclose(f); return -1; }

    size_t zp = 0, rp = 0;
    zbuf[zp++] = 0x78; zbuf[zp++] = 0x01;
    while (rp < raw_len) {
        size_t chunk = raw_len - rp;
        if (chunk > 65535u) chunk = 65535u;
        uint8_t final = (rp + chunk >= raw_len) ? 1u : 0u;
        zbuf[zp++] = final;
        zbuf[zp++] = (uint8_t)(chunk & 0xFFu);
        zbuf[zp++] = (uint8_t)((chunk >> 8) & 0xFFu);
        zbuf[zp++] = (uint8_t)((~chunk) & 0xFFu);
        zbuf[zp++] = (uint8_t)(((~chunk) >> 8) & 0xFFu);
        memcpy(zbuf + zp, raw + rp, chunk);
        zp += chunk;
        rp += chunk;
    }
    put_be32(zbuf + zp, (s2 << 16) | s1);
    zp += 4u;

    write_chunk(f, "IDAT", zbuf, (uint32_t)zp);
    write_chunk(f, "IEND", NULL, 0);

    free(zbuf);
    free(raw);
    fclose(f);
    return 0;
}

static int write_ppm_xrgb(const char *path, const uint32_t *fb, uint32_t w, uint32_t h)
{
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    fprintf(f, "P6\n%u %u\n255\n", w, h);
    uint32_t i;
    for (i = 0; i < w * h; i++) {
        uint8_t rgb[3] = {
            (uint8_t)((fb[i] >> 16) & 0xFFu),
            (uint8_t)((fb[i] >>  8) & 0xFFu),
            (uint8_t)( fb[i]        & 0xFFu)
        };
        fwrite(rgb, 1, 3, f);
    }
    fclose(f);
    return 0;
}

static double now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static uint32_t count_nonblack(const uint32_t *fb, uint32_t n)
{
    uint32_t i, c = 0;
    for (i = 0; i < n; i++) {
        if ((fb[i] & 0x00FFFFFFu) != 0) c++;
    }
    return c;
}

int main(int argc, char **argv)
{
    const char *wad_path = NULL;
#ifdef HS_DOOM_EMBEDDED_WAD
    /* Local-only self-contained build: the IWAD is linked into the binary. */
    extern const unsigned char hs_embedded_wad[];
    extern const unsigned long hs_embedded_wad_len;
#endif
    const char *out_dir  = "captures";
    int total_frames     = 180;
    int use_mem_wad      = 0;
    int i;

    for (i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--wad") == 0 && i + 1 < argc) wad_path = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_dir = argv[++i];
        else if (strcmp(argv[i], "--frames") == 0 && i + 1 < argc) total_frames = atoi(argv[++i]);
        else if (strcmp(argv[i], "--mem") == 0) use_mem_wad = 1;
        else if (!wad_path) wad_path = argv[i];
    }

#ifndef HS_DOOM_EMBEDDED_WAD
    if (!wad_path) {
        fprintf(stderr, "Usage: %s <path/to/doom.wad> [--out dir] [--frames N] [--mem]\n", argv[0]);
        return 1;
    }
#endif

#ifdef HS_DOOM_EMBEDDED_WAD
    if (wad_path && strcmp(wad_path, "embedded") == 0) {
        wad_path = NULL;
        use_mem_wad = 1;
    }
#endif

    uint8_t *wad_buf = NULL;
    size_t   wad_len = 0;
#ifdef HS_DOOM_EMBEDDED_WAD
    if (!wad_path) {
        wad_len = (size_t)hs_embedded_wad_len;
        wad_buf = (uint8_t *)malloc(wad_len);
        if (!wad_buf) { fprintf(stderr, "Out of memory for embedded WAD\n"); return 1; }
        memcpy(wad_buf, hs_embedded_wad, wad_len);
        use_mem_wad = 1;
        printf("Using embedded WAD (%lu bytes)\n", (unsigned long)wad_len);
    } else
#endif
    if (use_mem_wad) {
        FILE *wf = fopen(wad_path, "rb");
        if (!wf) { fprintf(stderr, "Failed to open %s\n", wad_path); return 1; }
        fseek(wf, 0, SEEK_END);
        wad_len = (size_t)ftell(wf);
        fseek(wf, 0, SEEK_SET);
        wad_buf = (uint8_t *)malloc(wad_len);
        if (!wad_buf || fread(wad_buf, 1, wad_len, wf) != wad_len) {
            fprintf(stderr, "Failed to read %s\n", wad_path);
            fclose(wf);
            return 1;
        }
        fclose(wf);
    }

    hs_doom_t *core = (hs_doom_t *)calloc(1, sizeof(hs_doom_t));
    uint32_t  *fb   = (uint32_t *)calloc(HS_DOOM_FB_W * HS_DOOM_FB_H, sizeof(uint32_t));
    int16_t    pcm[HS_DOOM_AUDIO_MAX * 2u];

    hs_doom_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.wad_path = use_mem_wad ? NULL : wad_path;
    cfg.wad_data = wad_buf;
    cfg.wad_len  = wad_len;
    cfg.zone_mb  = 8;
    cfg.quiet    = 0;

    if (hs_doom_init(core, &cfg) != 0) {
        fprintf(stderr, "hs_doom_init failed: %s\n", core->error_msg);
        free(fb); free(core); free(wad_buf);
        return 1;
    }

    double t0 = now_us();
    uint64_t total_pcm = 0;
    int peak_audio = 0;
    int f;
    char path[512];

    for (f = 1; f <= total_frames; f++) {
        uint32_t pad = 0;
        /* Synthetic demo sequence:
         *  f=1..15  : title screen (capture at f=10)
         *  f=20     : press START (open main menu)
         *  f=30     : press A (New Game)
         *  f=40     : press A (Episode 1 — ignored in Doom2, advances in Doom1)
         *  f=50     : press A (Hurt Me Plenty / confirm skill)
         *  f=110..155: walk forward + fire (capture E1M1 at f=120 and f=160)
         */
        if (f == 20) pad = HS_DOOM_BTN_START;
        else if (f == 30 || f == 40 || f == 50) pad = HS_DOOM_BTN_A;
        else if (f >= 115 && f <= 145) pad = HS_DOOM_BTN_UP;
        else if (f >= 148 && f <= 152) pad = HS_DOOM_BTN_A;

        uint32_t n_pcm = 0;
        hs_doom_step(core, pad, fb, HS_DOOM_SCALE_SHARP, pcm, HS_DOOM_AUDIO_MAX, &n_pcm);
        total_pcm += n_pcm;
        for (uint32_t k = 0; k < n_pcm * 2u; k++) {
            int v = pcm[k] < 0 ? -pcm[k] : pcm[k];
            if (v > peak_audio) peak_audio = v;
        }

        if (f == 10 || f == 120 || f == 160) {
            uint64_t vh = 0, ah = 0;
            hs_doom_hash_state(core, &vh, &ah);
            uint32_t nb = count_nonblack(fb, HS_DOOM_FB_W * HS_DOOM_FB_H);
            const char *tag = (f == 10) ? "title" : (f == 120 ? "e1m1_start" : "e1m1_action");
            snprintf(path, sizeof(path), "%s/doom_%s.png", out_dir, tag);
            write_png_xrgb(path, fb, HS_DOOM_FB_W, HS_DOOM_FB_H);
            if (f == 120) {
                char ppm_path[512];
                snprintf(ppm_path, sizeof(ppm_path), "%s/doom_%s.ppm", out_dir, tag);
                write_ppm_xrgb(ppm_path, fb, HS_DOOM_FB_W, HS_DOOM_FB_H);
            }
            printf("CAPTURE frame=%d tag=%s gamestate=%u menu=%u nonblack=%u/%u vhash=%016llx ahash=%016llx -> %s\n",
                   f, tag,
                   (unsigned)core->slots[core->front_idx].gamestate,
                   (unsigned)core->slots[core->front_idx].menuactive,
                   nb, HS_DOOM_FB_W * HS_DOOM_FB_H,
                   (unsigned long long)vh, (unsigned long long)ah, path);
        }
    }

    double elapsed_us = now_us() - t0;
    uint64_t vh = 0, ah = 0;
    hs_doom_hash_state(core, &vh, &ah);

    printf("SUMMARY frames=%d mode=%s total_ms=%.2f us_per_frame=%.1f fps=%.1f pcm_frames=%llu peak_pcm=%d final_vhash=%016llx final_ahash=%016llx\n",
           total_frames, use_mem_wad ? "memory-wad" : "file-wad",
           elapsed_us / 1000.0, elapsed_us / (double)total_frames,
           (double)total_frames / (elapsed_us * 1e-6),
           (unsigned long long)total_pcm, peak_audio,
           (unsigned long long)vh, (unsigned long long)ah);

    hs_doom_shutdown(core);
    free(fb);
    free(core);
    free(wad_buf);
    return 0;
}
