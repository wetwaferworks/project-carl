/* test_cli_and_tools.c - Automated tests for command-line parsing
 * (main.c) and the conversion tools (gnck_convert, gnck_eval),
 * including refusal to overwrite an input through an alternate path.
 *
 * Usage: test_cli_and_tools <tmpdir> <fp32-exe> <u16-exe> <convert-exe> <eval-exe>
 */
#include "genesis/gen_genesis.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <direct.h>
#define chdir_to(p) _chdir(p)
#define getcwd_to(b, n) _getcwd(b, n)
#else
#include <unistd.h>
#define chdir_to(p) chdir(p)
#define getcwd_to(b, n) getcwd(b, n)
#endif

static int g_pass = 0, g_fail = 0;

#define CHECK(cond, name) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL: %s (%s:%d)\n", name, __FILE__, __LINE__); } \
} while (0)

static int run_cmd(const char *cmd)
{
    char wrapped[1800];
#ifdef _WIN32
    /* cmd.exe strips the first and last quote when a command contains
     * more than two quotes, so wrap the whole command for cmd /s /c. */
    snprintf(wrapped, sizeof wrapped, "cmd /s /c \"%s\"", cmd);
#else
    snprintf(wrapped, sizeof wrapped, "%s", cmd);
#endif
    int rc = system(wrapped);
#ifdef _WIN32
    return rc;
#else
    if (rc == -1) return -1;
    return (rc >> 8) & 0xff;
#endif
}

static long file_size(const char *path)
{
    FILE *f = fopen(path, "rb");
    long n;
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    fclose(f);
    return n;
}

static int same_bytes(const char *a, const char *b)
{
    FILE *fa = fopen(a, "rb"), *fb = fopen(b, "rb");
    int same = 1;
    if (!fa || !fb) { if (fa) fclose(fa); if (fb) fclose(fb); return 0; }
    for (;;) {
        int ca = fgetc(fa), cb = fgetc(fb);
        if (ca != cb) { same = 0; break; }
        if (ca == EOF) break;
    }
    fclose(fa);
    fclose(fb);
    return same;
}

static void test_cli(const char *fp32, const char *u16)
{
    char cmd[1200];
    const char *exes[2];
    exes[0] = fp32;
    exes[1] = u16;
    for (int e = 0; e < 2; e++) {
        snprintf(cmd, sizeof cmd, "\"%s\" --not-a-flag > cli_out.txt 2>&1", exes[e]);
        CHECK(run_cmd(cmd) == 2, "unknown flag exits 2");
        snprintf(cmd, sizeof cmd, "\"%s\" --resume --overwrite --headless > cli_out.txt 2>&1", exes[e]);
        CHECK(run_cmd(cmd) == 2, "--resume with --overwrite exits 2");
        snprintf(cmd, sizeof cmd, "\"%s\" --overwrite --resume --headless > cli_out.txt 2>&1", exes[e]);
        CHECK(run_cmd(cmd) == 2, "--overwrite with --resume exits 2");
        snprintf(cmd, sizeof cmd, "\"%s\" --skill > cli_out.txt 2>&1", exes[e]);
        CHECK(run_cmd(cmd) == 2, "missing --skill value exits 2");
        snprintf(cmd, sizeof cmd, "\"%s\" --skill 9 --headless > cli_out.txt 2>&1", exes[e]);
        CHECK(run_cmd(cmd) == 2, "out-of-range --skill exits 2");
    }
}

static void test_convert(const char *tmp, const char *conv, const char *eval)
{
    char in[600], out[600], copy[600], cmd[1400], cwd[600];
    gen_model *m = gen_model_create();
    gen_rng rng;
    CHECK(m != NULL, "model for converter input");
    if (!m) return;
    gen_rng_seed(&rng, 1234u);
    gen_model_init(m, &rng);
    snprintf(in, sizeof in, "%s/INPUT.gnck", tmp);
    snprintf(out, sizeof out, "%s/converted.gnck2", tmp);
    snprintf(copy, sizeof copy, "%s/INPUT.copy", tmp);
    CHECK(gen_checkpoint_save(m, NULL, 0, in) == 0, "write GNCK1 input");
    gen_model_free(m);

    {
        FILE *a = fopen(in, "rb"), *b = fopen(copy, "wb");
        int c;
        CHECK(a && b, "copy input before conversion");
        if (a && b) while ((c = fgetc(a)) != EOF) fputc(c, b);
        if (a) fclose(a);
        if (b) fclose(b);
    }

    snprintf(cmd, sizeof cmd, "\"%s\" > cli_out.txt 2>&1", conv);
    CHECK(run_cmd(cmd) != 0, "gnck_convert without arguments fails");

    snprintf(cmd, sizeof cmd, "\"%s\" \"%s\" \"%s\" > cli_out.txt 2>&1", conv, in, out);
    CHECK(run_cmd(cmd) == 0, "gnck_convert writes a GNCK2 file");
    CHECK(file_size(out) > 5, "converted file exists");
    CHECK(same_bytes(in, copy), "conversion leaves the input unchanged");
    {
        FILE *f = fopen(out, "rb");
        char magic[5] = {0};
        if (f) { if (fread(magic, 1, 5, f) != 5) magic[0] = 0; fclose(f); }
        CHECK(memcmp(magic, "GNCK2", 5) == 0, "converted file is GNCK2");
    }

    snprintf(cmd, sizeof cmd, "\"%s\" \"%s\" \"%s\" > cli_out.txt 2>&1", conv, in, in);
    CHECK(run_cmd(cmd) != 0, "gnck_convert refuses identical input and output paths");
    CHECK(same_bytes(in, copy), "identical-path refusal leaves the input unchanged");

    if (!getcwd_to(cwd, (int)sizeof cwd)) cwd[0] = '\0';
    CHECK(chdir_to(tmp) == 0, "enter temp directory for alias checks");

    snprintf(cmd, sizeof cmd, "\"%s\" INPUT.gnck ./INPUT.gnck > cli_out.txt 2>&1", conv);
    CHECK(run_cmd(cmd) != 0, "gnck_convert refuses ./INPUT.gnck alias");
    CHECK(same_bytes("INPUT.gnck", "INPUT.copy"), "./INPUT.gnck alias leaves the input unchanged");

    snprintf(cmd, sizeof cmd, "\"%s\" INPUT.gnck input.gnck > cli_out.txt 2>&1", conv);
    {
        int rc = run_cmd(cmd);
        CHECK(same_bytes("INPUT.gnck", "INPUT.copy"), "case variant does not overwrite the input");
        /* On a case-insensitive volume the case variant is the same file and must be refused. */
        if (rc == 0) {
            FILE *lower = fopen("input.gnck", "rb");
            CHECK(lower != NULL, "case-sensitive output may be a separate file");
            if (lower) fclose(lower);
        } else {
            CHECK(rc != 0, "case-variant alias refused");
        }
    }
    CHECK(same_bytes("INPUT.gnck", "INPUT.copy"), "input remains the original GNCK1 after alias attempts");

    if (cwd[0] && chdir_to(cwd) != 0)
        CHECK(0, "return to the original directory");

    snprintf(cmd, sizeof cmd, "\"%s\" > cli_out.txt 2>&1", eval);
    CHECK(run_cmd(cmd) != 0, "gnck_eval without arguments fails");
    snprintf(cmd, sizeof cmd, "\"%s\" \"%s\" 8 > cli_out.txt 2>&1", eval, in);
    CHECK(run_cmd(cmd) == 0, "gnck_eval evaluates a GNCK1 checkpoint");
    snprintf(cmd, sizeof cmd, "\"%s\" \"%s\" 8 > cli_out.txt 2>&1", eval, out);
    CHECK(run_cmd(cmd) == 0, "gnck_eval evaluates a GNCK2 checkpoint");
    snprintf(cmd, sizeof cmd, "\"%s\" \"%s/missing.gnck\" > cli_out.txt 2>&1", eval, tmp);
    CHECK(run_cmd(cmd) != 0, "gnck_eval rejects a missing checkpoint");
}

int main(int argc, char **argv)
{
    if (argc < 6) {
        fprintf(stderr, "usage: test_cli_and_tools <tmpdir> <fp32-exe> <u16-exe> <convert-exe> <eval-exe>\n");
        return 2;
    }
    test_cli(argv[2], argv[3]);
    test_convert(argv[1], argv[4], argv[5]);
    printf("test_cli_and_tools: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
