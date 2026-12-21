/* win_compat.h - getline() for MinGW builds (force-included with -include). */
#ifndef GD_WIN_COMPAT_H
#define GD_WIN_COMPAT_H
#ifdef _WIN32
#include <stdio.h>
#include <stdlib.h>
#include <sys/types.h>
static inline ssize_t gd_getline(char **line, size_t *cap, FILE *f)
{
    size_t n = 0; int c;
    if (!*line || !*cap) { *cap = 128; *line = (char *)malloc(*cap); if (!*line) return -1; }
    while ((c = fgetc(f)) != EOF) {
        if (n + 2 > *cap) { size_t nc = *cap * 2; char *p = (char *)realloc(*line, nc); if (!p) return -1; *line = p; *cap = nc; }
        (*line)[n++] = (char)c;
        if (c == '\n') break;
    }
    if (n == 0) return -1;
    (*line)[n] = '\0';
    return (ssize_t)n;
}
#define getline gd_getline
#endif
#endif
