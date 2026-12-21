/* alloca.h shim for MinGW builds of the hs-doom core. */
#ifndef GD_ALLOCA_H
#define GD_ALLOCA_H
#include <stddef.h>
#define alloca(n) __builtin_alloca(n)
#endif
