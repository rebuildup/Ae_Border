/* AE_Macros.h — minimal harness stub (ref/ae_stub).
 * MIN/MAX mirror the SDK scalar min/max; ERR mirrors the SDK early-return idiom. */
#pragma once

#ifndef MIN
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#endif
#ifndef MAX
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#endif

#define ERR(expr)                \
    do {                         \
        err = (expr);            \
        if (err != PF_Err_NONE)  \
            return err;          \
    } while (0)
