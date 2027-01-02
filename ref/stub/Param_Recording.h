/* Param_Utils.h stand-in — minimal harness stub (ref/stub).
 *
 * Stands in for the SDK header of the same name (included by Border.h);
 * renamed to state its responsibility — it records PF_ADD_* registrations.
 *
 * The PF_ADD_* macros are host-side parameter registration. The real SDK adds
 * params through out_data callbacks; this stub records every call into a
 * registry (border_stub_records) so the harness can dump the registered
 * contract (order, type, ranges, defaults, disk ids) from the *unmodified*
 * ParamsSetup of the old kernel. See ref/stub.md. */
#pragma once

#include "AE_Effect.h"
#include <string.h>

#define AEFX_CLR_STRUCT(x) memset(&(x), 0, sizeof(x))

typedef struct BorderStubParamRecord {
    int order;
    const char* macro; /* PF_ADD_* macro name */
    const char* name;  /* STR() string */
    const char* type;  /* inferred param type token */
    double arg[9];     /* raw positional arguments (see README + contract doc) */
    const char* str_arg;
    const char* token_arg; /* stringified enum token where applicable */
    int nargs;
} BorderStubParamRecord;

#ifdef BORDER_STUB_IMPLEMENTATION
BorderStubParamRecord g_border_stub_records[32];
int g_border_stub_record_count = 0;
#else
extern BorderStubParamRecord g_border_stub_records[32];
extern int g_border_stub_record_count;
#endif

static inline void BorderStubRecord(const char* macro, const char* name, const char* type,
                                     const char* str_arg, const char* token_arg,
                                     int nargs, const double* args)
{
    if (g_border_stub_record_count >= 32) return;
    BorderStubParamRecord* r = &g_border_stub_records[g_border_stub_record_count];
    r->order = g_border_stub_record_count + 1; /* 1-based param index (input layer is 0) */
    r->macro = macro;
    r->name = name;
    r->type = type;
    r->str_arg = str_arg;
    r->token_arg = token_arg;
    r->nargs = nargs;
    for (int i = 0; i < nargs && i < 9; ++i) r->arg[i] = args[i];
    ++g_border_stub_record_count;
}

/* Raw-argument recording stubs. Argument meaning per position is recorded in
 * the contract doc; positions follow the real SDK macro parameter lists as
 * called by ParamsSetup (see docs/render-core-contract.md). */
#define PF_ADD_FLOAT_SLIDERX(name, a1, a2, a3, a4, a5, a6, a7, a8, a9) \
    do {                                                               \
        double border_stub_args[9] = {(double)(a1), (double)(a2), (double)(a3), \
                                     (double)(a4), (double)(a5), (double)(a6), \
                                     (double)(a7), (double)(a8), (double)(a9)}; \
        BorderStubRecord("PF_ADD_FLOAT_SLIDERX", (name), "float_slider", (const char*)0, #a6, 9, border_stub_args); \
    } while (0)

#define PF_ADD_COLOR(name, r, g, b, disk_id)                     \
    do {                                                         \
        double border_stub_args[4] = {(double)(r), (double)(g),  \
                                      (double)(b), (double)(disk_id)}; \
        BorderStubRecord("PF_ADD_COLOR", (name), "color", (const char*)0, (const char*)0, 4, border_stub_args); \
    } while (0)

#define PF_ADD_SLIDER(name, min, max, smin, smax, def, disk_id)   \
    do {                                                         \
        double border_stub_args[6] = {(double)(min), (double)(max), (double)(smin), \
                                       (double)(smax), (double)(def), (double)(disk_id)}; \
        BorderStubRecord("PF_ADD_SLIDER", (name), "slider", (const char*)0, (const char*)0, 6, border_stub_args); \
    } while (0)

#define PF_ADD_POPUP(name, count, def, options, disk_id)          \
    do {                                                         \
        double border_stub_args[3] = {(double)(count), (double)(def), (double)(disk_id)}; \
        BorderStubRecord("PF_ADD_POPUP", (name), "popup", (options), (const char*)0, 3, border_stub_args); \
    } while (0)

#define PF_ADD_CHECKBOX(name, desc, def, flags, disk_id)          \
    do {                                                         \
        double border_stub_args[3] = {(double)(def), (double)(flags), (double)(disk_id)}; \
        BorderStubRecord("PF_ADD_CHECKBOX", (name), "checkbox", (desc), (const char*)0, 3, border_stub_args); \
    } while (0)

/* Parameter checkout stubs: the SmartRender path that uses them is dead code
 * (EffectMain rejects SMART_* commands), so filling with zeros suffices. */
#define PF_CHECKOUT_PARAM(in_data, index, time, step, scale, param_def) \
    (memset((param_def), 0, sizeof(*(param_def))), (void)(in_data), (void)(index), PF_Err_NONE)

#define PF_CHECKIN_PARAM(in_data, param_def) \
    ((void)(in_data), (void)(param_def), PF_Err_NONE)
