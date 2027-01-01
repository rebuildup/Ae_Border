/* AE_GeneralPlug.h — minimal harness stub (ref/ae_stub).
 *
 * PF_REGISTER_EFFECT_EXT2 records its registration strings (name, match name,
 * category, entry point) into a registry instead of calling the host. */
#pragma once

#include "AE_Effect.h"

typedef void* PF_PluginDataPtr;
typedef A_Err (*PF_PluginDataCB2)(void* a, void* b, void* c, void* d, void* e, void* f, void* g);

#define AE_RESERVED_INFO 0

#ifdef BORDER_STUB_IMPLEMENTATION
char* g_border_stub_reg_name;
char* g_border_stub_reg_match_name;
char* g_border_stub_reg_category;
char* g_border_stub_reg_entry;
char* g_border_stub_reg_support_url;
#else
extern char* g_border_stub_reg_name;
extern char* g_border_stub_reg_match_name;
extern char* g_border_stub_reg_category;
extern char* g_border_stub_reg_entry;
extern char* g_border_stub_reg_support_url;
#endif

static inline A_Err BorderStubRegisterEffect(
    PF_PluginDataPtr inPtr,
    PF_PluginDataCB2 inPluginDataCallBackPtr,
    const char* name,
    const char* match_name,
    const char* category,
    A_long reserved,
    const char* entry,
    const char* support_url)
{
    (void)inPtr;
    (void)inPluginDataCallBackPtr;
    (void)reserved;
    g_border_stub_reg_name = (char*)name;
    g_border_stub_reg_match_name = (char*)match_name;
    g_border_stub_reg_category = (char*)category;
    g_border_stub_reg_entry = (char*)entry;
    g_border_stub_reg_support_url = (char*)support_url;
    return PF_Err_NONE;
}

#define PF_REGISTER_EFFECT_EXT2(inPtr, cb, name, match_name, category, reserved, entry, url) \
    BorderStubRegisterEffect((inPtr), (cb), (name), (match_name), (category), (reserved), (entry), (url))
