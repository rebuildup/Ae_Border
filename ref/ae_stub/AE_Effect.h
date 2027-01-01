/* AE_Effect.h — minimal harness stub (ref/ae_stub).
 *
 * Deviations from the real SDK (recorded in ref/ae_stub/README.md):
 * - PF_EffectWorld::width/height use A_long (SDK uses A_short); test cases stay far below 32k.
 * - PF_Cmd / PF_Err enum values are arbitrary distinct constants (only identity is meaningful).
 * - PF_Pixel* field order is AE native ARGB (alpha first), per the SUPERVISION channel-order ruling.
 */
#pragma once

#include <stdint.h>
#include <stddef.h>

typedef int32_t A_long;
typedef int16_t A_short;
typedef char A_char;
typedef unsigned char A_Boolean;
typedef unsigned char A_u_char;
typedef unsigned short A_u_short;
typedef unsigned long A_u_long;
typedef int32_t A_Err;
typedef int32_t A_fixed;
typedef double A_FpLong;
typedef double PF_FpLong;
typedef A_Boolean PF_Boolean;

#define TRUE 1
#define FALSE 0

/* Channel maximums (SDK values). */
#define PF_MAX_CHAN8 255
#define PF_MAX_CHAN16 32768
#define PF_MAX_CHAN32 1.0f

/* Version packing. Must match the AE SDK's PF_VERSION / the PiPL
 * AE_Effect_Version literal encoding: major<<19 (high bit at bit 26),
 * minor<<15, bugfix<<11, stage<<9, build in the low 9 bits.
 * Verified against EffectVersion::bits in potistudio/aexlo
 * crates/aexlo/src/pipl.rs. The 1.1.0 bump (minor != 0) exposed that the
 * previous hand-rolled stub (minor<<11) only agreed with the real SDK
 * packing when minor == 0. */
#define PF_Stage_DEVELOP 0
#define PF_Stage_ALPHA 1
#define PF_Stage_BETA 2
#define PF_Stage_RELEASE 3
#define PF_VERSION(majorV, minorV, bugV, stageV, buildV) \
    (((((A_long)(majorV) >> 3) & 0xF) << 26) + (((A_long)(majorV) & 0x7) << 19) \
        + (((A_long)(minorV) & 0xF) << 15) + (((A_long)(bugV) & 0xF) << 11) \
        + (((A_long)(stageV) & 0x3) << 9) + ((A_long)(buildV) & 0x1FF))

typedef enum {
    PF_Err_NONE = 0,
    PF_Err_OUT_OF_MEMORY = 1001,
    PF_Err_BAD_CALLBACK_PARAM = 1002,
    PF_Err_INVALID_CALLBACK = 1003,
    PF_Err_UNRECOGNIZED_PARAM_TYPE = 1004,
} PF_ErrCode;
typedef A_Err PF_Err;

typedef enum {
    PF_Cmd_ABOUT = 1,
    PF_Cmd_GLOBAL_SETUP = 2,
    PF_Cmd_PARAMS_SETUP = 3,
    PF_Cmd_FRAME_SETUP = 4,
    PF_Cmd_RENDER = 5,
    PF_Cmd_SMART_PRE_RENDER = 6,
    PF_Cmd_SMART_RENDER = 7,
} PF_Cmd;

typedef struct PF_RationalScale {
    A_long num;
    A_long den;
} PF_RationalScale;

/* AE native pixel layout (SUPERVISION ruling, channel-order): PF_Pixel =
 * {alpha, red, green, blue} — ARGB field/memory order. Buffers are logically
 * 4-channel premultiplied; the physical order is AE native (no swizzle,
 * bit-compatible with real AE worlds). */
typedef struct PF_Pixel8 {
    A_u_char alpha;
    A_u_char red;
    A_u_char green;
    A_u_char blue;
} PF_Pixel8, *PF_Pixel8P, **PF_Pixel8H;

typedef struct PF_Pixel16 {
    A_u_short alpha;
    A_u_short red;
    A_u_short green;
    A_u_short blue;
} PF_Pixel16, *PF_Pixel16P, **PF_Pixel16H;

typedef struct PF_Pixel32 {
    float alpha;
    float red;
    float green;
    float blue;
} PF_Pixel32, *PF_Pixel32P, **PF_Pixel32H;

typedef enum {
    PF_WorldType_8 = 0,
    PF_WorldType_16 = 1,
    PF_WorldType_32 = 2,
} PF_WorldType;

typedef struct PF_EffectWorld {
    void* data;
    A_long rowbytes;
    A_long width;
    A_long height;
    PF_WorldType world_type;
} PF_EffectWorld, *PF_EffectWorldP, **PF_EffectWorldH;

typedef PF_EffectWorld PF_LayerDef;

#define PF_WORLD_IS_DEEP(w) (((w)->world_type) != PF_WorldType_8)

typedef struct PF_Point {
    A_long x;
    A_long y;
} PF_Point;

typedef struct PF_Rect {
    A_long left;
    A_long top;
    A_long right;
    A_long bottom;
} PF_Rect;

typedef struct PF_InData {
    void* effect_ref;
    struct SPBasicSuite* pica_basicP;
    A_long width;
    A_long height;
    PF_RationalScale downsample_x;
    PF_RationalScale downsample_y;
    A_long current_time;
    A_long time_step;
    PF_RationalScale time_scale;
} PF_InData;

typedef struct PF_OutData {
    A_long my_version;
    A_long out_flags;
    A_long out_flags2;
    A_short num_params;
    A_long width;
    A_long height;
    struct {
        A_long x;
        A_long y;
    } origin;
    char return_msg[256];
} PF_OutData;

/* Param precision tokens (names recorded by the harness contract dump). */
typedef enum {
    PF_Precision_INTEGER = 0,
    PF_Precision_HUNDREDTHS = 1,
    PF_Precision_TENTHS = 2,
    PF_Precision_THOUSANDTHS = 3,
    PF_Precision_TEN_THOUSANDTHS = 4,
} PF_Precision;

#define PF_ParamFlag_NONE 0x00000000

typedef struct PF_FsdParam {
    A_FpLong value;
    A_long valid_min;
    A_long valid_max;
    A_long slider_min;
    A_long slider_max;
    A_u_long precision;
    A_long flags;
} PF_FsdParam;

typedef struct PF_CdParam {
    PF_Pixel8 value;
} PF_CdParam;

typedef struct PF_SdParam {
    A_long value;
    A_long valid_min;
    A_long valid_max;
    A_long slider_min;
    A_long slider_max;
} PF_SdParam;

typedef struct PF_PdParam {
    A_long value;
} PF_PdParam;

typedef struct PF_BdParam {
    PF_Boolean value;
} PF_BdParam;

typedef union PF_ParamDefUnion {
    PF_FsdParam fs_d;
    PF_CdParam cd;
    PF_SdParam sd;
    PF_PdParam pd;
    PF_BdParam bd;
    PF_LayerDef ld;
} PF_ParamDefUnion;

typedef struct PF_ParamDef {
    A_long flags;
    PF_ParamDefUnion u;
} PF_ParamDef;

/* Host-layer error used by the migrated Render (real SDK value). */
#define PF_Err_INTERNAL_STRUCT_DAMAGED 1005
