/*
    Border.cpp — After Effects "Border" effect host layer.

    Issue #4 (render-core refresh): the render kernel moved to the Rust core
    (core/render-core, exposed through core/render-ffi). This file now keeps
    only the host responsibilities: SDK command dispatch, parameter
    registration/checkout, frame-buffer expansion math (FRAME_SETUP), AE
    buffer <-> FFI buffer mapping and error translation. The verbatim old
    kernel is preserved in ref/Border_legacy.cpp for golden-value generation
    and benchmarking.

    C++ changes here are REVIEWED BUT NOT COMPILE-VERIFIED against the real
    AE SDK in this environment (Linux, no SDK; SUPERVISION §5.6). The ref
    harness stubs (ref/ae_stub) provide a syntax/typing check in CI, and the
    real compile runs on the SDK-bearing CI once AE_SDK_DOWNLOAD_TOKEN is
    refreshed.
*/
#include "Border.h"
#include "RenderFFI.h"

#include <cmath>
#include <cstring>
#include <cstdlib>
#include <cerrno>
#include <cstdint>
#include <atomic>
#include <climits>

#ifdef _WIN32
#if defined(_OPENMP)
#include <omp.h>
#endif
#undef min
#undef max
#endif

// ============================================================================
// Host-side internal-parallelism policy (unchanged from the legacy kernel):
// AE already provides Multi-Frame Rendering parallelism, so internal threads
// default to 1 and are only enabled via BORDER_THREADS (cap 8). The value is
// passed to the Rust core per call (the core itself keeps no global state).
// ============================================================================
static int BorderGetInternalThreadCount(A_long work_items)
{
    if (work_items <= 1) return 1;

    // Thread-safe cached value using atomic operations with proper memory ordering
    static std::atomic<int> cached{0};  // 0 = uninitialized
    int value = cached.load(std::memory_order_acquire);
    if (value == 0) {
        // Default to single-threaded internally.
        int threads = 1;
#ifdef _WIN32
        char* env_buf = nullptr;
        size_t len = 0;
        if (_dupenv_s(&env_buf, &len, "BORDER_THREADS") == 0 && env_buf) {
            char* endp = nullptr;
            errno = 0;
            long v = strtol(env_buf, &endp, 10);
            if (errno == 0 && endp != env_buf) threads = static_cast<int>(v);
            free(env_buf);  // Free immediately after use to avoid leak on any path
            env_buf = nullptr;
        }
#else
        if (const char* env = std::getenv("BORDER_THREADS")) {
            char* endp = nullptr;
            errno = 0;
            long v = strtol(env, &endp, 10);
            if (errno == 0 && endp != env) threads = static_cast<int>(v);
        }
#endif

        // If explicitly set to 0 or negative, treat as "off".
        if (threads <= 0) threads = 1;

        // Conservative cap to reduce oversubscription under AE Multi-Frame Rendering.
        if (threads > 8) threads = 8;
        if (threads < 1) threads = 1;

        // Use release semantics to ensure the computed value is visible to other threads
        cached.store(threads, std::memory_order_release);
        value = threads;
    }

    int t = cached.load(std::memory_order_relaxed);
    if (t > static_cast<int>(work_items)) t = static_cast<int>(work_items);
    if (t < 1) t = 1;
    return t;
}

static PF_Err
About(
    PF_InData* in_data,
    PF_OutData* out_data,
    PF_ParamDef* params[],
    PF_LayerDef* output)
{
    AEGP_SuiteHandler suites(in_data->pica_basicP);

    PF_SPRINTF(out_data->return_msg,
        "%s v%d.%d\r%s",
        STR(StrID_Name),
        MAJOR_VERSION,
        MINOR_VERSION,
        STR(StrID_Description));
    return PF_Err_NONE;
}

static PF_Err
GlobalSetup(
    PF_InData* in_data,
    PF_OutData* out_data,
    PF_ParamDef* params[],
    PF_LayerDef* output)
{
    // Use the same packed constant as the PiPL to avoid version mismatch warnings.
    out_data->my_version = BORDER_VERSION_VALUE;

    // Keep these numeric flags in sync with BorderPiPL.r (PiPLTool requires literals).
    // out_flags  = PF_OutFlag_DEEP_COLOR_AWARE | PF_OutFlag_PIX_INDEPENDENT |
    //              PF_OutFlag_USE_OUTPUT_EXTENT | PF_OutFlag_I_EXPAND_BUFFER
    // out_flags2 = PF_OutFlag2_SUPPORTS_THREADED_RENDERING | PF_OutFlag2_REVEALS_ZERO_ALPHA
    static constexpr A_long kOutFlags  = 0x02000640;
    static constexpr A_long kOutFlags2 = 0x08000080;
    out_data->out_flags  = kOutFlags;
    out_data->out_flags2 = kOutFlags2;

    return PF_Err_NONE;
}

static PF_Err
ParamsSetup(
    PF_InData* in_data,
    PF_OutData* out_data,
    PF_ParamDef* params[],
    PF_LayerDef* output)
{
    PF_Err        err = PF_Err_NONE;
    PF_ParamDef    def;

    AEFX_CLR_STRUCT(def);

    PF_ADD_FLOAT_SLIDERX(STR(StrID_Thickness_Param_Name),
        BORDER_THICKNESS_MIN,
        BORDER_THICKNESS_MAX,
        0,
        100,
        2,
        PF_Precision_TENTHS,
        0,
        0,
        THICKNESS_DISK_ID);

    AEFX_CLR_STRUCT(def);

    def.flags = PF_ParamFlag_NONE;
    def.u.cd.value.red = 255;
    def.u.cd.value.green = 0;
    def.u.cd.value.blue = 0;
    def.u.cd.value.alpha = 255;

    PF_ADD_COLOR(STR(StrID_Color_Param_Name),
        def.u.cd.value.red,
        def.u.cd.value.green,
        def.u.cd.value.blue,
        COLOR_DISK_ID);

    AEFX_CLR_STRUCT(def);

    PF_ADD_SLIDER(STR(StrID_Threshold_Param_Name),
        BORDER_THRESHOLD_MIN,
        BORDER_THRESHOLD_MAX,
        0,
        255,
        0,
        THRESHOLD_DISK_ID);

    AEFX_CLR_STRUCT(def);

    PF_ADD_POPUP(STR(StrID_Direction_Param_Name),
        3,
        DIRECTION_BOTH,
        "Both Directions|Inside|Outside",
        DIRECTION_DISK_ID);

    AEFX_CLR_STRUCT(def);

    PF_ADD_CHECKBOX(STR(StrID_ShowLineOnly_Param_Name),
        "Show line only",
        FALSE,
        0,
        SHOW_LINE_ONLY_DISK_ID);

    out_data->num_params = BORDER_NUM_PARAMS;

    return err;
}

// ============================================================================
// Frame geometry (host-side): expansion math for PF_Cmd_FRAME_SETUP.
// The Rust core never expands buffers; the host owns output sizing.
// ============================================================================
static inline float BorderDownscaleFactor(const PF_RationalScale& scale)
{
    if (scale.den == 0) return 1.0f;
    float v = static_cast<float>(scale.num) / static_cast<float>(scale.den);
    return (v > 0.0f) ? v : 1.0f;
}

static inline void BorderComputePixelThickness(
    PF_InData* in_data,
    PF_FpLong thicknessParam,
    A_long direction,
    float& outStrokeThicknessPx,  // stroke thickness on the chosen side (pixels)
    A_long& outExpansionPx)       // expansion required (pixels)
{
    float numX = static_cast<float>(in_data->downsample_x.num);
    float numY = static_cast<float>(in_data->downsample_y.num);
    if (numX == 0.0f || numY == 0.0f) {
        outStrokeThicknessPx = 0.0f;
        outExpansionPx = 0;
        return;
    }
    float downsize_x = static_cast<float>(in_data->downsample_x.den) / numX;
    float downsize_y = static_cast<float>(in_data->downsample_y.den) / numY;
    float resolution_factor = MIN(downsize_x, downsize_y);

    float pixelThickness;
    if (thicknessParam <= 0.0f) {
        pixelThickness = 0.0f;
    } else if (thicknessParam <= 10.0f) {
        pixelThickness = static_cast<float>(thicknessParam);
    } else {
        float normalizedThickness = static_cast<float>((thicknessParam - 10.0f) / 90.0f);
        pixelThickness = 10.0f + 40.0f * sqrtf(normalizedThickness);
    }

    float outsideThicknessPx = 0.0f;
    if (direction == DIRECTION_OUTSIDE) {
        outsideThicknessPx = pixelThickness;
    } else if (direction == DIRECTION_BOTH) {
        outsideThicknessPx = pixelThickness * 0.5f;
    }

    // This is used by the renderer for stroke evaluation.
    outStrokeThicknessPx = (direction == DIRECTION_BOTH) ? (pixelThickness * 0.5f) : pixelThickness;

    // Expand by outside thickness only (inside doesn't need extra pixels).
    if (outsideThicknessPx > 0.0f) {
        outExpansionPx = static_cast<A_long>(ceil((outsideThicknessPx / resolution_factor) + 1.0f + 1.0f));
    } else {
        outExpansionPx = 0;
    }
}

static PF_Err
FrameSetup(
    PF_InData* in_data,
    PF_OutData* out_data,
    PF_ParamDef* params[],
    PF_LayerDef* output)
{
    PF_Err err = PF_Err_NONE;

    PF_FpLong thickness = params[BORDER_THICKNESS]->u.fs_d.value;
    A_long direction = params[BORDER_DIRECTION]->u.pd.value;

    float strokeThicknessPx = 0.0f;
    A_long expansionPx = 0;
    BorderComputePixelThickness(in_data, thickness, direction, strokeThicknessPx, expansionPx);
    [[maybe_unused]] float strokeThicknessPxUnused = strokeThicknessPx;

    // IMPORTANT: In PF_Cmd_FRAME_SETUP, the input layer param is not valid per the SDK docs.
    // Use in_data->width/height as the base buffer size for expansion.
    const A_long srcW = in_data->width;
    const A_long srcH = in_data->height;

    if (expansionPx > 0) {
        // Check for integer overflow before computing expanded dimensions
        if (expansionPx > INT32_MAX / 2) {
            return PF_Err_OUT_OF_MEMORY;
        }
        A_long expansion = expansionPx * 2;
        if (srcW > INT32_MAX - expansion || srcH > INT32_MAX - expansion) {
            return PF_Err_OUT_OF_MEMORY;
        }
        out_data->width = srcW + expansion;
        out_data->height = srcH + expansion;
        out_data->origin.x = expansionPx;
        out_data->origin.y = expansionPx;
    } else {
        out_data->width = srcW;
        out_data->height = srcH;
        out_data->origin.x = 0;
        out_data->origin.y = 0;
    }

    return err;
}

// ============================================================================
// Render (host layer): AE world <-> FFI buffer mapping, then one
// border_render_frame() call into the Rust core.
// ============================================================================
static PF_Err
Render(
    PF_InData* in_data,
    PF_OutData* out_data,
    PF_ParamDef* params[],
    PF_LayerDef* output)
{
    PF_Err err = PF_Err_NONE;

    PF_EffectWorld* input = &params[BORDER_INPUT]->u.ld;

    PF_FpLong thickness = params[BORDER_THICKNESS]->u.fs_d.value;
    PF_Pixel8 color = params[BORDER_COLOR]->u.cd.value;
    A_u_char threshold = static_cast<A_u_char>(params[BORDER_THRESHOLD]->u.sd.value);
    A_long direction = params[BORDER_DIRECTION]->u.pd.value;
    PF_Boolean showLineOnly = params[BORDER_SHOW_LINE_ONLY]->u.bd.value;

    // Depth mapping preserves the legacy behavior bit-for-bit: the legacy
    // kernel branched only on PF_WORLD_IS_DEEP, i.e. 8bpp worlds -> u8 path
    // and any deep world (16bpp *and* 32bpp) -> u16 path. The Rust core's
    // 32bpp float path is not wired up here; switching the host to it is a
    // behavior change tracked as a separate issue (see
    // docs/spec/render-core-contract.md).
    const uint8_t depth = PF_WORLD_IS_DEEP(output) ? 16 : 8;

    AcBorderParams acParams;
    memset(&acParams, 0, sizeof(acParams));
    acParams.thickness = static_cast<double>(thickness);
    acParams.color_b = color.blue;
    acParams.color_g = color.green;
    acParams.color_r = color.red;
    acParams.threshold = threshold;
    acParams.show_line_only = showLineOnly ? 1 : 0;
    acParams.threads = static_cast<uint8_t>(BorderGetInternalThreadCount(output->height));
    acParams.direction = static_cast<int32_t>(direction);
    acParams.dsx_num = static_cast<uint32_t>(in_data->downsample_x.num);
    acParams.dsx_den = static_cast<uint32_t>(in_data->downsample_x.den);
    acParams.dsy_num = static_cast<uint32_t>(in_data->downsample_y.num);
    acParams.dsy_den = static_cast<uint32_t>(in_data->downsample_y.den);

    AcBuffer acInput;
    memset(&acInput, 0, sizeof(acInput));
    acInput.ptr = reinterpret_cast<uint8_t*>(input->data);
    acInput.geom.width = static_cast<uint32_t>(input->width);
    acInput.geom.height = static_cast<uint32_t>(input->height);
    acInput.geom.row_bytes = static_cast<size_t>(input->rowbytes);
    acInput.depth = depth;

    AcBuffer acOutput;
    memset(&acOutput, 0, sizeof(acOutput));
    acOutput.ptr = reinterpret_cast<uint8_t*>(output->data);
    acOutput.geom.width = static_cast<uint32_t>(output->width);
    acOutput.geom.height = static_cast<uint32_t>(output->height);
    acOutput.geom.row_bytes = static_cast<size_t>(output->rowbytes);
    acOutput.depth = depth;

    int ffiErr = AcStatus_Ok;
    const int st = border_render_frame(&acParams, &acInput, &acOutput, &ffiErr);
    if (st != AcStatus_Ok) {
        // The host guarantees valid, non-aliasing, aligned AE worlds, so any
        // non-Ok status is an internal failure (or a core panic caught at the
        // FFI boundary). Nothing was written; surface an AE error.
        return PF_Err_INTERNAL_STRUCT_DAMAGED;
    }

    return err;
}

extern "C" DllExport
PF_Err PluginDataEntryFunction2(
    PF_PluginDataPtr inPtr,
    PF_PluginDataCB2 inPluginDataCallBackPtr,
    SPBasicSuite* inSPBasicSuitePtr,
    const char* inHostName,
    const char* inHostVersion)
{
    PF_Err result = PF_Err_INVALID_CALLBACK;

    result = PF_REGISTER_EFFECT_EXT2(
        inPtr,
        inPluginDataCallBackPtr,
        "Border",
        "361do Border",
        "361do_plugins",
        AE_RESERVED_INFO,
        "EffectMain",
        "https://github.com/rebuildup/Ae_Border");

    return result;
}

extern "C" DllExport PF_Err
EffectMain(
    PF_Cmd            cmd,
    PF_InData* in_data,
    PF_OutData* out_data,
    PF_ParamDef* params[],
    PF_LayerDef* output,
    void* extra)
{
    PF_Err        err = PF_Err_NONE;

    try {
        switch (cmd) {
        case PF_Cmd_ABOUT:
            err = About(in_data, out_data, params, output);
            break;

        case PF_Cmd_GLOBAL_SETUP:
            err = GlobalSetup(in_data, out_data, params, output);
            break;

        case PF_Cmd_PARAMS_SETUP:
            err = ParamsSetup(in_data, out_data, params, output);
            break;

        case PF_Cmd_FRAME_SETUP:
            err = FrameSetup(in_data, out_data, params, output);
            break;

        case PF_Cmd_RENDER:
            err = Render(in_data, out_data, params, output);
            break;

        case PF_Cmd_SMART_PRE_RENDER:
        case PF_Cmd_SMART_RENDER:
            // We do not advertise Smart Render in out_flags2 (unchanged from
            // the legacy kernel; the old SmartRender code was dead and has
            // been removed with the kernel).
            err = PF_Err_UNRECOGNIZED_PARAM_TYPE;
            break;
        }
    }
    catch (PF_Err& thrown_err) {
        err = thrown_err;
    }
    return err;
}
