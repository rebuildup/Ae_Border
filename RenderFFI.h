/*
    RenderFFI.h — Border render-core C ABI, host-side declaration.

    Canonical layout declaration shared by:
      - the C++ host layer (Border.cpp),
      - the Rust FFI crate (crates/render-ffi/src/lib.rs, #[repr(C)] mirror),
      - the ref harness (ref/ac_abi.h includes this file).

    Depth codes (logical 4ch premultiplied, AE native ARGB memory order,
    alpha first): 8 = u8x4, 16 = u16x4 (AE 0..32768 channel scale), 32 = f32x4.
    Layout is cross-checked at runtime by crates/render-ffi/tests/golden_ffi.rs
    (Rust core vs verbatim old kernel, both driven through this ABI).
*/
#ifndef BORDER_RENDER_FFI_H
#define BORDER_RENDER_FFI_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct AcGeometry {
    uint32_t width;
    uint32_t height;
    size_t row_bytes; /* >= width * pixel_size; padding preserved */
} AcGeometry;

typedef struct AcBuffer {
    uint8_t* ptr;
    AcGeometry geom;
    uint8_t depth; /* 8 / 16 / 32 */
} AcBuffer;

typedef struct AcBorderParams {
    /* Raw values exactly as the old kernel consumed them; unit conversion
     * (slider scale, PF_Pixel8 color param, downsample passthrough) stays in
     * the C++ host layer. */
    double thickness;      /* raw Stroke Width slider value (A_FpLong) */
    uint8_t color_b;      /* PF_Pixel8 color param, alpha ignored by the kernel */
    uint8_t color_g;
    uint8_t color_r;
    uint8_t reserved0;
    uint8_t threshold;      /* raw Threshold slider value cast to A_u_char (0..255) */
    uint8_t show_line_only; /* 0 / 1 */
    uint8_t threads;        /* worker threads for the render (1 = legacy default) */
    uint8_t reserved1;
    int32_t direction;      /* 1 = Both, 2 = Inside, 3 = Outside */
    uint32_t dsx_num;       /* in_data->downsample_x passthrough */
    uint32_t dsx_den;
    uint32_t dsy_num;       /* in_data->downsample_y passthrough */
    uint32_t dsy_den;
} AcBorderParams;

enum {
    AcStatus_Ok = 0,
    AcStatus_NullArgument = 1,
    AcStatus_InvalidGeometry = 2,
    AcStatus_BufferTooSmall = 3,
    AcStatus_UnsupportedDepth = 4,
    AcStatus_Misaligned = 5,
    AcStatus_Aliased = 6,
    AcStatus_Overflow = 7,
    AcStatus_Panic = 8,
    AcStatus_Internal = 9,
};

/* Frame-unit render entry implemented by crates/render-ffi (Rust staticlib).
 * `err`, when non-null, receives the same status as the return value. */
int border_render_frame(const AcBorderParams* params,
                        const AcBuffer* input,
                        AcBuffer* output,
                        int* err);

#ifdef __cplusplus
} /* extern "C" */
#endif

/* Layout pinning: the Rust #[repr(C)] mirror must keep these offsets. */
#ifdef __cplusplus
static_assert(sizeof(AcGeometry) == 16, "AcGeometry layout");
static_assert(sizeof(AcBuffer) == 32, "AcBuffer layout");
static_assert(offsetof(AcBorderParams, thickness) == 0, "thickness offset");
static_assert(offsetof(AcBorderParams, color_b) == 8, "color_b offset");
static_assert(offsetof(AcBorderParams, threshold) == 12, "threshold offset");
static_assert(offsetof(AcBorderParams, direction) == 16, "direction offset");
static_assert(offsetof(AcBorderParams, dsx_num) == 20, "dsx_num offset");
static_assert(offsetof(AcBorderParams, dsy_den) == 32, "dsy_den offset");
static_assert(sizeof(AcBorderParams) == 40, "AcBorderParams layout");
#endif

#endif /* BORDER_RENDER_FFI_H */
