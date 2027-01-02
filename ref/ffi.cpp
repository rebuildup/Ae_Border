/*
    ffi.cpp — thin C ABI export for the verbatim old kernel (benchmark path).

    The Rust criterion bench calls ref_border_render_frame through this ABI so
    the old kernel and the Rust core are measured through identical C-ABI
    entry points. Layout is shared with crates/render-ffi via ref/ac_abi.h.
*/
#include "ac_abi.h"

extern "C" int BorderRefRenderFFIExported(const AcBorderParams* params,
                                          const AcBuffer* input, AcBuffer* output,
                                          int* err);

extern "C" int ref_border_render_frame(const AcBorderParams* params,
                                       const AcBuffer* input, AcBuffer* output,
                                       int* err)
{
    return BorderRefRenderFFIExported(params, input, output, err);
}
