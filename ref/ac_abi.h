/* ac_abi.h — ref-harness view of the shared Border render-core C ABI.
 * Canonical declaration lives in the repo-root RenderFFI.h (host-owned);
 * this file adds the ref-harness entry point for the verbatim old kernel. */
#ifndef AC_ABI_H
#define AC_ABI_H

#include "../RenderFFI.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Ref harness entry (FFI wrapper around the verbatim old kernel). */
int ref_border_render_frame(const AcBorderParams* params, const AcBuffer* input,
                            AcBuffer* output, int* err);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* AC_ABI_H */
