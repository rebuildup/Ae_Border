/* AE_EffectCB.h — minimal harness stub (ref/ae_stub). */
#pragma once

#include "AE_Effect.h"

typedef struct SPBasicSuite {
    void* spare;
} SPBasicSuite;

typedef struct PF_RenderRequest {
    PF_Rect rect;
    A_long field;
    PF_Boolean spare_2;
    void* extra;
} PF_RenderRequest;

typedef struct PF_CheckoutResult {
    PF_Rect result_rect;
    PF_Rect max_result_rect;
    PF_Rect padding;
    PF_Boolean parallax;
    void* extra;
} PF_CheckoutResult;

typedef struct PF_PreRenderInput {
    PF_RenderRequest output_request;
} PF_PreRenderInput;

typedef struct PF_PreRenderOutput {
    void* pre_render_data;
    PF_Rect result_rect;
    PF_Rect max_result_rect;
} PF_PreRenderOutput;

typedef A_Err (*PF_CheckoutLayerFunc)(
    void* effect_ref,
    A_long index,
    A_long checkout_id,
    const PF_RenderRequest* request,
    A_long time,
    A_long time_step,
    PF_RationalScale time_scale,
    PF_CheckoutResult* result);

typedef struct PF_PreRenderCallbackSuite {
    PF_CheckoutLayerFunc checkout_layer;
} PF_PreRenderCallbackSuite;

typedef struct PF_PreRenderExtra {
    PF_PreRenderInput* input;
    PF_PreRenderOutput* output;
    const PF_PreRenderCallbackSuite* cb;
} PF_PreRenderExtra;

typedef A_Err (*PF_CheckoutLayerPixelsFunc)(
    void* effect_ref,
    A_long checkout_id,
    PF_EffectWorld** world);

typedef A_Err (*PF_CheckoutOutputFunc)(
    void* effect_ref,
    PF_EffectWorld** world);

typedef A_Err (*PF_CheckinLayerPixelsFunc)(
    void* effect_ref,
    A_long checkout_id);

typedef struct PF_SmartRenderInput {
    void* pre_render_data;
} PF_SmartRenderInput;

typedef struct PF_SmartRenderCallbackSuite {
    PF_CheckoutLayerPixelsFunc checkout_layer_pixels;
    PF_CheckoutOutputFunc checkout_output;
    PF_CheckinLayerPixelsFunc checkin_layer_pixels;
} PF_SmartRenderCallbackSuite;

typedef struct PF_SmartRenderExtra {
    PF_SmartRenderInput* input;
    const PF_SmartRenderCallbackSuite* cb;
} PF_SmartRenderExtra;
