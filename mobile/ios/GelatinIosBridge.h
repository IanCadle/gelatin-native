#ifndef GELATIN_IOS_BRIDGE_H
#define GELATIN_IOS_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GelatinIosEngine GelatinIosEngine;

GelatinIosEngine* gelatin_ios_create_engine(
    const char* scene_utf8,
    uint32_t width,
    uint32_t height,
    uint8_t validation_layers
);

void gelatin_ios_attach_metal_layer(
    GelatinIosEngine* engine,
    void* ca_metal_layer_ptr,
    uint32_t width,
    uint32_t height,
    float scale_factor
);

void gelatin_ios_resize(
    GelatinIosEngine* engine,
    uint32_t width,
    uint32_t height,
    float scale_factor
);

uint64_t gelatin_ios_step_frame(GelatinIosEngine* engine, float dt_sec);

uint32_t gelatin_ios_validation_errors(const GelatinIosEngine* engine);

uint64_t gelatin_ios_rendered_frames(const GelatinIosEngine* engine);

int32_t gelatin_ios_eval_js_jsc(GelatinIosEngine* engine, const char* utf8_cstr);

size_t gelatin_ios_get_telemetry_json(
    const GelatinIosEngine* engine,
    uint8_t* out_buf,
    size_t cap
);

void gelatin_ios_destroy_engine(GelatinIosEngine* engine);

#ifdef __cplusplus
}
#endif

#endif // GELATIN_IOS_BRIDGE_H
