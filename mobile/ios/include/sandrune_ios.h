#ifndef SANDRUNE_IOS_H
#define SANDRUNE_IOS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#define SANDRUNE_IOS_API __attribute__((visibility("default")))
#else
#define SANDRUNE_IOS_API
#endif

/* Default Jetsam safety headroom: 512 MiB reserved above model + KV cache. */
#define SANDRUNE_IOS_DEFAULT_SAFETY_HEADROOM_BYTES (512ULL * 1024ULL * 1024ULL)

/* Default context window and conservative FP16 KV bytes per token estimate. */
#define SANDRUNE_IOS_DEFAULT_CONTEXT_SIZE          2048U
#define SANDRUNE_IOS_DEFAULT_KV_BYTES_PER_TOKEN    (131072ULL)

typedef struct sandrune_ios_ctx sandrune_ios_ctx_t;

typedef enum sandrune_ios_status {
    SANDRUNE_IOS_OK                   =  0,
    SANDRUNE_IOS_ERR_INVALID_ARG      = -1,
    SANDRUNE_IOS_ERR_FILE_NOT_FOUND   = -2,
    SANDRUNE_IOS_ERR_OOM_HEADROOM     = -3,
    SANDRUNE_IOS_ERR_MODEL_LOAD       = -4,
    SANDRUNE_IOS_ERR_CONTEXT_INIT     = -5,
    SANDRUNE_IOS_ERR_TOKENIZE         = -6,
    SANDRUNE_IOS_ERR_DECODE           = -7,
    SANDRUNE_IOS_ERR_BUFFER_TOO_SMALL = -8,
    SANDRUNE_IOS_ERR_HEAT             = -10,
    SANDRUNE_IOS_ERR_INTERNAL         = -9
} sandrune_ios_status_t;

typedef struct sandrune_ios_config {
    const char * model_path;            /* Required path to local GGUF model file. */
    const char * engram_path;           /* Optional path to zero-VRAM CPU .keng Engram v2 file. */
    uint32_t     context_size;          /* 0 -> SANDRUNE_IOS_DEFAULT_CONTEXT_SIZE. */
    uint32_t     n_batch;               /* 0 -> min(context_size, 512). */
    int32_t      n_gpu_layers;          /* < 0 -> offload all layers to ggml-metal (999). */
    int32_t      n_threads;             /* <= 0 -> auto-detect bounded CPU thread count. */
    uint64_t     safety_headroom_bytes; /* 0 -> SANDRUNE_IOS_DEFAULT_SAFETY_HEADROOM_BYTES. */
    uint64_t     kv_bytes_per_token;    /* 0 -> SANDRUNE_IOS_DEFAULT_KV_BYTES_PER_TOKEN. */
} sandrune_ios_config_t;

typedef struct sandrune_ios_memory_budget {
    uint64_t physical_memory_bytes;
    uint64_t jetsam_available_bytes;
    uint64_t metal_recommended_max_working_set_bytes;
    uint64_t effective_limit_bytes;
    uint64_t safety_headroom_bytes;
    uint64_t estimated_kv_cache_bytes;
    uint64_t estimated_model_bytes;
    uint64_t estimated_total_bytes;
    int32_t  fits_in_budget;
} sandrune_ios_memory_budget_t;

/* All times use a single monotonic clock. A rate needs at least two tokens. */
typedef struct sandrune_ios_timing {
    double start;
    double first;
    double last;
    int32_t count;
    int32_t prompt;
    int32_t skipped;
} sandrune_ios_timing_t;

SANDRUNE_IOS_API sandrune_ios_timing_t sandrune_ios_last_timing(sandrune_ios_ctx_t * ctx);
SANDRUNE_IOS_API void sandrune_ios_reset_history(sandrune_ios_ctx_t * ctx);
SANDRUNE_IOS_API int32_t sandrune_ios_lfm_chat(const sandrune_ios_ctx_t * ctx);

/* Negative while hot, positive seconds during cooldown, zero when ready. */
SANDRUNE_IOS_API int32_t sandrune_ios_heat_wait(void);

/* Returns a zero-initialized config populated with safe iOS defaults. */
SANDRUNE_IOS_API sandrune_ios_config_t sandrune_ios_default_config(void);

/*
 * Queries live iOS Jetsam (os_proc_available_memory), physical memory, and
 * Metal recommendedMaxWorkingSetSize, and evaluates whether a model file plus
 * KV cache estimate and safety headroom fits safely without triggering SIGKILL.
 *
 * If model_path is NULL or empty, estimated_model_bytes is 0 and the caller
 * receives live device/Jetsam memory telemetry.
 */
SANDRUNE_IOS_API sandrune_ios_status_t sandrune_ios_memory_budget(
    const char                   * model_path,
    uint32_t                       context_size,
    uint64_t                       safety_headroom_bytes,
    uint64_t                       kv_bytes_per_token,
    sandrune_ios_memory_budget_t * out_budget);

/*
 * Evaluates live Jetsam memory budget BEFORE loading the GGUF model.
 * Returns SANDRUNE_IOS_ERR_OOM_HEADROOM without loading the model if the
 * estimated footprint exceeds the safe budget.
 */
SANDRUNE_IOS_API sandrune_ios_status_t sandrune_ios_init(
    const sandrune_ios_config_t  * config,
    sandrune_ios_ctx_t          ** out_ctx,
    sandrune_ios_memory_budget_t * out_budget);

/*
 * Runs prompt prefill and autoregressive Metal-backed generation into
 * out_buffer (always NUL-terminated when out_buffer_size > 0).
 *
 * On SANDRUNE_IOS_ERR_BUFFER_TOO_SMALL, out_bytes_written receives the full
 * byte length (excluding NUL) required to hold the generated UTF-8 output.
 */
SANDRUNE_IOS_API sandrune_ios_status_t sandrune_ios_generate(
    sandrune_ios_ctx_t * ctx,
    const char         * prompt,
    int32_t              max_tokens,
    float                temperature,
    float                top_p,
    char               * out_buffer,
    size_t               out_buffer_size,
    size_t             * out_bytes_written);

/* Releases llama_context, llama_model, and wrapper state safely (NULL-safe). */
SANDRUNE_IOS_API void sandrune_ios_free(sandrune_ios_ctx_t * ctx);

/* Returns a static ASCII diagnostic string for a status code. */
SANDRUNE_IOS_API const char * sandrune_ios_status_string(sandrune_ios_status_t status);

#ifdef __cplusplus
}
#endif

#endif /* SANDRUNE_IOS_H */
