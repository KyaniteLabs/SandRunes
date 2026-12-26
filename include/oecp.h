/* OECP-1.0 Local C99 ABI Header (Open Engine Composition Protocol v1.0).
 *
 * Pure ISO C99, zero external dependencies.
 * All structs passed by pointer open with uint32_t size (set to sizeof(...))
 * and grow only at the end for forward/backward ABI stability.
 */
#ifndef OECP_H
#define OECP_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifdef LLAMA_SHARED
#    if defined(_WIN32) && !defined(__MINGW32__)
#        ifdef LLAMA_BUILD
#            define OECP_API __declspec(dllexport)
#        else
#            define OECP_API __declspec(dllimport)
#        endif
#    else
#        define OECP_API __attribute__ ((visibility ("default")))
#    endif
#else
#    define OECP_API
#endif

struct llama_model;
struct llama_context;

#define OECP_ABI_VERSION      1u
#define OECP_STATUS_COUNT     12u

#define OECP_WIRE_MAGIC       0x5043454Fu /* "OECP" little-endian */
#define OECP_UDS_HEADER_SIZE  24u
#define OECP_UDS_MAX_PAYLOAD  65536u
#define OECP_SHM_PAGE_OFFSET  4096u
#define OECP_CACHE_LINE_BYTES 64u
#define OECP_SOCKET_MODE      0600u

#define OECP_VOCAB_PROBE_V1 "oecp tokenizer probe 0123456789 \xce\x91\xce\xb8\xce\xae\xce\xbd\xce\xb1 \xe6\x9d\xb1\xe4\xba\xac \xf0\x9f\x9a\x80\n\t"

#define OECP_SESSION_FLAG_COLD               (1u << 0)
#define OECP_SESSION_FLAG_ENABLE_METRICS_TAP (1u << 1)

#define OECP_VERIFY_FLAG_PREFIX        (1u << 0)
#define OECP_VERIFY_FLAG_SAMPLED       (1u << 1)
#define OECP_VERIFY_FLAG_ALLOW_INEXACT (1u << 2)
#define OECP_VERIFY_FLAG_WANT_METRICS  (1u << 3)
#define OECP_VERIFY_FLAG_WANT_PIECES   (1u << 4)

#define OECP_MANAGED_FLAG_DISABLE_SPEC  (1u << 0)
#define OECP_MANAGED_FLAG_DRAFT_PENALTY (1u << 1)
#define OECP_MANAGED_FLAG_WANT_METRICS  (1u << 2)

#define OECP_METRICS_VALID_MARGIN  (1u << 0)
#define OECP_METRICS_VALID_PROB    (1u << 1)
#define OECP_METRICS_VALID_ENTROPY (1u << 2)

#define OECP_LEVEL_0_BIT (1u << 0)
#define OECP_LEVEL_1_BIT (1u << 1)
#define OECP_LEVEL_2_BIT (1u << 2)
#define OECP_LEVEL_3_BIT (1u << 3)

typedef enum oecp_status {
    OECP_OK                   = 0,
    OECP_ERR_UNSUPPORTED      = 1,
    OECP_ERR_INVALID_ARG      = 2,
    OECP_ERR_VOCAB_MISMATCH   = 3,
    OECP_ERR_EXACTNESS_LIMIT  = 4,
    OECP_ERR_ROLLBACK_RANGE   = 5,
    OECP_ERR_STATE_FORMAT     = 6,
    OECP_ERR_INTEGRITY        = 7,
    OECP_ERR_CARRIER_MISMATCH = 8,
    OECP_ERR_CAPACITY         = 9,
    OECP_ERR_BUSY             = 10,
    OECP_ERR_INTERNAL         = 11
} oecp_status_t;

typedef enum oecp_rollback_strategy {
    OECP_ROLLBACK_UNDECLARED        = 0,
    OECP_ROLLBACK_NATIVE_TRUNCATE   = 1,
    OECP_ROLLBACK_RING_SNAPSHOT     = 2,
    OECP_ROLLBACK_CHECKPOINT_REPLAY = 3,
    OECP_ROLLBACK_WINDOW_ONLY       = 4
} oecp_rollback_strategy_t;

typedef enum oecp_uds_opcode {
    OECP_UDS_OP_PING             = 0x0001u,
    OECP_UDS_OP_GET_CAPABILITIES = 0x0002u,
    OECP_UDS_OP_SESSION_OPEN     = 0x0010u,
    OECP_UDS_OP_SESSION_RESET    = 0x0011u,
    OECP_UDS_OP_SESSION_CLOSE    = 0x0012u,
    OECP_UDS_OP_PREFILL          = 0x0020u,
    OECP_UDS_OP_VERIFY_BATCH     = 0x0021u,
    OECP_UDS_OP_COMMIT_REWIND    = 0x0022u,
    OECP_UDS_OP_DRAFT            = 0x0023u,
    OECP_UDS_OP_MANAGED_ROUND    = 0x0024u,
    OECP_UDS_OP_STATE_DESCRIBE   = 0x0030u,
    OECP_UDS_OP_STATE_EXPORT     = 0x0031u,
    OECP_UDS_OP_STATE_IMPORT     = 0x0032u
} oecp_uds_opcode_t;

typedef struct oecp_engine  oecp_engine_t;
typedef struct oecp_session oecp_session_t;

typedef struct oecp_str {
    const char * ptr;
    size_t       len;
} oecp_str_t;

typedef struct oecp_step_metrics {
    float    logit_margin;
    float    top1_prob;
    float    entropy_nats;
    uint32_t valid_flags;
    uint64_t kv_bytes_used;
    uint32_t decode_us;
    uint32_t reserved;
} oecp_step_metrics_t;

typedef char oecp_assert_step_metrics_32_[(sizeof(oecp_step_metrics_t) == 32u) ? 1 : -1];

typedef struct oecp_verify_req {
    uint32_t         size;
    const uint32_t * tokens;
    uint32_t         n_tokens;
    uint32_t         flags;
    uint8_t          topk_n;
} oecp_verify_req_t;

typedef struct oecp_verify_resp {
    uint32_t              size;
    uint32_t            * argmax_ids;
    uint32_t              rows_evaluated;
    uint16_t              eog_ordinal;
    uint16_t              reserved;
    uint64_t              verify_us;
    oecp_step_metrics_t * metrics;
} oecp_verify_resp_t;

typedef struct oecp_managed_req {
    uint32_t size;
    uint32_t anchor_token;
    uint32_t max_k;
    uint32_t flags;
} oecp_managed_req_t;

typedef struct oecp_managed_resp {
    uint32_t            size;
    uint32_t          * emitted_tokens;
    uint32_t            n_emitted;
    uint32_t            offered;
    uint32_t            accepted;
    uint32_t            verify_rows;
    uint16_t            eog_ordinal;
    uint16_t            reserved;
    uint64_t            draft_us;
    uint64_t            verify_us;
    uint64_t            commit_us;
    oecp_step_metrics_t metrics;
} oecp_managed_resp_t;

typedef struct oecp_transport_desc {
    uint32_t   size;
    uint32_t   kind;
    uint32_t   version;
    uint32_t   mode_bits;
    uint64_t   max_payload_bytes;
    oecp_str_t endpoint;
    bool       supported;
} oecp_transport_desc_t;

typedef struct oecp_capability_desc {
    uint32_t size;
    uint32_t abi_version;
    uint32_t supported_levels_mask;
    uint32_t greedy_batched_exact_max_width;
    uint32_t rollback_strategy;
    int32_t  rollback_max_depth;
    uint32_t carrier_layout;
    uint32_t vocab_size;
    uint64_t vocab_fingerprint;
    bool     reference_mode;
    bool     rollback_exact;
    bool     kv_import_exact;
    bool     concurrency_exact;
} oecp_capability_desc_t;

typedef struct oecp_uds_frame_header {
    uint32_t magic;
    uint16_t version;
    uint16_t opcode;
    uint64_t req_id;
    uint32_t status_or_flags;
    uint32_t payload_len;
} oecp_uds_frame_header_t;

typedef struct oecp_engine_ops {
    uint32_t size;
    oecp_status_t (*get_capabilities_json)(void * ctx, char * buf, size_t cap, size_t * out_len);
    oecp_status_t (*session_open)(void * ctx, oecp_str_t model_id, uint32_t max_ctx,
                                  uint64_t vocab_fp, uint32_t flags, void ** out_sess_ctx);
    oecp_status_t (*session_reset)(void * sess_ctx);
    void          (*session_close)(void * sess_ctx);
    oecp_status_t (*prefill)(void * sess_ctx, const uint32_t * tokens, uint32_t n_tokens,
                             uint32_t pos0, uint32_t flags, uint32_t * out_next_token,
                             oecp_step_metrics_t * out_metrics);
    oecp_status_t (*verify_batch)(void * sess_ctx, const oecp_verify_req_t * req,
                                  oecp_verify_resp_t * resp);
    oecp_status_t (*commit_rewind)(void * sess_ctx, uint32_t keep_pos);
    oecp_status_t (*managed_round)(void * sess_ctx, const oecp_managed_req_t * req,
                                   oecp_managed_resp_t * resp);
} oecp_engine_ops_t;

OECP_API oecp_status_t oecp_get_capabilities_json(const oecp_engine_t * eng, char * buf, size_t cap, size_t * out_len);
OECP_API oecp_status_t oecp_session_open(oecp_engine_t * eng, oecp_str_t model_id, uint32_t max_ctx,
                                uint64_t vocab_fp, uint32_t flags, oecp_session_t ** out_sid);
OECP_API oecp_status_t oecp_session_reset(oecp_session_t * sid);
OECP_API void          oecp_session_close(oecp_session_t * sid);
OECP_API oecp_status_t oecp_prefill(oecp_session_t * sid, const uint32_t * tokens, uint32_t n_tokens,
                           uint32_t pos0, uint32_t flags, uint32_t * out_next_token,
                           oecp_step_metrics_t * out_metrics);
OECP_API oecp_status_t oecp_verify_batch(oecp_session_t * sid, const oecp_verify_req_t * req,
                                oecp_verify_resp_t * resp);
OECP_API oecp_status_t oecp_commit_rewind(oecp_session_t * sid, uint32_t keep_pos);
OECP_API oecp_status_t oecp_managed_round(oecp_session_t * sid, const oecp_managed_req_t * req,
                                 oecp_managed_resp_t * resp);

OECP_API oecp_status_t oecp_engine_create(const oecp_capability_desc_t * caps,
                                 const oecp_engine_ops_t * ops,
                                 void * ctx,
                                 oecp_engine_t ** out_eng);
OECP_API void          oecp_engine_destroy(oecp_engine_t * eng);

OECP_API uint32_t      oecp_abi_version(void);
OECP_API bool          oecp_status_is_valid(int32_t code);
OECP_API const char  * oecp_status_name(oecp_status_t status);
OECP_API oecp_status_t oecp_status_from_name(const char * name, oecp_status_t * out_status);

OECP_API oecp_status_t oecp_validate_capability_desc(const oecp_capability_desc_t * caps);
OECP_API oecp_status_t oecp_validate_transport_desc(const oecp_transport_desc_t * desc);
OECP_API oecp_status_t oecp_validate_verify_req(const oecp_verify_req_t * req, uint32_t max_exact_width);
OECP_API oecp_status_t oecp_validate_verify_resp(const oecp_verify_resp_t * resp, uint32_t n_tokens);
OECP_API oecp_status_t oecp_validate_managed_req(const oecp_managed_req_t * req);
OECP_API oecp_status_t oecp_validate_managed_resp(const oecp_managed_resp_t * resp, uint32_t max_k);

OECP_API oecp_status_t oecp_uds_header_encode(const oecp_uds_frame_header_t * hdr,
                                     uint8_t out_buf[OECP_UDS_HEADER_SIZE]);
OECP_API oecp_status_t oecp_uds_header_decode(const uint8_t in_buf[OECP_UDS_HEADER_SIZE],
                                     uint32_t max_payload,
                                     oecp_uds_frame_header_t * out_hdr);

OECP_API uint32_t      oecp_crc32(uint32_t init_crc, const uint8_t * data, size_t len);
OECP_API uint64_t      oecp_vocab_fingerprint_v1(uint32_t vocab_size,
                                        const uint32_t * eos_ids, size_t n_eos,
                                        const uint32_t * probe_ids, size_t n_probe);

OECP_API oecp_status_t llama_oecp_engine_create(struct llama_model * model,
                                       struct llama_context * ctx,
                                       uint32_t max_exact_width,
                                       oecp_engine_t ** out_eng);
OECP_API oecp_status_t llama_oecp_uds_handle_client_fd(oecp_engine_t * eng, int client_fd);

#ifdef __cplusplus
}
#endif
#endif /* OECP_H */
