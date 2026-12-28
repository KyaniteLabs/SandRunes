// ASan/UBSan test for OECP-1.0 C99 ABI, golden vectors, UDS frame transport,
// mock L1 session lifecycle, and native llama_ls_* null/bounds guards.

#include "llama.h"
#include "oecp.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <sys/socket.h>
#include <unistd.h>
#endif

static int g_checks = 0;

#define CHECK(cond) do { \
    ++g_checks; \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond); \
        std::exit(1); \
    } \
} while (0)

struct mock_state {
    uint32_t last_pos = 0;
    uint32_t rewind_pos = 0;
    int open_calls = 0;
    int reset_calls = 0;
    int close_calls = 0;
};

static oecp_status_t mock_caps_json(void *, char * buf, size_t cap, size_t * out_len) {
    static const char k_json[] = "{\"oecp_version\":\"1.0\",\"supported_levels\":[0,1]}";
    const size_t n = sizeof(k_json) - 1;
    if (out_len) {
        *out_len = n;
    }
    if (!buf || cap < n) {
        return OECP_ERR_CAPACITY;
    }
    std::memcpy(buf, k_json, n);
    return OECP_OK;
}

static oecp_status_t mock_open(void * ctx, oecp_str_t, uint32_t, uint64_t vocab_fp, uint32_t, void ** out_sess) {
    auto * st = static_cast<mock_state *>(ctx);
    if (vocab_fp != 0x78bde8e043c80c51ULL) {
        return OECP_ERR_VOCAB_MISMATCH;
    }
    ++st->open_calls;
    *out_sess = st;
    return OECP_OK;
}

static oecp_status_t mock_reset(void * sess) {
    auto * st = static_cast<mock_state *>(sess);
    st->last_pos = 0;
    st->rewind_pos = 0;
    ++st->reset_calls;
    return OECP_OK;
}

static void mock_close(void * sess) {
    if (sess) {
        ++static_cast<mock_state *>(sess)->close_calls;
    }
}

static oecp_status_t mock_prefill(void * sess, const uint32_t * tokens, uint32_t n_tokens,
                                  uint32_t pos0, uint32_t, uint32_t * out_next,
                                  oecp_step_metrics_t * out_metrics) {
    auto * st = static_cast<mock_state *>(sess);
    st->last_pos = pos0 + n_tokens;
    if (out_next) {
        *out_next = tokens[n_tokens - 1] + 1u;
    }
    if (out_metrics) {
        std::memset(out_metrics, 0, sizeof(*out_metrics));
        out_metrics->valid_flags = OECP_METRICS_VALID_MARGIN;
        out_metrics->logit_margin = 1.5f;
    }
    return OECP_OK;
}

static oecp_status_t mock_verify(void *, const oecp_verify_req_t * req, oecp_verify_resp_t * resp) {
    for (uint32_t i = 0; i < req->n_tokens; ++i) {
        resp->argmax_ids[i] = req->tokens[i] + 10u;
    }
    resp->rows_evaluated = req->n_tokens;
    resp->eog_ordinal = 0xFFFFu;
    resp->verify_us = 42u;
    return OECP_OK;
}

static oecp_status_t mock_rewind(void * sess, uint32_t keep_pos) {
    auto * st = static_cast<mock_state *>(sess);
    if (keep_pos > st->last_pos) {
        return OECP_ERR_ROLLBACK_RANGE;
    }
    st->rewind_pos = keep_pos;
    st->last_pos = keep_pos;
    return OECP_OK;
}

static oecp_status_t mock_managed(void *, const oecp_managed_req_t * req, oecp_managed_resp_t * resp) {
    const uint32_t emit = req->max_k > 0 ? 2u : 1u;
    resp->emitted_tokens[0] = req->anchor_token + 1u;
    if (emit > 1u) {
        resp->emitted_tokens[1] = req->anchor_token + 2u;
    }
    resp->n_emitted = emit;
    resp->offered = req->max_k;
    resp->accepted = emit > 0 ? emit - 1u : 0u;
    resp->verify_rows = emit;
    resp->eog_ordinal = 0xFFFFu;
    return OECP_OK;
}

#ifndef _WIN32
static bool read_exact_fd(int fd, uint8_t * dst, size_t n) {
    size_t got = 0;
    while (got < n) {
        ssize_t r = ::read(fd, dst + got, n - got);
        if (r <= 0) {
            return false;
        }
        got += (size_t)r;
    }
    return true;
}

static bool write_exact_fd(int fd, const uint8_t * src, size_t n) {
    size_t put = 0;
    while (put < n) {
        ssize_t w = ::write(fd, src + put, n - put);
        if (w <= 0) {
            return false;
        }
        put += (size_t)w;
    }
    return true;
}

static void put_u32_le(uint8_t * p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void put_u64_le(uint8_t * p, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        p[i] = (uint8_t)((v >> (i * 8)) & 0xFFu);
    }
}

static uint32_t get_u32_le(const uint8_t * p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void uds_rpc(int fd, uint16_t opcode, uint64_t req_id, uint32_t flags,
                    const std::vector<uint8_t> & req_body,
                    oecp_uds_frame_header_t * out_hdr,
                    std::vector<uint8_t> & out_body) {
    oecp_uds_frame_header_t hdr = {
        OECP_WIRE_MAGIC, OECP_ABI_VERSION, opcode, req_id, flags, (uint32_t)req_body.size()
    };
    uint8_t raw[OECP_UDS_HEADER_SIZE];
    CHECK(oecp_uds_header_encode(&hdr, raw) == OECP_OK);
    CHECK(write_exact_fd(fd, raw, sizeof(raw)));
    if (!req_body.empty()) {
        CHECK(write_exact_fd(fd, req_body.data(), req_body.size()));
    }
    uint8_t rraw[OECP_UDS_HEADER_SIZE];
    CHECK(read_exact_fd(fd, rraw, sizeof(rraw)));
    CHECK(oecp_uds_header_decode(rraw, OECP_UDS_MAX_PAYLOAD, out_hdr) == OECP_OK);
    CHECK(out_hdr->req_id == req_id);
    out_body.resize(out_hdr->payload_len);
    if (out_hdr->payload_len > 0) {
        CHECK(read_exact_fd(fd, out_body.data(), out_hdr->payload_len));
    }
}
#endif

static void test_abi_and_vectors() {
    CHECK(oecp_abi_version() == 1u);
    CHECK(sizeof(oecp_step_metrics_t) == 32u);
    CHECK(OECP_STATUS_COUNT == 12u);

    for (int i = 0; i < (int)OECP_STATUS_COUNT; ++i) {
        CHECK(oecp_status_is_valid(i));
        const char * name = oecp_status_name(static_cast<oecp_status_t>(i));
        CHECK(name != nullptr && name[0] != '\0');
        oecp_status_t parsed = OECP_ERR_INTERNAL;
        CHECK(oecp_status_from_name(name, &parsed) == OECP_OK);
        CHECK((int)parsed == i);
    }
    CHECK(!oecp_status_is_valid(-1));
    CHECK(!oecp_status_is_valid(12));
    oecp_status_t dummy = OECP_OK;
    CHECK(oecp_status_from_name("OECP_NO_SUCH", &dummy) == OECP_ERR_INVALID_ARG);

    const char * crc_vec = "123456789";
    CHECK(oecp_crc32(0u, reinterpret_cast<const uint8_t *>(crc_vec), 9u) == 0xcbf43926u);
    CHECK(oecp_crc32(0u, nullptr, 0u) == 0u);
    CHECK(oecp_crc32(0x12345678u, reinterpret_cast<const uint8_t *>(crc_vec), 0u) == 0x12345678u);

    // Incremental chaining and large unaligned buffer vs bitwise reference CRC-32.
    auto ref_crc32 = [](uint32_t init_crc, const uint8_t * data, size_t len) -> uint32_t {
        uint32_t crc = init_crc ^ 0xFFFFFFFFu;
        for (size_t i = 0; i < len; ++i) {
            crc ^= (uint32_t)data[i];
            for (int b = 0; b < 8; ++b) {
                const uint32_t mask = (uint32_t)-(int32_t)(crc & 1u);
                crc = (crc >> 1) ^ (0xEDB88320u & mask);
            }
        }
        return crc ^ 0xFFFFFFFFu;
    };
    uint32_t inc_crc = 0u;
    for (size_t i = 0; i < 9u; ++i) {
        inc_crc = oecp_crc32(inc_crc, reinterpret_cast<const uint8_t *>(crc_vec + i), 1u);
    }
    CHECK(inc_crc == 0xcbf43926u);

    std::vector<uint8_t> big(65536u + 13u);
    for (size_t i = 0; i < big.size(); ++i) {
        big[i] = (uint8_t)((i * 131u + 17u) & 0xFFu);
    }
    CHECK(oecp_crc32(0u, big.data(), big.size()) == ref_crc32(0u, big.data(), big.size()));
    CHECK(oecp_crc32(0u, big.data() + 3u, big.size() - 6u) == ref_crc32(0u, big.data() + 3u, big.size() - 6u));
    uint32_t split_crc = oecp_crc32(0u, big.data(), 1003u);
    split_crc = oecp_crc32(split_crc, big.data() + 1003u, 33333u);
    split_crc = oecp_crc32(split_crc, big.data() + 34336u, big.size() - 34336u);
    CHECK(split_crc == ref_crc32(0u, big.data(), big.size()));

    // Multi-block SHA-256 fingerprint determinism (> 64 bytes input).
    std::vector<uint32_t> many_eos(12), many_probe(40);
    for (size_t i = 0; i < many_eos.size(); ++i) many_eos[i] = (uint32_t)(1000u - i * 3u);
    for (size_t i = 0; i < many_probe.size(); ++i) many_probe[i] = (uint32_t)(i * 7u + 1u);
    const uint64_t fp_a = oecp_vocab_fingerprint_v1(151936u, many_eos.data(), many_eos.size(), many_probe.data(), many_probe.size());
    std::vector<uint32_t> many_eos_rev(many_eos.rbegin(), many_eos.rend());
    const uint64_t fp_b = oecp_vocab_fingerprint_v1(151936u, many_eos_rev.data(), many_eos_rev.size(), many_probe.data(), many_probe.size());
    CHECK(fp_a == fp_b && fp_a != 0ULL);

    const uint32_t eos1[] = { 2u };
    const uint32_t probe1[] = { 10u, 20u, 30u };
    CHECK(oecp_vocab_fingerprint_v1(32000u, eos1, 1u, probe1, 3u) == 0x78bde8e043c80c51ULL);

    // Unsorted EOS IDs must canonicalize to the identical Python golden vector.
    const uint32_t eos2[] = { 128009u, 128001u };
    const uint32_t probe2[] = { 5u, 7u };
    CHECK(oecp_vocab_fingerprint_v1(128256u, eos2, 2u, probe2, 2u) == 0x0bf877dfe575fa5aULL);
}

static void test_validators_and_uds_codec() {
    oecp_capability_desc_t caps = {};
    caps.size = sizeof(caps);
    caps.abi_version = OECP_ABI_VERSION;
    caps.supported_levels_mask = OECP_LEVEL_0_BIT | OECP_LEVEL_1_BIT;
    caps.greedy_batched_exact_max_width = 8u;
    caps.rollback_strategy = OECP_ROLLBACK_NATIVE_TRUNCATE;
    caps.vocab_size = 32000u;
    caps.vocab_fingerprint = 0x78bde8e043c80c51ULL;
    CHECK(oecp_validate_capability_desc(&caps) == OECP_OK);

    caps.abi_version = 99u;
    CHECK(oecp_validate_capability_desc(&caps) == OECP_ERR_INVALID_ARG);
    caps.abi_version = OECP_ABI_VERSION;

    oecp_transport_desc_t tdesc = {};
    tdesc.size = sizeof(tdesc);
    tdesc.kind = 1u;
    tdesc.version = 1u;
    tdesc.max_payload_bytes = OECP_UDS_MAX_PAYLOAD;
    tdesc.supported = true;
    CHECK(oecp_validate_transport_desc(&tdesc) == OECP_OK);
    tdesc.max_payload_bytes = 0u;
    CHECK(oecp_validate_transport_desc(&tdesc) == OECP_ERR_INVALID_ARG);

    const uint32_t toks[] = { 1u, 2u, 3u };
    oecp_verify_req_t vreq = { sizeof(vreq), toks, 3u, OECP_VERIFY_FLAG_PREFIX, 0u };
    CHECK(oecp_validate_verify_req(&vreq, 8u) == OECP_OK);
    CHECK(oecp_validate_verify_req(&vreq, 2u) == OECP_ERR_EXACTNESS_LIMIT);

    uint32_t argmax[3] = {};
    oecp_verify_resp_t vresp = { sizeof(vresp), argmax, 3u, 0xFFFFu, 0u, 1u, nullptr };
    CHECK(oecp_validate_verify_resp(&vresp, 3u) == OECP_OK);
    vresp.rows_evaluated = 4u;
    CHECK(oecp_validate_verify_resp(&vresp, 3u) == OECP_ERR_INTERNAL);

    oecp_managed_req_t mreq = { sizeof(mreq), 5u, 4u, 0u };
    CHECK(oecp_validate_managed_req(&mreq) == OECP_OK);
    uint32_t emitted[5] = {};
    oecp_managed_resp_t mresp = {};
    mresp.size = sizeof(mresp);
    mresp.emitted_tokens = emitted;
    mresp.n_emitted = 2u;
    mresp.offered = 4u;
    mresp.accepted = 1u;
    mresp.verify_rows = 2u;
    mresp.eog_ordinal = 0xFFFFu;
    CHECK(oecp_validate_managed_resp(&mresp, 4u) == OECP_OK);

    oecp_uds_frame_header_t hdr = {
        OECP_WIRE_MAGIC, OECP_ABI_VERSION, OECP_UDS_OP_PING, 12345ULL, 0u, 16u
    };
    uint8_t raw[OECP_UDS_HEADER_SIZE];
    CHECK(oecp_uds_header_encode(&hdr, raw) == OECP_OK);
    oecp_uds_frame_header_t dec = {};
    CHECK(oecp_uds_header_decode(raw, OECP_UDS_MAX_PAYLOAD, &dec) == OECP_OK);
    CHECK(dec.magic == OECP_WIRE_MAGIC && dec.req_id == 12345ULL && dec.payload_len == 16u);

    // Reject payload above OECP_UDS_MAX_PAYLOAD on both encode and decode.
    hdr.payload_len = OECP_UDS_MAX_PAYLOAD + 1u;
    CHECK(oecp_uds_header_encode(&hdr, raw) == OECP_ERR_CAPACITY);
    hdr.payload_len = 16u;
    CHECK(oecp_uds_header_encode(&hdr, raw) == OECP_OK);
    put_u32_le(raw + 20, OECP_UDS_MAX_PAYLOAD + 1u);
    CHECK(oecp_uds_header_decode(raw, OECP_UDS_MAX_PAYLOAD, &dec) == OECP_ERR_CAPACITY);

    // Reject bad magic.
    raw[0] ^= 0xFFu;
    CHECK(oecp_uds_header_decode(raw, OECP_UDS_MAX_PAYLOAD, &dec) == OECP_ERR_INTEGRITY);
}

static void test_mock_engine_and_uds() {
    mock_state st;
    oecp_capability_desc_t caps = {};
    caps.size = sizeof(caps);
    caps.abi_version = OECP_ABI_VERSION;
    caps.supported_levels_mask = OECP_LEVEL_0_BIT | OECP_LEVEL_1_BIT;
    caps.greedy_batched_exact_max_width = 8u;
    caps.rollback_strategy = OECP_ROLLBACK_NATIVE_TRUNCATE;
    caps.rollback_max_depth = -1;
    caps.vocab_size = 32000u;
    caps.vocab_fingerprint = 0x78bde8e043c80c51ULL;
    caps.reference_mode = true;
    caps.rollback_exact = true;

    oecp_engine_ops_t ops = {};
    ops.size = sizeof(ops);
    ops.get_capabilities_json = mock_caps_json;
    ops.session_open = mock_open;
    ops.session_reset = mock_reset;
    ops.session_close = mock_close;
    ops.prefill = mock_prefill;
    ops.verify_batch = mock_verify;
    ops.commit_rewind = mock_rewind;
    ops.managed_round = mock_managed;

    oecp_engine_t * eng = nullptr;
    CHECK(oecp_engine_create(&caps, &ops, &st, &eng) == OECP_OK);
    CHECK(eng != nullptr);

    oecp_session_t * bad_sess = nullptr;
    oecp_str_t mid = { "mock", 4 };
    CHECK(oecp_session_open(eng, mid, 128u, 0xdeadbeefULL, 0u, &bad_sess) == OECP_ERR_VOCAB_MISMATCH);
    CHECK(bad_sess == nullptr);

    oecp_session_t * sess = nullptr;
    CHECK(oecp_session_open(eng, mid, 128u, 0x78bde8e043c80c51ULL, 0u, &sess) == OECP_OK);
    const uint32_t ptoks[] = { 10u, 20u };
    uint32_t next_tok = 0;
    oecp_step_metrics_t metrics = {};
    CHECK(oecp_prefill(sess, ptoks, 2u, 0u, 0u, &next_tok, &metrics) == OECP_OK);
    CHECK(next_tok == 21u && metrics.valid_flags == OECP_METRICS_VALID_MARGIN);
    CHECK(oecp_commit_rewind(sess, 99u) == OECP_ERR_ROLLBACK_RANGE);
    CHECK(oecp_commit_rewind(sess, 1u) == OECP_OK);
    CHECK(oecp_session_reset(sess) == OECP_OK);
    oecp_session_close(sess);
    CHECK(st.open_calls == 1 && st.reset_calls == 1 && st.close_calls == 1);

#ifndef _WIN32
    int sv[2] = { -1, -1 };
    CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    std::thread server_thr([&]() {
        CHECK(llama_oecp_uds_handle_client_fd(eng, sv[1]) == OECP_OK);
        ::close(sv[1]);
    });

    oecp_uds_frame_header_t rh = {};
    std::vector<uint8_t> rb;
    uds_rpc(sv[0], OECP_UDS_OP_PING, 1ULL, 0u, {}, &rh, rb);
    CHECK(rh.status_or_flags == OECP_OK && rb.empty());

    uds_rpc(sv[0], OECP_UDS_OP_GET_CAPABILITIES, 2ULL, 0u, {}, &rh, rb);
    CHECK(rh.status_or_flags == OECP_OK);
    std::string caps_str(rb.begin(), rb.end());
    CHECK(caps_str.find("\"oecp_version\":\"1.0\"") != std::string::npos);

    std::vector<uint8_t> open_body(16);
    put_u32_le(open_body.data(), 128u);
    put_u32_le(open_body.data() + 4, 0u);
    put_u64_le(open_body.data() + 8, 0x78bde8e043c80c51ULL);
    uds_rpc(sv[0], OECP_UDS_OP_SESSION_OPEN, 3ULL, 0u, open_body, &rh, rb);
    CHECK(rh.status_or_flags == OECP_OK);

    std::vector<uint8_t> pre_body(16);
    put_u32_le(pre_body.data(), 0u);
    put_u32_le(pre_body.data() + 4, 2u);
    put_u32_le(pre_body.data() + 8, 7u);
    put_u32_le(pre_body.data() + 12, 8u);
    uds_rpc(sv[0], OECP_UDS_OP_PREFILL, 4ULL, 0u, pre_body, &rh, rb);
    CHECK(rh.status_or_flags == OECP_OK && rb.size() == 4u && get_u32_le(rb.data()) == 9u);

    std::vector<uint8_t> ver_body(12);
    put_u32_le(ver_body.data(), 2u);
    put_u32_le(ver_body.data() + 4, 3u);
    put_u32_le(ver_body.data() + 8, 4u);
    uds_rpc(sv[0], OECP_UDS_OP_VERIFY_BATCH, 5ULL, 0u, ver_body, &rh, rb);
    CHECK(rh.status_or_flags == OECP_OK && rb.size() == 16u && get_u32_le(rb.data() + 8) == 13u);

    // 16382 tokens hit max UDS reply size (65536 B) and exercise sendmsg iovec[2] + buffer reuse.
    const uint32_t max_tok = (OECP_UDS_MAX_PAYLOAD - 8u) / 4u;
    std::vector<uint8_t> max_body(4u + (size_t)max_tok * 4u, 0u);
    put_u32_le(max_body.data(), max_tok);
    for (uint32_t i = 0; i < max_tok; ++i) {
        put_u32_le(max_body.data() + 4u + (size_t)i * 4u, i);
    }
    uds_rpc(sv[0], OECP_UDS_OP_VERIFY_BATCH, 14ULL, OECP_VERIFY_FLAG_ALLOW_INEXACT, max_body, &rh, rb);
    CHECK(rh.status_or_flags == OECP_OK && rb.size() == 8u + (size_t)max_tok * 4u);
    CHECK(get_u32_le(rb.data()) == max_tok);
    CHECK(get_u32_le(rb.data() + 8u) == 10u);
    CHECK(get_u32_le(rb.data() + 8u + (size_t)(max_tok - 1u) * 4u) == (max_tok - 1u) + 10u);

    // 16383 tokens fit in a 65536-byte request but overflow the 65540-byte reply.
    const uint32_t over_tok = 16383u;
    std::vector<uint8_t> over_body(4u + (size_t)over_tok * 4u, 0u);
    put_u32_le(over_body.data(), over_tok);
    uds_rpc(sv[0], OECP_UDS_OP_VERIFY_BATCH, 15ULL, 0u, over_body, &rh, rb);
    CHECK(rh.status_or_flags == OECP_ERR_CAPACITY && rb.empty());

    std::vector<uint8_t> rew_body(4);
    put_u32_le(rew_body.data(), 1u);
    uds_rpc(sv[0], OECP_UDS_OP_COMMIT_REWIND, 6ULL, 0u, rew_body, &rh, rb);
    CHECK(rh.status_or_flags == OECP_OK);

    std::vector<uint8_t> mgd_body(8);
    put_u32_le(mgd_body.data(), 50u);
    put_u32_le(mgd_body.data() + 4, 3u);
    uds_rpc(sv[0], OECP_UDS_OP_MANAGED_ROUND, 7ULL, 0u, mgd_body, &rh, rb);
    CHECK(rh.status_or_flags == OECP_OK && rb.size() == 24u && get_u32_le(rb.data() + 16) == 51u);

    uds_rpc(sv[0], 0x9999u, 8ULL, 0u, {}, &rh, rb);
    CHECK(rh.status_or_flags == OECP_ERR_UNSUPPORTED);

    uds_rpc(sv[0], OECP_UDS_OP_SESSION_CLOSE, 9ULL, 0u, {}, &rh, rb);
    CHECK(rh.status_or_flags == OECP_OK);

    ::close(sv[0]);
    server_thr.join();
    CHECK(st.open_calls == 2 && st.close_calls == 2);

    // Bad wire magic must return OECP_ERR_INTEGRITY and close cleanly.
    CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    std::thread bad_thr([&]() {
        CHECK(llama_oecp_uds_handle_client_fd(eng, sv[1]) == OECP_OK);
        ::close(sv[1]);
    });
    uint8_t bad_raw[OECP_UDS_HEADER_SIZE] = {};
    bad_raw[0] = 0xAAu;
    CHECK(write_exact_fd(sv[0], bad_raw, sizeof(bad_raw)));
    uint8_t bad_rep[OECP_UDS_HEADER_SIZE] = {};
    CHECK(read_exact_fd(sv[0], bad_rep, sizeof(bad_rep)));
    oecp_uds_frame_header_t bad_dec = {};
    CHECK(oecp_uds_header_decode(bad_rep, OECP_UDS_MAX_PAYLOAD, &bad_dec) == OECP_OK);
    CHECK(bad_dec.status_or_flags == OECP_ERR_INTEGRITY);
    ::close(sv[0]);
    bad_thr.join();
#endif

    oecp_engine_destroy(eng);
}

static void test_layersplice_null_guards() {
    CHECK(LLAMA_LS_SEQ_STAGING_STATUS == 1);
    llama_ls_set_layer_range(nullptr, 0, 1);
    llama_ls_set_parts(nullptr, 3);
    llama_ls_set_pos_repeat(nullptr, true);
    CHECK(llama_ls_arch_split_support(nullptr) == 0);
    CHECK(llama_ls_resid_width(nullptr) == 0);
    CHECK(llama_ls_seq_staging_failed(nullptr) == 0);

    int32_t h = -1, p = -1, d = -1;
    CHECK(llama_ls_kv_shape(nullptr, 0, &h, &p, &d) != 0);
    CHECK(llama_ls_kv_read(nullptr, 0, nullptr, nullptr) != 0);
    CHECK(llama_ls_kv_write(nullptr, 0, nullptr, nullptr, 0) != 0);

    oecp_engine_t * eng = nullptr;
    CHECK(llama_oecp_engine_create(nullptr, nullptr, 8u, &eng) == OECP_ERR_INVALID_ARG);
    CHECK(eng == nullptr);
}

// Let the HTTP regression compare the native document for exactly the same GGUF.
static int print_capabilities(const char * path) {
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(path, mp);
    CHECK(model);
    auto cp = llama_context_default_params();
    cp.n_ctx = 128;
    llama_context * ctx = llama_init_from_model(model, cp);
    CHECK(ctx);
    oecp_engine_t * engine = nullptr;
    CHECK(llama_oecp_engine_create(model, ctx, 1, &engine) == OECP_OK);
    size_t len = 0;
    char dummy = 0;
    CHECK(oecp_get_capabilities_json(engine, &dummy, 1, &len) == OECP_ERR_CAPACITY);
    std::vector<char> buf(len + 1);
    CHECK(oecp_get_capabilities_json(engine, buf.data(), buf.size(), &len) == OECP_OK);
    std::puts(buf.data());
    oecp_engine_destroy(engine);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

int main(int argc, char ** argv) {
    if (argc == 3 && std::strcmp(argv[1], "--capabilities") == 0) {
        return print_capabilities(argv[2]);
    }
    test_abi_and_vectors();
    test_validators_and_uds_codec();
    test_mock_engine_and_uds();
    test_layersplice_null_guards();
    std::printf("test-neuralsplice-oecp: %d checks PASS\n", g_checks);
    return 0;
}
