#include "../ggml/src/ggml-vulkan/ggml-vulkan-autotune-hook.h"
#include "../ggml/src/ggml-vulkan/ggml-vulkan-barrier-plan.h"
#include "../ggml/src/ggml-vulkan/ggml-vulkan-dmabuf-import.h"
#include "../ggml/src/ggml-vulkan/ggml-vulkan-fp8-guard.h"
#include "../ggml/src/ggml-vulkan/ggml-vulkan-tensor-core-select.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

struct test_state {
    int checks   = 0;
    int failures = 0;
};

void check_impl(test_state & st, bool cond, const char * expr, int line) {
    ++st.checks;
    if (!cond) {
        ++st.failures;
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
    }
}

#define CHECK(cond) check_impl(st, (cond), #cond, __LINE__)

// Exercises the shared production ggml_vk_autotune::select_dispatch_override helper.
uint32_t apply_autotune_hint_sim(
        const ggml_vk_autotune::ggml_vk_autotune_db & db,
        bool is_honeykrisp,
        uint32_t vendor_id,
        uint32_t device_id,
        uint32_t raw_driver_ver,
        const char * op,
        const char * quant,
        int64_t m,
        int64_t n,
        int64_t k,
        const std::vector<ggml_vk_autotune::tile_candidate> & configs,
        uint32_t default_idx,
        ggml_vk_autotune::dispatch_counters * counters = nullptr) {
    const auto res = ggml_vk_autotune::select_dispatch_override(
        db,
        ggml_vk_autotune::vk_vendor_slug(vendor_id, is_honeykrisp),
        ggml_vk_autotune::format_vk_device_id_hex(device_id),
        ggml_vk_autotune::format_vk_driver_version(vendor_id, raw_driver_ver, false),
        op,
        nullptr,
        quant,
        "none",
        m, n, k,
        is_honeykrisp,
        configs.data(),
        static_cast<uint32_t>(configs.size()),
        default_idx,
        8u,
        counters,
        true);
    return res.tile_idx;
}

std::string make_canonical_db_json(
        const char * vendor,
        const char * device_id,
        const char * driver_version,
        const char * op,
        const char * quant,
        const char * kv_type,
        int64_t m,
        int64_t n,
        int64_t k,
        const char * config_json,
        double baseline_us = 1000.0,
        double candidate_us = 850.0,
        const char * verdict = "WIN",
        const char * sha = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        const char * recorded_at = "2026-12-20T00:00:00Z",
        const char * schema = "sandrune.autotune_db_ke05.v1") {
    ggml_vk_autotune::query_key q;
    q.gpu_vendor     = vendor;
    q.device_id      = device_id;
    q.driver_version = driver_version;
    q.op             = op;
    q.quant          = quant;
    q.kv_type        = kv_type;
    q.m              = m;
    q.n              = n;
    q.k              = k;
    const std::string key = ggml_vk_autotune::ggml_vk_autotune_db::format_db_key(q);

    std::string out;
    out += "{\"schema\":\"";
    out += schema;
    out += "\",\"entries\":{\"";
    for (char ch : key) {
        if (ch == '"' || ch == '\\') {
            out.push_back('\\');
        }
        out.push_back(ch);
    }
    out += "\":{\"key\":{\"gpu_vendor\":\"";
    out += vendor;
    out += "\",\"device_id\":\"";
    out += device_id;
    out += "\",\"driver_version\":\"";
    out += driver_version;
    out += "\",\"op\":\"";
    out += op;
    out += "\",\"quant\":\"";
    out += quant;
    out += "\",\"kv_type\":\"";
    out += kv_type;
    out += "\",\"m\":" + std::to_string(m);
    out += ",\"n\":" + std::to_string(n);
    out += ",\"k\":" + std::to_string(k);
    out += "},\"config\":";
    out += config_json;
    out += ",\"verdict\":\"";
    out += verdict;
    out += "\",\"baseline_us\":" + std::to_string(baseline_us);
    out += ",\"candidate_us\":" + std::to_string(candidate_us);
    out += ",\"baseline_t_s\":null,\"candidate_t_s\":null,\"speedup_pct\":15.0";
    out += ",\"receipt_sha256\":\"";
    out += sha;
    out += "\",\"commit\":\"57752046759479ccff3b1d7269db5cb4819b02bc\",\"recorded_at\":\"";
    out += recorded_at;
    out += "\"}}}";
    return out;
}

#if !defined(_WIN32)
bool write_raw_file(const std::string & path, const char * data, size_t len) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) {
        return false;
    }
    size_t off = 0u;
    while (off < len) {
        const ssize_t n = ::write(fd, data + off, len - off);
        if (n <= 0) {
            ::close(fd);
            return false;
        }
        off += static_cast<size_t>(n);
    }
    return ::close(fd) == 0;
}
#endif

void test_helpers_and_identity(test_state & st) {
    CHECK(std::strcmp(ggml_vk_autotune::vk_vendor_slug(0x10deu, false), "nvidia") == 0);
    CHECK(std::strcmp(ggml_vk_autotune::vk_vendor_slug(0x1002u, false), "amd") == 0);
    CHECK(std::strcmp(ggml_vk_autotune::vk_vendor_slug(0x8086u, false), "intel") == 0);
    CHECK(std::strcmp(ggml_vk_autotune::vk_vendor_slug(0x106bu, false), "apple") == 0);
    // Honeykrisp Linux reports non-Apple vendorID; is_honeykrisp must map to "apple".
    CHECK(std::strcmp(ggml_vk_autotune::vk_vendor_slug(0x106bu, true), "apple") == 0);
    CHECK(std::strcmp(ggml_vk_autotune::vk_vendor_slug(0x0000u, true), "apple") == 0);
    CHECK(std::strcmp(ggml_vk_autotune::vk_vendor_slug(0xffffu, false), "unknown") == 0);

    CHECK(ggml_vk_autotune::format_vk_device_id_hex(0x1f11u) == "0x1f11");
    CHECK(ggml_vk_autotune::format_vk_device_id_hex(0x000au) == "0x000a");
    CHECK(ggml_vk_autotune::format_vk_device_id_hex(0x12345678u) == "0x12345678");

    const uint32_t nv_raw = (550u << 22) | (120u << 14);
    CHECK(ggml_vk_autotune::format_vk_driver_version(0x10deu, nv_raw, false) == "550.120");
    const uint32_t nv_raw_sec = (570u << 22) | (86u << 14) | (16u << 6);
    CHECK(ggml_vk_autotune::format_vk_driver_version(0x10deu, nv_raw_sec, false) == "570.86.16");
    const uint32_t vk_std = (25u << 22) | (2u << 12) | 1u;
    CHECK(ggml_vk_autotune::format_vk_driver_version(0x1002u, vk_std, false) == "25.2.1");
    const uint32_t amd_prop = (2u << 22) | 416u;
    CHECK(ggml_vk_autotune::format_vk_driver_version(0x1002u, amd_prop, true) == "2.2.416");
}

void test_autotune_valid_and_isolation(test_state & st) {
    const std::string json = make_canonical_db_json(
        "nvidia", "0x1f11", "550.120", "mul_mm_cm1", "q4_K", "none",
        4096, 512, 14336,
        "{\"tile_bm\":128,\"tile_bn\":128,\"tile_bk\":64,\"n_warps\":8,\"split_k\":1,"
        "\"pipeline_name\":\"matmul_q4_K_f16_l\",\"env_overrides\":{\"GGML_VK_Q1_0_MM_MIN_N\":\"2048\"},"
        "\"notes\":[1,2,\"ok\",true,null]}");

    ggml_vk_autotune::ggml_vk_autotune_db db;
    std::string err;
    CHECK(db.load_from_json(json, err));
    CHECK(err.empty());
    CHECK(db.is_loaded());
    CHECK(db.size() == 1u);

    const auto * hit = db.lookup_exact("nvidia", "0x1f11", "550.120", "mul_mm_cm1", "q4_K", "none", 4096, 512, 14336);
    CHECK(hit != nullptr);
    if (hit != nullptr) {
        CHECK(hit->config.has_tile_bm && hit->config.tile_bm == 128u);
        CHECK(hit->config.has_tile_bn && hit->config.tile_bn == 128u);
        CHECK(hit->config.has_tile_bk && hit->config.tile_bk == 64u);
        CHECK(hit->config.has_n_warps && hit->config.n_warps == 8u);
        CHECK(hit->config.has_split_k && hit->config.split_k == 1u);
        CHECK(hit->config.pipeline_name == "matmul_q4_K_f16_l");
        CHECK(hit->config.env_overrides.size() == 1u);
        CHECK(hit->config.env_overrides[0].first == "GGML_VK_Q1_0_MM_MIN_N");
        CHECK(hit->config.env_overrides[0].second == "2048");
        CHECK(ggml_vk_autotune::entry_matches_tile_dims(hit->config, 128u, 128u));
        CHECK(!ggml_vk_autotune::entry_matches_tile_dims(hit->config, 64u, 64u));
    }

    // Strict 9-field identity isolation: every single mismatch must return nullptr.
    CHECK(db.lookup_exact("amd",    "0x1f11", "550.120", "mul_mm_cm1", "q4_K", "none", 4096, 512, 14336) == nullptr);
    CHECK(db.lookup_exact("nvidia", "0x1f12", "550.120", "mul_mm_cm1", "q4_K", "none", 4096, 512, 14336) == nullptr);
    CHECK(db.lookup_exact("nvidia", "0x1f11", "550.121", "mul_mm_cm1", "q4_K", "none", 4096, 512, 14336) == nullptr);
    CHECK(db.lookup_exact("nvidia", "0x1f11", "550.120", "mul_mm_cm2", "q4_K", "none", 4096, 512, 14336) == nullptr);
    CHECK(db.lookup_exact("nvidia", "0x1f11", "550.120", "mul_mm_cm1", "q8_0", "none", 4096, 512, 14336) == nullptr);
    CHECK(db.lookup_exact("nvidia", "0x1f11", "550.120", "mul_mm_cm1", "q4_K", "q8_0", 4096, 512, 14336) == nullptr);
    CHECK(db.lookup_exact("nvidia", "0x1f11", "550.120", "mul_mm_cm1", "q4_K", "none", 4095, 512, 14336) == nullptr);
    CHECK(db.lookup_exact("nvidia", "0x1f11", "550.120", "mul_mm_cm1", "q4_K", "none", 4096, 511, 14336) == nullptr);
    CHECK(db.lookup_exact("nvidia", "0x1f11", "550.120", "mul_mm_cm1", "q4_K", "none", 4096, 512, 14335) == nullptr);

    // Tile selection honors verified hit via shared production helper.
    const std::vector<ggml_vk_autotune::tile_candidate> tiles = {
        { 32u, 32u, 16u, 0u, true },
        { 64u, 64u, 32u, 0u, true },
        { 128u, 128u, 64u, 0u, true },
    };
    const uint32_t nv_raw = (550u << 22) | (120u << 14);
    ggml_vk_autotune::dispatch_counters counters;
    CHECK(apply_autotune_hint_sim(db, false, 0x10deu, 0x1f11u, nv_raw, "mul_mm_cm1", "q4_K", 4096, 512, 14336, tiles, 1u, &counters) == 2u);
    CHECK(counters.autotune_hits.load() == 1u);
    CHECK(counters.autotune_applied.load() == 1u);
    CHECK(apply_autotune_hint_sim(db, false, 0x10deu, 0x1f11u, nv_raw, "mul_mm_cm1", "q4_K", 2048, 512, 14336, tiles, 1u, &counters) == 1u);
    CHECK(counters.autotune_hits.load() == 1u);
    CHECK(counters.autotune_applied.load() == 1u);

    // Honeykrisp AGX BF16 128x128 ban overrides even a valid DB entry.
    const std::string hk_bf16_json = make_canonical_db_json(
        "apple", "0x0001", "27.0.0", "mul_mm_cm1", "bf16", "none",
        4096, 512, 4096, "{\"tile_bm\":128,\"tile_bn\":128,\"tile_bk\":64}");
    ggml_vk_autotune::ggml_vk_autotune_db hk_db;
    CHECK(hk_db.load_from_json(hk_bf16_json, err));
    const uint32_t hk_raw = (27u << 22);
    CHECK(apply_autotune_hint_sim(hk_db, true, 0x0000u, 0x0001u, hk_raw, "mul_mm_cm1", "bf16", 4096, 512, 4096, tiles, 1u) == 1u);
}

void test_live_dispatch_overrides(test_state & st) {
    const std::vector<ggml_vk_autotune::tile_candidate> tiles = {
        { 32u,  32u,  16u, 0u,  true }, // 0: s
        { 64u,  64u,  32u, 0u,  true }, // 1: m
        { 128u, 128u, 64u, 0u,  true }, // 2: l
        { 64u,  16u,  16u, 16u, true }, // 3: narrow
        { 128u, 64u,  32u, 0u,  false }, // 4: missing/null pipeline
    };

    // Default OFF (unloaded DB) returns baseline index and split_k untouched.
    ggml_vk_autotune::ggml_vk_autotune_db empty_db;
    ggml_vk_autotune::dispatch_counters c0;
    const auto off_res = ggml_vk_autotune::select_dispatch_override(
        empty_db, "apple", "0x0001", "27.0.0", "mul_mm_cm1", "MUL_MAT",
        "q4_K", "none", 4096, 512, 4096, true,
        tiles.data(), static_cast<uint32_t>(tiles.size()), 1u, 8u, &c0, true);
    CHECK(!off_res.hit && !off_res.tile_overridden && off_res.tile_idx == 1u);
    CHECK(c0.autotune_hits.load() == 0u && c0.autotune_applied.load() == 0u);
    bool sk_applied = false;
    CHECK(ggml_vk_autotune::select_split_k_override(
        empty_db, "apple", "0x0001", "27.0.0", "mul_mm_cm1", "MUL_MAT",
        "q4_K", "none", 4096, 512, 4096, 1u, 8u, &c0, &sk_applied) == 1u);
    CHECK(!sk_applied);

    // Valid KE-05 WIN DB with MUL_MAT fallback op overrides tile (m -> l) and split_k (1 -> 4).
    std::string err;
    const std::string tile_sk_json = make_canonical_db_json(
        "apple", "0x0001", "27.0.0", "MUL_MAT", "q4_K", "none",
        4096, 512, 4096, "{\"tile_bm\":128,\"tile_bn\":128,\"split_k\":4}");
    ggml_vk_autotune::ggml_vk_autotune_db db;
    CHECK(db.load_from_json(tile_sk_json, err));
    ggml_vk_autotune::dispatch_counters c1;
    const auto hit_res = ggml_vk_autotune::select_dispatch_override(
        db, "apple", "0x0001", "27.0.0", "mul_mm_cm1", "MUL_MAT",
        "q4_K", "none", 4096, 512, 4096, true,
        tiles.data(), static_cast<uint32_t>(tiles.size()), 1u, 8u, &c1, true);
    CHECK(hit_res.hit && hit_res.tile_matched && hit_res.tile_overridden && hit_res.tile_idx == 2u);
    CHECK(hit_res.has_split_k && hit_res.split_k_valid && hit_res.split_k == 4u);
    CHECK(std::strcmp(hit_res.matched_op, "MUL_MAT") == 0);
    CHECK(c1.autotune_hits.load() == 1u && c1.autotune_applied.load() == 1u);

    // Applying split_k advances autotune_applied without double-counting autotune_hits.
    const uint32_t sk = ggml_vk_autotune::select_split_k_override(
        db, "apple", "0x0001", "27.0.0", "mul_mm_cm1", "MUL_MAT",
        "q4_K", "none", 4096, 512, 4096, 1u, 8u, &c1, &sk_applied);
    CHECK(sk == 4u && sk_applied);
    CHECK(c1.autotune_hits.load() == 1u && c1.autotune_applied.load() == 2u);

    // Missing/null pipeline fails closed to baseline index.
    const std::string null_pipe_json = make_canonical_db_json(
        "apple", "0x0001", "27.0.0", "MUL_MAT_ID", "q4_K", "none",
        4096, 64, 4096, "{\"tile_bm\":128,\"tile_bn\":64}");
    ggml_vk_autotune::ggml_vk_autotune_db db_null;
    CHECK(db_null.load_from_json(null_pipe_json, err));
    const auto null_res = ggml_vk_autotune::select_dispatch_override(
        db_null, "apple", "0x0001", "27.0.0", "mul_mat_id", "MUL_MAT_ID",
        "q4_K", "none", 4096, 64, 4096, true,
        tiles.data(), static_cast<uint32_t>(tiles.size()), 1u, 8u);
    CHECK(null_res.hit && !null_res.tile_matched && !null_res.tile_overridden && null_res.tile_idx == 1u);

    // Narrow tile rejected when n > narrow_n_max.
    const std::string narrow_bad_json = make_canonical_db_json(
        "apple", "0x0001", "27.0.0", "MUL_MAT", "q4_K", "none",
        4096, 64, 4096, "{\"tile_bm\":64,\"tile_bn\":16}");
    ggml_vk_autotune::ggml_vk_autotune_db db_narrow;
    CHECK(db_narrow.load_from_json(narrow_bad_json, err));
    const auto narrow_bad = ggml_vk_autotune::select_dispatch_override(
        db_narrow, "apple", "0x0001", "27.0.0", "mul_mm_cm1", "MUL_MAT",
        "q4_K", "none", 4096, 64, 4096, true,
        tiles.data(), static_cast<uint32_t>(tiles.size()), 1u, 8u);
    CHECK(narrow_bad.hit && !narrow_bad.tile_matched && narrow_bad.tile_idx == 1u);

    // Split-K boundary checks: invalid max, empty last 256-aligned split rejected.
    CHECK(!ggml_vk_autotune::is_valid_split_k_override(0u, 4096, 8u));
    CHECK(!ggml_vk_autotune::is_valid_split_k_override(9u, 4096, 8u));
    CHECK(!ggml_vk_autotune::is_valid_split_k_override(2u, 256, 8u));
    CHECK(ggml_vk_autotune::is_valid_split_k_override(2u, 512, 8u));
    CHECK(ggml_vk_autotune::is_valid_split_k_override(1u, 128, 8u));

    // Split-K-only entry counts its own autotune_hits once and rejects invalid split_k.
    const std::string bad_sk_json = make_canonical_db_json(
        "nvidia", "0x1f11", "550.120", "MUL_MAT", "q4_K", "none",
        4096, 32, 256, "{\"split_k\":2}");
    ggml_vk_autotune::ggml_vk_autotune_db db_bad_sk;
    CHECK(db_bad_sk.load_from_json(bad_sk_json, err));
    ggml_vk_autotune::dispatch_counters c_sk;
    CHECK(ggml_vk_autotune::select_split_k_override(
        db_bad_sk, "nvidia", "0x1f11", "550.120", "mul_mm_cm1", "MUL_MAT",
        "q4_K", "none", 4096, 32, 256, 1u, 8u, &c_sk, &sk_applied) == 1u);
    CHECK(!sk_applied && c_sk.autotune_hits.load() == 1u && c_sk.autotune_applied.load() == 0u);

    // TP-08 live pipeline tier selection across AGX, NVIDIA, AMD, and Intel.
    const std::vector<ggml_vk_tc::tc_tile_candidate> tc_tiles = {
        { 32u,  32u,  16u, 0u, true }, // 0: s
        { 64u,  64u,  32u, 0u, true }, // 1: m
        { 128u, 128u, 64u, 0u, true }, // 2: l
    };
    const std::vector<ggml_vk_tc::tc_tile_candidate> tc_moe_tiles = {
        { 128u, 16u,  32u, 0u, true }, // 0: moe_s
        { 128u, 32u,  32u, 0u, true }, // 1: moe_m
        { 128u, 64u,  32u, 0u, true }, // 2: moe_l
    };

    // AGX 0x6f dense selects 128x128 (idx 2); MoE selects 128x64 (idx 2); BF16 rejects idx 2 and falls back to idx 1 (64x64).
    ggml_vk_tc::tc_device_caps agx {};
    agx.vendor                  = ggml_vk_tc::tc_vendor::APPLE_AGX;
    agx.arch                    = ggml_vk_tc::tc_arch_gen::AGX_G13_G14;
    agx.has_khr_coopmat         = true;
    agx.has_bf16_coopmat        = true;
    agx.subgroup_size           = 32u;
    agx.max_shmem_bytes         = 32768u;
    agx.hk_enable_coopmat_optin = true;

    const ggml_vk_tc::tc_matmul_shape sh_dense { 4096, 512, 4096, ggml_vk_tc::tc_op_dtype::Q4_K, ggml_vk_tc::tc_op_dtype::F16, false, false };
    const auto tc_agx = ggml_vk_tc::select_pipeline_tier_from_plan(agx, sh_dense, tc_tiles.data(), 3u, 1u);
    CHECK(tc_agx.status == ggml_vk_tc::tc_status::OK && tc_agx.overridden && tc_agx.idx == 2u && !tc_agx.enforce_fallback);

    const ggml_vk_tc::tc_matmul_shape sh_moe { 4096, 64, 4096, ggml_vk_tc::tc_op_dtype::Q4_K, ggml_vk_tc::tc_op_dtype::F16, false, true };
    const auto tc_agx_moe = ggml_vk_tc::select_pipeline_tier_from_plan(agx, sh_moe, tc_moe_tiles.data(), 3u, 0u);
    CHECK(tc_agx_moe.status == ggml_vk_tc::tc_status::OK && tc_agx_moe.overridden && tc_agx_moe.idx == 2u);

    const ggml_vk_tc::tc_matmul_shape sh_bf16 { 4096, 512, 4096, ggml_vk_tc::tc_op_dtype::BF16, ggml_vk_tc::tc_op_dtype::BF16, true, false };
    const auto tc_agx_bf16 = ggml_vk_tc::select_pipeline_tier_from_plan(agx, sh_bf16, tc_tiles.data(), 3u, 2u);
    CHECK(tc_agx_bf16.status == ggml_vk_tc::tc_status::FALSIFIED_GUARD_REJECTED);
    CHECK(tc_agx_bf16.enforce_fallback && tc_agx_bf16.overridden && tc_agx_bf16.idx == 1u);

    // NVIDIA Ada selects 128x128 (idx 2).
    ggml_vk_tc::tc_device_caps nv {};
    nv.vendor          = ggml_vk_tc::tc_vendor::NVIDIA;
    nv.arch            = ggml_vk_tc::tc_arch_gen::NV_ADA;
    nv.has_khr_coopmat = true;
    nv.has_nv_coopmat2 = true;
    nv.subgroup_size   = 32u;
    nv.max_shmem_bytes = 49152u;
    const auto tc_nv = ggml_vk_tc::select_pipeline_tier_from_plan(nv, sh_dense, tc_tiles.data(), 3u, 0u);
    CHECK(tc_nv.status == ggml_vk_tc::tc_status::OK && tc_nv.overridden && tc_nv.idx == 2u);

    // AMD RDNA2 enforces scalar fallback (keeps idx untouched, enforce_fallback=true); RDNA3 selects 128x128.
    ggml_vk_tc::tc_device_caps amd2 {};
    amd2.vendor          = ggml_vk_tc::tc_vendor::AMD;
    amd2.arch            = ggml_vk_tc::tc_arch_gen::AMD_RDNA2;
    amd2.subgroup_size   = 32u;
    amd2.max_shmem_bytes = 32768u;
    const auto tc_amd2 = ggml_vk_tc::select_pipeline_tier_from_plan(amd2, sh_dense, tc_tiles.data(), 3u, 1u);
    CHECK(tc_amd2.status == ggml_vk_tc::tc_status::OK && tc_amd2.enforce_fallback && !tc_amd2.overridden && tc_amd2.idx == 1u);

    ggml_vk_tc::tc_device_caps amd3 = amd2;
    amd3.arch            = ggml_vk_tc::tc_arch_gen::AMD_RDNA3;
    amd3.has_khr_coopmat = true;
    amd3.max_shmem_bytes = 65536u;
    const auto tc_amd3 = ggml_vk_tc::select_pipeline_tier_from_plan(amd3, sh_dense, tc_tiles.data(), 3u, 0u);
    CHECK(tc_amd3.status == ggml_vk_tc::tc_status::OK && tc_amd3.overridden && tc_amd3.idx == 2u);

    // Intel Xe-HPG sg16 selects 64x64 (idx 1); missing pipeline fails closed to default.
    ggml_vk_tc::tc_device_caps intel {};
    intel.vendor          = ggml_vk_tc::tc_vendor::INTEL;
    intel.arch            = ggml_vk_tc::tc_arch_gen::INTEL_XE_HPG;
    intel.has_khr_coopmat = true;
    intel.subgroup_size   = 16u;
    intel.max_shmem_bytes = 32768u;
    const auto tc_intel = ggml_vk_tc::select_pipeline_tier_from_plan(intel, sh_dense, tc_tiles.data(), 3u, 0u);
    CHECK(tc_intel.status == ggml_vk_tc::tc_status::OK && tc_intel.overridden && tc_intel.idx == 1u);

    const std::vector<ggml_vk_tc::tc_tile_candidate> tc_missing = {
        { 32u,  32u,  16u, 0u, true },
        { 64u,  64u,  32u, 0u, false },
    };
    const auto tc_intel_miss = ggml_vk_tc::select_pipeline_tier_from_plan(intel, sh_dense, tc_missing.data(), 2u, 0u);
    CHECK(!tc_intel_miss.overridden && tc_intel_miss.idx == 0u);
}

void test_autotune_fail_closed_json(test_state & st) {
    ggml_vk_autotune::ggml_vk_autotune_db db;
    std::string err;

    auto expect_reject = [&](const std::string & payload) {
        CHECK(!db.load_from_json(payload, err));
        CHECK(!db.is_loaded());
        CHECK(db.size() == 0u);
        CHECK(!err.empty());
    };

    expect_reject("");
    expect_reject("{}");
    expect_reject("[]");
    expect_reject("{\"schema\":\"sandrune.autotune_db_ke05.v2\",\"entries\":{}}");
    expect_reject("{\"schema\":\"sandrune.autotune_db_ke05.v1\"}");
    expect_reject("{\"schema\":\"sandrune.autotune_db_ke05.v1\",\"entries\":{}} trailing");
    expect_reject("{\"schema\":\"sandrune.autotune_db_ke05.v1\",\"schema\":\"sandrune.autotune_db_ke05.v1\",\"entries\":{}}");

    // Non-WIN verdict and candidate >= baseline
    expect_reject(make_canonical_db_json("nvidia", "0x1f11", "550.120", "mul_mm", "q4_K", "none", 64, 64, 64, "{\"tile_bm\":64}", 1000.0, 900.0, "LOSS"));
    expect_reject(make_canonical_db_json("nvidia", "0x1f11", "550.120", "mul_mm", "q4_K", "none", 64, 64, 64, "{\"tile_bm\":64}", 1000.0, 900.0, "PASS_WIN"));
    expect_reject(make_canonical_db_json("nvidia", "0x1f11", "550.120", "mul_mm", "q4_K", "none", 64, 64, 64, "{\"tile_bm\":64}", 1000.0, 1000.0, "WIN"));
    expect_reject(make_canonical_db_json("nvidia", "0x1f11", "550.120", "mul_mm", "q4_K", "none", 64, 64, 64, "{\"tile_bm\":64}", 1000.0, 1100.0, "WIN"));

    // Bad sha256 and timestamp
    expect_reject(make_canonical_db_json("nvidia", "0x1f11", "550.120", "mul_mm", "q4_K", "none", 64, 64, 64, "{\"tile_bm\":64}", 1000.0, 900.0, "WIN", "AAAA"));
    expect_reject(make_canonical_db_json("nvidia", "0x1f11", "550.120", "mul_mm", "q4_K", "none", 64, 64, 64, "{\"tile_bm\":64}", 1000.0, 900.0, "WIN",
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"));
    expect_reject(make_canonical_db_json("nvidia", "0x1f11", "550.120", "mul_mm", "q4_K", "none", 64, 64, 64, "{\"tile_bm\":64}", 1000.0, 900.0, "WIN",
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "2026-02-30T00:00:00Z"));

    // Invalid config hints, env key with '=', duplicate keys, NaN
    expect_reject(make_canonical_db_json("nvidia", "0x1f11", "550.120", "mul_mm", "q4_K", "none", 64, 64, 64, "{}"));
    expect_reject(make_canonical_db_json("nvidia", "0x1f11", "550.120", "mul_mm", "q4_K", "none", 64, 64, 64, "{\"tile_bm\":0}"));
    expect_reject(make_canonical_db_json("nvidia", "0x1f11", "550.120", "mul_mm", "q4_K", "none", 64, 64, 64, "{\"split_k\":-1}"));
    expect_reject(make_canonical_db_json("nvidia", "0x1f11", "550.120", "mul_mm", "q4_K", "none", 64, 64, 64, "{\"tile_bm\":64,\"tile_bm\":128}"));
    expect_reject(make_canonical_db_json("nvidia", "0x1f11", "550.120", "mul_mm", "q4_K", "none", 64, 64, 64, "{\"env_overrides\":{\"A=B\":\"1\"}}"));
    expect_reject(make_canonical_db_json("nvidia", "0x1f11", "550.120", "mul_mm", "q4_K", "none", 64, 64, 64, "{\"extra\":NaN}"));
    expect_reject(make_canonical_db_json("nvidia", "0x1f11", "550.120", "mul_mm", "q4_K", "none", 64, 64, 64, "{\"extra\":Infinity}"));

    // Mismatched map key (extra space in key string)
    std::string bad_map_key = make_canonical_db_json("nvidia", "0x1f11", "550.120", "mul_mm", "q4_K", "none", 64, 64, 64, "{\"tile_bm\":64}");
    const size_t kpos = bad_map_key.find("64,64,64]");
    CHECK(kpos != std::string::npos);
    if (kpos != std::string::npos) {
        bad_map_key.replace(kpos, 9u, "64, 64, 64]");
        expect_reject(bad_map_key);
    }

    // Float syntax for integer dimension m
    std::string float_m = make_canonical_db_json("nvidia", "0x1f11", "550.120", "mul_mm", "q4_K", "none", 64, 64, 64, "{\"tile_bm\":64}");
    const size_t mpos = float_m.find("\"m\":64");
    CHECK(mpos != std::string::npos);
    if (mpos != std::string::npos) {
        float_m.replace(mpos, 6u, "\"m\":64.0");
        expect_reject(float_m);
    }

    // Excess nesting depth inside config
    std::string deep = "{\"a\":";
    for (int i = 0; i < 24; ++i) deep += "[";
    deep += "1";
    for (int i = 0; i < 24; ++i) deep += "]";
    deep += "}";
    expect_reject(make_canonical_db_json("nvidia", "0x1f11", "550.120", "mul_mm", "q4_K", "none", 64, 64, 64, deep.c_str()));
}

#if !defined(_WIN32)
void test_autotune_fail_closed_files(test_state & st) {
    char tmpl[] = "/tmp/sandrune_t13_XXXXXX";
    char * dir = ::mkdtemp(tmpl);
    CHECK(dir != nullptr);
    if (dir == nullptr) {
        return;
    }
    const std::string base(dir);
    const std::string valid_path = base + "/valid.json";
    const std::string link_path  = base + "/link.json";
    const std::string empty_path = base + "/empty.json";
    const std::string bad_path   = base + "/bad.json";
    const std::string big_path   = base + "/big.json";
    const std::string fifo_path  = base + "/pipe.json";

    const std::string valid_json = make_canonical_db_json(
        "nvidia", "0x1f11", "550.120", "mul_mm_cm1", "q4_K", "none",
        4096, 512, 14336, "{\"tile_bm\":128,\"tile_bn\":128}");
    CHECK(write_raw_file(valid_path, valid_json.data(), valid_json.size()));
    CHECK(::symlink(valid_path.c_str(), link_path.c_str()) == 0);
    CHECK(write_raw_file(empty_path, "", 0u));
    CHECK(write_raw_file(bad_path, "{corrupt", 8u));
    CHECK(::mkfifo(fifo_path.c_str(), 0600) == 0);

    // Create oversized (> 16 MiB) sparse regular file.
    const int big_fd = ::open(big_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    CHECK(big_fd >= 0);
    if (big_fd >= 0) {
        const off_t target = static_cast<off_t>(ggml_vk_autotune::kMaxDbFileBytes + 1u);
        CHECK(::lseek(big_fd, target - 1, SEEK_SET) == target - 1);
        CHECK(::write(big_fd, " ", 1) == 1);
        ::close(big_fd);
    }

    ggml_vk_autotune::ggml_vk_autotune_db db;
    std::string err;

    // Valid file loads cleanly.
    CHECK(db.load_from_file(valid_path, err));
    CHECK(db.size() == 1u);

    // Missing file fails closed (and clears prior loaded state!).
    CHECK(!db.load_from_file(base + "/missing.json", err));
    CHECK(!db.is_loaded() && db.size() == 0u);

    // Symlink fails closed.
    CHECK(!db.load_from_file(link_path, err));
    CHECK(!db.is_loaded());

    // Directory fails closed.
    CHECK(!db.load_from_file(base, err));
    CHECK(!db.is_loaded());

    // Empty file fails closed.
    CHECK(!db.load_from_file(empty_path, err));
    CHECK(!db.is_loaded());

    // Corrupt file fails closed.
    CHECK(!db.load_from_file(bad_path, err));
    CHECK(!db.is_loaded());

    // Oversized file fails closed.
    CHECK(!db.load_from_file(big_path, err));
    CHECK(!db.is_loaded());

    // FIFO fails closed immediately without hanging (requires O_NONBLOCK).
    CHECK(!db.load_from_file(fifo_path, err));
    CHECK(!db.is_loaded());

    // Control char in path fails closed.
    CHECK(!db.load_from_file(std::string("bad\npath.json"), err));
    CHECK(!db.is_loaded());

    ::unlink(fifo_path.c_str());
    ::unlink(link_path.c_str());
    ::unlink(valid_path.c_str());
    ::unlink(empty_path.c_str());
    ::unlink(bad_path.c_str());
    ::unlink(big_path.c_str());
    ::rmdir(base.c_str());
}
#endif

void test_tc_and_fp8_wired_matrix(test_state & st) {
    // AGX 0x6f dense f16acc -> 128x128 BK=64; BF16 -> strictly rejected; FP8 -> always fallback F16.
    ggml_vk_tc::tc_device_caps agx {};
    agx.vendor                  = ggml_vk_tc::tc_vendor::APPLE_AGX;
    agx.arch                    = ggml_vk_tc::tc_arch_gen::AGX_G13_G14;
    agx.has_khr_coopmat         = true;
    agx.has_bf16_coopmat        = true;
    agx.subgroup_size           = 32u;
    agx.max_shmem_bytes         = 32768u;
    agx.hk_enable_coopmat_optin = true;

    const ggml_vk_tc::tc_matmul_shape dense_f16 { 4096, 512, 4096, ggml_vk_tc::tc_op_dtype::Q4_K, ggml_vk_tc::tc_op_dtype::F16, false, false };
    const auto p_agx = ggml_vk_tc::select_tensor_core_path(agx, dense_f16);
    CHECK(p_agx.status == ggml_vk_tc::tc_status::OK);
    CHECK(p_agx.path == ggml_vk_tc::tc_shader_path::AGX_0X6F_F16);
    CHECK(p_agx.bm == 128u && p_agx.bn == 128u && p_agx.bk == 64u);
    CHECK(ggml_vk_tc::verify_tile_plan_invariants(agx, dense_f16, p_agx));

    const ggml_vk_tc::tc_matmul_shape dense_bf16 { 4096, 512, 4096, ggml_vk_tc::tc_op_dtype::BF16, ggml_vk_tc::tc_op_dtype::BF16, true, false };
    const auto p_agx_bf16 = ggml_vk_tc::select_tensor_core_path(agx, dense_bf16);
    CHECK(p_agx_bf16.status == ggml_vk_tc::tc_status::FALSIFIED_GUARD_REJECTED);
    CHECK(p_agx_bf16.path == ggml_vk_tc::tc_shader_path::SCALAR_FALLBACK);
    CHECK(ggml_vk_tc::verify_tile_plan_invariants(agx, dense_bf16, p_agx_bf16));

    // FP8 guard rejects Honeykrisp AGX, Turing, RDNA2, and small decode batches.
    ggml_vk_fp8::config_t fp8_cfg {};
    fp8_cfg.enabled        = true;
    fp8_cfg.requested_mode = ggml_vk_fp8::gemm_mode_t::FP8_E4M3;

    ggml_vk_fp8::device_caps_t fp8_agx {};
    fp8_agx.vendor            = ggml_vk_fp8::vendor_t::APPLE;
    fp8_agx.is_honeykrisp_agx = true;
    fp8_agx.has_fp8_coopmat   = true;
    const auto d_agx = ggml_vk_fp8::ggml_vk_select_fp8_gemm_mode(fp8_agx, { 4096u, 128u, 4096u }, fp8_cfg);
    CHECK(!d_agx.use_quant_gemm);
    CHECK(d_agx.mode == ggml_vk_fp8::gemm_mode_t::FALLBACK_F16);

    ggml_vk_fp8::device_caps_t fp8_ada {};
    fp8_ada.vendor           = ggml_vk_fp8::vendor_t::NVIDIA;
    fp8_ada.arch_version     = 89u;
    fp8_ada.has_nv_coopmat2  = true;
    fp8_ada.has_fp8_coopmat  = true;
    fp8_ada.has_bf16_support = true;
    const auto d_ada_ok = ggml_vk_fp8::ggml_vk_select_fp8_gemm_mode(fp8_ada, { 4096u, 128u, 4096u }, fp8_cfg);
    CHECK(d_ada_ok.use_quant_gemm);
    CHECK(d_ada_ok.mode == ggml_vk_fp8::gemm_mode_t::FP8_E4M3);
    const auto d_ada_dec = ggml_vk_fp8::ggml_vk_select_fp8_gemm_mode(fp8_ada, { 4096u, 1u, 4096u }, fp8_cfg);
    CHECK(!d_ada_dec.use_quant_gemm);
    CHECK(d_ada_dec.reason == ggml_vk_fp8::fallback_reason_t::DECODE_BATCH_TOO_SMALL);
}

void test_dmabuf_import_truth_table(test_state & st) {
    // TP-07 Plan B: all prerequisites are required, and the env kill-switch wins.
    CHECK(ggml_vk_dmabuf::import_usable(true, true, true, true, false));
    CHECK(!ggml_vk_dmabuf::import_usable(false, true, true, true, false));
    CHECK(!ggml_vk_dmabuf::import_usable(true, false, true, true, false));
    CHECK(!ggml_vk_dmabuf::import_usable(true, true, false, true, false));
    CHECK(!ggml_vk_dmabuf::import_usable(true, true, true, false, false));
    CHECK(!ggml_vk_dmabuf::import_usable(true, true, true, true, true));

    CHECK(ggml_vk_dmabuf::align_up(0u, 16384u) == 0u);
    CHECK(ggml_vk_dmabuf::align_up(1u, 16384u) == 16384u);
    CHECK(ggml_vk_dmabuf::align_up(16384u, 16384u) == 16384u);
    CHECK(ggml_vk_dmabuf::align_up(16385u, 16384u) == 32768u);
    CHECK(ggml_vk_dmabuf::align_up(4096u, 4096u) == 4096u);
    CHECK(ggml_vk_dmabuf::align_up(4097u, 4096u) == 8192u);
    CHECK(ggml_vk_dmabuf::align_up(std::numeric_limits<size_t>::max(), 4096u) == 0u);
    CHECK(ggml_vk_dmabuf::align_up(std::numeric_limits<size_t>::max() - 10u, 4096u) == 0u);

    ggml_vk_dmabuf::host_export overflow_exp;
    CHECK(!ggml_vk_dmabuf::create_host_export(std::numeric_limits<size_t>::max(), overflow_exp));
    CHECK(overflow_exp.ptr == nullptr);

#if !defined(GGML_VK_DMABUF_SYSCALLS)
    ggml_vk_dmabuf::host_export exp;
    CHECK(!ggml_vk_dmabuf::create_host_export(4096u, exp));
    CHECK(exp.ptr == nullptr);
    CHECK(!ggml_vk_dmabuf::udmabuf_device_openable());
#endif
}

#if defined(__linux__) && defined(GGML_VK_DMABUF_SYSCALLS)
void test_dmabuf_seal_contract(test_state & st) {
    // Pin the TP-07 seal mask: growth and resealing frozen, write-class seals
    // off. udmabuf_create requires F_SEAL_SHRINK and rejects F_SEAL_WRITE and
    // F_SEAL_FUTURE_WRITE; the host maps the memfd writable after export.
    CHECK(ggml_vk_dmabuf::k_host_seals == (F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL));
    CHECK((ggml_vk_dmabuf::k_host_seals & F_SEAL_WRITE) == 0);
#ifdef F_SEAL_FUTURE_WRITE
    CHECK((ggml_vk_dmabuf::k_host_seals & F_SEAL_FUTURE_WRITE) == 0);
#endif

    const int memfd = static_cast<int>(::syscall(SYS_memfd_create, "sandrune-seal-test", MFD_CLOEXEC | MFD_ALLOW_SEALING));
    CHECK(memfd >= 0);
    if (memfd < 0) {
        return;
    }
    CHECK(::ftruncate(memfd, 4096) == 0);
    CHECK(::fcntl(memfd, F_ADD_SEALS, ggml_vk_dmabuf::k_host_seals) == 0);
    CHECK(::fcntl(memfd, F_GET_SEALS, 0) == ggml_vk_dmabuf::k_host_seals);
    CHECK(::ftruncate(memfd, 8192) != 0);  // F_SEAL_GROW holds.
    CHECK(::ftruncate(memfd, 2048) != 0);  // F_SEAL_SHRINK holds.
    CHECK(::fcntl(memfd, F_ADD_SEALS, F_SEAL_WRITE) != 0);  // F_SEAL_SEAL holds.
    ::close(memfd);
}
#else
void test_dmabuf_seal_contract(test_state &) {}
#endif

void test_real_python_fixture_if_provided(test_state & st, const char * fixture_path) {
    if (fixture_path == nullptr || fixture_path[0] == '\0') {
        return;
    }
    ggml_vk_autotune::ggml_vk_autotune_db db;
    std::string err;
    CHECK(db.load_from_file(fixture_path, err));
    if (!err.empty()) {
        std::fprintf(stderr, "Fixture load error for %s: %s\n", fixture_path, err.c_str());
    }
    CHECK(db.is_loaded());
    CHECK(db.size() >= 1u);
    const auto * hit = db.lookup_exact("nvidia", "0x1f11", "550.120", "mul_mm_cm1", "q4_K", "none", 4096, 512, 14336);
    CHECK(hit != nullptr);
    if (hit != nullptr) {
        CHECK(hit->config.has_tile_bm && hit->config.tile_bm == 128u);
        CHECK(hit->config.has_tile_bn && hit->config.tile_bn == 128u);
        CHECK(hit->config.has_tile_bk && hit->config.tile_bk == 64u);
        CHECK(hit->config.has_n_warps && hit->config.n_warps == 8u);
        CHECK(hit->config.has_split_k && hit->config.split_k == 1u);
    }
    const auto * mmv = db.lookup_exact("apple", "0x0001", "27.0.0", "mul_mat_vec", "q4_K", "none", 4096, 1, 4096);
    CHECK(mmv != nullptr);
    if (mmv != nullptr) {
        CHECK(mmv->config.pipeline_name == "dequant_mul_mat_vec_q4_K_f16");
    }
    std::printf("Cross-checked real autotune_db.py fixture: %s (%zu entries)\n", fixture_path, db.size());
}

} // namespace

void test_kv09_fa_autotune_dispatch_and_agx_bans(test_state & st) {
    // 1. Valid RDNA2 Q4_0 FA entry overrides Br/Bc and split_k cleanly.
    const std::string json_ok = make_canonical_db_json(
        "amd", "0x163f", "26.3.2", "FLASH_ATTN_EXT", "q4_0", "q4_0",
        512, 4096, 128,
        "{\"tile_bm\":16,\"tile_bn\":32,\"split_k\":4}");
    ggml_vk_autotune::ggml_vk_autotune_db db_ok;
    std::string err;
    CHECK(db_ok.load_from_json(json_ok, err));
    ggml_vk_autotune::dispatch_counters ctrs {};
    const auto r1 = ggml_vk_autotune::select_fa_dispatch_override(
        db_ok, "amd", "0x163f", "26.3.2", "q4_0", "q4_0",
        512, 4096, 128,
        /*is_cm1=*/false, /*is_cm2=*/false, /*is_hk=*/false, /*short_q_agx=*/false,
        /*def_br=*/8u, /*def_bc=*/64u, /*row_split=*/2u, /*def_sk=*/1u, 32u, &ctrs);
    CHECK(r1.hit);
    CHECK(r1.tile_overridden);
    CHECK(r1.block_rows == 16u && r1.block_cols == 32u);
    CHECK(r1.split_k_valid && r1.split_k == 4u);
    CHECK(ctrs.autotune_hits.load() == 1u && ctrs.autotune_applied.load() == 1u);

    // Wrong kv_type isolation: q4_0 / f16 must NOT match q4_0 / q4_0 entry.
    const auto r_miss = ggml_vk_autotune::select_fa_dispatch_override(
        db_ok, "amd", "0x163f", "26.3.2", "q4_0", "f16",
        512, 4096, 128,
        false, false, false, false, 8u, 64u, 2u, 1u, 32u, &ctrs);
    CHECK(!r_miss.hit && !r_miss.tile_overridden && r_miss.block_rows == 8u);

    // 2. Honeykrisp AGX bans: coopmat1 Br=32 MUST be rejected, and short-KV split_k > kv_blocks/4 rejected.
    const std::string json_agx_bad = make_canonical_db_json(
        "apple", "0x0001", "27.0.0", "FLASH_ATTN_EXT", "f16", "f16",
        8, 256, 128,
        "{\"tile_bm\":32,\"tile_bn\":32,\"split_k\":8}");
    ggml_vk_autotune::ggml_vk_autotune_db db_agx;
    CHECK(db_agx.load_from_json(json_agx_bad, err));
    const auto r_agx = ggml_vk_autotune::select_fa_dispatch_override(
        db_agx, "apple", "0x0001", "27.0.0", "f16", "f16",
        8, 256, 128,
        /*is_cm1=*/true, /*is_cm2=*/false, /*is_hk=*/true, /*short_q_agx=*/true,
        /*def_br=*/16u, /*def_bc=*/32u, /*row_split=*/1u, /*def_sk=*/1u, 32u, &ctrs);
    CHECK(r_agx.hit);
    CHECK(!r_agx.tile_overridden && r_agx.block_rows == 16u);
    CHECK(!r_agx.split_k_valid && r_agx.split_k == 1u);

    // 3. Non-power-of-two tile override fails closed.
    const std::string json_bad_tile = make_canonical_db_json(
        "amd", "0x163f", "26.3.2", "FLASH_ATTN_EXT", "q8_0", "q8_0",
        128, 1024, 128,
        "{\"tile_bm\":12,\"tile_bn\":48,\"split_k\":2}");
    ggml_vk_autotune::ggml_vk_autotune_db db_bad;
    CHECK(db_bad.load_from_json(json_bad_tile, err));
    const auto r_bad = ggml_vk_autotune::select_fa_dispatch_override(
        db_bad, "amd", "0x163f", "26.3.2", "q8_0", "q8_0",
        128, 1024, 128,
        false, false, false, false, 16u, 32u, 2u, 1u, 32u, &ctrs);
    CHECK(r_bad.hit && !r_bad.tile_overridden && r_bad.block_rows == 16u && r_bad.block_cols == 32u);
    CHECK(r_bad.split_k_valid && r_bad.split_k == 2u);
}

void test_ke04_barrier_classifier_truth_table(test_state & st) {
    using namespace ggml_vk_barrier;
    // Exhaustively check all 2^7 = 128 hazard flag combinations.
    for (int mask = 0; mask < 128; ++mask) {
        hazard_flags h {};
        h.need_raw           = (mask & 1) != 0;
        h.need_waw           = (mask & 2) != 0;
        h.need_war           = (mask & 4) != 0;
        h.unsynced_transfer  = (mask & 8) != 0;
        h.cur_uses_transfer  = (mask & 16) != 0;
        h.disable_tight      = (mask & 32) != 0;
        h.perf_logger_active = (mask & 64) != 0;

        const barrier_decision d = classify_graph_barrier(h);
        const bool any_h = h.need_raw || h.need_waw || h.need_war;
        if (!any_h) {
            CHECK(d.kind == barrier_kind::NONE);
            CHECK(!d.clear_unsynced_reads && !d.clear_unsynced_writes && !d.clear_prealloc_flags);
        } else if (h.disable_tight || h.perf_logger_active || h.unsynced_transfer || h.cur_uses_transfer) {
            CHECK(d.kind == barrier_kind::FULL_TRANSFER_AND_COMPUTE);
            CHECK(d.clear_unsynced_reads && d.clear_unsynced_writes && d.clear_prealloc_flags);
        } else if (h.need_raw || h.need_waw) {
            CHECK(d.kind == barrier_kind::COMPUTE_MEMORY);
            CHECK(d.clear_unsynced_reads && d.clear_unsynced_writes && d.clear_prealloc_flags);
        } else {
            // Pure compute WAR: execution-only barrier preserves unsynced writes and prealloc flags!
            CHECK(d.kind == barrier_kind::COMPUTE_WAR_EXEC_ONLY);
            CHECK(d.clear_unsynced_reads && !d.clear_unsynced_writes && !d.clear_prealloc_flags);
        }
    }
}

int main(int argc, char ** argv) {
    test_state st {};
    test_helpers_and_identity(st);
    test_autotune_valid_and_isolation(st);
    test_live_dispatch_overrides(st);
    test_autotune_fail_closed_json(st);
#if !defined(_WIN32)
    test_autotune_fail_closed_files(st);
#endif
    test_tc_and_fp8_wired_matrix(st);
    test_dmabuf_import_truth_table(st);
#if defined(__linux__) && defined(GGML_VK_DMABUF_SYSCALLS)
    test_dmabuf_seal_contract(st);
#endif
    test_kv09_fa_autotune_dispatch_and_agx_bans(st);
    test_ke04_barrier_classifier_truth_table(st);

    if (argc >= 3 && std::strcmp(argv[1], "--fixture") == 0) {
        test_real_python_fixture_if_provided(st, argv[2]);
    }

    if (st.failures != 0) {
        std::fprintf(stderr, "FAILED: %d / %d checks failed\n", st.failures, st.checks);
        return 1;
    }
    std::printf("PASSED: %d / %d checks\n", st.checks, st.checks);
    return 0;
}
