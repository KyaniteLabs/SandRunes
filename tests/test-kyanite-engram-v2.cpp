#include "kyanite_engram_v2.hpp"
#include "../src/llama-engram-attach.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace {

using kyanite::engram_v2::DSV41_ENGRAM_DEAD;
using kyanite::engram_v2::EngramLayerView;
using kyanite::engram_v2::EngramV2Runtime;
using kyanite::engram_v2::KengDenseDtype;
using kyanite::engram_v2::PassKVCache;
using kyanite::engram_v2::TokenHistoryCache;

void fail_if(bool cond, const char * msg) {
    if (cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

struct SyntheticEngramFixture {
    std::vector<int32_t>  canonical_map;
    std::vector<uint64_t> multipliers;
    std::vector<uint32_t> head_vocab_sizes;
    std::vector<uint32_t> head_offsets;
    std::vector<float>    table_f32;

    struct LayerStorage {
        std::vector<float> down_proj;
        std::vector<float> up_kv;
        std::vector<float> egate;
        std::vector<float> alpha;
    };
    std::vector<LayerStorage> layer_bufs;
    EngramV2Runtime           rt;

    void init(const std::vector<std::vector<float>> & layer_alphas,
              const std::vector<int32_t> &            layer_ids) {
        rt.mode                 = "qwen4_ple";
        rt.hidden_size          = 16;
        rt.vocab_size           = 64;
        rt.canonical_vocab_size = 64;
        rt.core_start           = 1;
        rt.core_end             = 8;
        rt.max_passes           = 3;
        rt.ngram_size           = 4;
        rt.heads_per_ngram      = 2;
        rt.n_heads              = (rt.ngram_size - 1) * rt.heads_per_ngram; // 6
        rt.head_dim             = 4;
        rt.embed_dim            = rt.n_heads * rt.head_dim; // 24
        rt.ple_rank             = 8;
        rt.engram_pad_id        = 0;
        rt.mask_dead_tokens     = true;
        rt.norm_eps             = 1e-5f;
        rt.table_is_q8_0        = false;
        rt.dense_dtype          = KengDenseDtype::F32;

        canonical_map.resize((size_t) rt.vocab_size);
        for (int i = 0; i < rt.vocab_size; ++i) {
            canonical_map[(size_t) i] = i;
        }
        multipliers = {1315423911ULL, 2654435761ULL, 97531ULL, 314159265ULL};

        head_vocab_sizes.assign((size_t) rt.n_heads, 17u);
        head_offsets.resize((size_t) rt.n_heads);
        uint32_t off = 0;
        for (int h = 0; h < rt.n_heads; ++h) {
            head_offsets[(size_t) h] = off;
            off += head_vocab_sizes[(size_t) h];
        }
        rt.total_rows = (int64_t) off;

        table_f32.resize((size_t) rt.total_rows * (size_t) rt.head_dim);
        for (size_t i = 0; i < table_f32.size(); ++i) {
            table_f32[i] = 0.05f * static_cast<float>((i % 19u) + 1u);
        }

        rt.canonical_map    = canonical_map.data();
        rt.multipliers      = multipliers.data();
        rt.head_vocab_sizes = head_vocab_sizes.data();
        rt.head_offsets     = head_offsets.data();
        rt.table_f32        = table_f32.data();

        const size_t n_layers = layer_ids.size();
        layer_bufs.resize(n_layers);
        rt.layers.clear();
        rt.layer_id_to_slot.clear();
        for (size_t m = 0; m < n_layers; ++m) {
            auto & ls = layer_bufs[m];
            ls.down_proj.assign((size_t) rt.ple_rank * (size_t) rt.embed_dim, 0.125f);
            ls.up_kv.assign((size_t) (rt.max_passes + 1) * (size_t) rt.hidden_size * (size_t) rt.ple_rank, 0.0625f);
            ls.egate.assign((size_t) rt.max_passes * (size_t) rt.hidden_size, 0.5f);
            ls.alpha = layer_alphas[m];

            EngramLayerView lv{};
            lv.layer_id      = layer_ids[m];
            lv.dense_dtype   = KengDenseDtype::F32;
            lv.down_proj_ptr = ls.down_proj.data();
            lv.up_kv_ptr     = ls.up_kv.data();
            lv.egate         = ls.egate.data();
            lv.alpha_engram  = ls.alpha.data();
            lv.tanh_alpha.resize((size_t) rt.max_passes);
            for (int p = 0; p < rt.max_passes; ++p) {
                lv.tanh_alpha[(size_t) p] = std::tanh(ls.alpha[(size_t) p]);
            }
            rt.layer_id_to_slot[lv.layer_id] = (int) m;
            rt.layers.push_back(std::move(lv));
        }
    }
};

void test_token_history_lcp_rollback_and_clear() {
    TokenHistoryCache cache;
    int32_t prev[3] = {0, 0, 0};

    // Populate seq 1 across pos=0..5: [10, 11, 12, 13, 14, 15]
    for (int32_t pos = 0; pos <= 5; ++pos) {
        cache.record_and_get_prev(1, pos, 10 + pos, 3, prev);
    }
    fail_if(prev[0] != 14 || prev[1] != 13 || prev[2] != 12, "seq 1 pos=5 prev mismatch");

    // Populate seq 2 across pos=0..3: [20, 21, 22, 23]
    for (int32_t pos = 0; pos <= 3; ++pos) {
        cache.record_and_get_prev(2, pos, 20 + pos, 3, prev);
    }
    fail_if(prev[0] != 22 || prev[1] != 21 || prev[2] != 20, "seq 2 pos=3 prev mismatch");

    // LCP prefix reuse rollback on seq 1 to pos=2 with token 42:
    // Must truncate stale suffix [12, 13, 14, 15] before recording pos=2.
    cache.record_and_get_prev(1, 2, 42, 3, prev);
    fail_if(prev[0] != 11 || prev[1] != 10 || prev[2] != DSV41_ENGRAM_DEAD,
            "LCP rollback at pos=2 returned wrong history");

    // If pos jumps past 3 (to pos=4), pos=3 must be DEAD rather than stale token 13!
    cache.record_and_get_prev(1, 4, 44, 3, prev);
    fail_if(prev[0] != DSV41_ENGRAM_DEAD || prev[1] != 42 || prev[2] != 11,
            "stale suffix leaked at pos=3 after LCP rollback");

    // clear_seq(1) must reset only seq 1 and preserve seq 2.
    cache.clear_seq(1);
    cache.record_and_get_prev(1, 3, 99, 3, prev);
    fail_if(prev[0] != DSV41_ENGRAM_DEAD || prev[1] != DSV41_ENGRAM_DEAD || prev[2] != DSV41_ENGRAM_DEAD,
            "clear_seq(1) did not clear seq 1 history");

    cache.record_and_get_prev(2, 4, 24, 3, prev);
    fail_if(prev[0] != 23 || prev[1] != 22 || prev[2] != 21,
            "clear_seq(1) corrupted seq 2 history");

    // clear_all() must reset seq 2 as well.
    cache.clear_all();
    cache.record_and_get_prev(2, 4, 30, 3, prev);
    fail_if(prev[0] != DSV41_ENGRAM_DEAD || prev[1] != DSV41_ENGRAM_DEAD || prev[2] != DSV41_ENGRAM_DEAD,
            "clear_all() did not reset seq 2 history");
}

void test_hash_lcp_rollback_bit_identical() {
    SyntheticEngramFixture fix;
    fix.init({{0.25f, 0.1f, 0.0f}}, {2});
    const auto & rt = fix.rt;

    // 1. Evaluate [t0..t5] on seq 1 at pos=0..5
    const std::vector<int32_t> initial_seq = {5, 9, 13, 17, 21, 25};
    std::vector<int32_t> ids_tmp((size_t) rt.n_heads);
    uint8_t dead_tmp = 0;
    for (int32_t p = 0; p < (int32_t) initial_seq.size(); ++p) {
        const int32_t tok = initial_seq[(size_t) p];
        const int32_t sid = 1;
        rt.hash_batch_with_history(&tok, &p, &sid, nullptr, 1, ids_tmp.data(), &dead_tmp);
    }

    // 2. Roll back to pos=2 with new tokens [t2_new, t3_new]
    const int32_t t2_new = 31;
    const int32_t t3_new = 37;
    std::vector<int32_t> rollback_p2((size_t) rt.n_heads);
    std::vector<int32_t> rollback_p3((size_t) rt.n_heads);
    uint8_t dead_p2 = 1;
    uint8_t dead_p3 = 1;
    {
        const int32_t sid = 1;
        int32_t p = 2;
        rt.hash_batch_with_history(&t2_new, &p, &sid, nullptr, 1, rollback_p2.data(), &dead_p2);
        p = 3;
        rt.hash_batch_with_history(&t3_new, &p, &sid, nullptr, 1, rollback_p3.data(), &dead_p3);
    }

    // 3. Compare bit-identically against fresh sequence [t0, t1, t2_new, t3_new]
    const std::vector<int32_t> fresh_seq = {5, 9, t2_new, t3_new};
    std::vector<int32_t> fresh_ids((size_t) fresh_seq.size() * (size_t) rt.n_heads);
    std::vector<uint8_t> fresh_dead(fresh_seq.size());
    rt.hash_sequence(fresh_seq.data(), (int64_t) fresh_seq.size(), fresh_ids.data(), fresh_dead.data());

    fail_if(dead_p2 != fresh_dead[2] || dead_p3 != fresh_dead[3],
            "LCP rollback dead flag mismatch vs fresh sequence");
    fail_if(std::memcmp(rollback_p2.data(), fresh_ids.data() + 2 * rt.n_heads,
                        (size_t) rt.n_heads * sizeof(int32_t)) != 0,
            "LCP rollback hash at pos=2 did not match fresh sequence");
    fail_if(std::memcmp(rollback_p3.data(), fresh_ids.data() + 3 * rt.n_heads,
                        (size_t) rt.n_heads * sizeof(int32_t)) != 0,
            "LCP rollback hash at pos=3 did not match fresh sequence");

    // 4. Also verify clear_seq + fresh replay on seq 1 produces identical pos=0..3 hashes
    rt.history.clear_seq(1);
    std::vector<int32_t> replay_ids((size_t) fresh_seq.size() * (size_t) rt.n_heads);
    std::vector<uint8_t> replay_dead(fresh_seq.size());
    const std::vector<int32_t> replay_pos = {0, 1, 2, 3};
    const std::vector<int32_t> replay_sid = {1, 1, 1, 1};
    rt.hash_batch_with_history(fresh_seq.data(), replay_pos.data(), replay_sid.data(), nullptr,
                               (int64_t) fresh_seq.size(), replay_ids.data(), replay_dead.data());
    fail_if(replay_ids != fresh_ids || replay_dead != fresh_dead,
            "clear_seq + replay hash mismatch vs hash_sequence");
}

void test_active_pass_count_and_zero_alpha_skip() {
    // Mixed layers:
    //   slot 0 (layer 2): [0.30, 0.00, 0.00] -> active_pass_count == 1
    //   slot 1 (layer 4): [0.00, 0.00, 0.00] -> active_pass_count == 0
    //   slot 2 (layer 6): [0.00, 0.00, 0.40] -> active_pass_count == 3
    SyntheticEngramFixture fix;
    fix.init(
        {
            {0.30f, 0.00f, 0.00f},
            {0.00f, 0.00f, 0.00f},
            {0.00f, 0.00f, 0.40f},
        },
        {2, 4, 6});
    const auto & rt = fix.rt;

    fail_if(rt.active_pass_count(0) != 1, "expected active_pass_count(0) == 1");
    fail_if(rt.active_pass_count(1) != 0, "expected active_pass_count(1) == 0");
    fail_if(rt.active_pass_count(2) != 3, "expected active_pass_count(2) == 3");
    fail_if(rt.active_pass_count(3) != 0, "expected out-of-range active_pass_count == 0");

    // Multi-token prefill batch (n_tokens = 4)
    const std::vector<int32_t> toks = {10, 20, 30, 40};
    PassKVCache cache;
    rt.lookup_count.store(0);
    rt.prepare_batch(toks.data(), 4, nullptr, nullptr, nullptr, cache, false, false);
    fail_if(rt.lookup_count.load() != 1, "expected exactly 1 lookup for mixed active layers");
    fail_if(cache.layers[0].keys.size() != (size_t) 1 * 4 * (size_t) rt.hidden_size,
            "slot 0 keys size mismatch");
    fail_if(cache.layers[0].value.size() != (size_t) 4 * (size_t) rt.hidden_size,
            "slot 0 value size mismatch");
    fail_if(!cache.layers[1].keys.empty() || !cache.layers[1].value.empty(),
            "inactive slot 1 should have empty keys/value");
    fail_if(cache.layers[2].keys.size() != (size_t) 3 * 4 * (size_t) rt.hidden_size,
            "slot 2 keys size mismatch");

    // Verify apply_layer_cpu modifies only active passes
    const std::vector<float> hin((size_t) 4 * (size_t) rt.hidden_size, 0.5f);
    std::vector<float> hout(hin.size(), 0.0f);

    rt.apply_layer_cpu(2, 0, hin.data(), hout.data(), cache);
    fail_if(hout == hin, "layer 2 pass 0 should modify hidden state");

    rt.apply_layer_cpu(2, 1, hin.data(), hout.data(), cache);
    fail_if(hout != hin, "layer 2 pass 1 (alpha=0) must leave hidden state unchanged");

    rt.apply_layer_cpu(4, 0, hin.data(), hout.data(), cache);
    fail_if(hout != hin, "layer 4 (all alpha=0) must leave hidden state unchanged");

    rt.apply_layer_cpu(6, 0, hin.data(), hout.data(), cache);
    fail_if(hout != hin, "layer 6 pass 0 (alpha=0) must leave hidden state unchanged");

    rt.apply_layer_cpu(6, 2, hin.data(), hout.data(), cache);
    fail_if(hout == hin, "layer 6 pass 2 should modify hidden state");

    // Single-token decode path (n_tokens = 1)
    PassKVCache cache_s1;
    const int32_t tok1 = 15;
    const int32_t pos1 = 0;
    const int32_t sid1 = 3;
    rt.prepare_batch(&tok1, 1, &pos1, &sid1, nullptr, cache_s1, true, false);
    fail_if(cache_s1.layers[0].keys.size() != (size_t) 1 * (size_t) rt.hidden_size,
            "s1 slot 0 keys size mismatch");
    fail_if(!cache_s1.layers[1].keys.empty() || !cache_s1.layers[1].value.empty(),
            "s1 inactive slot 1 should remain empty");
    fail_if(cache_s1.layers[2].keys.size() != (size_t) 3 * (size_t) rt.hidden_size,
            "s1 slot 2 keys size mismatch");

    // All-zero alpha across every layer: zero table lookups and zero KV allocations.
    SyntheticEngramFixture zero_fix;
    zero_fix.init({{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}}, {2, 4});
    PassKVCache zero_cache;
    zero_fix.rt.lookup_count.store(0);
    zero_fix.rt.prepare_batch(toks.data(), 4, nullptr, nullptr, nullptr, zero_cache, false, false);
    fail_if(zero_fix.rt.lookup_count.load() != 0,
            "all-zero alpha must perform 0 table lookups");
    for (const auto & lkv : zero_cache.layers) {
        fail_if(!lkv.keys.empty() || !lkv.value.empty(),
                "all-zero alpha must leave all layer KV caches empty");
    }
}

void test_outer_pass0_only_bounds_and_edge_cases() {
    // P1-1 & P1-2: outer layer with alpha=[0.0, 0.5, 0.0] under outer_pass0_only=true
    // must report effective_pass_count==0, perform 0 lookups, leave KV empty, and
    // apply_layer_cpu(outer_lid, 1, ...) must safely copy input without OOB reads.
    SyntheticEngramFixture outer_fix;
    outer_fix.init({{0.0f, 0.5f, 0.0f}}, {0}); // layer 0 is outside core [2, 6)
    outer_fix.rt.core_start = 2;
    outer_fix.rt.core_end   = 6;

    fail_if(outer_fix.rt.active_pass_count(0) != 2, "expected unconstrained active_pass_count==2");
    fail_if(outer_fix.rt.effective_pass_count(0, true) != 0,
            "expected outer_pass0_only effective_pass_count==0 when pass 0 alpha is 0");
    fail_if(outer_fix.rt.effective_pass_count(0, false) != 2,
            "expected outer_pass0_only=false effective_pass_count==2");

    const std::vector<int32_t> toks = {10, 20};
    PassKVCache cache;
    outer_fix.rt.lookup_count.store(0);
    outer_fix.rt.prepare_batch(toks.data(), 2, nullptr, nullptr, nullptr, cache, false, /*outer_pass0_only=*/true);
    fail_if(outer_fix.rt.lookup_count.load() != 0, "outer inactive pass 0 must perform 0 lookups");
    fail_if(!cache.layers[0].keys.empty() || !cache.layers[0].value.empty(),
            "outer inactive pass 0 must leave KV empty");

    const std::vector<float> hin((size_t) 2 * (size_t) outer_fix.rt.hidden_size, 0.75f);
    std::vector<float> hout(hin.size(), 0.0f);
    outer_fix.rt.apply_layer_cpu(0, 1, hin.data(), hout.data(), cache);
    fail_if(hout != hin, "apply_layer_cpu must safely bypass when lkv.keys lacks pass 1");

    // Also verify outer layer with alpha=[0.3, 0.5, 0.0] under outer_pass0_only=true
    // allocates 1 pass and safely guards apply_layer_cpu(..., pass_idx=1, ...).
    SyntheticEngramFixture outer_p0;
    outer_p0.init({{0.3f, 0.5f, 0.0f}}, {0});
    outer_p0.rt.core_start = 2;
    outer_p0.rt.core_end   = 6;
    fail_if(outer_p0.rt.effective_pass_count(0, true) != 1, "expected effective_pass_count==1");
    PassKVCache cache_p0;
    outer_p0.rt.prepare_batch(toks.data(), 2, nullptr, nullptr, nullptr, cache_p0, false, /*outer_pass0_only=*/true);
    fail_if(cache_p0.layers[0].keys.size() != (size_t) 1 * 2 * (size_t) outer_p0.rt.hidden_size,
            "expected 1 pass in outer_pass0_only keys");
    std::fill(hout.begin(), hout.end(), 0.0f);
    outer_p0.rt.apply_layer_cpu(0, 1, hin.data(), hout.data(), cache_p0);
    fail_if(hout != hin, "apply_layer_cpu must safely guard pass 1 OOB when keys hold 1 pass");

    // P2-1: clamp active_pass_count against max_passes and ignore NaN entries
    SyntheticEngramFixture clamp_fix;
    clamp_fix.init({{0.0f, 0.5f, 0.0f}}, {2});
    clamp_fix.rt.max_passes = 2;
    clamp_fix.rt.layers[0].tanh_alpha = {0.0f, std::numeric_limits<float>::quiet_NaN(), 0.5f, 0.5f};
    fail_if(clamp_fix.rt.active_pass_count(0) != 0,
            "active_pass_count must clamp to max_passes and ignore NaN");

    // P2-2: INT32_MIN position must not trigger signed integer overflow UB
    TokenHistoryCache hist;
    int32_t prev[3] = {1, 2, 3};
    hist.record_and_get_prev(0, std::numeric_limits<int32_t>::min(), 42, 3, prev);
    for (int i = 0; i < 3; ++i) {
        fail_if(prev[i] != DSV41_ENGRAM_DEAD, "INT32_MIN must yield DSV41_ENGRAM_DEAD");
    }
}

void test_keng_mmap_file_readonly() {
    const std::string path = "test_kyanite_engram_v2_mmap_fixture.bin";
    const std::vector<uint8_t> payload = {0x4b, 0x45, 0x4e, 0x47, 0x01, 0x02, 0x03, 0xfe};
    {
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        fail_if(!ofs.is_open(), "failed to create temp mmap fixture");
        ofs.write(reinterpret_cast<const char *>(payload.data()), static_cast<std::streamsize>(payload.size()));
        fail_if(!ofs, "failed to write temp mmap fixture");
    }
    {
        kyanite::engram_v2::KengMmapFile mf;
        mf.open_file(path);
        fail_if(mf.size() != payload.size(), "KengMmapFile size mismatch");
        fail_if(mf.data() == nullptr, "KengMmapFile data() returned null");
        fail_if(std::memcmp(mf.data(), payload.data(), payload.size()) != 0, "KengMmapFile payload mismatch");

        bool threw_missing = false;
        try {
            kyanite::engram_v2::KengMmapFile missing;
            missing.open_file("nonexistent_keng_fixture_does_not_exist.bin");
        } catch (const std::runtime_error &) {
            threw_missing = true;
        }
        fail_if(!threw_missing, "KengMmapFile must throw on missing file");
    }
    std::remove(path.c_str());
}

void test_engram_v2_raii_ownership() {
    // Type-erased std::shared_ptr<void> (as stored on llama_model::engram_v2_rt)
    // must invoke ~EngramV2Runtime() deterministically on owner reset.
    std::weak_ptr<EngramV2Runtime> weak;
    {
        auto typed = std::make_shared<EngramV2Runtime>();
        weak = typed;
        std::shared_ptr<void> erased = std::move(typed);
        fail_if(weak.expired(), "EngramV2Runtime must remain alive while type-erased owner holds it");
        erased.reset();
        fail_if(!weak.expired(), "EngramV2Runtime must be destroyed when type-erased owner resets");
    }
}

void test_keng_flags_and_header_authentication() {
    using kyanite::engram_v2::KengPreambleV1;
    using kyanite::engram_v2::KENG_FLAG_DENSE_F16;
    using kyanite::engram_v2::KENG_FLAG_DENSE_Q8_0;
    using kyanite::engram_v2::KENG_FLAG_HEADER_AUTHENTICATED;
    using kyanite::engram_v2::KENG_FLAG_MASK_DEAD;
    using kyanite::engram_v2::KENG_FLAG_TABLE_Q8_0;
    using kyanite::engram_v2::KENG_VERSION;

    const uint32_t all_flags[] = {
        KENG_FLAG_TABLE_Q8_0,
        KENG_FLAG_DENSE_F16,
        KENG_FLAG_MASK_DEAD,
        KENG_FLAG_DENSE_Q8_0,
        KENG_FLAG_HEADER_AUTHENTICATED,
    };
    for (size_t i = 0; i < 5; ++i) {
        fail_if(all_flags[i] == 0u, "KENG flag bit must be non-zero");
        for (size_t j = i + 1; j < 5; ++j) {
            fail_if((all_flags[i] & all_flags[j]) != 0u, "KENG flag bits must be pairwise disjoint");
        }
    }

    auto build_keng_file = [](const std::string & path, uint32_t flags, bool tamper_header_json) {
        const uint32_t hidden = 4;
        const uint32_t vocab  = 4;
        const uint32_t ngram  = 2;
        const uint32_t hpn    = 1;
        const uint32_t nh     = 1;
        const uint32_t hd     = 4;
        const uint32_t ed     = 4;
        const uint32_t rank   = 2;
        const uint32_t mp     = 1;
        const uint32_t rows   = 2;

        std::vector<uint8_t> payload;
        auto append_aligned = [&](const void * src, size_t nbytes, size_t align) -> uint64_t {
            while ((payload.size() % align) != 0u) {
                payload.push_back(0u);
            }
            const uint64_t off = static_cast<uint64_t>(payload.size());
            const auto * b = static_cast<const uint8_t *>(src);
            payload.insert(payload.end(), b, b + nbytes);
            return off;
        };

        const int32_t  cmap[vocab] = {0, 1, 2, 3};
        const uint64_t mult[ngram] = {1315423911ULL, 2654435761ULL};
        const uint32_t hvsz[nh]    = {rows};
        const uint32_t hoff[nh]    = {0u};
        const float    tbl[rows * hd] = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f};
        const uint16_t down_f16[rank * ed] = {0, 0, 0, 0, 0, 0, 0, 0};
        const uint16_t up_f16[(mp + 1) * hidden * rank] = {0};
        const float    egate[mp * hidden] = {1.0f, 1.0f, 1.0f, 1.0f};
        const float    alpha[mp] = {0.25f};

        const uint64_t o_cmap = append_aligned(cmap, sizeof(cmap), alignof(int32_t));
        const uint64_t o_mult = append_aligned(mult, sizeof(mult), alignof(uint64_t));
        const uint64_t o_hvsz = append_aligned(hvsz, sizeof(hvsz), alignof(uint32_t));
        const uint64_t o_hoff = append_aligned(hoff, sizeof(hoff), alignof(uint32_t));
        const uint64_t o_tbl  = append_aligned(tbl, sizeof(tbl), alignof(float));
        const uint64_t o_down = append_aligned(down_f16, sizeof(down_f16), alignof(uint16_t));
        const uint64_t o_up   = append_aligned(up_f16, sizeof(up_f16), alignof(uint16_t));
        const uint64_t o_eg   = append_aligned(egate, sizeof(egate), alignof(float));
        const uint64_t o_al   = append_aligned(alpha, sizeof(alpha), alignof(float));

        const auto pay_sha = kyanite::engram_v2::sha256_bytes(payload.data(), payload.size());
        const std::string pay_hex = kyanite::engram_v2::sha256_hex(pay_sha);

        auto make_hdr = [&](int pad_id) {
            char buf[2048];
            const int n = std::snprintf(
                buf, sizeof(buf),
                "{\"mode\":\"qwen4_ple\",\"hidden_size\":%u,\"vocab_size\":%u,\"canonical_vocab_size\":%u,"
                "\"core_start\":0,\"core_end\":1,\"max_passes\":%u,\"ngram_size\":%u,\"heads_per_ngram\":%u,"
                "\"n_heads\":%u,\"head_dim\":%u,\"embed_dim\":%u,\"ple_rank\":%u,\"total_rows\":%u,"
                "\"engram_pad_id\":%d,\"mask_dead_tokens\":true,\"norm_eps\":0.00001,"
                "\"table_dtype\":\"f32\",\"dense_dtype\":\"f16\",\"payload_sha256\":\"%s\","
                "\"sections\":{"
                "\"canonical_map\":{\"offset\":%llu,\"nbytes\":%zu},"
                "\"shared_multipliers\":{\"offset\":%llu,\"nbytes\":%zu},"
                "\"shared_head_vocab_sizes\":{\"offset\":%llu,\"nbytes\":%zu},"
                "\"shared_head_offsets\":{\"offset\":%llu,\"nbytes\":%zu},"
                "\"shared_table\":{\"offset\":%llu,\"nbytes\":%zu},"
                "\"layers\":[{\"layer_id\":0,"
                "\"down_proj\":{\"offset\":%llu,\"nbytes\":%zu},"
                "\"up_kv\":{\"offset\":%llu,\"nbytes\":%zu},"
                "\"egate\":{\"offset\":%llu,\"nbytes\":%zu},"
                "\"alpha_engram\":{\"offset\":%llu,\"nbytes\":%zu}}]}}",
                hidden, vocab, vocab, mp, ngram, hpn, nh, hd, ed, rank, rows, pad_id, pay_hex.c_str(),
                (unsigned long long) o_cmap, sizeof(cmap),
                (unsigned long long) o_mult, sizeof(mult),
                (unsigned long long) o_hvsz, sizeof(hvsz),
                (unsigned long long) o_hoff, sizeof(hoff),
                (unsigned long long) o_tbl, sizeof(tbl),
                (unsigned long long) o_down, sizeof(down_f16),
                (unsigned long long) o_up, sizeof(up_f16),
                (unsigned long long) o_eg, sizeof(egate),
                (unsigned long long) o_al, sizeof(alpha));
            fail_if(n <= 0 || (size_t) n >= sizeof(buf), "header JSON buffer overflow");
            return std::string(buf, (size_t) n);
        };

        std::string hdr_json = make_hdr(0);
        const uint64_t hdr_off = sizeof(KengPreambleV1);
        const uint64_t hdr_len = static_cast<uint64_t>(hdr_json.size());
        const uint64_t pay_off = (hdr_off + hdr_len + 15u) & ~uint64_t(15u);

        KengPreambleV1 pre{};
        std::memcpy(pre.magic, "KENG", 4);
        pre.version         = KENG_VERSION;
        pre.flags           = flags;
        pre.alignment       = 16u;
        pre.header_json_off = hdr_off;
        pre.header_json_len = hdr_len;
        pre.payload_off     = pay_off;
        pre.payload_len     = static_cast<uint64_t>(payload.size());
        std::memset(pre.payload_sha256_16, 0, sizeof(pre.payload_sha256_16));

        if ((flags & KENG_FLAG_HEADER_AUTHENTICATED) != 0u) {
            kyanite::sha256::Sha256 h;
            h.update(reinterpret_cast<const uint8_t *>(&pre), sizeof(pre));
            h.update(reinterpret_cast<const uint8_t *>(hdr_json.data()), hdr_json.size());
            h.update(payload.data(), payload.size());
            const auto full = h.finalize();
            std::memcpy(pre.payload_sha256_16, full.data(), 16);
        } else {
            std::memcpy(pre.payload_sha256_16, pay_sha.data(), 16);
        }

        if (tamper_header_json) {
            // Mutate engram_pad_id (same length!) while preserving payload_sha256.
            hdr_json = make_hdr(1);
            fail_if(hdr_json.size() != hdr_len, "tampered header JSON length changed");
        }

        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        fail_if(!ofs.is_open(), "failed to open synthetic keng file");
        ofs.write(reinterpret_cast<const char *>(&pre), sizeof(pre));
        ofs.write(hdr_json.data(), static_cast<std::streamsize>(hdr_json.size()));
        const size_t pad = static_cast<size_t>(pay_off - (hdr_off + hdr_len));
        if (pad > 0) {
            std::vector<char> zeros(pad, 0);
            ofs.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
        }
        ofs.write(reinterpret_cast<const char *>(payload.data()), static_cast<std::streamsize>(payload.size()));
        fail_if(!ofs, "failed to write synthetic keng file");
    };

    const std::string p_f16    = "test_keng_dense_f16_only.keng";
    const std::string p_auth   = "test_keng_hdr_auth_ok.keng";
    const std::string p_tamper = "test_keng_hdr_auth_tamper.keng";

    // 1. KENG_FLAG_DENSE_F16 alone must NOT trigger KENG_FLAG_HEADER_AUTHENTICATED!
    build_keng_file(p_f16, KENG_FLAG_DENSE_F16, false);
    auto rt_f16 = EngramV2Runtime::load_file(p_f16, /*verify_sha256=*/true);
    fail_if(rt_f16 == nullptr || rt_f16->dense_dtype != KengDenseDtype::F16, "DENSE_F16 alone failed to load");
    std::remove(p_f16.c_str());

    // 2. KENG_FLAG_DENSE_F16 | KENG_FLAG_HEADER_AUTHENTICATED valid file loads cleanly.
    build_keng_file(p_auth, KENG_FLAG_DENSE_F16 | KENG_FLAG_HEADER_AUTHENTICATED, false);
    auto rt_auth = EngramV2Runtime::load_file(p_auth, /*verify_sha256=*/true);
    fail_if(rt_auth == nullptr || rt_auth->engram_pad_id != 0, "HEADER_AUTHENTICATED valid file failed to load");
    llama_engram_check_request(LLM_ARCH_LFM2MOE, p_auth.c_str(), false);
    llama_engram_check_request(LLM_ARCH_MINICPM5_MOE, p_auth.c_str(), false);
    auto compatible = EngramV2Runtime::load_from_params(p_auth.c_str(), 4, 4);
    llama_engram_require_attached(p_auth.c_str(), compatible != nullptr);
    fail_if(compatible == nullptr, "compatible shape failed native attachment");
    bool incompatible = false;
    try { (void) EngramV2Runtime::load_from_params(p_auth.c_str(), 5, 4); }
    catch (const std::runtime_error &) { incompatible = true; }
    fail_if(!incompatible, "incompatible hidden size must reject");
    rt_auth.reset();
    compatible.reset();
    // Corrupt payload only, preserving the authenticated header.
    {
        std::fstream file(p_auth, std::ios::in | std::ios::out | std::ios::binary);
        fail_if(!file.is_open(), "failed to open authenticated fixture");
        file.seekg(-1, std::ios::end);
        char byte = 0;
        file.read(&byte, 1);
        fail_if(!file, "failed to read last payload byte");
        file.seekp(-1, std::ios::end);
        byte ^= 1;
        file.write(&byte, 1);
        fail_if(!file, "failed to corrupt payload fixture");
    }
    bool corrupt = false;
    try { (void) EngramV2Runtime::load_from_params(p_auth.c_str(), 4, 4); }
    catch (const std::runtime_error &) { corrupt = true; }
    fail_if(!corrupt, "corrupted authenticated payload must reject");
    std::remove(p_auth.c_str());
    bool missing = false;
    try { (void) EngramV2Runtime::load_from_params(p_auth.c_str(), 4, 4); }
    catch (const std::runtime_error &) { missing = true; }
    fail_if(!missing, "missing explicit sidecar must reject");

    // 3. KENG_FLAG_HEADER_AUTHENTICATED with tampered header_json MUST fail closed!
    build_keng_file(p_tamper, KENG_FLAG_DENSE_F16 | KENG_FLAG_HEADER_AUTHENTICATED, true);
    bool rejected = false;
    try {
        (void) EngramV2Runtime::load_file(p_tamper, /*verify_sha256=*/true);
    } catch (const std::runtime_error &) {
        rejected = true;
    }
    std::remove(p_tamper.c_str());
    fail_if(!rejected, "tampered header_json with KENG_FLAG_HEADER_AUTHENTICATED must be rejected");
}

void test_explicit_attach_gate() {
    // The guarantee is for a nonempty explicit native model parameter. Null and
    // empty preserve existing no-sidecar and legacy environment semantics.
    const char * path = "selected.keng";
    for (const llm_arch arch : {LLM_ARCH_QWEN3, LLM_ARCH_LFM2, LLM_ARCH_LFM3,
                               LLM_ARCH_LFM2MOE, LLM_ARCH_MINICPM5_MOE}) {
        const bool supported = arch == LLM_ARCH_LFM2MOE || arch == LLM_ARCH_MINICPM5_MOE;
        llama_engram_check_request(arch, nullptr, false);
        llama_engram_check_request(arch, "", true);
        bool rejected = false;
        try { llama_engram_check_request(arch, path, false); }
        catch (const std::runtime_error &) { rejected = true; }
        fail_if(rejected == supported, "explicit KENG architecture gate mismatch");
        rejected = false;
        try { llama_engram_check_request(arch, path, true); }
        catch (const std::runtime_error &) { rejected = true; }
        fail_if(!rejected, "vocab-only cannot claim explicit KENG attachment");
    }
    llama_engram_require_attached(nullptr, false);
    llama_engram_require_attached("", false);
    llama_engram_require_attached(path, true);
    bool rejected = false;
    try { llama_engram_require_attached(path, false); }
    catch (const std::runtime_error &) { rejected = true; }
    fail_if(!rejected, "explicit load with absent runtime must fail closed");
}

void test_pass2_json_and_strict_env_parsers() {
    // P2-02: JsonVal::as_u64() must reject negative integers and floating-point numbers.
    {
        const auto neg = kyanite::engram_v2::MiniJsonParser("-1", 2).parse();
        bool threw = false;
        try { (void) neg.as_u64(); } catch (const std::runtime_error &) { threw = true; }
        fail_if(!threw, "JsonVal::as_u64() must reject negative integer");
    }
    {
        const auto flt = kyanite::engram_v2::MiniJsonParser("3.5", 3).parse();
        bool threw = false;
        try { (void) flt.as_u64(); } catch (const std::runtime_error &) { threw = true; }
        fail_if(!threw, "JsonVal::as_u64() must reject floating-point number");
    }
    {
        const auto ok = kyanite::engram_v2::MiniJsonParser("42", 2).parse();
        fail_if(ok.as_u64() != 42u, "JsonVal::as_u64() must accept non-negative integer");
    }

    // P2-11 / P2-16: strict parsers must reject prefix-only/malformed values.
    {
        bool threw = false;
        try { (void) kyanite::io::parse_strict_bool01("0true", "TEST_BOOL"); }
        catch (const std::runtime_error &) { threw = true; }
        fail_if(!threw, "parse_strict_bool01 must reject '0true'");
        fail_if(kyanite::io::parse_strict_bool01("0", "TEST_BOOL") != false, "expected false");
        fail_if(kyanite::io::parse_strict_bool01("1", "TEST_BOOL") != true, "expected true");
    }
    {
        bool threw = false;
        try { (void) kyanite::io::parse_strict_f32("abc", 0.0f, 1.0f, "TEST_FLOAT"); }
        catch (const std::runtime_error &) { threw = true; }
        fail_if(!threw, "parse_strict_f32 must reject 'abc'");
        fail_if(std::fabs(kyanite::io::parse_strict_f32("0.5", 0.0f, 1.0f, "TEST_FLOAT") - 0.5f) > 1e-6f,
                "expected 0.5");
    }
    {
        bool threw = false;
        try { (void) kyanite::io::parse_strict_i64("8080abc", 1, 65535, "TEST_INT"); }
        catch (const std::runtime_error &) { threw = true; }
        fail_if(!threw, "parse_strict_i64 must reject trailing garbage");
        fail_if(kyanite::io::parse_strict_i64("8080", 1, 65535, "TEST_INT") != 8080, "expected 8080");
    }
}

void test_worker_pool_partial_dispatch_stress() {
    // Regression for the TSan data race in KengWorkerPool::worker_loop: idle workers
    // (tid > active_workers_) must acknowledge every generation before parallel_for returns.
    // Alternating count=2 (main + one active worker) with count=16 (every worker) dispatches
    // to a partially idle pool on every iteration.
    auto & pool = kyanite::engram_v2::detail::KengWorkerPool::global();
    for (int iter = 0; iter < 200; ++iter) {
        const size_t count = (iter % 2 == 0) ? (size_t) 2 : (size_t) 16;
        std::vector<int> hits(count, 0);
        pool.parallel_for(count, [&](size_t i) {
            if (i < count) {
                hits[i] += 1;
            }
        });
        for (size_t i = 0; i < count; ++i) {
            fail_if(hits[i] != 1, "parallel_for must invoke fn exactly once per index");
        }
    }
}

} // namespace

int main() {
    test_explicit_attach_gate();
    test_token_history_lcp_rollback_and_clear();
    test_hash_lcp_rollback_bit_identical();
    test_active_pass_count_and_zero_alpha_skip();
    test_outer_pass0_only_bounds_and_edge_cases();
    test_keng_mmap_file_readonly();
    test_engram_v2_raii_ownership();
    test_keng_flags_and_header_authentication();
    test_pass2_json_and_strict_env_parsers();
    test_worker_pool_partial_dispatch_stress();
    std::printf("ALL KYANITE ENGRAM V2 UNIT TESTS PASSED\n");
    return 0;
}
