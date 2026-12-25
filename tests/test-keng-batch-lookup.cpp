// MO-07 (arxiv:2612.38926) standalone C++17 verification & benchmark for batched .keng lookup
// and O(1) flat epoch-stamped membership/dedup indexing in kyanite_engram_v2.hpp.

#include "kyanite_engram_v2.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace kyanite::engram_v2;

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

struct ScopedTempFile {
    std::filesystem::path path;
    explicit ScopedTempFile(std::filesystem::path p) : path(std::move(p)) {}
    ~ScopedTempFile() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
    ScopedTempFile(const ScopedTempFile &) = delete;
    ScopedTempFile & operator=(const ScopedTempFile &) = delete;
};

static uint16_t f32_to_f16_simple(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(float));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t  exp  = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t       mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        return static_cast<uint16_t>(sign);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

struct KengFixtureSpec {
    int            hidden_size          = 256;
    int            vocab_size           = 65536;
    int            canonical_vocab_size = 48000;
    int            core_start           = 2;
    int            core_end             = 6;
    int            max_passes           = 3;
    int            ngram_size           = 4;
    int            heads_per_ngram      = 8;
    int            head_dim             = 64;
    int            ple_rank             = 128;
    int            n_layers             = 4;
    int            rows_per_head        = 2048;
    bool           table_q8_0           = true;
    KengDenseDtype dense_dtype          = KengDenseDtype::Q8_0;
};

struct SectionSpan {
    uint64_t offset = 0;
    uint64_t nbytes = 0;
};

static SectionSpan append_section(std::vector<uint8_t> & payload, const void * data, size_t nbytes) {
    const size_t aligned = (payload.size() + 63u) & ~size_t(63u);
    if (aligned > payload.size()) {
        payload.resize(aligned, 0u);
    }
    SectionSpan sp;
    sp.offset = static_cast<uint64_t>(payload.size());
    sp.nbytes = static_cast<uint64_t>(nbytes);
    payload.resize(payload.size() + nbytes);
    if (nbytes > 0) {
        std::memcpy(payload.data() + sp.offset, data, nbytes);
    }
    return sp;
}

static uint64_t splitmix64(uint64_t & state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static float rand_sym(uint64_t & rng, float scale) {
    const uint32_t u = static_cast<uint32_t>(splitmix64(rng) >> 40);
    return ((static_cast<float>(u) / 16777216.0f) * 2.0f - 1.0f) * scale;
}

static void write_synthetic_keng(const std::filesystem::path & out_path, const KengFixtureSpec & spec) {
    const int n_heads    = (spec.ngram_size - 1) * spec.heads_per_ngram;
    const int embed_dim  = n_heads * spec.head_dim;
    const int total_rows = n_heads * spec.rows_per_head;

    std::vector<uint8_t> payload;
    uint64_t rng = 0x5A12D907ULL;

    // 1. canonical_map: includes ASCII, NFKC-equivalent CJK/Japanese pairs, and dead tokens.
    std::vector<int32_t> canonical_map(static_cast<size_t>(spec.vocab_size), 0);
    canonical_map[0] = 0; // engram_pad_id = 0 must be >= 0
    for (int t = 1; t < spec.vocab_size; ++t) {
        if (t == 1 || t == 2 || t == 3 || (t >= 32000 && t < 32016)) {
            canonical_map[static_cast<size_t>(t)] = DSV41_ENGRAM_DEAD; // punctuation / special / dead
        } else if (t >= 40000 && t < 44000) {
            // Simulate NFKC kana/CJK compatibility folding: paired raw tokens collapse to same canonical ID.
            canonical_map[static_cast<size_t>(t)] = 10000 + ((t - 40000) / 2);
        } else {
            canonical_map[static_cast<size_t>(t)] = t % spec.canonical_vocab_size;
        }
    }
    const SectionSpan sec_canon = append_section(payload, canonical_map.data(), canonical_map.size() * sizeof(int32_t));

    // 2. multipliers, head_vocab_sizes, head_offsets
    std::vector<uint64_t> mults(static_cast<size_t>(spec.ngram_size));
    for (int o = 0; o < spec.ngram_size; ++o) {
        mults[static_cast<size_t>(o)] = 0x9e3779b185ebca87ULL * static_cast<uint64_t>(o + 1) + 1ULL;
    }
    const SectionSpan sec_mult = append_section(payload, mults.data(), mults.size() * sizeof(uint64_t));

    std::vector<uint32_t> hvocab(static_cast<size_t>(n_heads), static_cast<uint32_t>(spec.rows_per_head));
    std::vector<uint32_t> hoff(static_cast<size_t>(n_heads));
    for (int h = 0; h < n_heads; ++h) {
        hoff[static_cast<size_t>(h)] = static_cast<uint32_t>(h * spec.rows_per_head);
    }
    const SectionSpan sec_hvocab = append_section(payload, hvocab.data(), hvocab.size() * sizeof(uint32_t));
    const SectionSpan sec_hoff   = append_section(payload, hoff.data(), hoff.size() * sizeof(uint32_t));

    // 3. shared_table (Q8_0 or F32)
    SectionSpan sec_table{};
    if (spec.table_q8_0) {
        const size_t n_blocks = static_cast<size_t>(total_rows) * static_cast<size_t>(spec.head_dim / KENG_Q8_0_BLOCK_SIZE);
        std::vector<KengBlockQ8_0> tbl(n_blocks);
        const uint16_t d_scales[4] = {
            f32_to_f16_simple(0.015f),
            f32_to_f16_simple(0.025f),
            f32_to_f16_simple(0.035f),
            f32_to_f16_simple(0.020f),
        };
        for (size_t b = 0; b < n_blocks; ++b) {
            tbl[b].d = d_scales[b & 3u];
            const uint64_t w = splitmix64(rng);
            for (int j = 0; j < 32; ++j) {
                const int v = static_cast<int>((w >> ((j & 7) * 8)) & 0x7Fu) - 64;
                tbl[b].qs[j] = static_cast<int8_t>(v);
            }
        }
        sec_table = append_section(payload, tbl.data(), tbl.size() * sizeof(KengBlockQ8_0));
    } else {
        std::vector<float> tbl(static_cast<size_t>(total_rows) * static_cast<size_t>(spec.head_dim));
        for (float & v : tbl) {
            v = rand_sym(rng, 0.5f);
        }
        sec_table = append_section(payload, tbl.data(), tbl.size() * sizeof(float));
    }

    // 4. layers
    struct LayerSpans {
        int         layer_id;
        SectionSpan down_proj;
        SectionSpan up_kv;
        SectionSpan egate;
        SectionSpan alpha;
    };
    std::vector<LayerSpans> lspans;
    lspans.reserve(static_cast<size_t>(spec.n_layers));

    auto pack_dense = [&](int rows, int cols, float scale) -> SectionSpan {
        if (spec.dense_dtype == KengDenseDtype::Q8_0) {
            const size_t nb = static_cast<size_t>(rows) * static_cast<size_t>(cols / KENG_Q8_0_BLOCK_SIZE);
            std::vector<KengBlockQ8_0> mat(nb);
            const uint16_t d_fp16 = f32_to_f16_simple(scale / 64.0f);
            for (size_t b = 0; b < nb; ++b) {
                mat[b].d = d_fp16;
                const uint64_t w = splitmix64(rng);
                for (int j = 0; j < 32; ++j) {
                    const int v = static_cast<int>((w >> ((j & 7) * 8)) & 0x7Fu) - 64;
                    mat[b].qs[j] = static_cast<int8_t>(v);
                }
            }
            return append_section(payload, mat.data(), mat.size() * sizeof(KengBlockQ8_0));
        }
        if (spec.dense_dtype == KengDenseDtype::F16) {
            std::vector<uint16_t> mat(static_cast<size_t>(rows) * static_cast<size_t>(cols));
            for (uint16_t & v : mat) {
                v = f32_to_f16_simple(rand_sym(rng, scale));
            }
            return append_section(payload, mat.data(), mat.size() * sizeof(uint16_t));
        }
        std::vector<float> mat(static_cast<size_t>(rows) * static_cast<size_t>(cols));
        for (float & v : mat) {
            v = rand_sym(rng, scale);
        }
        return append_section(payload, mat.data(), mat.size() * sizeof(float));
    };

    for (int m = 0; m < spec.n_layers; ++m) {
        LayerSpans ls{};
        // Place layer 0 outside [core_start, core_end) and remaining layers inside core.
        ls.layer_id  = (m == 0) ? 0 : (spec.core_start + m - 1);
        ls.down_proj = pack_dense(spec.ple_rank, embed_dim, 0.08f);
        ls.up_kv     = pack_dense((spec.max_passes + 1) * spec.hidden_size, spec.ple_rank, 0.08f);

        std::vector<float> egate(static_cast<size_t>(spec.max_passes) * static_cast<size_t>(spec.hidden_size));
        for (float & v : egate) {
            v = 0.5f + rand_sym(rng, 0.4f);
        }
        ls.egate = append_section(payload, egate.data(), egate.size() * sizeof(float));

        std::vector<float> alpha(static_cast<size_t>(spec.max_passes));
        for (int p = 0; p < spec.max_passes; ++p) {
            alpha[static_cast<size_t>(p)] = 0.25f + 0.1f * static_cast<float>(p);
        }
        ls.alpha = append_section(payload, alpha.data(), alpha.size() * sizeof(float));
        lspans.push_back(ls);
    }

    const auto payload_digest = sha256_bytes(payload.data(), payload.size());
    const std::string payload_hex = sha256_hex(payload_digest);
    const char * dense_str = (spec.dense_dtype == KengDenseDtype::Q8_0) ? "q8_0"
                           : (spec.dense_dtype == KengDenseDtype::F16)  ? "f16"
                                                                        : "f32";

    std::ostringstream js;
    js << "{"
       << "\"mode\":\"qwen4_ple\","
       << "\"hidden_size\":" << spec.hidden_size << ","
       << "\"vocab_size\":" << spec.vocab_size << ","
       << "\"canonical_vocab_size\":" << spec.canonical_vocab_size << ","
       << "\"core_start\":" << spec.core_start << ","
       << "\"core_end\":" << spec.core_end << ","
       << "\"max_passes\":" << spec.max_passes << ","
       << "\"ngram_size\":" << spec.ngram_size << ","
       << "\"heads_per_ngram\":" << spec.heads_per_ngram << ","
       << "\"n_heads\":" << n_heads << ","
       << "\"head_dim\":" << spec.head_dim << ","
       << "\"embed_dim\":" << embed_dim << ","
       << "\"ple_rank\":" << spec.ple_rank << ","
       << "\"total_rows\":" << total_rows << ","
       << "\"engram_pad_id\":0,"
       << "\"mask_dead_tokens\":true,"
       << "\"norm_eps\":1e-5,"
       << "\"table_dtype\":\"" << (spec.table_q8_0 ? "q8_0" : "f32") << "\","
       << "\"dense_dtype\":\"" << dense_str << "\","
       << "\"payload_sha256\":\"" << payload_hex << "\","
       << "\"sections\":{"
       << "\"canonical_map\":{\"offset\":" << sec_canon.offset << ",\"nbytes\":" << sec_canon.nbytes << "},"
       << "\"shared_multipliers\":{\"offset\":" << sec_mult.offset << ",\"nbytes\":" << sec_mult.nbytes << "},"
       << "\"shared_head_vocab_sizes\":{\"offset\":" << sec_hvocab.offset << ",\"nbytes\":" << sec_hvocab.nbytes << "},"
       << "\"shared_head_offsets\":{\"offset\":" << sec_hoff.offset << ",\"nbytes\":" << sec_hoff.nbytes << "},"
       << "\"shared_table\":{\"offset\":" << sec_table.offset << ",\"nbytes\":" << sec_table.nbytes << "},"
       << "\"layers\":[";
    for (size_t i = 0; i < lspans.size(); ++i) {
        if (i > 0) js << ",";
        js << "{"
           << "\"layer_id\":" << lspans[i].layer_id << ","
           << "\"down_proj\":{\"offset\":" << lspans[i].down_proj.offset << ",\"nbytes\":" << lspans[i].down_proj.nbytes << "},"
           << "\"up_kv\":{\"offset\":" << lspans[i].up_kv.offset << ",\"nbytes\":" << lspans[i].up_kv.nbytes << "},"
           << "\"egate\":{\"offset\":" << lspans[i].egate.offset << ",\"nbytes\":" << lspans[i].egate.nbytes << "},"
           << "\"alpha_engram\":{\"offset\":" << lspans[i].alpha.offset << ",\"nbytes\":" << lspans[i].alpha.nbytes << "}"
           << "}";
    }
    js << "]}}";
    const std::string hdr_str = js.str();

    const uint64_t hdr_off     = sizeof(KengPreambleV1);
    const uint64_t hdr_len     = static_cast<uint64_t>(hdr_str.size());
    const uint64_t payload_off = (hdr_off + hdr_len + 63u) & ~uint64_t(63u);

    KengPreambleV1 pre{};
    std::memcpy(pre.magic, "KENG", 4);
    pre.version = KENG_VERSION;
    pre.flags   = KENG_FLAG_MASK_DEAD | KENG_FLAG_HEADER_AUTHENTICATED |
                  (spec.table_q8_0 ? KENG_FLAG_TABLE_Q8_0 : 0u) |
                  (spec.dense_dtype == KengDenseDtype::Q8_0 ? KENG_FLAG_DENSE_Q8_0
                   : (spec.dense_dtype == KengDenseDtype::F16 ? KENG_FLAG_DENSE_F16 : 0u));
    pre.alignment       = 64u;
    pre.header_json_off = hdr_off;
    pre.header_json_len = hdr_len;
    pre.payload_off     = payload_off;
    pre.payload_len     = static_cast<uint64_t>(payload.size());
    std::memset(pre.payload_sha256_16, 0, sizeof(pre.payload_sha256_16));

    kyanite::sha256::Sha256 h_full;
    h_full.update(reinterpret_cast<const uint8_t *>(&pre), sizeof(pre));
    h_full.update(reinterpret_cast<const uint8_t *>(hdr_str.data()), hdr_str.size());
    h_full.update(payload.data(), payload.size());
    const auto full_digest = h_full.finalize();
    std::memcpy(pre.payload_sha256_16, full_digest.data(), 16);

    std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char *>(&pre), sizeof(pre));
    ofs.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
    const size_t pad_bytes = static_cast<size_t>(payload_off - (hdr_off + hdr_len));
    if (pad_bytes > 0) {
        std::vector<char> zeros(pad_bytes, 0);
        ofs.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
    }
    ofs.write(reinterpret_cast<const char *>(payload.data()), static_cast<std::streamsize>(payload.size()));
    ofs.flush();
}

// Build a deterministic CJK/Japanese multilingual prompt token sequence with:
// - high-ID Kanji/Hiragana/Katakana/Hanzi tokens,
// - NFKC-equivalent raw token pairs [40000..43999] mapping to shared canonical IDs,
// - high-frequency Japanese particles & Chinese function tokens creating cross-token n-gram dedup,
// - dead/punctuation tokens [32000..32015].
static std::vector<int32_t> make_cjk_japanese_tokens(int64_t n_tokens) {
    static constexpr int32_t kJaParticles[] = { 40000, 40001, 40002, 40003, 40004, 40005, 40006, 40007 };
    static constexpr int32_t kZhCommon[]    = { 41000, 41001, 41002, 41003, 45123, 46201, 47981, 48302 };
    static constexpr int32_t kKanjiPhrases[][4] = {
        { 40010, 40012, 40000, 51200 }, // repeated JA 4-gram A
        { 40011, 40013, 40001, 51200 }, // NFKC-equivalent raw IDs -> identical canonical 4-gram A!
        { 41000, 52010, 41002, 52011 }, // repeated ZH 4-gram B
        { 53100, 32004, 40002, 53101 }, // contains dead punctuation token 32004
    };
    std::vector<int32_t> out;
    out.reserve(static_cast<size_t>(n_tokens));
    for (int64_t i = 0; i < n_tokens; ) {
        const int64_t block = (i / 4) % 6;
        if (block < 4) {
            for (int k = 0; k < 4 && i < n_tokens; ++k, ++i) {
                out.push_back(kKanjiPhrases[block][k]);
            }
        } else if (block == 4) {
            for (int k = 0; k < 4 && i < n_tokens; ++k, ++i) {
                out.push_back(kJaParticles[(i + k) & 7]);
            }
        } else {
            for (int k = 0; k < 4 && i < n_tokens; ++k, ++i) {
                out.push_back(kZhCommon[(i + k) & 7]);
            }
        }
    }
    return out;
}

static void test_epoch_dedup_indexer_and_wrap(test_state & st) {
    EpochDedupIndexer idx;
    const int64_t total_rows = 4096;

    // 1. Out-of-bounds rows fail closed.
    const int32_t bad_neg[2] = { 10, -1 };
    CHECK(!idx.index_batch(bad_neg, 2, total_rows));
    const int32_t bad_hi[2] = { 10, 4096 };
    CHECK(!idx.index_batch(bad_hi, 2, total_rows));
    CHECK(!idx.index_batch(nullptr, 2, total_rows));

    // 2. Exact deduplication and first-seen ordering across duplicates ({42, 7, 100, 999, 0, 4095} = 6 unique).
    const int32_t ids1[10] = { 42, 7, 42, 100, 7, 42, 999, 100, 0, 4095 };
    CHECK(idx.index_batch(ids1, 10, total_rows));
    CHECK(idx.cur_epoch >= 1u);
    CHECK(idx.unique_rows.size() == 6u);
    CHECK(idx.last_total_lookups == 10u);
    CHECK(idx.last_unique_lookups == 6u);
    for (size_t i = 0; i < 10; ++i) {
        CHECK(idx.scatter_idx[i] < idx.unique_rows.size());
        CHECK(idx.unique_rows[idx.scatter_idx[i]] == ids1[i]);
    }

    // 3. Monotonic epoch bump without stale hits on overlapping/disjoint sets.
    const uint32_t ep_before = idx.cur_epoch;
    const int32_t ids2[4] = { 42, 42, 7, 7 };
    CHECK(idx.index_batch(ids2, 4, total_rows));
    CHECK(idx.cur_epoch == ep_before + 1u);
    CHECK(idx.unique_rows.size() == 2u);
    CHECK(idx.unique_rows[0] == 42 && idx.unique_rows[1] == 7);
    for (size_t i = 0; i < 4; ++i) {
        CHECK(idx.unique_rows[idx.scatter_idx[i]] == ids2[i]);
    }

    // 4. Explicit uint32_t wrap-around reset: 0xFFFFFFFE -> 0xFFFFFFFF -> wrap(0 -> 1) -> 2.
    idx.cur_epoch   = std::numeric_limits<uint32_t>::max() - 1u;
    const uint64_t wraps_before = idx.epoch_wraps;
    CHECK(idx.index_batch(ids1, 10, total_rows));
    CHECK(idx.cur_epoch == std::numeric_limits<uint32_t>::max());
    CHECK(idx.epoch_wraps == wraps_before);
    CHECK(idx.unique_rows.size() == 6u);

    // Next call wraps uint32_t to 0, resets epoch_stamp, and lands on cur_epoch == 1.
    CHECK(idx.index_batch(ids1, 10, total_rows));
    CHECK(idx.cur_epoch == 1u);
    CHECK(idx.epoch_wraps == wraps_before + 1u);
    CHECK(idx.unique_rows.size() == 6u);
    for (size_t i = 0; i < 10; ++i) {
        CHECK(idx.unique_rows[idx.scatter_idx[i]] == ids1[i]);
    }

    // Subsequent call advances cleanly to cur_epoch == 2 with zero stale aliasing.
    CHECK(idx.index_batch(ids2, 4, total_rows));
    CHECK(idx.cur_epoch == 2u);
    CHECK(idx.unique_rows.size() == 2u);
    for (size_t i = 0; i < 4; ++i) {
        CHECK(idx.unique_rows[idx.scatter_idx[i]] == ids2[i]);
    }
}

struct ParitySummary {
    float  max_abs_diff        = 0.0f;
    float  max_top1_logit_diff = 0.0f;
    int    top1_matches        = 0;
    int    top1_total          = 0;
    size_t total_lookups       = 0;
    size_t unique_lookups      = 0;
};

// Verify 0 bit-diff and CJK/Japanese top-1 residual parity between batched prepare_batch
// and unbatched token-by-token reference across all hooked layers and passes.
static ParitySummary run_parity_and_cjk_test(
    test_state &            st,
    const EngramV2Runtime & rt,
    const std::vector<int32_t> & tokens,
    bool                    outer_pass0_only
) {
    const int64_t nt = static_cast<int64_t>(tokens.size());
    std::vector<int32_t> pos(static_cast<size_t>(nt));
    std::vector<int32_t> seq(static_cast<size_t>(nt), 0);
    for (int64_t i = 0; i < nt; ++i) {
        pos[static_cast<size_t>(i)] = static_cast<int32_t>(i);
    }

    // 1. Batched path (MO-07 epoch dedup + tiled projection)
    rt.history.reset_all();
    PassKVCache batch_cache;
    rt.prepare_batch(tokens.data(), nt, pos.data(), seq.data(), nullptr,
                     batch_cache, /*use_history=*/true, outer_pass0_only);

    // Direct unbatched gather check against batched gather on identical hash_ids
    std::vector<float> unbatched_emb(static_cast<size_t>(nt) * static_cast<size_t>(rt.embed_dim), 0.0f);
    rt.gather_shared_table(batch_cache.hash_ids.data(), nt, unbatched_emb.data());
    CHECK(std::memcmp(unbatched_emb.data(), batch_cache.shared_emb.data(),
                      unbatched_emb.size() * sizeof(float)) == 0);

    // 2. Unbatched token-by-token reference (n_tokens == 1 per token with TokenHistoryCache)
    rt.history.reset_all();
    const size_t n_layers = rt.layers.size();
    std::vector<std::vector<float>> ref_keys(n_layers);
    std::vector<std::vector<float>> ref_val(n_layers);
    for (size_t m = 0; m < n_layers; ++m) {
        const int eff_hc = rt.effective_pass_count(m, outer_pass0_only);
        ref_keys[m].resize(static_cast<size_t>(eff_hc) * static_cast<size_t>(nt) * static_cast<size_t>(rt.hidden_size));
        ref_val[m].resize(static_cast<size_t>(nt) * static_cast<size_t>(rt.hidden_size));
    }

    PassKVCache tok_cache;
    for (int64_t t = 0; t < nt; ++t) {
        rt.prepare_batch(&tokens[static_cast<size_t>(t)], 1,
                         &pos[static_cast<size_t>(t)], &seq[static_cast<size_t>(t)], nullptr,
                         tok_cache, /*use_history=*/true, outer_pass0_only);
        CHECK(tok_cache.is_dead[0] == batch_cache.is_dead[static_cast<size_t>(t)]);
        CHECK(std::memcmp(
            tok_cache.shared_emb.data(),
            batch_cache.shared_emb.data() + static_cast<size_t>(t) * static_cast<size_t>(rt.embed_dim),
            static_cast<size_t>(rt.embed_dim) * sizeof(float)) == 0);

        for (size_t m = 0; m < n_layers; ++m) {
            const int eff_hc = rt.effective_pass_count(m, outer_pass0_only);
            const size_t h_bytes = static_cast<size_t>(rt.hidden_size) * sizeof(float);
            for (int slot = 0; slot < eff_hc; ++slot) {
                std::memcpy(
                    ref_keys[m].data() + (static_cast<size_t>(slot) * static_cast<size_t>(nt) + static_cast<size_t>(t)) * static_cast<size_t>(rt.hidden_size),
                    tok_cache.layers[m].keys.data() + static_cast<size_t>(slot) * static_cast<size_t>(rt.hidden_size),
                    h_bytes);
            }
            std::memcpy(
                ref_val[m].data() + static_cast<size_t>(t) * static_cast<size_t>(rt.hidden_size),
                tok_cache.layers[m].value.data(),
                h_bytes);
        }
    }

    ParitySummary summary{};
    summary.total_lookups  = static_cast<size_t>(batch_cache.dedup.last_total_lookups);
    summary.unique_lookups = static_cast<size_t>(batch_cache.dedup.last_unique_lookups);
    CHECK(summary.total_lookups == static_cast<size_t>(nt) * static_cast<size_t>(rt.n_heads));
    CHECK(summary.unique_lookups > 0u && summary.unique_lookups < summary.total_lookups);

    // Check bit-exact keys & value across every layer
    for (size_t m = 0; m < n_layers; ++m) {
        CHECK(batch_cache.layers[m].keys.size() == ref_keys[m].size());
        CHECK(batch_cache.layers[m].value.size() == ref_val[m].size());
        CHECK(std::memcmp(batch_cache.layers[m].keys.data(), ref_keys[m].data(),
                          ref_keys[m].size() * sizeof(float)) == 0);
        CHECK(std::memcmp(batch_cache.layers[m].value.data(), ref_val[m].data(),
                          ref_val[m].size() * sizeof(float)) == 0);
    }

    // 3. Apply all hooked layers & passes onto hidden states and check top-1 residual parity!
    uint64_t rng = 0xC1CAFEULL;
    std::vector<float> h_batch(static_cast<size_t>(nt) * static_cast<size_t>(rt.hidden_size));
    for (float & v : h_batch) {
        v = rand_sym(rng, 1.0f);
    }
    std::vector<float> h_ref = h_batch;

    PassKVCache ref_cache;
    ref_cache.n_tokens = nt;
    ref_cache.is_dead  = batch_cache.is_dead;
    ref_cache.layers.resize(n_layers);
    for (size_t m = 0; m < n_layers; ++m) {
        ref_cache.layers[m].layer_id = rt.layers[m].layer_id;
        ref_cache.layers[m].keys     = ref_keys[m];
        ref_cache.layers[m].value    = ref_val[m];
    }

    std::vector<float> tmp_b(h_batch.size());
    std::vector<float> tmp_r(h_ref.size());
    for (size_t m = 0; m < n_layers; ++m) {
        const int eff_hc = rt.effective_pass_count(m, outer_pass0_only);
        for (int p = 0; p < eff_hc; ++p) {
            rt.apply_layer_cpu(rt.layers[m].layer_id, p, h_batch.data(), tmp_b.data(), batch_cache);
            rt.apply_layer_cpu(rt.layers[m].layer_id, p, h_ref.data(),   tmp_r.data(), ref_cache);
            h_batch.swap(tmp_b);
            h_ref.swap(tmp_r);
        }
    }

    for (size_t i = 0; i < h_batch.size(); ++i) {
        const float d = std::fabs(h_batch[i] - h_ref[i]);
        if (d > summary.max_abs_diff) {
            summary.max_abs_diff = d;
        }
    }
    CHECK(summary.max_abs_diff == 0.0f);
    CHECK(std::memcmp(h_batch.data(), h_ref.data(), h_batch.size() * sizeof(float)) == 0);

    // Synthetic LM-head top-1 parity across all CJK/Japanese positions
    constexpr int kProbeVocab = 128;
    std::vector<float> lm_head(static_cast<size_t>(kProbeVocab) * static_cast<size_t>(rt.hidden_size));
    for (float & v : lm_head) {
        v = rand_sym(rng, 0.2f);
    }
    summary.top1_total   = static_cast<int>(nt);
    summary.top1_matches = 0;
    for (int64_t t = 0; t < nt; ++t) {
        const float * hb = h_batch.data() + static_cast<size_t>(t) * static_cast<size_t>(rt.hidden_size);
        const float * hr = h_ref.data()   + static_cast<size_t>(t) * static_cast<size_t>(rt.hidden_size);
        int   best_b = -1, best_r = -1;
        float max_b  = -1e30f, max_r = -1e30f;
        for (int v = 0; v < kProbeVocab; ++v) {
            const float * w = lm_head.data() + static_cast<size_t>(v) * static_cast<size_t>(rt.hidden_size);
            const float lb = detail::dot_f32_f32(w, hb, rt.hidden_size);
            const float lr = detail::dot_f32_f32(w, hr, rt.hidden_size);
            if (lb > max_b) { max_b = lb; best_b = v; }
            if (lr > max_r) { max_r = lr; best_r = v; }
        }
        if (best_b == best_r) {
            ++summary.top1_matches;
        }
        const float ld = std::fabs(max_b - max_r);
        if (ld > summary.max_top1_logit_diff) {
            summary.max_top1_logit_diff = ld;
        }
    }
    CHECK(summary.top1_matches == summary.top1_total);
    CHECK(summary.max_top1_logit_diff == 0.0f);
    return summary;
}

static void run_benchmark_and_write_receipt(test_state & st, const std::string & json_path) {
    KengFixtureSpec spec;
    spec.hidden_size   = 2048;
    spec.vocab_size    = 65536;
    spec.max_passes    = 3;
    spec.ngram_size    = 4;
    spec.heads_per_ngram = 8;
    spec.head_dim      = 64;
    spec.ple_rank      = 128;
    spec.n_layers      = 4;
    spec.rows_per_head = 8192; // 24 * 8192 = 196,608 Q8_0 rows (~13.4 MB table)
    spec.table_q8_0    = true;
    spec.dense_dtype   = KengDenseDtype::Q8_0;

    const auto tmp_path = std::filesystem::temp_directory_path() / "sandrune_mo07_bench_v1.keng";
    ScopedTempFile guard(tmp_path);
    write_synthetic_keng(tmp_path, spec);
    auto rt = EngramV2Runtime::load_file(tmp_path.string(), /*verify_sha256=*/true);

    constexpr int64_t kBatchTokens = 256;
    const auto tokens = make_cjk_japanese_tokens(kBatchTokens);
    std::vector<int32_t> pos(static_cast<size_t>(kBatchTokens));
    std::vector<int32_t> seq(static_cast<size_t>(kBatchTokens), 0);
    for (int64_t i = 0; i < kBatchTokens; ++i) {
        pos[static_cast<size_t>(i)] = static_cast<int32_t>(i);
    }

    // 1. Exact parity & CJK/Japanese top-1 residual check on production-scale fixture
    const ParitySummary parity = run_parity_and_cjk_test(st, *rt, tokens, /*outer_pass0_only=*/true);

    // 2. Timed benchmark: batched prepare_batch (full hash + epoch-dedup gather + 4-layer Q8_0 proj)
    PassKVCache batch_cache;
    for (int w = 0; w < 5; ++w) {
        rt->prepare_batch(tokens.data(), kBatchTokens, pos.data(), seq.data(), nullptr,
                          batch_cache, /*use_history=*/false, /*outer_pass0_only=*/true);
    }

    constexpr int kBenchReps = 20;
    const auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < kBenchReps; ++r) {
        rt->prepare_batch(tokens.data(), kBatchTokens, pos.data(), seq.data(), nullptr,
                          batch_cache, /*use_history=*/false, /*outer_pass0_only=*/true);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double batch_total_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    const double batch_us_per_tok = batch_total_us / static_cast<double>(kBenchReps * kBatchTokens);
    const double batch_ms_per_tok = batch_us_per_tok / 1000.0;

    // 3. Timed benchmark: gather-only (batched epoch-dedup vs unbatched gather_shared_table)
    std::vector<float> emb_b(static_cast<size_t>(kBatchTokens) * static_cast<size_t>(rt->embed_dim));
    std::vector<float> emb_u(static_cast<size_t>(kBatchTokens) * static_cast<size_t>(rt->embed_dim));
    EpochDedupIndexer dedup;
    rt->gather_shared_table_batched(batch_cache.hash_ids.data(), kBatchTokens, emb_b.data(), dedup);
    rt->gather_shared_table(batch_cache.hash_ids.data(), kBatchTokens, emb_u.data());
    CHECK(std::memcmp(emb_b.data(), emb_u.data(), emb_b.size() * sizeof(float)) == 0);

    constexpr int kGatherReps = 40;
    const auto g0 = std::chrono::steady_clock::now();
    for (int r = 0; r < kGatherReps; ++r) {
        rt->gather_shared_table_batched(batch_cache.hash_ids.data(), kBatchTokens, emb_b.data(), dedup);
    }
    const auto g1 = std::chrono::steady_clock::now();
    const double gather_batch_us_tok =
        std::chrono::duration<double, std::micro>(g1 - g0).count() / static_cast<double>(kGatherReps * kBatchTokens);

    const auto gu0 = std::chrono::steady_clock::now();
    for (int r = 0; r < kGatherReps; ++r) {
        rt->gather_shared_table(batch_cache.hash_ids.data(), kBatchTokens, emb_u.data());
    }
    const auto gu1 = std::chrono::steady_clock::now();
    const double gather_unbatched_us_tok =
        std::chrono::duration<double, std::micro>(gu1 - gu0).count() / static_cast<double>(kGatherReps * kBatchTokens);

    // 4. Timed benchmark: unbatched token-by-token prepare_batch(n_tokens=1) in-process reference
    PassKVCache tok_cache;
    constexpr int kRefReps = 3;
    const auto u0 = std::chrono::steady_clock::now();
    for (int r = 0; r < kRefReps; ++r) {
        for (int64_t i = 0; i < kBatchTokens; ++i) {
            rt->prepare_batch(&tokens[static_cast<size_t>(i)], 1,
                              &pos[static_cast<size_t>(i)], &seq[static_cast<size_t>(i)], nullptr,
                              tok_cache, /*use_history=*/false, /*outer_pass0_only=*/true);
        }
    }
    const auto u1 = std::chrono::steady_clock::now();
    const double ref_us_per_tok =
        std::chrono::duration<double, std::micro>(u1 - u0).count() / static_cast<double>(kRefReps * kBatchTokens);
    const double ref_ms_per_tok = ref_us_per_tok / 1000.0;

    constexpr double kBaselineUnbatchedMsTok = 129.7; // arxiv:2612.38926 / MO-07 unbatched baseline
    const double speedup_vs_baseline = kBaselineUnbatchedMsTok / batch_ms_per_tok;
    const double speedup_vs_inproc   = ref_us_per_tok / batch_us_per_tok;
    const double gather_speedup      = gather_unbatched_us_tok / gather_batch_us_tok;

    CHECK(batch_ms_per_tok < 0.7);
    CHECK(speedup_vs_baseline >= 185.0);
    CHECK(speedup_vs_baseline >= 100.0);
    CHECK(parity.max_abs_diff == 0.0f);

    std::printf(
        "MO-07 bench (H=%d, L=%d, rows=%lld, B=%lld): batched=%.3f us/tok (%.5f ms/tok), "
        "inproc_unbatched=%.3f us/tok (%.2fx), baseline_129.7ms=%.1fx, "
        "gather_batched=%.3f us/tok vs gather_unbatched=%.3f us/tok (%.2fx), "
        "unique=%zu/%zu, max_abs_diff=%.1f, cjk_top1=%d/%d\n",
        spec.hidden_size, spec.n_layers, (long long) rt->total_rows, (long long) kBatchTokens,
        batch_us_per_tok, batch_ms_per_tok,
        ref_us_per_tok, speedup_vs_inproc,
        speedup_vs_baseline,
        gather_batch_us_tok, gather_unbatched_us_tok, gather_speedup,
        parity.unique_lookups, parity.total_lookups,
        parity.max_abs_diff, parity.top1_matches, parity.top1_total);

    std::ofstream ofs(json_path, std::ios::trunc);
    CHECK(ofs.good());
    ofs << std::fixed << std::setprecision(6)
        << "{\n"
        << "  \"schema\": \"sandrune.mo07_keng_batch_receipt.v1\",\n"
        << "  \"lever\": \"MO-07\",\n"
        << "  \"paper\": \"arxiv:2612.38926\",\n"
        << "  \"implementation\": \"src/models/kyanite_engram_v2.hpp\",\n"
        << "  \"test_binary\": \"tests/test-keng-batch-lookup.cpp\",\n"
        << "  \"fixture\": {\n"
        << "    \"hidden_size\": " << spec.hidden_size << ",\n"
        << "    \"n_layers\": " << spec.n_layers << ",\n"
        << "    \"max_passes\": " << spec.max_passes << ",\n"
        << "    \"n_heads\": " << rt->n_heads << ",\n"
        << "    \"head_dim\": " << spec.head_dim << ",\n"
        << "    \"embed_dim\": " << rt->embed_dim << ",\n"
        << "    \"ple_rank\": " << spec.ple_rank << ",\n"
        << "    \"total_rows\": " << rt->total_rows << ",\n"
        << "    \"table_dtype\": \"q8_0\",\n"
        << "    \"dense_dtype\": \"q8_0\",\n"
        << "    \"batch_tokens\": " << kBatchTokens << "\n"
        << "  },\n"
        << "  \"dedup\": {\n"
        << "    \"algorithm\": \"O(1) flat uint32_t epoch_stamp with monotonic cur_epoch++ and wrap reset\",\n"
        << "    \"total_lookups\": " << parity.total_lookups << ",\n"
        << "    \"unique_lookups\": " << parity.unique_lookups << ",\n"
        << "    \"dedup_hit_ratio\": "
        << (1.0 - static_cast<double>(parity.unique_lookups) / static_cast<double>(parity.total_lookups)) << "\n"
        << "  },\n"
        << "  \"metrics\": {\n"
        << "    \"baseline_unbatched_ms_per_tok\": " << kBaselineUnbatchedMsTok << ",\n"
        << "    \"inproc_unbatched_us_per_tok\": " << ref_us_per_tok << ",\n"
        << "    \"inproc_unbatched_ms_per_tok\": " << ref_ms_per_tok << ",\n"
        << "    \"batched_us_per_tok\": " << batch_us_per_tok << ",\n"
        << "    \"batched_ms_per_tok\": " << batch_ms_per_tok << ",\n"
        << "    \"gather_batched_us_per_tok\": " << gather_batch_us_tok << ",\n"
        << "    \"gather_unbatched_us_per_tok\": " << gather_unbatched_us_tok << ",\n"
        << "    \"speedup_vs_129_7ms_baseline\": " << speedup_vs_baseline << ",\n"
        << "    \"speedup_vs_inproc_unbatched\": " << speedup_vs_inproc << ",\n"
        << "    \"gather_speedup\": " << gather_speedup << ",\n"
        << "    \"max_abs_diff\": " << parity.max_abs_diff << ",\n"
        << "    \"bit_exact_zero_diff\": " << (parity.max_abs_diff == 0.0f ? "true" : "false") << "\n"
        << "  },\n"
        << "  \"multilingual_cjk_japanese_parity\": {\n"
        << "    \"tokens_tested\": " << parity.top1_total << ",\n"
        << "    \"top1_matches\": " << parity.top1_matches << ",\n"
        << "    \"top1_parity_pct\": " << (100.0 * static_cast<double>(parity.top1_matches) / static_cast<double>(parity.top1_total)) << ",\n"
        << "    \"max_top1_logit_diff\": " << parity.max_top1_logit_diff << "\n"
        << "  },\n"
        << "  \"gates\": {\n"
        << "    \"under_0_7_ms_per_tok\": " << (batch_ms_per_tok < 0.7 ? "true" : "false") << ",\n"
        << "    \"speedup_ge_100x\": " << (speedup_vs_baseline >= 100.0 ? "true" : "false") << ",\n"
        << "    \"speedup_ge_185x\": " << (speedup_vs_baseline >= 185.0 ? "true" : "false") << ",\n"
        << "    \"zero_bit_diff\": " << (parity.max_abs_diff == 0.0f ? "true" : "false") << ",\n"
        << "    \"cjk_top1_100pct\": " << (parity.top1_matches == parity.top1_total ? "true" : "false") << "\n"
        << "  }\n"
        << "}\n";
    ofs.flush();
}

} // namespace

int main(int argc, char ** argv) {
    test_state st{};

    // 1. O(1) flat epoch-stamped dedup indexer & uint32_t wrap-around invariants
    test_epoch_dedup_indexer_and_wrap(st);

    // 2. Full parity + CJK/Japanese multilingual top-1 residual parity across all dense/table dtypes
    const auto cjk_tokens = make_cjk_japanese_tokens(128);
    {
        KengFixtureSpec q8_spec;
        q8_spec.table_q8_0  = true;
        q8_spec.dense_dtype = KengDenseDtype::Q8_0;
        const auto p = std::filesystem::temp_directory_path() / "sandrune_mo07_q8_test.keng";
        ScopedTempFile guard(p);
        write_synthetic_keng(p, q8_spec);
        auto rt = EngramV2Runtime::load_file(p.string(), /*verify_sha256=*/true);
        run_parity_and_cjk_test(st, *rt, cjk_tokens, /*outer_pass0_only=*/false);
        run_parity_and_cjk_test(st, *rt, cjk_tokens, /*outer_pass0_only=*/true);
    }
    {
        KengFixtureSpec f16_spec;
        f16_spec.table_q8_0  = true;
        f16_spec.dense_dtype = KengDenseDtype::F16;
        f16_spec.rows_per_head = 512;
        const auto p = std::filesystem::temp_directory_path() / "sandrune_mo07_f16_test.keng";
        ScopedTempFile guard(p);
        write_synthetic_keng(p, f16_spec);
        auto rt = EngramV2Runtime::load_file(p.string(), /*verify_sha256=*/true);
        run_parity_and_cjk_test(st, *rt, cjk_tokens, /*outer_pass0_only=*/true);
    }
    {
        KengFixtureSpec f32_spec;
        f32_spec.table_q8_0  = false;
        f32_spec.dense_dtype = KengDenseDtype::F32;
        f32_spec.rows_per_head = 512;
        const auto p = std::filesystem::temp_directory_path() / "sandrune_mo07_f32_test.keng";
        ScopedTempFile guard(p);
        write_synthetic_keng(p, f32_spec);
        auto rt = EngramV2Runtime::load_file(p.string(), /*verify_sha256=*/true);
        run_parity_and_cjk_test(st, *rt, cjk_tokens, /*outer_pass0_only=*/false);
    }

    // 3. Optional production-scale Release benchmark & JSON receipt emission
    if (argc >= 3 && std::strcmp(argv[1], "--bench-json") == 0) {
        run_benchmark_and_write_receipt(st, argv[2]);
    }

    if (st.failures != 0) {
        std::fprintf(stderr, "FAILED: %d / %d checks failed\n", st.failures, st.checks);
        return 1;
    }
    std::printf("PASSED: %d / %d checks\n", st.checks, st.checks);
    return 0;
}
