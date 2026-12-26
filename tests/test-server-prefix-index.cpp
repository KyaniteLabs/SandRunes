#include "testing.h"

#include "server-prefix-index.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

using idx_t = server_prefix_index;

struct temp_dir {
    std::filesystem::path path;

    explicit temp_dir(const std::string & tag) {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = std::filesystem::temp_directory_path() /
               ("sandrune-sv06-test-" + tag + "-" + std::to_string(stamp));
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
        std::filesystem::create_directories(path, ec);
    }

    ~temp_dir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

idx_t::fingerprint make_fp(
        const std::string & model,
        const std::string & kv_policy,
        const std::string & rope) {
    idx_t::fingerprint fp;
    fp.model     = idx_t::hash_string(model);
    fp.kv_policy = idx_t::hash_string(kv_policy);
    fp.rope      = idx_t::hash_string(rope);
    return fp;
}

idx_t::entry make_entry(
        const idx_t::fingerprint & fp,
        const std::vector<int32_t> & tokens,
        const std::string & slot_filename,
        uint64_t byte_size,
        uint64_t hit_count = 0) {
    idx_t::entry e;
    e.key_fp            = fp;
    e.prefix_token_hash = idx_t::hash_tokens(tokens);
    e.prefix_len        = static_cast<uint64_t>(tokens.size());
    e.slot_filename     = slot_filename;
    e.byte_size         = byte_size;
    e.hit_count         = hit_count;
    return e;
}

idx_t::verify_prefix_fn make_store_verifier(
        const std::unordered_map<std::string, std::vector<int32_t>> & backing_tokens) {
    return [&backing_tokens](const idx_t::entry & cand, const int32_t * query_tokens, size_t query_len) {
        const auto it = backing_tokens.find(cand.slot_filename);
        if (it == backing_tokens.end()) {
            return false;
        }
        const auto & stored = it->second;
        if (stored.size() != cand.prefix_len || query_len < cand.prefix_len) {
            return false;
        }
        return std::equal(stored.begin(), stored.end(), query_tokens);
    };
}

std::vector<uint8_t> read_raw(const std::filesystem::path & p) {
    std::ifstream in(p, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

void write_raw(const std::filesystem::path & p, const std::vector<uint8_t> & data) {
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char *>(data.data()), static_cast<std::streamsize>(data.size()));
}

void test_sha256_vectors(testing & t) {
    const auto h_empty = idx_t::hash_to_hex(idx_t::hash_string(""));
    t.assert_equal("sha256 empty vector",
            std::string("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
            h_empty);

    const auto h_abc = idx_t::hash_to_hex(idx_t::hash_string("abc"));
    t.assert_equal("sha256 abc vector",
            std::string("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
            h_abc);

    const std::string long_msg(64, 'a');
    const auto h_long = idx_t::hash_to_hex(idx_t::hash_string(long_msg));
    t.assert_equal("sha256 64-byte block vector",
            std::string("ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb"),
            h_long);
}

void test_fingerprint_isolation_and_verify_hook(testing & t) {
    idx_t index(0);
    std::unordered_map<std::string, std::vector<int32_t>> backing;

    const auto fp_base      = make_fp("model-a", "kv-f16", "rope-default");
    const auto fp_diff_mod  = make_fp("model-b", "kv-f16", "rope-default");
    const auto fp_diff_kv   = make_fp("model-a", "kv-q8_0", "rope-default");
    const auto fp_diff_rope = make_fp("model-a", "kv-f16", "rope-yarn-4x");

    const std::vector<int32_t> tokens = { 1, 10, 20, 30, 40, 50 };
    backing["base.slot"] = tokens;

    const auto ins = index.insert(make_entry(fp_base, tokens, "base.slot", 1024));
    t.assert_true("base entry inserted", ins.inserted && ins.code == idx_t::status::ok);

    const auto verifier = make_store_verifier(backing);
    idx_t::entry hit;

    // Empty verifier hook must fail closed.
    t.assert_equal("lookup_exact rejects null verifier",
            static_cast<int>(idx_t::status::invalid_entry),
            static_cast<int>(index.lookup_exact(
                    fp_base, idx_t::hash_tokens(tokens), tokens.size(),
                    tokens.data(), tokens.size(), {}, hit)));
    t.assert_equal("lookup_longest rejects null verifier",
            static_cast<int>(idx_t::status::invalid_entry),
            static_cast<int>(index.lookup_longest(fp_base, tokens, {}, hit)));

    // Exact mismatch on each fingerprint axis must miss.
    t.assert_equal("model mismatch misses exact",
            static_cast<int>(idx_t::status::not_found),
            static_cast<int>(index.lookup_exact(
                    fp_diff_mod, idx_t::hash_tokens(tokens), tokens.size(),
                    tokens.data(), tokens.size(), verifier, hit)));
    t.assert_equal("kv policy mismatch misses exact",
            static_cast<int>(idx_t::status::not_found),
            static_cast<int>(index.lookup_exact(
                    fp_diff_kv, idx_t::hash_tokens(tokens), tokens.size(),
                    tokens.data(), tokens.size(), verifier, hit)));
    t.assert_equal("rope mismatch misses exact",
            static_cast<int>(idx_t::status::not_found),
            static_cast<int>(index.lookup_exact(
                    fp_diff_rope, idx_t::hash_tokens(tokens), tokens.size(),
                    tokens.data(), tokens.size(), verifier, hit)));

    // Longest lookup mismatch on each fingerprint axis must miss.
    t.assert_equal("model mismatch misses longest",
            static_cast<int>(idx_t::status::not_found),
            static_cast<int>(index.lookup_longest(fp_diff_mod, tokens, verifier, hit)));
    t.assert_equal("kv policy mismatch misses longest",
            static_cast<int>(idx_t::status::not_found),
            static_cast<int>(index.lookup_longest(fp_diff_kv, tokens, verifier, hit)));
    t.assert_equal("rope mismatch misses longest",
            static_cast<int>(idx_t::status::not_found),
            static_cast<int>(index.lookup_longest(fp_diff_rope, tokens, verifier, hit)));

    // Backing token mismatch must be rejected by the verification hook.
    backing["base.slot"] = { 1, 10, 20, 999, 40, 50 };
    t.assert_equal("verify hook rejects mismatched backing tokens",
            static_cast<int>(idx_t::status::not_found),
            static_cast<int>(index.lookup_longest(fp_base, tokens, verifier, hit)));
    t.assert_equal("rejected hit does not increment hit_count",
            uint64_t(0), index.entries()[0].hit_count);

    // Restoring exact backing tokens succeeds and updates metadata.
    backing["base.slot"] = tokens;
    t.assert_equal("matching fingerprint and hook hits",
            static_cast<int>(idx_t::status::ok),
            static_cast<int>(index.lookup_longest(fp_base, tokens, verifier, hit)));
    t.assert_equal("hit returns slot filename", std::string("base.slot"), hit.slot_filename);
    t.assert_equal("hit increments hit_count", uint64_t(1), hit.hit_count);
}

void test_longest_prefix_and_fallback_on_verify_reject(testing & t) {
    idx_t index(0);
    std::unordered_map<std::string, std::vector<int32_t>> backing;
    const auto fp = make_fp("model-x", "kv-f16", "rope-std");

    const std::vector<int32_t> p4  = { 1, 2, 3, 4 };
    const std::vector<int32_t> p8  = { 1, 2, 3, 4, 5, 6, 7, 8 };
    const std::vector<int32_t> p12 = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    const std::vector<int32_t> query = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14 };

    backing["p4.slot"]  = p4;
    backing["p8.slot"]  = p8;
    backing["p12.slot"] = p12;

    t.assert_true("insert p4", index.insert(make_entry(fp, p4, "p4.slot", 100)).inserted);
    t.assert_true("insert p8", index.insert(make_entry(fp, p8, "p8.slot", 200)).inserted);
    t.assert_true("insert p12", index.insert(make_entry(fp, p12, "p12.slot", 300)).inserted);

    const auto verifier = make_store_verifier(backing);
    idx_t::entry hit;
    t.assert_equal("matches longest prefix p12",
            static_cast<int>(idx_t::status::ok),
            static_cast<int>(index.lookup_longest(fp, query, verifier, hit)));
    t.assert_equal("longest hit is p12.slot", std::string("p12.slot"), hit.slot_filename);
    t.assert_equal("longest hit prefix_len is 12", uint64_t(12), hit.prefix_len);

    // Corrupt p12 backing tokens: lookup_longest must reject p12 and fall back to p8.
    backing["p12.slot"] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 999 };
    t.assert_equal("falls back to p8 when p12 fails verification",
            static_cast<int>(idx_t::status::ok),
            static_cast<int>(index.lookup_longest(fp, query, verifier, hit)));
    t.assert_equal("fallback hit is p8.slot", std::string("p8.slot"), hit.slot_filename);

    // Shorter query matches p4.
    const std::vector<int32_t> short_query = { 1, 2, 3, 4, 99 };
    t.assert_equal("short query matches p4",
            static_cast<int>(idx_t::status::ok),
            static_cast<int>(index.lookup_longest(fp, short_query, verifier, hit)));
    t.assert_equal("short query hit is p4.slot", std::string("p4.slot"), hit.slot_filename);
}

void test_hit_cost_aware_lru_eviction(testing & t) {
    // Budget 300 bytes: three 100-byte entries fit simultaneously.
    idx_t index(300);
    const auto fp = make_fp("model-e", "kv-q8", "rope-std");

    // Low hit-cost: 10 tokens / 100 bytes = 0.1
    const std::vector<int32_t> t_low(10, 11);
    // Medium hit-cost: 50 tokens / 100 bytes = 0.5
    const std::vector<int32_t> t_mid(50, 22);
    // High hit-cost: 200 tokens / 100 bytes = 2.0
    const std::vector<int32_t> t_high(200, 33);
    // Tie entry with same score as t_mid (50 / 100 = 0.5) inserted later (newer tick).
    const std::vector<int32_t> t_mid_new(50, 44);

    t.assert_true("insert high", index.insert(make_entry(fp, t_high, "high.slot", 100)).inserted);
    t.assert_true("insert mid", index.insert(make_entry(fp, t_mid, "mid.slot", 100)).inserted);
    t.assert_true("insert low (newer than mid/high)", index.insert(make_entry(fp, t_low, "low.slot", 100)).inserted);
    t.assert_equal("total bytes is 300", uint64_t(300), index.total_bytes());

    // Oversized entry must be rejected without evicting existing entries.
    const std::vector<int32_t> t_huge(100, 99);
    const auto over = index.insert(make_entry(fp, t_huge, "huge.slot", 400));
    t.assert_equal("oversized rejected",
            static_cast<int>(idx_t::status::oversized_entry),
            static_cast<int>(over.code));
    t.assert_true("oversized did not insert or evict", !over.inserted && over.evicted_filenames.empty());
    t.assert_equal("existing entries preserved", size_t(3), index.size());

    // Inserting t_mid_new must evict low.slot (lowest hit_cost_score=0.1) even though low.slot is newest.
    const auto ins1 = index.insert(make_entry(fp, t_mid_new, "mid_new.slot", 100));
    t.assert_true("insert mid_new succeeded", ins1.inserted);
    t.assert_equal("one entry evicted", size_t(1), ins1.evicted_filenames.size());
    t.assert_equal("lowest hit-cost evicted first", std::string("low.slot"), ins1.evicted_filenames[0]);
    t.assert_equal("bytes remain bounded", uint64_t(300), index.total_bytes());

    // Now mid.slot and mid_new.slot tie at score 0.5; inserting another entry evicts oldest (mid.slot).
    const std::vector<int32_t> t_extra(100, 55);
    const auto ins2 = index.insert(make_entry(fp, t_extra, "extra.slot", 100));
    t.assert_true("insert extra succeeded", ins2.inserted);
    t.assert_equal("tie evicted one entry", size_t(1), ins2.evicted_filenames.size());
    t.assert_equal("LRU tie-breaker evicted oldest mid.slot", std::string("mid.slot"), ins2.evicted_filenames[0]);

    // Boosting mid_new.slot hit_count raises its hit_cost_score above extra.slot (1.0).
    // With 3 hits: mid_new score = 50 * 3 / 100 = 1.5 > extra score = 100 / 100 = 1.0.
    std::unordered_map<std::string, std::vector<int32_t>> backing = {
        { "mid_new.slot", t_mid_new },
        { "extra.slot",   t_extra   },
        { "high.slot",    t_high    },
    };
    const auto verifier = make_store_verifier(backing);
    idx_t::entry hit;
    for (int i = 0; i < 3; ++i) {
        t.assert_equal("hit mid_new",
                static_cast<int>(idx_t::status::ok),
                static_cast<int>(index.lookup_exact(
                        fp, idx_t::hash_tokens(t_mid_new), t_mid_new.size(),
                        t_mid_new.data(), t_mid_new.size(), verifier, hit)));
    }
    t.assert_true("mid_new hit_cost_score updated to 1.5",
            std::fabs(hit.hit_cost_score - 1.5) < 1e-9);

    const std::vector<int32_t> t_final(120, 66);
    const auto ins3 = index.insert(make_entry(fp, t_final, "final.slot", 100));
    t.assert_true("insert final succeeded", ins3.inserted);
    t.assert_equal("evicts extra.slot below boosted mid_new.slot", std::string("extra.slot"), ins3.evicted_filenames[0]);

    // Replacing existing key with a new filename returns the old filename for unlinking.
    const auto rep = index.insert(make_entry(fp, t_final, "final_v2.slot", 100));
    t.assert_true("replace succeeded", rep.inserted && rep.replaced);
    t.assert_equal("replace returns stale filename", size_t(1), rep.evicted_filenames.size());
    t.assert_equal("stale filename is final.slot", std::string("final.slot"), rep.evicted_filenames[0]);

    // Shrinking max_bytes evicts down to the new cap.
    const auto shrunk = index.set_max_bytes(150);
    t.assert_equal("shrink evicted two entries", size_t(2), shrunk.size());
    t.assert_true("total bytes within shrunk budget", index.total_bytes() <= 150);
    t.assert_equal("highest score entry survives shrink", std::string("high.slot"), index.entries()[0].slot_filename);
}

void test_path_traversal_rejection(testing & t) {
    const std::vector<std::string> bad_names = {
        "",
        ".",
        "..",
        "../secret.slot",
        "dir/file.slot",
        "dir\\file.slot",
        "a..b.slot",
        "C:evil.slot",
        std::string("bad\0name.slot", 13),
        std::string("bad\nname.slot"),
        std::string("bad\tname.slot"),
        std::string(256, 'a'),
    };
    const auto fp = make_fp("model-p", "kv-f16", "rope-std");
    const std::vector<int32_t> tokens = { 7, 8, 9 };
    idx_t index(0);

    for (const auto & name : bad_names) {
        t.assert_true("is_valid_slot_filename rejects bad name", !idx_t::is_valid_slot_filename(name));
        const auto res = index.insert(make_entry(fp, tokens, name, 64));
        t.assert_equal("insert rejects invalid filename",
                static_cast<int>(idx_t::status::invalid_filename),
                static_cast<int>(res.code));
        t.assert_true("bad insert leaves index empty", !res.inserted && index.empty());
    }

    t.assert_true("valid relative filename accepted", idx_t::is_valid_slot_filename("prefix-0123abcd_v1.slot"));
    const auto ok1 = index.insert(make_entry(fp, tokens, "ok.slot", 64));
    t.assert_true("ok.slot inserted", ok1.inserted);

    // Distinct key attempting to alias ok.slot must be rejected.
    const std::vector<int32_t> tokens2 = { 10, 11, 12 };
    const auto alias = index.insert(make_entry(fp, tokens2, "ok.slot", 64));
    t.assert_equal("filename aliasing rejected",
            static_cast<int>(idx_t::status::invalid_entry),
            static_cast<int>(alias.code));
}

void test_atomic_persistence_and_fail_closed_recovery(testing & t) {
    temp_dir dir("persist");
    const auto idx_path = dir.path / "prefix-index.bin";

    const auto fp1 = make_fp("m1", "kv-f16", "rope-a");
    const auto fp2 = make_fp("m2", "kv-q8_0", "rope-b");
    const std::vector<int32_t> tok1 = { 1, 2, 3, 4, 5, 6 };
    const std::vector<int32_t> tok2 = { 9, 8, 7, 6 };

    idx_t writer(4096);
    t.assert_true("insert entry 1", writer.insert(make_entry(fp1, tok1, "e1.slot", 512, 3)).inserted);
    t.assert_true("insert entry 2", writer.insert(make_entry(fp2, tok2, "e2.slot", 256, 1)).inserted);
    t.assert_equal("atomic save succeeds",
            static_cast<int>(idx_t::status::ok),
            static_cast<int>(writer.save(idx_path)));

    // Verify no leftover .tmp.* files remain in directory.
    int tmp_count = 0;
    for (const auto & item : std::filesystem::directory_iterator(dir.path)) {
        if (item.path().filename().string().find(".tmp.") != std::string::npos) {
            ++tmp_count;
        }
    }
    t.assert_equal("no leftover temp files after save", 0, tmp_count);

    // Reload roundtrip.
    idx_t reader(4096);
    t.assert_equal("reload succeeds",
            static_cast<int>(idx_t::status::ok),
            static_cast<int>(reader.load(idx_path)));
    t.assert_equal("reload preserves entry count", writer.size(), reader.size());
    t.assert_equal("reload preserves byte count", writer.total_bytes(), reader.total_bytes());
    t.assert_equal("reload preserves tick", writer.current_tick(), reader.current_tick());
    const auto w_entries = writer.entries();
    const auto r_entries = reader.entries();
    for (size_t i = 0; i < w_entries.size(); ++i) {
        t.assert_true("key_fp matches", w_entries[i].key_fp == r_entries[i].key_fp);
        t.assert_true("prefix_token_hash matches", w_entries[i].prefix_token_hash == r_entries[i].prefix_token_hash);
        t.assert_equal("prefix_len matches", w_entries[i].prefix_len, r_entries[i].prefix_len);
        t.assert_equal("slot_filename matches", w_entries[i].slot_filename, r_entries[i].slot_filename);
        t.assert_equal("hit_count matches", w_entries[i].hit_count, r_entries[i].hit_count);
        t.assert_equal("last_used_tick matches", w_entries[i].last_used_tick, r_entries[i].last_used_tick);
        t.assert_equal("byte_size matches", w_entries[i].byte_size, r_entries[i].byte_size);
        t.assert_true("hit_cost_score matches",
                std::fabs(w_entries[i].hit_cost_score - r_entries[i].hit_cost_score) < 1e-12);
    }

    // Reload under tighter budget (600 bytes < 512 + 256) evicts lowest score and keeps e1.slot.
    idx_t tight(600);
    std::vector<std::string> evicted_on_load;
    t.assert_equal("tight reload succeeds",
            static_cast<int>(idx_t::status::ok),
            static_cast<int>(tight.load(idx_path, &evicted_on_load)));
    t.assert_equal("tight reload evicted one entry", size_t(1), evicted_on_load.size());
    t.assert_equal("tight reload evicted lower score e2.slot", std::string("e2.slot"), evicted_on_load[0]);
    t.assert_equal("tight reload keeps e1.slot byte size", uint64_t(512), tight.total_bytes());
    t.assert_equal("tight reload keeps one entry", size_t(1), tight.size());

    const auto good_bytes = read_raw(idx_path);

    // 1. Missing file fails closed.
    idx_t test_idx(4096);
    test_idx.insert(make_entry(fp1, tok1, "seed.slot", 64));
    t.assert_equal("missing file returns io_error",
            static_cast<int>(idx_t::status::io_error),
            static_cast<int>(test_idx.load(dir.path / "does-not-exist.bin")));
    t.assert_true("missing file clears index", test_idx.empty() && test_idx.total_bytes() == 0);

    // 2. Truncated file fails closed.
    auto trunc_bytes = good_bytes;
    trunc_bytes.resize(good_bytes.size() - 10);
    const auto trunc_path = dir.path / "trunc.bin";
    write_raw(trunc_path, trunc_bytes);
    test_idx.insert(make_entry(fp1, tok1, "seed.slot", 64));
    t.assert_equal("truncated file fails with checksum_mismatch",
            static_cast<int>(idx_t::status::checksum_mismatch),
            static_cast<int>(test_idx.load(trunc_path)));
    t.assert_true("truncated file clears index", test_idx.empty());

    // 2b. Header-truncated file returns truncated_file.
    auto tiny_bytes = good_bytes;
    tiny_bytes.resize(16);
    const auto tiny_path = dir.path / "tiny.bin";
    write_raw(tiny_path, tiny_bytes);
    t.assert_equal("tiny file returns truncated_file",
            static_cast<int>(idx_t::status::truncated_file),
            static_cast<int>(test_idx.load(tiny_path)));
    t.assert_true("tiny file clears index", test_idx.empty());

    // 3. Corrupt magic fails closed.
    auto bad_magic = good_bytes;
    bad_magic[0] ^= 0xffu;
    const auto magic_path = dir.path / "bad-magic.bin";
    write_raw(magic_path, bad_magic);
    test_idx.insert(make_entry(fp1, tok1, "seed.slot", 64));
    t.assert_equal("bad magic returns corrupt_format",
            static_cast<int>(idx_t::status::corrupt_format),
            static_cast<int>(test_idx.load(magic_path)));
    t.assert_true("bad magic clears index", test_idx.empty());

    // 4. Wrong version fails closed.
    auto bad_ver = good_bytes;
    bad_ver[8] = 99;
    const auto ver_path = dir.path / "bad-ver.bin";
    write_raw(ver_path, bad_ver);
    test_idx.insert(make_entry(fp1, tok1, "seed.slot", 64));
    t.assert_equal("wrong version returns version_mismatch",
            static_cast<int>(idx_t::status::version_mismatch),
            static_cast<int>(test_idx.load(ver_path)));
    t.assert_true("wrong version clears index", test_idx.empty());

    // 5. Bit-flip in payload triggers checksum mismatch.
    auto flipped = good_bytes;
    flipped[40] ^= 0x01u;
    const auto flip_path = dir.path / "flip.bin";
    write_raw(flip_path, flipped);
    t.assert_equal("payload bit flip returns checksum_mismatch",
            static_cast<int>(idx_t::status::checksum_mismatch),
            static_cast<int>(test_idx.load(flip_path)));
    t.assert_true("payload bit flip clears index", test_idx.empty());

    // 6. Craft a checksum-valid index containing a path-traversal filename; load() must reject it.
    auto traversal = good_bytes;
    // Find "e1.slot" inside the payload and mutate "e1.slot" -> "../slot" (same length = 7).
    const std::string needle = "e1.slot";
    const std::string evil   = "../slot";
    auto pos_it = std::search(traversal.begin(), traversal.end() - 32, needle.begin(), needle.end());
    t.assert_true("found e1.slot in serialized payload", pos_it != traversal.end() - 32);
    std::copy(evil.begin(), evil.end(), pos_it);
    const auto new_digest = idx_t::hash_bytes(traversal.data(), traversal.size() - 32);
    std::memcpy(traversal.data() + traversal.size() - 32, new_digest.data(), 32);
    const auto trav_path = dir.path / "traversal.bin";
    write_raw(trav_path, traversal);
    t.assert_equal("path traversal in file rejected with invalid_filename",
            static_cast<int>(idx_t::status::invalid_filename),
            static_cast<int>(test_idx.load(trav_path)));
    t.assert_true("path traversal in file clears index", test_idx.empty());

    // 7. Saving into a nonexistent directory fails cleanly with io_error.
    t.assert_equal("save into missing parent returns io_error",
            static_cast<int>(idx_t::status::io_error),
            static_cast<int>(writer.save(dir.path / "no-such-dir" / "idx.bin")));
}

void test_active_lens_sync_reentrancy_and_concurrency(testing & t) {
    temp_dir dir("active-lens");
    const auto idx_path = dir.path / "lens-index.bin";
    const auto fp = make_fp("model-lens", "kv-f16", "rope-std");

    const std::vector<int32_t> p4   = { 1, 2, 3, 4 };
    const std::vector<int32_t> p8a  = { 1, 2, 3, 4, 5, 6, 7, 8 };
    const std::vector<int32_t> p8b  = { 9, 9, 9, 9, 5, 6, 7, 8 };
    const std::vector<int32_t> p12  = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    const std::vector<int32_t> q_a  = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 99 };
    const std::vector<int32_t> q_b  = { 9, 9, 9, 9, 5, 6, 7, 8, 42 };

    // 1. Refcount safety when two distinct entries share the same prefix_len under one fp.
    idx_t index(0);
    t.assert_true("insert p4",  index.insert(make_entry(fp, p4,  "p4.slot",  100)).inserted);
    t.assert_true("insert p8a", index.insert(make_entry(fp, p8a, "p8a.slot", 100)).inserted);
    t.assert_true("insert p8b", index.insert(make_entry(fp, p8b, "p8b.slot", 100)).inserted);
    t.assert_true("insert p12", index.insert(make_entry(fp, p12, "p12.slot", 100)).inserted);

    auto allow_all = [](const idx_t::entry &, const int32_t *, size_t) { return true; };
    idx_t::entry hit;

    // Removing p8a must keep len=8 active for p8b.
    std::string removed_fn;
    t.assert_equal("remove p8a ok",
            static_cast<int>(idx_t::status::ok),
            static_cast<int>(index.remove(fp, idx_t::hash_tokens(p8a), p8a.size(), &removed_fn)));
    t.assert_equal("p8b still hits after p8a removed",
            static_cast<int>(idx_t::status::ok),
            static_cast<int>(index.lookup_longest(fp, q_b, allow_all, hit)));
    t.assert_equal("p8b slot matches", std::string("p8b.slot"), hit.slot_filename);

    // Removing p8b drops len=8 refcount to 0; removing p12 falls back to p4 for q_a.
    t.assert_equal("remove p8b ok",
            static_cast<int>(idx_t::status::ok),
            static_cast<int>(index.remove(fp, idx_t::hash_tokens(p8b), p8b.size(), &removed_fn)));
    t.assert_equal("remove p12 ok",
            static_cast<int>(idx_t::status::ok),
            static_cast<int>(index.remove(fp, idx_t::hash_tokens(p12), p12.size(), &removed_fn)));
    t.assert_equal("q_a falls back to p4",
            static_cast<int>(idx_t::status::ok),
            static_cast<int>(index.lookup_longest(fp, q_a, allow_all, hit)));
    t.assert_equal("q_a fallback is p4.slot", std::string("p4.slot"), hit.slot_filename);

    // 2. Re-entrant verify_fn: replacing p12 while verify_fn runs must not deadlock,
    //    must reject the stale p12.slot match, and must fall back cleanly to p8a.slot.
    t.assert_true("reinsert p8a", index.insert(make_entry(fp, p8a, "p8a.slot", 100)).inserted);
    t.assert_true("reinsert p12", index.insert(make_entry(fp, p12, "p12.slot", 100)).inserted);
    bool mutated_in_hook = false;
    auto mutating_verifier = [&](const idx_t::entry & cand, const int32_t *, size_t) {
        if (cand.slot_filename == "p12.slot" && !mutated_in_hook) {
            mutated_in_hook = true;
            // Calling insert() from inside verify_fn proves mutex_ is released.
            (void) index.insert(make_entry(fp, p12, "p12_new.slot", 100));
            return true;
        }
        return true;
    };
    t.assert_equal("lookup falls back when candidate replaced mid-verify",
            static_cast<int>(idx_t::status::ok),
            static_cast<int>(index.lookup_longest(fp, q_a, mutating_verifier, hit)));
    t.assert_true("mutating verifier ran", mutated_in_hook);
    t.assert_equal("stale p12 skipped in favor of p8a", std::string("p8a.slot"), hit.slot_filename);

    // Subsequent lookup sees p12_new.slot at longest prefix 12.
    t.assert_equal("subsequent lookup hits p12_new.slot",
            static_cast<int>(idx_t::status::ok),
            static_cast<int>(index.lookup_longest(fp, q_a, allow_all, hit)));
    t.assert_equal("hit returns p12_new.slot", std::string("p12_new.slot"), hit.slot_filename);

    // 3. Eviction, save/load round-trip, and clear keep active-length map consistent.
    t.assert_equal("save lens index",
            static_cast<int>(idx_t::status::ok),
            static_cast<int>(index.save(idx_path)));
    idx_t reloaded(0);
    t.assert_equal("reload lens index",
            static_cast<int>(idx_t::status::ok),
            static_cast<int>(reloaded.load(idx_path)));
    t.assert_equal("reloaded lookup hits p12_new.slot",
            static_cast<int>(idx_t::status::ok),
            static_cast<int>(reloaded.lookup_longest(fp, q_a, allow_all, hit)));
    t.assert_equal("reloaded slot matches", std::string("p12_new.slot"), hit.slot_filename);

    (void) reloaded.set_max_bytes(100);
    t.assert_equal("evicted index still resolves surviving entry",
            static_cast<int>(idx_t::status::ok),
            static_cast<int>(reloaded.lookup_longest(fp, q_a, allow_all, hit)));

    reloaded.clear();
    t.assert_equal("cleared index misses lookup_longest",
            static_cast<int>(idx_t::status::not_found),
            static_cast<int>(reloaded.lookup_longest(fp, q_a, allow_all, hit)));

    // 4. Multi-threaded lookup_longest + concurrent insert/remove/evict stress test.
    idx_t mt_idx(400);
    mt_idx.insert(make_entry(fp, p4, "mt_p4.slot", 100, 100));
    std::atomic<bool> stop{false};
    std::atomic<bool> bad_hit{false};
    std::atomic<uint64_t> ok_hits{0};

    std::vector<std::thread> readers;
    for (int r = 0; r < 2; ++r) {
        readers.emplace_back([&]() {
            auto slow_verify = [](const idx_t::entry &, const int32_t *, size_t) {
                std::this_thread::yield();
                return true;
            };
            for (int iter = 0; iter < 500 && !stop.load(std::memory_order_relaxed); ++iter) {
                idx_t::entry local_hit;
                if (mt_idx.lookup_longest(fp, q_a, slow_verify, local_hit) == idx_t::status::ok) {
                    if (local_hit.prefix_len != 4 && local_hit.prefix_len != 8 && local_hit.prefix_len != 12) {
                        bad_hit.store(true, std::memory_order_relaxed);
                    }
                    ok_hits.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }

    std::thread writer([&]() {
        for (int iter = 0; iter < 400; ++iter) {
            const std::string fn8  = "mt_p8_" + std::to_string(iter % 4) + ".slot";
            const std::string fn12 = "mt_p12_" + std::to_string(iter % 4) + ".slot";
            (void) mt_idx.insert(make_entry(fp, p8a, fn8, 100));
            (void) mt_idx.insert(make_entry(fp, p12, fn12, 100));
            if (iter % 3 == 0) {
                (void) mt_idx.remove(fp, idx_t::hash_tokens(p8a), p8a.size());
            }
            if (iter % 5 == 0) {
                (void) mt_idx.remove(fp, idx_t::hash_tokens(p12), p12.size());
            }
        }
        stop.store(true, std::memory_order_relaxed);
    });

    writer.join();
    for (auto & th : readers) {
        th.join();
    }
    t.assert_true("concurrent lookup_longest returned only valid prefix lengths", !bad_hit.load());
    t.assert_true("concurrent lookup_longest observed hits", ok_hits.load() > 0);
}

} // namespace

int main() {
    testing t;
    t.test("sha256_vectors", test_sha256_vectors);
    t.test("fingerprint_isolation_and_verify_hook", test_fingerprint_isolation_and_verify_hook);
    t.test("longest_prefix_and_fallback_on_verify_reject", test_longest_prefix_and_fallback_on_verify_reject);
    t.test("hit_cost_aware_lru_eviction", test_hit_cost_aware_lru_eviction);
    t.test("path_traversal_rejection", test_path_traversal_rejection);
    t.test("atomic_persistence_and_fail_closed_recovery", test_atomic_persistence_and_fail_closed_recovery);
    t.test("active_lens_sync_reentrancy_and_concurrency", test_active_lens_sync_reentrancy_and_concurrency);
    return t.summary();
}
