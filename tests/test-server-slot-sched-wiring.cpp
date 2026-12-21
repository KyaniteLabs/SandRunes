#include "testing.h"

#include "../tools/server/server-slot-sched.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#ifndef _WIN32
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

static server_prompt make_prompt(
        const std::vector<llama_token> & toks,
        int32_t kloop_plan_index = -1,
        uint8_t digest_byte = 0,
        llama_adapter_lora * lora_ptr = nullptr,
        float lora_scale = 1.0f) {
    server_prompt p;
    p.tokens = server_tokens(toks, false);
    p.kloop_plan_index = kloop_plan_index;
    p.kloop_plan_digest.fill(digest_byte);
    if (lora_ptr != nullptr) {
        common_adapter_lora_info info;
        info.ptr   = lora_ptr;
        info.scale = lora_scale;
        p.lora.push_back(info);
    }
    return p;
}

static server_task make_task(
        const std::vector<llama_token> & toks,
        int32_t kloop_plan_index = -1,
        uint8_t digest_byte = 0) {
    server_task task(SERVER_TASK_TYPE_COMPLETION);
    task.tokens = server_tokens(toks, false);
    task.id_slot = -1;
    task.kloop_plan_index = kloop_plan_index;
    task.kloop_plan_digest.fill(digest_byte);
    return task;
}

static server_slot_info make_slot_info(
        int id,
        const server_prompt & prompt,
        int64_t t_last_used,
        int32_t kloop_plan_index = -1) {
    server_slot_info info;
    info.id               = id;
    info.is_processing    = false;
    info.t_last_used      = t_last_used;
    info.prompt           = &prompt;
    info.kloop_plan_index = kloop_plan_index;
    return info;
}

static std::vector<llama_token> make_seq(llama_token base, size_t count) {
    std::vector<llama_token> out;
    out.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        out.push_back(base + static_cast<llama_token>(i));
    }
    return out;
}

static void test_default_off_zero_behavior_change(testing & t) {
    server_slot_sched sched;
    t.assert_true("radix disabled by default", !sched.enable_radix_prefix);
    t.assert_true("cache_sched disabled by default", !sched.enable_cache_sched);
    t.assert_true("snapshots disabled by default", !sched.enable_prefix_snapshots);
    t.assert_true("prefix_index_dir empty by default", sched.prefix_index_dir.empty());

    const auto p0 = make_prompt(make_seq(1, 32));
    const auto p1 = make_prompt(make_seq(100, 32));
    sched.record_cached_prefix(p0, 4096);
    sched.record_cached_prefix(p1, 4096);

    t.assert_equal("radix tree untouched when disabled", (size_t) 0, sched.radix_tree.total_blocks());
    t.assert_equal("snapshot store untouched when disabled", (size_t) 0, sched.snapshot_store.snapshot_count());

    const std::vector<server_slot_info> slots = {
        make_slot_info(0, p0, 100),
        make_slot_info(1, p1, 10),
    };
    const auto task = make_task(make_seq(1, 24));
    const auto plan = sched.select(slots, task, {}, nullptr);
    t.assert_equal("default LRU picks older slot 1", 1, plan.id_slot);
    t.assert_equal("radix_hits remains 0", (uint64_t) 0, sched.radix_hits);
    t.assert_equal("cache_sched_hits remains 0", (uint64_t) 0, sched.cache_sched_hits);
    t.assert_equal("snapshot_hits remains 0", (uint64_t) 0, sched.snapshot_hits);
}

static void test_radix_prefix_hits_and_isolation(testing & t) {
    server_slot_sched sched;
    sched.enable_radix_prefix = true;
    sched.model_fingerprint     = "model-fp-a";
    sched.kv_policy_fingerprint = "kv-fp-f16";
    sched.rope_fingerprint      = "rope-fp-default";

    const auto toks = make_seq(10, 48); // 3 aligned blocks of 16
    const auto p_base = make_prompt(toks, 0, 0x11, nullptr, 1.0f);
    common_adapter_lora_info lora_a_info;
    lora_a_info.ptr   = nullptr;
    lora_a_info.scale = 1.0f;
    server_prompt p_with_lora = p_base.clone();
    p_with_lora.lora.push_back(lora_a_info);

    sched.record_cached_prefix(p_with_lora, 8192);
    t.assert_true("radix invariants valid after insert", sched.radix_tree.verify_invariants());
    t.assert_equal("radix stored 3 blocks", (size_t) 3, sched.radix_tree.total_blocks());

    // Exact match under same LoRA and .kloop v3 plan/digest
    const auto p_empty = make_prompt({});
    const std::vector<server_slot_info> slots = {
        make_slot_info(0, p_empty, 1, 0),
    };
    const auto task_hit = make_task(toks, 0, 0x11);
    std::vector<common_adapter_lora_info> req_lora_a(1);
    req_lora_a[0].ptr   = nullptr;
    req_lora_a[0].scale = 1.0f;

    (void) sched.select(slots, task_hit, req_lora_a, nullptr);
    t.assert_equal("radix hit recorded on matching policy", (uint64_t) 1, sched.radix_hits);
    t.assert_equal("radix matched 3 blocks", (uint64_t) 3, sched.radix_matched_blocks);

    // Different LoRA scale must miss
    std::vector<common_adapter_lora_info> req_lora_b(1);
    req_lora_b[0].ptr   = nullptr;
    req_lora_b[0].scale = 0.5f;
    (void) sched.select(slots, task_hit, req_lora_b, nullptr);
    t.assert_equal("radix isolates different LoRA", (uint64_t) 1, sched.radix_hits);

    // Different .kloop v3 digest must miss
    const auto task_diff_digest = make_task(toks, 0, 0x22);
    (void) sched.select(slots, task_diff_digest, req_lora_a, nullptr);
    t.assert_equal("radix isolates different kloop digest", (uint64_t) 1, sched.radix_hits);

    // Different .kloop v3 plan index must miss
    const auto task_diff_plan = make_task(toks, 1, 0x11);
    (void) sched.select(slots, task_diff_plan, req_lora_a, nullptr);
    t.assert_equal("radix isolates different kloop plan", (uint64_t) 1, sched.radix_hits);
}

static void test_cache_sched_selection_and_isolation(testing & t) {
    server_slot_sched sched;
    sched.enable_cache_sched    = true;
    sched.model_fingerprint     = "model-fp-b";
    sched.kv_policy_fingerprint = "kv-fp-f16";
    sched.rope_fingerprint      = "rope-fp-default";

    const auto shared_toks = make_seq(50, 48);
    const auto other_toks  = make_seq(500, 48);

    // Slot 0 is newer but holds matching prefix; slot 1 is older with disjoint prefix.
    auto p0 = make_prompt(shared_toks, 0, 0xAA);
    auto p1 = make_prompt(other_toks, 0, 0xAA);
    common_adapter_lora_info lora_a_info;
    lora_a_info.ptr   = nullptr;
    lora_a_info.scale = 1.0f;
    p0.lora.push_back(lora_a_info);
    p1.lora.push_back(lora_a_info);
    const std::vector<server_slot_info> slots = {
        make_slot_info(0, p0, 200, 0),
        make_slot_info(1, p1, 10, 0),
    };

    std::vector<common_adapter_lora_info> req_lora_a(1);
    req_lora_a[0].ptr   = nullptr;
    req_lora_a[0].scale = 1.0f;

    const auto task = make_task(shared_toks, 0, 0xAA);
    const auto plan_match = sched.select(slots, task, req_lora_a, nullptr);
    t.assert_equal("cache_sched selects matching slot 0", 0, plan_match.id_slot);
    t.assert_equal("cache_sched recorded hit", (uint64_t) 1, sched.cache_sched_hits);

    // Different LoRA scale must not get a cache_sched hit on slot 0.
    std::vector<common_adapter_lora_info> req_lora_b(1);
    req_lora_b[0].ptr   = nullptr;
    req_lora_b[0].scale = 0.5f;
    const auto plan_diff_lora = sched.select(slots, task, req_lora_b, nullptr);
    t.assert_equal("cache_sched does not hit mismatched LoRA", (uint64_t) 1, sched.cache_sched_hits);
    t.assert_equal("cache_sched falls back to colder slot 1 on LoRA mismatch", 1, plan_diff_lora.id_slot);

    // Different .kloop v3 digest must not get a cache_sched hit.
    const auto task_diff_digest = make_task(shared_toks, 0, 0xBB);
    const auto plan_diff_digest = sched.select(slots, task_diff_digest, req_lora_a, nullptr);
    t.assert_equal("cache_sched does not hit mismatched kloop digest", (uint64_t) 1, sched.cache_sched_hits);
    t.assert_equal("cache_sched falls back to colder slot 1 on digest mismatch", 1, plan_diff_digest.id_slot);

    // Different .kloop v3 tier must return no slot (-1).
    const auto task_diff_tier = make_task(shared_toks, 1, 0xAA);
    const auto plan_diff_tier = sched.select(slots, task_diff_tier, req_lora_a, nullptr);
    t.assert_equal("cache_sched enforces hard kloop tier isolation", -1, plan_diff_tier.id_slot);
}

static void test_prefix_snapshots_and_reset(testing & t) {
    server_slot_sched sched;
    sched.enable_prefix_snapshots = true;
    sched.enable_radix_prefix     = true;
    sched.model_fingerprint       = "model-fp-c";
    sched.kv_policy_fingerprint   = "kv-fp-f16";
    sched.rope_fingerprint        = "rope-fp-default";
    sched.recurrent_state_tag     = "ssm-hybrid";

    const auto toks = make_seq(200, 32);
    const auto p0 = make_prompt(toks, 0, 0x55);
    sched.record_cached_prefix(p0, 2048);
    // Duplicate record should deduplicate to 1 snapshot.
    sched.record_cached_prefix(p0, 2048);
    t.assert_equal("snapshot store deduplicates identical prompt", (size_t) 1, sched.snapshot_store.snapshot_count());
    t.assert_true("snapshot invariants valid", sched.snapshot_store.verify_invariants());

    const auto p_empty = make_prompt({});
    const std::vector<server_slot_info> slots = {
        make_slot_info(0, p_empty, 1, 0),
    };

    // Exact match hits snapshot.
    (void) sched.select(slots, make_task(toks, 0, 0x55), {}, nullptr);
    t.assert_equal("snapshot hit recorded", (uint64_t) 1, sched.snapshot_hits);

    // Different kloop digest misses snapshot.
    (void) sched.select(slots, make_task(toks, 0, 0x66), {}, nullptr);
    t.assert_equal("snapshot isolates different kloop digest", (uint64_t) 1, sched.snapshot_hits);

    // Hybrid/SSM partial rollback must fail closed to 0 matched tokens.
    const auto fps = sched.make_snapshot_fingerprints({}, 0, p0.kloop_plan_digest);
    const auto short_toks = make_seq(200, 16);
    const auto rplan = sched.snapshot_store.restore_plan(1, short_toks, fps);
    t.assert_true("hybrid partial restore plan ok", rplan.ok);
    t.assert_equal("hybrid partial restore fails closed to 0 tokens", (size_t) 0, rplan.matched_tokens);

    // Multimodal prompt must be skipped cleanly.
    server_prompt mtmd_prompt;
    mtmd_prompt.tokens = server_tokens(toks, true);
    sched.record_cached_prefix(mtmd_prompt, 1024);
    t.assert_equal("mtmd prompt skipped in snapshot store", (size_t) 1, sched.snapshot_store.snapshot_count());

    sched.reset_prefix_state();
    t.assert_true("reset preserves radix flag", sched.enable_radix_prefix);
    t.assert_true("reset preserves snapshot flag", sched.enable_prefix_snapshots);
    t.assert_equal("reset clears radix tree", (size_t) 0, sched.radix_tree.total_blocks());
    t.assert_equal("reset clears snapshots", (size_t) 0, sched.snapshot_store.snapshot_count());
    t.assert_equal("reset clears radix_hits", (uint64_t) 0, sched.radix_hits);
    t.assert_equal("reset clears snapshot_hits", (uint64_t) 0, sched.snapshot_hits);
}

static void test_default_off_explicit_slot_update_cache(testing & t) {
    // Blocker 1: when all Tier 1-3 flags are off, selecting an idle slot explicitly by ID
    // with a dissimilar prompt, non-null prompt_cache, and nonzero slot_prompt_similarity
    // must preserve main's exact update_cache decision (true when f_keep < 0.5).
    server_slot_sched sched;
    sched.slot_prompt_similarity = 0.5f;

    server_prompt_cache cache(/* limit_size_mib = */ 16, /* limit_tokens = */ 4096);
    const auto p0 = make_prompt(make_seq(1, 32));
    const auto p1 = make_prompt(make_seq(500, 32));
    const std::vector<server_slot_info> slots = {
        make_slot_info(0, p0, 100),
        make_slot_info(1, p1, 10),
    };

    auto task_dissimilar = make_task(make_seq(9000, 32));
    task_dissimilar.id_slot = 0;
    const auto plan_dis = sched.select(slots, task_dissimilar, {}, &cache);
    t.assert_equal("explicit idle slot 0 chosen", 0, plan_dis.id_slot);
    t.assert_true("dissimilar explicit slot sets update_cache=true like main", plan_dis.update_cache);

    auto task_similar = make_task(make_seq(1, 32));
    task_similar.id_slot = 0;
    const auto plan_sim = sched.select(slots, task_similar, {}, &cache);
    t.assert_equal("explicit idle slot 0 chosen for similar prompt", 0, plan_sim.id_slot);
    t.assert_true("similar explicit slot keeps update_cache=false like main", !plan_sim.update_cache);
}

static void test_spec_sched_zero_grant_and_deferred(testing & t) {
    // Blocker 2: zero-grant and deferred slots must suppress drafting rather than
    // writing n_max = 0 (which drafters treat as uncapped).
    server_spec_sched_config cfg;
    cfg.ubatch_budget       = 2;
    cfg.max_slots           = 2;
    cfg.verify_bucket_width = 2;
    cfg.aging_promote_ticks = 8;
    cfg.max_prefill_chunk   = 0;
    cfg.max_draft_len       = 4;
    server_spec_batch_scheduler sched(cfg);

    // Three interactive verify slots with ubatch_budget=2, max_slots=2:
    // slots 0 and 1 are admitted with 1 verify token each (scheduled_draft=0);
    // slot 2 is deferred.
    std::vector<server_spec_slot> slots;
    for (int32_t i = 0; i < 3; ++i) {
        server_spec_slot ss;
        ss.slot_id     = i;
        ss.kind        = server_spec_slot_kind::SPEC_VERIFY;
        ss.priority    = server_spec_priority::INTERACTIVE;
        ss.draft_len   = 4;
        ss.wait_ticks  = 0;
        ss.is_ready    = true;
        ss.was_running = true;
        slots.push_back(ss);
    }

    const auto plan = sched.schedule(slots);
    t.assert_true("spec sched plan ok", plan.ok);
    const auto decisions = sandrune_apply_spec_sched_plan({0, 1, 2}, plan);
    t.assert_equal("three draft decisions returned", (size_t) 3, decisions.size());
    for (const auto & dec : decisions) {
        t.assert_true("zero-grant or deferred slot suppressed", dec.spec_draft_suppressed);
        t.assert_true("never emits n_max_override == 0", dec.n_max_override != 0);
        t.assert_equal("suppressed slot has n_max_override == -1", -1, dec.n_max_override);
    }

    // Positive clamped grant: ubatch_budget=3 with 1 slot requesting 4 draft tokens -> scheduled_draft=2.
    server_spec_sched_config cfg2 = cfg;
    cfg2.ubatch_budget = 3;
    cfg2.max_slots     = 1;
    server_spec_batch_scheduler sched2(cfg2);
    const auto plan2 = sched2.schedule({slots[0]});
    t.assert_true("spec sched plan2 ok", plan2.ok);
    const auto dec2 = sandrune_apply_spec_sched_plan({0}, plan2);
    t.assert_equal("one draft decision returned", (size_t) 1, dec2.size());
    t.assert_true("positive clamped slot not suppressed", !dec2[0].spec_draft_suppressed);
    t.assert_equal("positive clamped slot sets exact positive override", 2, dec2[0].n_max_override);
}

static void test_snapshot_store_bounded_eviction(testing & t) {
    // Blocker 5: snapshot store and snapshot_index must stay strictly bounded.
    server_slot_sched sched;
    sched.enable_prefix_snapshots = true;
    sched.model_fingerprint       = "model-fp-bound";
    sched.kv_policy_fingerprint   = "kv-fp-f16";
    sched.rope_fingerprint        = "rope-fp-default";

    const size_t cap = server_slot_sched::k_default_max_snapshots;
    const size_t total_inserts = cap + 176;
    for (size_t i = 0; i < total_inserts; ++i) {
        const auto p = make_prompt(make_seq(static_cast<llama_token>(1000 + i * 32), 16), 0, 0x33);
        sched.record_cached_prefix(p, 64);
    }

    t.assert_true("snapshot_count bounded by default cap", sched.snapshot_store.snapshot_count() <= cap);
    t.assert_equal("snapshot_count equals default cap", cap, sched.snapshot_store.snapshot_count());
    t.assert_equal("snapshot_index purged evicted keys", sched.snapshot_store.snapshot_count(), sched.snapshot_index.size());
    t.assert_equal("reverse index matches live snapshots", sched.snapshot_store.snapshot_count(), sched.snapshot_keys_by_id.size());
    t.assert_equal("fifo queue matches live snapshots", sched.snapshot_store.snapshot_count(), sched.snapshot_fifo.size());
    t.assert_true("snapshot invariants valid after eviction", sched.snapshot_store.verify_invariants());

    // Oldest evicted prefix must miss; newest must hit.
    const auto p_empty = make_prompt({});
    const std::vector<server_slot_info> slots = { make_slot_info(0, p_empty, 1, 0) };
    (void) sched.select(slots, make_task(make_seq(1000, 16), 0, 0x33), {}, nullptr);
    t.assert_equal("evicted oldest prefix misses", (uint64_t) 0, sched.snapshot_hits);
    const size_t last_idx = total_inserts - 1;
    (void) sched.select(slots, make_task(make_seq(static_cast<llama_token>(1000 + last_idx * 32), 16), 0, 0x33), {}, nullptr);
    t.assert_equal("newest retained prefix hits", (uint64_t) 1, sched.snapshot_hits);

    // Byte-cap eviction must also keep total_bytes and index strictly bounded.
    sched.reset_prefix_state();
    sched.snapshot_store.set_max_bytes(4096);
    for (size_t i = 0; i < 20; ++i) {
        const auto p = make_prompt(make_seq(static_cast<llama_token>(5000 + i * 32), 16), 0, 0x44);
        sched.record_cached_prefix(p, 1024);
    }
    t.assert_true("byte-capped total_bytes <= 4096", sched.snapshot_store.total_bytes() <= 4096);
    t.assert_equal("byte-capped snapshot_count == 4", (size_t) 4, sched.snapshot_store.snapshot_count());
    t.assert_equal("byte-capped snapshot_index == 4", (size_t) 4, sched.snapshot_index.size());
}

static void test_lora_stable_identity_and_sidecar(testing & t) {
    // Blocker 6: compute_policy_fingerprint must never depend on pointer addresses,
    // must be order-invariant, and pathless LoRA must be rejected for disk persistence.
    server_slot_sched sched;
    sched.model_fingerprint     = "m";
    sched.kv_policy_fingerprint = "k";
    sched.rope_fingerprint      = "r";

    std::array<uint8_t, 32> digest_a{};
    digest_a.fill(0xAB);
    std::array<uint8_t, 32> digest_b{};
    digest_b.fill(0xCD);

    int dummy_a = 1;
    int dummy_b = 2;
    auto * fake_ptr_1 = reinterpret_cast<llama_adapter_lora *>(&dummy_a);
    auto * fake_ptr_2 = reinterpret_cast<llama_adapter_lora *>(&dummy_b);

    common_adapter_lora_info la1;
    la1.path = "/models/adapter_a.gguf";
    la1.task_name = "chat";
    la1.prompt_prefix = "sys:";
    la1.scale = 0.75f;
    la1.ptr = fake_ptr_1;

    common_adapter_lora_info la2 = la1;
    la2.ptr = fake_ptr_2;

    common_adapter_lora_info lb;
    lb.path = "/models/adapter_b.gguf";
    lb.scale = 0.5f;
    lb.ptr = fake_ptr_1;

    const auto fp_p1 = sched.compute_policy_fingerprint({la1, lb}, 1, digest_a);
    const auto fp_p2 = sched.compute_policy_fingerprint({lb, la2}, 1, digest_a);
    t.assert_equal("LoRA fingerprint ignores ptr addr and order", fp_p1, fp_p2);

    const auto fp_diff_digest = sched.compute_policy_fingerprint({la1, lb}, 1, digest_b);
    t.assert_true("fingerprint binds .kloop v3 digest", fp_p1 != fp_diff_digest);

    common_adapter_lora_info pathless;
    pathless.path = "";
    pathless.scale = 1.0f;
    pathless.ptr = fake_ptr_1;
    t.assert_true("empty LoRA list is persistable", server_slot_sched::is_lora_persistable({}));
    t.assert_true("path-backed LoRA list is persistable", server_slot_sched::is_lora_persistable({la1, lb}));
    t.assert_true("pathless LoRA rejected for disk index", !server_slot_sched::is_lora_persistable({pathless}));

    // Sidecar persistence + fail-closed checks.
    const auto tmp_dir = std::filesystem::temp_directory_path() /
            ("test_sidecar_" + std::to_string(
#ifndef _WIN32
                    static_cast<uint64_t>(getpid())
#else
                    0ULL
#endif
            ));
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);

    const auto sc_path = tmp_dir / "prefix-index.meta";
    server_prefix_sidecar sc_w;
    server_prefix_sidecar::entry e;
    e.slot_filename     = "slot0.bin";
    e.key_fp.model      = server_prefix_index::hash_string("m");
    e.key_fp.kv_policy  = server_prefix_index::hash_string("k");
    e.key_fp.rope       = server_prefix_index::hash_string("r");
    e.kloop_plan_index  = 2;
    e.kloop_plan_digest = digest_a;
    e.tokens            = {1, 2, 3, 4, 5};
    t.assert_true("sidecar put ok", sc_w.put(e));
    t.assert_equal("sidecar save ok",
            static_cast<int>(server_prefix_sidecar::status::ok),
            static_cast<int>(sc_w.save(sc_path)));

    server_prefix_sidecar sc_r;
    t.assert_equal("sidecar load ok",
            static_cast<int>(server_prefix_sidecar::status::ok),
            static_cast<int>(sc_r.load(sc_path)));
    const auto * loaded = sc_r.find("slot0.bin");
    t.assert_true("sidecar entry present", loaded != nullptr);
    if (loaded != nullptr) {
        t.assert_equal("sidecar kloop plan index preserved", 2, loaded->kloop_plan_index);
        t.assert_true("sidecar kloop digest preserved", loaded->kloop_plan_digest == digest_a);
        t.assert_true("sidecar tokens preserved", loaded->tokens == e.tokens);
    }

    // Missing file returns not_found.
    t.assert_equal("sidecar missing returns not_found",
            static_cast<int>(server_prefix_sidecar::status::not_found),
            static_cast<int>(sc_r.load(tmp_dir / "missing.meta")));

    // Corrupt file fails closed.
    const auto corrupt_path = tmp_dir / "corrupt.meta";
    {
        std::ofstream ofs(corrupt_path, std::ios::binary);
        ofs << "BAD_SIDECAR_DATA_0123456789012345678901234567890123456789";
    }
    t.assert_true("sidecar corrupt fails closed",
            sc_r.load(corrupt_path) != server_prefix_sidecar::status::ok);
    t.assert_equal("sidecar cleared after corrupt load", (size_t) 0, sc_r.size());

#ifndef _WIN32
    // Symlink and FIFO must fail closed without hanging.
    const auto link_path = tmp_dir / "link.meta";
    std::filesystem::create_symlink(sc_path, link_path, ec);
    t.assert_equal("sidecar symlink rejected",
            static_cast<int>(server_prefix_sidecar::status::io_error),
            static_cast<int>(sc_r.load(link_path)));

    const auto fifo_path = tmp_dir / "fifo.meta";
    if (mkfifo(fifo_path.c_str(), 0600) == 0) {
        t.assert_equal("sidecar FIFO rejected nonblocking",
                static_cast<int>(server_prefix_sidecar::status::io_error),
                static_cast<int>(sc_r.load(fifo_path)));
    }
#endif

    std::filesystem::remove_all(tmp_dir, ec);
}

static void test_mla_geometry_uses_rope_dim(testing & t) {
    // Blocker 7: DeepSeek-V2/V3 style MLA geometry must use rope.dimension_count (64),
    // never attention.key_length_mla (192).
    const auto ds = sandrune_resolve_mla_geometry(
            /* n_head = */ 128,
            /* n_embd_head_k = */ 192,
            /* n_embd_head_v = */ 128,
            /* kv_lora_rank = */ 512,
            /* key_len_mla = */ 192,
            /* val_len_mla = */ 128,
            /* rope_dim = */ 64,
            /* n_ctx = */ 4096);
    t.assert_true("DeepSeek MLA geometry valid", ds.valid);
    t.assert_equal("d_k_nope is 192 - 64 = 128", 128, ds.d_k_nope);
    t.assert_equal("d_v_mla is 128", 128, ds.d_v_mla);
    t.assert_equal("d_r is rope_dim 64 (not key_len_mla 192)", 64, ds.d_r);
    t.assert_equal("kv_lora_rank is 512", 512, ds.kv_lora_rank);

    // Non-MLA model (MiniCPM5: kv_lora_rank=0) must fail closed.
    const auto non_mla = sandrune_resolve_mla_geometry(16, 128, 128, 0, 0, 0, 128, 4096);
    t.assert_true("non-MLA rejected", !non_mla.valid);

    // Missing rope_dim must fail closed (do not fall back to key_length_mla).
    const auto no_rope = sandrune_resolve_mla_geometry(128, 192, 128, 512, 192, 128, 0, 4096);
    t.assert_true("missing rope_dim rejected", !no_rope.valid);

    // rope_dim >= key_length_mla must fail closed.
    const auto bad_rope = sandrune_resolve_mla_geometry(128, 192, 128, 512, 192, 128, 192, 4096);
    t.assert_true("rope_dim >= key_len_mla rejected", !bad_rope.valid);

    // Mismatched key_length_mla / value_length_mla pair must fail closed.
    const auto mismatch = sandrune_resolve_mla_geometry(128, 192, 128, 512, 192, 0, 64, 4096);
    t.assert_true("mismatched key/val MLA lengths rejected", !mismatch.valid);
}

} // namespace

int main() {
    testing t(std::cout);
    t.test("default off zero behavior change", test_default_off_zero_behavior_change);
    t.test("default off explicit slot update_cache", test_default_off_explicit_slot_update_cache);
    t.test("radix prefix hits and isolation", test_radix_prefix_hits_and_isolation);
    t.test("cache sched selection and isolation", test_cache_sched_selection_and_isolation);
    t.test("prefix snapshots and reset", test_prefix_snapshots_and_reset);
    t.test("spec sched zero grant and deferred", test_spec_sched_zero_grant_and_deferred);
    t.test("snapshot store bounded eviction", test_snapshot_store_bounded_eviction);
    t.test("lora stable identity and sidecar", test_lora_stable_identity_and_sidecar);
    t.test("mla geometry uses rope dim", test_mla_geometry_uses_rope_dim);
    return t.summary();
}
