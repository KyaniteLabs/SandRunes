#include "testing.h"

#include "../tools/server/server-slot-sched.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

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

} // namespace

int main() {
    testing t(std::cout);
    t.test("default off zero behavior change", test_default_off_zero_behavior_change);
    t.test("radix prefix hits and isolation", test_radix_prefix_hits_and_isolation);
    t.test("cache sched selection and isolation", test_cache_sched_selection_and_isolation);
    t.test("prefix snapshots and reset", test_prefix_snapshots_and_reset);
    return t.summary();
}
