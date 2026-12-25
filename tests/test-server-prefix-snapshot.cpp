#include "server-prefix-snapshot.h"
#include "server-kv-paged-offload.h"
#include "testing.h"

#include <algorithm>
#include <cstdint>
#include <random>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

static server_prefix_fingerprints make_fp(
        const std::string & model  = "model-sha256:aaa111",
        const std::string & policy = "kv-policy:q8_0-v1",
        const std::string & rope   = "rope:ntk-1.0-base10000") {
    return { model, policy, rope };
}

static std::set<int64_t> to_set(const std::vector<int64_t> & v) {
    return std::set<int64_t>(v.begin(), v.end());
}

static void test_agent_tool_loop_branching_and_restore(testing & t) {
    server_prefix_snapshot_store store;
    const auto fp = make_fp();

    // Shared system + conversation root prefix (40 tokens across blocks 10..13).
    std::vector<int32_t> root_tokens;
    for (int32_t i = 0; i < 40; ++i) {
        root_tokens.push_back(100 + i);
    }
    const std::vector<int64_t> root_blocks = { 10, 11, 12, 13 };
    const uint64_t root_id = store.create_snapshot(0, root_tokens, root_blocks, fp, "", 4096);
    t.assert_true("root snapshot created", root_id != 0);
    t.assert_equal("root total bytes", static_cast<size_t>(4096), store.total_bytes());

    // Fork 4 sibling tool-loop branches from the shared root.
    std::vector<uint64_t> branch_ids;
    std::vector<uint64_t> child_snap_ids;
    for (int b = 0; b < 4; ++b) {
        const auto br = store.branch_from(root_id, fp);
        t.assert_true("sibling branch ok", br.ok());
        t.assert_true("branch mounts root blocks", br.kv_block_ids == root_blocks);
        branch_ids.push_back(br.branch_id);

        // Each tool call extends root with 10 unique tokens and 2 new KV blocks.
        std::vector<int32_t> tool_tokens = root_tokens;
        for (int32_t j = 0; j < 10; ++j) {
            tool_tokens.push_back(1000 + b * 100 + j);
        }
        const std::vector<int64_t> child_new_blocks = { 100 + b * 2, 101 + b * 2 };
        const uint64_t child_id = store.create_snapshot(
                root_id, tool_tokens, child_new_blocks, fp, "", 1024);
        t.assert_true("child tool snapshot created", child_id != 0);
        child_snap_ids.push_back(child_id);

        // Verify inherited COW blocks without duplication.
        const auto * child = store.find_snapshot(child_id);
        t.assert_true("child snapshot lookup ok", child != nullptr);
        t.assert_equal("child inherits root + delta blocks", static_cast<size_t>(6), child->kv_block_ids.size());
        t.assert_equal("child parent is root", root_id, child->parent_snapshot_id);
        t.assert_equal("child token count", static_cast<size_t>(50), child->token_count);
        t.assert_equal("child token hash deterministic",
                server_prefix_snapshot_store::compute_token_hash(tool_tokens), child->token_hash);

        // Restore a continuation of the tool loop: zero re-prefill of the 50-token snapshot.
        std::vector<int32_t> next_turn = tool_tokens;
        next_turn.push_back(9001);
        next_turn.push_back(9002);
        next_turn.push_back(9003);
        const auto plan = store.restore_plan(child_id, next_turn, fp);
        t.assert_true("restore plan ok", plan.ok);
        t.assert_equal("restore matched all 50 snapshot tokens", static_cast<size_t>(50), plan.matched_tokens);
        t.assert_equal("restore saved all 50 snapshot tokens", static_cast<size_t>(50), plan.tokens_saved);
        t.assert_equal("restore delta is 3 new tokens", static_cast<size_t>(3), plan.delta_tokens_to_prefill.size());
        t.assert_equal("delta token 0", 9001, plan.delta_tokens_to_prefill[0]);
        t.assert_equal("delta token 1", 9002, plan.delta_tokens_to_prefill[1]);
        t.assert_equal("delta token 2", 9003, plan.delta_tokens_to_prefill[2]);
        t.assert_true("restore mounts all 6 COW blocks", plan.kv_block_ids_to_mount == child->kv_block_ids);
    }

    // Shared root blocks: 1 (root) + 4 (branches) + 4 (children) = 9 refs each.
    for (int64_t bid : root_blocks) {
        t.assert_equal("shared root block refcount is 9", static_cast<size_t>(9), store.block_refcount(bid));
    }

    // Partial prefix restore on pure-attention snapshot vs hybrid/SSM snapshot.
    std::vector<int32_t> diverged = root_tokens;
    diverged[35] = 77777;
    diverged.push_back(88888);
    const auto partial_plan = store.restore_plan(root_id, diverged, fp);
    t.assert_true("partial restore plan ok", partial_plan.ok);
    t.assert_equal("partial matched tokens = 35", static_cast<size_t>(35), partial_plan.matched_tokens);
    t.assert_equal("partial tokens saved = 35", static_cast<size_t>(35), partial_plan.tokens_saved);
    t.assert_equal("partial delta size = 6", static_cast<size_t>(6), partial_plan.delta_tokens_to_prefill.size());
    t.assert_true("partial mounts root blocks", partial_plan.kv_block_ids_to_mount == root_blocks);

    const uint64_t hybrid_id = store.create_snapshot(root_id, root_tokens, { 200 }, fp, "ssm-state-tag-1", 512);
    t.assert_true("hybrid snapshot created", hybrid_id != 0);
    const auto hybrid_partial = store.restore_plan(hybrid_id, diverged, fp);
    t.assert_true("hybrid partial restore plan ok status", hybrid_partial.ok);
    t.assert_equal("hybrid partial fails closed to 0 matched", static_cast<size_t>(0), hybrid_partial.matched_tokens);
    t.assert_equal("hybrid partial fails closed to 0 saved", static_cast<size_t>(0), hybrid_partial.tokens_saved);
    t.assert_true("hybrid partial mounts zero blocks", hybrid_partial.kv_block_ids_to_mount.empty());
    t.assert_equal("hybrid partial prefills all target tokens", diverged.size(), hybrid_partial.delta_tokens_to_prefill.size());

    std::vector<int32_t> hybrid_exact = root_tokens;
    hybrid_exact.push_back(555);
    const auto hybrid_full = store.restore_plan(hybrid_id, hybrid_exact, fp);
    t.assert_true("hybrid exact prefix restore ok", hybrid_full.ok);
    t.assert_equal("hybrid exact prefix matches full root", static_cast<size_t>(40), hybrid_full.matched_tokens);
    t.assert_equal("hybrid exact prefix delta is 1 token", static_cast<size_t>(1), hybrid_full.delta_tokens_to_prefill.size());
    t.assert_equal("hybrid exact prefix mounts 5 blocks", static_cast<size_t>(5), hybrid_full.kv_block_ids_to_mount.size());

    std::string err;
    t.assert_true("invariants hold after multi-branch tool loop", store.verify_invariants(&err));
}

static void test_fingerprint_mismatch_fail_closed(testing & t) {
    server_prefix_snapshot_store store;
    const auto fp = make_fp("model-A", "policy-q8", "rope-v1");
    const std::vector<int32_t> tokens = { 1, 2, 3, 4, 5 };
    const std::vector<int64_t> blocks = { 7, 8 };

    // Reject empty fingerprints on create.
    t.assert_equal("empty model fp rejected", static_cast<uint64_t>(0),
            store.create_snapshot(0, tokens, blocks, make_fp("", "policy-q8", "rope-v1"), "", 128));
    t.assert_equal("empty policy fp rejected", static_cast<uint64_t>(0),
            store.create_snapshot(0, tokens, blocks, make_fp("model-A", "", "rope-v1"), "", 128));
    t.assert_equal("empty rope fp rejected", static_cast<uint64_t>(0),
            store.create_snapshot(0, tokens, blocks, make_fp("model-A", "policy-q8", ""), "", 128));

    const uint64_t root_id = store.create_snapshot(0, tokens, blocks, fp, "", 256);
    t.assert_true("root created", root_id != 0);

    const std::vector<server_prefix_fingerprints> bad_fps = {
        make_fp("model-B", "policy-q8", "rope-v1"),
        make_fp("model-A", "policy-f16", "rope-v1"),
        make_fp("model-A", "policy-q8", "rope-v2"),
    };

    for (const auto & bad : bad_fps) {
        // create_snapshot with mismatched parent fingerprint fails closed.
        t.assert_equal("child with bad fp rejected", static_cast<uint64_t>(0),
                store.create_snapshot(root_id, { 1, 2, 3, 4, 5, 6 }, { 9 }, bad, "", 64));

        // branch_from fails closed and leaks no blocks or branch handles.
        const auto br = store.branch_from(root_id, bad);
        t.assert_true("branch_from rejects mismatched fp", !br.ok());
        t.assert_true("branch_from mismatch status", br.status == server_prefix_status::fingerprint_mismatch);
        t.assert_equal("branch_from returns branch_id=0", static_cast<uint64_t>(0), br.branch_id);
        t.assert_true("branch_from leaks no blocks", br.kv_block_ids.empty());

        // restore_plan fails closed and leaks no blocks or saved tokens.
        const auto rp = store.restore_plan(root_id, { 1, 2, 3, 4, 5, 6 }, bad);
        t.assert_true("restore_plan rejects mismatched fp", !rp.ok);
        t.assert_true("restore_plan mismatch status", rp.status == server_prefix_status::fingerprint_mismatch);
        t.assert_equal("restore_plan matched_tokens=0", static_cast<size_t>(0), rp.matched_tokens);
        t.assert_equal("restore_plan tokens_saved=0", static_cast<size_t>(0), rp.tokens_saved);
        t.assert_true("restore_plan mounts no blocks", rp.kv_block_ids_to_mount.empty());
    }

    // Also reject negative block IDs and non-prefix children.
    t.assert_equal("negative block id rejected", static_cast<uint64_t>(0),
            store.create_snapshot(0, tokens, { -1, 2 }, fp, "", 64));
    t.assert_equal("shorter child tokens rejected", static_cast<uint64_t>(0),
            store.create_snapshot(root_id, { 1, 2, 3 }, { 9 }, fp, "", 64));
    t.assert_equal("diverging child tokens rejected", static_cast<uint64_t>(0),
            store.create_snapshot(root_id, { 1, 2, 99, 4, 5, 6 }, { 9 }, fp, "", 64));

    // Missing snapshot fails closed.
    const auto missing_br = store.branch_from(999, fp);
    t.assert_true("missing snapshot branch status", missing_br.status == server_prefix_status::not_found);
    const auto missing_rp = store.restore_plan(999, tokens, fp);
    t.assert_true("missing snapshot restore status", missing_rp.status == server_prefix_status::not_found);

    t.assert_equal("no leaked branches", static_cast<size_t>(0), store.branch_count());
    t.assert_equal("root block refcount untouched", static_cast<size_t>(1), store.block_refcount(7));
    t.assert_true("invariants hold after mismatch rejections", store.verify_invariants());
}

static void test_cow_refcount_reclamation(testing & t) {
    server_prefix_snapshot_store store;
    const auto fp = make_fp();

    const uint64_t root_id = store.create_snapshot(0, { 1, 2, 3 }, { 10, 11, 12 }, fp, "", 300);
    const uint64_t snap_a  = store.create_snapshot(root_id, { 1, 2, 3, 4 }, { 20 }, fp, "", 100);
    const uint64_t snap_b  = store.create_snapshot(root_id, { 1, 2, 3, 5 }, { 30 }, fp, "", 100);
    t.assert_true("snapshots created", root_id != 0 && snap_a != 0 && snap_b != 0);

    const auto br_a = store.branch_from(snap_a, fp);
    const auto br_b = store.branch_from(snap_b, fp);
    t.assert_true("branches created", br_a.ok() && br_b.ok());

    // Shared blocks {10,11,12}: root + snap_a + snap_b + br_a + br_b = 5.
    t.assert_equal("shared block 10 rc=5", static_cast<size_t>(5), store.block_refcount(10));
    t.assert_equal("block 20 rc=2", static_cast<size_t>(2), store.block_refcount(20));
    t.assert_equal("block 30 rc=2", static_cast<size_t>(2), store.block_refcount(30));

    // Dropping branch A never reclaims shared blocks or block 20 (still held by snap_a).
    t.assert_true("release branch A reclaims nothing", store.release_branch(br_a.branch_id).empty());
    t.assert_equal("shared block 10 rc=4", static_cast<size_t>(4), store.block_refcount(10));
    t.assert_equal("block 20 rc=1", static_cast<size_t>(1), store.block_refcount(20));

    // Dropping snap_a reclaims ONLY block 20; shared blocks remain pinned by root/snap_b/br_b.
    const auto reclaimed_a = store.drop_snapshot(snap_a);
    t.assert_true("drop snap_a reclaims only block 20", to_set(reclaimed_a) == std::set<int64_t>{ 20 });
    t.assert_equal("shared block 10 rc=3", static_cast<size_t>(3), store.block_refcount(10));
    t.assert_equal("block 20 refcount is 0", static_cast<size_t>(0), store.block_refcount(20));

    // Drop root while snap_b and branch B are still alive: nothing reclaimed, snap_b reparented to 0.
    t.assert_true("drop root while live children exist reclaims nothing", store.drop_snapshot(root_id).empty());
    t.assert_equal("snap_b reparented to root=0", static_cast<uint64_t>(0), store.find_snapshot(snap_b)->parent_snapshot_id);
    t.assert_equal("shared block 10 rc=2", static_cast<size_t>(2), store.block_refcount(10));

    // Drop snap_b while branch B is still alive: branch B holds all of {10,11,12,30}.
    t.assert_true("drop snap_b while branch B live reclaims nothing", store.drop_snapshot(snap_b).empty());
    t.assert_equal("total bytes now 0", static_cast<size_t>(0), store.total_bytes());
    t.assert_equal("shared block 10 rc=1 (branch B)", static_cast<size_t>(1), store.block_refcount(10));
    t.assert_equal("block 30 rc=1 (branch B)", static_cast<size_t>(1), store.block_refcount(30));

    // Dropping branch B finally reclaims {10, 11, 12, 30}.
    const auto reclaimed_b = store.release_branch(br_b.branch_id);
    t.assert_true("release branch B reclaims remaining blocks",
            to_set(reclaimed_b) == std::set<int64_t>{ 10, 11, 12, 30 });
    t.assert_equal("tracked block count is 0", static_cast<size_t>(0), store.tracked_block_count());
    t.assert_true("double release is safe no-op", store.release_branch(br_b.branch_id).empty());
    t.assert_true("double drop is safe no-op", store.drop_snapshot(snap_b).empty());
    t.assert_true("invariants hold after full reclamation", store.verify_invariants());
}

static void test_eviction_preserves_branches_and_ancestors(testing & t) {
    server_prefix_snapshot_store store;
    const auto fp = make_fp();

    // Tree:
    //   root (100B, block 1)
    //     -> pinned_mid (100B, block 2)
    //          -> pinned_leaf (100B, block 3)  [ACTIVE BRANCH]
    //     -> old_leaf (100B, block 4)          [UNBRANCHED, OLDER]
    //     -> new_leaf (100B, block 5)          [UNBRANCHED, NEWER]
    const uint64_t root        = store.create_snapshot(0, { 1 }, { 1 }, fp, "", 100);
    const uint64_t pinned_mid  = store.create_snapshot(root, { 1, 2 }, { 2 }, fp, "", 100);
    const uint64_t pinned_leaf = store.create_snapshot(pinned_mid, { 1, 2, 3 }, { 3 }, fp, "", 100);
    const uint64_t old_leaf    = store.create_snapshot(root, { 1, 4 }, { 4 }, fp, "", 100);
    const uint64_t new_leaf    = store.create_snapshot(root, { 1, 5 }, { 5 }, fp, "", 100);

    const auto live_branch = store.branch_from(pinned_leaf, fp);
    t.assert_true("live branch created", live_branch.ok());
    t.assert_equal("initial total_bytes=500", static_cast<size_t>(500), store.total_bytes());

    // Evict down to 400B: must pick old_leaf (oldest unbranched leaf).
    const auto ev1 = store.evict_to_budget(400);
    t.assert_true("ev1 reclaims only block 4", to_set(ev1) == std::set<int64_t>{ 4 });
    t.assert_true("old_leaf evicted", store.find_snapshot(old_leaf) == nullptr);
    t.assert_true("new_leaf survives", store.find_snapshot(new_leaf) != nullptr);
    t.assert_true("pinned chain survives",
            store.find_snapshot(root) != nullptr &&
            store.find_snapshot(pinned_mid) != nullptr &&
            store.find_snapshot(pinned_leaf) != nullptr);

    // Evict down to 0B: new_leaf is evicted, pinned chain MUST remain intact.
    const auto ev2 = store.evict_to_budget(0);
    t.assert_true("ev2 reclaims only block 5", to_set(ev2) == std::set<int64_t>{ 5 });
    t.assert_equal("pinned chain keeps 300B", static_cast<size_t>(300), store.total_bytes());
    t.assert_true("root ancestor pinned", store.find_snapshot(root) != nullptr);
    t.assert_true("mid ancestor pinned", store.find_snapshot(pinned_mid) != nullptr);
    t.assert_true("branched leaf pinned", store.find_snapshot(pinned_leaf) != nullptr);
    t.assert_true("invariants hold while pinned", store.verify_invariants());

    // Release branch: now pinned_leaf -> pinned_mid -> root can all evict cleanly.
    t.assert_true("releasing branch reclaims nothing while snaps live",
            store.release_branch(live_branch.branch_id).empty());
    const auto ev3 = store.evict_to_budget(0);
    t.assert_true("ev3 reclaims blocks 1, 2, 3", to_set(ev3) == std::set<int64_t>{ 1, 2, 3 });
    t.assert_equal("store empty after eviction", static_cast<size_t>(0), store.snapshot_count());
    t.assert_equal("total bytes 0", static_cast<size_t>(0), store.total_bytes());
    t.assert_equal("tracked blocks 0", static_cast<size_t>(0), store.tracked_block_count());
    t.assert_true("invariants hold when empty", store.verify_invariants());

    // Hard budget enforcement on create_snapshot.
    store.set_max_bytes(200);
    const uint64_t s1 = store.create_snapshot(0, { 10 }, { 50 }, fp, "", 150);
    t.assert_true("s1 fits in 200B budget", s1 != 0);
    t.assert_equal("s2 rejected when exceeding 200B budget", static_cast<uint64_t>(0),
            store.create_snapshot(s1, { 10, 11 }, { 51 }, fp, "", 60));
    t.assert_true("invariants hold after budget rejection", store.verify_invariants());
}

static void test_fuzz_1500_steps(testing & t) {
    server_prefix_snapshot_store store;
    std::mt19937_64 rng(0x4b563038534e4150ULL); // "KV08SNAP"

    const std::vector<server_prefix_fingerprints> fps = {
        make_fp("model-A", "kv-q8", "rope-1"),
        make_fp("model-B", "kv-q4", "rope-2"),
    };

    std::vector<uint64_t> live_snaps;
    std::vector<uint64_t> live_branches;
    std::unordered_map<uint64_t, server_prefix_fingerprints> snap_fps;
    std::unordered_map<uint64_t, std::vector<int32_t>> snap_tokens;

    int invariant_ok_steps = 0;
    bool all_ok = true;

    for (int step = 0; step < 1500; ++step) {
        const uint64_t op = rng() % 100;

        if (op < 35) {
            // Create snapshot (root or extending a live snapshot).
            uint64_t parent_id = 0;
            std::vector<int32_t> tokens;
            server_prefix_fingerprints fp = fps[rng() % fps.size()];
            if (!live_snaps.empty() && (rng() % 3) != 0) {
                parent_id = live_snaps[rng() % live_snaps.size()];
                tokens = snap_tokens[parent_id];
                fp = snap_fps[parent_id];
                // Occasionally try a mismatched parent fingerprint (must fail closed).
                if ((rng() % 10) == 0) {
                    const server_prefix_fingerprints bad_fp = make_fp("model-X", fp.kv_policy_fingerprint, fp.rope_fingerprint);
                    const uint64_t rejected = store.create_snapshot(parent_id, tokens, { 999 }, bad_fp, "", 64);
                    if (rejected != 0) {
                        all_ok = false;
                        break;
                    }
                }
            }
            const size_t add_toks = 1 + (rng() % 6);
            for (size_t i = 0; i < add_toks; ++i) {
                tokens.push_back(static_cast<int32_t>(rng() % 500));
            }
            std::vector<int64_t> blocks;
            const size_t n_blocks = 1 + (rng() % 4);
            for (size_t i = 0; i < n_blocks; ++i) {
                blocks.push_back(static_cast<int64_t>(rng() % 32));
            }
            const std::string tag = (rng() % 4) == 0 ? "ssm-tag" : "";
            const size_t bytes = 64 + static_cast<size_t>(rng() % 256);
            const uint64_t sid = store.create_snapshot(parent_id, tokens, blocks, fp, tag, bytes);
            if (sid == 0) {
                all_ok = false;
                break;
            }
            live_snaps.push_back(sid);
            snap_fps[sid] = fp;
            snap_tokens[sid] = std::move(tokens);
        } else if (op < 55 && !live_snaps.empty()) {
            // Branch from a live snapshot.
            const uint64_t sid = live_snaps[rng() % live_snaps.size()];
            const bool mismatch = (rng() % 5) == 0;
            const auto fp = mismatch ? make_fp("wrong", "kv-q8", "rope-1") : snap_fps[sid];
            const auto br = store.branch_from(sid, fp);
            if (mismatch) {
                if (br.ok()) {
                    all_ok = false;
                    break;
                }
            } else {
                if (!br.ok()) {
                    all_ok = false;
                    break;
                }
                live_branches.push_back(br.branch_id);
            }
        } else if (op < 70 && !live_snaps.empty()) {
            // Restore plan against a live snapshot.
            const uint64_t sid = live_snaps[rng() % live_snaps.size()];
            const auto & base = snap_tokens[sid];
            std::vector<int32_t> target = base;
            if ((rng() % 2) == 0 && !target.empty()) {
                target[rng() % target.size()] += 1;
            }
            target.push_back(static_cast<int32_t>(rng() % 500));
            const bool mismatch = (rng() % 5) == 0;
            const auto fp = mismatch ? make_fp("model-A", "wrong-kv", "rope-1") : snap_fps[sid];
            const auto rp = store.restore_plan(sid, target, fp);
            if (mismatch) {
                if (rp.ok || !rp.kv_block_ids_to_mount.empty()) {
                    all_ok = false;
                    break;
                }
            } else {
                if (!rp.ok || rp.matched_tokens != rp.tokens_saved ||
                    rp.matched_tokens + rp.delta_tokens_to_prefill.size() != target.size()) {
                    all_ok = false;
                    break;
                }
            }
        } else if (op < 82 && !live_branches.empty()) {
            // Release a branch.
            const size_t idx = rng() % live_branches.size();
            const uint64_t bid = live_branches[idx];
            store.release_branch(bid);
            live_branches.erase(live_branches.begin() + static_cast<std::ptrdiff_t>(idx));
        } else if (op < 92 && !live_snaps.empty()) {
            // Drop a snapshot.
            const size_t idx = rng() % live_snaps.size();
            const uint64_t sid = live_snaps[idx];
            store.drop_snapshot(sid);
            live_snaps.erase(live_snaps.begin() + static_cast<std::ptrdiff_t>(idx));
            snap_fps.erase(sid);
            snap_tokens.erase(sid);
        } else {
            // Evict to a random byte budget.
            const size_t budget = static_cast<size_t>(rng() % 2048);
            store.evict_to_budget(budget);
            // Sync live_snaps tracking list with survivors.
            std::vector<uint64_t> surviving;
            surviving.reserve(live_snaps.size());
            for (uint64_t sid : live_snaps) {
                if (store.find_snapshot(sid) != nullptr) {
                    surviving.push_back(sid);
                } else {
                    snap_fps.erase(sid);
                    snap_tokens.erase(sid);
                }
            }
            live_snaps = std::move(surviving);
        }

        std::string err;
        if (!store.verify_invariants(&err)) {
            t.log("fuzz invariant failed at step " + std::to_string(step) + ": " + err);
            all_ok = false;
            break;
        }
        ++invariant_ok_steps;
    }

    t.assert_true("all 1500 fuzz steps succeeded", all_ok);
    t.assert_equal("verify_invariants passed at every step", 1500, invariant_ok_steps);

    // Full teardown must reclaim everything to zero.
    for (uint64_t bid : live_branches) {
        store.release_branch(bid);
    }
    store.evict_to_budget(0);
    t.assert_equal("teardown leaves 0 snapshots", static_cast<size_t>(0), store.snapshot_count());
    t.assert_equal("teardown leaves 0 branches", static_cast<size_t>(0), store.branch_count());
    t.assert_equal("teardown leaves 0 tracked blocks", static_cast<size_t>(0), store.tracked_block_count());
    t.assert_equal("teardown leaves 0 bytes", static_cast<size_t>(0), store.total_bytes());
    t.assert_true("invariants hold after teardown", store.verify_invariants());
}

static void test_kv06_paged_offload_tiering_and_fail_closed(testing & t) {
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() /
        ("sandrune-kv06-test-" + std::to_string(server_kv_paged_detail::get_pid_u64()));
    {
        server_kv_paged_offload offload;
        t.assert_true("kv06 init succeeds", offload.init(dir, 2048, true));

        const std::vector<int32_t> tok_a(32, 7);
        const std::vector<int32_t> tok_b(32, 9);
        const std::vector<int32_t> tok_c(32, 11);
        const std::vector<uint8_t> tgt_a(700, 0xA5);
        const std::vector<uint8_t> dft_a(100, 0x3C);
        const std::vector<uint8_t> tgt_b(900, 0x5A);
        const std::vector<uint8_t> tgt_c(900, 0xCC);

        const std::array<uint8_t, 32> empty_digest {};
        const uint64_t id_a = offload.demote_to_nvme(tok_a, "pol-1", -1, empty_digest, tgt_a, dft_a);
        t.assert_true("demote A succeeds", id_a != 0);
        t.assert_equal("cur bytes after A", static_cast<size_t>(800), offload.current_bytes());

        const uint64_t id_b = offload.demote_to_nvme(tok_b, "pol-1", -1, empty_digest, tgt_b, {});
        t.assert_true("demote B succeeds", id_b != 0);
        t.assert_equal("cur bytes after A+B", static_cast<size_t>(1700), offload.current_bytes());

        // Policy / draft isolation: wrong policy or wrong has_draft must not match.
        auto miss_pol = offload.find_best_match(tok_a, "pol-2", -1, empty_digest, true, 16, 0, 0);
        t.assert_equal("wrong policy rejected", static_cast<uint64_t>(0), miss_pol.swap_id);
        auto miss_dft = offload.find_best_match(tok_a, "pol-1", -1, empty_digest, false, 16, 0, 0);
        t.assert_equal("wrong has_draft rejected", static_cast<uint64_t>(0), miss_dft.swap_id);

        // Exact match promotes A and verifies byte-for-byte integrity.
        auto hit_a = offload.find_best_match(tok_a, "pol-1", -1, empty_digest, true, 16, 0, 0);
        t.assert_equal("hit A swap_id", id_a, hit_a.swap_id);
        t.assert_equal("hit A lcp", static_cast<size_t>(32), hit_a.lcp);

        std::vector<int32_t> out_tok;
        std::vector<uint8_t> out_tgt, out_dft;
        t.assert_true("promote A succeeds", offload.promote_from_nvme(id_a, out_tok, out_tgt, out_dft));
        t.assert_true("promoted tgt matches", out_tgt == tgt_a);
        t.assert_true("promoted dft matches", out_dft == dft_a);

        // Promoting A moved A to MRU; demoting C (900 B) must evict B (LRU) and keep A!
        const uint64_t id_c = offload.demote_to_nvme(tok_c, "pol-1", -1, empty_digest, tgt_c, {});
        t.assert_true("demote C succeeds", id_c != 0);
        t.assert_true("budget respected after LRU eviction", offload.current_bytes() <= 2048);
        t.assert_equal("evicted count == 1", static_cast<uint64_t>(1), offload.stats().nvme_evictions);
        t.assert_equal("A survived LRU eviction", id_a,
                       offload.find_best_match(tok_a, "pol-1", -1, empty_digest, true, 16, 0, 0).swap_id);
        t.assert_equal("B was evicted", static_cast<uint64_t>(0),
                       offload.find_best_match(tok_b, "pol-1", -1, empty_digest, false, 16, 0, 0).swap_id);

        // Corrupt swap file for C on disk -> promote must fail closed and drop entry.
        const std::filesystem::path c_path = dir / ("kvswap_" + std::to_string(id_c) + ".bin");
        FILE * fp = std::fopen(c_path.string().c_str(), "r+b");
        t.assert_true("corrupt target opened", fp != nullptr);
        if (fp != nullptr) {
            std::fseek(fp, 40, SEEK_SET);
            const uint8_t flipped = 0x00;
            std::fwrite(&flipped, 1, 1, fp);
            std::fclose(fp);
        }
        t.assert_true("corrupt promote fails closed", !offload.promote_from_nvme(id_c, out_tok, out_tgt, out_dft));
        t.assert_equal("corrupt drop recorded", static_cast<uint64_t>(1), offload.stats().nvme_corrupt_drops);

        // Oversized entry > max_nvme_bytes fails closed cleanly.
        const std::vector<uint8_t> huge(4096, 0xFF);
        t.assert_equal("oversized demote rejected", static_cast<uint64_t>(0),
                       offload.demote_to_nvme(tok_b, "pol-1", -1, empty_digest, huge, {}));
    }
    // Destructor must clean up the owned swap directory.
    std::error_code ec;
    t.assert_true("owned swap dir cleaned on teardown", !std::filesystem::exists(dir, ec));
}

int main() {
    testing t;
    t.test("agent_tool_loop_branching_and_restore", test_agent_tool_loop_branching_and_restore);
    t.test("fingerprint_mismatch_fail_closed", test_fingerprint_mismatch_fail_closed);
    t.test("cow_refcount_reclamation", test_cow_refcount_reclamation);
    t.test("eviction_preserves_branches_and_ancestors", test_eviction_preserves_branches_and_ancestors);
    t.test("fuzz_1500_steps", test_fuzz_1500_steps);
    t.test("kv06_paged_offload_tiering_and_fail_closed", test_kv06_paged_offload_tiering_and_fail_closed);
    return t.summary();
}
