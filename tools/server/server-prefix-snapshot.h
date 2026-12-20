#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// KV-08: Header-only immutable copy-on-write (COW) full-prefix snapshot,
// branch, and restore store for multi-turn agent tool loops.
//
// Design invariants:
//   1. Every live snapshot holds a deduplicated set of non-negative KV block
//      IDs (inheriting its parent's block IDs without duplicating KV storage).
//   2. block_refcount[id] equals the exact count of live snapshots plus live
//      branches referencing block `id`. Zero-count entries are erased.
//   3. branch_from() and restore_plan() fail closed unless all three
//      fingerprints (model, kv_policy, rope) are non-empty and match exactly.
//   4. Hybrid/SSM snapshots (non-empty recurrent_state_tag) only permit full
//      snapshot-end restore matches; partial prefix rollback fails closed to
//      zero matched tokens because recurrent state is only valid at token_count.
//   5. evict_to_budget() only evicts oldest unbranched leaf snapshots, keeping
//      active branches and every ancestor of surviving snapshots pinned.
//   6. total_bytes equals the exact sum of byte_size across all live snapshots.
//   7. Snapshot parent links form a strict DAG ordered by created_tick.

struct server_prefix_fingerprints {
    std::string model_fingerprint;
    std::string kv_policy_fingerprint;
    std::string rope_fingerprint;

    bool is_valid() const {
        return !model_fingerprint.empty() &&
               !kv_policy_fingerprint.empty() &&
               !rope_fingerprint.empty();
    }

    bool matches(const server_prefix_fingerprints & other) const {
        return is_valid() && other.is_valid() &&
               model_fingerprint == other.model_fingerprint &&
               kv_policy_fingerprint == other.kv_policy_fingerprint &&
               rope_fingerprint == other.rope_fingerprint;
    }
};

enum class server_prefix_status {
    ok = 0,
    invalid_argument,
    not_found,
    fingerprint_mismatch,
    budget_exceeded,
};

struct server_prefix_snapshot {
    uint64_t             snapshot_id         = 0;
    uint64_t             parent_snapshot_id  = 0;
    std::string          model_fingerprint;
    std::string          kv_policy_fingerprint;
    std::string          rope_fingerprint;
    size_t               token_count         = 0;
    uint64_t             token_hash          = 0;
    std::vector<int32_t> tokens;
    std::vector<int64_t> kv_block_ids;
    std::string          recurrent_state_tag;
    size_t               byte_size           = 0;
    uint64_t             created_tick        = 0;
    size_t               active_branch_count = 0;
    size_t               child_count         = 0;

    server_prefix_fingerprints fingerprints() const {
        return { model_fingerprint, kv_policy_fingerprint, rope_fingerprint };
    }
};

struct server_prefix_branch {
    uint64_t             branch_id          = 0;
    uint64_t             source_snapshot_id = 0;
    std::vector<int64_t> kv_block_ids;
};

struct server_prefix_branch_result {
    server_prefix_status status      = server_prefix_status::invalid_argument;
    uint64_t             branch_id   = 0;
    uint64_t             snapshot_id = 0;
    std::vector<int64_t> kv_block_ids;

    bool ok() const {
        return status == server_prefix_status::ok && branch_id != 0;
    }
};

struct server_prefix_restore_plan {
    bool                 ok     = false;
    server_prefix_status status = server_prefix_status::invalid_argument;
    size_t               matched_tokens = 0;
    size_t               tokens_saved   = 0;
    std::vector<int32_t> delta_tokens_to_prefill;
    std::vector<int64_t> kv_block_ids_to_mount;
};

class server_prefix_snapshot_store {
public:
    explicit server_prefix_snapshot_store(size_t max_bytes = 0)
        : max_bytes_(max_bytes) {}

    // Deterministic 64-bit FNV-1a digest over little-endian 32-bit token IDs.
    static uint64_t compute_token_hash(const std::vector<int32_t> & tokens) {
        constexpr uint64_t fnv_offset = 14695981039346656037ULL;
        constexpr uint64_t fnv_prime  = 1099511628211ULL;
        uint64_t h = fnv_offset;
        for (int32_t tok : tokens) {
            const uint32_t u = static_cast<uint32_t>(tok);
            for (int shift = 0; shift < 32; shift += 8) {
                h ^= static_cast<uint64_t>((u >> shift) & 0xffU);
                h *= fnv_prime;
            }
        }
        return h;
    }

    // Creates an immutable COW prefix snapshot.
    // Returns the new snapshot_id (>= 1), or 0 on invalid input, mismatched
    // parent fingerprints, non-prefix token sequence, or budget failure.
    uint64_t create_snapshot(
            uint64_t                           parent_id,
            const std::vector<int32_t> &       tokens,
            const std::vector<int64_t> &       kv_block_ids,
            const server_prefix_fingerprints & fingerprints,
            const std::string &                recurrent_state_tag = "",
            size_t                             byte_size           = 0) {
        if (!fingerprints.is_valid()) {
            return 0;
        }
        if (next_snapshot_id_ == std::numeric_limits<uint64_t>::max() ||
            next_tick_ == std::numeric_limits<uint64_t>::max()) {
            return 0;
        }
        if (byte_size > std::numeric_limits<size_t>::max() - total_bytes_) {
            return 0;
        }
        if (max_bytes_ > 0 &&
            (byte_size > max_bytes_ || total_bytes_ > max_bytes_ - byte_size)) {
            return 0;
        }

        const server_prefix_snapshot * parent = nullptr;
        if (parent_id != 0) {
            auto it = snapshots_.find(parent_id);
            if (it == snapshots_.end()) {
                return 0;
            }
            parent = &it->second;
            if (!fingerprints.matches(parent->fingerprints())) {
                return 0;
            }
            if (tokens.size() < parent->tokens.size()) {
                return 0;
            }
            for (size_t i = 0; i < parent->tokens.size(); ++i) {
                if (tokens[i] != parent->tokens[i]) {
                    return 0;
                }
            }
        }

        std::vector<int64_t> merged_blocks;
        std::unordered_set<int64_t> seen;
        const size_t reserve_n = kv_block_ids.size() + (parent ? parent->kv_block_ids.size() : 0);
        merged_blocks.reserve(reserve_n);
        seen.reserve(reserve_n);

        if (parent != nullptr) {
            for (int64_t bid : parent->kv_block_ids) {
                if (seen.insert(bid).second) {
                    merged_blocks.push_back(bid);
                }
            }
        }
        for (int64_t bid : kv_block_ids) {
            if (bid < 0) {
                return 0;
            }
            if (seen.insert(bid).second) {
                merged_blocks.push_back(bid);
            }
        }

        // Guard against refcount overflow before mutating any state.
        for (int64_t bid : merged_blocks) {
            auto rc_it = block_refcount_.find(bid);
            if (rc_it != block_refcount_.end() &&
                rc_it->second == std::numeric_limits<size_t>::max()) {
                return 0;
            }
        }

        server_prefix_snapshot snap;
        snap.snapshot_id           = next_snapshot_id_++;
        snap.parent_snapshot_id    = parent_id;
        snap.model_fingerprint     = fingerprints.model_fingerprint;
        snap.kv_policy_fingerprint = fingerprints.kv_policy_fingerprint;
        snap.rope_fingerprint      = fingerprints.rope_fingerprint;
        snap.token_count           = tokens.size();
        snap.token_hash            = compute_token_hash(tokens);
        snap.tokens                = tokens;
        snap.kv_block_ids          = std::move(merged_blocks);
        snap.recurrent_state_tag   = recurrent_state_tag;
        snap.byte_size             = byte_size;
        snap.created_tick          = next_tick_++;

        for (int64_t bid : snap.kv_block_ids) {
            block_refcount_[bid] += 1;
        }
        if (parent_id != 0) {
            snapshots_[parent_id].child_count += 1;
        }
        total_bytes_ += byte_size;

        const uint64_t id = snap.snapshot_id;
        snapshots_.emplace(id, std::move(snap));
        return id;
    }

    // Creates a writable branch handle sharing the snapshot's COW KV blocks.
    // Fails closed if the snapshot is missing or any fingerprint mismatches.
    server_prefix_branch_result branch_from(
            uint64_t                           snapshot_id,
            const server_prefix_fingerprints & expected_fingerprints) {
        server_prefix_branch_result res;
        if (snapshot_id == 0 || !expected_fingerprints.is_valid()) {
            res.status = server_prefix_status::invalid_argument;
            return res;
        }
        auto it = snapshots_.find(snapshot_id);
        if (it == snapshots_.end()) {
            res.status = server_prefix_status::not_found;
            return res;
        }
        server_prefix_snapshot & snap = it->second;
        if (!expected_fingerprints.matches(snap.fingerprints())) {
            res.status = server_prefix_status::fingerprint_mismatch;
            return res;
        }
        if (next_branch_id_ == std::numeric_limits<uint64_t>::max()) {
            res.status = server_prefix_status::budget_exceeded;
            return res;
        }
        for (int64_t bid : snap.kv_block_ids) {
            auto rc_it = block_refcount_.find(bid);
            if (rc_it != block_refcount_.end() &&
                rc_it->second == std::numeric_limits<size_t>::max()) {
                res.status = server_prefix_status::budget_exceeded;
                return res;
            }
        }

        const uint64_t bid_handle = next_branch_id_++;
        server_prefix_branch branch;
        branch.branch_id          = bid_handle;
        branch.source_snapshot_id = snapshot_id;
        branch.kv_block_ids       = snap.kv_block_ids;

        for (int64_t block_id : branch.kv_block_ids) {
            block_refcount_[block_id] += 1;
        }
        snap.active_branch_count += 1;

        res.status       = server_prefix_status::ok;
        res.branch_id    = bid_handle;
        res.snapshot_id  = snapshot_id;
        res.kv_block_ids = branch.kv_block_ids;
        branches_.emplace(bid_handle, std::move(branch));
        return res;
    }

    // Computes a restore plan for target_tokens against snapshot_id.
    // Fails closed on missing snapshot or any fingerprint mismatch.
    // For hybrid/SSM snapshots (non-empty recurrent_state_tag), only full
    // prefix matches (lcp == snapshot.token_count) mount blocks.
    server_prefix_restore_plan restore_plan(
            uint64_t                           snapshot_id,
            const std::vector<int32_t> &       target_tokens,
            const server_prefix_fingerprints & expected_fingerprints) const {
        server_prefix_restore_plan plan;
        if (snapshot_id == 0 || !expected_fingerprints.is_valid()) {
            plan.status = server_prefix_status::invalid_argument;
            return plan;
        }
        auto it = snapshots_.find(snapshot_id);
        if (it == snapshots_.end()) {
            plan.status = server_prefix_status::not_found;
            return plan;
        }
        const server_prefix_snapshot & snap = it->second;
        if (!expected_fingerprints.matches(snap.fingerprints())) {
            plan.status = server_prefix_status::fingerprint_mismatch;
            return plan;
        }

        const size_t min_len = std::min(snap.tokens.size(), target_tokens.size());
        size_t lcp = 0;
        while (lcp < min_len && snap.tokens[lcp] == target_tokens[lcp]) {
            ++lcp;
        }

        plan.ok     = true;
        plan.status = server_prefix_status::ok;

        const bool is_hybrid_or_recurrent = !snap.recurrent_state_tag.empty();
        if (lcp == 0 || (is_hybrid_or_recurrent && lcp < snap.tokens.size())) {
            plan.matched_tokens          = 0;
            plan.tokens_saved            = 0;
            plan.delta_tokens_to_prefill = target_tokens;
            return plan;
        }

        plan.matched_tokens = lcp;
        plan.tokens_saved   = lcp;
        plan.delta_tokens_to_prefill.assign(
                target_tokens.begin() + static_cast<std::ptrdiff_t>(lcp),
                target_tokens.end());
        plan.kv_block_ids_to_mount = snap.kv_block_ids;
        return plan;
    }

    // Releases a live branch handle, decrementing COW refcounts.
    // Returns ONLY the kv_block_ids whose refcount dropped to 0.
    std::vector<int64_t> release_branch(uint64_t branch_id) {
        std::vector<int64_t> reclaimed;
        auto it = branches_.find(branch_id);
        if (it == branches_.end()) {
            return reclaimed;
        }

        const uint64_t src_id = it->second.source_snapshot_id;
        auto snap_it = snapshots_.find(src_id);
        if (snap_it != snapshots_.end() && snap_it->second.active_branch_count > 0) {
            snap_it->second.active_branch_count -= 1;
        }

        release_blocks(it->second.kv_block_ids, reclaimed);
        branches_.erase(it);
        return reclaimed;
    }

    // Drops a snapshot, reparenting any direct child snapshots to the dropped
    // snapshot's parent to keep the DAG connected and acyclic. Live branches
    // keep their own COW refcounts intact.
    // Returns ONLY the kv_block_ids whose refcount dropped to 0.
    std::vector<int64_t> drop_snapshot(uint64_t snapshot_id) {
        std::vector<int64_t> reclaimed;
        auto it = snapshots_.find(snapshot_id);
        if (it == snapshots_.end()) {
            return reclaimed;
        }

        const uint64_t parent_id = it->second.parent_snapshot_id;
        const size_t   drop_size = it->second.byte_size;
        std::vector<int64_t> drop_blocks = std::move(it->second.kv_block_ids);
        snapshots_.erase(it);

        size_t adopted_children = 0;
        for (auto & kv : snapshots_) {
            if (kv.second.parent_snapshot_id == snapshot_id) {
                kv.second.parent_snapshot_id = parent_id;
                ++adopted_children;
            }
        }
        if (parent_id != 0) {
            auto parent_it = snapshots_.find(parent_id);
            if (parent_it != snapshots_.end()) {
                if (parent_it->second.child_count > 0) {
                    parent_it->second.child_count -= 1;
                }
                parent_it->second.child_count += adopted_children;
            }
        }

        if (total_bytes_ >= drop_size) {
            total_bytes_ -= drop_size;
        } else {
            total_bytes_ = 0;
        }

        release_blocks(drop_blocks, reclaimed);
        return reclaimed;
    }

    // Evicts oldest unbranched leaf snapshots until total_bytes <= max_bytes.
    // Active branches and ancestors of surviving snapshots remain pinned.
    // Returns ONLY the kv_block_ids whose refcount dropped to 0.
    std::vector<int64_t> evict_to_budget(size_t max_bytes) {
        std::vector<int64_t> reclaimed;
        while (total_bytes_ > max_bytes) {
            uint64_t victim_id   = 0;
            uint64_t victim_tick = std::numeric_limits<uint64_t>::max();

            for (const auto & kv : snapshots_) {
                const server_prefix_snapshot & snap = kv.second;
                if (snap.child_count != 0 || snap.active_branch_count != 0) {
                    continue;
                }
                if (victim_id == 0 ||
                    snap.created_tick < victim_tick ||
                    (snap.created_tick == victim_tick && snap.snapshot_id < victim_id)) {
                    victim_id   = snap.snapshot_id;
                    victim_tick = snap.created_tick;
                }
            }

            if (victim_id == 0) {
                break;
            }

            std::vector<int64_t> step_reclaimed = drop_snapshot(victim_id);
            reclaimed.insert(reclaimed.end(), step_reclaimed.begin(), step_reclaimed.end());
        }
        return reclaimed;
    }

    // Verifies exact COW refcount accounting, DAG acyclicity, parent/child and
    // branch counters, token hash/count integrity, and exact total_bytes.
    bool verify_invariants(std::string * err = nullptr) const {
        auto fail = [&](const std::string & msg) {
            if (err != nullptr) {
                *err = msg;
            }
            return false;
        };

        std::unordered_map<int64_t, size_t> expected_rc;
        std::unordered_map<uint64_t, size_t> expected_children;
        std::unordered_map<uint64_t, size_t> expected_branches;
        size_t expected_bytes = 0;

        for (const auto & kv : snapshots_) {
            const uint64_t id = kv.first;
            const server_prefix_snapshot & snap = kv.second;
            if (id == 0 || snap.snapshot_id != id) {
                return fail("snapshot id mismatch or zero id");
            }
            if (!snap.fingerprints().is_valid()) {
                return fail("invalid snapshot fingerprints");
            }
            if (snap.token_count != snap.tokens.size()) {
                return fail("token_count does not match tokens.size()");
            }
            if (snap.token_hash != compute_token_hash(snap.tokens)) {
                return fail("token_hash mismatch");
            }
            if (snap.byte_size > std::numeric_limits<size_t>::max() - expected_bytes) {
                return fail("total_bytes overflow");
            }
            expected_bytes += snap.byte_size;

            std::unordered_set<int64_t> seen;
            for (int64_t bid : snap.kv_block_ids) {
                if (bid < 0) {
                    return fail("negative kv_block_id in snapshot");
                }
                if (!seen.insert(bid).second) {
                    return fail("duplicate kv_block_id in snapshot");
                }
                expected_rc[bid] += 1;
            }

            if (snap.parent_snapshot_id != 0) {
                auto pit = snapshots_.find(snap.parent_snapshot_id);
                if (pit == snapshots_.end()) {
                    return fail("dangling parent_snapshot_id");
                }
                if (pit->second.created_tick >= snap.created_tick) {
                    return fail("DAG tick ordering violated");
                }
                expected_children[snap.parent_snapshot_id] += 1;
            }
        }

        // Verify strict DAG acyclicity by walking parent links from every node.
        for (const auto & kv : snapshots_) {
            std::unordered_set<uint64_t> visited;
            uint64_t cur = kv.first;
            while (cur != 0) {
                if (!visited.insert(cur).second) {
                    return fail("cycle detected in snapshot DAG");
                }
                auto it = snapshots_.find(cur);
                if (it == snapshots_.end()) {
                    return fail("dangling ancestor during cycle check");
                }
                cur = it->second.parent_snapshot_id;
            }
        }

        for (const auto & kv : branches_) {
            const uint64_t id = kv.first;
            const server_prefix_branch & branch = kv.second;
            if (id == 0 || branch.branch_id != id) {
                return fail("branch id mismatch or zero id");
            }
            std::unordered_set<int64_t> seen;
            for (int64_t bid : branch.kv_block_ids) {
                if (bid < 0) {
                    return fail("negative kv_block_id in branch");
                }
                if (!seen.insert(bid).second) {
                    return fail("duplicate kv_block_id in branch");
                }
                expected_rc[bid] += 1;
            }
            if (snapshots_.find(branch.source_snapshot_id) != snapshots_.end()) {
                expected_branches[branch.source_snapshot_id] += 1;
            }
        }

        for (const auto & kv : snapshots_) {
            const uint64_t id = kv.first;
            const server_prefix_snapshot & snap = kv.second;
            const size_t exp_c = expected_children.count(id) ? expected_children[id] : 0;
            const size_t exp_b = expected_branches.count(id) ? expected_branches[id] : 0;
            if (snap.child_count != exp_c) {
                return fail("child_count mismatch");
            }
            if (snap.active_branch_count != exp_b) {
                return fail("active_branch_count mismatch");
            }
        }

        if (expected_bytes != total_bytes_) {
            return fail("total_bytes accounting mismatch");
        }
        if (expected_rc.size() != block_refcount_.size()) {
            return fail("block_refcount key set size mismatch");
        }
        for (const auto & kv : expected_rc) {
            auto it = block_refcount_.find(kv.first);
            if (it == block_refcount_.end() || it->second != kv.second) {
                return fail("block_refcount value mismatch");
            }
        }
        for (const auto & kv : block_refcount_) {
            if (kv.second == 0) {
                return fail("zero refcount entry retained in block_refcount");
            }
        }

        return true;
    }

    const server_prefix_snapshot * find_snapshot(uint64_t snapshot_id) const {
        auto it = snapshots_.find(snapshot_id);
        return it == snapshots_.end() ? nullptr : &it->second;
    }

    size_t block_refcount(int64_t block_id) const {
        auto it = block_refcount_.find(block_id);
        return it == block_refcount_.end() ? 0 : it->second;
    }

    size_t snapshot_count() const { return snapshots_.size(); }
    size_t branch_count() const { return branches_.size(); }
    size_t tracked_block_count() const { return block_refcount_.size(); }
    size_t total_bytes() const { return total_bytes_; }
    size_t max_bytes() const { return max_bytes_; }

    void set_max_bytes(size_t max_bytes) { max_bytes_ = max_bytes; }

private:
    void release_blocks(const std::vector<int64_t> & blocks, std::vector<int64_t> & reclaimed) {
        for (int64_t bid : blocks) {
            auto rc_it = block_refcount_.find(bid);
            if (rc_it == block_refcount_.end()) {
                continue;
            }
            if (rc_it->second <= 1) {
                block_refcount_.erase(rc_it);
                reclaimed.push_back(bid);
            } else {
                rc_it->second -= 1;
            }
        }
    }

    size_t max_bytes_        = 0;
    size_t total_bytes_      = 0;
    uint64_t next_snapshot_id_ = 1;
    uint64_t next_branch_id_   = 1;
    uint64_t next_tick_        = 1;

    std::unordered_map<uint64_t, server_prefix_snapshot> snapshots_;
    std::unordered_map<uint64_t, server_prefix_branch>   branches_;
    std::unordered_map<int64_t, size_t>                  block_refcount_;
};
