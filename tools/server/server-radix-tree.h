#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

// Block-granular copy-on-write (COW) radix prefix tree for KV cache sharing
// across concurrent server slots and branching agent forks.
//
// Design properties:
// - Header-only and self-contained (zero dependency on llama.h / common.h).
// - All cached edges are aligned to block_size tokens (default: 16).
//   Fail-closed if block_size <= 0 (is_valid() == false, mutations rejected).
// - Strict policy_fingerprint isolation: each distinct fingerprint owns a
//   disjoint root subtree, so mismatched KV dtype / RoPE / model / LoRA /
//   kloop plan fingerprints can never share or split nodes.
// - Explicit root-to-node pinning via ref_count = self_pins + sum(child.ref).
//   Edge splits preserve existing node_id handles and propagate ref_count.
// - LRU eviction reclaims only unpinned (ref_count == 0) leaf nodes until
//   total_blocks <= max_blocks, returning reclaimed kv_block_id handles.
//   If all remaining blocks are pinned, eviction returns cleanly without
//   corrupting tree invariants.

class server_radix_tree {
public:
    using token_t       = int32_t; // matches llama_token
    using kv_block_id_t = int64_t;
    using node_id_t     = uint64_t;

    static constexpr node_id_t     INVALID_NODE  = 0;
    static constexpr kv_block_id_t INVALID_BLOCK = -1;

    struct node {
        node_id_t                             id               = INVALID_NODE;
        node_id_t                             parent           = INVALID_NODE;
        std::string                           policy_fingerprint;
        std::vector<token_t>                  tokens;       // length == kv_block_ids.size() * block_size
        std::vector<kv_block_id_t>            kv_block_ids; // one handle per aligned block
        uint64_t                              ref_count        = 0; // self_pins + sum(children.ref_count)
        uint64_t                              self_pins        = 0; // direct pins on this node
        uint64_t                              last_access_tick = 0;
        uint64_t                              hit_count        = 0;
        std::map<std::vector<token_t>, node_id_t> children; // keyed by full first block of child edge

        bool is_root() const { return parent == INVALID_NODE; }
        bool is_leaf() const { return children.empty(); }
        size_t n_blocks() const { return kv_block_ids.size(); }
    };

    struct insert_result {
        bool                       ok              = false;
        node_id_t                  leaf_node       = INVALID_NODE;
        size_t                     reused_blocks   = 0;
        size_t                     inserted_blocks = 0;
        std::vector<kv_block_id_t> kv_block_ids; // full aligned handle sequence in tree
    };

    struct match_result {
        size_t                     matched_tokens = 0;
        std::vector<kv_block_id_t> kv_block_ids;
        node_id_t                  leaf_node      = INVALID_NODE;

        size_t matched_blocks() const { return kv_block_ids.size(); }
    };

    explicit server_radix_tree(int32_t block_size = 16, size_t max_blocks = 4096)
        : block_size_(block_size > 0 ? static_cast<size_t>(block_size) : 0),
          max_blocks_(max_blocks),
          valid_(block_size > 0) {}

    bool   is_valid() const { return valid_; }
    size_t block_size() const { return block_size_; }
    size_t max_blocks() const { return max_blocks_; }
    size_t total_blocks() const { return total_blocks_; }
    size_t node_count() const { return nodes_.size(); }
    size_t policy_count() const { return roots_.size(); }
    uint64_t current_tick() const { return tick_; }

    const node * get_node(node_id_t id) const {
        const auto it = nodes_.find(id);
        return it == nodes_.end() ? nullptr : &it->second;
    }

    size_t pinned_blocks() const {
        size_t count = 0;
        for (const auto & kv : nodes_) {
            if (kv.second.ref_count > 0) {
                count += kv.second.n_blocks();
            }
        }
        return count;
    }

    void set_max_blocks(size_t max_blocks) {
        max_blocks_ = max_blocks;
    }

    // Inserts block-aligned tokens into the policy_fingerprint subtree.
    // Unaligned trailing tokens (tokens.size() % block_size) are ignored.
    // kv_block_ids.size() must equal tokens.size() / block_size.
    // Already-cached prefix blocks are shared (hit_count incremented, existing
    // kv_block_id handles preserved). Fails closed (leaves tree untouched) on
    // invalid block_size, mismatched vector size, negative block id, or
    // duplicate/colliding block ids in the newly inserted suffix.
    insert_result insert(
            const std::vector<token_t> &       tokens,
            const std::vector<kv_block_id_t> & kv_block_ids,
            const std::string &                policy_fingerprint = "") {
        insert_result res;
        if (!valid_) {
            return res;
        }

        const size_t n_blocks = tokens.size() / block_size_;
        if (kv_block_ids.size() != n_blocks) {
            return res;
        }
        if (n_blocks == 0) {
            res.ok = true;
            return res;
        }

        // Phase 1: read-only walk to locate exact split point and matched block count.
        node_id_t cur_id            = INVALID_NODE;
        size_t    matched_blocks    = 0;
        size_t    split_edge_blocks = 0;
        node_id_t split_child_id    = INVALID_NODE;

        const auto root_it = roots_.find(policy_fingerprint);
        if (root_it != roots_.end()) {
            cur_id = root_it->second;
            while (matched_blocks < n_blocks) {
                const node & cur = nodes_.at(cur_id);
                const std::vector<token_t> key = make_block_key(tokens, matched_blocks);
                const auto child_it = cur.children.find(key);
                if (child_it == cur.children.end()) {
                    break;
                }
                const node_id_t child_id = child_it->second;
                const node & child = nodes_.at(child_id);
                const size_t edge_blocks = child.n_blocks();
                const size_t max_cmp = std::min(edge_blocks, n_blocks - matched_blocks);
                const size_t common = count_matching_blocks(tokens, matched_blocks, child.tokens, max_cmp);
                if (common == 0) {
                    break;
                }
                matched_blocks += common;
                if (common < edge_blocks) {
                    split_child_id    = child_id;
                    split_edge_blocks = common;
                    break;
                }
                cur_id = child_id;
            }
        }

        // Phase 2: validate all newly adopted block ids before mutating anything.
        if (matched_blocks < n_blocks) {
            std::unordered_set<kv_block_id_t> suffix_seen;
            suffix_seen.reserve(n_blocks - matched_blocks);
            for (size_t b = matched_blocks; b < n_blocks; ++b) {
                const kv_block_id_t blk = kv_block_ids[b];
                if (blk < 0) {
                    return res;
                }
                if (!suffix_seen.insert(blk).second) {
                    return res;
                }
                if (live_block_ids_.find(blk) != live_block_ids_.end()) {
                    return res;
                }
            }
        }

        // Phase 3: ensure policy root exists.
        if (root_it == roots_.end()) {
            cur_id = create_root(policy_fingerprint);
        }

        // Phase 4: walk again to record hits, update LRU ticks, and collect reused blocks.
        res.kv_block_ids.reserve(n_blocks);
        const uint64_t now_tick = next_tick();
        node_id_t walk_id = roots_.at(policy_fingerprint);
        nodes_.at(walk_id).last_access_tick = now_tick;

        size_t walked_blocks = 0;
        while (walked_blocks < matched_blocks) {
            node & parent = nodes_.at(walk_id);
            const std::vector<token_t> key = make_block_key(tokens, walked_blocks);
            const node_id_t child_id = parent.children.at(key);
            node & child = nodes_.at(child_id);
            const size_t edge_blocks = child.n_blocks();
            const size_t take = std::min(edge_blocks, matched_blocks - walked_blocks);

            child.last_access_tick = now_tick;
            saturating_inc(child.hit_count);
            for (size_t b = 0; b < take; ++b) {
                res.kv_block_ids.push_back(child.kv_block_ids[b]);
            }

            walked_blocks += take;
            if (take < edge_blocks) {
                // Should match Phase 1 split point exactly.
                break;
            }
            walk_id = child_id;
        }

        // Phase 5: split edge if the shared prefix ended inside an existing node.
        node_id_t attach_parent_id = walk_id;
        if (split_child_id != INVALID_NODE) {
            attach_parent_id = split_node(split_child_id, split_edge_blocks, now_tick);
        }

        // Phase 6: append new leaf node for the uncached suffix (if any).
        res.reused_blocks = matched_blocks;
        if (matched_blocks < n_blocks) {
            const size_t suffix_blocks = n_blocks - matched_blocks;
            const size_t tok_begin     = matched_blocks * block_size_;
            const size_t tok_end       = n_blocks * block_size_;

            node leaf;
            leaf.id                 = allocate_node_id();
            leaf.parent             = attach_parent_id;
            leaf.policy_fingerprint = policy_fingerprint;
            leaf.tokens.assign(tokens.begin() + static_cast<ptrdiff_t>(tok_begin),
                               tokens.begin() + static_cast<ptrdiff_t>(tok_end));
            leaf.kv_block_ids.assign(kv_block_ids.begin() + static_cast<ptrdiff_t>(matched_blocks),
                                     kv_block_ids.begin() + static_cast<ptrdiff_t>(n_blocks));
            leaf.ref_count        = 0;
            leaf.self_pins        = 0;
            leaf.last_access_tick = now_tick;
            leaf.hit_count        = 0;

            const std::vector<token_t> first_blk = make_block_key(leaf.tokens, 0);
            const node_id_t leaf_id              = leaf.id;
            const auto ins_child = nodes_.at(attach_parent_id).children.emplace(first_blk, leaf_id);
            if (!ins_child.second) {
                return insert_result{};
            }
            for (const kv_block_id_t blk : leaf.kv_block_ids) {
                live_block_ids_.insert(blk);
                res.kv_block_ids.push_back(blk);
            }
            nodes_.emplace(leaf_id, std::move(leaf));

            total_blocks_ += suffix_blocks;
            res.inserted_blocks = suffix_blocks;
            res.leaf_node       = leaf_id;
        } else {
            res.leaf_node = attach_parent_id;
        }

        res.ok = true;
        return res;
    }

    // Matches the longest block-aligned prefix under policy_fingerprint.
    // Updates LRU ticks and hit_count on every matched node.
    match_result match_prefix(
            const std::vector<token_t> & tokens,
            const std::string &          policy_fingerprint = "") {
        return match_prefix_impl(tokens, policy_fingerprint, true);
    }

    // Read-only variant that does not mutate LRU ticks or hit counters.
    match_result peek_prefix(
            const std::vector<token_t> & tokens,
            const std::string &          policy_fingerprint = "") const {
        match_result res;
        if (!valid_) {
            return res;
        }
        const size_t n_blocks = tokens.size() / block_size_;
        if (n_blocks == 0) {
            return res;
        }
        const auto root_it = roots_.find(policy_fingerprint);
        if (root_it == roots_.end()) {
            return res;
        }

        node_id_t cur_id         = root_it->second;
        size_t    matched_blocks = 0;
        while (matched_blocks < n_blocks) {
            const node & cur = nodes_.at(cur_id);
            const auto child_it = cur.children.find(make_block_key(tokens, matched_blocks));
            if (child_it == cur.children.end()) {
                break;
            }
            const node_id_t child_id = child_it->second;
            const node & child = nodes_.at(child_id);
            const size_t edge_blocks = child.n_blocks();
            const size_t max_cmp = std::min(edge_blocks, n_blocks - matched_blocks);
            const size_t common = count_matching_blocks(tokens, matched_blocks, child.tokens, max_cmp);
            if (common == 0) {
                break;
            }
            for (size_t b = 0; b < common; ++b) {
                res.kv_block_ids.push_back(child.kv_block_ids[b]);
            }
            matched_blocks += common;
            res.leaf_node = child_id;
            if (common < edge_blocks) {
                break;
            }
            cur_id = child_id;
        }
        res.matched_tokens = matched_blocks * block_size_;
        return res;
    }

    // Increments ref_count along the root-to-node path so no ancestor or leaf
    // on this branch can be evicted until unpin() is called.
    bool pin(node_id_t id) {
        if (!valid_ || id == INVALID_NODE) {
            return false;
        }
        const auto target_it = nodes_.find(id);
        if (target_it == nodes_.end()) {
            return false;
        }

        // Check overflow along the entire path before mutating.
        if (target_it->second.self_pins == std::numeric_limits<uint64_t>::max()) {
            return false;
        }
        node_id_t check_id = id;
        while (check_id != INVALID_NODE) {
            const node & cur = nodes_.at(check_id);
            if (cur.ref_count == std::numeric_limits<uint64_t>::max()) {
                return false;
            }
            check_id = cur.parent;
        }

        const uint64_t now_tick = next_tick();
        target_it->second.self_pins += 1;

        node_id_t cur_id = id;
        while (cur_id != INVALID_NODE) {
            node & cur = nodes_.at(cur_id);
            cur.ref_count += 1;
            cur.last_access_tick = now_tick;
            cur_id = cur.parent;
        }
        return true;
    }

    // Decrements ref_count along the root-to-node path.
    // Fails closed if id is unknown or has no direct pin (self_pins == 0).
    bool unpin(node_id_t id) {
        if (!valid_ || id == INVALID_NODE) {
            return false;
        }
        const auto target_it = nodes_.find(id);
        if (target_it == nodes_.end() || target_it->second.self_pins == 0) {
            return false;
        }

        // Validate every ancestor has ref_count > 0 before mutating.
        node_id_t check_id = id;
        while (check_id != INVALID_NODE) {
            const node & cur = nodes_.at(check_id);
            if (cur.ref_count == 0) {
                return false;
            }
            check_id = cur.parent;
        }

        target_it->second.self_pins -= 1;

        node_id_t cur_id = id;
        while (cur_id != INVALID_NODE) {
            node & cur = nodes_.at(cur_id);
            cur.ref_count -= 1;
            cur_id = cur.parent;
        }
        return true;
    }

    // Evicts unpinned (ref_count == 0) leaf nodes in LRU order until
    // total_blocks() <= max_blocks(). Returns the reclaimed kv_block_ids.
    // Stops cleanly with partial/empty result if all remaining leaves are pinned.
    std::vector<kv_block_id_t> evict_to_budget() {
        std::vector<kv_block_id_t> reclaimed;
        if (!valid_) {
            return reclaimed;
        }

        while (total_blocks_ > max_blocks_) {
            const node_id_t victim_id = find_lru_unpinned_leaf();
            if (victim_id == INVALID_NODE) {
                break;
            }

            node victim = std::move(nodes_.at(victim_id));
            nodes_.erase(victim_id);

            for (const kv_block_id_t blk : victim.kv_block_ids) {
                live_block_ids_.erase(blk);
                reclaimed.push_back(blk);
            }
            total_blocks_ -= victim.kv_block_ids.size();

            if (victim.parent == INVALID_NODE || victim.tokens.size() < block_size_) {
                continue;
            }

            const auto parent_it = nodes_.find(victim.parent);
            if (parent_it == nodes_.end()) {
                continue;
            }
            node & parent = parent_it->second;
            parent.children.erase(make_block_key(victim.tokens, 0));

            if (parent.is_root()) {
                if (parent.children.empty() && parent.ref_count == 0) {
                    const std::string fp = parent.policy_fingerprint;
                    nodes_.erase(parent.id);
                    roots_.erase(fp);
                }
            } else if (parent.children.size() == 1 && parent.self_pins == 0) {
                coalesce_with_only_child(parent.id);
            }
        }

        return reclaimed;
    }

    // Verifies all structural, ownership, ref_count, and accounting invariants.
    // Returns false if any invariant is violated (including invalid block_size).
    bool verify_invariants() const {
        if (!valid_ || block_size_ == 0) {
            return false;
        }

        std::unordered_set<node_id_t>     visited;
        std::unordered_set<kv_block_id_t> seen_blocks;
        size_t                            counted_blocks = 0;

        for (const auto & root_entry : roots_) {
            const std::string & fp      = root_entry.first;
            const node_id_t     root_id = root_entry.second;
            if (root_id == INVALID_NODE) {
                return false;
            }
            const auto root_it = nodes_.find(root_id);
            if (root_it == nodes_.end()) {
                return false;
            }
            const node & root = root_it->second;
            if (root.id != root_id || !root.is_root()) {
                return false;
            }
            if (root.policy_fingerprint != fp) {
                return false;
            }
            if (!root.tokens.empty() || !root.kv_block_ids.empty()) {
                return false;
            }
            if (root.self_pins != 0 || root.children.empty()) {
                return false;
            }

            uint64_t root_ref = 0;
            if (!verify_subtree(root_id, INVALID_NODE, fp, visited, seen_blocks, counted_blocks, root_ref)) {
                return false;
            }
        }

        if (visited.size() != nodes_.size()) {
            return false;
        }
        if (counted_blocks != total_blocks_) {
            return false;
        }
        if (seen_blocks.size() != live_block_ids_.size()) {
            return false;
        }
        for (const kv_block_id_t blk : seen_blocks) {
            if (live_block_ids_.find(blk) == live_block_ids_.end()) {
                return false;
            }
        }
        return true;
    }

private:
    size_t                                   block_size_   = 0;
    size_t                                   max_blocks_   = 0;
    bool                                     valid_        = false;
    size_t                                   total_blocks_ = 0;
    uint64_t                                 tick_         = 0;
    node_id_t                                next_node_id_ = 1;
    std::unordered_map<std::string, node_id_t> roots_;
    std::unordered_map<node_id_t, node>      nodes_;
    std::unordered_set<kv_block_id_t>        live_block_ids_;

    static void saturating_inc(uint64_t & v) {
        if (v < std::numeric_limits<uint64_t>::max()) {
            v += 1;
        }
    }

    uint64_t next_tick() {
        saturating_inc(tick_);
        return tick_;
    }

    node_id_t allocate_node_id() {
        node_id_t id = next_node_id_;
        next_node_id_ += 1;
        if (next_node_id_ == INVALID_NODE) {
            next_node_id_ = 1;
        }
        while (nodes_.find(id) != nodes_.end() || id == INVALID_NODE) {
            id = next_node_id_;
            next_node_id_ += 1;
        }
        return id;
    }

    node_id_t create_root(const std::string & policy_fingerprint) {
        node root;
        root.id                 = allocate_node_id();
        root.parent             = INVALID_NODE;
        root.policy_fingerprint = policy_fingerprint;
        root.last_access_tick   = tick_;
        const node_id_t id      = root.id;
        roots_.emplace(policy_fingerprint, id);
        nodes_.emplace(id, std::move(root));
        return id;
    }

    std::vector<token_t> make_block_key(
            const std::vector<token_t> & tokens,
            size_t                       block_offset) const {
        const size_t begin = block_offset * block_size_;
        return std::vector<token_t>(
                tokens.begin() + static_cast<ptrdiff_t>(begin),
                tokens.begin() + static_cast<ptrdiff_t>(begin + block_size_));
    }

    size_t count_matching_blocks(
            const std::vector<token_t> & query,
            size_t                       query_block_offset,
            const std::vector<token_t> & edge_tokens,
            size_t                       max_blocks_to_cmp) const {
        size_t matched = 0;
        for (size_t b = 0; b < max_blocks_to_cmp; ++b) {
            const size_t q_off = (query_block_offset + b) * block_size_;
            const size_t e_off = b * block_size_;
            bool eq = true;
            for (size_t i = 0; i < block_size_; ++i) {
                if (query[q_off + i] != edge_tokens[e_off + i]) {
                    eq = false;
                    break;
                }
            }
            if (!eq) {
                break;
            }
            matched += 1;
        }
        return matched;
    }

    // Splits existing child_id after split_blocks full blocks.
    // The new internal prefix node receives a new node_id and inherits
    // child_id's ref_count and hit_count. child_id keeps its original node_id,
    // children, self_pins, and ref_count so all external pin handles remain valid.
    node_id_t split_node(node_id_t child_id, size_t split_blocks, uint64_t now_tick) {
        node & orig = nodes_.at(child_id);
        const node_id_t parent_id = orig.parent;
        const size_t split_tokens = split_blocks * block_size_;

        node mid;
        mid.id                 = allocate_node_id();
        mid.parent             = parent_id;
        mid.policy_fingerprint = orig.policy_fingerprint;
        mid.tokens.assign(orig.tokens.begin(), orig.tokens.begin() + static_cast<ptrdiff_t>(split_tokens));
        mid.kv_block_ids.assign(orig.kv_block_ids.begin(),
                                orig.kv_block_ids.begin() + static_cast<ptrdiff_t>(split_blocks));
        mid.ref_count        = orig.ref_count;
        mid.self_pins        = 0;
        mid.last_access_tick = now_tick;
        mid.hit_count        = orig.hit_count;

        const std::vector<token_t> mid_first_blk = make_block_key(mid.tokens, 0);
        const node_id_t mid_id                   = mid.id;

        orig.tokens.erase(orig.tokens.begin(), orig.tokens.begin() + static_cast<ptrdiff_t>(split_tokens));
        orig.kv_block_ids.erase(orig.kv_block_ids.begin(),
                                orig.kv_block_ids.begin() + static_cast<ptrdiff_t>(split_blocks));
        orig.parent = mid_id;

        const std::vector<token_t> orig_suffix_first_blk = make_block_key(orig.tokens, 0);
        mid.children.emplace(orig_suffix_first_blk, child_id);

        nodes_.at(parent_id).children[mid_first_blk] = mid_id;
        nodes_.emplace(mid_id, std::move(mid));
        return mid_id;
    }

    // Merges a non-root single-child internal node (with self_pins == 0) into its
    // only child. The child keeps its node_id so any pins on it remain valid.
    void coalesce_with_only_child(node_id_t parent_id) {
        node & parent = nodes_.at(parent_id);
        const node_id_t grandparent_id = parent.parent;
        const node_id_t child_id       = parent.children.begin()->second;
        node & child                   = nodes_.at(child_id);

        std::vector<token_t> merged_tokens;
        merged_tokens.reserve(parent.tokens.size() + child.tokens.size());
        merged_tokens.insert(merged_tokens.end(), parent.tokens.begin(), parent.tokens.end());
        merged_tokens.insert(merged_tokens.end(), child.tokens.begin(), child.tokens.end());

        std::vector<kv_block_id_t> merged_blocks;
        merged_blocks.reserve(parent.kv_block_ids.size() + child.kv_block_ids.size());
        merged_blocks.insert(merged_blocks.end(), parent.kv_block_ids.begin(), parent.kv_block_ids.end());
        merged_blocks.insert(merged_blocks.end(), child.kv_block_ids.begin(), child.kv_block_ids.end());

        const std::vector<token_t> edge_key = make_block_key(parent.tokens, 0);
        child.tokens           = std::move(merged_tokens);
        child.kv_block_ids     = std::move(merged_blocks);
        child.parent           = grandparent_id;
        child.last_access_tick = std::max(child.last_access_tick, parent.last_access_tick);
        child.hit_count        = std::max(child.hit_count, parent.hit_count);

        nodes_.at(grandparent_id).children[edge_key] = child_id;
        nodes_.erase(parent_id);
    }

    match_result match_prefix_impl(
            const std::vector<token_t> & tokens,
            const std::string &          policy_fingerprint,
            bool                         update_stats) {
        match_result res;
        if (!valid_) {
            return res;
        }
        const size_t n_blocks = tokens.size() / block_size_;
        if (n_blocks == 0) {
            return res;
        }
        const auto root_it = roots_.find(policy_fingerprint);
        if (root_it == roots_.end()) {
            return res;
        }

        const uint64_t now_tick = update_stats ? next_tick() : tick_;
        node_id_t cur_id        = root_it->second;
        if (update_stats) {
            nodes_.at(cur_id).last_access_tick = now_tick;
        }

        size_t matched_blocks = 0;
        while (matched_blocks < n_blocks) {
            node & cur = nodes_.at(cur_id);
            const auto child_it = cur.children.find(make_block_key(tokens, matched_blocks));
            if (child_it == cur.children.end()) {
                break;
            }
            const node_id_t child_id = child_it->second;
            node & child = nodes_.at(child_id);
            const size_t edge_blocks = child.n_blocks();
            const size_t max_cmp = std::min(edge_blocks, n_blocks - matched_blocks);
            const size_t common = count_matching_blocks(tokens, matched_blocks, child.tokens, max_cmp);
            if (common == 0) {
                break;
            }
            if (update_stats) {
                child.last_access_tick = now_tick;
                saturating_inc(child.hit_count);
            }
            for (size_t b = 0; b < common; ++b) {
                res.kv_block_ids.push_back(child.kv_block_ids[b]);
            }
            matched_blocks += common;
            res.leaf_node = child_id;
            if (common < edge_blocks) {
                break;
            }
            cur_id = child_id;
        }

        res.matched_tokens = matched_blocks * block_size_;
        return res;
    }

    node_id_t find_lru_unpinned_leaf() const {
        node_id_t best_id   = INVALID_NODE;
        uint64_t  best_tick = std::numeric_limits<uint64_t>::max();

        for (const auto & kv : nodes_) {
            const node & n = kv.second;
            if (n.is_root() || !n.is_leaf() || n.ref_count > 0) {
                continue;
            }
            if (best_id == INVALID_NODE ||
                n.last_access_tick < best_tick ||
                (n.last_access_tick == best_tick && n.id < best_id)) {
                best_id   = n.id;
                best_tick = n.last_access_tick;
            }
        }
        return best_id;
    }

    bool verify_subtree(
            node_id_t                           id,
            node_id_t                           expected_parent,
            const std::string &                 expected_fp,
            std::unordered_set<node_id_t> &     visited,
            std::unordered_set<kv_block_id_t> & seen_blocks,
            size_t &                            counted_blocks,
            uint64_t &                          out_ref_count) const {
        if (!visited.insert(id).second) {
            return false;
        }
        const auto it = nodes_.find(id);
        if (it == nodes_.end()) {
            return false;
        }
        const node & cur = it->second;
        if (cur.id != id || cur.parent != expected_parent || cur.policy_fingerprint != expected_fp) {
            return false;
        }

        if (!cur.is_root()) {
            if (cur.tokens.empty() || cur.tokens.size() % block_size_ != 0) {
                return false;
            }
            if (cur.kv_block_ids.size() != cur.tokens.size() / block_size_) {
                return false;
            }
            for (const kv_block_id_t blk : cur.kv_block_ids) {
                if (blk < 0 || !seen_blocks.insert(blk).second) {
                    return false;
                }
            }
            counted_blocks += cur.kv_block_ids.size();
        }

        uint64_t child_ref_sum = 0;
        for (const auto & edge : cur.children) {
            const std::vector<token_t> & edge_key = edge.first;
            const node_id_t              child_id = edge.second;
            if (child_id == INVALID_NODE || edge_key.size() != block_size_) {
                return false;
            }
            const auto child_it = nodes_.find(child_id);
            if (child_it == nodes_.end()) {
                return false;
            }
            const node & child = child_it->second;
            if (child.tokens.size() < block_size_ ||
                !std::equal(edge_key.begin(), edge_key.end(), child.tokens.begin())) {
                return false;
            }
            uint64_t child_ref = 0;
            if (!verify_subtree(child_id, id, expected_fp, visited, seen_blocks, counted_blocks, child_ref)) {
                return false;
            }
            if (cur.ref_count < child_ref) {
                return false;
            }
            if (child_ref > std::numeric_limits<uint64_t>::max() - child_ref_sum) {
                return false;
            }
            child_ref_sum += child_ref;
        }

        if (cur.self_pins > std::numeric_limits<uint64_t>::max() - child_ref_sum) {
            return false;
        }
        if (cur.ref_count != cur.self_pins + child_ref_sum) {
            return false;
        }
        out_ref_count = cur.ref_count;
        return true;
    }
};
