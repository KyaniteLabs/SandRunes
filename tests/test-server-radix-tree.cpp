#include "server-radix-tree.h"
#include "server-shared-prefix.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

int g_failures = 0;
int g_checks   = 0;

void check(bool cond, const char * expr, int line) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

std::vector<server_radix_tree::token_t> make_tokens(int32_t start, size_t count) {
    std::vector<server_radix_tree::token_t> out(count);
    for (size_t i = 0; i < count; ++i) {
        out[i] = start + static_cast<int32_t>(i);
    }
    return out;
}

std::vector<server_radix_tree::kv_block_id_t> alloc_blocks(int64_t & next_blk, size_t n_blocks) {
    std::vector<server_radix_tree::kv_block_id_t> out(n_blocks);
    for (size_t i = 0; i < n_blocks; ++i) {
        out[i] = next_blk++;
    }
    return out;
}

void test_invalid_block_size_fails_closed() {
    for (int32_t bad_bs : { 0, -1, -16 }) {
        server_radix_tree tree(bad_bs, 64);
        CHECK(!tree.is_valid());
        CHECK(tree.block_size() == 0);
        CHECK(!tree.verify_invariants());

        const auto toks = make_tokens(1, 16);
        const std::vector<server_radix_tree::kv_block_id_t> blks = { 0 };
        const auto ins = tree.insert(toks, blks, "fp");
        CHECK(!ins.ok);
        CHECK(ins.leaf_node == server_radix_tree::INVALID_NODE);
        CHECK(tree.total_blocks() == 0);

        const auto m = tree.match_prefix(toks, "fp");
        CHECK(m.matched_tokens == 0);
        CHECK(m.kv_block_ids.empty());
        CHECK(m.leaf_node == server_radix_tree::INVALID_NODE);

        CHECK(!tree.pin(1));
        CHECK(!tree.unpin(1));
        CHECK(tree.evict_to_budget().empty());
    }
}

void test_insert_validation_and_unaligned_tail() {
    server_radix_tree tree(16, 64);
    CHECK(tree.is_valid());
    CHECK(tree.verify_invariants());

    // Fewer than one full block: ok no-op.
    const auto short_toks = make_tokens(10, 15);
    const auto r_short = tree.insert(short_toks, {}, "p0");
    CHECK(r_short.ok);
    CHECK(r_short.inserted_blocks == 0);
    CHECK(r_short.reused_blocks == 0);
    CHECK(r_short.leaf_node == server_radix_tree::INVALID_NODE);
    CHECK(tree.total_blocks() == 0);
    CHECK(tree.verify_invariants());

    // Mismatched block handle count: rejected cleanly.
    const auto toks_32 = make_tokens(100, 32);
    CHECK(!tree.insert(toks_32, { 0 }, "p0").ok);
    CHECK(!tree.insert(toks_32, { 0, 1, 2 }, "p0").ok);
    CHECK(tree.total_blocks() == 0);
    CHECK(tree.verify_invariants());

    // Negative or duplicate block handle: rejected cleanly.
    CHECK(!tree.insert(toks_32, { 0, -5 }, "p0").ok);
    CHECK(!tree.insert(toks_32, { 7, 7 }, "p0").ok);
    CHECK(tree.total_blocks() == 0);
    CHECK(tree.verify_invariants());

    // Unaligned trailing tokens (39 = 2 * 16 + 7) cache only 2 full blocks.
    const auto toks_39 = make_tokens(100, 39);
    const auto r_ok = tree.insert(toks_39, { 10, 11 }, "p0");
    CHECK(r_ok.ok);
    CHECK(r_ok.inserted_blocks == 2);
    CHECK(r_ok.reused_blocks == 0);
    CHECK(tree.total_blocks() == 2);
    CHECK(tree.verify_invariants());

    // Colliding block id in new suffix leaves tree completely untouched (including hit_count).
    const auto node_before = *tree.get_node(r_ok.leaf_node);
    auto toks_fork = toks_32;
    toks_fork.resize(48);
    for (size_t i = 32; i < 48; ++i) {
        toks_fork[i] = 9000 + static_cast<int32_t>(i);
    }
    const auto r_collide = tree.insert(toks_fork, { 99, 98, 10 }, "p0");
    CHECK(!r_collide.ok);
    CHECK(tree.total_blocks() == 2);
    CHECK(tree.get_node(r_ok.leaf_node)->hit_count == node_before.hit_count);
    CHECK(tree.get_node(r_ok.leaf_node)->last_access_tick == node_before.last_access_tick);
    CHECK(tree.verify_invariants());
}

void test_shared_system_prompt_and_agent_forks() {
    const size_t bs = 16;
    server_radix_tree tree(static_cast<int32_t>(bs), 256);
    int64_t next_blk = 100;

    // 12-block shared system prompt (192 tokens) + 4-block unique suffix per branch.
    // Expected prefill block savings across 4 branches:
    //   branch 0: 0 / 16 reused
    //   branch 1: 12 / 16 reused (75%)
    //   branch 2: 12 / 16 reused (75%)
    //   branch 3: 12 / 16 reused (75%)
    //   total:    36 / 64 reused = 56.25% (> 50%)
    const size_t sys_blocks    = 12;
    const size_t branch_blocks = 4;
    const auto sys_toks = make_tokens(1000, sys_blocks * bs);
    const std::string fp = "model=qwen3|kv=q8_0|rope=default";

    size_t total_prompt_blocks = 0;
    size_t total_reused_blocks = 0;
    std::vector<server_radix_tree::node_id_t> branch_nodes;
    std::vector<std::vector<server_radix_tree::token_t>> branch_prompts;
    std::vector<std::vector<server_radix_tree::kv_block_id_t>> branch_expected_sys;

    for (int b = 0; b < 4; ++b) {
        auto prompt = sys_toks;
        auto suffix = make_tokens(5000 + b * 200, branch_blocks * bs);
        prompt.insert(prompt.end(), suffix.begin(), suffix.end());
        branch_prompts.push_back(prompt);

        const auto pre_match = tree.match_prefix(prompt, fp);
        if (b == 0) {
            CHECK(pre_match.matched_tokens == 0);
            CHECK(pre_match.kv_block_ids.empty());
        } else {
            CHECK(pre_match.matched_tokens == sys_blocks * bs);
            CHECK(pre_match.matched_blocks() == sys_blocks);
            CHECK(pre_match.kv_block_ids == branch_expected_sys.front());
        }

        const auto new_blks = alloc_blocks(next_blk, sys_blocks + branch_blocks);
        const auto ins = tree.insert(prompt, new_blks, fp);
        CHECK(ins.ok);
        CHECK(ins.reused_blocks == (b == 0 ? 0u : sys_blocks));
        CHECK(ins.inserted_blocks == (b == 0 ? sys_blocks + branch_blocks : branch_blocks));
        CHECK(ins.kv_block_ids.size() == sys_blocks + branch_blocks);

        if (b == 0) {
            std::vector<server_radix_tree::kv_block_id_t> sys_ids(
                    ins.kv_block_ids.begin(),
                    ins.kv_block_ids.begin() + static_cast<ptrdiff_t>(sys_blocks));
            branch_expected_sys.push_back(sys_ids);
            // Pin branch 0 before subsequent edge splits to prove handle stability.
            CHECK(tree.pin(ins.leaf_node));
        } else {
            std::vector<server_radix_tree::kv_block_id_t> got_sys(
                    ins.kv_block_ids.begin(),
                    ins.kv_block_ids.begin() + static_cast<ptrdiff_t>(sys_blocks));
            CHECK(got_sys == branch_expected_sys.front());
        }

        branch_nodes.push_back(ins.leaf_node);
        total_prompt_blocks += sys_blocks + branch_blocks;
        total_reused_blocks += ins.reused_blocks;
        CHECK(tree.verify_invariants());
    }

    // Strictly > 50% prefill block savings.
    CHECK(total_reused_blocks * 2 > total_prompt_blocks);
    // Exact block count: 12 shared + 4 * 4 unique = 28 (never duplicated).
    CHECK(tree.total_blocks() == sys_blocks + 4 * branch_blocks);

    // Branch 0 handle remained valid and pinned across the edge split.
    const auto * b0 = tree.get_node(branch_nodes[0]);
    CHECK(b0 != nullptr);
    CHECK(b0->ref_count == 1);
    CHECK(b0->self_pins == 1);
    CHECK(b0->n_blocks() == branch_blocks);
    const auto * sys_node = tree.get_node(b0->parent);
    CHECK(sys_node != nullptr);
    CHECK(sys_node->n_blocks() == sys_blocks);
    CHECK(sys_node->ref_count == 1);
    CHECK(sys_node->hit_count >= 3);

    // Full exact match on every branch.
    for (int b = 0; b < 4; ++b) {
        const auto m = tree.match_prefix(branch_prompts[b], fp);
        CHECK(m.matched_tokens == (sys_blocks + branch_blocks) * bs);
        CHECK(m.leaf_node == branch_nodes[b]);
    }

    // Inserting exact prefix of an already-split edge returns exact node without growth.
    const auto sys_ins = tree.insert(sys_toks, alloc_blocks(next_blk, sys_blocks), fp);
    CHECK(sys_ins.ok);
    CHECK(sys_ins.reused_blocks == sys_blocks);
    CHECK(sys_ins.inserted_blocks == 0);
    CHECK(sys_ins.leaf_node == sys_node->id);
    CHECK(tree.total_blocks() == sys_blocks + 4 * branch_blocks);

    // Partial-edge split when inserting a shorter prefix into an unsplit branch leaf.
    auto mid_prefix = sys_toks;
    const auto mid_extra = make_tokens(5000 + 1 * 200, 2 * bs);
    mid_prefix.insert(mid_prefix.end(), mid_extra.begin(), mid_extra.end());
    const auto mid_ins = tree.insert(mid_prefix, alloc_blocks(next_blk, sys_blocks + 2), fp);
    CHECK(mid_ins.ok);
    CHECK(mid_ins.reused_blocks == sys_blocks + 2);
    CHECK(mid_ins.inserted_blocks == 0);
    CHECK(mid_ins.leaf_node != branch_nodes[1]);
    CHECK(tree.get_node(mid_ins.leaf_node)->n_blocks() == 2);
    CHECK(tree.get_node(branch_nodes[1])->parent == mid_ins.leaf_node);
    CHECK(tree.get_node(branch_nodes[1])->n_blocks() == 2);
    CHECK(tree.total_blocks() == sys_blocks + 4 * branch_blocks);

    CHECK(tree.unpin(branch_nodes[0]));
    CHECK(tree.pinned_blocks() == 0);
    CHECK(tree.verify_invariants());
}

void test_policy_fingerprint_isolation() {
    server_radix_tree tree(16, 128);
    int64_t next_blk = 0;

    const auto toks = make_tokens(42, 64);
    const std::string fp_q8   = "model=m1|kv=q8_0|rope=10000|kloop=0";
    const std::string fp_f16  = "model=m1|kv=f16|rope=10000|kloop=0";
    const std::string fp_rope = "model=m1|kv=q8_0|rope=1000000|kloop=0";
    const std::string fp_kloop = "model=m1|kv=q8_0|rope=10000|kloop=2";

    const auto r1 = tree.insert(toks, alloc_blocks(next_blk, 4), fp_q8);
    CHECK(r1.ok);
    CHECK(r1.inserted_blocks == 4);

    // Mismatched KV / RoPE / kloop policies MUST NOT match or share nodes.
    CHECK(tree.match_prefix(toks, fp_f16).matched_tokens == 0);
    CHECK(tree.match_prefix(toks, fp_rope).matched_tokens == 0);
    CHECK(tree.match_prefix(toks, fp_kloop).matched_tokens == 0);
    CHECK(tree.match_prefix(toks, "").matched_tokens == 0);

    const auto r2 = tree.insert(toks, alloc_blocks(next_blk, 4), fp_f16);
    const auto r3 = tree.insert(toks, alloc_blocks(next_blk, 4), fp_rope);
    CHECK(r2.ok && r2.reused_blocks == 0 && r2.inserted_blocks == 4);
    CHECK(r3.ok && r3.reused_blocks == 0 && r3.inserted_blocks == 4);
    CHECK(r1.leaf_node != r2.leaf_node);
    CHECK(r2.leaf_node != r3.leaf_node);
    CHECK(r1.kv_block_ids != r2.kv_block_ids);
    CHECK(tree.policy_count() == 3);
    CHECK(tree.total_blocks() == 12);
    CHECK(tree.verify_invariants());
}

void test_pin_unpin_cow_eviction() {
    server_radix_tree tree(16, 4);
    int64_t next_blk = 1000;

    // Shared 2-block prefix, plus three 2-block branches -> total 8 blocks (budget = 4).
    const auto prefix = make_tokens(1, 32);
    auto make_branch = [&](int32_t seed) {
        auto t = prefix;
        auto s = make_tokens(seed, 32);
        t.insert(t.end(), s.begin(), s.end());
        return t;
    };

    const auto b_old_pinned = tree.insert(make_branch(100), alloc_blocks(next_blk, 4), "p");
    const auto b_lru        = tree.insert(make_branch(200), alloc_blocks(next_blk, 4), "p");
    const auto b_mru        = tree.insert(make_branch(300), alloc_blocks(next_blk, 4), "p");
    CHECK(b_old_pinned.ok && b_lru.ok && b_mru.ok);
    CHECK(tree.total_blocks() == 8);

    // Pin the OLDEST branch (lowest initial tick) and double-pin test.
    CHECK(tree.pin(b_old_pinned.leaf_node));
    CHECK(tree.pin(b_old_pinned.leaf_node));
    CHECK(tree.get_node(b_old_pinned.leaf_node)->ref_count == 2);
    CHECK(tree.pinned_blocks() == 4); // 2 shared prefix + 2 pinned leaf

    // Double-unpin beyond self_pins fails closed after 2 unpins.
    CHECK(!tree.unpin(server_radix_tree::INVALID_NODE));
    CHECK(!tree.unpin(999999));

    // Touch b_mru so b_lru is strictly older among unpinned leaves.
    CHECK(tree.match_prefix(make_branch(300), "p").matched_tokens == 64);

    // Evict to budget 4: must evict b_lru first, then b_mru, NEVER b_old_pinned or prefix.
    const auto freed = tree.evict_to_budget();
    CHECK(freed.size() == 4);
    CHECK(tree.total_blocks() == 4);
    CHECK(tree.get_node(b_lru.leaf_node) == nullptr);
    CHECK(tree.get_node(b_mru.leaf_node) == nullptr);
    CHECK(tree.get_node(b_old_pinned.leaf_node) != nullptr);
    CHECK(tree.verify_invariants());

    // Budget below pinned count: evict_to_budget stops cleanly without corrupting invariants.
    tree.set_max_blocks(0);
    const auto freed_none = tree.evict_to_budget();
    CHECK(freed_none.empty());
    CHECK(tree.total_blocks() == 4);
    CHECK(tree.get_node(b_old_pinned.leaf_node) != nullptr);
    CHECK(tree.verify_invariants());

    // Unpinning a parent with 0 self_pins fails closed.
    const auto parent_id = tree.get_node(b_old_pinned.leaf_node)->parent;
    if (parent_id != server_radix_tree::INVALID_NODE) {
        CHECK(!tree.unpin(parent_id));
    }

    // One unpin leaves ref_count == 1: still protected.
    CHECK(tree.unpin(b_old_pinned.leaf_node));
    CHECK(tree.evict_to_budget().empty());
    CHECK(tree.total_blocks() == 4);

    // Second unpin drops ref_count == 0; extra unpin fails closed.
    CHECK(tree.unpin(b_old_pinned.leaf_node));
    CHECK(!tree.unpin(b_old_pinned.leaf_node));

    const auto freed_all = tree.evict_to_budget();
    CHECK(freed_all.size() == 4);
    CHECK(tree.total_blocks() == 0);
    CHECK(tree.node_count() == 0);
    CHECK(tree.policy_count() == 0);
    CHECK(tree.verify_invariants());
}

void test_eviction_lru_ordering_across_policies() {
    server_radix_tree tree(16, 4);
    int64_t next_blk = 10;

    const auto t_a = make_tokens(10, 32); // 2 blocks
    const auto t_b = make_tokens(20, 32); // 2 blocks
    const auto t_c = make_tokens(30, 32); // 2 blocks

    const auto ra = tree.insert(t_a, alloc_blocks(next_blk, 2), "fp_a");
    const auto rb = tree.insert(t_b, alloc_blocks(next_blk, 2), "fp_b");
    const auto rc = tree.insert(t_c, alloc_blocks(next_blk, 2), "fp_c");
    CHECK(ra.ok && rb.ok && rc.ok);

    // Refresh fp_a so fp_b is the global LRU leaf across all policies.
    CHECK(tree.match_prefix(t_a, "fp_a").matched_tokens == 32);

    const auto freed = tree.evict_to_budget();
    CHECK(freed.size() == 2);
    CHECK(freed == rb.kv_block_ids);
    CHECK(tree.match_prefix(t_a, "fp_a").matched_tokens == 32);
    CHECK(tree.match_prefix(t_b, "fp_b").matched_tokens == 0);
    CHECK(tree.match_prefix(t_c, "fp_c").matched_tokens == 32);
    CHECK(tree.policy_count() == 2);
    CHECK(tree.verify_invariants());

    // Re-inserting evicted block ids succeeds cleanly.
    const auto rb2 = tree.insert(t_b, rb.kv_block_ids, "fp_b");
    CHECK(rb2.ok && rb2.inserted_blocks == 2);
    CHECK(tree.verify_invariants());
}

void test_intra_block_divergence_repro() {
    server_radix_tree tree(4, 16);

    const std::vector<server_radix_tree::token_t> seq_a = { 1, 2, 3, 4, 5, 6, 7, 8 };
    const std::vector<server_radix_tree::token_t> seq_b = { 1, 2, 3, 4, 5, 60, 70, 80 };

    const auto ins_a = tree.insert(seq_a, { 100, 101 });
    CHECK(ins_a.ok);
    CHECK(ins_a.inserted_blocks == 2);
    CHECK(tree.verify_invariants());

    const auto ins_b = tree.insert(seq_b, { 200, 201 });
    CHECK(ins_b.ok);
    CHECK(ins_b.reused_blocks == 1);
    CHECK(ins_b.inserted_blocks == 1);
    CHECK(ins_b.kv_block_ids == (std::vector<server_radix_tree::kv_block_id_t>{ 100, 201 }));
    CHECK(tree.total_blocks() == 3);
    CHECK(tree.verify_invariants());

    const auto mb = tree.match_prefix(seq_b);
    CHECK(mb.matched_tokens == 8);
    CHECK(mb.kv_block_ids == (std::vector<server_radix_tree::kv_block_id_t>{ 100, 201 }));

    const auto pa = tree.peek_prefix(seq_a);
    CHECK(pa.matched_tokens == 8);
    CHECK(pa.kv_block_ids == (std::vector<server_radix_tree::kv_block_id_t>{ 100, 101 }));
    CHECK(tree.verify_invariants());

    tree.set_max_blocks(0);
    const auto freed = tree.evict_to_budget();
    CHECK(freed.size() == 3);
    const std::unordered_set<server_radix_tree::kv_block_id_t> freed_set(freed.begin(), freed.end());
    CHECK(freed_set.count(100) == 1);
    CHECK(freed_set.count(101) == 1);
    CHECK(freed_set.count(201) == 1);
    CHECK(tree.total_blocks() == 0);
    CHECK(tree.node_count() == 0);
    CHECK(tree.policy_count() == 0);
    CHECK(tree.verify_invariants());

    // Diverging inside block 0 directly under the policy root.
    tree.set_max_blocks(16);
    const std::vector<server_radix_tree::token_t> root_a = { 1, 2, 3, 4 };
    const std::vector<server_radix_tree::token_t> root_b = { 1, 20, 30, 40 };
    CHECK(tree.insert(root_a, { 300 }).ok);
    CHECK(tree.insert(root_b, { 301 }).ok);
    CHECK(tree.total_blocks() == 2);
    CHECK(tree.peek_prefix(root_a).matched_tokens == 4);
    CHECK(tree.peek_prefix(root_b).matched_tokens == 4);
    CHECK(tree.verify_invariants());

    tree.set_max_blocks(0);
    const auto freed_root = tree.evict_to_budget();
    CHECK(freed_root.size() == 2);
    CHECK(tree.total_blocks() == 0);
    CHECK(tree.node_count() == 0);
    CHECK(tree.verify_invariants());
}

void test_fuzz_small_alphabet_1000_steps() {
    const int32_t bs = 4;
    const size_t  budget = 24;
    server_radix_tree tree(bs, budget);

    std::mt19937 rng(987654321u);
    std::uniform_int_distribution<int> op_dist(0, 99);
    std::uniform_int_distribution<int> fp_dist(0, 1);
    std::uniform_int_distribution<int> len_blocks_dist(1, 5);
    std::uniform_int_distribution<int> tail_tok_dist(0, bs - 1);
    std::uniform_int_distribution<server_radix_tree::token_t> tok_dist(1, 3);

    const std::vector<std::string> fps = { "sa0", "sa1" };
    int64_t next_blk = 1;
    std::vector<server_radix_tree::node_id_t> active_pins;
    std::vector<server_radix_tree::node_id_t> known_nodes;

    auto make_small_alpha_prompt = [&]() {
        const size_t n_blocks = static_cast<size_t>(len_blocks_dist(rng));
        const size_t tail     = static_cast<size_t>(tail_tok_dist(rng));
        std::vector<server_radix_tree::token_t> toks(n_blocks * static_cast<size_t>(bs) + tail);
        for (auto & t : toks) {
            t = tok_dist(rng);
        }
        return toks;
    };

    for (int step = 0; step < 1000; ++step) {
        const int op = op_dist(rng);
        const std::string & fp = fps[static_cast<size_t>(fp_dist(rng))];

        if (op < 45) {
            const auto toks = make_small_alpha_prompt();
            const size_t n_blocks = toks.size() / static_cast<size_t>(bs);
            const auto blks = alloc_blocks(next_blk, n_blocks);
            const auto ins = tree.insert(toks, blks, fp);
            CHECK(ins.ok);
            CHECK(ins.kv_block_ids.size() == n_blocks);
            CHECK(ins.reused_blocks + ins.inserted_blocks == n_blocks);
            CHECK(tree.peek_prefix(toks, fp).matched_tokens == n_blocks * static_cast<size_t>(bs));
            if (ins.leaf_node != server_radix_tree::INVALID_NODE) {
                known_nodes.push_back(ins.leaf_node);
            }
        } else if (op < 60) {
            const auto toks = make_small_alpha_prompt();
            const auto m = tree.match_prefix(toks, fp);
            CHECK(m.matched_tokens == m.kv_block_ids.size() * static_cast<size_t>(bs));
            if (m.matched_tokens == 0) {
                CHECK(m.leaf_node == server_radix_tree::INVALID_NODE);
            } else {
                CHECK(m.leaf_node != server_radix_tree::INVALID_NODE);
                CHECK(tree.get_node(m.leaf_node) != nullptr);
                known_nodes.push_back(m.leaf_node);
            }
        } else if (op < 75) {
            if (!known_nodes.empty()) {
                std::uniform_int_distribution<size_t> idx_dist(0, known_nodes.size() - 1);
                const auto nid = known_nodes[idx_dist(rng)];
                const bool alive = (tree.get_node(nid) != nullptr);
                const bool ok = tree.pin(nid);
                CHECK(ok == alive);
                if (ok) {
                    active_pins.push_back(nid);
                }
            }
        } else if (op < 87) {
            if (!active_pins.empty()) {
                std::uniform_int_distribution<size_t> idx_dist(0, active_pins.size() - 1);
                const size_t idx = idx_dist(rng);
                const auto nid = active_pins[idx];
                active_pins[idx] = active_pins.back();
                active_pins.pop_back();
                CHECK(tree.unpin(nid));
            }
        } else {
            const auto freed = tree.evict_to_budget();
            if (tree.total_blocks() > budget) {
                CHECK(tree.pinned_blocks() > 0);
            }
            for (const auto nid : active_pins) {
                const auto * n = tree.get_node(nid);
                CHECK(n != nullptr);
                CHECK(n->ref_count > 0);
            }
            std::unordered_set<server_radix_tree::kv_block_id_t> unique_freed(freed.begin(), freed.end());
            CHECK(unique_freed.size() == freed.size());
        }

        if (known_nodes.size() > 512) {
            known_nodes.erase(known_nodes.begin(), known_nodes.begin() + 256);
        }

        CHECK(tree.verify_invariants());
    }

    for (const auto nid : active_pins) {
        CHECK(tree.unpin(nid));
    }
    tree.set_max_blocks(0);
    const auto final_freed = tree.evict_to_budget();
    CHECK(tree.total_blocks() == 0);
    CHECK(tree.node_count() == 0);
    CHECK(tree.policy_count() == 0);
    CHECK(tree.verify_invariants());
    (void) final_freed;
}

void test_fuzz_2000_steps() {
    const int32_t bs = 16;
    const size_t  budget = 48;
    server_radix_tree tree(bs, budget);

    std::mt19937 rng(20261220u);
    std::uniform_int_distribution<int> op_dist(0, 99);
    std::uniform_int_distribution<int> fp_dist(0, 3);
    std::uniform_int_distribution<int> prefix_dist(0, 5);
    std::uniform_int_distribution<int> suffix_blocks_dist(1, 5);
    std::uniform_int_distribution<int> tail_tok_dist(0, bs - 1);
    std::uniform_int_distribution<int> vocab_dist(1000, 1005);

    const std::vector<std::string> fps = { "fp0", "fp1", "fp2", "fp3" };
    int64_t next_blk = 1;
    std::vector<server_radix_tree::node_id_t> active_pins;
    std::vector<server_radix_tree::node_id_t> known_nodes;

    auto make_random_prompt = [&]() {
        const int prefix_blocks = prefix_dist(rng);
        const int suffix_blocks = suffix_blocks_dist(rng);
        const int tail_toks     = tail_tok_dist(rng);
        std::vector<server_radix_tree::token_t> toks;
        toks.reserve(static_cast<size_t>((prefix_blocks + suffix_blocks) * bs + tail_toks));
        for (int b = 0; b < prefix_blocks; ++b) {
            const int32_t blk_tag = static_cast<int32_t>((b * 3) + (prefix_dist(rng) % 2));
            for (int i = 0; i < bs; ++i) {
                toks.push_back(blk_tag * 100 + i);
            }
        }
        for (int b = 0; b < suffix_blocks; ++b) {
            const int32_t tag = vocab_dist(rng);
            for (int i = 0; i < bs; ++i) {
                toks.push_back(tag * 100 + i);
            }
        }
        for (int i = 0; i < tail_toks; ++i) {
            toks.push_back(77777 + i);
        }
        return toks;
    };

    for (int step = 0; step < 2000; ++step) {
        const int op = op_dist(rng);
        const std::string & fp = fps[static_cast<size_t>(fp_dist(rng))];

        if (op < 38) {
            // Insert
            const auto toks = make_random_prompt();
            const size_t n_blocks = toks.size() / static_cast<size_t>(bs);
            const auto blks = alloc_blocks(next_blk, n_blocks);
            const auto ins = tree.insert(toks, blks, fp);
            CHECK(ins.ok);
            CHECK(ins.kv_block_ids.size() == n_blocks);
            CHECK(ins.reused_blocks + ins.inserted_blocks == n_blocks);
            if (ins.leaf_node != server_radix_tree::INVALID_NODE) {
                known_nodes.push_back(ins.leaf_node);
            }
        } else if (op < 58) {
            // Match prefix
            const auto toks = make_random_prompt();
            const auto m = tree.match_prefix(toks, fp);
            CHECK(m.matched_tokens == m.kv_block_ids.size() * static_cast<size_t>(bs));
            if (m.matched_tokens == 0) {
                CHECK(m.leaf_node == server_radix_tree::INVALID_NODE);
            } else {
                CHECK(m.leaf_node != server_radix_tree::INVALID_NODE);
                CHECK(tree.get_node(m.leaf_node) != nullptr);
                known_nodes.push_back(m.leaf_node);
            }
        } else if (op < 72) {
            // Pin a known node (or a stale handle, which must fail safely).
            if (!known_nodes.empty()) {
                std::uniform_int_distribution<size_t> idx_dist(0, known_nodes.size() - 1);
                const auto nid = known_nodes[idx_dist(rng)];
                const bool alive = (tree.get_node(nid) != nullptr);
                const bool ok = tree.pin(nid);
                CHECK(ok == alive);
                if (ok) {
                    active_pins.push_back(nid);
                }
            }
        } else if (op < 84) {
            // Unpin an active pin.
            if (!active_pins.empty()) {
                std::uniform_int_distribution<size_t> idx_dist(0, active_pins.size() - 1);
                const size_t idx = idx_dist(rng);
                const auto nid = active_pins[idx];
                active_pins[idx] = active_pins.back();
                active_pins.pop_back();
                CHECK(tree.unpin(nid));
            }
        } else {
            // Evict to budget and verify pinned nodes survive.
            const auto freed = tree.evict_to_budget();
            if (tree.total_blocks() > budget) {
                // Only valid when every remaining leaf is pinned.
                CHECK(tree.pinned_blocks() > 0);
            }
            for (const auto nid : active_pins) {
                const auto * n = tree.get_node(nid);
                CHECK(n != nullptr);
                CHECK(n->ref_count > 0);
            }
            std::unordered_set<server_radix_tree::kv_block_id_t> unique_freed(freed.begin(), freed.end());
            CHECK(unique_freed.size() == freed.size());
        }

        if (known_nodes.size() > 512) {
            known_nodes.erase(known_nodes.begin(), known_nodes.begin() + 256);
        }

        CHECK(tree.verify_invariants());
    }

    // Drain all remaining pins and evict to empty.
    for (const auto nid : active_pins) {
        CHECK(tree.unpin(nid));
    }
    tree.set_max_blocks(0);
    const auto final_freed = tree.evict_to_budget();
    CHECK(tree.total_blocks() == 0);
    CHECK(tree.node_count() == 0);
    CHECK(tree.policy_count() == 0);
    CHECK(tree.verify_invariants());
    (void) final_freed;
}

void test_sv07_shared_prefix_coalescing() {
    using namespace sandrune::sv07;

    // 4-way batch sharing a 64-token prefix with distinct suffixes under n_parallel=4.
    std::vector<std::vector<int32_t>> prompts;
    for (int i = 0; i < 4; ++i) {
        std::vector<int32_t> p(64);
        for (int t = 0; t < 64; ++t) {
            p[t] = 1000 + t;
        }
        p.push_back(9000 + i);
        p.push_back(9100 + i);
        prompts.push_back(std::move(p));
    }
    const std::vector<bool> all_ok(4, true);
    const auto plan4 = plan_shared_prefix_groups(prompts, all_ok, 4, 16);
    CHECK(verify_plan_invariants(prompts, all_ok, 4, 16, plan4));
    CHECK(plan4.groups.size() == 1);
    CHECK(plan4.coalesced_groups == 1);
    CHECK(plan4.total_children == 3);
    CHECK(plan4.groups[0].shared_tokens == 64);
    CHECK(plan4.saved_prefill_tokens == 3 * 64);

    // Respects max_group_size=2 (splits into 2 independent groups of 2).
    const auto plan2 = plan_shared_prefix_groups(prompts, all_ok, 2, 16);
    CHECK(verify_plan_invariants(prompts, all_ok, 2, 16, plan2));
    CHECK(plan2.groups.size() == 2);
    CHECK(plan2.coalesced_groups == 2);
    CHECK(plan2.total_children == 2);
    CHECK(plan2.saved_prefill_tokens == 2 * 64);

    // Identical prompts keep >= 1 token unshared (shared_tokens == len - 1).
    std::vector<std::vector<int32_t>> identical = { prompts[0], prompts[0], prompts[0] };
    const std::vector<bool> ok3(3, true);
    const auto plan_id = plan_shared_prefix_groups(identical, ok3, 4, 16);
    CHECK(verify_plan_invariants(identical, ok3, 4, 16, plan_id));
    CHECK(plan_id.groups.size() == 1);
    CHECK(plan_id.groups[0].shared_tokens == prompts[0].size() - 1);

    // Ineligible middle prompt splits runs cleanly without reordering.
    const std::vector<bool> mid_off = { true, false, true, true };
    const auto plan_mid = plan_shared_prefix_groups(prompts, mid_off, 4, 16);
    CHECK(verify_plan_invariants(prompts, mid_off, 4, 16, plan_mid));
    CHECK(plan_mid.groups.size() == 3);
    CHECK(plan_mid.groups[0].child_indices.empty());
    CHECK(plan_mid.groups[1].parent_idx == 1 && plan_mid.groups[1].child_indices.empty());
    CHECK(plan_mid.groups[2].parent_idx == 2 && plan_mid.groups[2].child_indices.size() == 1);

    // Two disjoint shared prefixes in one batch form two separate coalesced runs.
    std::vector<std::vector<int32_t>> two_runs = { prompts[0], prompts[1] };
    for (int i = 0; i < 2; ++i) {
        std::vector<int32_t> q(32);
        for (int t = 0; t < 32; ++t) {
            q[t] = 5000 + t;
        }
        q.push_back(7000 + i);
        two_runs.push_back(std::move(q));
    }
    const auto plan_runs = plan_shared_prefix_groups(two_runs, all_ok, 4, 16);
    CHECK(verify_plan_invariants(two_runs, all_ok, 4, 16, plan_runs));
    CHECK(plan_runs.groups.size() == 2);
    CHECK(plan_runs.groups[0].shared_tokens == 64);
    CHECK(plan_runs.groups[1].shared_tokens == 32);
    CHECK(plan_runs.saved_prefill_tokens == 64 + 32);

    // Randomized fuzz (500 cases) verifying all invariants.
    std::mt19937 rng(0x5A07CAFEu);
    for (int step = 0; step < 500; ++step) {
        const size_t n = 1u + (rng() % 12u);
        const size_t cap = 1u + (rng() % 6u);
        const size_t min_tok = 1u + (rng() % 8u);
        std::vector<std::vector<int32_t>> fp(n);
        std::vector<bool> fe(n);
        for (size_t idx = 0; idx < n; ++idx) {
            fe[idx] = (rng() % 5u) != 0u;
            const size_t len = rng() % 24u;
            fp[idx].resize(len);
            const int32_t family = static_cast<int32_t>(rng() % 3u);
            for (size_t t = 0; t < len; ++t) {
                fp[idx][t] = (t < 10u) ? (family * 100 + static_cast<int32_t>(t)) : static_cast<int32_t>(rng() % 50u);
            }
        }
        const auto fp_plan = plan_shared_prefix_groups(fp, fe, cap, min_tok);
        CHECK(verify_plan_invariants(fp, fe, cap, min_tok, fp_plan));
    }
}

} // namespace

int main() {
    test_invalid_block_size_fails_closed();
    test_insert_validation_and_unaligned_tail();
    test_shared_system_prompt_and_agent_forks();
    test_policy_fingerprint_isolation();
    test_pin_unpin_cow_eviction();
    test_eviction_lru_ordering_across_policies();
    test_intra_block_divergence_repro();
    test_fuzz_small_alphabet_1000_steps();
    test_fuzz_2000_steps();
    test_sv07_shared_prefix_coalescing();

    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED: %d / %d checks failed\n", g_failures, g_checks);
        return 1;
    }
    std::printf("PASS: %d / %d checks passed\n", g_checks, g_checks);
    return 0;
}
