#include "common.h"
#include "speculative.h"
#include "speculative-policy.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char * expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

const std::map<std::string, std::string> * g_mock_env = nullptr;

const char * mock_getenv(const char * key) {
    if (!g_mock_env || !key) {
        return nullptr;
    }
    auto it = g_mock_env->find(key);
    return it == g_mock_env->end() ? nullptr : it->second.c_str();
}

void test_default_passthrough() {
    common_speculative_policy_config cfg;
    CHECK(cfg.is_default());
    CHECK(cfg.p_cum_min == 0.0f);
    CHECK(!cfg.hybrid_arbitration);
    CHECK(cfg.hybrid_min_copy_len == 4);
    CHECK(cfg.hybrid_copy_max_len == 0);
    CHECK(cfg.max_verify_rows == 0);

    // Zero-overhead passthrough for confidence tracker when both thresholds are 0.
    common_speculative_confidence_tracker tracker(0.0f, 0.0f);
    CHECK(!tracker.enabled());
    const std::vector<float> low_probs = { 0.01f, 0.01f, 0.0f, 0.001f };
    for (float p : low_probs) {
        CHECK(tracker.step(p));
    }
    CHECK(tracker.n_accepted == 4);
    CHECK(common_speculative_confidence_prefix_len(low_probs, 0.0f, 0.0f) == 4);

    // Uncapped verify-row budget passthrough.
    CHECK(common_speculative_verify_row_draft_cap(0, 0) == -1);
    CHECK(common_speculative_verify_row_draft_cap(0, 1) == -1);
    CHECK(common_speculative_verify_row_draft_cap(0, 16) == -1);
    CHECK(common_speculative_verify_row_draft_cap(-8, 4) == -1);
    CHECK(common_speculative_apply_verify_budget(-1, -1) == -1);
    CHECK(common_speculative_apply_verify_budget(0, -1) == 0);
    CHECK(common_speculative_apply_verify_budget(12, -1) == 12);
}

void test_cumulative_confidence_early_stop() {
    // Legacy per-token p_min only (p_cum_min == 0): cumulative decay does not stop.
    {
        const std::vector<float> prose = { 0.55f, 0.55f, 0.55f, 0.55f, 0.55f };
        CHECK(common_speculative_confidence_prefix_len(prose, 0.50f, 0.0f) == 5);
        const std::vector<float> with_dip = { 0.90f, 0.85f, 0.49f, 0.95f };
        CHECK(common_speculative_confidence_prefix_len(with_dip, 0.50f, 0.0f) == 2);
    }

    // Cumulative p_cum_min adapts verify length between predictable code and uncertain prose.
    {
        // Predictable code: high top-1 probs, product stays above 0.50 through all 8 tokens.
        // 0.98*0.96*0.95*0.94*0.93*0.92*0.91*0.90 ~= 0.588 >= 0.50
        const std::vector<float> code_probs = {
            0.98f, 0.96f, 0.95f, 0.94f, 0.93f, 0.92f, 0.91f, 0.90f
        };
        CHECK(common_speculative_confidence_prefix_len(code_probs, 0.30f, 0.50f) == 8);

        // Uncertain prose: every token clears per-token p_min=0.30, yet 0.65^2 = 0.4225 < 0.50.
        const std::vector<float> prose_probs = {
            0.65f, 0.65f, 0.65f, 0.65f, 0.65f
        };
        CHECK(common_speculative_confidence_prefix_len(prose_probs, 0.30f, 0.50f) == 1);

        // Moderate confidence: 0.85 -> 0.68 -> 0.544 -> 0.408 (< 0.50), stops at 3.
        const std::vector<float> mid_probs = { 0.85f, 0.80f, 0.80f, 0.75f, 0.99f };
        CHECK(common_speculative_confidence_prefix_len(mid_probs, 0.0f, 0.50f) == 3);
    }

    // Combined p_min + p_cum_min: whichever threshold triggers first stops drafting.
    {
        // Per-token dip triggers first even though 0.99 * 0.25 = 0.2475 >= 0.20.
        const std::vector<float> dip_first = { 0.99f, 0.25f, 0.99f };
        CHECK(common_speculative_confidence_prefix_len(dip_first, 0.30f, 0.20f) == 1);

        // Cumulative threshold triggers first even though every token >= 0.30.
        const std::vector<float> cum_first = { 0.70f, 0.70f, 0.70f };
        // 0.70 >= 0.45, 0.49 >= 0.45, 0.343 < 0.45 -> 2 tokens
        CHECK(common_speculative_confidence_prefix_len(cum_first, 0.30f, 0.45f) == 2);
    }

    // Edge cases: exact threshold equality, >1.0 clamping, NaN/negative rejection, reset().
    {
        common_speculative_confidence_tracker t(0.0f, 0.25f);
        CHECK(t.enabled());
        CHECK(t.step(0.5f));
        CHECK(t.step(0.5f)); // exact 0.25 >= 0.25
        CHECK(t.n_accepted == 2);
        CHECK(!t.step(0.99f)); // 0.2475 < 0.25

        t.reset();
        CHECK(t.n_accepted == 0);
        CHECK(t.p_cum == 1.0);
        CHECK(t.step(1.05f)); // clamped to 1.0 so p_cum stays <= 1.0
        CHECK(t.p_cum <= 1.0);
        CHECK(!t.step(std::numeric_limits<float>::quiet_NaN()));
        CHECK(!t.step(-0.1f));
    }
}

void test_hybrid_arbitration() {
    // 1. Short chance n-gram hit (len 3 < min_copy_len=4) disagreeing with model -> model wins.
    {
        const std::vector<int32_t> lookup = { 10, 20, 30 };
        const std::vector<int32_t> model  = { 99, 100, 101, 102, 103 };
        common_speculative_hybrid_decision dec;
        const auto chosen = common_speculative_select_hybrid_draft(lookup, model, 4, 0, -1, &dec);
        CHECK(!common_speculative_lookup_preempts_model(lookup.size(), 4));
        CHECK(dec.choice == COMMON_SPEC_HYBRID_MODEL);
        CHECK(dec.use_model());
        CHECK(!dec.use_lookup());
        CHECK(chosen == model);
    }

    // 2. Short n-gram hit (len 3 < 4) agreeing with model on leading token -> lookup wins.
    {
        const std::vector<int32_t> lookup = { 42, 43, 44 };
        const std::vector<int32_t> model  = { 42, 99, 100 };
        common_speculative_hybrid_decision dec;
        const auto chosen = common_speculative_select_hybrid_draft(lookup, model, 4, 0, -1, &dec);
        CHECK(dec.choice == COMMON_SPEC_HYBRID_LOOKUP_AGREE);
        CHECK(dec.use_lookup());
        CHECK(!dec.use_model());
        CHECK(chosen == lookup);
    }

    // 3. Long verbatim copy streak (len 12 >= min_copy_len=4) preempts model and extends verify block.
    {
        const std::vector<int32_t> lookup = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
        const std::vector<int32_t> model  = { 99, 98, 97, 96, 95 };
        common_speculative_hybrid_decision dec;
        const auto chosen = common_speculative_select_hybrid_draft(lookup, model, 4, 0, -1, &dec);
        CHECK(common_speculative_lookup_preempts_model(lookup.size(), 4));
        CHECK(dec.choice == COMMON_SPEC_HYBRID_LOOKUP_COPY);
        CHECK(dec.use_lookup());
        CHECK(chosen == lookup);
        CHECK(chosen.size() == 12);
    }

    // 4. Long verbatim copy streak obeys copy_max_len and hard_n_max (verify-row/context cap).
    {
        const std::vector<int32_t> lookup(20, 7);
        const std::vector<int32_t> model = { 99, 98 };

        common_speculative_hybrid_decision dec_copy_cap;
        const auto chosen_copy_cap = common_speculative_select_hybrid_draft(lookup, model, 4, 10, -1, &dec_copy_cap);
        CHECK(dec_copy_cap.choice == COMMON_SPEC_HYBRID_LOOKUP_COPY);
        CHECK(chosen_copy_cap.size() == 10);

        common_speculative_hybrid_decision dec_hard_cap;
        const auto chosen_hard_cap = common_speculative_select_hybrid_draft(lookup, model, 4, 16, 7, &dec_hard_cap);
        CHECK(dec_hard_cap.choice == COMMON_SPEC_HYBRID_LOOKUP_COPY);
        CHECK(chosen_hard_cap.size() == 7);
    }

    // 5. Fallback to short lookup when model produces an empty draft.
    {
        const std::vector<int32_t> lookup = { 11, 12 };
        const std::vector<int32_t> model;
        common_speculative_hybrid_decision dec;
        const auto chosen = common_speculative_select_hybrid_draft(lookup, model, 4, 0, -1, &dec);
        CHECK(dec.choice == COMMON_SPEC_HYBRID_LOOKUP_FALLBACK);
        CHECK(dec.use_lookup());
        CHECK(chosen == lookup);
    }

    // 6. Empty lookup -> model wins; both empty -> none; hard_n_max == 0 -> none.
    {
        const std::vector<int32_t> empty;
        const std::vector<int32_t> model = { 5, 6, 7 };
        common_speculative_hybrid_decision dec;

        const auto chosen_model = common_speculative_select_hybrid_draft(empty, model, 4, 0, -1, &dec);
        CHECK(dec.choice == COMMON_SPEC_HYBRID_MODEL);
        CHECK(chosen_model == model);

        const auto chosen_none = common_speculative_select_hybrid_draft(empty, empty, 4, 0, -1, &dec);
        CHECK(dec.choice == COMMON_SPEC_HYBRID_NONE);
        CHECK(chosen_none.empty());

        const auto chosen_zero = common_speculative_select_hybrid_draft(model, model, 4, 0, 0, &dec);
        CHECK(dec.choice == COMMON_SPEC_HYBRID_NONE);
        CHECK(chosen_zero.empty());
    }

    // 7. Boundary: min_copy_len <= 0 sanitizes to 1 (any non-empty lookup preempts).
    {
        const std::vector<int32_t> lookup = { 1 };
        const std::vector<int32_t> model  = { 2, 3 };
        common_speculative_hybrid_decision dec;
        const auto chosen = common_speculative_select_hybrid_draft(lookup, model, 0, 0, -1, &dec);
        CHECK(common_speculative_lookup_preempts_model(1, 0));
        CHECK(dec.choice == COMMON_SPEC_HYBRID_LOOKUP_COPY);
        CHECK(chosen == lookup);
    }
}

void test_verify_row_budget_allocator() {
    // Explicit edge cases.
    CHECK(common_speculative_verify_row_draft_cap(16, 0) == 0);
    CHECK(common_speculative_verify_row_draft_cap(16, -3) == 0);
    CHECK(common_speculative_verify_row_draft_cap(1, 1) == 0);
    CHECK(common_speculative_verify_row_draft_cap(16, 32) == 0); // max_verify_rows < n_active_seqs

    // Exact formula table for max_verify_rows = 16.
    CHECK(common_speculative_verify_row_draft_cap(16, 1) == 15);
    CHECK(common_speculative_verify_row_draft_cap(16, 2) == 7);
    CHECK(common_speculative_verify_row_draft_cap(16, 3) == 4);
    CHECK(common_speculative_verify_row_draft_cap(16, 4) == 3);
    CHECK(common_speculative_verify_row_draft_cap(16, 5) == 2);
    CHECK(common_speculative_verify_row_draft_cap(16, 8) == 1);
    CHECK(common_speculative_verify_row_draft_cap(16, 9) == 0);
    CHECK(common_speculative_verify_row_draft_cap(16, 16) == 0);
    CHECK(common_speculative_verify_row_draft_cap(16, 17) == 0);

    // Exhaustive tightness invariant across [1..64] x [1..80]:
    //   n_active * (1 + cap) <= max_verify_rows when cap > 0, and
    //   n_active * (1 + cap + 1) > max_verify_rows always.
    for (int32_t max_rows = 1; max_rows <= 64; ++max_rows) {
        for (int32_t n_seqs = 1; n_seqs <= 80; ++n_seqs) {
            const int32_t cap = common_speculative_verify_row_draft_cap(max_rows, n_seqs);
            CHECK(cap >= 0);
            if (cap > 0) {
                CHECK(common_speculative_effective_verify_rows(n_seqs, cap) <= max_rows);
            }
            CHECK(common_speculative_effective_verify_rows(n_seqs, cap + 1) > max_rows);
        }
    }

    // Combining with caller's n_max.
    CHECK(common_speculative_apply_verify_budget(-1, 7) == 7);
    CHECK(common_speculative_apply_verify_budget(3, 7) == 3);
    CHECK(common_speculative_apply_verify_budget(20, 7) == 7);
    CHECK(common_speculative_apply_verify_budget(0, 7) == 0);
    CHECK(common_speculative_apply_verify_budget(-1, 0) == 0);
    CHECK(common_speculative_apply_verify_budget(20, 0) == 0);
}

void test_env_resolution() {
    common_speculative_policy_config base;
    base.p_cum_min           = 0.25f;
    base.hybrid_arbitration  = false;
    base.hybrid_min_copy_len = 4;
    base.hybrid_copy_max_len = 0;
    base.max_verify_rows     = 0;

    // Valid overrides.
    {
        const std::map<std::string, std::string> env = {
            { "SANDRUNE_SPEC_P_CUM_MIN",       "0.55" },
            { "SANDRUNE_SPEC_HYBRID",          "true" },
            { "SANDRUNE_SPEC_HYBRID_MIN_COPY", "6"    },
            { "SANDRUNE_SPEC_HYBRID_COPY_MAX", "24"   },
            { "SANDRUNE_SPEC_MAX_VERIFY_ROWS", "16"   },
        };
        g_mock_env = &env;
        const auto resolved = common_speculative_policy_resolve_env(base, mock_getenv);
        g_mock_env = nullptr;

        CHECK(!resolved.is_default());
        CHECK(std::fabs(resolved.p_cum_min - 0.55f) < 1e-6f);
        CHECK(resolved.hybrid_arbitration);
        CHECK(resolved.hybrid_min_copy_len == 6);
        CHECK(resolved.hybrid_copy_max_len == 24);
        CHECK(resolved.max_verify_rows == 16);
    }

    // Malformed / out-of-range env values are safely ignored, preserving base config.
    {
        const std::map<std::string, std::string> env = {
            { "SANDRUNE_SPEC_P_CUM_MIN",       "1.5"                  },
            { "SANDRUNE_SPEC_HYBRID",          "maybe"                },
            { "SANDRUNE_SPEC_HYBRID_MIN_COPY", "0"                    },
            { "SANDRUNE_SPEC_HYBRID_COPY_MAX", "12px"                 },
            { "SANDRUNE_SPEC_MAX_VERIFY_ROWS", "99999999999999999999" },
        };
        g_mock_env = &env;
        const auto resolved = common_speculative_policy_resolve_env(base, mock_getenv);
        g_mock_env = nullptr;

        CHECK(std::fabs(resolved.p_cum_min - 0.25f) < 1e-6f);
        CHECK(!resolved.hybrid_arbitration);
        CHECK(resolved.hybrid_min_copy_len == 4);
        CHECK(resolved.hybrid_copy_max_len == 0);
        CHECK(resolved.max_verify_rows == 0);
    }

    // Explicit false/zero disables overrides.
    {
        common_speculative_policy_config active = base;
        active.hybrid_arbitration = true;
        active.max_verify_rows    = 32;

        const std::map<std::string, std::string> env = {
            { "SANDRUNE_SPEC_P_CUM_MIN",       "0"   },
            { "SANDRUNE_SPEC_HYBRID",          "off" },
            { "SANDRUNE_SPEC_MAX_VERIFY_ROWS", "0"   },
        };
        g_mock_env = &env;
        const auto resolved = common_speculative_policy_resolve_env(active, mock_getenv);
        g_mock_env = nullptr;

        CHECK(resolved.is_default());
        CHECK(resolved.p_cum_min == 0.0f);
        CHECK(!resolved.hybrid_arbitration);
        CHECK(resolved.max_verify_rows == 0);
    }
}

void test_adaptive_nmax() {
    // SP-01: empty window starts at the configured cap
    common_speculative_adaptive_nmax c(4);
    CHECK(c.empty());
    CHECK(c.n_max_effective(16, 1) == 16);
    CHECK(c.n_max_effective(64, 48) == 64);

    // all rejected -> floor, half accepted -> integer ceil in between
    c.push(0, 8);
    CHECK(c.n_max_effective(16, 1) == 1);
    c.push(8, 8);
    CHECK(c.n_max_effective(16, 1) == 9);

    // window fills: 0/8 + 3 x 8/8 -> 24/32 -> 1 + ceil(11.25)
    c.push(8, 8);
    c.push(8, 8);
    CHECK(c.full());
    CHECK(c.sum_accepted() == 24 && c.sum_drafted() == 32);
    CHECK(c.n_max_effective(16, 1) == 13);

    // evict the rejected round with another all-accepted one: 24/24 -> cap
    c.push(8, 8);
    CHECK(c.sum_accepted() == 32 && c.sum_drafted() == 32);
    CHECK(c.n_max_effective(16, 1) == 16);

    // and back down when a round is fully rejected: 24/32
    c.push(0, 8);
    CHECK(c.n_max_effective(16, 1) == 13);

    // clamping
    CHECK(c.n_max_effective(0, 1) == 0);
    CHECK(c.n_max_effective(5, 9) == 5);
    CHECK(c.n_max_effective(-3, -2) == 0);

    // zero-drafted rounds carry no information
    common_speculative_adaptive_nmax z(2);
    z.push(0, 0);
    z.push(3, 0);
    CHECK(z.empty());
    CHECK(z.n_max_effective(16, 1) == 16);

    // window bounds and defaults
    CHECK(common_speculative_adaptive_nmax::clamp_window(0) == 1);
    CHECK(common_speculative_adaptive_nmax::clamp_window(999) == 256);
    CHECK(common_speculative_adaptive_nmax(-5).window == 1);

    common_params_speculative params;
    CHECK(!params.adaptive);
    CHECK(params.adaptive_window == 16);
}

void test_suffix_drafting() {
    // Mechanism 4: bounded O(N) longest-suffix retrieval drafter (SP-04).

    // 1. Exact block match: the 4-token tail [1,2,3,4] occurred earlier, draft its continuation.
    {
        const std::vector<int32_t> context = { 1, 2, 3, 4, 9, 9, 1, 2, 3, 4 };
        common_speculative_suffix_config cfg;
        cfg.max_history = 64;
        cfg.max_match   = 8;
        cfg.min_match   = 4;
        cfg.n_draft     = 8;
        size_t match_len = 0;
        int64_t scan_cost = 0;
        const auto draft = common_speculative_suffix_draft(context, cfg, &match_len, &scan_cost);
        CHECK(match_len == 4);
        CHECK(draft == (std::vector<int32_t>{ 9, 9, 1, 2, 3, 4 }));
        CHECK(scan_cost >= 0);
    }

    // 2. Longest vs shorter: a longer tail match at a farther occurrence beats a shorter, nearer one.
    {
        const std::vector<int32_t> context = { 5, 6, 7, 8, 5, 6, 5, 6, 7, 8 };
        common_speculative_suffix_config cfg;
        cfg.max_history = 64;
        cfg.max_match   = 8;
        cfg.min_match   = 1;
        cfg.n_draft     = 8;
        size_t match_len = 0;
        // [5,6] also occurs at 4..5 (nearer) but the length-4 match at 0..3 wins.
        const auto draft = common_speculative_suffix_draft(context, cfg, &match_len);
        CHECK(match_len == 4);
        CHECK(draft == (std::vector<int32_t>{ 5, 6, 5, 6, 7, 8 }));
    }

    // 3. Tie-break recency: two equal-length occurrences, most recent wins (distinct continuations).
    {
        const std::vector<int32_t> context = { 1, 2, 3, 40, 1, 2, 3, 50, 1, 2, 3 };
        common_speculative_suffix_config cfg;
        cfg.max_history = 64;
        cfg.max_match   = 8;
        cfg.min_match   = 1;
        cfg.n_draft     = 4;
        size_t match_len = 0;
        const auto draft = common_speculative_suffix_draft(context, cfg, &match_len);
        CHECK(match_len == 3);
        // More recent occurrence (ending at index 6) is followed by 50, not the older 40.
        CHECK(draft == (std::vector<int32_t>{ 50, 1, 2, 3 }));
    }

    // 4. Bounded window truncation: occurrence outside max_history is invisible.
    {
        const std::vector<int32_t> context = { 1, 2, 3, 99, 99, 99, 99, 99, 99, 1, 2, 3 };
        common_speculative_suffix_config small;
        small.max_history = 4;
        small.max_match   = 8;
        small.min_match   = 3;
        small.n_draft     = 4;
        const auto draft_small = common_speculative_suffix_draft(context, small);
        CHECK(draft_small.empty());

        common_speculative_suffix_config wide = small;
        wide.max_history = 64;
        size_t match_len = 0;
        const auto draft_wide = common_speculative_suffix_draft(context, wide, &match_len);
        CHECK(match_len == 3);
        CHECK(draft_wide == (std::vector<int32_t>{ 99, 99, 99, 99 }));
    }

    // 5. min_match gate: a length-2 match is accepted at min_match=2 and rejected at min_match=3.
    {
        const std::vector<int32_t> context = { 1, 2, 3, 4, 1, 2 };
        common_speculative_suffix_config cfg;
        cfg.max_history = 64;
        cfg.max_match   = 8;
        cfg.n_draft     = 4;

        cfg.min_match = 2;
        size_t match_len = 0;
        const auto draft2 = common_speculative_suffix_draft(context, cfg, &match_len);
        CHECK(match_len == 2);
        CHECK(draft2 == (std::vector<int32_t>{ 3, 4, 1, 2 }));

        cfg.min_match = 3;
        CHECK(common_speculative_suffix_draft(context, cfg).empty());
    }

    // 6. Empty / degenerate inputs all return empty without touching out-of-range state.
    {
        common_speculative_suffix_config cfg;
        cfg.max_history = 64;
        cfg.max_match   = 8;
        cfg.min_match   = 1;
        cfg.n_draft     = 4;

        CHECK(common_speculative_suffix_draft(std::vector<int32_t>{}, cfg).empty());
        CHECK(common_speculative_suffix_draft(std::vector<int32_t>{ 7 }, cfg).empty());

        // no earlier occurrence exists
        CHECK(common_speculative_suffix_draft(std::vector<int32_t>{ 1, 2, 3, 4, 5 }, cfg).empty());

        const std::vector<int32_t> ctx = { 1, 2, 3, 4, 1, 2, 3, 4 };

        common_speculative_suffix_config no_draft = cfg;
        no_draft.n_draft = 0;
        CHECK(common_speculative_suffix_draft(ctx, no_draft).empty());

        common_speculative_suffix_config no_match = cfg;
        no_match.max_match = 0;
        CHECK(common_speculative_suffix_draft(ctx, no_match).empty());

        common_speculative_suffix_config no_window = cfg;
        no_window.max_history = 0;
        CHECK(common_speculative_suffix_draft(ctx, no_window).empty());

        // min_match > max_match is refused gracefully (normalization cannot rescue it)
        common_speculative_suffix_config inverted = cfg;
        inverted.min_match = 6;
        inverted.max_match = 4;
        CHECK(common_speculative_suffix_draft(ctx, inverted).empty());
    }

    // 7. Code-edit rewrite simulation: a repeated call site drafts the tokens that followed it.
    {
        // "line" tokens [10,11,12,13] then a distinct body [50,51,52,53]; the line recurs at the tail.
        const std::vector<int32_t> context = { 10, 11, 12, 13, 50, 51, 52, 53, 10, 11, 12, 13 };
        common_speculative_suffix_config cfg;
        cfg.max_history = 64;
        cfg.max_match   = 16;
        cfg.min_match   = 4;
        cfg.n_draft     = 4;
        size_t match_len = 0;
        const auto draft = common_speculative_suffix_draft(context, cfg, &match_len);
        CHECK(match_len == 4);
        CHECK(draft == (std::vector<int32_t>{ 50, 51, 52, 53 }));
    }

    // 8. Bounded O(N) scan budget: total comparisons never exceed max_history * (max_match + 1),
    //    independent of the total context length.
    {
        const int32_t H = 32;
        const int32_t M = 8;
        common_speculative_suffix_config cfg;
        cfg.max_history = H;
        cfg.max_match   = M;
        cfg.min_match   = 1;
        cfg.n_draft     = 8;

        const int64_t budget = (int64_t) H * (M + 1);

        // worst case: a long history with no suffix repeats at all
        for (size_t n : { (size_t) (2 * H), (size_t) (8 * H) }) {
            std::vector<int32_t> context(n);
            for (size_t i = 0; i < n; ++i) {
                context[i] = (int32_t) i; // all distinct -> no match
            }
            int64_t scan_cost = 0;
            const auto draft = common_speculative_suffix_draft(context, cfg, nullptr, &scan_cost);
            CHECK(draft.empty());
            CHECK(scan_cost <= budget);
        }

        // matching history keeps the same bound
        {
            std::vector<int32_t> context;
            for (int r = 0; r < 8; ++r) {
                for (int32_t t = 0; t < 5; ++t) {
                    context.push_back(t);
                }
            }
            int64_t scan_cost = 0;
            const auto draft = common_speculative_suffix_draft(context, cfg, nullptr, &scan_cost);
            CHECK(!draft.empty());
            CHECK(draft.size() <= (size_t) cfg.n_draft);
            CHECK(scan_cost <= budget);
        }
    }
}

void test_live_suffix_retrieval_drafting() {
    // End-to-end wiring: ngram-suffix drafts the continuation of the longest repeated tail.
    common_params_speculative sparams;
    sparams.types = { COMMON_SPECULATIVE_TYPE_NGRAM_SUFFIX };
    sparams.ngram_suffix.max_history = 64;
    sparams.ngram_suffix.max_match   = 8;
    sparams.ngram_suffix.min_match   = 4;
    sparams.ngram_suffix.n_draft     = 8;

    common_speculative_ptr spec(common_speculative_init(sparams, 1));
    CHECK(spec != nullptr);

    // Effective context = prompt + id_last = [10,11,12,13,20,21,22,23,10,11,12,13]; the
    // 4-token tail [10,11,12,13] last occurred at the head, followed by [20,21,22,23].
    llama_tokens prompt = { 10, 11, 12, 13, 20, 21, 22, 23, 10, 11, 12 };
    const llama_token id_last = 13;

    llama_tokens out;
    auto & dp = common_speculative_get_draft_params(spec.get(), 0);
    dp.drafting = true;
    dp.n_max    = 8;
    dp.pos0     = (llama_pos) prompt.size();
    dp.id_last  = id_last;
    dp.prompt   = &prompt;
    dp.result   = &out;

    common_speculative_draft(spec.get());

    const llama_tokens expected = { 20, 21, 22, 23, 10, 11, 12, 13 };
    CHECK(out == expected);
    CHECK(!dp.drafting);
}

void test_live_speculative_verify_row_integration() {
    // Build a prompt where ngram-simple (size_n=3, size_m=12) deterministically matches a 12-token continuation.
    // Note: common_ngram_simple_draft ignores match_pos == 0, so prepend a leading token 0.
    // Prompt: [0, 1, 2, 3, 100, 101, ..., 111, 99, 1, 2], id_last = 3 -> matches [100..111] (12 tokens).
    llama_tokens prompt = { 0, 1, 2, 3 };
    for (int32_t t = 100; t < 112; ++t) {
        prompt.push_back(t);
    }
    prompt.push_back(99);
    prompt.push_back(1);
    prompt.push_back(2);
    const llama_token id_last = 3;

    // Case 1: max_verify_rows = 0 (uncapped default) -> full 12-token draft for both sequences.
    {
        common_params_speculative sparams;
        sparams.types               = { COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE };
        sparams.ngram_simple.size_n = 3;
        sparams.ngram_simple.size_m = 12;
        sparams.max_verify_rows     = 0;

        common_speculative_ptr spec(common_speculative_init(sparams, 2));
        CHECK(spec != nullptr);

        llama_tokens out0, out1;
        auto & dp0 = common_speculative_get_draft_params(spec.get(), 0);
        dp0.drafting = true;
        dp0.n_max    = 32;
        dp0.pos0     = (llama_pos) prompt.size();
        dp0.id_last  = id_last;
        dp0.prompt   = &prompt;
        dp0.result   = &out0;

        auto & dp1 = common_speculative_get_draft_params(spec.get(), 1);
        dp1.drafting = true;
        dp1.n_max    = 32;
        dp1.pos0     = (llama_pos) prompt.size();
        dp1.id_last  = id_last;
        dp1.prompt   = &prompt;
        dp1.result   = &out1;

        common_speculative_draft(spec.get());
        CHECK(out0.size() == 12);
        CHECK(out1.size() == 12);
        CHECK(!dp0.drafting && !dp1.drafting);
    }

    // Case 2: max_verify_rows = 12 with 2 active seqs -> cap = (12/2) - 1 = 5 draft tokens per seq.
    {
        common_params_speculative sparams;
        sparams.types               = { COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE };
        sparams.ngram_simple.size_n = 3;
        sparams.ngram_simple.size_m = 12;
        sparams.max_verify_rows     = 12;

        common_speculative_ptr spec(common_speculative_init(sparams, 2));
        CHECK(spec != nullptr);

        llama_tokens out0, out1;
        auto & dp0 = common_speculative_get_draft_params(spec.get(), 0);
        dp0.drafting = true;
        dp0.n_max    = 32;
        dp0.pos0     = (llama_pos) prompt.size();
        dp0.id_last  = id_last;
        dp0.prompt   = &prompt;
        dp0.result   = &out0;

        auto & dp1 = common_speculative_get_draft_params(spec.get(), 1);
        dp1.drafting = true;
        dp1.n_max    = 32;
        dp1.pos0     = (llama_pos) prompt.size();
        dp1.id_last  = id_last;
        dp1.prompt   = &prompt;
        dp1.result   = &out1;

        common_speculative_draft(spec.get());
        CHECK(out0.size() == 5);
        CHECK(out1.size() == 5);
        CHECK(dp0.n_max == 32); // caller n_max restored cleanly
        CHECK(dp1.n_max == 32);
    }

    // Case 3: max_verify_rows = 3 with 2 active seqs -> cap = max(0, (3/2) - 1) = 0 -> stops drafting!
    {
        common_params_speculative sparams;
        sparams.types               = { COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE };
        sparams.ngram_simple.size_n = 3;
        sparams.ngram_simple.size_m = 12;
        sparams.max_verify_rows     = 3;

        common_speculative_ptr spec(common_speculative_init(sparams, 2));
        CHECK(spec != nullptr);

        llama_tokens out0, out1;
        auto & dp0 = common_speculative_get_draft_params(spec.get(), 0);
        dp0.drafting = true;
        dp0.n_max    = 32;
        dp0.pos0     = (llama_pos) prompt.size();
        dp0.id_last  = id_last;
        dp0.prompt   = &prompt;
        dp0.result   = &out0;

        auto & dp1 = common_speculative_get_draft_params(spec.get(), 1);
        dp1.drafting = true;
        dp1.n_max    = 32;
        dp1.pos0     = (llama_pos) prompt.size();
        dp1.id_last  = id_last;
        dp1.prompt   = &prompt;
        dp1.result   = &out1;

        common_speculative_draft(spec.get());
        CHECK(out0.empty());
        CHECK(out1.empty());
        CHECK(!dp0.drafting && !dp1.drafting);
    }
}

} // namespace

int main() {
    test_default_passthrough();
    test_cumulative_confidence_early_stop();
    test_hybrid_arbitration();
    test_verify_row_budget_allocator();
    test_adaptive_nmax();
    test_env_resolution();
    test_suffix_drafting();
    test_live_suffix_retrieval_drafting();
    test_live_speculative_verify_row_integration();

    if (g_failures != 0) {
        std::fprintf(stderr, "test-speculative-policy: FAILED (%d failure(s))\n", g_failures);
        return 1;
    }

    std::printf("test-speculative-policy: ALL TESTS PASSED\n");
    return 0;
}
