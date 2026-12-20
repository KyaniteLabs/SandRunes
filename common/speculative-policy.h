#pragma once

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

// Dependency-free speculative decoding policy primitives:
//   1. Cumulative-probability confidence early-stop (p_cum_min alongside p_min)
//   2. Hybrid context-lookup + model-drafter arbitration
//   3. Weight-bound verify-row budget allocator
//
// All three mechanisms are strictly opt-in with safe defaults that preserve
// 100% existing behavior when unconfigured.

struct common_speculative_policy_config {
    // Mechanism 1: stop drafting once running product of draft top-1
    // probabilities drops below p_cum_min (0.0f = disabled, legacy behavior).
    float p_cum_min = 0.0f;

    // Mechanism 2: arbitrate between lookup (ngram-*) and model (draft-*)
    // drafters when both are configured (false = legacy first-hit chain).
    bool    hybrid_arbitration  = false;
    int32_t hybrid_min_copy_len = 4;
    int32_t hybrid_copy_max_len = 0; // 0 = no extra cap beyond lookup/hard cap

    // Mechanism 3: per-step verify-row cap across all active sequences to stay
    // inside the flat weight-bound regime (0 = uncapped default).
    int32_t max_verify_rows = 0;

    bool is_default() const {
        return p_cum_min <= 0.0f && !hybrid_arbitration && max_verify_rows <= 0;
    }
};

namespace common_speculative_policy_detail {

inline const char * skip_ws(const char * s) {
    while (s && *s != '\0' && std::isspace(static_cast<unsigned char>(*s))) {
        ++s;
    }
    return s;
}

inline bool iequals_trimmed(const char * s, const char * literal) {
    s = skip_ws(s);
    if (!s) {
        return false;
    }
    while (*literal != '\0') {
        if (*s == '\0') {
            return false;
        }
        if (std::tolower(static_cast<unsigned char>(*s)) !=
            std::tolower(static_cast<unsigned char>(*literal))) {
            return false;
        }
        ++s;
        ++literal;
    }
    s = skip_ws(s);
    return *s == '\0';
}

inline const char * default_getenv(const char * key) {
    return std::getenv(key);
}

} // namespace common_speculative_policy_detail

inline bool common_speculative_policy_parse_bool(const char * s, bool & out) {
    if (!s || *s == '\0') {
        return false;
    }
    if (common_speculative_policy_detail::iequals_trimmed(s, "1") ||
        common_speculative_policy_detail::iequals_trimmed(s, "true") ||
        common_speculative_policy_detail::iequals_trimmed(s, "yes") ||
        common_speculative_policy_detail::iequals_trimmed(s, "on")) {
        out = true;
        return true;
    }
    if (common_speculative_policy_detail::iequals_trimmed(s, "0") ||
        common_speculative_policy_detail::iequals_trimmed(s, "false") ||
        common_speculative_policy_detail::iequals_trimmed(s, "no") ||
        common_speculative_policy_detail::iequals_trimmed(s, "off")) {
        out = false;
        return true;
    }
    return false;
}

inline bool common_speculative_policy_parse_float01(const char * s, float & out) {
    s = common_speculative_policy_detail::skip_ws(s);
    if (!s || *s == '\0') {
        return false;
    }
    char * end = nullptr;
    errno = 0;
    const float val = std::strtof(s, &end);
    if (end == s || errno == ERANGE || !std::isfinite(val)) {
        return false;
    }
    end = const_cast<char *>(common_speculative_policy_detail::skip_ws(end));
    if (*end != '\0') {
        return false;
    }
    if (val < 0.0f || val > 1.0f) {
        return false;
    }
    out = val;
    return true;
}

inline bool common_speculative_policy_parse_i32(const char * s, int32_t min_val, int32_t & out) {
    s = common_speculative_policy_detail::skip_ws(s);
    if (!s || *s == '\0') {
        return false;
    }
    char * end = nullptr;
    errno = 0;
    const long long val = std::strtoll(s, &end, 10);
    if (end == s || errno == ERANGE) {
        return false;
    }
    end = const_cast<char *>(common_speculative_policy_detail::skip_ws(end));
    if (*end != '\0') {
        return false;
    }
    if (val < static_cast<long long>(min_val) ||
        val > static_cast<long long>(std::numeric_limits<int32_t>::max())) {
        return false;
    }
    out = static_cast<int32_t>(val);
    return true;
}

// Resolve opt-in environment overrides without mutating process environment.
// Passing a custom getenv_fn allows deterministic unit tests without setenv().
inline common_speculative_policy_config common_speculative_policy_resolve_env(
        const common_speculative_policy_config & base,
        const char * (*getenv_fn)(const char *) = common_speculative_policy_detail::default_getenv) {
    common_speculative_policy_config cfg = base;

    if (!std::isfinite(cfg.p_cum_min) || cfg.p_cum_min < 0.0f) {
        cfg.p_cum_min = 0.0f;
    } else if (cfg.p_cum_min > 1.0f) {
        cfg.p_cum_min = 1.0f;
    }
    if (cfg.hybrid_min_copy_len < 1) {
        cfg.hybrid_min_copy_len = 1;
    }
    if (cfg.hybrid_copy_max_len < 0) {
        cfg.hybrid_copy_max_len = 0;
    }
    if (cfg.max_verify_rows < 0) {
        cfg.max_verify_rows = 0;
    }

    if (!getenv_fn) {
        return cfg;
    }

    float f_val = 0.0f;
    if (common_speculative_policy_parse_float01(getenv_fn("SANDRUNE_SPEC_P_CUM_MIN"), f_val)) {
        cfg.p_cum_min = f_val;
    }

    bool b_val = false;
    if (common_speculative_policy_parse_bool(getenv_fn("SANDRUNE_SPEC_HYBRID"), b_val)) {
        cfg.hybrid_arbitration = b_val;
    }

    int32_t i_val = 0;
    if (common_speculative_policy_parse_i32(getenv_fn("SANDRUNE_SPEC_HYBRID_MIN_COPY"), 1, i_val)) {
        cfg.hybrid_min_copy_len = i_val;
    }
    if (common_speculative_policy_parse_i32(getenv_fn("SANDRUNE_SPEC_HYBRID_COPY_MAX"), 0, i_val)) {
        cfg.hybrid_copy_max_len = i_val;
    }
    if (common_speculative_policy_parse_i32(getenv_fn("SANDRUNE_SPEC_MAX_VERIFY_ROWS"), 0, i_val)) {
        cfg.max_verify_rows = i_val;
    }

    return cfg;
}

// -----------------------------------------------------------------------------
// Mechanism 1: Cumulative-probability confidence early-stop
// -----------------------------------------------------------------------------

struct common_speculative_confidence_tracker {
    float   p_min      = 0.0f;
    float   p_cum_min  = 0.0f;
    double  p_cum      = 1.0;
    int32_t n_accepted = 0;

    common_speculative_confidence_tracker() = default;

    common_speculative_confidence_tracker(float p_min_val, float p_cum_min_val)
        : p_min(std::isfinite(p_min_val) && p_min_val > 0.0f ? p_min_val : 0.0f)
        , p_cum_min(std::isfinite(p_cum_min_val) && p_cum_min_val > 0.0f ? p_cum_min_val : 0.0f) {}

    void reset() {
        p_cum      = 1.0;
        n_accepted = 0;
    }

    bool enabled() const {
        return p_min > 0.0f || p_cum_min > 0.0f;
    }

    // Evaluate top-1 draft probability p_top1 for the next draft position.
    // Returns true to accept the token and continue drafting; false to stop.
    bool step(float p_top1) {
        if (!enabled()) {
            ++n_accepted;
            return true;
        }
        if (!std::isfinite(p_top1) || p_top1 < 0.0f) {
            return false;
        }
        if (p_min > 0.0f && p_top1 < p_min) {
            return false;
        }
        if (p_cum_min > 0.0f) {
            const double p_clamped = std::min(1.0, static_cast<double>(p_top1));
            const double next_cum  = p_cum * p_clamped;
            if (next_cum < static_cast<double>(p_cum_min)) {
                return false;
            }
            p_cum = next_cum;
        }
        ++n_accepted;
        return true;
    }
};

inline int32_t common_speculative_confidence_prefix_len(
        const std::vector<float> & top1_probs,
        float                      p_min,
        float                      p_cum_min) {
    common_speculative_confidence_tracker tracker(p_min, p_cum_min);
    for (float p : top1_probs) {
        if (!tracker.step(p)) {
            break;
        }
    }
    return tracker.n_accepted;
}

// -----------------------------------------------------------------------------
// Mechanism 2: Hybrid lookup + model-drafter arbitration
// -----------------------------------------------------------------------------

enum common_speculative_hybrid_choice {
    COMMON_SPEC_HYBRID_NONE = 0,
    COMMON_SPEC_HYBRID_LOOKUP_COPY,     // lookup met min_copy_len (verbatim copy streak)
    COMMON_SPEC_HYBRID_LOOKUP_AGREE,    // short lookup agreed with model on leading token
    COMMON_SPEC_HYBRID_LOOKUP_FALLBACK, // model produced no draft, fell back to lookup
    COMMON_SPEC_HYBRID_MODEL,           // model won (no lookup, or short lookup disagreed)
};

struct common_speculative_hybrid_decision {
    common_speculative_hybrid_choice choice  = COMMON_SPEC_HYBRID_NONE;
    int32_t                          max_len = 0;

    bool use_lookup() const {
        return choice == COMMON_SPEC_HYBRID_LOOKUP_COPY ||
               choice == COMMON_SPEC_HYBRID_LOOKUP_AGREE ||
               choice == COMMON_SPEC_HYBRID_LOOKUP_FALLBACK;
    }

    bool use_model() const {
        return choice == COMMON_SPEC_HYBRID_MODEL;
    }
};

// Returns true when a lookup match is long enough to preempt the model drafter
// directly (avoiding a model draft pass on verbatim copy streaks).
inline bool common_speculative_lookup_preempts_model(size_t lookup_len, int32_t min_copy_len) {
    const int32_t eff_min = min_copy_len > 0 ? min_copy_len : 1;
    return lookup_len >= static_cast<size_t>(eff_min);
}

// Arbitrate between a context-lookup draft (ngram-*) and a model draft (draft-*).
//   - min_copy_len: lookup length >= min_copy_len wins unconditionally as a verbatim
//     copy streak and may extend up to copy_max_len (0 = full lookup length).
//   - Short lookup (< min_copy_len) wins only if model_draft is empty or agrees on
//     the leading token (lookup_draft[0] == model_draft[0]); otherwise model wins.
//   - hard_n_max: hard upper bound (e.g., context + verify-row budget); < 0 means
//     uncapped, 0 means no tokens allowed.
template <typename Token>
inline common_speculative_hybrid_decision common_speculative_arbitrate_hybrid(
        const std::vector<Token> & lookup_draft,
        const std::vector<Token> & model_draft,
        int32_t                    min_copy_len,
        int32_t                    copy_max_len = 0,
        int32_t                    hard_n_max   = -1) {
    if (hard_n_max == 0) {
        return { COMMON_SPEC_HYBRID_NONE, 0 };
    }
    if (lookup_draft.empty() && model_draft.empty()) {
        return { COMMON_SPEC_HYBRID_NONE, 0 };
    }

    auto clamp_len = [&](size_t raw_len, int32_t extra_cap) -> int32_t {
        size_t len = raw_len;
        if (extra_cap > 0 && len > static_cast<size_t>(extra_cap)) {
            len = static_cast<size_t>(extra_cap);
        }
        if (hard_n_max > 0 && len > static_cast<size_t>(hard_n_max)) {
            len = static_cast<size_t>(hard_n_max);
        }
        const size_t max_i32 = static_cast<size_t>(std::numeric_limits<int32_t>::max());
        if (len > max_i32) {
            len = max_i32;
        }
        return static_cast<int32_t>(len);
    };

    if (!lookup_draft.empty() && common_speculative_lookup_preempts_model(lookup_draft.size(), min_copy_len)) {
        return { COMMON_SPEC_HYBRID_LOOKUP_COPY, clamp_len(lookup_draft.size(), copy_max_len) };
    }

    if (lookup_draft.empty()) {
        return { COMMON_SPEC_HYBRID_MODEL, clamp_len(model_draft.size(), 0) };
    }

    if (model_draft.empty()) {
        return { COMMON_SPEC_HYBRID_LOOKUP_FALLBACK, clamp_len(lookup_draft.size(), 0) };
    }

    if (lookup_draft[0] == model_draft[0]) {
        return { COMMON_SPEC_HYBRID_LOOKUP_AGREE, clamp_len(lookup_draft.size(), 0) };
    }

    return { COMMON_SPEC_HYBRID_MODEL, clamp_len(model_draft.size(), 0) };
}

template <typename Token>
inline std::vector<Token> common_speculative_select_hybrid_draft(
        const std::vector<Token> &          lookup_draft,
        const std::vector<Token> &          model_draft,
        int32_t                             min_copy_len,
        int32_t                             copy_max_len = 0,
        int32_t                             hard_n_max   = -1,
        common_speculative_hybrid_decision * out_decision = nullptr) {
    const common_speculative_hybrid_decision dec = common_speculative_arbitrate_hybrid(
            lookup_draft, model_draft, min_copy_len, copy_max_len, hard_n_max);
    if (out_decision) {
        *out_decision = dec;
    }
    if (dec.max_len <= 0 || dec.choice == COMMON_SPEC_HYBRID_NONE) {
        return {};
    }
    const std::vector<Token> & src = dec.use_lookup() ? lookup_draft : model_draft;
    const size_t n = std::min(src.size(), static_cast<size_t>(dec.max_len));
    return std::vector<Token>(src.begin(), src.begin() + static_cast<std::ptrdiff_t>(n));
}

// -----------------------------------------------------------------------------
// Mechanism 3: Weight-bound verify-row budget allocator
// -----------------------------------------------------------------------------

// Compute exact per-sequence draft cap to keep total verify rows within the
// flat weight-bound regime:
//   - max_verify_rows <= 0 -> -1 (uncapped default, passthrough)
//   - n_active_seqs   <= 0 ->  0 (no active sequences)
//   - otherwise            -> max(0, (max_verify_rows / n_active_seqs) - 1)
//
// Each active sequence verifies 1 target token + n_draft draft tokens, so
// n_active_seqs * (1 + n_max) <= max_verify_rows whenever n_max > 0.
inline int32_t common_speculative_verify_row_draft_cap(int32_t max_verify_rows, int32_t n_active_seqs) {
    if (max_verify_rows <= 0) {
        return -1;
    }
    if (n_active_seqs <= 0) {
        return 0;
    }
    const int32_t rows_per_seq = max_verify_rows / n_active_seqs;
    return rows_per_seq > 1 ? rows_per_seq - 1 : 0;
}

// Combine a caller's per-sequence n_max (< 0 means uncapped) with a verify-row
// budget cap (< 0 means uncapped, 0 means stop drafting).
inline int32_t common_speculative_apply_verify_budget(int32_t caller_n_max, int32_t verify_cap) {
    if (verify_cap < 0) {
        return caller_n_max;
    }
    if (verify_cap == 0) {
        return 0;
    }
    if (caller_n_max < 0) {
        return verify_cap;
    }
    return std::min(caller_n_max, verify_cap);
}

inline int64_t common_speculative_effective_verify_rows(int32_t n_active_seqs, int32_t draft_len_per_seq) {
    if (n_active_seqs <= 0) {
        return 0;
    }
    const int64_t draft = draft_len_per_seq > 0 ? static_cast<int64_t>(draft_len_per_seq) : 0;
    return static_cast<int64_t>(n_active_seqs) * (1 + draft);
}

// -----------------------------------------------------------------------------
// Mechanism 5: Adaptive confidence-gated draft length (SP-01)
// -----------------------------------------------------------------------------
//
// Rolling per-request acceptance controller. Every completed draft round pushes
// (n_accepted, n_drafted) and the next round's draft cap becomes
//
//   n_max_effective = clamp(floor + ceil(ratio * (cap - floor)), floor, cap)
//
// with ratio = sum(accepted) / sum(drafted) over the last `window` rounds. An
// empty window yields `cap` (the configured n_max), so the first rounds behave
// exactly like the static policy; an all-rejected window collapses to `floor`
// and an all-accepted one stays at `cap`. The floor keeps the controller
// exploratory: a few tokens are always drafted, so the window keeps refreshing
// and the cap grows back once acceptance recovers.
//
// The within-round early abort (stop drafting at the first low-confidence token)
// stays with common_speculative_confidence_tracker (p_min / p_cum_min); this
// controller only decides how long a round may run.
//
// Determinism: the cap is computed with exact integer arithmetic (ceil of a
// ratio), no RNG, no floating-point state.

struct common_speculative_adaptive_nmax {
    static constexpr int32_t WINDOW_MIN = 1;
    static constexpr int32_t WINDOW_MAX = 256;

    int32_t window = 16;

    common_speculative_adaptive_nmax() = default;

    explicit common_speculative_adaptive_nmax(int32_t window_val) {
        set_window(window_val);
    }

    static int32_t clamp_window(int32_t w) {
        if (w < WINDOW_MIN) {
            return WINDOW_MIN;
        }
        if (w > WINDOW_MAX) {
            return WINDOW_MAX;
        }
        return w;
    }

    void set_window(int32_t w) {
        window = clamp_window(w);
        reset();
    }

    void reset() {
        hist_acc.assign(static_cast<size_t>(window), 0);
        hist_drf.assign(static_cast<size_t>(window), 0);
        head    = 0;
        count   = 0;
        sum_acc = 0;
        sum_drf = 0;
    }

    bool empty() const {
        return count == 0;
    }

    bool full() const {
        return count == static_cast<size_t>(window);
    }

    // Record one completed round. A round that offered nothing carries no
    // information and does not consume a window slot.
    void push(int32_t n_accepted, int32_t n_drafted) {
        if (n_drafted <= 0) {
            return;
        }
        if (hist_acc.size() != static_cast<size_t>(window)) {
            reset();
        }
        const int32_t a = n_accepted > 0 ? n_accepted : 0;
        if (full()) {
            sum_acc -= hist_acc[head];
            sum_drf -= hist_drf[head];
        } else {
            ++count;
        }
        hist_acc[head] = a;
        hist_drf[head] = n_drafted;
        sum_acc += a;
        sum_drf += n_drafted;
        head = (head + 1) % static_cast<size_t>(window);
    }

    // accepted / drafted over the window, clamped to [0, 1] (0 when nothing was drafted)
    float ratio() const {
        if (sum_drf <= 0) {
            return 0.0f;
        }
        const double r = static_cast<double>(sum_acc) / static_cast<double>(sum_drf);
        return r > 1.0 ? 1.0f : static_cast<float>(r);
    }

    int64_t sum_accepted() const {
        return sum_acc;
    }

    int64_t sum_drafted() const {
        return sum_drf;
    }

    size_t samples() const {
        return count;
    }

    // Per-round draft cap in [floor, cap]; the configured cap while the window is empty.
    int32_t n_max_effective(int32_t cap, int32_t floor) const {
        if (cap < 0) {
            cap = 0;
        }
        if (floor < 0) {
            floor = 0;
        }
        if (floor > cap) {
            floor = cap;
        }
        if (count == 0 || sum_drf <= 0 || cap == floor) {
            return cap;
        }
        // floor + ceil(accepted / drafted * (cap - floor)), in exact integer arithmetic
        const int64_t span = static_cast<int64_t>(cap) - static_cast<int64_t>(floor);
        const int64_t n    = static_cast<int64_t>(floor) + (sum_acc * span + sum_drf - 1) / sum_drf;
        return static_cast<int32_t>(std::min<int64_t>(std::max<int64_t>(n, floor), cap));
    }

private:
    std::vector<int32_t> hist_acc;
    std::vector<int32_t> hist_drf;
    size_t head    = 0; // oldest sample once full, next free slot otherwise
    size_t count   = 0; // valid samples, <= window
    int64_t sum_acc = 0;
    int64_t sum_drf = 0;
};

// -----------------------------------------------------------------------------
// Mechanism 4: Bounded longest-suffix retrieval drafter (SP-04)
// -----------------------------------------------------------------------------
//
// Longest-suffix retrieval complements ngram-simple/ngram-mod for code-rewrite and
// agent-edit workloads (repeated blocks, rename sweeps, refactors) where the useful
// continuation is "what followed the last time this exact tail appeared".
//
// Bounds and determinism:
//   - Only the most recent `max_history` tokens form the search window; older history
//     is never scanned.
//   - A candidate match length is capped by both `max_match` and the non-overlap bound
//     (the previous occurrence must end strictly before the current suffix starts), so
//     a match is never the suffix itself and its continuation is never empty.
//   - The scan is a single descending-distance sweep: for each gap d in [1, max_history)
//     at most min(d, max_match) tokens are compared plus one failing comparison, so total
//     comparisons are bounded by max_history * (max_match + 1) (a function of the caps
//     alone, never of total history length). No quadratic blowup, no per-candidate heap
//     allocation.
//   - Ties (equal match length) resolve to the most recent occurrence.
//
// All fields have safe defaults; a degenerate configuration (short history, no match,
// max_match <= 0, n_draft <= 0) returns an empty draft.

struct common_speculative_suffix_config {
    int32_t max_history = 1024; // strictly bounded recent-token scan window
    int32_t max_match   = 64;   // maximum suffix length considered
    int32_t min_match   = 4;    // minimum suffix length worth drafting (>= 1)
    int32_t n_draft     = 16;   // maximum number of continuation tokens (>= 0)
};

inline common_speculative_suffix_config common_speculative_suffix_config_normalize(
        const common_speculative_suffix_config & cfg) {
    common_speculative_suffix_config out = cfg;
    if (out.max_history < 0) {
        out.max_history = 0;
    }
    if (out.max_match < 0) {
        out.max_match = 0;
    }
    if (out.min_match < 1) {
        out.min_match = 1;
    }
    if (out.n_draft < 0) {
        out.n_draft = 0;
    }
    return out;
}

// Longest-suffix retrieval draft.
//   context     : token history with the most recent token LAST (callers append the
//                 just-sampled token before calling).
//   cfg         : bounds; normalized internally.
//   out_match_len : optional; set to the accepted match length (0 when empty).
//   out_scan_cost : optional; number of token comparisons performed (<= max_history * (max_match + 1)).
// Returns the tokens that followed the most recent, longest non-overlapping occurrence of
// the current suffix, clipped to cfg.n_draft. Empty when nothing qualifies.
template <typename Token>
inline std::vector<Token> common_speculative_suffix_draft(
        const std::vector<Token> & context,
        const common_speculative_suffix_config & cfg,
        size_t * out_match_len = nullptr,
        int64_t * out_scan_cost = nullptr) {
    if (out_match_len) {
        *out_match_len = 0;
    }
    if (out_scan_cost) {
        *out_scan_cost = 0;
    }

    const common_speculative_suffix_config c = common_speculative_suffix_config_normalize(cfg);

    const int64_t n = static_cast<int64_t>(context.size());
    if (n < 2 || c.max_history <= 0 || c.max_match <= 0 || c.min_match > c.max_match || c.n_draft <= 0) {
        return {};
    }

    const int64_t lo = (n - static_cast<int64_t>(c.max_history)) > 0
                     ? (n - static_cast<int64_t>(c.max_history)) : 0;

    // widest gap between the current suffix end and an earlier occurrence end: bounded
    // by the window (occurrence start >= lo) and by the history itself.
    int64_t max_gap = static_cast<int64_t>(c.max_history) - 1;
    if (max_gap > n - 1) {
        max_gap = n - 1;
    }

    int64_t best_len    = 0;
    int64_t best_start  = -1;
    int64_t scan_cost   = 0;

    for (int64_t d = 1; d <= max_gap; ++d) {
        const int64_t e = n - 1 - d;         // earlier occurrence end
        // non-overlap: occurrence [e - l + 1, e] must end before the suffix start
        // (suffix start is n - L for match length L), so the cap is l < d.
        const int64_t l_cap = d < static_cast<int64_t>(c.max_match) ? d : static_cast<int64_t>(c.max_match);

        int64_t l = 0;
        while (l < l_cap && (e - l) >= lo && context[static_cast<size_t>(e - l)] == context[static_cast<size_t>(n - 1 - l)]) {
            ++l;
            ++scan_cost;
        }
        // count the failing comparison too, keeping the analytic budget exact
        if (l < l_cap && (e - l) >= lo) {
            ++scan_cost;
        }

        if (l > best_len) {
            best_len   = l;
            best_start = e - l + 1;
        }
    }

    if (out_scan_cost) {
        *out_scan_cost = scan_cost;
    }

    if (best_len < static_cast<int64_t>(c.min_match) || best_start < 0) {
        return {};
    }

    // continuation is the tokens after the earlier occurrence; non-empty because the
    // occurrence ends at e <= n - 2 (d >= 1).
    const int64_t cont_start = best_start + best_len;
    int64_t cont_end = cont_start + static_cast<int64_t>(c.n_draft);
    if (cont_end > n) {
        cont_end = n;
    }
    if (cont_end <= cont_start) {
        return {};
    }

    if (out_match_len) {
        *out_match_len = static_cast<size_t>(best_len);
    }

    return std::vector<Token>(context.begin() + static_cast<std::ptrdiff_t>(cont_start),
                              context.begin() + static_cast<std::ptrdiff_t>(cont_end));
}
