/* Shift-left unit test for shared mobile anti-loop sampler chain (#293). */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#define LLAMA_DEFAULT_SEED 0xFFFFFFFFU
typedef int32_t llama_token;
struct llama_sampler_chain_params { bool no_perf = false; };
struct llama_token_data { llama_token id; float logit; float p; };

struct llama_sampler {
    std::string name;
    int32_t n_vocab = 0, penalty_last_n = 0, top_k = 0, accept_calls = 0;
    float repeat_penalty = 1.0f, freq_penalty = 0.0f, present_penalty = 0.0f, top_p = 1.0f, min_p = 0.0f, temp = 1.0f;
    uint32_t seed = LLAMA_DEFAULT_SEED;
    std::deque<llama_token> ring;
    std::vector<llama_sampler *> children;
    ~llama_sampler() { for (auto * c : children) delete c; }
};

static llama_sampler * make_s(const char * n) { auto * s = new llama_sampler(); s->name = n; return s; }
static llama_sampler_chain_params llama_sampler_chain_default_params() { return {}; }
static llama_sampler * llama_sampler_chain_init(llama_sampler_chain_params) { return make_s("chain"); }
static void llama_sampler_chain_add(llama_sampler * c, llama_sampler * s) { c->children.push_back(s); }
static llama_sampler * llama_sampler_init_penalties(int32_t nv, int32_t last_n, float rp, float fp, float pp) {
    auto * s = make_s("penalties");
    s->n_vocab = nv;
    s->penalty_last_n = last_n;
    s->repeat_penalty = rp;
    s->freq_penalty = fp;
    s->present_penalty = pp;
    return s;
}
static llama_sampler * llama_sampler_init_top_k(int32_t k) { auto * s = make_s("top_k"); s->top_k = k; return s; }
static llama_sampler * llama_sampler_init_top_p(float p, size_t) { auto * s = make_s("top_p"); s->top_p = p; return s; }
static llama_sampler * llama_sampler_init_min_p(float p, size_t) { auto * s = make_s("min_p"); s->min_p = p; return s; }
static llama_sampler * llama_sampler_init_temp(float t) { auto * s = make_s("temp"); s->temp = t; return s; }
static llama_sampler * llama_sampler_init_greedy() { return make_s("greedy"); }
static llama_sampler * llama_sampler_init_dist(uint32_t seed) { auto * s = make_s("dist"); s->seed = seed; return s; }

static void llama_sampler_accept(llama_sampler * smpl, llama_token tok) {
    if (!smpl) return;
    ++smpl->accept_calls;
    if (smpl->name == "chain") {
        for (auto * c : smpl->children) llama_sampler_accept(c, tok);
    } else if (smpl->name == "penalties" && smpl->penalty_last_n > 0) {
        smpl->ring.push_back(tok);
        while (static_cast<int32_t>(smpl->ring.size()) > smpl->penalty_last_n) smpl->ring.pop_front();
    }
}

#include "../common/sandrune_mobile_autotune.h"
#include "../common/sandrune_mobile_sampler.h"
#include "../common/sandrune_mobile_reasoning_budget.h"

static void check(bool ok, const char * label) {
    if (!ok) {
        std::cerr << "FAIL: " << label << '\n';
        std::exit(1);
    }
}

static llama_token apply_chain_and_sample(llama_sampler * chain, const std::vector<float> & raw, std::vector<llama_token_data> * out = nullptr) {
    std::vector<llama_token_data> cur;
    for (size_t i = 0; i < raw.size(); ++i) cur.push_back({static_cast<llama_token>(i), raw[i], 0.0f});
    auto by_logit = [](const auto & a, const auto & b) { return a.logit > b.logit; };
    auto softmax = [](std::vector<llama_token_data> & c) {
        float mx = -std::numeric_limits<float>::infinity(), sum = 0.0f;
        for (const auto & t : c) mx = std::max(mx, t.logit);
        for (auto & t : c) sum += (t.p = std::exp(t.logit - mx));
        if (sum > 0.0f) for (auto & t : c) t.p /= sum;
    };
    for (auto * s : chain->children) {
        if (s->name == "penalties" && s->penalty_last_n > 0) {
            std::unordered_map<llama_token, int32_t> counts;
            for (llama_token tok : s->ring) ++counts[tok];
            for (auto & t : cur) {
                auto it = counts.find(t.id);
                if (it == counts.end()) continue;
                if (s->repeat_penalty != 1.0f) t.logit = (t.logit <= 0.0f) ? t.logit * s->repeat_penalty : t.logit / s->repeat_penalty;
                t.logit -= static_cast<float>(it->second) * s->freq_penalty + s->present_penalty;
            }
        } else if (s->name == "top_k" && s->top_k > 0) {
            std::sort(cur.begin(), cur.end(), by_logit);
            if (static_cast<int32_t>(cur.size()) > s->top_k) cur.resize(static_cast<size_t>(s->top_k));
        } else if (s->name == "top_p" && s->top_p < 1.0f) {
            std::sort(cur.begin(), cur.end(), by_logit);
            softmax(cur);
            float cum = 0.0f;
            size_t keep = cur.size();
            for (size_t i = 0; i < cur.size(); ++i) {
                if ((cum += cur[i].p) >= s->top_p) { keep = i + 1; break; }
            }
            cur.resize(keep);
        } else if (s->name == "min_p" && s->min_p > 0.0f) {
            std::sort(cur.begin(), cur.end(), by_logit);
            softmax(cur);
            const float thresh = cur.empty() ? 0.0f : cur[0].p * s->min_p;
            size_t keep = 1;
            while (keep < cur.size() && cur[keep].p >= thresh) ++keep;
            cur.resize(keep);
        } else if (s->name == "temp" && s->temp > 0.0f) {
            for (auto & t : cur) t.logit /= s->temp;
        }
    }
    std::sort(cur.begin(), cur.end(), by_logit);
    if (out) *out = cur;
    const llama_token chosen = cur[0].id;
    llama_sampler_accept(chain, chosen);
    return chosen;
}

static bool has_stages(llama_sampler * s, const std::vector<const char *> & names) {
    if (!s || s->children.size() != names.size()) return false;
    for (size_t i = 0; i < names.size(); ++i) if (s->children[i]->name != names[i]) return false;
    return true;
}

int main() {
    const auto d = sandrune_mobile_default_sampler_params();
    check(d.top_k == 40 && std::fabs(d.min_p - 0.05f) < 1e-6f && d.penalty_last_n == 64 &&
          d.repeat_penalty > 1.0f && d.presence_penalty > 0.0f, "default anti-loop params");

    sandrune_mobile_sampler_params_t bad{
        std::numeric_limits<float>::quiet_NaN(), -5, 2.5f, -1.0f, 99999,
        std::numeric_limits<float>::infinity(), 99.0f, -99.0f, 0
    };
    const auto s = sandrune_mobile_sanitize_sampler_params(bad);
    check(s.temperature == 0.0f && s.top_k == 0 && std::fabs(s.top_p - 0.90f) < 1e-6f &&
          s.min_p == 0.0f && s.penalty_last_n == 4096 && std::fabs(s.repeat_penalty - 1.0f) < 1e-6f &&
          std::fabs(s.frequency_penalty - 2.0f) < 1e-6f && std::fabs(s.presence_penalty + 2.0f) < 1e-6f,
          "sanitizer clamps NaN/Inf/out-of-range");

    auto p = d;
    llama_sampler * stoch = sandrune_mobile_build_sampler_chain(32000, p);
    check(has_stages(stoch, {"penalties", "top_k", "top_p", "min_p", "temp", "dist"}), "stochastic stage order");
    delete stoch;
    p.temperature = 0.0f;
    llama_sampler * greedy = sandrune_mobile_build_sampler_chain(32000, p);
    check(has_stages(greedy, {"penalties", "greedy"}), "greedy stage order");
    delete greedy;

    const struct { int32_t total, last_n, expect; } tail_cases[] = {{100, 64, 36}, {12, 64, 0}, {12, 0, 12}};
    for (const auto & tc : tail_cases) check(sandrune_mobile_prompt_accept_start(tc.total, tc.last_n) == tc.expect, "accept_start");

    const std::vector<float> sticky = {5.0f, 4.50f, 4.45f, 1.0f, 0.5f};
    const std::vector<llama_token> prompt = {3, 4, 0};
    sandrune_mobile_sampler_params_t old_p{};
    old_p.repeat_penalty = 1.0f;
    llama_sampler * old_chain = sandrune_mobile_build_sampler_chain(5, old_p);
    int32_t zeros = 0;
    for (int i = 0; i < 6; ++i) zeros += (apply_chain_and_sample(old_chain, sticky) == 0);
    check(zeros == 6, "unpenalized baseline loops on token 0");
    delete old_chain;

    llama_sampler * fixed = sandrune_mobile_build_sampler_chain(5, p);
    sandrune_mobile_accept_prompt_tokens(fixed, prompt.data(), static_cast<int32_t>(prompt.size()), p.penalty_last_n);
    check(fixed->accept_calls == 3, "prompt accept fed 3 tokens");
    check(apply_chain_and_sample(fixed, sticky) == 1 && apply_chain_and_sample(fixed, sticky) == 2, "anti-loop breaks cycle");
    delete fixed;

    p = d;
    p.penalty_last_n = 0;
    p.top_p = 0.99f;
    p.min_p = 0.05f;
    llama_sampler * mp = sandrune_mobile_build_sampler_chain(4, p);
    std::vector<llama_token_data> kept;
    (void) apply_chain_and_sample(mp, {10.0f, 9.0f, 6.0f, 4.0f}, &kept);
    check(kept.size() == 2 && kept[0].id == 0 && kept[1].id == 1, "min_p=0.05 prunes tail tokens");
    delete mp;

    std::cout << "6/6 mobile anti-loop sampler cases passed\n";

    // Reasoning budget controller (<think> ... </think>) tests.
    {
        // Case 1: budget < 0 is disabled.
        sandrune_mobile_reasoning_budget_t rb;
        rb.init(-1, {{100}}, {{101}}, {200, 101, 200});
        check(!rb.enabled && !rb.is_forcing(), "budget=-1 disables controller");
        rb.accept_prompt_token(100);
        check(!rb.is_forcing(), "budget=-1 ignores prompt <think>");
    }
    {
        // Case 2: budget == 0 immediately forces close sequence when prompt opens <think>.
        sandrune_mobile_reasoning_budget_t rb;
        rb.init(0, {{100}}, {{101}}, {200, 101, 200});
        check(rb.enabled && !rb.is_forcing(), "budget=0 starts IDLE");
        rb.accept_prompt_token(10);
        rb.accept_prompt_token(100);
        check(rb.is_forcing() && rb.next_forced_token() == 200, "budget=0 forces first close token");
        rb.accept_generated_token(200, true);
        check(rb.is_forcing() && rb.next_forced_token() == 101, "budget=0 forces </think>");
        rb.accept_generated_token(101, true);
        // Matching end_matcher transitions cleanly to DONE.
        check(!rb.is_forcing() && rb.state == SANDRUNE_REASONING_DONE, "budget=0 completes on </think>");
    }
    {
        // Case 3: budget == 2 counts 2 generated tokens, waits for split UTF-8 CJK char, then forces close.
        sandrune_mobile_reasoning_budget_t rb;
        rb.init(2, {{100}}, {{101}}, {200, 101});
        rb.accept_prompt_token(100);
        check(rb.state == SANDRUNE_REASONING_COUNTING, "budget=2 enters COUNTING on prompt <think>");
        std::string buf = "ok";
        rb.accept_generated_token(11, sandrune_mobile_utf8_tail_is_complete(buf.data(), buf.size()));
        check(rb.state == SANDRUNE_REASONING_COUNTING && !rb.is_forcing(), "token 1 stays COUNTING");
        // Append incomplete 3-byte UTF-8 lead + 1st continuation byte of U+4E2D.
        buf.push_back(static_cast<char>(0xE4));
        buf.push_back(static_cast<char>(0xB8));
        check(!sandrune_mobile_utf8_tail_is_complete(buf.data(), buf.size()), "split 3-byte UTF-8 detected incomplete");
        rb.accept_generated_token(12, sandrune_mobile_utf8_tail_is_complete(buf.data(), buf.size()));
        check(rb.state == SANDRUNE_REASONING_WAITING_UTF8 && !rb.is_forcing(), "waits on split UTF-8 boundary");
        // Final continuation byte completes U+4E2D.
        buf.push_back(static_cast<char>(0xAD));
        check(sandrune_mobile_utf8_tail_is_complete(buf.data(), buf.size()), "completed 3-byte UTF-8 detected complete");
        rb.accept_generated_token(13, sandrune_mobile_utf8_tail_is_complete(buf.data(), buf.size()));
        check(rb.is_forcing() && rb.next_forced_token() == 200, "transitions to FORCING after UTF-8 completes");
        rb.accept_generated_token(200, true);
        check(rb.is_forcing() && rb.next_forced_token() == 101, "forces </think> token");
        rb.accept_generated_token(101, true);
        check(rb.state == SANDRUNE_REASONING_DONE && !rb.is_forcing(), "DONE after forced close");
        // Re-arms cleanly if model opens a second <think> block.
        rb.accept_generated_token(100, true);
        check(rb.state == SANDRUNE_REASONING_COUNTING && rb.remaining == 2, "re-arms on second <think>");
    }
    {
        // Case 4: natural </think> before budget exhausts does not force.
        sandrune_mobile_reasoning_budget_t rb;
        rb.init(5, {{100}}, {{101}}, {200, 101});
        rb.accept_generated_token(100, true);
        rb.accept_generated_token(11, true);
        rb.accept_generated_token(101, true);
        check(rb.state == SANDRUNE_REASONING_DONE && !rb.is_forcing(), "natural </think> finishes cleanly");
        // Malformed trailing byte never deadlocks UTF-8 check.
        const char bad_utf8[2] = {'a', static_cast<char>(0xFF)};
        check(sandrune_mobile_utf8_tail_is_complete(bad_utf8, 2), "malformed UTF-8 fail-safe");
    }

    std::cout << "4/4 mobile reasoning budget cases passed\n";

    const int32_t lcp_prev[] = {1, 2, 100, 10, 11};
    const int32_t lcp_ext[] = {1, 2, 100, 10, 11, 12, 13};
    const int32_t lcp_div[] = {1, 2, 100, 99, 11};
    check(sandrune_mobile_lcp_reuse(lcp_prev, 5, lcp_ext, 7) == 5U, "lcp exact prefix");
    check(sandrune_mobile_lcp_reuse(lcp_prev, 5, lcp_div, 5) == 3U, "lcp <think> divergence");
    check(sandrune_mobile_lcp_reuse(lcp_prev, 5, lcp_prev, 5) == 4U, "lcp identical regenerate clamps to cur_n-1");
    check(sandrune_mobile_lcp_reuse(nullptr, 0, lcp_prev, 5) == 0U &&
          sandrune_mobile_lcp_reuse(lcp_prev, 5, lcp_prev, 0) == 0U &&
          sandrune_mobile_lcp_reuse(lcp_prev, 5, lcp_prev, 1) == 0U, "lcp empty/single clamps to 0");
    std::cout << "4/4 mobile lcp reuse cases passed\n";
    return 0;
}
