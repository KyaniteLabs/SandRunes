#ifndef SANDRUNE_MOBILE_REASONING_BUDGET_H
#define SANDRUNE_MOBILE_REASONING_BUDGET_H

/*
 * Shared mobile reasoning-budget controller (<think> ... </think>) for
 * iOS/iPadOS and Android. Pure C++17 header: zero OS headers, zero raw
 * assertions, UTF-8 boundary safe, re-armable across multiple thinking blocks.
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

enum sandrune_mobile_reasoning_state_t {
    SANDRUNE_REASONING_IDLE         = 0,
    SANDRUNE_REASONING_COUNTING     = 1,
    SANDRUNE_REASONING_WAITING_UTF8 = 2,
    SANDRUNE_REASONING_FORCING      = 3,
    SANDRUNE_REASONING_DONE         = 4
};

inline bool sandrune_mobile_utf8_is_complete(const char * data, size_t len) {
    size_t i = 0;
    while (i < len) {
        const unsigned char c = static_cast<unsigned char>(data[i]);
        size_t need = 1;
        if ((c & 0x80U) == 0x00U) {
            need = 1;
        } else if ((c & 0xE0U) == 0xC0U) {
            need = 2;
        } else if ((c & 0xF0U) == 0xE0U) {
            need = 3;
        } else if ((c & 0xF8U) == 0xF0U) {
            need = 4;
        } else {
            return false;
        }
        if (i + need > len) {
            return false;
        }
        for (size_t k = 1; k < need; ++k) {
            if ((static_cast<unsigned char>(data[i + k]) & 0xC0U) != 0x80U) {
                return false;
            }
        }
        i += need;
    }
    return true;
}

/* Check whether the trailing UTF-8 sequence of an accumulated buffer is complete.
 * Returns true on ASCII, complete multi-byte sequences, or malformed bytes (never deadlocks). */
inline bool sandrune_mobile_utf8_tail_is_complete(const char * data, size_t len) {
    if (!data || len == 0) {
        return true;
    }
    size_t back = 0;
    size_t pos  = len;
    while (pos > 0 && back < 4) {
        --pos;
        const unsigned char c = static_cast<unsigned char>(data[pos]);
        if ((c & 0xC0U) != 0x80U) {
            size_t need = 1;
            if ((c & 0x80U) == 0x00U) {
                need = 1;
            } else if ((c & 0xE0U) == 0xC0U) {
                need = 2;
            } else if ((c & 0xF0U) == 0xE0U) {
                need = 3;
            } else if ((c & 0xF8U) == 0xF0U) {
                need = 4;
            } else {
                return true;
            }
            return (pos + need) <= len;
        }
        ++back;
    }
    return true;
}

struct sandrune_mobile_seq_matcher_t {
    std::vector<std::vector<int32_t>> seqs;
    std::vector<int32_t>              ring;
    size_t                            max_len = 0;

    void init(const std::vector<std::vector<int32_t>> & patterns) {
        seqs.clear();
        ring.clear();
        max_len = 0;
        for (const auto & p : patterns) {
            if (p.empty()) {
                continue;
            }
            if (std::find(seqs.begin(), seqs.end(), p) == seqs.end()) {
                seqs.push_back(p);
                max_len = std::max(max_len, p.size());
            }
        }
    }

    void reset() {
        ring.clear();
    }

    bool advance(int32_t tok) {
        if (max_len == 0) {
            return false;
        }
        ring.push_back(tok);
        if (ring.size() > max_len) {
            ring.erase(ring.begin());
        }
        for (const auto & p : seqs) {
            if (p.size() <= ring.size()) {
                const size_t off = ring.size() - p.size();
                if (std::equal(p.begin(), p.end(), ring.begin() + static_cast<ptrdiff_t>(off))) {
                    ring.clear();
                    return true;
                }
            }
        }
        return false;
    }
};

struct sandrune_mobile_reasoning_budget_t {
    bool                              enabled       = false;
    int32_t                           budget        = -1;
    int32_t                           remaining     = 0;
    sandrune_mobile_reasoning_state_t state         = SANDRUNE_REASONING_IDLE;
    size_t                            force_pos     = 0;
    int32_t                           reasoning_tok = 0;
    sandrune_mobile_seq_matcher_t     start_matcher;
    sandrune_mobile_seq_matcher_t     end_matcher;
    std::vector<int32_t>              forced_tokens;

    void init(
        int32_t                                   max_reasoning_tokens,
        const std::vector<std::vector<int32_t>> & start_seqs,
        const std::vector<std::vector<int32_t>> & end_seqs,
        const std::vector<int32_t>              & close_tokens) {
        enabled       = false;
        budget        = max_reasoning_tokens;
        remaining     = max_reasoning_tokens > 0 ? max_reasoning_tokens : 0;
        state         = SANDRUNE_REASONING_IDLE;
        force_pos     = 0;
        reasoning_tok = 0;
        start_matcher.init(start_seqs);
        end_matcher.init(end_seqs);
        forced_tokens = close_tokens;
        if (budget >= 0 && !start_matcher.seqs.empty() && !end_matcher.seqs.empty() && !forced_tokens.empty()) {
            enabled = true;
        }
    }

    void accept_prompt_token(int32_t tok) {
        if (!enabled) {
            return;
        }
        if (state == SANDRUNE_REASONING_IDLE || state == SANDRUNE_REASONING_DONE) {
            if (start_matcher.advance(tok)) {
                end_matcher.reset();
                remaining = budget;
                force_pos = 0;
                state     = (budget <= 0) ? SANDRUNE_REASONING_FORCING : SANDRUNE_REASONING_COUNTING;
            }
            return;
        }
        if (end_matcher.advance(tok)) {
            start_matcher.reset();
            force_pos = 0;
            state     = SANDRUNE_REASONING_DONE;
        }
    }

    bool is_forcing() const {
        return enabled && state == SANDRUNE_REASONING_FORCING && force_pos < forced_tokens.size();
    }

    int32_t next_forced_token() const {
        if (!is_forcing()) {
            return -1;
        }
        return forced_tokens[force_pos];
    }

    void accept_generated_token(int32_t tok, bool utf8_complete) {
        if (!enabled) {
            return;
        }
        switch (state) {
            case SANDRUNE_REASONING_IDLE:
            case SANDRUNE_REASONING_DONE:
                if (start_matcher.advance(tok)) {
                    end_matcher.reset();
                    remaining = budget;
                    force_pos = 0;
                    state     = (budget <= 0) ? SANDRUNE_REASONING_FORCING : SANDRUNE_REASONING_COUNTING;
                }
                break;

            case SANDRUNE_REASONING_COUNTING:
            case SANDRUNE_REASONING_WAITING_UTF8:
                if (end_matcher.advance(tok)) {
                    start_matcher.reset();
                    force_pos = 0;
                    state     = SANDRUNE_REASONING_DONE;
                    break;
                }
                ++reasoning_tok;
                if (state == SANDRUNE_REASONING_WAITING_UTF8) {
                    if (utf8_complete) {
                        state     = SANDRUNE_REASONING_FORCING;
                        force_pos = 0;
                        end_matcher.reset();
                    }
                } else {
                    --remaining;
                    if (remaining <= 0) {
                        end_matcher.reset();
                        force_pos = 0;
                        state     = utf8_complete ? SANDRUNE_REASONING_FORCING : SANDRUNE_REASONING_WAITING_UTF8;
                    }
                }
                break;

            case SANDRUNE_REASONING_FORCING:
                if (end_matcher.advance(tok)) {
                    start_matcher.reset();
                    force_pos = 0;
                    state     = SANDRUNE_REASONING_DONE;
                    break;
                }
                if (force_pos < forced_tokens.size() && tok == forced_tokens[force_pos]) {
                    ++force_pos;
                    if (force_pos >= forced_tokens.size()) {
                        start_matcher.reset();
                        force_pos = 0;
                        state     = SANDRUNE_REASONING_DONE;
                    }
                } else {
                    force_pos = (!forced_tokens.empty() && tok == forced_tokens[0]) ? 1 : 0;
                    if (force_pos >= forced_tokens.size()) {
                        start_matcher.reset();
                        force_pos = 0;
                        state     = SANDRUNE_REASONING_DONE;
                    }
                }
                break;
        }
    }
};

#endif /* SANDRUNE_MOBILE_REASONING_BUDGET_H */
