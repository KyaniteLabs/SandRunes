#pragma once

#include "llama.h"
#include "oecp.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

// Both transports must hash and advertise exactly the same token sequence.
struct llama_oecp_tokenizer {
    std::vector<uint32_t> eos;
    std::vector<uint32_t> probe;
    uint64_t fingerprint = 0;
    std::string hex;

    bool init(const llama_vocab * vocab) {
        eos.clear();
        probe.clear();
        fingerprint = 0;
        hex.clear();
        if (!vocab || llama_vocab_type(vocab) == LLAMA_VOCAB_TYPE_NONE || llama_vocab_n_tokens(vocab) <= 0) {
            return false;
        }
        const char * text = OECP_VOCAB_PROBE_V1;
        const int32_t len = (int32_t) std::strlen(text);
        const int32_t need = llama_tokenize(vocab, text, len, nullptr, 0, false, true);
        if (need >= 0 || need == INT32_MIN) {
            return false;
        }
        std::vector<llama_token> tokens(-need);
        if (llama_tokenize(vocab, text, len, tokens.data(), -need, false, true) != -need) {
            return false;
        }
        probe.assign(tokens.begin(), tokens.end());
        eos.clear();
        const llama_token end = llama_vocab_eos(vocab);
        if (end >= 0) {
            eos.push_back((uint32_t) end);
        }
        fingerprint = oecp_vocab_fingerprint_v1((uint32_t) llama_vocab_n_tokens(vocab),
                eos.data(), eos.size(), probe.data(), probe.size());
        char buf[19];
        std::snprintf(buf, sizeof(buf), "0x%016llx", (unsigned long long) fingerprint);
        hex = buf;
        return true;
    }
};
