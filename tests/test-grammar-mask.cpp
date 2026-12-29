#include "../src/llama-grammar.h"
#include "chat.h"
#include "gguf.h"
#include "json-schema-to-grammar.h"
#include "sampling.h"
#include "speculative.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <thread>

static const char * vocab_path = "models/ggml-vocab-qwen2.gguf";
using grammar_ptr = std::unique_ptr<llama_grammar>;

static grammar_ptr make_grammar(const llama_vocab * vocab, const std::string & text) {
    grammar_ptr g(llama_grammar_init_impl(vocab, text.c_str(), "root", false, nullptr, 0, nullptr, 0));
    GGML_ASSERT(g);
    return g;
}

static std::vector<llama_token_data> candidates(const llama_vocab * vocab) {
    std::vector<llama_token_data> result;
    for (int i = 0; i < llama_vocab_n_tokens(vocab); ++i) {
        result.push_back({ i, float(i + 1), 0.25f });
    }
    return result;
}

static void compare(const llama_grammar & g) {
    auto ref = candidates(g.vocab);
    std::reverse(ref.begin(), ref.end());
    const auto initial = ref;
    llama_token_data_array a { ref.data(), ref.size(), -1, false };
    llama_grammar_apply_reference(g, &a);
    for (bool cache : {false, true, true}) {
        auto actual = initial;
        llama_token_data_array b { actual.data(), actual.size(), -1, false };
        llama_grammar_apply_impl(g, &b, cache);
        for (size_t i = 0; i < ref.size(); ++i) {
            if (actual[i].logit != ref[i].logit) {
                fprintf(stderr, "mask mismatch id=%d expected=%g got=%g remain=%d\n",
                        ref[i].id, ref[i].logit, actual[i].logit, g.partial_utf8.n_remain);
                throw std::runtime_error("mask mismatch");
            }
            GGML_ASSERT(actual[i].id == ref[i].id && actual[i].p == ref[i].p);
        }
    }
}

static llama_token one(const llama_vocab * vocab, const std::string & text) {
    auto tokens = common_tokenize(vocab, text, false, false);
    GGML_ASSERT(tokens.size() == 1);
    return tokens.front();
}

static void test_masks(const llama_vocab * vocab) {
    const auto a = one(vocab, "a");
    const auto b = one(vocab, "b");
    auto first = make_grammar(vocab, "root ::= \"a\"");
    auto peer = make_grammar(vocab, "root ::= \"a\"");
    auto other = make_grammar(vocab, "root ::= \"b\"");
    std::thread t([&] { compare(*first); });
    compare(*other);
    t.join();
    const auto before = llama_grammar_cache_info(*vocab);
    compare(*peer);
    GGML_ASSERT(llama_grammar_cache_info(*vocab).hits >= before.hits + 2);
    llama_grammar_copy(*other, *first);
    llama_grammar_copy(*other, *other);
    try {
        llama_grammar_accept_impl(*other, b);
        GGML_ABORT("invalid transition accepted");
    } catch (const std::runtime_error &) {}
    compare(*other);
    llama_grammar_accept_impl(*other, a);
    compare(*other);
    compare(*first);

    for (const auto & rule : { "root ::= . *", "root ::= [a-z0-9]+", "root ::= \"(\" root \" )\" | \"ok\"",
                               "root ::= <[0,5-8]> | \"a\" <[64]>", "root ::= !<[64-70]>" }) {
        compare(*make_grammar(vocab, rule));
    }
    auto split = make_grammar(vocab, R"(root ::= "\U0001f600" | "\u20ac" | "\u00e9")");
    for (const std::string bytes : { "\xf0", "\xf0\x9f", "\xf0\x9f\x98", "\xe2", "\xe2\x82", "\xc3" }) {
        split->partial_utf8 = llama_grammar_decode_utf8(bytes, {}).second;
        compare(*split);
    }
    grammar_ptr lazy(llama_grammar_init_impl(vocab, "root ::= \"ab\"", "root", true, nullptr, 0, &a, 1));
    GGML_ASSERT(lazy);
    compare(*lazy);
    llama_grammar_accept_impl(*lazy, a);
    GGML_ASSERT(!lazy->awaiting_trigger);
    compare(*lazy);
    const char * pattern = "x";
    grammar_ptr triggered(llama_grammar_init_impl(vocab, "root ::= \"xy\"", "root", true, &pattern, 1, nullptr, 0));
    llama_grammar_accept_impl(*triggered, one(vocab, "x"));
    GGML_ASSERT(!triggered->awaiting_trigger);
    compare(*triggered);

    auto json = make_grammar(vocab, json_schema_to_grammar(common_json::parse(R"({"type":"string"})"), true));
    compare(*json);
    llama_grammar_accept_str(*json, "\"");
    compare(*json);
    llama_grammar_accept_str(*json, "\\");
    compare(*json);
    auto regex = make_grammar(vocab, json_schema_to_grammar(common_json::parse(R"({"type":"string","pattern":"^[A-Z]{1,3}[0-9]+$"})"), true));
    llama_grammar_accept_str(*regex, "\"A");
    compare(*regex);

    // Exhaust even a full 16 MiB cache with distinct offsets of one rule.
    auto many = make_grammar(vocab, "root ::= \"" + std::string(920, 'a') + "\"");
    auto data = candidates(vocab);
    llama_token_data_array subset { data.data(), 256, -1, false };
    for (int i = 0; i < 920; ++i) {
        data[a].logit = data[b].logit = 0.0f;
        llama_grammar_apply_impl(*many, &subset);
        GGML_ASSERT(data[a].logit == 0 && data[b].logit == -INFINITY);
        llama_grammar_accept_impl(*many, a);
    }
    const auto info = llama_grammar_cache_info(*vocab);
    GGML_ASSERT(info.bytes <= 16 * 1024 * 1024 && info.evictions > 0);
    compare(*first);
    printf("mask parity passed, hits=%zu misses=%zu evictions=%zu cap=%zu\n", info.hits, info.misses, info.evictions, info.bytes);
}

static void test_schema(const llama_vocab * vocab) {
    for (const char * text : {
            R"({"$ref":"#/$defs/a","$defs":{"a":{"$ref":"#/$defs/a"}}})",
            R"({"$ref":"#/$defs/~2","$defs":{"~2":{}}})",
            R"({"$ref":"#/items/0x","items":[{}]})",
            R"({"type":"integer","exclusiveMinimum":9223372036854775807})",
            R"({"type":"integer","maximum":1e80})",
            R"({"type":"string","pattern":"^a{999999999999}$"})",
            R"({"type":"string","pattern":"^a{3,1}$"})",
            R"({"type":"string","pattern":"^\\uD800$"})",
            R"({"type":"string","pattern":"^\\uDC00$"})",
            R"({"type":"string","pattern":"^\\U00110000$"})" }) {
        try {
            json_schema_to_grammar(common_json::parse(text), true);
            GGML_ABORT("unsafe schema accepted: %s", text);
        } catch (const std::invalid_argument &) {}
    }
    auto schema = common_json::parse(R"({"$defs":{"a/b~":{"type":"string","pattern":"^\\uD83D\\uDE00$"}},
        "anyOf":[{"$ref":"#/$defs/a~1b~0"},{"$ref":"#/$defs/a~1b~0"}]})");
    auto g = make_grammar(vocab, json_schema_to_grammar(schema, true));
    llama_grammar_accept_str(*g, "\"\xf0\x9f\x98\x80\"");
    compare(*g);
}

static void test_drafts(const llama_vocab * vocab) {
    auto a = one(vocab, "a"), b = one(vocab, "b"), c = one(vocab, "c");
    llama_sampler_ptr sampler(llama_sampler_init_grammar(vocab, "root ::= \"ab\" | \"ca\"", "root"));
    GGML_ASSERT(common_speculative_grammar_prefix(sampler.get(), {a, c, b}) == 1);
    GGML_ASSERT(common_speculative_grammar_prefix(sampler.get(), {c, a}) == 2);
    GGML_ASSERT(common_speculative_grammar_prefix(sampler.get(), {b}) == 0);
    GGML_ASSERT(common_speculative_grammar_prefix(sampler.get(), {a, b}) == 2);
    auto left = common_speculative_grammar_branch(sampler.get(), a);
    auto right = common_speculative_grammar_branch(sampler.get(), c);
    GGML_ASSERT(left && right);
    GGML_ASSERT(!common_speculative_grammar_branch(left.get(), c));
    GGML_ASSERT(common_speculative_grammar_branch(left.get(), b));
    GGML_ASSERT(common_speculative_grammar_branch(right.get(), a));
    GGML_ASSERT(!common_speculative_grammar_branch(right.get(), b));
    llama_sampler_accept(sampler.get(), a);
    GGML_ASSERT(common_speculative_grammar_prefix(sampler.get(), {b}) == 1);
}

static void test_tools(const llama_model * model) {
    auto vocab = llama_model_get_vocab(model);
    std::ifstream file("models/templates/Qwen-Qwen2.5-7B-Instruct.jinja");
    GGML_ASSERT(file);
    const std::string source((std::istreambuf_iterator<char>(file)), {});
    auto tmpls = common_chat_templates_init(nullptr, source);
    common_chat_templates_inputs inputs;
    common_chat_msg msg;
    msg.role = "user";
    msg.content = "Look up a city";
    inputs.messages.push_back(msg);
    inputs.tools.push_back({"weather", "Look up weather", R"({"type":"object","properties":{}})"});
    common_chat_session automatic(tmpls.get(), nullptr, inputs);
    inputs.tool_choice = COMMON_CHAT_TOOL_CHOICE_NONE;
    common_chat_session none(tmpls.get(), nullptr, inputs);
    GGML_ASSERT(automatic.prompt().str().find("weather") != std::string::npos);
    GGML_ASSERT(automatic.prompt().str() == none.prompt().str());
    auto prefix = common_tokenize(vocab, automatic.prompt().str(), false, true);
    GGML_ASSERT(prefix == common_tokenize(vocab, none.prompt().str(), false, true));
    common_params_sampling params;
    none.apply_sampling(params);
    common_sampler_ptr sampler(common_sampler_init(model, params));
    auto guard = common_sampler_get_active_grammar(sampler.get());
    GGML_ASSERT(guard);
    auto marker = common_tokenize(vocab, "Hello <tool_call>\n", false, false);
    GGML_ASSERT(marker.size() > 1);
    GGML_ASSERT(common_speculative_grammar_prefix(guard, marker) < marker.size());
    auto safe = common_tokenize(vocab, "Hello <tool_calls>", false, false);
    GGML_ASSERT(common_speculative_grammar_prefix(guard, safe) == safe.size());
    common_chat_input call("<tool_call>\n{\"name\":\"weather\",\"arguments\":{}}\n</tool_call>");
    GGML_ASSERT(none.feed(call).tool_calls.empty() && none.finish().tool_calls.empty());
    printf("tool_choice=none: %zu/%zu identical prompt tokens, split marker rejected\n", prefix.size(), prefix.size());
}

// The repository's Qwen2 tokenizer has 151936 entries. Add 128 distinct
// normal pieces in memory to measure exactly 152064 ids without model weights.
static llama_model_ptr benchmark_model(llama_model_params params) {
    std::unique_ptr<gguf_context, decltype(&gguf_free)> meta(gguf_init_from_file(vocab_path, {true, nullptr}), gguf_free);
    GGML_ASSERT(meta);
    auto * ctx = meta.get();
    const auto key = gguf_find_key(ctx, "tokenizer.ggml.tokens");
    const auto n = gguf_get_arr_n(ctx, key);
    GGML_ASSERT(n == 151936);
    std::vector<std::string> words;
    for (size_t i = 0; i < n; ++i) {
        words.emplace_back(gguf_get_arr_str(ctx, key, i));
    }
    while (words.size() < 152064) {
        words.emplace_back("extraPiece" + std::to_string(words.size()));
    }
    std::vector<const char *> data;
    for (const auto & word : words) {
        data.push_back(word.c_str());
    }
    gguf_set_arr_str(ctx, "tokenizer.ggml.tokens", data.data(), data.size());
    for (const char * name : {"tokenizer.ggml.token_type", "tokenizer.ggml.scores"}) {
        auto k = gguf_find_key(ctx, name);
        if (k < 0) {
            continue;
        }
        const auto * raw = static_cast<const uint32_t *>(gguf_get_arr_data(ctx, k));
        std::vector<uint32_t> values(raw, raw + n);
        values.resize(data.size(), gguf_get_arr_type(ctx, k) == GGUF_TYPE_INT32 ? 1 : 0);
        gguf_set_arr_data(ctx, name, gguf_get_arr_type(ctx, k), values.data(), values.size());
    }
    return llama_model_ptr(llama_model_init_from_user(ctx, [](ggml_tensor *, void *) {}, nullptr, params));
}

static void benchmark(const llama_vocab * vocab) {
    using clock = std::chrono::steady_clock;
    GGML_ASSERT(llama_vocab_n_tokens(vocab) == 152064);
    auto schema = common_json::parse(R"({"type":"object","properties":{"name":{"type":"string"},"list":{"type":"array","items":{"type":"integer"}},"ok":{"type":"boolean"}},"required":["name","list","ok"],"additionalProperties":false})");
    const auto text = json_schema_to_grammar(schema, true);
    std::string trace = R"({"name":"SandRunes","list":[10,20,30,40,50,60,70,80],"ok":true})";
    GGML_ASSERT(trace.size() <= 64);
    trace.insert(trace.find("Runes"), 64 - trace.size(), 'a');
    llama_tokens tokens;
    for (char c : trace) {
        tokens.push_back(one(vocab, std::string(1, c)));
    }
    auto initial = candidates(vocab);
    auto t = clock::now();
    llama_grammar_cache_info(*vocab);
    printf("trie build %.2f us\n", std::chrono::duration<double, std::micro>(clock::now() - t).count());
    std::vector<std::vector<uint64_t>> expected;
    auto run = [&](int mode) {
        auto g = make_grammar(vocab, text);
        double us = 0;
        size_t step = 0;
        for (auto token : tokens) {
            auto data = initial;
            llama_token_data_array row {data.data(), data.size(), -1, false};
            const auto start = clock::now();
            if (mode == 0) {
                llama_grammar_apply_reference(*g, &row);
            } else {
                llama_grammar_apply_impl(*g, &row, mode == 2);
            }
            us += std::chrono::duration<double, std::micro>(clock::now() - start).count();
            GGML_ASSERT(std::isfinite(data[token].logit));
            std::vector<uint64_t> bits(data.size() / 64);
            for (size_t i = 0; i < data.size(); ++i) {
                if (std::isfinite(data[i].logit)) {
                    bits[i / 64] |= UINT64_C(1) << (i % 64);
                }
            }
            if (expected.size() == step) {
                expected.push_back(std::move(bits));
            } else {
                GGML_ASSERT(bits == expected[step]);
            }
            llama_grammar_accept_impl(*g, token);
            ++step;
        }
        return us / tokens.size();
    };
    for (int mode : {1, 2}) {
        if (mode == 2) {
            run(mode);
        }
        const auto misses = llama_grammar_cache_info(*vocab).misses;
        const auto a1 = run(0);
        const auto b1 = run(mode);
        const auto b2 = run(mode);
        const auto a2 = run(0);
        GGML_ASSERT(llama_grammar_cache_info(*vocab).misses == misses);
        printf("152064 ids 64 steps %s A1 %.2f B1 %.2f B2 %.2f A2 %.2f us/step %.2fx\n",
               mode == 1 ? "cold" : "warm", a1, b1, b2, a2, (a1 + a2) / (b1 + b2));
    }
    auto g = make_grammar(vocab, text);
    double lookup_us = 0;
    for (auto token : tokens) {
        const auto start = clock::now();
        auto mask = llama_grammar_get_mask(*g);
        lookup_us += std::chrono::duration<double, std::micro>(clock::now() - start).count();
        GGML_ASSERT((mask->at(token / 64) >> (token % 64)) & 1);
        llama_grammar_accept_impl(*g, token);
    }
    printf("warm packed mask lookup %.3f us/step\n", lookup_us / tokens.size());
}

int main(int argc, char ** argv) {
    llama_backend_init();
    auto params = llama_model_default_params();
    params.vocab_only = true;
    if (argc == 2 && std::string(argv[1]) == "--bench") {
        auto model = benchmark_model(params);
        GGML_ASSERT(model);
        benchmark(llama_model_get_vocab(model.get()));
    } else {
        llama_model_ptr model(llama_model_load_from_file(vocab_path, params));
        GGML_ASSERT(model);
        const auto * vocab = llama_model_get_vocab(model.get());
        GGML_ASSERT(llama_vocab_n_tokens(vocab) >= 32768);
        test_masks(vocab);
        test_schema(vocab);
        test_drafts(vocab);
        test_tools(model.get());
    }
    llama_backend_free();
}
