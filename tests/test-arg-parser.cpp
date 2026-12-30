#include "arg.h"
#include "common.h"
#include "download.h"
#include "fit.h"
#include "llama.h"
#include "speculative.h"

#include "../ggml/src/ggml-backend-impl.h"

#include <cmath>
#include <limits>
#include <string>
#include <vector>
#include <sstream>
#include <unordered_set>

#undef NDEBUG
#include <cassert>

static std::vector<char *> list_str_to_char(std::vector<std::string> & argv) {
    std::vector<char *> res;
    for (auto & arg : argv) {
        res.push_back(arg.data());
    }
    return res;
}

// Run the fitter with fixed measurements so the memory boundaries are repeatable.
void common_moe_cache_fit(common_params & params, decltype(common_get_device_memory_data) * measure_memory);

static void test_uma_moe_cache_fit() {
    if (SIZE_MAX <= UINT32_MAX || !llama_supports_mmap()) {
        return;
    }

    constexpr size_t mib = 1024*1024;
    constexpr int n_layers = 8;
    static ggml_backend_reg reg = [] {
        ggml_backend_reg r = {};
        r.iface.get_name = [](ggml_backend_reg_t) { return "Vulkan"; };
        return r;
    }();
    static ggml_backend_device dev = [] {
        ggml_backend_device d = {};
        d.reg = &reg;
        d.iface.get_type = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_IGPU; };
        d.iface.get_props = [](ggml_backend_dev_t, ggml_backend_dev_props * props) { *props = {}; };
        return d;
    }();
    static ggml_backend_device discrete_dev = [] {
        ggml_backend_device d = dev;
        d.iface.get_type = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; };
        return d;
    }();

    const auto measure = [](const std::vector<std::string> & paths, const llama_model_params * mparams,
            const llama_context_params * cparams, std::vector<ggml_backend_dev_t> & devs,
            uint32_t & layers, uint32_t &, uint32_t &, uint32_t & experts, common_fit_loaded *, ggml_log_level) {
        layers = n_layers;
        experts = 8;
        devs = { paths.front() == "discrete.gguf" ? &discrete_dev : &dev };

        size_t cpu_layers = 0;
        const auto * overrides = mparams->tensor_buft_overrides;
        if (overrides && overrides[0].pattern) {
            if (std::string(overrides[0].pattern) == LLM_FFN_EXPS_REGEX) {
                cpu_layers = n_layers;
            } else {
                while (overrides[cpu_layers].pattern) {
                    GGML_ASSERT(overrides[cpu_layers].pattern == llm_ffn_block_regex(cpu_layers, LLM_FFN_EXPS_REGEX));
                    ++cpu_layers;
                }
            }
        }

        common_device_memory_data_vec memory(2);
        memory[0].free = (paths.front() == "no-room.gguf" ? 4096 : (paths.front() == "cmoe-only.gguf" ? 5120 : 7168))*mib;
        memory[0].model = (512 + (n_layers - cpu_layers)*1024)*mib;
        memory[0].context = 256*mib + cparams->moe_cache_size;
        memory[1].moe_host_experts = cpu_layers*1024*mib;
        memory[1].model = 128*mib + memory[1].moe_host_experts;
        if (paths.front() == "tight.gguf" && cpu_layers == n_layers) {
            memory[1].compute = 2048*mib;
        }
        return memory;
    };

    const auto fit = [&](const char * model, std::vector<std::string> extra) {
        std::vector<std::string> argv = { "binary_name", "-m", model, "--moe-cache-fit", "-lm", "mmap", "-fitt", "64", "-ub", "256" };
        argv.insert(argv.end(), extra.begin(), extra.end());
        common_params params;
        GGML_ASSERT(common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
        common_moe_cache_fit(params, measure);
        return params;
    };

    const auto partial = fit("model.gguf", {});
    GGML_ASSERT(partial.moe_cache_size == 0);
    for (int i = 0; i < 6; ++i) {
        GGML_ASSERT(partial.tensor_buft_overrides[i].pattern != nullptr);
        GGML_ASSERT(partial.tensor_buft_overrides[i].pattern == llm_ffn_block_regex(i, LLM_FFN_EXPS_REGEX));
    }
    GGML_ASSERT(partial.tensor_buft_overrides[6].pattern == nullptr);

    const auto explicit_placement = fit("model.gguf", { "-cmoe", "--moe-cache-host-mib", "256" });
    GGML_ASSERT(explicit_placement.tensor_buft_overrides[0].pattern != nullptr);
    GGML_ASSERT(std::string(explicit_placement.tensor_buft_overrides[0].pattern) == LLM_FFN_EXPS_REGEX);
    GGML_ASSERT(explicit_placement.moe_cache_host_size == 256*mib);
    GGML_ASSERT(explicit_placement.moe_cache_size == 1784*mib);

    const auto tight = fit("tight.gguf", {});
    GGML_ASSERT(tight.moe_cache_size == 0);
    GGML_ASSERT(tight.tensor_buft_overrides[5].pattern != nullptr);
    GGML_ASSERT(tight.tensor_buft_overrides[5].pattern == llm_ffn_block_regex(5, LLM_FFN_EXPS_REGEX));
    GGML_ASSERT(tight.tensor_buft_overrides[6].pattern == nullptr);

    const auto cmoe_only = fit("cmoe-only.gguf", {});
    GGML_ASSERT(cmoe_only.moe_cache_size == 0);
    GGML_ASSERT(cmoe_only.tensor_buft_overrides[0].pattern != nullptr);
    GGML_ASSERT(std::string(cmoe_only.tensor_buft_overrides[0].pattern) == LLM_FFN_EXPS_REGEX);
    GGML_ASSERT(cmoe_only.tensor_buft_overrides[1].pattern == nullptr);

    const auto no_room = fit("no-room.gguf", {});
    GGML_ASSERT(no_room.moe_cache_size == 0);
    GGML_ASSERT(no_room.tensor_buft_overrides[0].pattern == nullptr);

    const auto discrete = fit("discrete.gguf", { "-cmoe", "--moe-cache-host-mib", "256" });
    GGML_ASSERT(discrete.moe_cache_host_size == 256*mib);
    GGML_ASSERT(discrete.moe_cache_size == 6264*mib);
}

static void test(void) {
    common_params params;

    auto assert_output_limits = [](int32_t n_batch, int32_t n_parallel, int32_t n_draft,
                                   int32_t total, int32_t per_seq) {
        const auto limits = common_speculative_get_output_limits(n_batch, n_parallel, n_draft);
        assert(limits.total == total);
        assert(limits.per_seq == per_seq);
    };

    assert_output_limits(16, 2,  3, 8, 4);
    assert_output_limits(16, 2, -1, 2, 1);
    assert_output_limits( 6, 2,  3, 6, 4);
    assert_output_limits( 2, 1,  3, 2, 2);
    assert_output_limits(
            std::numeric_limits<int32_t>::max(),
            std::numeric_limits<int32_t>::max(),
            std::numeric_limits<int32_t>::max(),
            std::numeric_limits<int32_t>::max(),
            std::numeric_limits<int32_t>::max());

    {
        common_params_speculative spec;
        spec.synth_len = 3.4;

        auto assert_invalid = [](const common_params_speculative & value, int32_t n_max) {
            try {
                common_speculative_synth_rates_resolve(&value, n_max);
                assert(false);
            } catch (const std::invalid_argument &) {
            }
        };

        const auto rates = common_speculative_synth_rates_resolve(&spec, 4);
        assert(rates.size() == 4);
        assert(std::abs(rates[0] - 0.80581) < 1e-5);
        assert(std::abs(rates[1] - 0.64933) < 1e-5);
        assert(std::abs(rates[2] - 0.52323) < 1e-5);
        assert(std::abs(rates[3] - 0.42163) < 1e-5);
        assert(std::abs(1.0 + rates[0] + rates[1] + rates[2] + rates[3] - 3.4) < 1e-8);

        spec.synth_len = 1.0;
        assert(common_speculative_synth_rates_resolve(&spec, 4) == std::vector<double>({0.0, 0.0, 0.0, 0.0}));

        spec.synth_len = 5.0;
        assert(common_speculative_synth_rates_resolve(&spec, 4) == std::vector<double>({1.0, 1.0, 1.0, 1.0}));

        spec.synth_len = 5.1;
        assert_invalid(spec, 4);

        spec.synth_len = std::numeric_limits<double>::quiet_NaN();
        assert_invalid(spec, 4);

        spec.synth_len = 0.0;
        assert_invalid(spec, 4);

        spec.synth_len = -1.0;
        spec.synth_rates = {0.8, 0.6, 0.4};
        assert_invalid(spec, 4);

        spec.synth_rates = {0.8, 0.6, 0.4, 0.2};
        assert(common_speculative_synth_rates_resolve(&spec, 4) == spec.synth_rates);

        spec.synth_rates = {0.8, 0.9, 0.4, 0.2};
        assert_invalid(spec, 4);

        spec.synth_rates = {0.8, std::numeric_limits<double>::quiet_NaN(), 0.4, 0.2};
        assert_invalid(spec, 4);

        spec.synth_rates = {0.8, 0.6, 0.4, -0.2};
        assert_invalid(spec, 4);

        spec.synth_rates = {0.8, 0.6, 0.4, 0.2};
        spec.synth_len = 3.0;
        assert_invalid(spec, 4);
    }

    {
        common_params base;
        base.n_parallel = 4;
        base.n_outputs_max_per_seq = 8;
        base.n_ubatch = 512;
        base.moe_cache_size = 1024;
        base.moe_cache_host_size = 2048;

        {
            const auto draft = common_base_params_to_speculative(base);
            assert(draft.n_outputs_max == 4);
            assert(draft.n_outputs_max_per_seq == 1);
            assert(draft.n_ubatch == 512); // inherits the target by default
            assert(draft.moe_cache_size == 0);
            assert(draft.moe_cache_host_size == 0);
        }

        base.speculative.draft.n_ubatch = 8;
        {
            const auto draft = common_base_params_to_speculative(base);
            assert(draft.n_ubatch == 8);
        }

        base.moe_cache_fit = true;
        {
            const auto draft = common_base_params_to_speculative(base);
            assert(!draft.moe_cache_fit); // the MoE cache is only used by the target context
        }
    }

    printf("test-arg-parser: make sure there is no duplicated arguments in any examples\n\n");
    for (int ex = 0; ex < LLAMA_EXAMPLE_COUNT; ex++) {
        try {
            auto ctx_arg = common_params_parser_init(params, (enum llama_example)ex);
            common_params_add_preset_options(ctx_arg.options);
            std::unordered_set<std::string> seen_args;
            std::unordered_set<std::string> seen_env_vars;
            for (const auto & opt : ctx_arg.options) {
                // check for args duplications
                for (const auto & arg : opt.get_args()) {
                    if (seen_args.find(arg) == seen_args.end()) {
                        seen_args.insert(arg);
                    } else {
                        fprintf(stderr, "test-arg-parser: found different handlers for the same argument: %s", arg.c_str());
                        exit(1);
                    }
                }
                // check for env var duplications
                for (const auto & env : opt.get_env()) {
                    if (seen_env_vars.find(env) == seen_env_vars.end()) {
                        seen_env_vars.insert(env);
                    } else {
                        fprintf(stderr, "test-arg-parser: found different handlers for the same env var: %s", env.c_str());
                        exit(1);
                    }
                }

                // exclude spec args from this check
                // ref: https://github.com/ggml-org/llama.cpp/pull/22397
                const bool skip = opt.is_spec;

                // ensure shorter argument precedes longer argument
                if (!skip && opt.args.size() > 1) {
                    const std::string first(opt.args.front());
                    const std::string last(opt.args.back());

                    if (first.length() > last.length()) {
                        fprintf(stderr, "test-arg-parser: shorter argument should come before longer one: %s, %s\n",
                                first.c_str(), last.c_str());
                        assert(false);
                    }
                }

                // same check for negated arguments
                if (opt.args_neg.size() > 1) {
                    const std::string first(opt.args_neg.front());
                    const std::string last(opt.args_neg.back());

                    if (first.length() > last.length()) {
                        fprintf(stderr, "test-arg-parser: shorter negated argument should come before longer one: %s, %s\n",
                                first.c_str(), last.c_str());
                        assert(false);
                    }
                }
            }
        } catch (std::exception & e) {
            printf("%s\n", e.what());
            assert(false);
        }
    }

    std::vector<std::string> argv;

    printf("test-arg-parser: test invalid usage\n\n");

    // missing value
    argv = {"binary_name", "-m"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    // wrong value (int)
    argv = {"binary_name", "-ngl", "hello"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    // wrong value (enum)
    argv = {"binary_name", "-sm", "hello"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    {
        common_params penalty_params;
        assert(penalty_params.sampling.penalty_last_n == 64);
        assert(penalty_params.sampling.dry_penalty_last_n == 64);

        argv = {"binary_name", "--repeat-last-n", "-1"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--dry-penalty-last-n", "-1"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--repeat-penalty", "0"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--repeat-penalty", "-1"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--repeat-penalty", "nan"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--repeat-penalty", "inf"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--repeat-penalty", "-inf"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        const char * penalty_options[] = {"--frequency-penalty", "--presence-penalty"};
        const char * nonfinite_values[] = {"nan", "inf", "-inf"};
        for (const char * option : penalty_options) {
            for (const char * value : nonfinite_values) {
                argv = {"binary_name", option, value};
                assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));
            }
        }
    }

    // non-existence arg in specific example (--draft cannot be used outside llama-speculative)
    argv = {"binary_name", "--draft", "123"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_EMBEDDING));

    argv = {"binary_name", "-lm", "hello"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    // --ignore-eos is not supported with a grammar
    {
        common_params grammar_params;
        argv = {"binary_name", "-m", "model_file.gguf", "--grammar", "root ::= \"ok\""};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), grammar_params, LLAMA_EXAMPLE_COMMON));

        common_params grammar_eos_params;
        argv = {"binary_name", "-m", "model_file.gguf", "--grammar", "root ::= \"ok\"", "--ignore-eos"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), grammar_eos_params, LLAMA_EXAMPLE_COMMON));
    }

    printf("test-arg-parser: test valid usage\n\n");
    {
        common_params target;
        assert(common_model_params_to_llama(target).engram_path == nullptr);
        argv = {"binary_name", "-m", "model_file.gguf", "--engram", "explicit.keng"};
        assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), target, LLAMA_EXAMPLE_SERVER));
        assert(target.engram_path == "explicit.keng");
        assert(std::string(common_model_params_to_llama(target).engram_path) == "explicit.keng");
        target.speculative.draft.mparams.path = "draft.gguf";
        auto draft = common_base_params_to_speculative(target);
        assert(draft.engram_path.empty());
        assert(common_model_params_to_llama(draft).engram_path == nullptr);
        assert(target.engram_path == "explicit.keng");
        common_params invalid;
        argv = {"binary_name", "-m", "model_file.gguf", "--engram", ""};
        assert(!common_params_parse(argv.size(), list_str_to_char(argv).data(), invalid, LLAMA_EXAMPLE_SERVER));
    }


    argv = {"binary_name", "-m", "model_file.gguf"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.model.path == "model_file.gguf");

    {
        auto parse_shards = [](std::vector<std::string> args) {
            common_params shard_params;
            args.insert(args.begin(), {"binary_name", "-m", "model_file.gguf"});
            assert(common_params_parse(args.size(), list_str_to_char(args).data(), shard_params, LLAMA_EXAMPLE_COMMON));
            auto paths = shard_params.model.get_paths();
            assert(paths.front() == "model_file.gguf");
            return std::vector<std::string>(paths.begin() + 1, paths.end());
        };
        assert(parse_shards({"--shard", "a.gguf"}) == std::vector<std::string>({"a.gguf"}));
        const std::vector<std::string> two = {"a.gguf", "b.gguf"};
        assert(parse_shards({"--shard", "a.gguf", "--shard", "b.gguf"}) == two);
        assert(parse_shards({"--shard", "a.gguf,b.gguf"}) == two);
        const std::vector<std::string> three = {"a.gguf", "b.gguf", "c.gguf"};
        assert(parse_shards({"--shard", "a.gguf,b.gguf", "--shard", "c.gguf"}) == three);
        assert(parse_shards({"--shard", "a.gguf", "--shard", "b.gguf", "--shard", "c.gguf"}) == three);
        assert(parse_shards({"--ple", "p.gguf"}) == parse_shards({"--shard", "p.gguf"}));
        assert(parse_shards({"--shard", "model_file.gguf,a.gguf,b.gguf,a.gguf"}) == two);
    }

    argv = {"binary_name", "-t", "1234"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.cpuparams.n_threads == 1234);

    argv = {"binary_name", "--verbose"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.verbosity > 1);

    argv = {"binary_name", "-m", "abc.gguf", "--predict", "6789", "--batch-size", "9090"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.model.path == "abc.gguf");
    assert(params.n_predict == 6789);
    assert(params.n_batch == 9090);

    // --draft cannot be used outside llama-speculative
    argv = {"binary_name", "--spec-draft-n-max", "123"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_SPECULATIVE));
    assert(params.speculative.draft.n_max == 123);

    // --spec-draft-tree-nodes parses like the other --spec-draft-* options (#505); only llama-speculative-simple
    // verifies a tree, llama-server, llama-cli and llama-speculative warn and fall back to linear verification
    for (const auto ex : {LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}) {
        common_params tree_params;
        argv = {"binary_name", "-m", "abc.gguf", "--spec-draft-tree-nodes", "4"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), tree_params, ex));
        assert(tree_params.speculative.draft.tree_max_nodes == 4);
        common_params neg_tree_params;
        argv = {"binary_name", "-m", "abc.gguf", "--spec-draft-tree-nodes", "-1"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), neg_tree_params, ex));
    }

    {
        common_params synth_params;
        argv = {"binary_name", "--spec-synth-len", "3.4"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), synth_params, LLAMA_EXAMPLE_SERVER));
        assert(synth_params.speculative.synth_len == 3.4);
    }

    {
        common_params synth_params;
        argv = {"binary_name", "--spec-synth-rates", "0.8,0.6,0.2"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), synth_params, LLAMA_EXAMPLE_SERVER));
        assert(synth_params.speculative.synth_rates == std::vector<double>({0.8, 0.6, 0.2}));
    }

    {
        common_params synth_params;
        argv = {"binary_name", "--spec-synth-len", "3.4x"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), synth_params, LLAMA_EXAMPLE_SERVER));
    }

    argv = {"binary_name", "-lm", "none"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_NONE);

    argv = {"binary_name", "-lm", "mmap"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MMAP);

    argv = {"binary_name", "-lm", "mlock"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MLOCK);

    argv = {"binary_name", "-lm", "mmap+mlock"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK);

    argv = {"binary_name", "-lm", "dio"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_DIRECT_IO);

    // --moe-cache-fit keeps the arguments that are given
    {
        common_params fit_params;
        argv = {"binary_name", "-m", "model_file.gguf", "--moe-cache-fit", "-t", "4", "-ub", "256"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), fit_params, LLAMA_EXAMPLE_COMMON));
        assert(fit_params.moe_cache_fit);
        assert(fit_params.moe_cache_fit_keep.threads && fit_params.moe_cache_fit_keep.n_ubatch);
        assert(!fit_params.moe_cache_fit_keep.threads_batch && !fit_params.moe_cache_fit_keep.load_mode && !fit_params.moe_cache_fit_keep.cpu_share);
        assert(!fit_params.moe_cache_fit_keep.n_batch);

        common_params lm_params;
        argv = {"binary_name", "-m", "model_file.gguf", "-tb", "4", "-lm", "dio", "--moe-cache-cpu-share", "0.5", "-b", "1024"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), lm_params, LLAMA_EXAMPLE_COMMON));
        assert(!lm_params.moe_cache_fit);
        assert(lm_params.moe_cache_fit_keep.threads_batch && lm_params.moe_cache_fit_keep.load_mode && lm_params.moe_cache_fit_keep.cpu_share);
        assert(lm_params.moe_cache_fit_keep.n_batch);
        assert(!lm_params.moe_cache_fit_keep.threads && !lm_params.moe_cache_fit_keep.n_ubatch);
    }

    {
        common_params moe_cache_params;
        argv = {"binary_name", "-m", "model.gguf", "--moe-cache-mib", "64", "--moe-cache-host-mib", "123"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), moe_cache_params, LLAMA_EXAMPLE_COMMON));
        assert(moe_cache_params.moe_cache_host_size == 123*1024*1024);
        assert(moe_cache_params.moe_cache_fit_keep.host_size);

        moe_cache_params = {};
        argv = {"binary_name", "-m", "model.gguf", "--moe-cache-host-mib", "123"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), moe_cache_params, LLAMA_EXAMPLE_COMMON));

        moe_cache_params = {};
        argv = {"binary_name", "-m", "model.gguf", "--moe-cache-host-mib", "123", "--moe-cache-fit"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), moe_cache_params, LLAMA_EXAMPLE_COMMON));
        assert(moe_cache_params.moe_cache_fit && moe_cache_params.moe_cache_fit_keep.host_size);

        moe_cache_params = {};
        argv = {"binary_name", "-m", "model.gguf", "--moe-cache-host-mib", "-1"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), moe_cache_params, LLAMA_EXAMPLE_COMMON));

#if SIZE_MAX == UINT32_MAX
        argv = {"binary_name", "-m", "model.gguf", "--moe-cache-mib", "4096"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), moe_cache_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "-m", "model.gguf", "--moe-cache-mib", "64", "--moe-cache-host-mib", "4096"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), moe_cache_params, LLAMA_EXAMPLE_COMMON));
#endif
    }

    test_uma_moe_cache_fit();

    // multi-value args (CSV)
    argv = {"binary_name", "--lora", "file1.gguf,\"file2,2.gguf\",\"file3\"\"3\"\".gguf\",file4\".gguf"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.lora_adapters.size() == 4);
    assert(params.lora_adapters[0].path == "file1.gguf");
    assert(params.lora_adapters[1].path == "file2,2.gguf");
    assert(params.lora_adapters[2].path == "file3\"3\".gguf");
    assert(params.lora_adapters[3].path == "file4\".gguf");

    {
        std::string ts_exact;
        for (size_t i = 0; i < llama_max_devices(); ++i) {
            ts_exact += (i > 0 ? "," : "") + std::to_string(i + 1);
        }
        common_params p_ts;
        argv = {"binary_name", "-m", "model.gguf", "-ts", ts_exact};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), p_ts, LLAMA_EXAMPLE_COMMON));
        for (size_t i = 0; i < llama_max_devices(); ++i) {
            assert(p_ts.tensor_split[i] == static_cast<float>(i + 1));
        }

        common_params p_fitt;
        argv = {"binary_name", "-m", "model.gguf", "-fitt", ts_exact};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), p_fitt, LLAMA_EXAMPLE_COMMON));
        for (size_t i = 0; i < llama_max_devices(); ++i) {
            assert(p_fitt.fit_params_target[i] == static_cast<size_t>(i + 1) * 1024 * 1024);
        }

        std::string ts_too_many = ts_exact + ",99";
        argv = {"binary_name", "-m", "model.gguf", "-ts", ts_too_many};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), p_ts, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "-m", "model.gguf", "-fitt", ts_too_many};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), p_fitt, LLAMA_EXAMPLE_COMMON));
    }

// skip this part on windows, because setenv is not supported
#ifdef _WIN32
    printf("test-arg-parser: skip on windows build\n");
#else
    printf("test-arg-parser: test environment variables (valid + invalid usages)\n\n");

    setenv("LLAMA_ARG_THREADS", "blah", true);
    argv = {"binary_name"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    setenv("LLAMA_ARG_MODEL", "blah.gguf", true);
    setenv("LLAMA_ARG_THREADS", "1010", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.model.path == "blah.gguf");
    assert(params.cpuparams.n_threads == 1010);

    setenv("LLAMA_ARG_LOAD_MODE", "blah", true);
    argv = {"binary_name"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    setenv("LLAMA_ARG_LOAD_MODE", "mmap", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MMAP);

    setenv("LLAMA_ARG_LOAD_MODE", "mlock", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MLOCK);

    setenv("LLAMA_ARG_LOAD_MODE", "mmap+mlock", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK);

    setenv("LLAMA_ARG_LOAD_MODE", "dio", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_DIRECT_IO);

    printf("test-arg-parser: test negated environment variables\n\n");

    setenv("LLAMA_ARG_LOAD_MODE", "none", true);
    setenv("LLAMA_ARG_NO_PERF", "1", true); // legacy format
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_NONE);
    assert(params.no_perf == true);

    printf("test-arg-parser: test environment variables being overwritten\n\n");

    setenv("LLAMA_ARG_MODEL", "blah.gguf", true);
    setenv("LLAMA_ARG_THREADS", "1010", true);
    argv = {"binary_name", "-m", "overwritten.gguf"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.model.path == "overwritten.gguf");
    assert(params.cpuparams.n_threads == 1010);
#endif // _WIN32

    printf("test-arg-parser: test download functions\n\n");
    const char * GOOD_URL = "http://ggml.ai/";
    const char * BAD_URL  = "http://ggml.ai/404";

    {
        printf("test-arg-parser: test good URL\n\n");
        auto res = common_remote_get_content(GOOD_URL, {});
        assert(res.first == 200);
        assert(res.second.size() > 0);
        std::string str(res.second.data(), res.second.size());
        assert(str.find("llama.cpp") != std::string::npos);
    }

    {
        printf("test-arg-parser: test bad URL\n\n");
        auto res = common_remote_get_content(BAD_URL, {});
        assert(res.first == 404);
    }

    {
        printf("test-arg-parser: test max size error\n");
        common_remote_params params;
        params.max_size = 1;
        try {
            common_remote_get_content(GOOD_URL, params);
            assert(false && "it should throw an error");
        } catch (std::exception & e) {
            printf("  expected error: %s\n\n", e.what());
        }
    }

    printf("test-arg-parser: all tests OK\n\n");
}

int main(void) {
    try {
        test();
    } catch (std::exception & e) {
        fprintf(stderr, "test-arg-parser: exception: %s\n", e.what());
        return 1;
    }
    return 0;
}
