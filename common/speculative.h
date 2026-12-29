#pragma once

#include "llama.h"
#include "common.h"

#include "speculative-tree.h"
#include "self-spec-draft.h"
#include "vocab-shortlist.h"
#include "dense-early-exit.h"

#include <atomic>
#include <limits>

struct common_speculative;

// comma separated list the provided types
std::string common_speculative_type_name_str(const std::vector<enum common_speculative_type> & types);

// comma separated list of all types
const char * common_speculative_all_types_str();

// parse user provided types
std::vector<enum common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names);

// infer the spec types from the GGUF metadata of a draft model; empty if unknown
std::vector<enum common_speculative_type> common_speculative_types_from_gguf(const std::string & path);

// convert string to type
enum common_speculative_type common_speculative_type_from_name(const std::string & name);

// convert type to string
std::string common_speculative_type_to_str(enum common_speculative_type type);

// return the max number of draft tokens based on the speculative parameters
int32_t common_speculative_n_max(const common_params_speculative * spec);

// return the max number of draft tokens from the initialized implementations
int32_t common_speculative_n_max(const common_speculative * spec);

// validate and resolve the unconditional synthetic acceptance rates
std::vector<double> common_speculative_synth_rates_resolve(const common_params_speculative * spec, int32_t n_max);

// return the conditional synthetic acceptance probabilities
const std::vector<double> & common_speculative_get_synth_probs(const common_speculative * spec);

common_params common_base_params_to_speculative(const common_params & params);

struct common_speculative_output_limits {
    int32_t total;
    int32_t per_seq;
};

// return the output limits needed for speculative decoding
common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft);

// return true if the target and draft models have compatible vocabs
bool common_speculative_are_compatible(const llama_model * model_tgt, const llama_model * model_dft);

common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq);

// Deterministic variant accepting a custom getenv callback for unit tests.
common_speculative * common_speculative_init_with_getenv(
        common_params_speculative & params,
        uint32_t n_seq,
        const char * (*getenv_fn)(const char *));

void common_speculative_free(common_speculative * spec);

struct common_speculative_tree_node {
    llama_token token  = LLAMA_TOKEN_NULL;
    int32_t     parent = -1; // -1 = anchor root, else index in [0, N-1]
    int32_t     depth  = 0;
    float       q_prob = 1.0f;
};

// Independent state after a legal DFlash2 edge, null for a pruned branch.
llama_sampler_ptr common_speculative_grammar_branch(const llama_sampler * parent, llama_token token);

// Number of legal tokens before the first rejected draft. Never advances the target.
size_t common_speculative_grammar_prefix(const llama_sampler * grammar, const llama_tokens & draft);

struct common_speculative_draft_params {
    // this flag is used to chain the drafts through all the available implementations
    // after the first successful draft from an implementation, we set it
    //   to false to prevent further drafts for that sequence
    // at the end of the draft() call, all drafting flags will be reset to false
    bool drafting = false;

    // overrides individual configurations (-1 disabled)
    // can be used to constraint the max draft based on the remaining context size
    int32_t n_max = -1;

    llama_pos   pos0;
    llama_token id_last;

    // TODO: remove in the future by keeping track of the prompt from the _begin() call and the consecutive accept calls
    const llama_tokens * prompt;

    // the generated draft from the last _draft() call
    llama_tokens * result;

    // candidate distribution per drafted token; set it to make draft-simple, draft-mtp and draft-dflash2 sample
    std::vector<std::vector<llama_token_data>> * result_q = nullptr;

    // the target's temp and seed, read only when the drafter samples probabilistically
    float    temp = 1.0f;
    uint32_t seed = LLAMA_DEFAULT_SEED;

    // optional non-owning active grammar sampler (LLGuidance or GBNF) cloned per draft round
    // to mask grammar-illegal candidates inside DFlash-2's top-K lattice (100% lossless)
    const struct llama_sampler * grmr = nullptr;

    // optional prefix-shared draft tree output (e.g. DFlash2 lattice tree verification)
    std::vector<common_speculative_tree_node> * result_tree    = nullptr;
    int32_t                                     tree_max_nodes = 0;
};

common_speculative_draft_params & common_speculative_get_draft_params(common_speculative * spec, llama_seq_id seq_id);

// optionally call once at the beginning of a new generation
void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt);

// process the batch and update the internal state of the speculative context
bool common_speculative_process(common_speculative * spec, const common_batch & batch);

// process non-contiguous accepted rows from the target's last decode batch
bool common_speculative_process_rows(
        common_speculative * spec,
        llama_seq_id seq_id,
        const std::vector<int32_t> & rows,
        const std::vector<llama_pos> & positions);

// returns the sliding-window bound in tokens if every speculative impl only depends
// on the last `bound` prompt positions (0 otherwise, meaning all prompt batches must run)
int32_t common_speculative_swa_bound(const common_speculative * spec);

// generate drafts for the sequences specified with `common_speculative_get_draft_params`
void common_speculative_draft(common_speculative * spec);

// informs the speculative context that n_accepted tokens were accepted by the target model
void common_speculative_accept(common_speculative * spec, llama_seq_id, uint16_t n_accepted);

// (optional) get/set internal state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data);
void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data);

// print statistics about the speculative decoding
void common_speculative_print_stats(const common_speculative * spec);

struct common_speculative_deleter {
    void operator()(common_speculative * s) { common_speculative_free(s); }
};

typedef std::unique_ptr<common_speculative, common_speculative_deleter> common_speculative_ptr;

struct common_speculative_init_result {
    common_speculative_init_result(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt);
    ~common_speculative_init_result();

    llama_model   * model();
    llama_context * context();

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using common_speculative_init_result_ptr = std::unique_ptr<common_speculative_init_result>;

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt);

// -----------------------------------------------------------------------------
// Tier 2-3 opt-in helper API (SP-03, SP-02, KV-11, MO-11)
//
// All flags default to false when unset; existing common_speculative_* paths
// are unchanged when disabled. When enabled, common_speculative_draft()
// automatically builds/validates candidate verification trees (spec_tree),
// plans/validates self-speculative drafts (self_spec), checks model-drafter
// candidates against the vocab shortlist planner (vocab_shortlist), and
// evaluates dense early-exit confidence when candidate distributions are
// present (dense_early_exit). Set env vars must be exact "0" or "1"; any other
// value fails closed with an error message.
// -----------------------------------------------------------------------------

struct common_speculative_tier23_config {
    bool     spec_tree        = false; // SANDRUNE_SPEC_TREE ("0" or "1")
    bool     self_spec        = false; // SANDRUNE_SELF_SPEC ("0" or "1")
    bool     loop_draft       = false; // SANDRUNE_LOOP_DRAFT ("0" or "1")
    uint32_t loop_draft_k     = 1;     // SANDRUNE_LOOP_DRAFT_K (positive integer, default 1)
    bool     vocab_shortlist  = false; // SANDRUNE_VOCAB_SHORTLIST ("0" or "1")
    bool     dense_early_exit = false; // SANDRUNE_DENSE_EARLY_EXIT ("0" or "1")

    bool any_enabled() const {
        return spec_tree || self_spec || loop_draft || vocab_shortlist || dense_early_exit;
    }
};

struct common_speculative_tier23_stats {
    uint64_t tree_verify_calls      = 0;
    uint64_t tree_accepted_tokens   = 0;
    uint64_t tree_kv_compactions    = 0;
    uint64_t tree_kv_rows_kept      = 0;
    uint64_t tree_kv_rows_discarded = 0;
    uint64_t tree_draft_builds      = 0;
    uint64_t tree_draft_nodes       = 0;

    uint64_t self_spec_draft_plans  = 0;
    uint64_t self_spec_commits      = 0;
    uint64_t self_spec_skew_rejects = 0;

    uint64_t vocab_shortlist_calls  = 0;
    uint64_t vocab_shortlist_hits   = 0;
    uint64_t vocab_full_fallbacks   = 0;

    uint64_t early_exit_calls       = 0;
    uint64_t early_exit_taken       = 0;
    uint64_t early_exit_forced_full = 0;
    uint64_t dense_exit_decisions   = 0;
    uint64_t dense_exit_accepted    = 0;
};

// Saturating addition helpers for Tier 2-3 telemetry counters.
// Never wraps past UINT64_MAX.
inline uint64_t common_speculative_sat_add_u64(
        std::atomic<uint64_t> & counter,
        uint64_t                delta) {
    uint64_t cur = counter.load(std::memory_order_relaxed);
    for (;;) {
        const uint64_t next = (delta > std::numeric_limits<uint64_t>::max() - cur)
            ? std::numeric_limits<uint64_t>::max()
            : (cur + delta);
        if (counter.compare_exchange_weak(
                cur, next, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            return next;
        }
    }
}

inline uint64_t common_speculative_sat_add_u64(
        uint64_t & counter,
        uint64_t   delta) {
    counter = (delta > std::numeric_limits<uint64_t>::max() - counter)
        ? std::numeric_limits<uint64_t>::max()
        : (counter + delta);
    return counter;
}

// Parse SANDRUNE_SPEC_TREE, SANDRUNE_SELF_SPEC, SANDRUNE_VOCAB_SHORTLIST, and
// SANDRUNE_DENSE_EARLY_EXIT fail-closed (unset -> false, "0"/"1" -> bool,
// anything else resets out to defaults, writes err, and returns false).
bool common_speculative_load_tier23_config(
        common_speculative_tier23_config & out,
        std::string & err);

// Deterministic variant accepting a custom getenv callback for unit tests.
bool common_speculative_load_tier23_config_with_getenv(
        common_speculative_tier23_config & out,
        std::string & err,
        const char * (*getenv_fn)(const char *));

bool common_speculative_get_tier23_config(
        const common_speculative * spec,
        common_speculative_tier23_config & out);

bool common_speculative_get_tier23_stats(
        const common_speculative * spec,
        common_speculative_tier23_stats & out);

self_spec_status common_speculative_init_self_spec(
        common_speculative * spec,
        const self_spec_config & cfg);

vocab_shortlist_status common_speculative_init_vocab_shortlist(
        common_speculative * spec,
        int32_t full_vocab_size);

dense_early_exit_status common_speculative_init_dense_early_exit(
        common_speculative * spec,
        const dense_early_exit_config & cfg);

// SP-03: Tree speculative verification + causal mask + KV-row compaction.
// Full un-deduplicated per-branch proposal entry required to enable SpecInfer
// Alg. 1 sequential residual sampling.
struct common_speculative_branch_proposal {
    int32_t            token = -1;
    std::vector<float> draft_dist;
};

struct common_speculative_tree_verify_request {
    const spec_draft_tree *                                          tree                 = nullptr;
    int64_t                                                          base_pos             = 0;
    const std::vector<int32_t> *                                     target_argmax_tokens = nullptr;
    const std::vector<std::vector<float>> *                          target_probs         = nullptr;
    const std::vector<std::vector<float>> *                          draft_probs          = nullptr;
    // Optional per-node full independent proposal sequence (preserving any
    // duplicate draws). SpecInfer Alg. 1 residual sampling runs ONLY when this
    // pointer is non-null. Otherwise (scalar-prob mode or deduplicated sibling
    // trees) verification samples directly from target_probs and follows
    // matching tree children for an exact target marginal with zero shift.
    const std::vector<std::vector<common_speculative_branch_proposal>> * branch_proposals = nullptr;
    uint64_t                                                         seed                 = 0;
    const std::vector<int32_t> *                                     kv_rows_in           = nullptr;
};

struct common_speculative_tree_verify_outcome {
    spec_tree_status         status = spec_tree_status::ERR_EMPTY_TREE;
    spec_tree_attention_mask mask;
    spec_tree_verify_result  verify;
    std::vector<int32_t>     kv_rows_compacted;
    bool                     kv_compacted = false;

    bool ok() const { return status == spec_tree_status::OK; }
};

common_speculative_tree_verify_outcome common_speculative_verify_tree(
        common_speculative *                           spec,
        const common_speculative_tree_verify_request & req,
        common_speculative_tier23_stats *              stats_out = nullptr);

// Retrieve the last candidate verification tree and causal mask built during
// common_speculative_draft() when SANDRUNE_SPEC_TREE=1.
bool common_speculative_get_draft_tree(
        const common_speculative * spec,
        llama_seq_id               seq_id,
        spec_draft_tree &          tree_out,
        spec_tree_attention_mask & mask_out);

// Evaluate draft model candidate logits against the initialized vocab shortlist
// planner without mutating draft tokens or rejection-sampling distributions.
// Returns true on proven lossless shortlist hit; false on safe full-vocab fallback.
bool common_speculative_draft_check_vocab_shortlist(
        common_speculative *                  spec,
        const std::vector<int32_t> &          context_tokens,
        int32_t                               drafted_token,
        const std::vector<llama_token_data> * candidates,
        common_speculative_tier23_stats *     stats_out = nullptr);

// Retrieve the last validated self-speculative draft plan built during
// common_speculative_draft() when SANDRUNE_SELF_SPEC=1.
bool common_speculative_get_self_spec_plan(
        const common_speculative * spec,
        llama_seq_id               seq_id,
        self_spec_draft_plan &     plan_out);

// SP-02: Self-speculative draft planning and verified commit with KV watermark checks.
self_spec_draft_plan common_speculative_plan_self_spec(
        common_speculative *              spec,
        int32_t                           n_draft,
        self_spec_controller *            ctl_override = nullptr,
        common_speculative_tier23_stats * stats_out    = nullptr);

self_spec_status common_speculative_commit_self_spec(
        common_speculative *              spec,
        const std::vector<int32_t> &      draft_tokens,
        const std::vector<int32_t> &      target_tokens,
        self_spec_verify_plan &           verify_plan_out,
        self_spec_controller *            ctl_override = nullptr,
        common_speculative_tier23_stats * stats_out    = nullptr);

// Abort any pending draft on the owned (or overridden) self-spec controller
// and restore all layer KV watermarks to committed_pos.
self_spec_status common_speculative_abort_self_spec(
        common_speculative *   spec,
        self_spec_controller * ctl_override = nullptr);

// KV-11: Vocab shortlist projection with lossless full-vocab fallback guard.
struct common_speculative_vocab_shortlist_request {
    const std::vector<int32_t> * context_tokens         = nullptr;
    const float *                hidden_state           = nullptr;
    int32_t                      hidden_dim             = 0;
    int32_t                      top_k_clusters         = 0;
    const float *                lm_head                = nullptr;
    const std::vector<float> *   shortlist_logits       = nullptr;
    bool                         has_explicit_tail_ub   = false;
    double                       explicit_tail_ub       = 0.0;
    double                       min_margin             = 0.0;
    bool                         f32_dot_rounding_guard = true;
};

struct common_speculative_vocab_shortlist_result {
    vocab_shortlist_status     status          = vocab_shortlist_status::invalid_vocab_size;
    vocab_shortlist_plan       plan;
    vocab_shortlist_tail_bound tail_bound;
    std::vector<float>         logits;
    bool                       used_full_vocab = false;
    bool                       is_lossless     = false;
    bool                       needs_full_eval = false;

    bool ok() const { return status == vocab_shortlist_status::ok && !needs_full_eval; }
};

common_speculative_vocab_shortlist_result common_speculative_apply_vocab_shortlist(
        common_speculative *                               spec,
        const common_speculative_vocab_shortlist_request & req,
        const vocab_shortlist_planner *                    planner_override = nullptr,
        common_speculative_tier23_stats *                  stats_out        = nullptr);

// MO-11: Dense early-exit token evaluation enforcing mandatory full pass on
// prefill, recurrent/SSM layers, and max_kv_lag bounds.
struct common_speculative_dense_early_exit_request {
    int64_t                                           pos                   = 0;
    bool                                              is_prefill            = false;
    const std::vector<dense_early_exit_observation> * observations          = nullptr;
    int32_t                                           final_token_id        = -1;
    // Required true on prefill / forced-full-pass evaluations unless
    // observations explicitly includes layer n_layers - 1. Prevents advancing
    // layer L-1's exact KV watermark on incomplete early-layer observations.
    bool                                              final_layer_completed = false;
};

struct common_speculative_dense_early_exit_result {
    dense_early_exit_status         status          = dense_early_exit_status::NOT_INITIALIZED;
    dense_early_exit_token_decision token_decision;
    dense_early_exit_layer_decision last_layer_decision;
    dense_early_exit_kv_plan        kv_plan;
    int32_t                         executed_layers = 0;
    bool                            exited_early    = false;

    bool ok() const { return status == dense_early_exit_status::OK; }
};

common_speculative_dense_early_exit_result common_speculative_eval_dense_early_exit(
        common_speculative *                                spec,
        const common_speculative_dense_early_exit_request & req,
        dense_early_exit_controller *                       ctl_override = nullptr,
        common_speculative_tier23_stats *                   stats_out    = nullptr);
