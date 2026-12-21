/*
 * Standalone C++17 ASan/UBSan test for SandRunes server-context multiplier FSM
 * and pairwise compatibility matrix (Closes #290).
 */

#include "../tools/server/server-sandrune-fsm.h"

#include <cstdlib>
#include <iostream>

using namespace sandrune_server_fsm;

static void check(bool ok, const char * label) {
    if (!ok) {
        std::cerr << "FAIL: " << label << '\n';
        std::exit(1);
    }
}

static model_capabilities valid_dense_caps() {
    model_capabilities c{};
    c.is_recurrent_or_hybrid = false;
    c.has_iswa               = false;
    c.has_kv_memory          = true;
    c.n_layer                = 32;
    c.n_head_kv              = 8;
    c.n_embd_head_k          = 128;
    c.n_embd_head_v          = 128;
    c.n_ctx                  = 4096;
    return c;
}

int main() {
    /* 1. Happy path: UNCONFIGURED -> VALIDATED -> ACTIVE with strict subset activation. */
    {
        multiplier_fsm fsm;
        check(fsm.phase() == fsm_phase::UNCONFIGURED, "initial phase UNCONFIGURED");
        multiplier_options opts{};
        opts.radix_prefix = true;
        opts.block_sparse = true;
        opts.block_sparse_prune = true;
        check(fsm.validate(opts, valid_dense_caps()), "valid dense combo validates");
        check(fsm.phase() == fsm_phase::VALIDATED, "phase becomes VALIDATED");
        const uint32_t act = mult_bit(multiplier_id::RADIX_PREFIX) | mult_bit(multiplier_id::BLOCK_SPARSE);
        check(fsm.activate(act), "activate subset succeeds");
        check(fsm.phase() == fsm_phase::ACTIVE, "phase becomes ACTIVE");
        check(fsm.is_active(multiplier_id::RADIX_PREFIX), "radix_prefix active");
        check(!fsm.is_active(multiplier_id::KV_EVICT), "kv_evict inactive");
    }

    /* 2. Rule P1: block_sparse_prune without block_sparse -> REJECTED_FAIL_CLOSED. */
    {
        multiplier_fsm fsm;
        multiplier_options opts{};
        opts.block_sparse_prune = true;
        check(!fsm.validate(opts, valid_dense_caps()), "P1 rejects prune without sparse");
        check(fsm.phase() == fsm_phase::REJECTED_FAIL_CLOSED, "P1 enters REJECTED_FAIL_CLOSED");
        check(fsm.active_mask() == 0u, "P1 active_mask == 0");
        check(!fsm.activate(0u), "activate from REJECTED_FAIL_CLOSED is always rejected");
    }

    /* 3. Rule P2: kv_evict + block_sparse_prune mutually exclusive. */
    {
        multiplier_fsm fsm;
        multiplier_options opts{};
        opts.kv_evict = true;
        opts.block_sparse = true;
        opts.block_sparse_prune = true;
        check(!fsm.validate(opts, valid_dense_caps()), "P2 rejects kv_evict + block_sparse_prune");
        check(fsm.phase() == fsm_phase::REJECTED_FAIL_CLOSED, "P2 fail-closed");
    }

    /* 4. Rule P3: mla_latent + kv_head_alloc mutually exclusive. */
    {
        multiplier_fsm fsm;
        multiplier_options opts{};
        opts.mla_latent = true;
        opts.kv_head_alloc = true;
        check(!fsm.validate(opts, valid_dense_caps()), "P3 rejects mla_latent + kv_head_alloc");
        check(fsm.phase() == fsm_phase::REJECTED_FAIL_CLOSED, "P3 fail-closed");
    }

    /* 5. Rule M1: KV eviction/pruning rejected on recurrent/hybrid and ISWA models. */
    {
        auto rec_caps = valid_dense_caps();
        rec_caps.is_recurrent_or_hybrid = true;
        multiplier_fsm fsm;
        multiplier_options opts{};
        opts.kv_evict = true;
        check(!fsm.validate(opts, rec_caps), "M1 rejects kv_evict on recurrent/hybrid");

        auto iswa_caps = valid_dense_caps();
        iswa_caps.has_iswa = true;
        fsm.reset();
        opts = {};
        opts.block_sparse = true;
        opts.block_sparse_prune = true;
        check(!fsm.validate(opts, iswa_caps), "M1 rejects block_sparse_prune on ISWA");
    }

    /* 6. Unvalidated activation attempt fails closed immediately. */
    {
        multiplier_fsm fsm;
        multiplier_options opts{};
        opts.radix_prefix = true;
        check(fsm.validate(opts, valid_dense_caps()), "validate radix_prefix only");
        check(!fsm.activate(mult_bit(multiplier_id::KV_EVICT)), "activating unvalidated bit fails closed");
        check(fsm.phase() == fsm_phase::REJECTED_FAIL_CLOSED, "unvalidated activate -> REJECTED_FAIL_CLOSED");
        check(fsm.active_mask() == 0u, "active_mask cleared");
    }

    /* 7. Re-validating without reset() fails closed (guards against partial re-init leaks). */
    {
        multiplier_fsm fsm;
        multiplier_options opts{};
        opts.spec_sched = true;
        check(fsm.validate(opts, valid_dense_caps()), "first validate ok");
        check(!fsm.validate(opts, valid_dense_caps()), "double validate without reset fails closed");
        check(fsm.phase() == fsm_phase::REJECTED_FAIL_CLOSED, "double validate -> REJECTED_FAIL_CLOSED");
        fsm.reset();
        check(fsm.phase() == fsm_phase::UNCONFIGURED, "reset returns to UNCONFIGURED");
        check(fsm.validate(opts, valid_dense_caps()), "validate after reset succeeds");
    }

    std::cout << "7/7 server multiplier FSM cases passed\n";
    return 0;
}
