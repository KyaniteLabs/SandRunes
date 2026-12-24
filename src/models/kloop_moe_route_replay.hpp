#pragma once

#include <cctype>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace kyanite {
namespace kloop_route_replay {

// Parse SANDRUNE_LOOP_MOE_ROUTE_REPLAY strictly:
// - unset / blank / "0" -> false
// - "1" -> true
// - anything else -> fail closed via std::runtime_error
inline bool parse_env() {
    const char * raw = std::getenv("SANDRUNE_LOOP_MOE_ROUTE_REPLAY");
    if (raw == nullptr) {
        return false;
    }
    std::string s(raw);
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) {
        ++a;
    }
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) {
        --b;
    }
    if (a == b) {
        return false;
    }
    const std::string tok = s.substr(a, b - a);
    if (tok == "0") {
        return false;
    }
    if (tok == "1") {
        return true;
    }
    throw std::runtime_error(
        "SANDRUNE_LOOP_MOE_ROUTE_REPLAY: invalid value \"" + tok + "\" (expected 0 or 1)");
}

// Reject incompatible cross-pass MoE policies deterministically at graph build time.
inline void reject_if_conflicting(bool replay_enabled, float repulsion_beta, bool use_router_deltas_explicit) {
    if (!replay_enabled) {
        return;
    }
    if (repulsion_beta > 0.0f) {
        throw std::runtime_error(
            "SANDRUNE_LOOP_MOE_ROUTE_REPLAY=1 conflicts with MINICPM5_LOOP_REPULSION_BETA > 0");
    }
    if (use_router_deltas_explicit) {
        throw std::runtime_error(
            "SANDRUNE_LOOP_MOE_ROUTE_REPLAY=1 conflicts with explicit per-pass router deltas");
    }
}

} // namespace kloop_route_replay
} // namespace kyanite
