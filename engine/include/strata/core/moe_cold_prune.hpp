// include/strata/core/moe_cold_prune.hpp - opt-in MoE cold-expert pruning configuration.
#pragma once

#include <cstdio>
#include <cstdlib>

namespace strata::core {

struct MoeColdPruneConfig {
    float mass_thresh = 0.0f;
    int max_cold_per_tok = 0;

    bool active() const noexcept {
        return mass_thresh > 0.0f || max_cold_per_tok > 0;
    }
};

inline const MoeColdPruneConfig& moe_cold_prune_config() {
    static const MoeColdPruneConfig cfg = [] {
        MoeColdPruneConfig c;
        const char* ms = std::getenv("STRATA_MOE_MASS_THRESH");
        if (ms == nullptr || ms[0] == '\0') ms = std::getenv("STRATA_Q4_MOE_MASS_THRESH");
        if (ms != nullptr && ms[0] != '\0') {
            const float f = std::strtof(ms, nullptr);
            c.mass_thresh = (f > 0.0f) ? (f > 1.0f ? 1.0f : f) : 0.0f;
        }
        const char* cs = std::getenv("STRATA_MOE_MAX_COLD_PER_TOK");
        if (cs == nullptr || cs[0] == '\0') cs = std::getenv("STRATA_Q4_MOE_MAX_COLD_PER_TOK");
        if (cs != nullptr && cs[0] != '\0') {
            const int iv = std::atoi(cs);
            c.max_cold_per_tok = iv > 0 ? iv : 0;
        }
        if (c.active()) {
            std::fprintf(stderr, "[strata] moe cold pruning active: mass_thresh=%.3f max_cold_per_tok=%d\n",
                         c.mass_thresh, c.max_cold_per_tok);
        }
        return c;
    }();
    return cfg;
}

}  // namespace strata::core
