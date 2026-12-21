#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <unordered_map>
#include <vector>

namespace qloth::v2 {

inline constexpr std::size_t kMaxSpecNodes = 16;
inline constexpr std::size_t kGemmaVocabSize = 262144;
inline constexpr std::size_t kSwaWindow = 1024;

struct SamProposal {
    std::size_t matched_length = 0;
    std::size_t earlier_end = 0;
    std::vector<std::int32_t> tokens;
};

// Online suffix automaton. A state's first_end is an end position for one
// occurrence of every string represented by that state.
class SuffixAutomatonLookup {
public:
    SuffixAutomatonLookup() { reset(); }

    void reset() {
        sequence_.clear();
        states_.clear();
        branches_.clear();
        states_.push_back(State{});
        last_ = 0;
    }

    void extend(std::int32_t token) {
        const std::size_t pos = sequence_.size();
        sequence_.push_back(token);
        const int cur = static_cast<int>(states_.size());
        states_.push_back(State{states_[last_].length + 1, 0, static_cast<std::int64_t>(pos)});
        int p = last_;
        int q = -1;
        while (p >= 0) {
            auto & state = states_[p];
            if (auto * dest = transition(state, token)) {
                q = *dest;
                break;
            }
            if (state.dest < 0) {
                state.token = token;
                state.dest = cur;
            } else {
                if (state.branch < 0) {
                    state.branch = static_cast<int>(branches_.size());
                    branches_.emplace_back();
                }
                branches_[state.branch].emplace(token, cur);
            }
            p = state.link;
        }
        if (p >= 0) {
            if (states_[static_cast<std::size_t>(p)].length + 1 == states_[static_cast<std::size_t>(q)].length) {
                states_[static_cast<std::size_t>(cur)].link = q;
            } else {
                const int clone = static_cast<int>(states_.size());
                auto copy = states_[q];
                if (copy.branch >= 0) {
                    branches_.push_back(branches_[copy.branch]);
                    copy.branch = static_cast<int>(branches_.size()-1);
                }
                copy.length = states_[p].length + 1;
                states_.push_back(copy);
                while (p >= 0) {
                    auto * dest = transition(states_[p], token);
                    if (!dest || *dest != q) break;
                    *dest = clone;
                    p = states_[p].link;
                }
                states_[static_cast<std::size_t>(q)].link = clone;
                states_[static_cast<std::size_t>(cur)].link = clone;
            }
        }
        last_ = cur;
    }

    void append(const std::vector<std::int32_t> & tokens) { for (auto token : tokens) extend(token); }
    const std::vector<std::int32_t> & sequence() const noexcept { return sequence_; }

    SamProposal propose(std::size_t max_depth, std::size_t min_match = 1) const {
        SamProposal result;
        if (sequence_.size() < 2 || min_match == 0 || max_depth == 0) return result;
        const auto current_end = static_cast<std::int64_t>(sequence_.size() - 1);
        int state = last_;
        while (state > 0 && states_[static_cast<std::size_t>(state)].first_end >= current_end)
            state = states_[static_cast<std::size_t>(state)].link;
        if (state <= 0 || states_[static_cast<std::size_t>(state)].first_end < 0) return result;
        const auto & s = states_[static_cast<std::size_t>(state)];
        if (static_cast<std::size_t>(s.length) < min_match) return result;
        const std::size_t match = static_cast<std::size_t>(s.length);
        const std::size_t end = static_cast<std::size_t>(s.first_end);
        result.matched_length = match;
        result.earlier_end = end;
        const std::size_t continuation = end + 1;
        const std::size_t count = std::min(max_depth, sequence_.size() - continuation);
        result.tokens.insert(result.tokens.end(), sequence_.begin() + static_cast<std::ptrdiff_t>(continuation),
                             sequence_.begin() + static_cast<std::ptrdiff_t>(continuation + count));
        return result;
    }

private:
    struct State {
        int length = 0;
        int link = -1;
        std::int64_t first_end = -1;
        // Most states have just one outgoing edge. Only branches need a table.
        std::int32_t token = 0;
        int dest = -1;
        int branch = -1;
    };
    std::vector<std::int32_t> sequence_;
    std::vector<State> states_;
    std::vector<std::unordered_map<std::int32_t,int>> branches_;

    int * transition(State & state, std::int32_t token) {
        if (state.dest >= 0 && token == state.token) return &state.dest;
        if (state.branch < 0) return nullptr;
        auto & table = branches_[state.branch];
        const auto it = table.find(token);
        return it == table.end() ? nullptr : &it->second;
    }
    int last_ = 0;
};

struct SpecTree {
    std::vector<std::int32_t> tokens;
    std::vector<std::int16_t> parent;
    std::vector<std::uint8_t> depth;
    std::vector<std::uint16_t> anc_mask;
    std::vector<std::uint64_t> positions;

    static SpecTree from_parents(const std::vector<std::int32_t> & node_tokens,
                                 const std::vector<std::int16_t> & node_parents,
                                 std::uint64_t n_past) {
        if (node_tokens.empty() || node_tokens.size() > kMaxSpecNodes || node_tokens.size() != node_parents.size())
            throw std::invalid_argument("spec tree must contain 1..16 nodes and matching parents");
        if (node_parents[0] != -1) throw std::invalid_argument("spec tree root parent must be -1");
        SpecTree tree;
        tree.tokens = node_tokens;
        tree.parent = node_parents;
        tree.depth.resize(node_tokens.size());
        tree.anc_mask.resize(node_tokens.size());
        tree.positions.resize(node_tokens.size());
        for (std::size_t i = 0; i < node_tokens.size(); ++i) {
            const auto p = node_parents[i];
            if (i > 0 && (p < 0 || static_cast<std::size_t>(p) >= i))
                throw std::invalid_argument("tree parents must precede children");
            if (i == 0) {
                tree.depth[i] = 0;
                tree.anc_mask[i] = 1;
            } else {
                tree.depth[i] = static_cast<std::uint8_t>(tree.depth[static_cast<std::size_t>(p)] + 1);
                tree.anc_mask[i] = static_cast<std::uint16_t>(tree.anc_mask[static_cast<std::size_t>(p)] | (1U << i));
            }
            tree.positions[i] = n_past + tree.depth[i];
        }
        return tree;
    }

    static SpecTree linear(const std::vector<std::int32_t> & chain, std::uint64_t n_past) {
        if (chain.empty() || chain.size() > kMaxSpecNodes) throw std::invalid_argument("linear tree size must be 1..16");
        if (chain.size() == 1) return from_parents(chain, std::vector<std::int16_t>{-1}, n_past);
        std::vector<std::int16_t> parents(chain.size(), -1);
        for (std::size_t i = 1; i < parents.size(); ++i) parents[i] = static_cast<std::int16_t>(i - 1);
        return from_parents(chain, parents, n_past);
    }

    static SpecTree from_sam(const std::int32_t root_token, const SamProposal & proposal, std::uint64_t n_past) {
        std::vector<std::int32_t> chain{root_token};
        const auto count = std::min(proposal.tokens.size(), kMaxSpecNodes - 1);
        chain.insert(chain.end(), proposal.tokens.begin(), proposal.tokens.begin() + static_cast<std::ptrdiff_t>(count));
        return linear(chain, n_past);
    }

    bool attention_allowed(std::size_t query_node, std::size_t key_node) const {
        if (query_node >= anc_mask.size() || key_node >= anc_mask.size()) throw std::out_of_range("tree node index");
        return (anc_mask[query_node] & (static_cast<std::uint16_t>(1U << key_node))) != 0;
    }
};

inline bool swa_visible(std::uint64_t q_pos, std::uint64_t k_pos, std::uint64_t window = kSwaWindow) {
    return window != 0 && k_pos <= q_pos && q_pos - k_pos < window;
}
inline std::uint64_t ring_slot(std::uint64_t pos, std::uint64_t window = kSwaWindow) {
    if (window == 0) throw std::invalid_argument("ring window must be nonzero");
    return pos % window;
}
inline std::vector<std::uint64_t> swa_visible_ring_slots(const SpecTree & tree, std::size_t node,
                                                         std::uint64_t n_past, std::uint64_t committed_count,
                                                         std::uint64_t window = kSwaWindow) {
    if (node >= tree.positions.size()) throw std::out_of_range("tree node index");
    if (window == 0) throw std::invalid_argument("ring window must be nonzero");
    const std::uint64_t q = n_past + tree.depth[node];
    const std::uint64_t start = n_past > committed_count ? n_past - committed_count : 0;
    const std::uint64_t earliest = q >= window - 1 ? q - (window - 1) : 0;
    const std::uint64_t first = std::max(start, earliest);
    std::vector<std::uint64_t> slots;
    for (std::uint64_t p = first; p < n_past && swa_visible(q, p, window); ++p) slots.push_back(ring_slot(p, window));
    return slots;
}

inline double softcap(double x) { return 30.0 * std::tanh(x / 30.0); }

inline std::vector<double> probabilities_from_logits(const std::vector<double> & logits,
                                                      double temperature = 1.0,
                                                      std::size_t top_k = 0,
                                                      double top_p = 1.0) {
    if (logits.empty() || !(temperature > 0.0) || !(top_p > 0.0 && top_p <= 1.0))
        throw std::invalid_argument("invalid logits or sampling parameters");
    struct Ranked { double score; std::size_t id; };
    const auto better = [](const Ranked & a, const Ranked & b) {
        return a.score > b.score || (a.score == b.score && a.id < b.id);
    };
    const std::size_t keep = top_k == 0 ? logits.size() : std::min(top_k, logits.size());
    std::vector<Ranked> order;
    order.reserve(keep);
    auto rank = [&](std::size_t i) {
        if (std::isnan(logits[i])) throw std::invalid_argument("NaN logit");
        return Ranked{softcap(logits[i]) / temperature, i};
    };
    for (std::size_t i=0; i<keep; ++i) order.push_back(rank(i));
    // Maintain only the best K, with the weakest retained token at the root.
    // Compare after softcapping so ties at saturation still prefer lower IDs.
    if (keep < logits.size()) {
        std::make_heap(order.begin(), order.end(), better);
        for (std::size_t i=keep; i<logits.size(); ++i) {
            const auto token = rank(i);
            if (!better(token, order.front())) continue;
            std::pop_heap(order.begin(), order.end(), better);
            order.back() = token;
            std::push_heap(order.begin(), order.end(), better);
        }
    }
    std::sort(order.begin(), order.end(), better);
    const double max_logit = order.front().score;
    double total = 0.0;
    for (auto & token : order) {
        token.score = std::exp(token.score - max_logit);
        total += token.score;
    }
    if (top_p < 1.0) {
        double cumulative = 0.0, mass = 0.0;
        std::size_t n = 0;
        for (const auto & token : order) {
            ++n;
            mass += token.score;
            cumulative += token.score / total;
            if (cumulative >= top_p) break;
        }
        order.resize(n);
        total = mass;
    }
    std::vector<double> probs(logits.size(), 0.0);
    for (const auto & token : order) probs[token.id] = token.score / total;
    return probs;
}

inline std::vector<double> map_draft_distribution(const std::vector<double> & draft_probs,
                                                   const std::vector<std::int32_t> & draft_to_global,
                                                   std::size_t full_vocab_size = kGemmaVocabSize) {
    if (draft_probs.size() != draft_to_global.size()) throw std::invalid_argument("draft id map size mismatch");
    std::vector<double> result(full_vocab_size, 0.0);
    for (std::size_t i = 0; i < draft_probs.size(); ++i) {
        const auto id = draft_to_global[i];
        if (id < 0 || static_cast<std::size_t>(id) >= full_vocab_size || draft_probs[i] < 0.0)
            throw std::invalid_argument("invalid draft distribution entry");
        result[static_cast<std::size_t>(id)] += draft_probs[i];
    }
    return result;
}

inline std::size_t argmax_lowest_id(const std::vector<double> & values) {
    if (values.empty()) throw std::invalid_argument("empty distribution");
    return static_cast<std::size_t>(std::distance(values.begin(), std::max_element(values.begin(), values.end())));
}

struct GreedyVerification {
    std::vector<std::size_t> accepted_nodes;
    std::vector<std::int32_t> committed_tokens;
    std::int32_t bonus_token = 0;
};
inline GreedyVerification verify_greedy(const SpecTree & tree, const std::vector<std::vector<double>> & target_logits) {
    if (target_logits.size() != tree.tokens.size()) throw std::invalid_argument("target row count mismatch");
    GreedyVerification out;
    std::size_t node = 0;
    out.accepted_nodes.push_back(node);
    out.committed_tokens.push_back(tree.tokens[node]);
    while (true) {
        const auto expected = static_cast<std::int32_t>(argmax_lowest_id(target_logits[node]));
        std::size_t child = tree.tokens.size();
        // Duplicate-token siblings are allowed; use the first matching child in node order.
        for (std::size_t i = 1; i < tree.tokens.size(); ++i) if (tree.parent[i] == static_cast<std::int16_t>(node) && tree.tokens[i] == expected) { child = i; break; }
        if (child == tree.tokens.size()) { out.bonus_token = expected; break; }
        node = child;
        out.accepted_nodes.push_back(node);
        out.committed_tokens.push_back(tree.tokens[node]);
    }
    return out;
}

template<class Rng>
std::size_t sample_distribution(const std::vector<double> & p, Rng & rng) {
    if (p.empty()) throw std::invalid_argument("empty distribution");
    const double u = [&]() {
        using Result = decltype(rng());
        if constexpr (std::is_integral_v<Result>) return std::generate_canonical<double, 53>(rng);
        else return static_cast<double>(rng());
    }();
    double cumulative = 0.0;
    for (std::size_t i = 0; i < p.size(); ++i) { cumulative += p[i]; if (u < cumulative || i + 1 == p.size()) return i; }
    return p.size() - 1;
}

enum class DraftMode { IidWithReplacement, WithoutReplacement };

struct NodeProfile {
    // Conditional probability that each listed child is the first accepted child.
    std::vector<double> accepted_probabilities;
    // Joint probability mass of rejecting all children and then drawing each token.
    std::vector<double> weighted_final_residual;
};

// Computes the conditional child-acceptance chain for a fixed, already drafted
// child list. A numerically empty residual falls back to the original target row.
inline NodeProfile node_acceptance_profile(const std::vector<double> & target_p,
                                           const std::vector<double> & draft_q,
                                           const std::vector<std::int32_t> & child_tokens,
                                           DraftMode mode) {
    if (target_p.empty() || target_p.size() != draft_q.size()) throw std::invalid_argument("target/draft vocab mismatch");
    for (double value : target_p) if (!(value >= 0.0) || !std::isfinite(value)) throw std::invalid_argument("invalid target probability");
    for (double value : draft_q) if (!(value >= 0.0) || !std::isfinite(value)) throw std::invalid_argument("invalid draft probability");
    for (auto token : child_tokens) if (token < 0 || static_cast<std::size_t>(token) >= target_p.size()) throw std::invalid_argument("child token out of vocabulary");
    const double p_sum = std::accumulate(target_p.begin(), target_p.end(), 0.0);
    const double q_sum = std::accumulate(draft_q.begin(), draft_q.end(), 0.0);
    if (!(p_sum > 0.0) || std::fabs(p_sum - 1.0) > 1e-9 || !(q_sum > 0.0) || std::fabs(q_sum - 1.0) > 1e-9)
        throw std::invalid_argument("target and draft rows must be normalized distributions");

    NodeProfile profile;
    profile.accepted_probabilities.resize(child_tokens.size(), 0.0);
    std::vector<double> p = target_p;
    std::vector<double> q = draft_q;
    std::vector<double> original_p = target_p;
    double reach = 1.0;
    for (std::size_t i = 0; i < child_tokens.size(); ++i) {
        const std::size_t x = static_cast<std::size_t>(child_tokens[i]);
        const double qx = q[x];
        const double accept = qx > 0.0 ? std::min(1.0, p[x] / qx) : 0.0;
        profile.accepted_probabilities[i] = reach * accept;
        reach *= (1.0 - accept);
        if (reach <= 0.0) break;

        double residual_sum = 0.0;
        for (std::size_t j = 0; j < p.size(); ++j) { p[j] = std::max(p[j] - q[j], 0.0); residual_sum += p[j]; }
        // Degenerate subtraction can occur for malformed/equal rows after floating point
        // rounding. Fall back to the original target row so the verifier remains defined.
        if (residual_sum <= 1e-300) p = original_p;
        else for (double & value : p) value /= residual_sum;

        if (mode == DraftMode::WithoutReplacement) {
            q[x] = 0.0;
            const double remaining = std::accumulate(q.begin(), q.end(), 0.0);
            if (remaining > 1e-300) for (double & value : q) value /= remaining;
            else std::fill(q.begin(), q.end(), 0.0);
        }
    }
    profile.weighted_final_residual.resize(target_p.size(), 0.0);
    if (reach > 0.0) for (std::size_t i = 0; i < p.size(); ++i) profile.weighted_final_residual[i] = reach * p[i];
    return profile;
}

struct StochasticVerification {
    std::vector<std::size_t> accepted_nodes;
    std::vector<std::int32_t> committed_tokens;
    std::int32_t next_token = 0;
};

// Node zero is the context row. Results contain generated descendants only;
// next_token is the sampled residual bonus ending the round.
template<class Rng>
StochasticVerification verify_stochastic(const SpecTree & tree,
                                         const std::vector<std::vector<double>> & target_rows,
                                         const std::vector<std::vector<double>> & draft_rows,
                                         DraftMode mode, Rng & rng) {
    if (target_rows.size() != tree.tokens.size() || draft_rows.size() != tree.tokens.size()) throw std::invalid_argument("probability row count mismatch");
    StochasticVerification out;
    std::size_t node = 0;
    while (true) {
        std::vector<std::size_t> children;
        std::vector<std::int32_t> child_tokens;
        for (std::size_t i = 1; i < tree.tokens.size(); ++i) if (tree.parent[i] == static_cast<std::int16_t>(node)) {
            children.push_back(i); child_tokens.push_back(tree.tokens[i]);
        }
        const NodeProfile profile = node_acceptance_profile(target_rows[node], draft_rows[node], child_tokens, mode);
        double u = std::generate_canonical<double, 53>(rng);
        bool accepted = false;
        for (std::size_t i = 0; i < children.size(); ++i) {
            if (u < profile.accepted_probabilities[i]) {
                node = children[i]; out.accepted_nodes.push_back(node); out.committed_tokens.push_back(tree.tokens[node]);
                accepted = true; break;
            }
            u -= profile.accepted_probabilities[i];
        }
        if (accepted) continue;
        const double residual_sum = std::accumulate(profile.weighted_final_residual.begin(), profile.weighted_final_residual.end(), 0.0);
        if (!(residual_sum > 1e-300)) {
            // Deterministic convention for a numerically empty residual.
            out.next_token = static_cast<std::int32_t>(argmax_lowest_id(target_rows[node]));
        } else {
            std::vector<double> residual = profile.weighted_final_residual;
            for (double & value : residual) value /= residual_sum;
            out.next_token = static_cast<std::int32_t>(sample_distribution(residual, rng));
        }
        break;
    }
    return out;
}

using RoundOutcome = std::vector<std::int32_t>;
using RoundDistribution = std::map<RoundOutcome, double>;

// Exact probabilities of generated token sequences, using the same per-node
// acceptance profile as verify_stochastic. The context token at node zero is
// not part of an outcome.
inline RoundDistribution exact_round_distribution(const SpecTree & tree,
                                                   const std::vector<std::vector<double>> & target_rows,
                                                   const std::vector<std::vector<double>> & draft_rows,
                                                   DraftMode mode) {
    if (target_rows.size() != tree.tokens.size() || draft_rows.size() != tree.tokens.size()) throw std::invalid_argument("probability row count mismatch");
    RoundDistribution result;
    RoundOutcome prefix;
    const auto visit = [&](const auto & self, std::size_t node, double path_mass) -> void {
        std::vector<std::size_t> children;
        std::vector<std::int32_t> child_tokens;
        for (std::size_t i = 1; i < tree.tokens.size(); ++i) if (tree.parent[i] == static_cast<std::int16_t>(node)) {
            children.push_back(i); child_tokens.push_back(tree.tokens[i]);
        }
        const NodeProfile profile = node_acceptance_profile(target_rows[node], draft_rows[node], child_tokens, mode);
        for (std::size_t i = 0; i < children.size(); ++i) if (profile.accepted_probabilities[i] > 0.0) {
            prefix.push_back(tree.tokens[children[i]]);
            self(self, children[i], path_mass * profile.accepted_probabilities[i]);
            prefix.pop_back();
        }
        for (std::size_t token = 0; token < profile.weighted_final_residual.size(); ++token) {
            const double mass = path_mass * profile.weighted_final_residual[token];
            if (mass > 0.0) { prefix.push_back(static_cast<std::int32_t>(token)); result[prefix] += mass; prefix.pop_back(); }
        }
    };
    visit(visit, 0, 1.0);
    return result;
}

struct RoundTiming {
    double lookup_ms = 0.0, sync_ms = 0.0, draft_ms = 0.0, verify_full_vocab_ms = 0.0, kv_commit_ms = 0.0, other_ms = 0.0;
    std::uint64_t committed_tokens = 0;
    double complete_round_ms() const { return lookup_ms + sync_ms + draft_ms + verify_full_vocab_ms + kv_commit_ms + other_ms; }
    double committed_tokens_per_s() const { const double ms = complete_round_ms(); return ms > 0.0 ? 1000.0 * static_cast<double>(committed_tokens) / ms : 0.0; }
};
struct RoundTimingAggregate {
    RoundTiming total;
    std::uint64_t rounds = 0;
    void add(const RoundTiming & r) {
        total.lookup_ms += r.lookup_ms; total.sync_ms += r.sync_ms; total.draft_ms += r.draft_ms;
        total.verify_full_vocab_ms += r.verify_full_vocab_ms; total.kv_commit_ms += r.kv_commit_ms;
        total.other_ms += r.other_ms; total.committed_tokens += r.committed_tokens; ++rounds;
    }
    double complete_round_ms() const { return total.complete_round_ms(); }
    double committed_tokens_per_s() const { return total.committed_tokens_per_s(); }
};

} // namespace qloth::v2
