#pragma once
#include "qloth_test.hpp"
#include "qloth_spec_tree.hpp"

#include <array>
#include <chrono>
#include <map>
#include <random>

namespace qloth::v2::spec_test {

inline SamProposal brute_propose(const std::vector<std::int32_t> & s, std::size_t max_depth, std::size_t min_match) {
    SamProposal best;
    if (s.size() < 2) return best;
    const std::size_t end = s.size() - 1;
    for (std::size_t len = 1; len <= end; ++len) {
        bool found = false;
        std::size_t ref = 0;
        for (std::size_t prior_end = len - 1; prior_end < end; ++prior_end) {
            if (std::equal(s.begin() + static_cast<std::ptrdiff_t>(end + 1 - len), s.begin() + static_cast<std::ptrdiff_t>(end + 1),
                           s.begin() + static_cast<std::ptrdiff_t>(prior_end + 1 - len))) { found = true; ref = prior_end; break; }
        }
        if (found && len >= min_match) { best.matched_length = len; best.earlier_end = ref; }
    }
    if (best.matched_length) {
        const auto begin = best.earlier_end + 1;
        const auto count = std::min(max_depth, s.size() - begin);
        best.tokens.assign(s.begin() + static_cast<std::ptrdiff_t>(begin), s.begin() + static_cast<std::ptrdiff_t>(begin + count));
    }
    return best;
}

} // namespace qloth::v2::spec_test

namespace qloth::v2::spec_test {

inline std::vector<double> normalize_row(std::vector<double> row) {
    const double sum = std::accumulate(row.begin(), row.end(), 0.0);
    for (double & value : row) value /= sum;
    return row;
}

inline void enumerate_pairs(const std::vector<double> & q, DraftMode mode,
                            const std::function<void(std::int32_t, std::int32_t, double)> & visit) {
    for (std::size_t first = 0; first < q.size(); ++first) {
        if (q[first] == 0.0) continue;
        for (std::size_t second = 0; second < q.size(); ++second) {
            if (q[second] == 0.0 || (mode == DraftMode::WithoutReplacement && first == second)) continue;
            const double probability = mode == DraftMode::WithoutReplacement
                ? q[first] * q[second] / (1.0 - q[first])
                : q[first] * q[second];
            if (probability > 0.0) visit(static_cast<std::int32_t>(first), static_cast<std::int32_t>(second), probability);
        }
    }
}

inline SpecTree make_two_level_tree(std::int32_t root, std::int32_t a, std::int32_t b,
                                    std::int32_t aa, std::int32_t ab, std::int32_t ba, std::int32_t bb) {
    return SpecTree::from_parents({root, a, b, aa, ab, ba, bb}, {-1, 0, 0, 1, 1, 2, 2}, 0);
}

} // namespace qloth::v2::spec_test

QTEST(spec_tree_sam_oracle_and_latency) {
    using namespace qloth::v2;
    using namespace qloth::v2::spec_test;
    std::mt19937 rng(44);
    for (int trial = 0; trial < 70; ++trial) {
        SuffixAutomatonLookup sam;
        std::vector<std::int32_t> seq;
        const int n = 30 + (rng() % 50);
        for (int i = 0; i < n; ++i) {
            const std::int32_t t = trial % 2 == 0 ? static_cast<std::int32_t>(rng() % 5) : static_cast<std::int32_t>((i % 7) / 2);
            seq.push_back(t); sam.extend(t);
            for (std::size_t min_match = 1; min_match <= 4; ++min_match) {
                const auto a = sam.propose(12, min_match);
                const auto b = brute_propose(seq, 12, min_match);
                QCHECK(a.matched_length == b.matched_length);
                if (a.matched_length) QCHECK(a.tokens == b.tokens);
            }
        }
    }
    SuffixAutomatonLookup sam;
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < 200000; ++i) { sam.extend(i % 97); (void)sam.propose(12, 2); }
    const auto us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
    QCHECK(us < 10000000.0);
}

QTEST(spec_tree_flattening_validation_and_swa) {
    using namespace qloth::v2;
    auto tree = SpecTree::from_parents({10, 11, 12, 13, 14, 15, 16, 17}, {-1, 0, 0, 1, 1, 2, 5, 6}, 2043);
    QCHECK(tree.depth[0] == 0 && tree.depth[6] == 3);
    QCHECK(tree.positions[6] == 2046);
    QCHECK(tree.anc_mask[6] == static_cast<std::uint16_t>((1U << 0) | (1U << 2) | (1U << 5) | (1U << 6)));
    QCHECK(tree.attention_allowed(6, 5));
    QCHECK(!tree.attention_allowed(6, 1));
    QCHECK_THROWS(SpecTree::from_parents({1,2}, {-1,1}, 0), std::invalid_argument);
    QCHECK_THROWS(SpecTree::linear(std::vector<std::int32_t>(17, 1), 0), std::invalid_argument);
    QCHECK(swa_visible(1024, 1));
    QCHECK(!swa_visible(1024, 0));
    auto slots = swa_visible_ring_slots(tree, 0, 2043, 1024);
    QCHECK(slots.size() == 1023);
    QCHECK(slots.front() == ring_slot(1020));
    QCHECK(slots.back() == ring_slot(2042));
    auto early = SpecTree::linear({1,2}, 5);
    auto early_slots = swa_visible_ring_slots(early, 1, 5, 3);
    QCHECK(early_slots.size() == 3 && early_slots[0] == 2 && early_slots[2] == 4);
    auto deep_chain = SpecTree::linear(std::vector<std::int32_t>(16, 1), 100);
    QCHECK(deep_chain.depth[15] == 15 && deep_chain.positions[15] == 115);
}

QTEST(spec_tree_softcap_vocab_and_greedy) {
    using namespace qloth::v2;
    QCHECK_NEAR(softcap(100.0), 29.9238, 0.001);
    auto p = probabilities_from_logits({100.0, 0.0}, 2.0);
    const double expected = std::exp(softcap(100.0) / 2.0) / (std::exp(softcap(100.0) / 2.0) + 1.0);
    QCHECK_NEAR(p[0], expected, 1e-12);
    QCHECK(std::fabs(softcap(100.0) / 2.0 - softcap(100.0 / 2.0)) > 1.0);
    auto mapped = map_draft_distribution({0.6, 0.4}, {2, 7}, 262144);
    QCHECK_NEAR(mapped[2], 0.6, 1e-12); QCHECK(mapped[3] == 0.0);
    QCHECK(argmax_lowest_id({1.0, 2.0, 2.0}) == 1);
    auto tree = SpecTree::from_parents({0, 1, 2, 1, 3}, {-1,0,1,0,3}, 7);
    std::vector<std::vector<double>> logits(5, std::vector<double>(4, 0.0));
    logits[0][1] = 5; logits[1][2] = 5; logits[2][3] = 5;
    const auto result = verify_greedy(tree, logits);
    QCHECK((result.accepted_nodes == std::vector<std::size_t>{0,1,2}));
    QCHECK((result.committed_tokens == std::vector<std::int32_t>{0,1,2}));
    QCHECK(result.bonus_token == 3);
    // Duplicate siblings match in child index order, preserving the first branch.
    auto duplicate_tree = SpecTree::from_parents({0, 1, 1, 2}, {-1, 0, 0, 1}, 0);
    std::vector<std::vector<double>> duplicate_logits(4, std::vector<double>(3, 0.0));
    duplicate_logits[0][1] = 5; duplicate_logits[1][2] = 5;
    const auto duplicate_result = verify_greedy(duplicate_tree, duplicate_logits);
    QCHECK((duplicate_result.accepted_nodes == std::vector<std::size_t>{0, 1, 3}));
    // Full-vocabulary target fallback remains available when draft vocab omits it.
    std::vector<double> target(262144, 0.0), draft(262144, 0.0);
    target[200000] = 1.0; draft[2] = 1.0;
    const auto greedy_tree = SpecTree::linear({9}, 0);
    const auto fallback_greedy = verify_greedy(greedy_tree, {target});
    QCHECK(fallback_greedy.bonus_token == 200000);
}

QTEST(spec_tree_stochastic_tree_exact_enumeration_and_monte_carlo) {
    using namespace qloth::v2;
    using namespace qloth::v2::spec_test;
    constexpr std::size_t vocab = 5;
    std::mt19937_64 row_rng(9051);
    std::uniform_real_distribution<double> positive(0.1, 1.0);
    std::vector<std::vector<double>> target(vocab, std::vector<double>(vocab));
    std::vector<std::vector<double>> draft(vocab, std::vector<double>(vocab));
    for (std::size_t a = 0; a < vocab; ++a) {
        for (double & value : target[a]) value = positive(row_rng);
        target[a] = normalize_row(target[a]);
        for (std::size_t b = 0; b + 1 < vocab; ++b) draft[a][b] = positive(row_rng);
        draft[a] = normalize_row(draft[a]); // token 4 is pruned from every draft row.
    }
    const std::int32_t root = 1;
    constexpr std::uint64_t trials = 200000;
    for (DraftMode mode : {DraftMode::IidWithReplacement, DraftMode::WithoutReplacement}) {
        double max_joint_error = 0.0;
        double max_first_error = 0.0;
        RoundDistribution draft_tree_outcomes;
        std::vector<double> joint(vocab * vocab, 0.0);
        enumerate_pairs(draft[root], mode, [&](std::int32_t a, std::int32_t b, double p_root) {
            enumerate_pairs(draft[static_cast<std::size_t>(a)], mode, [&](std::int32_t aa, std::int32_t ab, double p_a) {
                enumerate_pairs(draft[static_cast<std::size_t>(b)], mode, [&](std::int32_t ba, std::int32_t bb, double p_b) {
                    const auto tree = make_two_level_tree(root, a, b, aa, ab, ba, bb);
                    std::vector<std::vector<double>> target_rows(tree.tokens.size()), draft_rows(tree.tokens.size());
                    for (std::size_t n = 0; n < tree.tokens.size(); ++n) {
                        const auto token = static_cast<std::size_t>(tree.tokens[n]);
                        target_rows[n] = target[token]; draft_rows[n] = draft[token];
                    }
                    const double tree_weight = p_root * p_a * p_b;
                    const auto distribution = exact_round_distribution(tree, target_rows, draft_rows, mode);
                    for (const auto & [outcome, probability] : distribution) {
                        const double mass = tree_weight * probability;
                        draft_tree_outcomes[outcome] += mass;
                        const auto first = static_cast<std::size_t>(outcome[0]);
                        if (outcome.size() >= 2) joint[first * vocab + static_cast<std::size_t>(outcome[1])] += mass;
                        else for (std::size_t second = 0; second < vocab; ++second)
                            joint[first * vocab + second] += mass * target[first][second];
                    }
                });
            });
        });
        for (std::size_t first = 0; first < vocab; ++first) {
            double marginal = 0.0;
            for (std::size_t second = 0; second < vocab; ++second) {
                const double expected = target[root][first] * target[first][second];
                max_joint_error = std::max(max_joint_error, std::fabs(joint[first * vocab + second] - expected));
                marginal += joint[first * vocab + second];
            }
            max_first_error = std::max(max_first_error, std::fabs(marginal - target[root][first]));
        }
        std::printf("[INFO] stochastic exact mode=%s max_joint_abs=%.17g max_first_abs=%.17g\n",
                    mode == DraftMode::IidWithReplacement ? "iid" : "without-replacement", max_joint_error, max_first_error);
        QCHECK(max_joint_error < 1e-12);
        QCHECK(max_first_error < 1e-12);

        std::mt19937_64 rng(mode == DraftMode::IidWithReplacement ? 0x51a7 : 0x51a8);
        RoundDistribution empirical;
        std::vector<std::uint64_t> first_counts(vocab, 0);
        const auto sample_pair = [&](const std::vector<double> & q) {
            const auto first = sample_distribution(q, rng);
            std::vector<double> second_q = q;
            if (mode == DraftMode::WithoutReplacement) {
                second_q[first] = 0.0;
                const double sum = std::accumulate(second_q.begin(), second_q.end(), 0.0);
                for (double & value : second_q) value /= sum;
            }
            return std::pair<std::int32_t, std::int32_t>{static_cast<std::int32_t>(first),
                static_cast<std::int32_t>(sample_distribution(second_q, rng))};
        };
        for (std::uint64_t i = 0; i < trials; ++i) {
            const auto [a, b] = sample_pair(draft[root]);
            const auto [aa, ab] = sample_pair(draft[static_cast<std::size_t>(a)]);
            const auto [ba, bb] = sample_pair(draft[static_cast<std::size_t>(b)]);
            const auto tree = make_two_level_tree(root, a, b, aa, ab, ba, bb);
            std::vector<std::vector<double>> target_rows(tree.tokens.size()), draft_rows(tree.tokens.size());
            for (std::size_t n = 0; n < tree.tokens.size(); ++n) {
                const auto token = static_cast<std::size_t>(tree.tokens[n]);
                target_rows[n] = target[token]; draft_rows[n] = draft[token];
            }
            const auto verified = verify_stochastic(tree, target_rows, draft_rows, mode, rng);
            RoundOutcome outcome = verified.committed_tokens;
            outcome.push_back(verified.next_token);
            ++empirical[outcome];
            ++first_counts[static_cast<std::size_t>(outcome[0])];
        }
        double outcome_tv = 0.0;
        for (const auto & [outcome, probability] : draft_tree_outcomes)
            outcome_tv += std::fabs(static_cast<double>(empirical[outcome]) / trials - probability);
        for (const auto & [outcome, count] : empirical) if (draft_tree_outcomes.find(outcome) == draft_tree_outcomes.end())
            outcome_tv += static_cast<double>(count) / trials;
        double first_tv = 0.0;
        for (std::size_t token = 0; token < vocab; ++token)
            first_tv += std::fabs(static_cast<double>(first_counts[token]) / trials - target[root][token]);
        QCHECK(first_tv * 0.5 < 0.01);
        QCHECK(outcome_tv * 0.5 < 0.01);
    }

    const std::vector<double> target_only{0.0, 0.0, 0.0, 0.0, 1.0};
    const std::vector<double> q_pruned{0.4, 0.3, 0.2, 0.1, 0.0};
    const auto fallback_tree = SpecTree::from_parents({0, 0}, {-1, 0}, 0);
    std::vector<std::vector<double>> fallback_target{target_only, target_only};
    std::vector<std::vector<double>> fallback_draft{q_pruned, q_pruned};
    const auto fallback_dist = exact_round_distribution(fallback_tree, fallback_target, fallback_draft,
                                                        DraftMode::IidWithReplacement);
    QCHECK(fallback_dist.size() == 1 && fallback_dist.begin()->first == RoundOutcome{4});
    QCHECK_NEAR(fallback_dist.begin()->second, 1.0, 1e-15);
    std::mt19937_64 fallback_rng(123);
    for (int i = 0; i < 1000; ++i) {
        const auto verified = verify_stochastic(fallback_tree, fallback_target, fallback_draft,
                                                DraftMode::IidWithReplacement, fallback_rng);
        QCHECK(verified.committed_tokens.empty() && verified.next_token == 4);
    }

    const std::vector<double> mixed_target{0.10, 0.20, 0.15, 0.25, 0.30};
    const auto bonus_tree = SpecTree::from_parents({0}, {-1}, 0);
    const auto mixed_exact = exact_round_distribution(bonus_tree, {mixed_target}, {q_pruned},
                                                       DraftMode::IidWithReplacement);
    QCHECK_NEAR(mixed_exact.at(RoundOutcome{4}), mixed_target[4], 1e-15);
    std::mt19937_64 mixed_rng(124);
    std::uint64_t mixed_token4 = 0;
    constexpr std::uint64_t mixed_trials = 200000;
    for (std::uint64_t i = 0; i < mixed_trials; ++i) {
        const auto verified = verify_stochastic(bonus_tree, {mixed_target}, {q_pruned},
                                                DraftMode::IidWithReplacement, mixed_rng);
        if (verified.next_token == 4) ++mixed_token4;
    }
    QCHECK_NEAR(static_cast<double>(mixed_token4) / mixed_trials, mixed_target[4], 0.01);
}

QTEST(spec_tree_round_timing) {
    using namespace qloth::v2;
    RoundTiming a{1, 2, 3, 4, 5, 6, 8};
    QCHECK_NEAR(a.complete_round_ms(), 21.0, 1e-12);
    QCHECK_NEAR(a.committed_tokens_per_s(), 1000.0 * 8.0 / 21.0, 1e-9);
    RoundTimingAggregate agg; agg.add(a); agg.add(RoundTiming{1,1,1,1,1,1,4});
    QCHECK(agg.rounds == 2 && agg.total.committed_tokens == 12);
    QCHECK_NEAR(agg.complete_round_ms(), 27.0, 1e-12);
}

QTEST(top_k_nucleus_matches_full_sort) {
    using namespace qloth::v2;
    std::vector<double> logits{2000,3000,-2000,2,2,1,-1,2,0};
    std::mt19937 rng(23);
    for (int i=0; i<300; ++i) logits.push_back(int(rng()%40)-20);
    for (size_t k: {0,1,2,40,300,310}) for(double p: {0.001,0.5,0.92,1.0}) {
        std::vector<size_t> ids(logits.size());
        std::iota(ids.begin(),ids.end(),0);
        std::stable_sort(ids.begin(),ids.end(),[&](auto a, auto b){
            return softcap(logits[a])/0.7>softcap(logits[b])/0.7;
        });
        if (k && k<ids.size()) ids.resize(k);
        std::vector<double> ref(logits.size(),0);
        double total=0;
        for (auto i:ids) total+=std::exp(softcap(logits[i])/0.7-softcap(logits[ids[0]])/0.7);
        double mass=0,cumulative=0;
        for (auto i:ids) {
            ref[i]=std::exp(softcap(logits[i])/0.7-softcap(logits[ids[0]])/0.7);
            mass+=ref[i];
            cumulative+=ref[i]/total;
            if(p<1 && cumulative>=p) break;
        }
        for(auto& v:ref) v/=mass;
        QCHECK(probabilities_from_logits(logits,0.7,k,p)==ref);
    }
}
