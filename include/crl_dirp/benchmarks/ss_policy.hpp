#pragma once

#include "crl_dirp/core/costs.hpp"
#include "crl_dirp/core/instance.hpp"
#include "crl_dirp/core/results.hpp"
#include "crl_dirp/core/state_info.hpp"

#include <random>
#include <tuple>

namespace crl_dirp
{

/// Configuration for the (s, S)-policy benchmark heuristic (Algorithm 2, Section 5.1).
struct SsConfig
{
	int precompute_total_periods = 1'000'000;
	int precompute_replications = 50;
	int precompute_warmup = 1'000;
	int sim_total_periods = 2'000'000;
	int sim_replications = 60;
	int sim_warmup = 1'000;
	int no_improve_patience = 5;
	bool verbose = true;
};

/// Runs the (s, S)-policy based heuristic benchmark.
/// Returns {best_results, lower_bound_sum, average_sim_time_sec}.
std::tuple<Results, double, double> runSsPolicy(const Instance &dat, const Costs &costs, const StateInfo &stateInf,
  std::mt19937 &gen, std::uniform_real_distribution<> &stdUnif, const SsConfig &cfg = {});

} // namespace crl_dirp
