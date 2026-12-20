#pragma once

#include "crl_dirp/core/costs.hpp"
#include "crl_dirp/core/instance.hpp"
#include "crl_dirp/core/results.hpp"
#include "crl_dirp/core/state_info.hpp"

#include <random>
#include <tuple>
#include <vector>

namespace crl_dirp
{

/// Configuration for exact Value Iteration (Algorithm 3, Section 6.1).
struct ViConfig
{
	int convergence_patience = 25; ///< Consecutive iterations with zero policy change to stop.
	double theta = 0.0;            ///< Max value-difference change threshold.
	int max_iterations = 500;      ///< Safety cap on VI iterations.
	bool save_outputs = false;     ///< Write stateInv/values/policies .txt files when true.
	bool verbose = true;
};

/// Result bundle from Value Iteration: {V_pre, V_post, optimal_policy}.
using ViOutput = std::tuple<std::vector<double>, std::vector<double>, std::vector<std::vector<int>>>;

/// Enumerates all feasible integer actions satisfying Eqs. (1)-(6) for a given state.
std::vector<std::vector<int>> generateFeasibleActions(const std::vector<int> &currentInv, const Instance &dat);

/// Exact undiscounted Value Iteration (Algorithm 3, Section 6.1).
ViOutput valueIterationUndiscounted(
  const Instance &dat, const Costs &costs, const StateInfo &stateInf, int inst, const ViConfig &cfg = {});

/// Discounted Value Iteration variant for small-scale experiments.
ViOutput valueIterationDiscounted(
  const Instance &dat, const Costs &costs, const StateInfo &stateInf, double discount, const ViConfig &cfg = {});

/// Evaluates an exact lookup-table policy (from VI) via Monte Carlo simulation.
Results simulateValueIterationPolicy(const Instance &dat, const Costs &costs, const StateInfo &stateInf,
  std::mt19937 &gen, std::uniform_real_distribution<> &stdUnif, const std::vector<std::vector<int>> &policiesOpt,
  const SimConfig &simCfg = {});

} // namespace crl_dirp
