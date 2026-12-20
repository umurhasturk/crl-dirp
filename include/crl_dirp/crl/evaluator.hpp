#pragma once

#include "crl_dirp/core/costs.hpp"
#include "crl_dirp/core/instance.hpp"
#include "crl_dirp/core/results.hpp"
#include "crl_dirp/core/state_info.hpp"
#include "crl_dirp/core/vfa_weights.hpp"

#include <optional>
#include <random>

namespace crl_dirp
{

/// Configuration for Lookahead-based CRL evaluation (Section 4.1).
struct LcrlConfig
{
	int t_roll = 1;     ///< Lookahead horizon length T.
	int scenarios = 20; ///< Number of sampled scenarios |Omega|.
	double mip_gap = 0.01;
	double time_limit_sec = 120.0;
	int gurobi_threads = 0; ///< 0 lets Gurobi use all available cores (16 on HPC in paper).
	SimConfig sim{
	  .periods_per_replication = 3000,
	  .replications = 1,
	  .warmup_periods = 20,
	  .verbose = true,
	};
};

/// Evaluates learned CRL VFA weights via Monte Carlo simulation.
/// If weights is std::nullopt, loads them from disk using the default naming convention.
Results evaluateCrl(const Instance &dat, const Costs &costs, const StateInfo &stateInf, std::mt19937 &gen,
  std::uniform_real_distribution<> &stdUnif, int inst, const std::optional<VfaWeights> &weights = std::nullopt,
  const SimConfig &simCfg = {
    .periods_per_replication = 60000, .replications = 1, .warmup_periods = 1000, .verbose = true});

/// Evaluates Lookahead-based CRL (LCRL) via Monte Carlo simulation (Section 4.1).
Results evaluateLcrl(const Instance &dat, const Costs &costs, const StateInfo &stateInf, std::mt19937 &gen,
  std::uniform_real_distribution<> &stdUnif, int inst, const std::optional<VfaWeights> &weights = std::nullopt,
  const LcrlConfig &cfg = {});

} // namespace crl_dirp
