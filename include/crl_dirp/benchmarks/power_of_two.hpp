#pragma once

#include "crl_dirp/core/costs.hpp"
#include "crl_dirp/core/instance.hpp"
#include "crl_dirp/core/results.hpp"
#include "crl_dirp/core/state_info.hpp"

#include <random>
#include <tuple>

namespace crl_dirp
{

/// Configuration for the Power-of-Two (PO2) cyclic heuristic benchmark (Section 5.2).
struct Po2Config
{
	int max_period = 16; ///< Maximum candidate replenishment cycle (powers of 2 up to max_period).
	int sim_total_periods = 20'000'000;
	int sim_replications = 60;
	int sim_warmup = 1'000;
	bool verbose = true;
};

/// Runs the Power-of-Two cyclic delivery benchmark (Eqs. (25)-(28), Section 5.2).
/// Returns {results, mip_lower_bound, sim_time_sec}.
std::tuple<Results, double, double> runPowerOfTwo(const Instance &dat, const Costs &costs, const StateInfo &stateInf,
  std::mt19937 &gen, std::uniform_real_distribution<> &stdUnif, const Po2Config &cfg = {});

} // namespace crl_dirp
