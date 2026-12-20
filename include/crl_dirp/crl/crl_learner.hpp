#pragma once

#include "crl_dirp/core/costs.hpp"
#include "crl_dirp/core/instance.hpp"
#include "crl_dirp/core/state_info.hpp"
#include "crl_dirp/core/vfa_weights.hpp"

#include "gurobi_c++.h"

#include <random>
#include <tuple>
#include <vector>

namespace crl_dirp
{

/// Training hyperparameters for Constrained Reinforcement Learning (Algorithm 1, Section 4).
struct CrlConfig
{
	int periods = 100'000;
	double lambda = 0.9;
	double theta_alpha = 5000.0;
	double alpha_divisor = 125.0;
	double epsilon_start = 1.0;
	double epsilon_decay = 0.999966;
	int gurobi_threads = 1;
	bool verbose = true;
};

/// Trains the post-decision state VFA weights using online semi-gradient TD(lambda)
/// with exact feasibility enforced via Gurobi MINLP at every exploitation step.
std::tuple<VfaWeights, std::vector<int>> trainCrl(const Instance &dat, const Costs &costs, const StateInfo &stateInf,
  std::mt19937 &gen, std::uniform_real_distribution<> &stdUnif, const CrlConfig &cfg = {},
  const std::vector<std::vector<int>> &policiesOpt = {});

/// Extracts a greedy lookup-table policy over all enumerated states using learned VFA weights.
std::vector<std::vector<int>> extractCrlPolicy(GRBModel &model, const Instance &dat, const Costs &costs,
  const StateInfo &stateInf, const VfaWeights &V, const std::vector<std::vector<int>> &policiesOpt = {});

} // namespace crl_dirp
