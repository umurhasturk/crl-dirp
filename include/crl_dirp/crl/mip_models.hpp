#pragma once

#include "crl_dirp/core/costs.hpp"
#include "crl_dirp/core/instance.hpp"
#include "crl_dirp/core/state_info.hpp"
#include "crl_dirp/core/vfa_weights.hpp"

#include "gurobi_c++.h"

#include <random>
#include <vector>

namespace crl_dirp
{

/// Builds the reusable single-period MINLP for CRL action selection (Algorithm 1, line 5)
/// over integer replenishment decisions a_i in A(x) (Eqs. (1)-(6)).
GRBModel createCrlMip(GRBEnv &env, const std::vector<int> &currentInv, const Instance &dat, const Costs &costs);

/// Continuous-decision overload used by Lookahead-based CRL (LCRL).
GRBModel createCrlMip(GRBEnv &env, const std::vector<double> &currentInv, const Instance &dat, const Costs &costs);

/// Solves the multi-period scenario-tree lookahead MINLP for LCRL (Section 4.1, Eqs. (11)-(20)).
/// Uses tRoll lookahead stages, omega sampled supply/demand scenarios, and terminal VFA v_hat(s'_omega).
std::vector<double> bestActionRollout(GRBEnv &env, const std::vector<double> &currentInv, const Instance &dat,
  const Costs &costs, const StateInfo &stateInf, std::mt19937 &gen, std::uniform_real_distribution<> &stdUnif,
  const VfaWeights &V, int tRoll, int omega, double mipGap = 0.01, double timeLimitSec = 120.0);

} // namespace crl_dirp
