// Constrained Reinforcement Learning trainer (Section 4, Algorithm 1).
// Learns post-decision state VFA weights online via differential TD(lambda) while
// enforcing hard feasibility through the Gurobi MINLP on every exploitation step.

#include "crl_dirp/crl/crl_learner.hpp"
#include "crl_dirp/core/action_utils.hpp"
#include "crl_dirp/core/distributions.hpp"
#include "crl_dirp/core/io_utils.hpp"
#include "crl_dirp/crl/mip_models.hpp"
#include "crl_dirp/crl/vfa.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>

namespace crl_dirp
{

std::tuple<VfaWeights, std::vector<int>> trainCrl(const Instance &dat, const Costs &costs, const StateInfo &stateInf,
  std::mt19937 &gen, std::uniform_real_distribution<> &stdUnif, const CrlConfig &cfg,
  const std::vector<std::vector<int>> &policiesOpt)
{
	const auto genStart = std::chrono::high_resolution_clock::now();

	std::vector<int> currentInv(static_cast<std::size_t>(1 + dat.numCust), 0);
	currentInv[0] = static_cast<int>(std::round(dat.suppInvCap[0] / 2.0));
	for (int j = 0; j < dat.numCust; ++j)
	{
		currentInv[j + 1] = static_cast<int>(std::round(dat.custInvCap[j] / 2.0));
	}

	VfaWeights V(static_cast<std::size_t>(dat.numCust));
	double rHat = 0.0;
	double epsilon = cfg.epsilon_start;

	GRBEnv env(true);
	env.set(GRB_IntParam_OutputFlag, 0);
	if (cfg.gurobi_threads > 0)
	{
		env.set(GRB_IntParam_Threads, cfg.gurobi_threads);
	}
	env.start();

	GRBModel model = createCrlMip(env, currentInv, dat, costs);
	const int logDivider = std::max(1, cfg.periods / 100);

	for (int t = 1; t < cfg.periods; ++t)
	{
		const double alpha = cfg.theta_alpha / (cfg.theta_alpha + static_cast<double>(t - 1)) / cfg.alpha_divisor;
		epsilon *= cfg.epsilon_decay;

		const std::vector<int> prevInv = currentInv;
		const std::vector<double> prevInvNorm = inventoryNormalizer(prevInv, dat);

		// Stochastic supply and demand realizations: c_s(phi)
		double reward = 0.0;
		const int suppRealized = sampleDiscrete(stateInf.discreteMatrix[0], gen, stdUnif);
		currentInv[0] += suppRealized;
		reward -= costs.s * std::max(currentInv[0] - dat.suppInvCap[0], 0);
		currentInv[0] = std::min(currentInv[0], dat.suppInvCap[0]);
		reward += costs.hs * currentInv[0];

		for (int j = 0; j < dat.numCust; ++j)
		{
			const int dem = sampleDiscrete(stateInf.discreteMatrix[1 + j], gen, stdUnif);
			currentInv[j + 1] -= dem;
			reward += costs.ls * std::max(-currentInv[j + 1], 0);
			currentInv[j + 1] = std::max(currentInv[j + 1], 0);
			reward += costs.h * currentInv[j + 1];
		}

		const std::vector<int> xInv = currentInv;

		// Action selection (Algorithm 1): epsilon-greedy over feasible MIP region A(x)
		std::vector<int> action;
		bool bestFlag = true;
		if (policiesOpt.empty())
		{
			if (stdUnif(gen) < epsilon)
			{
				action = randomAction(currentInv, dat, gen);
				bestFlag = false;
			}
			else
			{
				action = selectBestAction(model, currentInv, dat, costs, V);
			}
		}
		else
		{
			const auto x = static_cast<std::size_t>(inventoryToState(currentInv, dat, stateInf));
			action = policiesOpt[x];
		}

		const double reward2 = implementAction(currentInv, action, dat, costs);
		const std::vector<double> currentInvNorm = inventoryNormalizer(currentInv, dat);

		// Semi-gradient differential TD(lambda) update
		const double delta =
		  reward + reward2 - rHat + predictPostDecisionValue(currentInvNorm, V) - predictPostDecisionValue(prevInvNorm, V);
		rHat += alpha * delta;
		updateEligibilityTraces(prevInvNorm, cfg.lambda, V);
		updateWeights(alpha, delta, V);

		if (cfg.verbose && (t % logDivider == 0))
		{
			const auto nowTime = std::chrono::high_resolution_clock::now();
			const double elapsedMin = std::chrono::duration<double>(nowTime - genStart).count() / 60.0;
			std::cout << "Period: " << t << " (best=" << bestFlag << ", eps=" << epsilon << ", elapsed=" << elapsedMin
			          << "m)\n";
			printVector("xInv", xInv);
			printVector("action", action);
			printVector("wLinear", V.wLinear);
			printVector("wPower", V.wPower);
			printVector("wSqrt", V.wSqrt);
			printVector("wTrip", V.wTrip);
			std::cout << '\n';
		}
	}

	return {V, currentInv};
}

std::vector<std::vector<int>> extractCrlPolicy(GRBModel &model, const Instance &dat, const Costs &costs,
  const StateInfo &stateInf, const VfaWeights &V, const std::vector<std::vector<int>> &policiesOpt)
{
	std::vector<std::vector<int>> policies;
	policies.reserve(static_cast<std::size_t>(stateInf.stateSize));

	for (std::uint64_t x = 0; x < stateInf.stateSize; ++x)
	{
		const auto idx = static_cast<std::size_t>(x);
		const std::vector<int> &currentInv = stateInf.stateInv[idx];
		policies.push_back(selectBestAction(model, currentInv, dat, costs, V));
		(void)policiesOpt;
	}
	return policies;
}

} // namespace crl_dirp
