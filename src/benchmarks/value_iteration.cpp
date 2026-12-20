// Exact Value Iteration (Section 6.1, Algorithm 3) and policy simulation.
// Pure C++20 (no Gurobi/LibTorch required); used to benchmark small instances.

#include "crl_dirp/benchmarks/value_iteration.hpp"
#include "crl_dirp/core/action_utils.hpp"
#include "crl_dirp/core/io_utils.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace crl_dirp
{

namespace
{

void generateActionsRecursive(int availProduct, int availTruck, int custIdx, std::vector<int> &custAction,
  const std::vector<int> &currentInv, const Instance &dat, std::vector<std::vector<int>> &actionSpace)
{
	if (custIdx == dat.numCust)
	{
		std::vector<int> action(static_cast<std::size_t>(dat.numCust + 2), 0);
		for (int j = 0; j < dat.numCust; ++j)
		{
			action[j + 1] = custAction[j];
		}
		action[dat.numCust + 1] = availProduct;
		actionSpace.push_back(action);

		for (int a = 0; a < availProduct; ++a)
		{
			action[dat.numCust + 1]--;
			action[0]++;
			actionSpace.push_back(action);
		}
		return;
	}

	int maxAlloc = std::min(availProduct, dat.custInvCap[custIdx] - currentInv[custIdx + 1]);
	maxAlloc = std::min(maxAlloc, availTruck * dat.carCap);

	custAction[custIdx] = 0;
	generateActionsRecursive(availProduct, availTruck, custIdx + 1, custAction, currentInv, dat, actionSpace);

	for (int a = 1; a <= maxAlloc; ++a)
	{
		const int usedTrucks = static_cast<int>(std::ceil(static_cast<double>(a) / dat.carCap));
		custAction[custIdx] = a;
		generateActionsRecursive(
		  availProduct - a, availTruck - usedTrucks, custIdx + 1, custAction, currentInv, dat, actionSpace);
	}
	custAction[custIdx] = 0;
}

} // namespace

std::vector<std::vector<int>> generateFeasibleActions(const std::vector<int> &currentInv, const Instance &dat)
{
	std::vector<std::vector<int>> actionSpace;
	std::vector<int> custAction(static_cast<std::size_t>(dat.numCust), 0);
	generateActionsRecursive(currentInv[0], dat.numCar[0], 0, custAction, currentInv, dat, actionSpace);
	return actionSpace;
}

ViOutput valueIterationUndiscounted(
  const Instance &dat, const Costs &costs, const StateInfo &stateInf, int inst, const ViConfig &cfg)
{
	if (!stateInf.enumerated)
	{
		throw std::runtime_error("State space is too large for exact value iteration (not enumerated).");
	}

	const auto numStates = static_cast<std::size_t>(stateInf.stateSize);
	if (cfg.verbose)
	{
		std::cout << "Value Iteration (undiscounted): state size = " << numStates << '\n';
	}

	const std::string suffix =
	  "_" + std::to_string(dat.numCust) + "_" + std::to_string(dat.numCar[0]) + "_" + std::to_string(inst) + ".txt";
	if (cfg.save_outputs)
	{
		saveData("stateInv" + suffix, stateInf.stateInv);
	}

	const auto genStart = std::chrono::high_resolution_clock::now();

	std::vector<std::vector<double>> V(static_cast<std::size_t>(dat.numCust + 2), std::vector<double>(numStates, 0.0));
	std::vector<std::vector<int>> policy(numStates);
	std::vector<double> prevDelta(numStates, 0.0);

	std::vector<double> transportCosts(static_cast<std::size_t>(dat.numCust), 0.0);
	for (int j = 0; j < dat.numCust; ++j)
	{
		transportCosts[j] = costs.W + dat.dist[0][j + 1] * 2.0 * costs.w;
	}

	int iterNoChange = cfg.convergence_patience;
	for (int iter = 1; iter <= cfg.max_iterations; ++iter)
	{
		const auto iterStart = std::chrono::high_resolution_clock::now();
		double delta = 0.0;
		double deltaAvg = 0.0;

		// Backward pass over stochastic customer demand realizations.
		for (int j = dat.numCust - 1; j >= 0; --j)
		{
			const int nextIdx = (j + 3) % (dat.numCust + 2);
			for (std::size_t x = 0; x < numStates; ++x)
			{
				std::vector<int> currentInv = stateInf.stateInv[x];
				const int invCustJ = stateInf.stateInvCust[x][j];
				double newVal = 0.0;

				for (const auto &entry : stateInf.discreteMatrix[j + 1])
				{
					const int demand = static_cast<int>(entry[0]);
					const double prob = entry[1];
					const int raw = invCustJ - demand;
					const int lostSales = std::max(-raw, 0);
					const int newInv = raw + lostSales;

					currentInv[j + 1] = newInv;
					const auto xPrime = static_cast<std::size_t>(inventoryToState(currentInv, dat, stateInf));
					newVal += prob * (-costs.h * newInv - costs.ls * lostSales + V[nextIdx][xPrime]);
				}
				V[j + 2][x] = newVal;
			}
		}

		// Stochastic supply realization (V[1] = post-decision value).
		for (std::size_t x = 0; x < numStates; ++x)
		{
			std::vector<int> currentInv = stateInf.stateInv[x];
			const int invSupp = stateInf.stateInvSupp[x][0];
			double newVal = 0.0;

			for (const auto &entry : stateInf.discreteMatrix[0])
			{
				const int supply = static_cast<int>(entry[0]);
				const double prob = entry[1];
				const int raw = invSupp + supply;
				const int soldAmount = std::max(raw - dat.suppInvCap[0], 0);
				const int newInv = raw - soldAmount;

				currentInv[0] = newInv;
				const auto xPrime = static_cast<std::size_t>(inventoryToState(currentInv, dat, stateInf));
				newVal += prob * (V[2][xPrime] + costs.s * soldAmount - costs.hs * newInv);
			}
			V[1][x] = newVal;
		}

		// Action optimization (V[0] = pre-decision value).
		std::size_t policyChanges = 0;
		for (std::size_t x = 0; x < numStates; ++x)
		{
			const double previousValue = V[0][x];
			const std::vector<int> &currentInv = stateInf.stateInv[x];
			const auto actionSpace = generateFeasibleActions(currentInv, dat);

			double bestReward = -std::numeric_limits<double>::infinity();
			std::vector<int> bestPolicy;
			for (const auto &action : actionSpace)
			{
				std::vector<int> nextInv = currentInv;
				nextInv[0] -= action[0];
				double actionReward = costs.s * action[0];

				for (int j = 0; j < dat.numCust; ++j)
				{
					if (action[j + 1] > 0)
					{
						const int usedTrucks = static_cast<int>(std::ceil(static_cast<double>(action[j + 1]) / dat.carCap));
						actionReward -= usedTrucks * transportCosts[j];
						nextInv[j + 1] += action[j + 1];
						nextInv[0] -= action[j + 1];
					}
				}

				const auto xPrime = static_cast<std::size_t>(inventoryToState(nextInv, dat, stateInf));
				actionReward += V[1][xPrime];
				if (actionReward > bestReward)
				{
					bestReward = actionReward;
					bestPolicy = action;
				}
			}

			V[0][x] = bestReward;
			if (policy[x] != bestPolicy)
			{
				policyChanges++;
			}
			policy[x] = std::move(bestPolicy);

			const double currentChange = std::abs(previousValue - bestReward);
			const double spanDelta = std::abs(currentChange - prevDelta[x]);
			prevDelta[x] = currentChange;
			delta = std::max(delta, spanDelta);
			deltaAvg += spanDelta;
		}

		if (cfg.verbose)
		{
			const auto iterEnd = std::chrono::high_resolution_clock::now();
			const double iterSec = std::chrono::duration<double>(iterEnd - iterStart).count();
			const double totalMin = std::chrono::duration<double>(iterEnd - genStart).count() / 60.0;
			std::cout << "Iter " << iter << " (" << iterSec << "s, total " << totalMin << "m): " << policyChanges << "/"
			          << numStates << " policies changed, "
			          << "max_delta=" << delta << ", avg_delta=" << (deltaAvg / static_cast<double>(numStates)) << '\n';
		}

		if (cfg.save_outputs)
		{
			saveData("valuesPreV2und" + suffix, V[0]);
			saveData("valuesPostV2und" + suffix, V[1]);
			saveData("policiesV2und" + suffix, policy);
		}

		if (policyChanges == 0)
		{
			iterNoChange--;
			if (iterNoChange <= 0)
			{
				break;
			}
		}
		else
		{
			iterNoChange = cfg.convergence_patience;
		}

		if (delta < cfg.theta)
		{
			break;
		}
	}

	return {V[0], V[1], policy};
}

ViOutput valueIterationDiscounted(
  const Instance &dat, const Costs &costs, const StateInfo &stateInf, double discount, const ViConfig &cfg)
{
	if (!stateInf.enumerated)
	{
		throw std::runtime_error("State space is too large for exact value iteration (not enumerated).");
	}

	const auto numStates = static_cast<std::size_t>(stateInf.stateSize);
	std::vector<std::vector<double>> V(static_cast<std::size_t>(dat.numCust + 2), std::vector<double>(numStates, 0.0));
	std::vector<std::vector<int>> policy(numStates);

	std::vector<double> transportCosts(static_cast<std::size_t>(dat.numCust), 0.0);
	for (int j = 0; j < dat.numCust; ++j)
	{
		transportCosts[j] = costs.W + dat.dist[0][j + 1] * 2.0 * costs.w;
	}

	int iterNoChange = cfg.convergence_patience;
	for (int iter = 1; iter <= cfg.max_iterations; ++iter)
	{
		double delta = 0.0;

		for (int j = dat.numCust - 1; j >= 0; --j)
		{
			const int nextIdx = (j + 3) % (dat.numCust + 2);
			for (std::size_t x = 0; x < numStates; ++x)
			{
				std::vector<int> currentInv = stateInf.stateInv[x];
				const int invCustJ = stateInf.stateInvCust[x][j];
				double newVal = 0.0;

				for (const auto &entry : stateInf.discreteMatrix[j + 1])
				{
					const int demand = static_cast<int>(entry[0]);
					const double prob = entry[1];
					const int raw = invCustJ - demand;
					const int lostSales = std::max(-raw, 0);
					const int newInv = raw + lostSales;

					currentInv[j + 1] = newInv;
					const auto xPrime = static_cast<std::size_t>(inventoryToState(currentInv, dat, stateInf));
					const double future = (nextIdx == 0) ? discount * V[nextIdx][xPrime] : V[nextIdx][xPrime];
					newVal += prob * (-costs.h * newInv - costs.ls * lostSales + future);
				}
				V[j + 2][x] = newVal;
			}
		}

		for (std::size_t x = 0; x < numStates; ++x)
		{
			std::vector<int> currentInv = stateInf.stateInv[x];
			const int invSupp = stateInf.stateInvSupp[x][0];
			double newVal = 0.0;

			for (const auto &entry : stateInf.discreteMatrix[0])
			{
				const int supply = static_cast<int>(entry[0]);
				const double prob = entry[1];
				const int raw = invSupp + supply;
				const int soldAmount = std::max(raw - dat.suppInvCap[0], 0);
				const int newInv = raw - soldAmount;

				currentInv[0] = newInv;
				const auto xPrime = static_cast<std::size_t>(inventoryToState(currentInv, dat, stateInf));
				newVal += prob * (V[2][xPrime] + costs.s * soldAmount);
			}
			V[1][x] = newVal;
		}

		std::size_t policyChanges = 0;
		for (std::size_t x = 0; x < numStates; ++x)
		{
			const double previousValue = V[0][x];
			const std::vector<int> &currentInv = stateInf.stateInv[x];
			const auto actionSpace = generateFeasibleActions(currentInv, dat);

			double bestReward = -std::numeric_limits<double>::infinity();
			std::vector<int> bestPolicy;
			for (const auto &action : actionSpace)
			{
				std::vector<int> nextInv = currentInv;
				nextInv[0] -= action[0];
				double actionReward = costs.s * action[0];

				for (int j = 0; j < dat.numCust; ++j)
				{
					if (action[j + 1] > 0)
					{
						const int usedTrucks = static_cast<int>(std::ceil(static_cast<double>(action[j + 1]) / dat.carCap));
						actionReward -= usedTrucks * transportCosts[j];
						nextInv[j + 1] += action[j + 1];
						nextInv[0] -= action[j + 1];
					}
				}

				const auto xPrime = static_cast<std::size_t>(inventoryToState(nextInv, dat, stateInf));
				actionReward += V[1][xPrime];
				if (actionReward > bestReward)
				{
					bestReward = actionReward;
					bestPolicy = action;
				}
			}

			V[0][x] = bestReward;
			if (policy[x] != bestPolicy)
			{
				policyChanges++;
			}
			policy[x] = std::move(bestPolicy);
			delta = std::max(delta, std::abs(previousValue - bestReward));
		}

		if (cfg.verbose)
		{
			std::cout << "Iter " << iter << ": " << policyChanges << "/" << numStates << " policies changed, delta=" << delta
			          << '\n';
		}

		if (policyChanges == 0)
		{
			iterNoChange--;
			if (iterNoChange <= 0)
			{
				break;
			}
		}
		else
		{
			iterNoChange = cfg.convergence_patience;
		}
		if (delta < cfg.theta)
		{
			break;
		}
	}

	return {V[0], V[1], policy};
}

Results simulateValueIterationPolicy(const Instance &dat, const Costs &costs, const StateInfo &stateInf,
  std::mt19937 &gen, std::uniform_real_distribution<> &stdUnif, const std::vector<std::vector<int>> &policiesOpt,
  const SimConfig &simCfg)
{
	const int timePerStep = simCfg.periods_per_replication;
	const int reps = simCfg.replications;
	const int warmUp = std::min(simCfg.warmup_periods, std::max(0, timePerStep - 1));
	const double denom = static_cast<double>(timePerStep - warmUp);

	std::vector<double> rewardAvg(reps, 0.0);
	std::vector<double> transportAvg(reps, 0.0);
	std::vector<double> hsAvg(reps, 0.0);
	std::vector<double> hcAvg(reps, 0.0);
	std::vector<double> lostSAvg(reps, 0.0);
	std::vector<double> salesAvg(reps, 0.0);

	for (int e = 0; e < reps; ++e)
	{
		std::vector<int> currentInv(static_cast<std::size_t>(1 + dat.numCust), 0);
		currentInv[0] = static_cast<int>(std::round(dat.suppInvCap[0] / 2.0));
		for (int j = 0; j < dat.numCust; ++j)
		{
			currentInv[j + 1] = static_cast<int>(std::round(dat.custInvCap[j] / 2.0));
		}

		double rSum = 0.0, tSum = 0.0, hsSum = 0.0, hcSum = 0.0, lsSum = 0.0, sSum = 0.0;

		for (int t = 0; t < timePerStep; ++t)
		{
			const auto x = static_cast<std::size_t>(inventoryToState(currentInv, dat, stateInf));
			const std::vector<int> &action = policiesOpt[x];

			double reward = costs.s * action[0];
			double sales = costs.s * action[0];
			double transport = 0.0;
			currentInv[0] -= action[0];

			for (int j = 0; j < dat.numCust; ++j)
			{
				const int sent = action[j + 1];
				int temp = sent;
				const double tc = costs.W + dat.dist[0][j + 1] * 2.0 * costs.w;
				while (temp > 0)
				{
					reward -= tc;
					transport -= tc;
					temp -= dat.carCap;
				}
				currentInv[j + 1] += sent;
				currentInv[0] -= sent;
			}

			const int suppRealized = sampleDiscrete(stateInf.discreteMatrix[0], gen, stdUnif);
			currentInv[0] += suppRealized;
			const int forcedSale = std::max(currentInv[0] - dat.suppInvCap[0], 0);
			reward += costs.s * forcedSale;
			sales += costs.s * forcedSale;
			currentInv[0] = std::min(currentInv[0], dat.suppInvCap[0]);
			const double hs = -costs.hs * currentInv[0];
			reward += hs;

			double hc = 0.0;
			double ls = 0.0;
			for (int j = 0; j < dat.numCust; ++j)
			{
				const int dem = sampleDiscrete(stateInf.discreteMatrix[1 + j], gen, stdUnif);
				currentInv[j + 1] -= dem;
				const int lost = std::max(-currentInv[j + 1], 0);
				ls -= costs.ls * lost;
				reward -= costs.ls * lost;
				currentInv[j + 1] = std::max(currentInv[j + 1], 0);
				hc -= costs.h * currentInv[j + 1];
				reward -= costs.h * currentInv[j + 1];
			}

			if (t >= warmUp)
			{
				rSum += reward;
				tSum += transport;
				hsSum += hs;
				hcSum += hc;
				lsSum += ls;
				sSum += sales;
			}
		}

		rewardAvg[e] = rSum / denom;
		transportAvg[e] = tSum / denom;
		hsAvg[e] = hsSum / denom;
		hcAvg[e] = hcSum / denom;
		lostSAvg[e] = lsSum / denom;
		salesAvg[e] = sSum / denom;
	}

	Results res(vectorAverage(rewardAvg), vectorAverage(transportAvg), vectorAverage(hsAvg), vectorAverage(hcAvg),
	  vectorAverage(lostSAvg), vectorAverage(salesAvg));

	if (simCfg.verbose)
	{
		std::cout << "VI Policy average reward: " << res.average << " "
		          << "(t=" << res.taverage << ", hs=" << res.hsaverage << ", hc=" << res.hcaverage
		          << ", ls=" << res.lsaverage << ", s=" << res.saverage << ")\n";
	}
	return res;
}

} // namespace crl_dirp
