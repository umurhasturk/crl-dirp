// (s, S)-policy benchmark heuristic (Section 5.1, Algorithm 2).
// Precomputes single-customer (s, S) costs via simulation, then sweeps an aggregate
// fleet-utilization MIP (Eqs. (21)-(24)) to select joint replenishment policies.

#include "crl_dirp/benchmarks/ss_policy.hpp"
#include "crl_dirp/core/distributions.hpp"
#include "crl_dirp/core/io_utils.hpp"

#include "gurobi_c++.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace crl_dirp
{

namespace
{

std::vector<int> getRandomPermutation(int numCust, std::mt19937 &gen)
{
	std::vector<int> perm(static_cast<std::size_t>(numCust));
	std::iota(perm.begin(), perm.end(), 0);
	std::shuffle(perm.begin(), perm.end(), gen);
	return perm;
}

std::tuple<std::vector<std::vector<int>>, std::vector<double>, std::vector<std::vector<std::vector<double>>>, double>
precomputeSs(const Instance &dat, const Costs &costs, const StateInfo &stateInf, std::mt19937 &gen,
  std::uniform_real_distribution<> &stdUnif, const SsConfig &cfg)
{
	const int reps = cfg.precompute_replications;
	const int timePerStep = cfg.precompute_total_periods / reps;
	const int warmUp = std::min(cfg.precompute_warmup, std::max(0, timePerStep - 1));
	const double denom = static_cast<double>(timePerStep - warmUp);

	std::vector<std::vector<int>> bestsS(static_cast<std::size_t>(dat.numCust));
	std::vector<double> bestCosts(static_cast<std::size_t>(dat.numCust), -std::numeric_limits<double>::infinity());
	std::vector<double> carAvgS(static_cast<std::size_t>(dat.numCust), 0.0);
	std::vector<std::vector<std::vector<double>>> sSData(static_cast<std::size_t>(dat.numCust));

	for (int j = 0; j < dat.numCust; ++j)
	{
		const double transportCost = costs.W + dat.dist[0][j + 1] * 2.0 * costs.w;

		for (int s = 0; s <= dat.custInvCap[j] - 1; ++s)
		{
			for (int S = s + 1; S <= dat.custInvCap[j]; ++S)
			{
				std::vector<double> rewardAvg(reps, 0.0);
				std::vector<double> truckAvg(reps, 0.0);

				for (int e = 0; e < reps; ++e)
				{
					int currentInv = static_cast<int>(std::round(dat.custInvCap[j] / 2.0));
					double rSum = 0.0;
					double truckSum = 0.0;

					for (int t = 0; t < timePerStep; ++t)
					{
						double reward = 0.0;
						double trucks = 0.0;

						if (currentInv <= s)
						{
							int action = std::min(S - currentInv, dat.numCar[0] * dat.carCap);
							int temp = action;
							while (temp > 0)
							{
								reward -= transportCost;
								temp -= dat.carCap;
								trucks += 1.0;
							}
							currentInv += action;
						}

						const int dem = sampleDiscrete(stateInf.discreteMatrix[1 + j], gen, stdUnif);
						currentInv -= dem;
						reward -= costs.ls * std::max(-currentInv, 0);
						currentInv = std::max(currentInv, 0);
						reward -= costs.h * currentInv;

						if (t >= warmUp)
						{
							rSum += reward;
							truckSum += trucks;
						}
					}

					rewardAvg[e] = rSum / denom;
					truckAvg[e] = truckSum / denom;
				}

				const double avgReward = vectorAverage(rewardAvg);
				const double avgTrucks = vectorAverage(truckAvg);

				if (avgReward > bestCosts[j])
				{
					bestCosts[j] = avgReward;
					bestsS[j] = {s, S};
					carAvgS[j] = avgTrucks;
				}
				sSData[j].push_back({static_cast<double>(s), static_cast<double>(S), avgReward, avgTrucks});
			}
		}

		if (cfg.verbose)
		{
			std::cout << "Best (s,S) for customer " << j << ": (" << bestsS[j][0] << ", " << bestsS[j][1]
			          << "), avg trucks = " << carAvgS[j] << '\n';
		}
	}

	const double carAvg = std::accumulate(carAvgS.begin(), carAvgS.end(), 0.0);
	return {bestsS, bestCosts, sSData, carAvg};
}

Results simulateSs(const Instance &dat, const Costs &costs, const StateInfo &stateInf, std::mt19937 &gen,
  std::uniform_real_distribution<> &stdUnif, const std::vector<std::vector<int>> &bestsS, const SsConfig &cfg)
{
	const int reps = cfg.sim_replications;
	const int timePerStep = cfg.sim_total_periods / reps;
	const int warmUp = std::min(cfg.sim_warmup, std::max(0, timePerStep - 1));
	const double denom = static_cast<double>(timePerStep - warmUp);

	std::vector<double> rewardAvg(reps, 0.0), transportAvg(reps, 0.0), hsAvg(reps, 0.0);
	std::vector<double> hcAvg(reps, 0.0), lostSAvg(reps, 0.0), salesAvg(reps, 0.0);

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
			const auto order = getRandomPermutation(dat.numCust, gen);
			int usedTrucks = 0;
			double reward = 0.0, transport = 0.0;

			for (int k = 0; k < dat.numCust; ++k)
			{
				const int j = order[k];
				if (currentInv[j + 1] <= bestsS[j][0] && usedTrucks < dat.numCar[0])
				{
					int action = bestsS[j][1] - currentInv[j + 1];
					action = std::min(action, (dat.numCar[0] - usedTrucks) * dat.carCap);
					action = std::min(action, currentInv[0]);

					int temp = action;
					const double tc = costs.W + dat.dist[0][j + 1] * 2.0 * costs.w;
					while (temp > 0)
					{
						reward -= tc;
						transport -= tc;
						temp -= dat.carCap;
						usedTrucks++;
					}
					currentInv[j + 1] += action;
					currentInv[0] -= action;
				}
			}

			const int suppRealized = sampleDiscrete(stateInf.discreteMatrix[0], gen, stdUnif);
			currentInv[0] += suppRealized;
			const int forcedSale = std::max(currentInv[0] - dat.suppInvCap[0], 0);
			const double sales = costs.s * forcedSale;
			reward += sales;
			currentInv[0] = std::min(currentInv[0], dat.suppInvCap[0]);
			const double hs = -costs.hs * currentInv[0];
			reward += hs;

			double hc = 0.0, ls = 0.0;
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

	return Results(vectorAverage(rewardAvg), vectorAverage(transportAvg), vectorAverage(hsAvg), vectorAverage(hcAvg),
	  vectorAverage(lostSAvg), vectorAverage(salesAvg));
}

// Select one (s, S) pair per customer subject to average fleet-utilization target (Eqs. (21)-(24)).
std::vector<std::vector<int>> solveSsMip(
  const Instance &dat, const std::vector<std::vector<std::vector<double>>> &sSData, double targetAvg, bool verbose)
{
	try
	{
		GRBEnv env(true);
		env.set(GRB_IntParam_OutputFlag, 0);
		env.start();
		GRBModel model(env);

		std::vector<std::vector<GRBVar>> b(static_cast<std::size_t>(dat.numCust));
		for (int j = 0; j < dat.numCust; ++j)
		{
			b[j].resize(sSData[j].size());
			for (std::size_t k = 0; k < sSData[j].size(); ++k)
			{
				b[j][k] =
				  model.addVar(0.0, 1.0, -sSData[j][k][2], GRB_BINARY, "b" + std::to_string(j) + "_" + std::to_string(k));
			}
		}

		for (int j = 0; j < dat.numCust; ++j)
		{
			GRBLinExpr expr = 0;
			for (std::size_t k = 0; k < b[j].size(); ++k)
			{
				expr += b[j][k];
			}
			model.addConstr(expr == 1.0);
		}

		GRBLinExpr fleetExpr = 0;
		for (int j = 0; j < dat.numCust; ++j)
		{
			for (std::size_t k = 0; k < b[j].size(); ++k)
			{
				fleetExpr += b[j][k] * sSData[j][k][3];
			}
		}
		model.addConstr(fleetExpr <= targetAvg);

		model.optimize();
		if (model.get(GRB_IntAttr_Status) != GRB_OPTIMAL)
		{
			return {};
		}

		std::vector<std::vector<int>> optsS(static_cast<std::size_t>(dat.numCust));
		for (int j = 0; j < dat.numCust; ++j)
		{
			for (std::size_t k = 0; k < b[j].size(); ++k)
			{
				if (b[j][k].get(GRB_DoubleAttr_X) >= 0.9)
				{
					optsS[j] = {static_cast<int>(sSData[j][k][0]), static_cast<int>(sSData[j][k][1])};
					if (verbose)
					{
						std::cout << "Selected (s,S) for customer " << j << ": (" << optsS[j][0] << ", " << optsS[j][1] << ")\n";
					}
					break;
				}
			}
		}
		return optsS;
	}
	catch (const GRBException &e)
	{
		throw std::runtime_error("Gurobi error (" + std::to_string(e.getErrorCode()) + "): " + e.getMessage());
	}
}

} // namespace

std::tuple<Results, double, double> runSsPolicy(const Instance &dat, const Costs &costs, const StateInfo &stateInf,
  std::mt19937 &gen, std::uniform_real_distribution<> &stdUnif, const SsConfig &cfg)
{
	auto start = std::chrono::high_resolution_clock::now();
	auto [bestsS, bestCosts, sSData, carAvg] = precomputeSs(dat, costs, stateInf, gen, stdUnif, cfg);
	double timeSec = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - start).count();

	const double increment = -static_cast<double>(dat.numCar[0]) / 100.0;
	double currIncr = increment;
	int numItr = cfg.no_improve_patience;
	double currentBest = -std::numeric_limits<double>::infinity();
	Results rBest;
	int simCounter = 0;
	double simTimeTot = 0.0;

	for (double targ = carAvg; numItr > 0; targ += currIncr)
	{
		if (cfg.verbose)
		{
			std::cout << "Testing avg trucks target = " << targ << '\n';
		}
		auto mipStart = std::chrono::high_resolution_clock::now();
		const auto optsS = solveSsMip(dat, sSData, targ, cfg.verbose);
		timeSec += std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - mipStart).count();

		if (optsS.empty())
		{
			break;
		}

		auto simStart = std::chrono::high_resolution_clock::now();
		const Results r = simulateSs(dat, costs, stateInf, gen, stdUnif, optsS, cfg);
		simTimeTot += std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - simStart).count();
		simCounter++;

		if (r.average > currentBest)
		{
			currentBest = r.average;
			rBest = r;
			numItr = cfg.no_improve_patience;
			currIncr *= 1.1;
		}
		else
		{
			numItr--;
			currIncr = increment;
		}
	}

	const double ssLB = std::accumulate(bestCosts.begin(), bestCosts.end(), 0.0);
	rBest.solTime = timeSec;
	const double avgSimTime = simCounter > 0 ? (simTimeTot / simCounter) : 0.0;
	return {rBest, ssLB, avgSimTime};
}

} // namespace crl_dirp
