// Power-of-Two (PO2) cyclic delivery benchmark (Section 5.2, Eqs. (25)-(28)).
// Computes optimal order-up-to costs per power-of-two cycle via DP, selects cycles
// with a binary MIP under fleet capacity, then staggers visits across vehicles.

#include "crl_dirp/benchmarks/power_of_two.hpp"
#include "crl_dirp/core/distributions.hpp"
#include "crl_dirp/core/io_utils.hpp"

#include "gurobi_c++.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace crl_dirp
{

namespace
{

// Backward DP computing expected holding + lost-sales cost for cycles t = 1..maxT.
std::vector<std::vector<std::vector<double>>> precomputeExpectedCostsPo2(
  const Instance &dat, const Costs &costs, const StateInfo &stateInf, int maxT)
{
	std::vector<double> transportCosts(static_cast<std::size_t>(dat.numCust), 0.0);
	for (int j = 0; j < dat.numCust; ++j)
	{
		transportCosts[j] = costs.W + dat.dist[0][j + 1] * 2.0 * costs.w;
	}

	std::vector<std::vector<std::vector<double>>> o;
	std::vector<std::vector<int>> invTarget;

	for (int t = 1; t <= maxT; ++t)
	{
		std::vector<std::vector<double>> oInner(static_cast<std::size_t>(dat.numCust));
		std::vector<int> invTargetInner(static_cast<std::size_t>(dat.numCust), 0);

		for (int j = 0; j < dat.numCust; ++j)
		{
			oInner[j].assign(static_cast<std::size_t>(dat.custInvCap[j] + 1), 0.0);
			for (std::size_t x = 0; x < oInner[j].size(); ++x)
			{
				double totCost = 0.0;
				for (const auto &entry : stateInf.discreteMatrix[j + 1])
				{
					const int dem = static_cast<int>(entry[0]);
					const double prob = entry[1];
					const int postInv = static_cast<int>(x) - dem;
					totCost += prob * costs.h * std::max(postInv, 0);
					totCost += prob * costs.ls * std::max(-postInv, 0);
					if (t > 1)
					{
						totCost += prob * o[t - 2][j][std::max(postInv, 0)];
					}
				}
				oInner[j][x] = totCost;
			}
			const auto it = std::min_element(oInner[j].begin(), oInner[j].end());
			invTargetInner[j] = static_cast<int>(std::distance(oInner[j].begin(), it));
		}

		o.push_back(std::move(oInner));
		invTarget.push_back(std::move(invTargetInner));
	}

	const int numLevels = static_cast<int>(std::log2(maxT)) + 1;
	std::vector<std::vector<std::vector<double>>> ret(static_cast<std::size_t>(dat.numCust),
	  std::vector<std::vector<double>>(static_cast<std::size_t>(numLevels), std::vector<double>(2, 0.0)));

	int count = 0;
	for (int t = 1; t <= maxT; t *= 2, ++count)
	{
		for (int j = 0; j < dat.numCust; ++j)
		{
			const int target = invTarget[t - 1][j];
			ret[j][count][0] = static_cast<double>(target);
			ret[j][count][1] = (o[t - 1][j][target] + transportCosts[j]) / static_cast<double>(t);
		}
	}
	return ret;
}

Results simulatePo2(const Instance &dat, const Costs &costs, const StateInfo &stateInf, std::mt19937 &gen,
  std::uniform_real_distribution<> &stdUnif, const std::vector<std::vector<int>> &cyclicSchedule,
  const std::vector<int> &invTargetOpt, const Po2Config &cfg)
{
	const int reps = cfg.sim_replications;
	const int timePerStep = cfg.sim_total_periods / reps;
	const int warmUp = std::min(cfg.sim_warmup, std::max(0, timePerStep - 1));
	const double denom = static_cast<double>(timePerStep - warmUp);
	const int weekSize = static_cast<int>(cyclicSchedule[0].size());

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
		int day = -1;

		for (int t = 0; t < timePerStep; ++t)
		{
			day = (day + 1) % weekSize;
			std::vector<int> action(static_cast<std::size_t>(dat.numCust + 2), 0);
			int totalPlanned = 0;

			for (int j = 0; j < dat.numCust; ++j)
			{
				if (cyclicSchedule[j][day] == 1)
				{
					int qty = std::max(invTargetOpt[j] - currentInv[j + 1], 0);
					qty = std::min(qty, currentInv[0] - totalPlanned);
					qty = std::min(qty, dat.carCap);
					action[j + 1] = qty;
					totalPlanned += qty;
				}
			}

			double reward = 0.0, transport = 0.0;
			for (int j = 0; j < dat.numCust; ++j)
			{
				int temp = action[j + 1];
				const double tc = costs.W + dat.dist[0][j + 1] * 2.0 * costs.w;
				while (temp > 0)
				{
					reward -= tc;
					transport -= tc;
					temp -= dat.carCap;
				}
				currentInv[j + 1] += action[j + 1];
				currentInv[0] -= action[j + 1];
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

	Results res(vectorAverage(rewardAvg), vectorAverage(transportAvg), vectorAverage(hsAvg), vectorAverage(hcAvg),
	  vectorAverage(lostSAvg), vectorAverage(salesAvg));

	if (cfg.verbose)
	{
		std::cout << "PO2 average reward: " << res.average << " (t=" << res.taverage << ", hs=" << res.hsaverage
		          << ", hc=" << res.hcaverage << ", ls=" << res.lsaverage << ", s=" << res.saverage << ")\n";
	}
	return res;
}

} // namespace

std::tuple<Results, double, double> runPowerOfTwo(const Instance &dat, const Costs &costs, const StateInfo &stateInf,
  std::mt19937 &gen, std::uniform_real_distribution<> &stdUnif, const Po2Config &cfg)
{
	const auto start = std::chrono::high_resolution_clock::now();
	const auto invData = precomputeExpectedCostsPo2(dat, costs, stateInf, cfg.max_period);

	try
	{
		GRBEnv env(true);
		env.set(GRB_IntParam_OutputFlag, 0);
		env.start();
		GRBModel model(env);

		const int dim2 = static_cast<int>(std::log2(cfg.max_period)) + 1;
		std::vector<std::vector<GRBVar>> x(
		  static_cast<std::size_t>(dat.numCust), std::vector<GRBVar>(static_cast<std::size_t>(dim2)));
		for (int j = 0; j < dat.numCust; ++j)
		{
			for (int t = 0; t < dim2; ++t)
			{
				x[j][t] =
				  model.addVar(0.0, 1.0, invData[j][t][1], GRB_BINARY, "x" + std::to_string(j) + "_" + std::to_string(t));
			}
		}

		for (int j = 0; j < dat.numCust; ++j)
		{
			GRBLinExpr expr = 0;
			for (int t = 0; t < dim2; ++t)
			{
				expr += x[j][t];
			}
			model.addConstr(expr == 1.0);
		}

		GRBLinExpr fleetExpr = 0;
		for (int j = 0; j < dat.numCust; ++j)
		{
			for (int t = 0; t < dim2; ++t)
			{
				fleetExpr += x[j][t] * (1.0 / std::pow(2.0, t));
			}
		}
		model.addConstr(fleetExpr <= dat.numCar[0]);

		model.optimize();
		if (model.get(GRB_IntAttr_Status) != GRB_OPTIMAL)
		{
			throw std::runtime_error("PO2 MIP did not reach optimality.");
		}

		std::vector<int> periods(static_cast<std::size_t>(dat.numCust), 1);
		for (int j = 0; j < dat.numCust; ++j)
		{
			for (int t = 0; t < dim2; ++t)
			{
				if (x[j][t].get(GRB_DoubleAttr_X) >= 0.5)
				{
					periods[j] = static_cast<int>(std::pow(2.0, t));
					break;
				}
			}
		}

		const double obj = model.get(GRB_DoubleAttr_ObjVal);
		const int weekSize = *std::max_element(periods.begin(), periods.end());
		std::vector<std::vector<int>> cyclicSchedule(
		  static_cast<std::size_t>(dat.numCust), std::vector<int>(static_cast<std::size_t>(weekSize), 0));

		// Assign customers to vehicles so sum of frequencies per vehicle <= 1.
		std::vector<double> carFrac(static_cast<std::size_t>(dat.numCar[0]), 0.0);
		std::vector<int> custCar(static_cast<std::size_t>(dat.numCust), -1);
		for (int j = 0; j < dat.numCust; ++j)
		{
			const double frac = 1.0 / static_cast<double>(periods[j]);
			for (int k = 0; k < dat.numCar[0]; ++k)
			{
				if (carFrac[k] + frac <= 1.0 + 1e-9)
				{
					carFrac[k] += frac;
					custCar[j] = k;
					break;
				}
			}
		}

		// Stagger cyclic visit days within each vehicle's schedule.
		std::vector<int> carAssigned(static_cast<std::size_t>(dat.numCust), 0);
		for (int k = 0; k < dat.numCar[0]; ++k)
		{
			std::vector<int> currCarSchedule(static_cast<std::size_t>(weekSize), 0);
			while (true)
			{
				int nextCust = -1;
				int minPeriod = std::numeric_limits<int>::max();
				for (int j = 0; j < dat.numCust; ++j)
				{
					if (custCar[j] == k && carAssigned[j] == 0 && periods[j] < minPeriod)
					{
						minPeriod = periods[j];
						nextCust = j;
					}
				}
				if (nextCust < 0)
				{
					break;
				}
				carAssigned[nextCust] = 1;

				for (int startDay = 0; startDay < weekSize; ++startDay)
				{
					bool fits = true;
					for (int t = 0; t < weekSize; t += periods[nextCust])
					{
						if (currCarSchedule[(t + startDay) % weekSize] == 1)
						{
							fits = false;
							break;
						}
					}
					if (fits)
					{
						for (int t = 0; t < weekSize; t += periods[nextCust])
						{
							const int d = (t + startDay) % weekSize;
							currCarSchedule[d] = 1;
							cyclicSchedule[nextCust][d] = 1;
						}
						break;
					}
				}
			}
		}

		std::vector<int> invTargetOpt(static_cast<std::size_t>(dat.numCust), 0);
		for (int j = 0; j < dat.numCust; ++j)
		{
			const int idx = static_cast<int>(std::log2(periods[j]));
			invTargetOpt[j] = static_cast<int>(invData[j][idx][0]);
		}

		const double trainSec = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - start).count();
		if (cfg.verbose)
		{
			printMatrix("PO2 cyclic schedule", cyclicSchedule);
		}

		const auto simStart = std::chrono::high_resolution_clock::now();
		Results res = simulatePo2(dat, costs, stateInf, gen, stdUnif, cyclicSchedule, invTargetOpt, cfg);
		const double simSec = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - simStart).count();
		res.solTime = trainSec;
		return {res, obj, simSec};
	}
	catch (const GRBException &e)
	{
		throw std::runtime_error("Gurobi error (" + std::to_string(e.getErrorCode()) + "): " + e.getMessage());
	}
}

} // namespace crl_dirp
