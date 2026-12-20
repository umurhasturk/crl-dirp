// Monte Carlo policy evaluators for CRL (Section 4) and Lookahead-based CRL / LCRL
// (Section 4.1). Positive average reward denotes sales revenue minus total costs.

#include "crl_dirp/crl/evaluator.hpp"
#include "crl_dirp/core/distributions.hpp"
#include "crl_dirp/core/io_utils.hpp"
#include "crl_dirp/crl/mip_models.hpp"
#include "crl_dirp/crl/vfa.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <numeric>

namespace crl_dirp
{

Results evaluateCrl(const Instance &dat, const Costs &costs, const StateInfo &stateInf, std::mt19937 &gen,
  std::uniform_real_distribution<> &stdUnif, int inst, const std::optional<VfaWeights> &weights,
  const SimConfig &simCfg)
{
	const auto start = std::chrono::high_resolution_clock::now();

	VfaWeights V = weights.has_value() ? weights.value() : loadWeights("", dat.numCust, dat.numCar[0], inst);

	GRBEnv env(true);
	env.set(GRB_IntParam_OutputFlag, 0);
	env.set(GRB_IntParam_Threads, 1);
	env.start();
	GRBModel model = createCrlMip(env, std::vector<int>(dat.invCap.size(), 0), dat, costs);

	const int timePerStep = simCfg.periods_per_replication;
	const int reps = simCfg.replications;
	const int warmUp = std::min(simCfg.warmup_periods, std::max(0, timePerStep - 1));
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
		const int logInterval = std::max(1, timePerStep / 20);

		for (int t = 0; t < timePerStep; ++t)
		{
			const std::vector<int> action = selectBestAction(model, currentInv, dat, costs, V);

			double reward = costs.s * action[0];
			double sales = costs.s * action[0];
			double transport = 0.0;
			currentInv[0] -= action[0];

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
			reward += costs.s * forcedSale;
			sales += costs.s * forcedSale;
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

			if (simCfg.verbose && t > warmUp && (t % logInterval == 0))
			{
				const double n = static_cast<double>(t - warmUp + 1);
				std::cout << "At t=" << t << ", avg reward=" << (rSum / n) << '\n';
			}
		}

		rewardAvg[e] = rSum / denom;
		transportAvg[e] = tSum / denom;
		hsAvg[e] = hsSum / denom;
		hcAvg[e] = hcSum / denom;
		lostSAvg[e] = lsSum / denom;
		salesAvg[e] = sSum / denom;
	}

	const double elapsed = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - start).count();
	Results res(vectorAverage(rewardAvg), vectorAverage(transportAvg), vectorAverage(hsAvg), vectorAverage(hcAvg),
	  vectorAverage(lostSAvg), vectorAverage(salesAvg), elapsed);

	if (simCfg.verbose)
	{
		std::cout << "CRL average reward: " << res.average << " (t=" << res.taverage << ", hs=" << res.hsaverage
		          << ", hc=" << res.hcaverage << ", ls=" << res.lsaverage << ", s=" << res.saverage << ")\n";
	}
	return res;
}

Results evaluateLcrl(const Instance &dat, const Costs &costs, const StateInfo &stateInf, std::mt19937 &gen,
  std::uniform_real_distribution<> &stdUnif, int inst, const std::optional<VfaWeights> &weights, const LcrlConfig &cfg)
{
	const auto start = std::chrono::high_resolution_clock::now();

	VfaWeights V = weights.has_value() ? weights.value() : loadWeights("1", dat.numCust, dat.numCar[0], inst);

	GRBEnv env(true);
	env.set(GRB_IntParam_OutputFlag, 0);
	if (cfg.gurobi_threads > 0)
	{
		env.set(GRB_IntParam_Threads, cfg.gurobi_threads);
	}
	env.start();

	const int timePerStep = cfg.sim.periods_per_replication;
	const int reps = cfg.sim.replications;
	const int warmUp = std::min(cfg.sim.warmup_periods, std::max(0, timePerStep - 1));
	const double denom = static_cast<double>(timePerStep - warmUp);

	std::vector<double> rewardAvg(reps, 0.0), transportAvg(reps, 0.0), hsAvg(reps, 0.0);
	std::vector<double> hcAvg(reps, 0.0), lostSAvg(reps, 0.0), salesAvg(reps, 0.0);

	for (int e = 0; e < reps; ++e)
	{
		std::vector<double> currentInv(static_cast<std::size_t>(1 + dat.numCust), 0.0);
		currentInv[0] = std::round(dat.suppInvCap[0] / 2.0);
		for (int j = 0; j < dat.numCust; ++j)
		{
			currentInv[j + 1] = std::round(dat.custInvCap[j] / 2.0);
		}

		double rSum = 0.0, tSum = 0.0, hsSum = 0.0, hcSum = 0.0, lsSum = 0.0, sSum = 0.0;

		for (int t = 0; t < timePerStep; ++t)
		{
			const std::vector<double> action = bestActionRollout(env, currentInv, dat, costs, stateInf, gen, stdUnif, V,
			  cfg.t_roll, cfg.scenarios, cfg.mip_gap, cfg.time_limit_sec);

			double reward = costs.s * action[0];
			double sales = costs.s * action[0];
			double transport = 0.0;
			currentInv[0] -= action[0];

			for (int j = 0; j < dat.numCust; ++j)
			{
				double temp = action[j + 1];
				const double tc = costs.W + dat.dist[0][j + 1] * 2.0 * costs.w;
				while (temp > 0.0)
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
			const double forcedSale = std::max(currentInv[0] - dat.suppInvCap[0], 0.0);
			reward += costs.s * forcedSale;
			sales += costs.s * forcedSale;
			currentInv[0] = std::min(currentInv[0], static_cast<double>(dat.suppInvCap[0]));
			const double hs = -costs.hs * currentInv[0];
			reward += hs;

			double hc = 0.0, ls = 0.0;
			for (int j = 0; j < dat.numCust; ++j)
			{
				const int dem = sampleDiscrete(stateInf.discreteMatrix[1 + j], gen, stdUnif);
				currentInv[j + 1] -= dem;
				const double lost = std::max(-currentInv[j + 1], 0.0);
				ls -= costs.ls * lost;
				reward -= costs.ls * lost;
				currentInv[j + 1] = std::max(currentInv[j + 1], 0.0);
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

			if (cfg.sim.verbose && t > warmUp && (t % 50 == 0))
			{
				const double n = static_cast<double>(t - warmUp + 1);
				std::cout << "LCRL t=" << t << "/" << timePerStep << ", avg reward=" << (rSum / n) << '\n';
			}
		}

		rewardAvg[e] = rSum / denom;
		transportAvg[e] = tSum / denom;
		hsAvg[e] = hsSum / denom;
		hcAvg[e] = hcSum / denom;
		lostSAvg[e] = lsSum / denom;
		salesAvg[e] = sSum / denom;
	}

	const double elapsed = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - start).count();
	Results res(vectorAverage(rewardAvg), vectorAverage(transportAvg), vectorAverage(hsAvg), vectorAverage(hcAvg),
	  vectorAverage(lostSAvg), vectorAverage(salesAvg), elapsed);

	if (cfg.sim.verbose)
	{
		std::cout << "LCRL average reward: " << res.average << " (t=" << res.taverage << ", hs=" << res.hsaverage
		          << ", hc=" << res.hcaverage << ", ls=" << res.lsaverage << ", s=" << res.saverage << ")\n";
	}
	return res;
}

} // namespace crl_dirp
