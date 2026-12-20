#include "crl_dirp/benchmarks/value_iteration.hpp"
#include "crl_dirp/core/action_utils.hpp"
#include "crl_dirp/core/costs.hpp"
#include "crl_dirp/core/distributions.hpp"
#include "crl_dirp/core/instance.hpp"
#include "crl_dirp/core/io_utils.hpp"
#include "crl_dirp/core/state_info.hpp"
#include "crl_dirp/core/vfa_weights.hpp"

#ifdef CRL_HAS_PPO
#include "crl_dirp/benchmarks/ppo_drl.hpp"
#endif

#include <cassert>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace crl_dirp;

namespace
{

void require(bool cond, const std::string &msg)
{
	if (!cond)
	{
		throw std::runtime_error("TEST FAILED: " + msg);
	}
}

void testInstanceGeneration()
{
	std::uniform_real_distribution<> unif(0.0, 1.0);

	for (InstancePreset preset :
	  {InstancePreset::Standard, InstancePreset::Kaynov, InstancePreset::KaynovSmall, InstancePreset::Toy})
	{
		std::mt19937 gen1(42);
		std::mt19937 gen2(42);
		const Instance a = generateInstance(preset, 1, 3, {2}, gen1, unif, false);
		const Instance b = generateInstance(preset, 1, 3, {2}, gen2, unif, false);

		require(a.carCap > 0, "carCap must be positive");
		require(a.suppInvCap[0] > 0, "supplier capacity must be positive");
		require(a.invCap.size() == 4, "invCap size mismatch");
		require(a.dist.size() == 4 && a.dist[0].size() == 4, "dist matrix shape mismatch");
		require(a.expDem == b.expDem && a.expSupp == b.expSupp, "seed reproducibility failed");

		for (std::size_t i = 0; i < a.dist.size(); ++i)
		{
			require(std::abs(a.dist[i][i]) < 1e-12, "diagonal distance must be zero");
			for (std::size_t j = 0; j < a.dist.size(); ++j)
			{
				require(std::abs(a.dist[i][j] - a.dist[j][i]) < 1e-12, "distance matrix must be symmetric");
			}
		}
	}
	std::cout << "[PASS] testInstanceGeneration\n";
}

void testDistributions()
{
	std::mt19937 gen(7);
	std::uniform_real_distribution<> unif(0.0, 1.0);
	const Instance dat = generateInstance(InstancePreset::Kaynov, 1, 3, {2}, gen, unif, false);
	const auto matrix = normToDiscrete(dat, 1);

	require(matrix.size() == 4, "discreteMatrix must hold 1 supplier + 3 customers");
	for (const auto &dist : matrix)
	{
		double sum = 0.0;
		for (const auto &row : dist)
		{
			require(row.size() == 2, "distribution row must be {value, prob}");
			require(row[1] >= -1e-12, "probabilities must be non-negative");
			sum += row[1];
		}
		require(std::abs(sum - 1.0) < 1e-9, "probabilities must sum to 1.0");
	}
	std::cout << "[PASS] testDistributions\n";
}

void testStateInfoBijectionAndOverflowSafety()
{
	std::mt19937 gen(3);
	std::uniform_real_distribution<> unif(0.0, 1.0);

	// Small instance: exact bijection
	const Instance small = generateInstance(InstancePreset::KaynovSmall, 1, 2, {1}, gen, unif, false);
	const StateInfo smallInfo(1, small);
	require(smallInfo.enumerated, "small instance should be enumerated");
	for (std::uint64_t x = 0; x < smallInfo.stateSize; ++x)
	{
		const std::uint64_t mapped = inventoryToState(smallInfo.stateInv[static_cast<std::size_t>(x)], small, smallInfo);
		require(mapped == x, "inventoryToState bijection violated");
	}

	// Large instance: must NOT overflow signed int or enumerate
	const Instance large = generateInstance(InstancePreset::Standard, 1, 15, {6}, gen, unif, false);
	const StateInfo largeInfo(1, large);
	require(!largeInfo.enumerated, "large instance must skip explicit enumeration");
	require(largeInfo.stateSize > 1'000'000ULL, "large instance stateSize must exceed threshold");
	std::cout << "[PASS] testStateInfoBijectionAndOverflowSafety\n";
}

void testRandomActionFeasibility()
{
	std::mt19937 gen(11);
	std::uniform_real_distribution<> unif(0.0, 1.0);
	const Instance dat = generateInstance(InstancePreset::Standard, 1, 5, {3}, gen, unif, false);
	const Costs costs = Costs::paperDefault();

	for (int trial = 0; trial < 200; ++trial)
	{
		std::vector<int> inv(static_cast<std::size_t>(1 + dat.numCust), 0);
		inv[0] = std::uniform_int_distribution<int>{0, dat.suppInvCap[0]}(gen);
		for (int j = 0; j < dat.numCust; ++j)
		{
			inv[j + 1] = std::uniform_int_distribution<int>{0, dat.custInvCap[j]}(gen);
		}

		const std::vector<int> action = randomAction(inv, dat, gen);
		require(action.size() == static_cast<std::size_t>(dat.numCust + 2), "action size mismatch");

		int totalSentOrSold = 0;
		for (int a = 0; a <= dat.numCust; ++a)
		{
			require(action[a] >= 0, "negative action component");
			totalSentOrSold += action[a];
		}
		require(action[dat.numCust + 1] >= 0, "negative keep action");
		require(totalSentOrSold + action[dat.numCust + 1] == inv[0], "supply conservation violated");

		int trucksUsed = 0;
		for (int j = 0; j < dat.numCust; ++j)
		{
			require(inv[j + 1] + action[j + 1] <= dat.custInvCap[j], "customer capacity violated");
			trucksUsed += static_cast<int>(std::ceil(static_cast<double>(action[j + 1]) / dat.carCap));
		}
		require(trucksUsed <= dat.numCar[0], "fleet size constraint violated");

		std::vector<int> post = inv;
		(void)implementAction(post, action, dat, costs);
		require(post[0] == action[dat.numCust + 1], "post-decision supplier inventory mismatch");
		for (int j = 0; j < dat.numCust; ++j)
		{
			require(post[j + 1] == inv[j + 1] + action[j + 1], "post-decision customer inventory mismatch");
		}
	}
	std::cout << "[PASS] testRandomActionFeasibility\n";
}

void testVfaMath()
{
	VfaWeights V(1);
	V.wLinear = {1.0, 2.0};
	V.wPower = {3.0, 4.0};
	V.wSqrt = {5.0, 6.0};
	V.wTrip = {7.0, 8.0};

	const std::vector<double> s = {0.25, 1.0};
	const double expected0 = 1.0 * 0.25 + 3.0 * 0.0625 + 5.0 * 0.5 + 7.0 * 0.015625;
	const double expected1 = 2.0 * 1.0 + 4.0 * 1.0 + 6.0 * 1.0 + 8.0 * 1.0;
	require(
	  std::abs(predictPostDecisionValue(s, V) - (expected0 + expected1)) < 1e-12, "predictPostDecisionValue mismatch");

	updateEligibilityTraces(s, 0.9, V);
	require(std::abs(V.zSqrt[0] - 0.5) < 1e-12, "trace sqrt feature mismatch");
	const double prevW0 = V.wLinear[0];
	updateWeights(0.1, 2.0, V);
	require(std::abs(V.wLinear[0] - (prevW0 + 0.1 * 2.0 * 0.25)) < 1e-12, "weight update mismatch");
	std::cout << "[PASS] testVfaMath\n";
}

void testExactValueIterationTiny()
{
	// Construct a minimal 2-customer, 1-vehicle instance for fast exact VI verification.
	Instance dat;
	dat.numSupp = 1;
	dat.numCust = 2;
	dat.numCar = {1};
	dat.dist = {
	  {0.0, 2.0, 3.0},
	  {2.0, 0.0, 2.5},
	  {3.0, 2.5, 0.0},
	};
	dat.expDem = {1, 1};
	dat.sqrDem = {0.5, 0.5};
	dat.varDem = {0.25, 0.25};
	dat.expSupp = {2};
	dat.sqrSupp = {0.5};
	dat.varSupp = {0.25};
	dat.custInvCap = {3, 3};
	dat.suppInvCap = {4};
	dat.carCap = 3;
	dat.invCap = {4, 3, 3};

	const Costs costs = Costs::kaynovDefault();
	const StateInfo stateInf(1, dat);
	require(stateInf.enumerated && stateInf.stateSize == 80, "expected 80 states (5*4*4)");

	ViConfig viCfg;
	viCfg.convergence_patience = 5;
	viCfg.max_iterations = 100;
	viCfg.save_outputs = false;
	viCfg.verbose = false;

	auto [vPre, vPost, policy] = valueIterationUndiscounted(dat, costs, stateInf, 1, viCfg);
	require(policy.size() == 80, "policy table size mismatch");
	for (std::size_t x = 0; x < policy.size(); ++x)
	{
		require(std::isfinite(vPre[x]) && std::isfinite(vPost[x]), "VI values must be finite");
		require(policy[x].size() == 4, "policy action dimension mismatch");
	}

	std::mt19937 gen(99);
	std::uniform_real_distribution<> unif(0.0, 1.0);
	SimConfig simCfg;
	simCfg.periods_per_replication = 500;
	simCfg.replications = 2;
	simCfg.warmup_periods = 50;
	simCfg.verbose = false;

	const Results res = simulateValueIterationPolicy(dat, costs, stateInf, gen, unif, policy, simCfg);
	require(std::isfinite(res.average), "VI simulated reward must be finite");
	require(res.taverage <= 0.0 && res.hcaverage <= 0.0 && res.hsaverage <= 0.0 && res.lsaverage <= 0.0,
	  "cost components must be non-positive");
	require(res.saverage >= 0.0, "sales revenue must be non-negative");
	std::cout << "[PASS] testExactValueIterationTiny (avg reward=" << res.average << ")\n";
}

#ifdef CRL_HAS_PPO
void testPpoSmoke()
{
	std::mt19937 gen(123);
	std::uniform_real_distribution<> unif(0.0, 1.0);
	const Instance dat = generateInstance(InstancePreset::KaynovSmall, 1, 2, {1}, gen, unif, false);
	const Costs costs = Costs::kaynovDefault();
	const StateInfo stateInf(1, dat);

	PpoConfig cfg;
	cfg.num_envs = 2;
	cfg.rollout_steps = 8;
	cfg.total_timesteps = 32;
	cfg.num_mini_batches = 4;
	cfg.num_epochs = 1;
	cfg.sim_periods = 20;
	cfg.sim_warmup = 5;
	cfg.verbose = false;

	auto [res, pen, elapsed] = runPpoDrl(dat, costs, stateInf, gen, unif, cfg);
	require(std::isfinite(res.average), "PPO reward must be finite");
	require(std::isfinite(pen.penalty_for_buy) && std::isfinite(pen.penalty_for_truck), "PPO penalties must be finite");
	require(elapsed >= 0.0, "PPO elapsed time must be non-negative");
	std::cout << "[PASS] testPpoSmoke (avg reward=" << res.average << ", time=" << elapsed << "s)\n";
}
#endif

} // namespace

int main()
{
	try
	{
		testInstanceGeneration();
		testDistributions();
		testStateInfoBijectionAndOverflowSafety();
		testRandomActionFeasibility();
		testVfaMath();
		testExactValueIterationTiny();
#ifdef CRL_HAS_PPO
		testPpoSmoke();
#endif
		std::cout << "\nAll smoke tests passed.\n";
		return EXIT_SUCCESS;
	}
	catch (const std::exception &e)
	{
		std::cerr << e.what() << '\n';
		return EXIT_FAILURE;
	}
}
