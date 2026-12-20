#pragma once

#include "crl_dirp/core/costs.hpp"
#include "crl_dirp/core/instance.hpp"
#include "crl_dirp/core/state_info.hpp"

#include <cstdint>
#include <random>
#include <vector>

namespace crl_dirp
{

/// Normalizes an inventory vector [x_0, x_1, ..., x_N] to [0, 1]^{N+1} using capacities U_i.
template <typename T> std::vector<double> inventoryNormalizer(const std::vector<T> &inventory, const Instance &dat)
{
	std::vector<double> ret(1 + dat.numCust, 0.0);
	ret[0] = static_cast<double>(inventory[0]) / dat.suppInvCap[0];
	for (int j = 0; j < dat.numCust; ++j)
	{
		ret[j + 1] = static_cast<double>(inventory[j + 1]) / dat.custInvCap[j];
	}
	return ret;
}

/// Maps an integer inventory vector [x_0, x_1, ..., x_N] to its flattened MDP state index.
template <typename T>
std::uint64_t inventoryToState(const std::vector<T> &inventory, const Instance &dat, const StateInfo &stateInf)
{
	std::uint64_t state = 0;
	std::uint64_t base = 1;
	for (int j = dat.numCust - 1; j >= 0; --j)
	{
		state += static_cast<std::uint64_t>(inventory[j + 1]) * base;
		base *= static_cast<std::uint64_t>(stateInf.custNumState[j]);
	}
	state += static_cast<std::uint64_t>(inventory[0]) * base;
	return state;
}

/// Applies action a = [a_0 (sell), a_1..a_N (deliveries), a_{N+1} (keep at supplier)]
/// to currentInv in place, returning the immediate decision cost c_x(a) (positive = cost, negative = revenue).
template <typename T>
double implementAction(
  std::vector<T> &currentInv, const std::vector<T> &action, const Instance &dat, const Costs &costs)
{
	double cost = -costs.s * static_cast<double>(action[0]);
	currentInv[0] -= action[0];

	for (int j = 0; j < dat.numCust; ++j)
	{
		const T invSent = action[j + 1];
		T tempAction = invSent;
		const double transportCost = costs.W + dat.dist[0][j + 1] * 2.0 * costs.w;
		while (tempAction > 0)
		{
			cost += transportCost;
			tempAction -= static_cast<T>(dat.carCap);
		}
		currentInv[j + 1] += invSent;
		currentInv[0] -= invSent;
	}
	return cost;
}

/// Samples a uniformly feasible discrete action satisfying Eqs. (1)-(6) (Algorithm 1 exploration).
std::vector<int> randomAction(const std::vector<int> &currentInv, const Instance &dat, std::mt19937 &gen);

/// Samples a feasible action for continuous inventory representations.
std::vector<double> randomActionCont(const std::vector<double> &currentInv, const Instance &dat, std::mt19937 &gen);

} // namespace crl_dirp
