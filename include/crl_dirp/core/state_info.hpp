#pragma once

#include "crl_dirp/core/distributions.hpp"
#include "crl_dirp/core/instance.hpp"

#include <cstdint>
#include <vector>

namespace crl_dirp
{

/// Precomputed discretization metadata and (when tractable) explicit MDP state enumeration.
/// Uses overflow-safe uint64_t sizing; skips explicit enumeration when |X| > max_enumerated_states.
struct StateInfo
{
	int stepSize = 1;
	std::uint64_t stateSize = 0;
	bool enumerated = false;

	std::vector<int> suppNumState; ///< Number of discrete levels at each supplier.
	std::vector<int> custNumState; ///< Number of discrete levels at each customer.

	std::vector<std::vector<int>> stateInvSupp; ///< stateInvSupp[x][i] = supplier inventory at state x.
	std::vector<std::vector<int>> stateInvCust; ///< stateInvCust[x][j] = customer inventory at state x.
	std::vector<std::vector<int>> stateInv;     ///< Combined inventory vector [x_0, x_1, ..., x_N].

	std::vector<DiscreteDistribution> discreteMatrix; ///< [0]: supplier supply, [1..N]: customer demands.

	StateInfo(int stepSize, const Instance &dat, std::uint64_t max_enumerated_states = 1'000'000);
};

} // namespace crl_dirp
