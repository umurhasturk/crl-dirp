#include "crl_dirp/core/state_info.hpp"

#include <limits>

namespace crl_dirp
{

StateInfo::StateInfo(int stepSize, const Instance &dat, std::uint64_t max_enumerated_states) : stepSize(stepSize)
{
	bool overflow = false;
	stateSize = 1;

	suppNumState.assign(static_cast<std::size_t>(dat.numSupp), 0);
	for (int i = 0; i < dat.numSupp; ++i)
	{
		const int levels = dat.suppInvCap[i] / stepSize + 1;
		suppNumState[i] = levels;
		const auto factor = static_cast<std::uint64_t>(levels);
		if (!overflow && factor > 0 && stateSize > std::numeric_limits<std::uint64_t>::max() / factor)
		{
			overflow = true;
		}
		else if (!overflow)
		{
			stateSize *= factor;
		}
	}

	custNumState.assign(static_cast<std::size_t>(dat.numCust), 0);
	for (int j = 0; j < dat.numCust; ++j)
	{
		const int levels = dat.custInvCap[j] / stepSize + 1;
		custNumState[j] = levels;
		const auto factor = static_cast<std::uint64_t>(levels);
		if (!overflow && factor > 0 && stateSize > std::numeric_limits<std::uint64_t>::max() / factor)
		{
			overflow = true;
		}
		else if (!overflow)
		{
			stateSize *= factor;
		}
	}

	if (overflow)
	{
		stateSize = std::numeric_limits<std::uint64_t>::max();
		enumerated = false;
	}
	else if (stateSize <= max_enumerated_states)
	{
		enumerated = true;
		const auto total = static_cast<std::size_t>(stateSize);
		stateInvSupp.assign(total, std::vector<int>(static_cast<std::size_t>(dat.numSupp), 0));
		stateInvCust.assign(total, std::vector<int>(static_cast<std::size_t>(dat.numCust), 0));
		stateInv.assign(total, std::vector<int>(static_cast<std::size_t>(dat.numCust + 1), 0));

		for (std::uint64_t x = 0; x < stateSize; ++x)
		{
			std::uint64_t remState = x;
			for (int j = dat.numCust - 1; j >= 0; --j)
			{
				const auto base = static_cast<std::uint64_t>(custNumState[j]);
				const int digit = static_cast<int>(remState % base);
				stateInvCust[static_cast<std::size_t>(x)][j] = digit;
				stateInv[static_cast<std::size_t>(x)][j + 1] = digit;
				remState /= base;
			}
			for (int i = dat.numSupp - 1; i >= 0; --i)
			{
				const auto base = static_cast<std::uint64_t>(suppNumState[i]);
				const int digit = static_cast<int>(remState % base);
				stateInvSupp[static_cast<std::size_t>(x)][i] = digit;
				stateInv[static_cast<std::size_t>(x)][0] = digit;
				remState /= base;
			}
		}
	}

	discreteMatrix = normToDiscrete(dat, stepSize);
}

} // namespace crl_dirp
