#include "crl_dirp/core/action_utils.hpp"

#include <algorithm>

namespace crl_dirp
{

std::vector<int> randomAction(const std::vector<int> &currentInv, const Instance &dat, std::mt19937 &gen)
{
	const int actionSize = dat.numCust + 2; // [sell, cust_1..cust_N, keep]
	std::vector<int> action(static_cast<std::size_t>(actionSize), 0);
	std::vector<int> actionTruck(static_cast<std::size_t>(dat.numCust), 0);

	std::vector<int> availIdx;
	availIdx.reserve(static_cast<std::size_t>(actionSize));
	availIdx.push_back(0);
	availIdx.push_back(dat.numCust + 1);
	for (int j = 0; j < dat.numCust; ++j)
	{
		if (currentInv[1 + j] < dat.custInvCap[j])
		{
			availIdx.push_back(1 + j);
		}
	}

	int total = 0;
	int totalTruck = 0;
	while (total < currentInv[0])
	{
		const int arrayIdx = std::uniform_int_distribution<int>{0, static_cast<int>(availIdx.size() - 1)}(gen);
		const int idx = availIdx[arrayIdx];

		if (idx >= 1 && idx <= dat.numCust)
		{
			action[idx]++;
			total++;

			if (actionTruck[idx - 1] * dat.carCap < action[idx])
			{
				if (totalTruck == dat.numCar[0])
				{
					action[idx]--;
					total--;
					availIdx.erase(availIdx.begin() + arrayIdx);
					continue;
				}
				actionTruck[idx - 1]++;
				totalTruck++;
			}

			if (dat.custInvCap[idx - 1] == currentInv[idx] + action[idx])
			{
				availIdx.erase(availIdx.begin() + arrayIdx);
			}
		}
		else
		{
			action[idx]++;
			total++;
		}
	}

	return action;
}

std::vector<double> randomActionCont(const std::vector<double> &currentInv, const Instance &dat, std::mt19937 &gen)
{
	const int actionSize = dat.numCust + 2;
	std::vector<double> action(static_cast<std::size_t>(actionSize), 0.0);
	std::vector<int> actionTruck(static_cast<std::size_t>(dat.numCust), 0);

	std::vector<int> availIdx;
	availIdx.reserve(static_cast<std::size_t>(actionSize));
	availIdx.push_back(0);
	availIdx.push_back(dat.numCust + 1);
	for (int j = 0; j < dat.numCust; ++j)
	{
		if (currentInv[1 + j] < dat.custInvCap[j])
		{
			availIdx.push_back(1 + j);
		}
	}

	double total = 0.0;
	int totalTruck = 0;
	while (total < currentInv[0])
	{
		const int arrayIdx = std::uniform_int_distribution<int>{0, static_cast<int>(availIdx.size() - 1)}(gen);
		const int idx = availIdx[arrayIdx];

		if (idx >= 1 && idx <= dat.numCust)
		{
			action[idx] += 1.0;
			total += 1.0;

			if (actionTruck[idx - 1] * dat.carCap < action[idx])
			{
				if (totalTruck == dat.numCar[0])
				{
					action[idx] -= 1.0;
					total -= 1.0;
					availIdx.erase(availIdx.begin() + arrayIdx);
					continue;
				}
				actionTruck[idx - 1]++;
				totalTruck++;
			}

			if (dat.custInvCap[idx - 1] < currentInv[idx] + action[idx])
			{
				availIdx.erase(availIdx.begin() + arrayIdx);
				const double diff = currentInv[idx] + action[idx] - dat.custInvCap[idx - 1];
				action[idx] -= diff;
				total -= diff;
			}
		}
		else
		{
			action[idx] += 1.0;
			total += 1.0;
		}
	}

	if (total > currentInv[0])
	{
		double diff = total - currentInv[0];
		for (int a = 0; a < actionSize && diff > 0.0; ++a)
		{
			const double dec = std::min(diff, action[a]);
			action[a] -= dec;
			diff -= dec;
		}
	}

	return action;
}

} // namespace crl_dirp
