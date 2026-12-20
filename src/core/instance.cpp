#include "crl_dirp/core/instance.hpp"
#include "crl_dirp/core/io_utils.hpp"

#include <cmath>
#include <iostream>
#include <numeric>

namespace crl_dirp
{

namespace
{

struct PresetParams
{
	int demand_lb = 6;
	int demand_ub = 12;
	double demand_var_coef_lb = 0.25;
	double demand_var_coef_ub = 0.75;
	double supp_dem_ratio = 1.0;
	double supp_var_coef_lb = 0.6;
	double supp_var_coef_ub = 0.6;
	double square_dim = 10.0;
	double cust_inv_ratio = 10.0;
	double supp_inv_ratio = 2.5;
	double car_cap_multiplier = 2.0;
};

PresetParams getPresetParams(InstancePreset preset)
{
	switch (preset)
	{
	case InstancePreset::Standard:
		return PresetParams{
		  .demand_lb = 6,
		  .demand_ub = 12,
		  .demand_var_coef_lb = 0.25,
		  .demand_var_coef_ub = 0.75,
		  .supp_dem_ratio = 1.0,
		  .supp_var_coef_lb = 0.6,
		  .supp_var_coef_ub = 0.6,
		  .square_dim = 10.0,
		  .cust_inv_ratio = 10.0,
		  .supp_inv_ratio = 2.5,
		  .car_cap_multiplier = 2.0,
		};
	case InstancePreset::Kaynov:
	{
		// Based on Kaynov et al. (2024), https://doi.org/10.1016/j.ijpe.2023.109088
		constexpr double rat_s = 1.5;
		constexpr double rat_d = 1.5;
		return PresetParams{
		  .demand_lb = 2,
		  .demand_ub = 4,
		  .demand_var_coef_lb = 0.25 * rat_d,
		  .demand_var_coef_ub = 0.75 * rat_d,
		  .supp_dem_ratio = 1.0,
		  .supp_var_coef_lb = 0.6 * rat_s,
		  .supp_var_coef_ub = 0.6 * rat_s,
		  .square_dim = 10.0,
		  .cust_inv_ratio = 4.0,
		  .supp_inv_ratio = 2.5,
		  .car_cap_multiplier = 2.2,
		};
	}
	case InstancePreset::KaynovSmall:
		// Tighter capacity variant from kaynovVI/instanceRandomizer.cpp
		return PresetParams{
		  .demand_lb = 2,
		  .demand_ub = 4,
		  .demand_var_coef_lb = 0.25,
		  .demand_var_coef_ub = 0.75,
		  .supp_dem_ratio = 1.0,
		  .supp_var_coef_lb = 0.6,
		  .supp_var_coef_ub = 0.6,
		  .square_dim = 10.0,
		  .cust_inv_ratio = 2.0,
		  .supp_inv_ratio = 1.5,
		  .car_cap_multiplier = 1.25,
		};
	case InstancePreset::Toy:
		return PresetParams{
		  .demand_lb = 6,
		  .demand_ub = 12,
		  .demand_var_coef_lb = 0.25,
		  .demand_var_coef_ub = 0.75,
		  .supp_dem_ratio = 1.0,
		  .supp_var_coef_lb = 0.6,
		  .supp_var_coef_ub = 0.6,
		  .square_dim = 10.0,
		  .cust_inv_ratio = 2.0,
		  .supp_inv_ratio = 1.5,
		  .car_cap_multiplier = 1.25,
		};
	}
	return PresetParams{};
}

} // namespace

std::vector<std::vector<double>> computeDistanceMatrix(const std::vector<double> &suppX,
  const std::vector<double> &suppY, const std::vector<double> &custX, const std::vector<double> &custY)
{
	const std::vector<double> locX = concatVectors(suppX, custX);
	const std::vector<double> locY = concatVectors(suppY, custY);
	const std::size_t n = locX.size();

	std::vector<std::vector<double>> dist(n, std::vector<double>(n, 0.0));
	for (std::size_t i = 0; i < n; ++i)
	{
		for (std::size_t j = 0; j < n; ++j)
		{
			const double dx = locX[i] - locX[j];
			const double dy = locY[i] - locY[j];
			dist[i][j] = std::sqrt(dx * dx + dy * dy);
		}
	}
	return dist;
}

Instance generateInstance(InstancePreset preset, int numSupp, int numCust, const std::vector<int> &numCar,
  std::mt19937 &gen, std::uniform_real_distribution<> &stdUnif, bool verbose)
{
	const PresetParams p = getPresetParams(preset);
	const double avgDemDaily = static_cast<double>(p.demand_ub + p.demand_lb) / 2.0;

	Instance dat;
	dat.numSupp = numSupp;
	dat.numCust = numCust;
	dat.numCar = numCar;
	dat.carCap = static_cast<int>(p.car_cap_multiplier * numCust * avgDemDaily / numCar[0]);

	std::vector<double> suppX;
	std::vector<double> suppY;
	std::vector<double> custX;
	std::vector<double> custY;
	suppX.reserve(static_cast<std::size_t>(numSupp));
	suppY.reserve(static_cast<std::size_t>(numSupp));
	custX.reserve(static_cast<std::size_t>(numCust));
	custY.reserve(static_cast<std::size_t>(numCust));

	for (int i = 0; i < numSupp; ++i)
	{
		suppX.push_back(stdUnif(gen) * p.square_dim);
		suppY.push_back(stdUnif(gen) * p.square_dim);
	}

	for (int j = 0; j < numCust; ++j)
	{
		custX.push_back(stdUnif(gen) * p.square_dim);
		custY.push_back(stdUnif(gen) * p.square_dim);

		const int meanDem = static_cast<int>(std::round(p.demand_lb + stdUnif(gen) * (p.demand_ub - p.demand_lb)));
		const double cv = p.demand_var_coef_lb + stdUnif(gen) * (p.demand_var_coef_ub - p.demand_var_coef_lb);
		const double stdDem = static_cast<double>(meanDem) * cv;

		dat.expDem.push_back(meanDem);
		dat.sqrDem.push_back(stdDem);
		dat.varDem.push_back(stdDem * stdDem);
	}

	const double totalDem = std::accumulate(dat.expDem.begin(), dat.expDem.end(), 0.0);

	std::vector<double> suppRat;
	suppRat.reserve(static_cast<std::size_t>(numSupp));
	for (int i = 0; i < numSupp; ++i)
	{
		suppRat.push_back(stdUnif(gen));
	}
	const double normalizer = std::accumulate(suppRat.begin(), suppRat.end(), 0.0) / p.supp_dem_ratio;

	for (int i = 0; i < numSupp; ++i)
	{
		const int meanSupp = static_cast<int>(std::round(totalDem * suppRat[i] / normalizer));
		const double cv = stdUnif(gen) * (p.supp_var_coef_ub - p.supp_var_coef_lb) + p.supp_var_coef_lb;
		const double stdSupp = static_cast<double>(meanSupp) * cv;

		dat.expSupp.push_back(meanSupp);
		dat.sqrSupp.push_back(stdSupp);
		dat.varSupp.push_back(stdSupp * stdSupp);
	}

	dat.dist = computeDistanceMatrix(suppX, suppY, custX, custY);

	dat.custInvCap.resize(static_cast<std::size_t>(numCust));
	for (int j = 0; j < numCust; ++j)
	{
		dat.custInvCap[j] = static_cast<int>(std::round(dat.expDem[j] * p.cust_inv_ratio));
	}

	dat.suppInvCap.resize(static_cast<std::size_t>(numSupp));
	for (int i = 0; i < numSupp; ++i)
	{
		dat.suppInvCap[i] = static_cast<int>(std::round(dat.expSupp[i] * p.supp_inv_ratio));
	}

	dat.invCap = concatVectors(dat.suppInvCap, dat.custInvCap);

	if (verbose)
	{
		std::cout << "Instance summary\n";
		std::cout << "Supplier ~ N(" << dat.expSupp[0] << ", " << std::sqrt(dat.varSupp[0])
		          << "^2), capacity = " << dat.suppInvCap[0] << '\n';
		for (int j = 0; j < numCust; ++j)
		{
			std::cout << "Customer " << j << " ~ N(" << dat.expDem[j] << ", " << std::sqrt(dat.varDem[j])
			          << "^2), capacity = " << dat.custInvCap[j] << '\n';
		}
		std::cout << "Vehicle capacity = " << dat.carCap << ", fleet size = " << dat.numCar[0] << '\n';
	}

	return dat;
}

} // namespace crl_dirp
