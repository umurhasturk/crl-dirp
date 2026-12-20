#pragma once

#include <random>
#include <vector>

namespace crl_dirp
{

/// Problem instance describing the green hydrogen distribution network (Section 3).
/// Location index 0 corresponds to the supplier; indices 1..numCust correspond to customers.
struct Instance
{
	int numSupp = 1;
	int numCust = 0;
	std::vector<int> numCar; ///< Fleet size q (numCar[0] in single-depot setting).

	std::vector<std::vector<double>> dist; ///< Symmetric Euclidean distance matrix.
	std::vector<int> expDem;               ///< Mean daily demand per customer.
	std::vector<double> sqrDem;            ///< Demand standard deviation per customer.
	std::vector<double> varDem;            ///< Demand variance per customer.

	std::vector<int> expSupp;    ///< Mean daily supply per supplier.
	std::vector<double> sqrSupp; ///< Supply standard deviation per supplier.
	std::vector<double> varSupp; ///< Supply variance per supplier.

	std::vector<int> custInvCap; ///< Customer storage capacities U_i (i = 1..N).
	std::vector<int> suppInvCap; ///< Supplier storage capacity U_0.
	int carCap = 0;              ///< Homogeneous vehicle capacity C.

	std::vector<int> invCap; ///< Combined capacities [U_0, U_1, ..., U_N].
};

/// Built-in instance generation presets matching the manuscript and experiments.
enum class InstancePreset
{
	Standard,    ///< Large-scale experiments (Section 6.3, N in {9, 12, 15}).
	Kaynov,      ///< Small VI instances inspired by Kaynov et al. (2024), scaled uncertainty (ratS=ratD=1.5).
	KaynovSmall, ///< Variant from kaynovVI/ with tighter capacities (custInvRatio=2, suppInvRatio=1.5).
	Toy          ///< Compact starter/smoke-test preset (demand in [6, 12], tight capacities).
};

/// Computes the Euclidean distance matrix across supplier(s) followed by customers.
std::vector<std::vector<double>> computeDistanceMatrix(const std::vector<double> &suppX,
  const std::vector<double> &suppY, const std::vector<double> &custX, const std::vector<double> &custY);

/// Generates a reproducible random DIRP instance using the selected preset.
/// Kaynov / KaynovSmall presets are inspired by Kaynov et al. (2024),
/// https://doi.org/10.1016/j.ijpe.2023.109088.
Instance generateInstance(InstancePreset preset, int numSupp, int numCust, const std::vector<int> &numCar,
  std::mt19937 &gen, std::uniform_real_distribution<> &stdUnif, bool verbose = false);

} // namespace crl_dirp
