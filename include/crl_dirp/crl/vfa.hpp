#pragma once

#include "crl_dirp/core/costs.hpp"
#include "crl_dirp/core/instance.hpp"
#include "crl_dirp/core/vfa_weights.hpp"

#include "gurobi_c++.h"

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace crl_dirp
{

/// Updates the reusable CRL MINLP with current inventory RHS and current VFA objective weights,
/// solves argmin_{a in A(x)} [c_x(a) + v_hat(s'(x,a))], and returns the optimal action vector.
template <typename T>
std::vector<T> selectBestAction(GRBModel &model, const std::vector<T> &currentInv, const Instance &dat,
  const Costs &costs, const VfaWeights &V, double discount = 1.0)
{
	(void)costs;
	try
	{
		const int actionSize = dat.numCust + 2;

		GRBConstr constr = model.getConstrByName("totalInv");
		constr.set(GRB_DoubleAttr_RHS, static_cast<double>(currentInv[0]));

		constr = model.getConstrByName("invNew0");
		constr.set(GRB_DoubleAttr_RHS, static_cast<double>(currentInv[0]));

		for (int j = 0; j < dat.numCust; ++j)
		{
			constr = model.getConstrByName("custInvCap" + std::to_string(j));
			constr.set(GRB_DoubleAttr_RHS, static_cast<double>(dat.custInvCap[j] - currentInv[j + 1]));

			constr = model.getConstrByName("invNew" + std::to_string(j + 1));
			constr.set(GRB_DoubleAttr_RHS, static_cast<double>(currentInv[j + 1]));
		}

		const std::size_t invSize = V.wLinear.size();
		for (std::size_t x = 0; x < invSize; ++x)
		{
			const double cap = static_cast<double>(dat.invCap[x]);
			GRBVar var = model.getVarByName("xNew" + std::to_string(x));
			var.set(GRB_DoubleAttr_Obj, V.wLinear[x] / cap * discount);

			var = model.getVarByName("xNew2" + std::to_string(x));
			var.set(GRB_DoubleAttr_Obj, V.wPower[x] / (cap * cap) * discount);

			var = model.getVarByName("xNewS" + std::to_string(x));
			var.set(GRB_DoubleAttr_Obj, V.wSqrt[x] / std::sqrt(cap) * discount);

			var = model.getVarByName("xNew3" + std::to_string(x));
			var.set(GRB_DoubleAttr_Obj, V.wTrip[x] / (cap * cap * cap) * discount);
		}

		model.optimize();

		std::vector<T> action(static_cast<std::size_t>(actionSize), static_cast<T>(0));
		T total = static_cast<T>(0);
		for (int a = 0; a < actionSize - 1; ++a)
		{
			GRBVar var = model.getVarByName("a" + std::to_string(a));
			action[a] = static_cast<T>(var.get(GRB_DoubleAttr_X));
			total += action[a];
		}
		action[actionSize - 1] = currentInv[0] - total;
		return action;
	}
	catch (const GRBException &e)
	{
		throw std::runtime_error("Gurobi error (" + std::to_string(e.getErrorCode()) + "): " + e.getMessage());
	}
}

} // namespace crl_dirp
