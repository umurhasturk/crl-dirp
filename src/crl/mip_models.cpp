// Gurobi MINLP formulations for CRL (Section 4, single-period reusable model) and
// Lookahead-based CRL / LCRL (Section 4.1, Eqs. (11)-(20), multi-period scenario tree).

#include "crl_dirp/crl/mip_models.hpp"
#include "crl_dirp/core/distributions.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

namespace crl_dirp
{

namespace
{

std::vector<std::vector<std::vector<int>>> generateScenarios(const Instance &dat, const StateInfo &stateInf,
  std::mt19937 &gen, std::uniform_real_distribution<> &stdUnif, int tRoll, int omega)
{
	std::vector<std::vector<std::vector<int>>> phi(
	  static_cast<std::size_t>(dat.numCust + 1), std::vector<std::vector<int>>(static_cast<std::size_t>(tRoll),
	                                               std::vector<int>(static_cast<std::size_t>(omega), 0)));

	for (int t = 0; t < tRoll; ++t)
	{
		for (int w = 0; w < omega; ++w)
		{
			phi[0][t][w] = sampleDiscrete(stateInf.discreteMatrix[0], gen, stdUnif);
			for (int j = 0; j < dat.numCust; ++j)
			{
				phi[j + 1][t][w] = sampleDiscrete(stateInf.discreteMatrix[1 + j], gen, stdUnif);
			}
		}
	}
	return phi;
}

template <typename T>
GRBModel buildCrlMipImpl(
  GRBEnv &env, const std::vector<T> &currentInv, const Instance &dat, const Costs &costs, char decisionVarType)
{
	GRBModel model(env);
	const int actionSize = dat.numCust + 2; // [a_0 (sell), a_1..a_N (deliver), a_{N+1} (keep)]

	std::vector<GRBVar> actionVar(static_cast<std::size_t>(actionSize - 1));
	actionVar[0] = model.addVar(0.0, GRB_INFINITY, -costs.s, decisionVarType, "a0");
	for (int a = 1; a < actionSize - 1; ++a)
	{
		actionVar[a] = model.addVar(0.0, GRB_INFINITY, 0.0, decisionVarType, "a" + std::to_string(a));
	}

	std::vector<GRBVar> truckVar(static_cast<std::size_t>(dat.numCust));
	for (int j = 0; j < dat.numCust; ++j)
	{
		const double transportCost = costs.W + dat.dist[0][j + 1] * 2.0 * costs.w;
		truckVar[j] = model.addVar(0.0, dat.numCar[0], transportCost, GRB_INTEGER, "w" + std::to_string(j));
	}

	// Auxiliary variables for the VFA basis functions: s, s^2, sqrt(s), s^3.
	std::vector<GRBVar> newInv(static_cast<std::size_t>(actionSize - 1));
	std::vector<GRBVar> newInv2(static_cast<std::size_t>(actionSize - 1));
	std::vector<GRBVar> newInvS(static_cast<std::size_t>(actionSize - 1));
	std::vector<GRBVar> newInv3(static_cast<std::size_t>(actionSize - 1));
	for (int x = 0; x < actionSize - 1; ++x)
	{
		const std::string idx = std::to_string(x);
		newInv[x] = model.addVar(0.0, dat.invCap[x], 1.0, decisionVarType, "xNew" + idx);
		newInv2[x] = model.addVar(0.0, GRB_INFINITY, 1.0, decisionVarType, "xNew2" + idx);
		newInvS[x] = model.addVar(0.0, GRB_INFINITY, 1.0, GRB_CONTINUOUS, "xNewS" + idx);
		newInv3[x] = model.addVar(0.0, GRB_INFINITY, 1.0, decisionVarType, "xNew3" + idx);
	}

	// Eq. (1): sum_{i=0}^N a_i <= x_0
	GRBLinExpr sumActions = 0;
	for (int a = 0; a < actionSize - 1; ++a)
	{
		sumActions += actionVar[a];
	}
	model.addConstr(sumActions <= static_cast<double>(currentInv[0]), "totalInv");

	// Eq. (2): x_i + a_i <= U_i
	for (int j = 0; j < dat.numCust; ++j)
	{
		model.addConstr(
		  actionVar[j + 1] <= static_cast<double>(dat.custInvCap[j] - currentInv[j + 1]), "custInvCap" + std::to_string(j));
	}

	// Eq. (3): a_i <= C * b_i
	for (int j = 0; j < dat.numCust; ++j)
	{
		model.addConstr(actionVar[j + 1] <= truckVar[j] * dat.carCap);
	}

	// Eq. (4): sum_{i=1}^N b_i <= q
	GRBLinExpr sumTrucks = 0;
	for (int j = 0; j < dat.numCust; ++j)
	{
		sumTrucks += truckVar[j];
	}
	model.addConstr(sumTrucks <= dat.numCar[0]);

	// Post-decision inventory transitions s'(x, a)
	GRBLinExpr sumDelivered = 0;
	for (int x = 1; x < actionSize - 1; ++x)
	{
		sumDelivered += actionVar[x];
		model.addConstr(newInv[x] == static_cast<double>(currentInv[x]) + actionVar[x], "invNew" + std::to_string(x));
	}
	model.addConstr(newInv[0] == static_cast<double>(currentInv[0]) - sumDelivered - actionVar[0], "invNew0");

	// Non-convex quadratic definitions for s^2, sqrt(s), and s^3
	for (int x = 0; x < actionSize - 1; ++x)
	{
		model.addQConstr(newInv2[x] == newInv[x] * newInv[x]);
		model.addQConstr(newInv[x] == newInvS[x] * newInvS[x]);
		model.addQConstr(newInv3[x] == newInv[x] * newInv2[x]);
	}

	model.set(GRB_IntParam_NonConvex, 2);
	return model;
}

} // namespace

GRBModel createCrlMip(GRBEnv &env, const std::vector<int> &currentInv, const Instance &dat, const Costs &costs)
{
	return buildCrlMipImpl(env, currentInv, dat, costs, GRB_INTEGER);
}

GRBModel createCrlMip(GRBEnv &env, const std::vector<double> &currentInv, const Instance &dat, const Costs &costs)
{
	return buildCrlMipImpl(env, currentInv, dat, costs, GRB_CONTINUOUS);
}

std::vector<double> bestActionRollout(GRBEnv &env, const std::vector<double> &currentInv, const Instance &dat,
  const Costs &costs, const StateInfo &stateInf, std::mt19937 &gen, std::uniform_real_distribution<> &stdUnif,
  const VfaWeights &V, int tRoll, int omega, double mipGap, double timeLimitSec)
{
	const int actionSize = dat.numCust + 2;
	GRBModel model(env);

	// First-stage decisions a_i and b_i
	std::vector<GRBVar> actionVar(static_cast<std::size_t>(actionSize - 1));
	actionVar[0] = model.addVar(0.0, GRB_INFINITY, -costs.s, GRB_CONTINUOUS, "a0");
	for (int a = 1; a < actionSize - 1; ++a)
	{
		actionVar[a] = model.addVar(0.0, GRB_INFINITY, 0.0, GRB_CONTINUOUS, "a" + std::to_string(a));
	}

	std::vector<double> transportCosts(static_cast<std::size_t>(dat.numCust), 0.0);
	std::vector<GRBVar> truckVar(static_cast<std::size_t>(dat.numCust));
	for (int j = 0; j < dat.numCust; ++j)
	{
		transportCosts[j] = costs.W + dat.dist[0][j + 1] * 2.0 * costs.w;
		truckVar[j] = model.addVar(0.0, dat.numCar[0], transportCosts[j], GRB_INTEGER, "w" + std::to_string(j));
	}

	GRBLinExpr expr = 0;
	for (int a = 0; a < actionSize - 1; ++a)
	{
		expr += actionVar[a];
	}
	model.addConstr(expr <= currentInv[0], "totalInv");

	for (int j = 0; j < dat.numCust; ++j)
	{
		model.addConstr(actionVar[j + 1] <= dat.custInvCap[j] - currentInv[j + 1], "custInvCap" + std::to_string(j));
		model.addConstr(actionVar[j + 1] <= truckVar[j] * dat.carCap);
	}

	expr = 0;
	for (int j = 0; j < dat.numCust; ++j)
	{
		expr += truckVar[j];
	}
	model.addConstr(expr <= dat.numCar[0]);

	// Multi-period scenario tree (Section 4.1, Eqs. (11)-(20))
	const auto phi = generateScenarios(dat, stateInf, gen, stdUnif, tRoll, omega);
	const double invOmega = 1.0 / static_cast<double>(omega);

	std::vector<std::vector<std::vector<GRBVar>>> actionVarRollout(
	  static_cast<std::size_t>(actionSize - 1), std::vector<std::vector<GRBVar>>(static_cast<std::size_t>(tRoll),
	                                              std::vector<GRBVar>(static_cast<std::size_t>(omega))));
	for (int t = 0; t < tRoll; ++t)
	{
		for (int w = 0; w < omega; ++w)
		{
			const std::string tag = std::to_string(t) + "_" + std::to_string(w);
			actionVarRollout[0][t][w] = model.addVar(0.0, GRB_INFINITY, -costs.s * invOmega, GRB_CONTINUOUS, "ar0_" + tag);
			for (int a = 1; a < actionSize - 1; ++a)
			{
				actionVarRollout[a][t][w] =
				  model.addVar(0.0, GRB_INFINITY, 0.0, GRB_CONTINUOUS, "ar" + std::to_string(a) + "_" + tag);
			}
		}
	}

	std::vector<std::vector<std::vector<GRBVar>>> truckVarRollout(
	  static_cast<std::size_t>(dat.numCust), std::vector<std::vector<GRBVar>>(static_cast<std::size_t>(tRoll),
	                                           std::vector<GRBVar>(static_cast<std::size_t>(omega))));
	for (int j = 0; j < dat.numCust; ++j)
	{
		for (int t = 0; t < tRoll; ++t)
		{
			for (int w = 0; w < omega; ++w)
			{
				truckVarRollout[j][t][w] = model.addVar(0.0, dat.numCar[0], transportCosts[j] * invOmega, GRB_INTEGER,
				  "wr" + std::to_string(j) + "_" + std::to_string(t) + "_" + std::to_string(w));
			}
		}
	}

	std::vector<std::vector<std::vector<GRBVar>>> newInvRoll(
	  static_cast<std::size_t>(actionSize - 1), std::vector<std::vector<GRBVar>>(static_cast<std::size_t>(tRoll),
	                                              std::vector<GRBVar>(static_cast<std::size_t>(omega))));
	std::vector<std::vector<std::vector<GRBVar>>> lostSales(
	  static_cast<std::size_t>(dat.numCust), std::vector<std::vector<GRBVar>>(static_cast<std::size_t>(tRoll),
	                                           std::vector<GRBVar>(static_cast<std::size_t>(omega))));

	for (int x = 0; x < actionSize - 1; ++x)
	{
		for (int t = 0; t < tRoll; ++t)
		{
			for (int w = 0; w < omega; ++w)
			{
				const std::string tag = std::to_string(x) + "_" + std::to_string(t) + "_" + std::to_string(w);
				if (x == 0)
				{
					newInvRoll[x][t][w] = model.addVar(0.0, GRB_INFINITY, costs.hs * invOmega, GRB_CONTINUOUS, "xRoll" + tag);
				}
				else
				{
					newInvRoll[x][t][w] =
					  model.addVar(-GRB_INFINITY, dat.invCap[x], costs.h * invOmega, GRB_CONTINUOUS, "xRoll" + tag);
					lostSales[x - 1][t][w] = model.addVar(0.0, GRB_INFINITY, costs.ls * invOmega, GRB_CONTINUOUS, "ls" + tag);
				}
			}
		}
	}

	for (int x = 0; x < actionSize - 1; ++x)
	{
		for (int t = 0; t < tRoll; ++t)
		{
			for (int w = 0; w < omega; ++w)
			{
				if (t == 0)
				{
					if (x == 0)
					{
						GRBLinExpr sumA = 0;
						for (int a = 0; a < actionSize - 1; ++a)
						{
							sumA += actionVar[a];
						}
						model.addConstr(newInvRoll[0][0][w] == currentInv[0] + phi[0][0][w] - sumA);
					}
					else
					{
						model.addConstr(lostSales[x - 1][0][w] >= -(currentInv[x] - phi[x][0][w] + actionVar[x]));
						model.addConstr(
						  newInvRoll[x][0][w] == currentInv[x] - phi[x][0][w] + actionVar[x] + lostSales[x - 1][0][w]);
					}
				}
				else
				{
					if (x == 0)
					{
						GRBLinExpr sumA = 0;
						for (int a = 0; a < actionSize - 1; ++a)
						{
							sumA += actionVarRollout[a][t - 1][w];
						}
						model.addConstr(newInvRoll[0][t][w] == newInvRoll[0][t - 1][w] + phi[0][t][w] - sumA);
					}
					else
					{
						model.addConstr(
						  lostSales[x - 1][t][w] >= -(newInvRoll[x][t - 1][w] - phi[x][t][w] + actionVarRollout[x][t - 1][w]));
						model.addConstr(newInvRoll[x][t][w] == newInvRoll[x][t - 1][w] - phi[x][t][w] +
						                                         actionVarRollout[x][t - 1][w] + lostSales[x - 1][t][w]);
					}
				}
			}
		}
	}

	// Terminal post-decision VFA v_hat(s'_omega)
	std::vector<std::vector<GRBVar>> newInv(
	  static_cast<std::size_t>(actionSize - 1), std::vector<GRBVar>(static_cast<std::size_t>(omega)));
	std::vector<std::vector<GRBVar>> newInv2(
	  static_cast<std::size_t>(actionSize - 1), std::vector<GRBVar>(static_cast<std::size_t>(omega)));
	std::vector<std::vector<GRBVar>> newInvS(
	  static_cast<std::size_t>(actionSize - 1), std::vector<GRBVar>(static_cast<std::size_t>(omega)));
	std::vector<std::vector<GRBVar>> newInv3(
	  static_cast<std::size_t>(actionSize - 1), std::vector<GRBVar>(static_cast<std::size_t>(omega)));

	for (int x = 0; x < actionSize - 1; ++x)
	{
		const double cap = static_cast<double>(dat.invCap[x]);
		for (int w = 0; w < omega; ++w)
		{
			const std::string tag = std::to_string(x) + "_" + std::to_string(w);
			newInv[x][w] = model.addVar(0.0, cap, V.wLinear[x] / cap * invOmega, GRB_CONTINUOUS, "xEnd1_" + tag);
			newInv2[x][w] =
			  model.addVar(0.0, GRB_INFINITY, V.wPower[x] / (cap * cap) * invOmega, GRB_CONTINUOUS, "xEnd2_" + tag);
			newInvS[x][w] =
			  model.addVar(0.0, GRB_INFINITY, V.wSqrt[x] / std::sqrt(cap) * invOmega, GRB_CONTINUOUS, "xEndS_" + tag);
			newInv3[x][w] =
			  model.addVar(0.0, GRB_INFINITY, V.wTrip[x] / (cap * cap * cap) * invOmega, GRB_CONTINUOUS, "xEnd3_" + tag);

			model.addQConstr(newInv2[x][w] == newInv[x][w] * newInv[x][w]);
			model.addQConstr(newInv[x][w] == newInvS[x][w] * newInvS[x][w]);
			model.addQConstr(newInv3[x][w] == newInv[x][w] * newInv2[x][w]);
		}
	}

	for (int x = 0; x < actionSize - 1; ++x)
	{
		for (int w = 0; w < omega; ++w)
		{
			if (x == 0)
			{
				GRBLinExpr sumA = 0;
				for (int a = 0; a < actionSize - 1; ++a)
				{
					sumA += actionVarRollout[a][tRoll - 1][w];
				}
				model.addConstr(newInv[0][w] == newInvRoll[0][tRoll - 1][w] - sumA);
			}
			else
			{
				model.addConstr(newInv[x][w] == newInvRoll[x][tRoll - 1][w] + actionVarRollout[x][tRoll - 1][w]);
			}
		}
	}

	// Feasibility constraints A(x_{t,omega}) for lookahead stages
	for (int t = 0; t < tRoll; ++t)
	{
		for (int w = 0; w < omega; ++w)
		{
			GRBLinExpr sumA = 0;
			for (int a = 0; a < actionSize - 1; ++a)
			{
				sumA += actionVarRollout[a][t][w];
			}
			model.addConstr(sumA <= newInvRoll[0][t][w]);

			GRBLinExpr sumTrucks = 0;
			for (int j = 0; j < dat.numCust; ++j)
			{
				model.addConstr(actionVarRollout[j + 1][t][w] <= dat.custInvCap[j] - newInvRoll[j + 1][t][w]);
				model.addConstr(actionVarRollout[j + 1][t][w] <= truckVarRollout[j][t][w] * dat.carCap);
				sumTrucks += truckVarRollout[j][t][w];
			}
			model.addConstr(sumTrucks <= dat.numCar[0]);
		}
	}

	model.set(GRB_IntParam_NonConvex, 2);
	model.set(GRB_DoubleParam_MIPGap, mipGap);
	model.set(GRB_DoubleParam_TimeLimit, timeLimitSec);

	try
	{
		model.optimize();
		if (model.get(GRB_IntAttr_Status) == GRB_TIME_LIMIT && model.get(GRB_IntAttr_SolCount) == 0)
		{
			std::cerr << "LCRL: time limit reached with no feasible solution; keeping inventory at supplier.\n";
			std::vector<double> fallback(static_cast<std::size_t>(actionSize), 0.0);
			fallback[actionSize - 1] = currentInv[0];
			return fallback;
		}
	}
	catch (const GRBException &e)
	{
		throw std::runtime_error("Gurobi error (" + std::to_string(e.getErrorCode()) + "): " + e.getMessage());
	}

	std::vector<double> actionVec(static_cast<std::size_t>(actionSize), 0.0);
	double total = 0.0;
	for (int a = 0; a < actionSize - 1; ++a)
	{
		actionVec[a] = actionVar[a].get(GRB_DoubleAttr_X);
		total += actionVec[a];
	}
	actionVec[actionSize - 1] = currentInv[0] - total;
	return actionVec;
}

} // namespace crl_dirp
