#pragma once

#include <cmath>
#include <cstddef>
#include <vector>

namespace crl_dirp
{

/// Weights and eligibility traces for the nonlinear post-decision state VFA (Section 4):
///   v_hat(s) = sum_i (w_lin[i]*s_i + w_pow[i]*s_i^2 + w_sqrt[i]*sqrt(s_i) + w_trip[i]*s_i^3)
/// where s_i in [0, 1] is the normalized post-decision inventory level of location i.
struct VfaWeights
{
	std::vector<double> wLinear; ///< Linear basis weights (s_i).
	std::vector<double> wPower;  ///< Quadratic basis weights (s_i^2).
	std::vector<double> wSqrt;   ///< Square-root basis weights (sqrt(s_i)).
	std::vector<double> wTrip;   ///< Cubic basis weights (s_i^3).

	std::vector<double> zLinear; ///< Eligibility traces for linear features.
	std::vector<double> zPower;  ///< Eligibility traces for quadratic features.
	std::vector<double> zSqrt;   ///< Eligibility traces for square-root features.
	std::vector<double> zTrip;   ///< Eligibility traces for cubic features.

	explicit VfaWeights(std::size_t numCust = 0)
	  : wLinear(1 + numCust, 0.0), wPower(1 + numCust, 0.0), wSqrt(1 + numCust, 0.0), wTrip(1 + numCust, 0.0),
	    zLinear(1 + numCust, 0.0), zPower(1 + numCust, 0.0), zSqrt(1 + numCust, 0.0), zTrip(1 + numCust, 0.0)
	{
	}
};

/// Evaluates the post-decision state value approximation v_hat(s) (Algorithm 1, Section 4).
template <typename T>
double predictPostDecisionValue(const std::vector<T> &normInv, const VfaWeights &V, double discount = 1.0)
{
	double ret = 0.0;
	for (std::size_t w = 0; w < V.wLinear.size(); ++w)
	{
		const double x = static_cast<double>(normInv[w]);
		ret += V.wLinear[w] * x;
	}
	for (std::size_t w = 0; w < V.wPower.size(); ++w)
	{
		const double x = static_cast<double>(normInv[w]);
		ret += V.wPower[w] * x * x;
	}
	for (std::size_t w = 0; w < V.wSqrt.size(); ++w)
	{
		const double x = static_cast<double>(normInv[w]);
		ret += V.wSqrt[w] * std::sqrt(x);
	}
	for (std::size_t w = 0; w < V.wTrip.size(); ++w)
	{
		const double x = static_cast<double>(normInv[w]);
		ret += V.wTrip[w] * x * x * x;
	}
	return ret * discount;
}

/// Updates accumulating eligibility traces z <- discount * lambda * z + grad_w v_hat(s).
template <typename T>
void updateEligibilityTraces(const std::vector<T> &prevNormInv, double lambda, VfaWeights &V, double discount = 1.0)
{
	const double decay = discount * lambda;
	for (std::size_t w = 0; w < V.zLinear.size(); ++w)
	{
		const double x = static_cast<double>(prevNormInv[w]);
		V.zLinear[w] = decay * V.zLinear[w] + x;
		V.zPower[w] = decay * V.zPower[w] + x * x;
		V.zSqrt[w] = decay * V.zSqrt[w] + std::sqrt(x);
		V.zTrip[w] = decay * V.zTrip[w] + x * x * x;
	}
}

/// Applies the semi-gradient TD(lambda) weight update w <- w + alpha * delta * z.
inline void updateWeights(double alpha, double delta, VfaWeights &V)
{
	const double multiplier = alpha * delta;
	for (std::size_t w = 0; w < V.wLinear.size(); ++w)
	{
		V.wLinear[w] += multiplier * V.zLinear[w];
		V.wPower[w] += multiplier * V.zPower[w];
		V.wSqrt[w] += multiplier * V.zSqrt[w];
		V.wTrip[w] += multiplier * V.zTrip[w];
	}
}

} // namespace crl_dirp
