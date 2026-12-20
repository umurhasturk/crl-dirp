#pragma once

#include <limits>
#include <random>
#include <vector>

namespace crl_dirp
{

/// Discretized probability distribution: each row is {realization, probability}.
using DiscreteDistribution = std::vector<std::vector<double>>;

struct Instance;

/// Discretizes a Normal(mean, std^2) random variable over [0, cap] with step size stepSize
/// using continuity-corrected cumulative normal probabilities within +/- 3 standard deviations.
DiscreteDistribution normToDiscreteIndividual(
  double mean, double std_dev, int stepSize, double cap = std::numeric_limits<double>::infinity());

/// Discretizes supplier and customer Normal distributions in order [supplier..., customer...].
std::vector<DiscreteDistribution> normToDiscrete(const Instance &dat, int stepSize);

/// Samples a single integer realization from a discrete probability matrix {value, prob}.
int sampleDiscrete(
  const DiscreteDistribution &discreteArray, std::mt19937 &gen, std::uniform_real_distribution<> &stdUnif);

} // namespace crl_dirp
