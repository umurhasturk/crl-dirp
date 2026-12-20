#include "crl_dirp/core/distributions.hpp"
#include "crl_dirp/core/instance.hpp"

#include <algorithm>
#include <cmath>

namespace crl_dirp
{

DiscreteDistribution normToDiscreteIndividual(double mean, double std_dev, int stepSize, double cap)
{
	const int lb = static_cast<int>(std::max(std::floor((mean - 3.0 * std_dev) / stepSize) * stepSize, 0.0));
	const int ub = static_cast<int>(std::min(std::ceil((mean + 3.0 * std_dev) / stepSize) * stepSize, cap));

	const int dim = (ub - lb) / stepSize + 1;
	DiscreteDistribution ret(static_cast<std::size_t>(dim), std::vector<double>(2, 0.0));

	double prevCumulative = 0.0;
	const double sqrt2 = std::sqrt(2.0);
	const double halfIncr = static_cast<double>(stepSize) / 2.0;

	std::size_t idx = 0;
	for (int val = lb; val < ub; val += stepSize, ++idx)
	{
		const double zScore = ((static_cast<double>(val) + halfIncr) - mean) / std_dev;
		const double currCumulative = std::erfc(-zScore / sqrt2) / 2.0;

		ret[idx][0] = static_cast<double>(val);
		ret[idx][1] = currCumulative - prevCumulative;
		prevCumulative = currCumulative;
	}

	ret[idx][0] = static_cast<double>(ub);
	ret[idx][1] = std::max(0.0, 1.0 - prevCumulative);
	return ret;
}

std::vector<DiscreteDistribution> normToDiscrete(const Instance &dat, int stepSize)
{
	std::vector<DiscreteDistribution> discreteMatrix;
	discreteMatrix.reserve(static_cast<std::size_t>(dat.numSupp + dat.numCust));

	for (int i = 0; i < dat.numSupp; ++i)
	{
		discreteMatrix.push_back(normToDiscreteIndividual(static_cast<double>(dat.expSupp[i]), dat.sqrSupp[i], stepSize));
	}
	for (int j = 0; j < dat.numCust; ++j)
	{
		discreteMatrix.push_back(normToDiscreteIndividual(static_cast<double>(dat.expDem[j]), dat.sqrDem[j], stepSize));
	}
	return discreteMatrix;
}

int sampleDiscrete(
  const DiscreteDistribution &discreteArray, std::mt19937 &gen, std::uniform_real_distribution<> &stdUnif)
{
	const double u = stdUnif(gen);
	double cumulative = 0.0;
	for (const auto &entry : discreteArray)
	{
		cumulative += entry[1];
		if (cumulative >= u)
		{
			return static_cast<int>(entry[0]);
		}
	}
	return static_cast<int>(discreteArray.back()[0]);
}

} // namespace crl_dirp
