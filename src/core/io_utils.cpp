#include "crl_dirp/core/io_utils.hpp"

#include <chrono>
#include <ctime>
#include <stdexcept>

namespace crl_dirp
{

std::ostream &now(std::ostream &out)
{
	const std::time_t secs = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
	std::tm local_tm{};
#if defined(_WIN32)
	localtime_s(&local_tm, &secs);
#else
	localtime_r(&secs, &local_tm);
#endif
	out << std::put_time(&local_tm, "%c");
	return out;
}

std::vector<double> readDoubleVector(const std::string &fileName, int dim)
{
	std::ifstream in(fileName);
	if (!in.is_open())
	{
		throw std::runtime_error("Failed to open input file: " + fileName);
	}
	std::vector<double> ret(static_cast<std::size_t>(dim), 0.0);
	for (int i = 0; i < dim; ++i)
	{
		in >> ret[i];
	}
	return ret;
}

std::vector<std::vector<int>> readIntMatrix(const std::string &fileName, int dim1, int dim2)
{
	std::ifstream in(fileName);
	if (!in.is_open())
	{
		throw std::runtime_error("Failed to open input file: " + fileName);
	}
	std::vector<std::vector<int>> ret(
	  static_cast<std::size_t>(dim1), std::vector<int>(static_cast<std::size_t>(dim2), 0));
	for (int i = 0; i < dim1; ++i)
	{
		for (int j = 0; j < dim2; ++j)
		{
			in >> ret[i][j];
		}
	}
	return ret;
}

void saveWeights(const VfaWeights &V, int numCust, int numCar, int inst)
{
	const std::string suffix =
	  "_" + std::to_string(numCust) + "_" + std::to_string(numCar) + "_" + std::to_string(inst) + ".txt";
	saveData("wLinear" + suffix, V.wLinear);
	saveData("wPower" + suffix, V.wPower);
	saveData("wSqrt" + suffix, V.wSqrt);
	saveData("wTrip" + suffix, V.wTrip);
}

VfaWeights loadWeights(const std::string &prefix, int numCust, int numCar, int inst)
{
	const int size = 1 + numCust;
	const std::string suffix =
	  "_" + std::to_string(numCust) + "_" + std::to_string(numCar) + "_" + std::to_string(inst) + ".txt";
	VfaWeights V(static_cast<std::size_t>(numCust));
	V.wLinear = readDoubleVector(prefix + "wLinear" + suffix, size);
	V.wPower = readDoubleVector(prefix + "wPower" + suffix, size);
	V.wSqrt = readDoubleVector(prefix + "wSqrt" + suffix, size);
	V.wTrip = readDoubleVector(prefix + "wTrip" + suffix, size);
	return V;
}

} // namespace crl_dirp
