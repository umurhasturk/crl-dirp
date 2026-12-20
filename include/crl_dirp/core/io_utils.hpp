#pragma once

#include "crl_dirp/core/vfa_weights.hpp"

#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace crl_dirp
{

/// Stream manipulator writing the current local timestamp.
std::ostream &now(std::ostream &out);

/// Computes the arithmetic mean of a 1D vector.
template <typename T> double vectorAverage(const std::vector<T> &v)
{
	if (v.empty())
	{
		return 0.0;
	}
	return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
}

/// Computes the arithmetic mean of all elements in a 2D vector.
template <typename T> double vectorAverage2D(const std::vector<std::vector<T>> &v)
{
	double sum = 0.0;
	std::size_t count = 0;
	for (const auto &row : v)
	{
		sum = std::accumulate(row.begin(), row.end(), sum);
		count += row.size();
	}
	return count == 0 ? 0.0 : sum / static_cast<double>(count);
}

/// Prepends a scalar to a copy of vec.
template <typename T> std::vector<T> prependScalar(const T &scalar, const std::vector<T> &vec)
{
	std::vector<T> ret;
	ret.reserve(vec.size() + 1);
	ret.push_back(scalar);
	ret.insert(ret.end(), vec.begin(), vec.end());
	return ret;
}

/// Concatenates two vectors.
template <typename T> std::vector<T> concatVectors(const std::vector<T> &a, const std::vector<T> &b)
{
	std::vector<T> ret;
	ret.reserve(a.size() + b.size());
	ret.insert(ret.end(), a.begin(), a.end());
	ret.insert(ret.end(), b.begin(), b.end());
	return ret;
}

/// Writes a 1D vector to a text file (truncating existing content).
template <typename T> void saveData(const std::string &fileName, const std::vector<T> &vec)
{
	std::ofstream out(fileName, std::ios::trunc);
	out << std::fixed << std::setprecision(9);
	for (const auto &val : vec)
	{
		out << val << '\n';
	}
}

/// Writes a 2D vector to a whitespace-delimited text file (truncating existing content).
template <typename T> void saveData(const std::string &fileName, const std::vector<std::vector<T>> &mat)
{
	std::ofstream out(fileName, std::ios::trunc);
	out << std::fixed << std::setprecision(9);
	for (const auto &row : mat)
	{
		for (const auto &val : row)
		{
			out << val << ' ';
		}
		out << '\n';
	}
}

/// Appends a single row of values to a whitespace-delimited text file.
template <typename T> void appendRowToFile(const std::string &fileName, const std::vector<T> &row)
{
	std::ofstream out(fileName, std::ios::app);
	out << std::fixed << std::setprecision(9);
	for (const auto &val : row)
	{
		out << val << ' ';
	}
	out << '\n';
}

/// Prints a labeled 1D vector to stdout.
template <typename T> void printVector(const std::string &label, const std::vector<T> &vec)
{
	std::cout << label << ":\n";
	for (const auto &val : vec)
	{
		std::cout << val << ' ';
	}
	std::cout << '\n';
}

/// Prints a labeled 2D vector to stdout.
template <typename T> void printMatrix(const std::string &label, const std::vector<std::vector<T>> &mat)
{
	std::cout << label << ":\n";
	for (const auto &row : mat)
	{
		for (const auto &val : row)
		{
			std::cout << val << ' ';
		}
		std::cout << '\n';
	}
	std::cout << '\n';
}

std::vector<double> readDoubleVector(const std::string &fileName, int dim);
std::vector<std::vector<int>> readIntMatrix(const std::string &fileName, int dim1, int dim2);
void saveWeights(const VfaWeights &V, int numCust, int numCar, int inst);
VfaWeights loadWeights(const std::string &prefix, int numCust, int numCar, int inst);

} // namespace crl_dirp
