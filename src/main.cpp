// CLI entry point for CRL-DIRP (Hasturk et al., Transportation Research Part E, 2026).
// Dispatches to CRL, LCRL, exact Value Iteration, (s,S), PO2, or optional LibTorch PPO.

#include "crl_dirp/benchmarks/power_of_two.hpp"
#include "crl_dirp/benchmarks/ss_policy.hpp"
#include "crl_dirp/benchmarks/value_iteration.hpp"
#include "crl_dirp/core/costs.hpp"
#include "crl_dirp/core/instance.hpp"
#include "crl_dirp/core/io_utils.hpp"
#include "crl_dirp/core/state_info.hpp"
#include "crl_dirp/crl/crl_learner.hpp"
#include "crl_dirp/crl/evaluator.hpp"

#ifdef CRL_HAS_PPO
#include "crl_dirp/benchmarks/ppo_drl.hpp"
#endif

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

using namespace crl_dirp;

struct CliOptions
{
	std::string method = "crl";
	std::string preset = "standard";
	int customers = 9;
	int vehicles = 5;
	int instances = 1;
	int seed = 1;
	int t_roll = 1;
	int scenarios = 20;
	int sim_periods = -1;
	int sim_replications = -1;
	bool save_outputs = false;
	bool help = false;
};

void printUsage(const char *prog)
{
	std::cout << "Usage: " << prog << " [options]\n\n"
	          << "Constrained Reinforcement Learning for the Dynamic Inventory Routing Problem\n"
	          << "(Hasturk et al., Transportation Research Part E, 2026)\n\n"
	          << "Options:\n"
	          << "  --method <crl|lcrl|vi|ss|po2|ppo>   Solution method to run (default: crl)\n"
	          << "  --preset <standard|kaynov|kaynov_small|toy>\n"
	          << "                                      Instance generator preset (default: standard)\n"
	          << "  --customers <N>                     Number of customers (default: 9)\n"
	          << "  --vehicles <q>                      Fleet size (default: 5)\n"
	          << "  --instances <K>                     Number of instances to run (default: 1)\n"
	          << "  --seed <S>                          Starting RNG seed (default: 1)\n"
	          << "  --t-roll <T>                        LCRL lookahead horizon (default: 1)\n"
	          << "  --scenarios <Omega>                 LCRL scenario count (default: 20)\n"
	          << "  --sim-periods <P>                   Override simulation periods per replication\n"
	          << "  --sim-replications <R>              Override simulation replications\n"
	          << "  --save-outputs                      Write summary/weights .txt outputs\n"
	          << "  --help                              Show this help message\n\n"
	          << "Optional benchmarks:\n"
	          << "  LibTorch (PPO/DRL): "
#ifdef CRL_HAS_PPO
	          << "ENABLED\n"
#else
	          << "DISABLED (configure with -DCRL_BUILD_PPO=ON)\n"
#endif
	  ;
}

InstancePreset parsePreset(const std::string &name)
{
	if (name == "standard")
	{
		return InstancePreset::Standard;
	}
	if (name == "kaynov")
	{
		return InstancePreset::Kaynov;
	}
	if (name == "kaynov_small")
	{
		return InstancePreset::KaynovSmall;
	}
	if (name == "toy")
	{
		return InstancePreset::Toy;
	}
	throw std::invalid_argument("Unknown preset: " + name);
}

CliOptions parseArgs(int argc, char *argv[])
{
	CliOptions opts;
	for (int i = 1; i < argc; ++i)
	{
		const std::string arg = argv[i];
		auto requireValue = [&](const std::string &flag) -> std::string
		{
			if (i + 1 >= argc)
			{
				throw std::invalid_argument("Missing value for " + flag);
			}
			return argv[++i];
		};

		if (arg == "--help" || arg == "-h")
		{
			opts.help = true;
		}
		else if (arg == "--method")
		{
			opts.method = requireValue(arg);
		}
		else if (arg == "--preset")
		{
			opts.preset = requireValue(arg);
		}
		else if (arg == "--customers")
		{
			opts.customers = std::stoi(requireValue(arg));
		}
		else if (arg == "--vehicles")
		{
			opts.vehicles = std::stoi(requireValue(arg));
		}
		else if (arg == "--instances")
		{
			opts.instances = std::stoi(requireValue(arg));
		}
		else if (arg == "--seed")
		{
			opts.seed = std::stoi(requireValue(arg));
		}
		else if (arg == "--t-roll")
		{
			opts.t_roll = std::stoi(requireValue(arg));
		}
		else if (arg == "--scenarios")
		{
			opts.scenarios = std::stoi(requireValue(arg));
		}
		else if (arg == "--sim-periods")
		{
			opts.sim_periods = std::stoi(requireValue(arg));
		}
		else if (arg == "--sim-replications")
		{
			opts.sim_replications = std::stoi(requireValue(arg));
		}
		else if (arg == "--save-outputs")
		{
			opts.save_outputs = true;
		}
		else
		{
			throw std::invalid_argument("Unknown option: " + arg);
		}
	}
	return opts;
}

} // namespace

int main(int argc, char *argv[])
{
	try
	{
		const CliOptions opts = parseArgs(argc, argv);
		if (opts.help)
		{
			printUsage(argv[0]);
			return EXIT_SUCCESS;
		}

		const InstancePreset preset = parsePreset(opts.preset);
		const Costs costs = (preset == InstancePreset::Kaynov || preset == InstancePreset::KaynovSmall)
		                      ? Costs::kaynovDefault()
		                      : Costs::paperDefault();

		const int numSupp = 1;
		const std::vector<int> numCar{opts.vehicles};
		constexpr int stepSize = 1;
		std::uniform_real_distribution<> stdUnif(0.0, 1.0);

		for (int idx = 0; idx < opts.instances; ++idx)
		{
			const int inst = opts.seed + idx;
			std::cout << "=== Instance " << inst << " | method=" << opts.method << " | preset=" << opts.preset
			          << " | N=" << opts.customers << " | q=" << opts.vehicles << " ===\n";

			std::mt19937 gen(static_cast<std::mt19937::result_type>(inst));
			const Instance dat = generateInstance(preset, numSupp, opts.customers, numCar, gen, stdUnif, false);
			const StateInfo stateInf(stepSize, dat);

			std::cout << "Vehicle capacity: " << dat.carCap << " | State space size: " << stateInf.stateSize
			          << (stateInf.enumerated ? " (enumerated)" : " (implicit)") << "\n";

			const std::string tag = std::to_string(dat.numCust) + "_" + std::to_string(dat.numCar[0]) + ".txt";

			if (opts.method == "vi")
			{
				ViConfig viCfg;
				viCfg.save_outputs = opts.save_outputs;

				SimConfig simCfg;
				if (opts.sim_periods > 0)
				{
					simCfg.periods_per_replication = opts.sim_periods;
				}
				if (opts.sim_replications > 0)
				{
					simCfg.replications = opts.sim_replications;
				}

				const auto t0 = std::chrono::high_resolution_clock::now();
				auto [vPre, vPost, policiesOpt] = valueIterationUndiscounted(dat, costs, stateInf, inst, viCfg);
				const double solveSec = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
				(void)vPre;
				(void)vPost;

				const Results r = simulateValueIterationPolicy(dat, costs, stateInf, gen, stdUnif, policiesOpt, simCfg);
				if (opts.save_outputs)
				{
					appendRowToFile("VIData_" + tag, std::vector<double>{static_cast<double>(inst), r.average, solveSec,
					                                   r.taverage, r.hsaverage, r.hcaverage, r.lsaverage, r.saverage});
				}
			}
			else if (opts.method == "crl")
			{
				CrlConfig crlCfg;
				const auto t0 = std::chrono::high_resolution_clock::now();
				auto [V, finalInv] = trainCrl(dat, costs, stateInf, gen, stdUnif, crlCfg);
				const double trainSec = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
				(void)finalInv;

				if (opts.save_outputs)
				{
					saveWeights(V, dat.numCust, dat.numCar[0], inst);
				}

				SimConfig simCfg;
				simCfg.periods_per_replication = (opts.sim_periods > 0) ? opts.sim_periods : 60'000;
				simCfg.replications = (opts.sim_replications > 0) ? opts.sim_replications : 1;
				simCfg.warmup_periods = 1'000;

				const Results r = evaluateCrl(dat, costs, stateInf, gen, stdUnif, inst, V, simCfg);
				if (opts.save_outputs)
				{
					appendRowToFile("RLData_" + tag, std::vector<double>{static_cast<double>(inst), r.average, trainSec,
					                                   r.taverage, r.hsaverage, r.hcaverage, r.lsaverage, r.saverage, r.solTime});
				}
			}
			else if (opts.method == "lcrl")
			{
				LcrlConfig lcrlCfg;
				lcrlCfg.t_roll = opts.t_roll;
				lcrlCfg.scenarios = opts.scenarios;
				if (opts.sim_periods > 0)
				{
					lcrlCfg.sim.periods_per_replication = opts.sim_periods;
				}
				if (opts.sim_replications > 0)
				{
					lcrlCfg.sim.replications = opts.sim_replications;
				}
				const Results r = evaluateLcrl(dat, costs, stateInf, gen, stdUnif, inst, std::nullopt, lcrlCfg);
				if (opts.save_outputs)
				{
					appendRowToFile("LCRLData_" + tag, std::vector<double>{static_cast<double>(inst), r.average, r.solTime,
					                                     r.taverage, r.hsaverage, r.hcaverage, r.lsaverage, r.saverage});
				}
			}
			else if (opts.method == "ss")
			{
				SsConfig ssCfg;
				auto [r, lb, simTime] = runSsPolicy(dat, costs, stateInf, gen, stdUnif, ssCfg);
				if (opts.save_outputs)
				{
					appendRowToFile(
					  "SSData_" + tag, std::vector<double>{static_cast<double>(inst), r.average, r.solTime, r.taverage,
					                     r.hsaverage, r.hcaverage, r.lsaverage, r.saverage, lb, simTime});
				}
			}
			else if (opts.method == "po2")
			{
				Po2Config po2Cfg;
				auto [r, lb, simTime] = runPowerOfTwo(dat, costs, stateInf, gen, stdUnif, po2Cfg);
				if (opts.save_outputs)
				{
					appendRowToFile(
					  "P2Data_" + tag, std::vector<double>{static_cast<double>(inst), r.average, r.solTime, r.taverage,
					                     r.hsaverage, r.hcaverage, r.lsaverage, r.saverage, lb, simTime});
				}
			}
			else if (opts.method == "ppo")
			{
#ifdef CRL_HAS_PPO
				PpoConfig ppoCfg;
				if (opts.sim_periods > 0)
				{
					ppoCfg.sim_periods = opts.sim_periods;
				}
				auto [r, pen, trainSec] = runPpoDrl(dat, costs, stateInf, gen, stdUnif, ppoCfg);
				if (opts.save_outputs)
				{
					appendRowToFile("DRLData_" + tag,
					  std::vector<double>{static_cast<double>(inst), r.average, trainSec, r.taverage, r.hsaverage, r.hcaverage,
					    r.lsaverage, r.saverage, pen.penalty_for_buy, pen.penalty_for_truck});
				}
#else
				std::cerr << "Error: 'ppo' requires LibTorch. Reconfigure with -DCRL_BUILD_PPO=ON.\n";
				return EXIT_FAILURE;
#endif
			}
			else
			{
				std::cerr << "Error: unknown method '" << opts.method << "'. Use --help for options.\n";
				return EXIT_FAILURE;
			}
		}
		return EXIT_SUCCESS;
	}
	catch (const std::exception &e)
	{
		std::cerr << "Fatal error: " << e.what() << '\n';
		return EXIT_FAILURE;
	}
}
