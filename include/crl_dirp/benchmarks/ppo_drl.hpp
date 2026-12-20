#pragma once

#include "crl_dirp/core/costs.hpp"
#include "crl_dirp/core/instance.hpp"
#include "crl_dirp/core/results.hpp"
#include "crl_dirp/core/state_info.hpp"

#include <random>
#include <tuple>

namespace crl_dirp
{

/// Average constraint-violation penalties recorded during PPO evaluation (Appendix A).
struct PenaltySummary
{
	double penalty_for_buy = 0.0;
	double penalty_for_truck = 0.0;
};

/// Hyperparameters for the continuous-action PPO benchmark (Appendix A, Table A.1).
struct PpoConfig
{
	int num_envs = 20;
	int rollout_steps = 200;
	int total_timesteps = 1'000'000;
	int num_mini_batches = 20;
	int num_epochs = 5;
	double actor_lr = 1e-4;
	double critic_lr = 5e-5;
	double lr_decay = 0.997;
	double std_multiplier_init = 0.25;
	double std_decay = 0.997;
	double clip_param = 0.15;
	double gae_lambda = 0.8;
	int sim_periods = 100'000;
	int sim_warmup = 1'000;
	int torch_seed = 42;
	bool verbose = true;
};

/// Trains and evaluates the continuous-action PPO baseline with Lagrangian penalties (Appendix A).
/// Returns {results, penalties, train_time_sec}.
std::tuple<Results, PenaltySummary, double> runPpoDrl(const Instance &dat, const Costs &costs,
  const StateInfo &stateInf, std::mt19937 &gen, std::uniform_real_distribution<> &stdUnif, const PpoConfig &cfg = {});

} // namespace crl_dirp
