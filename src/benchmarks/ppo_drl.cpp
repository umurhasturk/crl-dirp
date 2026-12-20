// Continuous-action PPO benchmark implemented with LibTorch (Appendix A, Table A.1).
// Uses normalized actions and Lagrangian penalties for supplier-inventory and fleet-size
// violations, mirroring the feasibility trade-off discussed in Section 4 / Appendix A.

#include "crl_dirp/benchmarks/ppo_drl.hpp"
#include "crl_dirp/core/distributions.hpp"
#include "crl_dirp/core/io_utils.hpp"

#include <torch/torch.h>

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numbers>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace crl_dirp
{

namespace
{

std::string formatFloat(float value, int precision = 3)
{
	std::ostringstream oss;
	oss << std::fixed << std::setprecision(precision) << value;
	std::string str = oss.str();
	const std::size_t lastNonZero = str.find_last_not_of('0');
	if (lastNonZero != std::string::npos && lastNonZero > str.find('.'))
	{
		str.erase(lastNonZero + 1);
	}
	if (!str.empty() && str.back() == '.')
	{
		str.pop_back();
	}
	return str;
}

std::string formatTensor(const torch::Tensor &tensor, int precision = 3)
{
	std::ostringstream oss;
	oss << "[ ";
	for (int64_t i = 0; i < tensor.numel(); ++i)
	{
		if (i > 0)
		{
			oss << ' ';
		}
		oss << formatFloat(tensor[i].item<float>(), precision);
	}
	oss << " ]";
	return oss.str();
}

struct Actor : torch::nn::Module
{
	torch::nn::Linear fc1, fc2, fc3, fc4, fc_mean, fc_std;
	torch::optim::Adam optimizer;

	Actor(int dim, double lr)
	  : fc1(register_module("fc1", torch::nn::Linear(dim, 256))),
	    fc2(register_module("fc2", torch::nn::Linear(256, 128))),
	    fc3(register_module("fc3", torch::nn::Linear(128, 128))),
	    fc4(register_module("fc4", torch::nn::Linear(128, 128))),
	    fc_mean(register_module("fc_mean", torch::nn::Linear(128, dim))),
	    fc_std(register_module("fc_std", torch::nn::Linear(128, dim))),
	    optimizer(this->parameters(), torch::optim::AdamOptions(lr))
	{
	}

	std::tuple<torch::Tensor, torch::Tensor> forward(torch::Tensor x)
	{
		x = torch::relu(fc1(x));
		x = torch::relu(fc2(x));
		x = torch::relu(fc3(x));
		x = torch::relu(fc4(x));
		return {torch::sigmoid(fc_mean(x)), torch::sigmoid(fc_std(x))};
	}
};

struct Critic : torch::nn::Module
{
	torch::nn::Linear fc1, fc2, fc3, fc4, fc5;
	torch::optim::Adam optimizer;

	Critic(int dim, double lr)
	  : fc1(register_module("fc1", torch::nn::Linear(dim, 256))),
	    fc2(register_module("fc2", torch::nn::Linear(256, 128))),
	    fc3(register_module("fc3", torch::nn::Linear(128, 128))),
	    fc4(register_module("fc4", torch::nn::Linear(128, 128))), fc5(register_module("fc5", torch::nn::Linear(128, 1))),
	    optimizer(this->parameters(), torch::optim::AdamOptions(lr))
	{
	}

	torch::Tensor forward(torch::Tensor x)
	{
		x = torch::relu(fc1(x));
		x = torch::relu(fc2(x));
		x = torch::relu(fc3(x));
		x = torch::relu(fc4(x));
		return fc5->forward(x);
	}
};

struct BatchData
{
	std::vector<std::vector<torch::Tensor>> states;
	std::vector<std::vector<torch::Tensor>> actions;
	std::vector<std::vector<torch::Tensor>> log_probs;
	std::vector<std::vector<double>> rewards;
	std::vector<std::vector<torch::Tensor>> next_states;

	BatchData(int n, int m)
	  : states(static_cast<std::size_t>(n), std::vector<torch::Tensor>(static_cast<std::size_t>(m))),
	    actions(static_cast<std::size_t>(n), std::vector<torch::Tensor>(static_cast<std::size_t>(m))),
	    log_probs(static_cast<std::size_t>(n), std::vector<torch::Tensor>(static_cast<std::size_t>(m))),
	    rewards(static_cast<std::size_t>(n), std::vector<double>(static_cast<std::size_t>(m), 0.0)),
	    next_states(static_cast<std::size_t>(n), std::vector<torch::Tensor>(static_cast<std::size_t>(m)))
	{
	}
};

struct RewardComponents
{
	double transport_costs = 0.0;
	double hs_costs = 0.0;
	double hc_costs = 0.0;
	double lost_sales = 0.0;
	double sales_revenue = 0.0;
	double penalty_for_buy = 0.0;
	double penalty_for_truck = 0.0;

	double total() const
	{
		return sales_revenue + transport_costs + hs_costs + hc_costs + lost_sales + penalty_for_buy + penalty_for_truck;
	}
};

torch::Tensor sampleAction(const torch::Tensor &means, const torch::Tensor &stds)
{
	torch::NoGradGuard no_grad;
	return means + stds * torch::randn_like(means);
}

torch::Tensor calculateLogProbs(const torch::Tensor &actions, const torch::Tensor &means, const torch::Tensor &stds)
{
	const torch::Tensor var = stds.pow(2) + 1e-10;
	const torch::Tensor logProbs = -0.5 * ((actions - means).pow(2) / var + torch::log(2.0 * std::numbers::pi * var));
	return logProbs.sum(-1);
}

torch::Tensor resetEnvironment(const Instance &dat)
{
	return torch::full({1 + dat.numCust}, 0.5);
}

RewardComponents applyActionTensor(
  torch::Tensor &currentInvInit, const torch::Tensor &actions, const Instance &dat, const Costs &costs)
{
	RewardComponents rewards;
	torch::Tensor currentInv = currentInvInit.clone();

	const double sellAmount = actions[0].item<double>() * dat.suppInvCap[0];
	if (sellAmount > 1.0)
	{
		rewards.sales_revenue += costs.s * sellAmount;
		currentInv[0] = currentInv[0] - actions[0];
	}

	int usedTrucks = 0;
	for (int j = 0; j < dat.numCust; ++j)
	{
		const double invSent = actions[j + 1].item<double>() * dat.custInvCap[j];
		if (invSent > 2.0)
		{
			const double tc = costs.W + dat.dist[0][j + 1] * 2.0 * costs.w;
			double rem = invSent;
			while (rem > 0.0)
			{
				rewards.transport_costs -= tc;
				rem -= dat.carCap;
				usedTrucks++;
			}
			currentInv[j + 1] = torch::clamp(currentInv[j + 1] + actions[j + 1], 0.0, 1.0);
			currentInv[0] = currentInv[0] - invSent / dat.suppInvCap[0];
		}
	}

	if (currentInv[0].item<double>() < 0.0)
	{
		rewards.penalty_for_buy -= (-currentInv[0].item<double>()) * dat.suppInvCap[0] * costs.pb;
		currentInv[0] = 0.0;
	}
	rewards.penalty_for_truck -= costs.pt * std::max(0, usedTrucks - dat.numCar[0]);

	currentInvInit.copy_(currentInv);
	return rewards;
}

std::tuple<torch::Tensor, RewardComponents> stepEnvironment(torch::Tensor currentInv, const torch::Tensor &action,
  const Instance &dat, const Costs &costs, const StateInfo &stateInf, std::mt19937 &gen,
  std::uniform_real_distribution<> &stdUnif)
{
	RewardComponents rewards = applyActionTensor(currentInv, action, dat, costs);

	const int suppRealized = sampleDiscrete(stateInf.discreteMatrix[0], gen, stdUnif);
	currentInv[0] = currentInv[0] + static_cast<double>(suppRealized) / dat.suppInvCap[0];
	const double excess = std::max(currentInv[0].item<double>() - 1.0, 0.0);
	rewards.sales_revenue += costs.s * excess * dat.suppInvCap[0];
	currentInv[0] = torch::clamp(currentInv[0], 0.0, 1.0);
	rewards.hs_costs -= costs.hs * currentInv[0].item<double>() * dat.suppInvCap[0];

	for (int i = 0; i < dat.numCust; ++i)
	{
		const int dem = sampleDiscrete(stateInf.discreteMatrix[1 + i], gen, stdUnif);
		currentInv[i + 1] = currentInv[i + 1] - static_cast<double>(dem) / dat.custInvCap[i];
		rewards.lost_sales -= costs.ls * std::max(-currentInv[i + 1].item<double>(), 0.0) * dat.custInvCap[i];
		currentInv[i + 1] = torch::clamp(currentInv[i + 1], 0.0, 1.0);
		rewards.hc_costs -= costs.h * currentInv[i + 1].item<double>() * dat.custInvCap[i];
	}
	return {currentInv, rewards};
}

torch::Tensor computeGae(const torch::Tensor &rewards, const torch::Tensor &values, const torch::Tensor &nextValues,
  double gamma, double lambda)
{
	const torch::Tensor deltas = rewards + gamma * nextValues - values;
	torch::Tensor advantages = torch::zeros_like(deltas);
	torch::Tensor gae = torch::zeros({1}, deltas.options());
	for (int64_t i = deltas.size(0) - 1; i >= 0; --i)
	{
		gae = deltas[i] + gamma * lambda * gae;
		advantages[i] = gae.item<float>();
	}
	return advantages;
}

void updatePolicy(std::shared_ptr<Actor> &actor, std::shared_ptr<Critic> &critic, const BatchData &batch,
  double stdMultiplier, std::mt19937 &gen, const PpoConfig &cfg)
{
	constexpr double discount = 1.0;

	std::vector<torch::Tensor> flatStates, flatActions, flatLogProbs, flatNextStates;
	std::vector<double> flatRewards;
	for (std::size_t i = 0; i < batch.states.size(); ++i)
	{
		flatStates.insert(flatStates.end(), batch.states[i].begin(), batch.states[i].end());
		flatActions.insert(flatActions.end(), batch.actions[i].begin(), batch.actions[i].end());
		flatLogProbs.insert(flatLogProbs.end(), batch.log_probs[i].begin(), batch.log_probs[i].end());
		flatRewards.insert(flatRewards.end(), batch.rewards[i].begin(), batch.rewards[i].end());
		flatNextStates.insert(flatNextStates.end(), batch.next_states[i].begin(), batch.next_states[i].end());
	}

	const torch::Tensor states = torch::stack(flatStates).detach();
	const torch::Tensor actions = torch::stack(flatActions).detach();
	const torch::Tensor oldLogProbs = torch::stack(flatLogProbs).detach();
	const torch::Tensor rewards = torch::tensor(flatRewards, torch::kFloat32).detach();
	const torch::Tensor nextStates = torch::stack(flatNextStates).detach();

	const torch::Tensor currentValues = critic->forward(states).squeeze(-1).detach();
	const torch::Tensor nextValues = critic->forward(nextStates).squeeze(-1).detach();

	torch::Tensor advantages = computeGae(rewards, currentValues, nextValues, discount, cfg.gae_lambda).detach();
	const torch::Tensor returns = advantages + currentValues;
	advantages = (advantages - advantages.mean()) / (advantages.std(false) + 1e-8);

	const int64_t batchSize = states.size(0);
	const int64_t miniBatchSize = std::max<int64_t>(1, batchSize / std::max(1, cfg.num_mini_batches));

	for (int epoch = 0; epoch < cfg.num_epochs; ++epoch)
	{
		std::vector<int64_t> indices(static_cast<std::size_t>(batchSize));
		std::iota(indices.begin(), indices.end(), 0);
		std::shuffle(indices.begin(), indices.end(), gen);

		for (int64_t i = 0; i < batchSize; i += miniBatchSize)
		{
			const int64_t end = std::min(i + miniBatchSize, batchSize);
			std::vector<int64_t> mbIndices(indices.begin() + i, indices.begin() + end);
			const torch::Tensor idxTensor = torch::tensor(mbIndices, torch::kInt64);

			const torch::Tensor mbStates = states.index({idxTensor});
			const torch::Tensor mbActions = actions.index({idxTensor});
			const torch::Tensor mbOldLogProbs = oldLogProbs.index({idxTensor});
			const torch::Tensor mbAdvantages = advantages.index({idxTensor});
			const torch::Tensor mbReturns = returns.index({idxTensor});

			actor->optimizer.zero_grad();
			critic->optimizer.zero_grad();

			auto [newMeans, newStds] = actor->forward(mbStates);
			newStds = newStds * stdMultiplier;

			const torch::Tensor currLogProbs = calculateLogProbs(mbActions, newMeans, newStds);
			const torch::Tensor ratios = torch::exp(currLogProbs - mbOldLogProbs);
			const torch::Tensor surr1 = ratios * mbAdvantages;
			const torch::Tensor surr2 = torch::clamp(ratios, 1.0 - cfg.clip_param, 1.0 + cfg.clip_param) * mbAdvantages;

			const torch::Tensor entropy =
			  -torch::sum(newMeans * torch::log(newMeans + 1e-8) + (1.0 - newMeans) * torch::log(1.0 - newMeans + 1e-8), -1)
			     .mean();
			const torch::Tensor actorLoss = -torch::min(surr1, surr2).mean() + 0.01 * entropy;
			actorLoss.backward();
			actor->optimizer.step();

			const torch::Tensor predValues = critic->forward(mbStates).squeeze(-1);
			const torch::Tensor criticLoss = torch::mse_loss(predValues, mbReturns);
			criticLoss.backward();
			critic->optimizer.step();
		}
	}

	if (cfg.verbose)
	{
		auto [finalMeans, finalStds] = actor->forward(states);
		finalStds = finalStds * stdMultiplier;
		const torch::Tensor finalLogProbs = calculateLogProbs(actions, finalMeans, finalStds);
		const torch::Tensor finalRatios = torch::exp(finalLogProbs - oldLogProbs);
		const torch::Tensor finalSurr1 = finalRatios * advantages;
		const torch::Tensor finalSurr2 = torch::clamp(finalRatios, 1.0 - cfg.clip_param, 1.0 + cfg.clip_param) * advantages;
		const torch::Tensor finalActorLoss = -torch::min(finalSurr1, finalSurr2).mean();
		const torch::Tensor finalCriticLoss = torch::mse_loss(critic->forward(states).squeeze(-1), returns);
		std::cout << "Update - Actor Loss: " << finalActorLoss.item<double>()
		          << ", Critic Loss: " << finalCriticLoss.item<double>() << '\n';
	}
}

std::tuple<Results, PenaltySummary> simulateDrlPolicy(const Instance &dat, const Costs &costs,
  const StateInfo &stateInf, std::mt19937 &gen, std::uniform_real_distribution<> &stdUnif,
  const std::shared_ptr<Actor> &actor, double stdMultiplier, const PpoConfig &cfg)
{
	const int warmUp = std::min(cfg.sim_warmup, std::max(0, cfg.sim_periods - 1));
	torch::Tensor state = resetEnvironment(dat);

	std::vector<double> totalRewards, transportCosts, hsCosts, hcCosts, lostSales, salesRevenue;
	std::vector<double> penaltyBuy, penaltyTruck;

	for (int t = 0; t < cfg.sim_periods; ++t)
	{
		auto [means, stds] = actor->forward(state);
		stds = stds * stdMultiplier;
		const torch::Tensor action = sampleAction(means, stds);
		auto [nextState, rewards] = stepEnvironment(state, action, dat, costs, stateInf, gen, stdUnif);

		if (t >= warmUp)
		{
			totalRewards.push_back(rewards.total());
			transportCosts.push_back(rewards.transport_costs);
			hsCosts.push_back(rewards.hs_costs);
			hcCosts.push_back(rewards.hc_costs);
			lostSales.push_back(rewards.lost_sales);
			salesRevenue.push_back(rewards.sales_revenue);
			penaltyBuy.push_back(rewards.penalty_for_buy);
			penaltyTruck.push_back(rewards.penalty_for_truck);
		}
		state = nextState;
	}

	Results results(vectorAverage(totalRewards), vectorAverage(transportCosts), vectorAverage(hsCosts),
	  vectorAverage(hcCosts), vectorAverage(lostSales), vectorAverage(salesRevenue));
	PenaltySummary penalties{vectorAverage(penaltyBuy), vectorAverage(penaltyTruck)};

	if (cfg.verbose)
	{
		std::cout << "PPO average reward: " << results.average << " (t=" << results.taverage << ", hs=" << results.hsaverage
		          << ", hc=" << results.hcaverage << ", ls=" << results.lsaverage << ", s=" << results.saverage
		          << ", pb=" << penalties.penalty_for_buy << ", pt=" << penalties.penalty_for_truck << ")\n";
	}
	return {results, penalties};
}

} // namespace

std::tuple<Results, PenaltySummary, double> runPpoDrl(const Instance &dat, const Costs &costs,
  const StateInfo &stateInf, std::mt19937 &gen, std::uniform_real_distribution<> &stdUnif, const PpoConfig &cfg)
{
	const auto start = std::chrono::high_resolution_clock::now();
	torch::manual_seed(cfg.torch_seed);

	auto actor = std::make_shared<Actor>(dat.numCust + 1, cfg.actor_lr);
	auto critic = std::make_shared<Critic>(dat.numCust + 1, cfg.critic_lr);

	double stdMultiplier = cfg.std_multiplier_init;
	const int numUpdates = std::max(1, cfg.total_timesteps / (cfg.num_envs * cfg.rollout_steps));

	auto actorScheduler = torch::optim::StepLR(actor->optimizer, 1000, cfg.lr_decay);
	auto criticScheduler = torch::optim::StepLR(critic->optimizer, 1000, cfg.lr_decay);

	std::vector<torch::Tensor> states(static_cast<std::size_t>(cfg.num_envs));
	for (int i = 0; i < cfg.num_envs; ++i)
	{
		states[i] = resetEnvironment(dat);
	}

	torch::Tensor prevState = resetEnvironment(dat);
	torch::Tensor prevAction;
	int counter = 0;

	for (int update = 0; update < numUpdates; ++update)
	{
		BatchData batch(cfg.num_envs, cfg.rollout_steps);
		for (int env = 0; env < cfg.num_envs; ++env)
		{
			for (int step = 0; step < cfg.rollout_steps; ++step)
			{
				counter++;
				auto [means, stds] = actor->forward(states[env]);
				stds = stds * stdMultiplier;
				const torch::Tensor action = sampleAction(means, stds);
				const torch::Tensor logProb = calculateLogProbs(action, means, stds);
				auto [nextState, rewards] = stepEnvironment(states[env], action, dat, costs, stateInf, gen, stdUnif);

				batch.states[env][step] = states[env].clone();
				batch.actions[env][step] = action.clone();
				batch.log_probs[env][step] = logProb.clone();
				batch.rewards[env][step] = rewards.total();
				batch.next_states[env][step] = nextState.clone();

				prevState = states[env];
				prevAction = action;
				states[env] = nextState;
			}
		}

		updatePolicy(actor, critic, batch, stdMultiplier, gen, cfg);
		actorScheduler.step();
		criticScheduler.step();

		if (cfg.verbose)
		{
			std::cout << "Avg batch reward: " << vectorAverage2D(batch.rewards)
			          << ", example state=" << formatTensor(prevState, 3) << ", action=" << formatTensor(prevAction, 3)
			          << ", step=" << counter << '\n';
		}
		stdMultiplier *= cfg.std_decay;
	}

	const double trainSec = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - start).count();
	auto [results, penalties] = simulateDrlPolicy(dat, costs, stateInf, gen, stdUnif, actor, stdMultiplier, cfg);
	results.solTime = trainSec;
	return {results, penalties, trainSec};
}

} // namespace crl_dirp
