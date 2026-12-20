#pragma once

namespace crl_dirp
{

/// Per-period average reward and cost breakdown returned by policy evaluations.
/// Convention follows the solver code: positive average indicates profit (sales minus costs),
/// and cost components (transport, holding, lost sales) are stored as negative values.
struct Results
{
	double average = 0.0;   ///< Total average reward per period.
	double taverage = 0.0;  ///< Transportation cost component (<= 0).
	double hsaverage = 0.0; ///< Supplier holding cost component (<= 0).
	double hcaverage = 0.0; ///< Customer holding cost component (<= 0).
	double lsaverage = 0.0; ///< Lost-sales penalty component (<= 0).
	double saverage = 0.0;  ///< Sales revenue component (>= 0).
	double solTime = 0.0;   ///< Policy derivation / training time in seconds.

	Results() = default;

	Results(double average, double taverage, double hsaverage, double hcaverage, double lsaverage, double saverage,
	  double solTime = 0.0)
	  : average(average), taverage(taverage), hsaverage(hsaverage), hcaverage(hcaverage), lsaverage(lsaverage),
	    saverage(saverage), solTime(solTime)
	{
	}
};

/// Shared simulation configuration for evaluating any derived policy.
struct SimConfig
{
	int periods_per_replication = 5'000'000;
	int replications = 20;
	int warmup_periods = 1'000;
	bool verbose = true;
};

} // namespace crl_dirp
