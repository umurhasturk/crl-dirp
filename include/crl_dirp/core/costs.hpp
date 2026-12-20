#pragma once

namespace crl_dirp
{

/// Cost and penalty parameters for the DIRP MDP formulation (Section 3).
struct Costs
{
	double W = 0.0;  ///< Fixed transportation cost per dispatched vehicle.
	double w = 0.0;  ///< Variable transportation cost per unit distance.
	double h = 0.0;  ///< Customer holding cost per unit per period (h_c).
	double ls = 0.0; ///< Customer lost-sales penalty per unit (ell).
	double s = 0.0;  ///< Selling price / revenue per unit sold at supplier (rho).
	double hs = 0.0; ///< Supplier holding cost per unit per period (h_s = h / 2).
	double pb = 0.0; ///< Soft-constraint penalty for exceeding supplier inventory (PPO).
	double pt = 0.0; ///< Soft-constraint penalty per excess vehicle (PPO).

	Costs() = default;

	Costs(double fixed_transport, double var_transport, double cust_holding, double lost_sales, double sale_price,
	  double penalty_buy, double penalty_truck)
	  : W(fixed_transport), w(var_transport), h(cust_holding), ls(lost_sales), s(sale_price), hs(cust_holding / 2.0),
	    pb(penalty_buy), pt(penalty_truck)
	{
	}

	/// Default cost parameters used for the main large-scale experiments (Section 6.3).
	static Costs paperDefault()
	{
		return Costs{15.0, 1.5, 0.2, 30.0, 2.5, 30.0, 150.0};
	}

	/// Cost parameters used for the small Kaynov-inspired VI instances (Section 6.1).
	static Costs kaynovDefault()
	{
		return Costs{15.0, 1.5, 2.0, 15.0, 2.5, 15.0, 150.0};
	}
};

} // namespace crl_dirp
