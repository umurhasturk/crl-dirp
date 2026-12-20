# CRL-DIRP

**Constrained Reinforcement Learning for the Dynamic Inventory Routing Problem under Stochastic Supply and Demand**

[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](https://isocpp.org/)
[![CMake](https://img.shields.io/badge/CMake-3.20%2B-064F8C.svg)](https://cmake.org/)
[![Journal](https://img.shields.io/badge/Transportation%20Research-Part%20E-007398.svg)](https://www.sciencedirect.com/journal/transportation-research-part-e-logistics-and-transportation-review)

Clean C++20 reference implementation accompanying:

> Umur Hasturk, Albert H. Schrotenboer, Kees Jan Roodbergen, and Evrim Ursavas.  
> *Constrained reinforcement learning for the dynamic inventory routing problem under stochastic supply and demand.*  
> **Transportation Research Part E: Logistics and Transportation Review**, Vol. 216, 105207 (2026), [doi:10.1016/j.tre.2026.105207](https://doi.org/10.1016/j.tre.2026.105207).

---

## Overview

Early-stage green hydrogen distribution relies on vehicle-based direct deliveries from a renewable-powered producer (stochastic **supply**) to dispersed refueling stations or industrial users (stochastic **demand**), subject to finite storage capacities and a homogeneous limited vehicle fleet.

Standard Deep Reinforcement Learning (DRL) methods struggle with these coupled, state-dependent, non-enumerable combinatorial constraints. This repository implements:

- **CRL (Constrained Reinforcement Learning):** Online semi-gradient TD($\lambda$) learning a nonlinear post-decision state value function approximation $\hat{v}_w(s)$ with basis features $[s, s^2, \sqrt{s}, s^3]$, while enforcing hard feasibility at every decision by solving a mixed-integer nonlinear program (MINLP) via Gurobi.
- **LCRL (Lookahead-based CRL):** Extends CRL with a multi-period scenario-tree lookahead MINLP over $T$ stages and $|\Omega|$ sampled supply/demand scenarios, retaining the learned $\hat{v}_w(s')$ as terminal value approximation.
- **Benchmarks:**
  - Exact undiscounted & discounted **Value Iteration** for small instances.
  - **$(s, S)$-policy** based heuristic (with MIP fleet-utilization coordination).
  - **Power-of-Two (PO2)** cyclic delivery heuristic.
  - Continuous-action **PPO (DRL)** baseline using optional LibTorch with Lagrangian constraint penalties.

```mermaid
flowchart LR
    A["State x_t"] --> B["Gurobi MINLP / Lookahead"]
    B --> C["Post-decision s_t"]
    C --> D["Supply & demand φ_t"]
    D --> E["TD(λ) update w"]
    E -.-> A
```

---

## Key Published Results

Summary from Section 6 of the paper (averages over 10 instances per configuration):

- **Small instances (N = 3, q = 2, vs. exact Value Iteration):**
  - CRL optimality gap: **1.8%**
  - LCRL optimality gap: **2.3%**
  - (s, S) heuristic gap: **3.9%**
  - PO2 heuristic gap: **6.9%**

- **Large instances (N ∈ {9, 12, 15}, q ∈ {4, 5, 6}, gaps relative to LCRL):**

| Method | Avg. Gap vs. LCRL | Avg. Train Time (s) | Avg. Sim Time / period (s) |
|---|---:|---:|---:|
| **LCRL** (*T* = 1, 20 scenarios, 16 cores) | — | 13,985 | 21.21 |
| **CRL** | **13%** | 13,985 | 0.36 |
| **(s, S)-policy** | 22% | 2,740 | < 10⁻⁵ |
| **PO2** | 109% | 0.01 | < 10⁻⁵ |

---

## Repository Structure

```text
.
├── CMakeLists.txt
├── CMakePresets.json
├── .editorconfig
├── .vscode/                        # VS Code CMake Presets & launch configs
├── include/crl_dirp/
│   ├── core/                       # Instance, Costs, Distributions, StateInfo, VFA, IO
│   ├── crl/                        # Gurobi MINLP models, CRL learner, CRL/LCRL evaluator
│   └── benchmarks/                 # Value Iteration, (s,S), PO2, PPO (LibTorch)
├── src/
│   ├── main.cpp                    # Unified CLI entry point
│   ├── core/
│   ├── crl/
│   └── benchmarks/
└── tests/
    └── smoke_tests.cpp             # Pure C++20 (+ optional LibTorch PPO) verification suite
```

---

## Prerequisites & Build Instructions

- **Required:**
  - C++20 compiler (Clang 14+, GCC 11+, or MSVC 2022)
  - CMake 3.20+
  - [Gurobi Optimizer](https://www.gurobi.com/) (`11.0+`) with an active license (`GUROBI_HOME` set). *No Gurobi license or binary is included in this repository.*
- **Optional (for the `PPO` benchmark):** [LibTorch](https://pytorch.org/get-started/locally/) (verified with LibTorch 2.11.0 on macOS arm64).

### 1. Standard Build (CRL, LCRL, VI, (s, S), PO2)

```bash
export GUROBI_HOME=/path/to/gurobi1100
cmake --preset release
cmake --build --preset release -j
ctest --preset release --output-on-failure
```

### 2. Build with LibTorch PPO Benchmark

Set `CMAKE_PREFIX_PATH` to your LibTorch installation (the `with-ppo` preset defaults to `../libtorch`):

```bash
export GUROBI_HOME=/path/to/gurobi1100
cmake --preset with-ppo
cmake --build --preset with-ppo -j
ctest --preset with-ppo --output-on-failure
```

You can also open the repository directly in **VS Code** with the *CMake Tools* extension and select any preset (`release`, `debug`, `with-ppo`).

---

## Quickstart CLI Examples

```bash
# Train and evaluate CRL on a standard paper instance (default method)
./build/release/crl_dirp --method crl --preset standard --customers 9 --vehicles 5 --instances 10 --seed 1 --save-outputs

# Evaluate LCRL using saved CRL weights
./build/release/crl_dirp --method lcrl --preset standard --customers 9 --vehicles 5 --t-roll 1 --scenarios 20 --seed 1

# Exact Value Iteration + Monte Carlo evaluation on a small Kaynov-inspired instance
./build/release/crl_dirp \
  --method vi \
  --preset kaynov_small \
  --customers 2 --vehicles 1 \
  --instances 1 --seed 1 \
  --sim-periods 1000 --sim-replications 2

# Benchmarks: (s, S)-policy and Power-of-Two
./build/release/crl_dirp --method ss --preset standard --customers 9 --vehicles 5 --seed 1
./build/release/crl_dirp --method po2 --preset standard --customers 9 --vehicles 5 --seed 1

# Optional PPO benchmark (requires with-ppo preset / -DCRL_BUILD_PPO=ON)
./build/with-ppo/crl_dirp --method ppo --preset standard --customers 9 --vehicles 5 --seed 1
```

Sample output from the `vi` command above:

```text
=== Instance 1 | method=vi | preset=kaynov_small | N=2 | q=1 ===
Vehicle capacity: 7 | State space size: 450 (enumerated)
Value Iteration (undiscounted): state size = 450
Iter 1 (0.000992625s, ...): 450/450 policies changed, max_delta=95.8851, avg_delta=30.7729
...
Iter 34 (0.000381041s, ...): 0/450 policies changed, max_delta=2.04636e-12, avg_delta=6.03803e-13
VI Policy average reward: -55.5271 (t=-38.0271, hs=-6.5, hc=-11, ls=-7.5, s=7.5)
```

*(Note: By convention, the solver reports average reward = sales minus costs; transportation, holding, and lost-sales components are shown as negative values.)*

---

## Reproducibility & Instance Data

All problem instances are generated programmatically following Appendix B of the manuscript. No static `.txt` data dumps are required or shipped. Use `--preset standard`, `--preset kaynov`, `--preset kaynov_small`, or `--preset toy` with `--seed`.

The small-scale VI presets (`kaynov`, `kaynov_small`) are inspired by:
- Kaynov, I., van Knippenberg, M., Menkovski, V., van Breemen, A., & van Jaarsveld, W. (2024). *Deep reinforcement learning for one-warehouse multi-retailer inventory management.* International Journal of Production Economics, [doi:10.1016/j.ijpe.2023.109088](https://doi.org/10.1016/j.ijpe.2023.109088).

---

## Citation

See [CITATION.cff](CITATION.cff) or use:

```bibtex
@article{hasturk2026constrained,
  title   = {Constrained reinforcement learning for the dynamic inventory routing problem under stochastic supply and demand},
  author  = {Hasturk, Umur and Schrotenboer, Albert H. and Roodbergen, Kees Jan and Ursavas, Evrim},
  journal = {Transportation Research Part E: Logistics and Transportation Review},
  volume  = {216},
  pages   = {105207},
  year    = {2026},
  doi     = {10.1016/j.tre.2026.105207}
}
```

---

## Acknowledgments

This research received funding from the Fuel Cells and Hydrogen 2 Joint Undertaking (now Clean Hydrogen Partnership) under Grant Agreement No. 875090 (HEAVENN project), supported by the European Union's Horizon 2020 research and innovation programme, Hydrogen Europe, and Hydrogen Europe Research. Albert H. Schrotenboer received support from the Dutch Science Foundation (NWO) through grant VI.Veni.211E.043. Computational experiments for the publication were conducted on the Hábrók high-performance computing cluster of the University of Groningen.

---

## License

This software is released under the [MIT License](LICENSE). Note that the license covers only this source code; the published journal article remains subject to the publisher's copyright.
