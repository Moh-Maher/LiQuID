// tests/unit/test_aco_sweep.cpp
// ACOSweep: ant-colony trajectory scheduler for parameter sweeps (opt-in header).

#include "liquid/liquid.hpp"
#include "liquid/simulation/aco_sweep.hpp"
#include "../test_framework.hpp"
#include <cmath>
#include <cstdio>

using namespace liquid;

static Simulation make_sim(double gamma) {
    DenseOperator H(2);
    H(0,0) = Scalar{0.5, 0}; H(1,1) = Scalar{-0.5, 0};
    DenseOperator L(2);
    L(1,0) = Scalar{std::sqrt(gamma), 0};
    DenseOperator sz(2);
    sz(0,0) = Scalar{1,0}; sz(1,1) = Scalar{-1,0};
    return SimulationBuilder{}
        .hamiltonian(std::move(H)).collapse_operator(std::move(L))
        .observe("sz", std::move(sz))
        .seed(42).dt(1e-3).stop_at_sem(0.05)
        .min_trajectories(50).max_trajectories(3000).build();
}
static StateVector excited() { StateVector psi(2); psi[0] = Scalar{1,0}; return psi; }

TEST("ACOSweep: every node is estimated and matches the exact decay") {
    const std::vector<double> gammas = {0.5, 1.0, 2.0};
    auto res = ACOSweepBuilder{}
        .parameter("gamma", gammas)
        .simulation_factory([](double g) { return make_sim(g); })
        .initial_state(excited()).time_interval(0.0, 1.0)
        .pilot_trajectories(100).num_ants(4).num_iterations(6).batch_size(50)
        .precision_target(0.05).max_trajectories_per_node(3000).seed(7)
        .build().run();
    REQUIRE(res.nodes.size() == gammas.size());
    for (std::size_t i = 0; i < gammas.size(); ++i) {
        const auto& nd = res.nodes[i];
        REQUIRE(nd.total_trajectories >= 100);
        const double exact = 2.0 * std::exp(-gammas[i] * 1.0) - 1.0;
        REQUIRE_CLOSE(nd.observables[0].mean, exact, std::max(5.0 * nd.observables[0].sem, 0.03));
    }
    REQUIRE(res.savings_factor(3000) > 0.0);
}
END_TEST

int main() {
    std::printf("=== ACOSweep Unit Tests ===\n");
    return RUN_ALL_TESTS();
}
