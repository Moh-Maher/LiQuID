#include "liquid/liquid.hpp"
#include <cmath>
#include <cstdio>

using namespace liquid;
using namespace liquid::ensemble;

int main() {
    const double gamma = 1.0;
    const double T = 1.0;

    DenseOperator H(2);
    DenseOperator decay(2);
    decay(1, 0) = Scalar{std::sqrt(gamma), 0.0};
    DenseOperator sigma_z(2);
    sigma_z(0, 0) = Scalar{1.0, 0.0};
    sigma_z(1, 1) = Scalar{-1.0, 0.0};

    Simulation sim = SimulationBuilder{}
        .hamiltonian(std::move(H))
        .collapse_operator(std::move(decay))
        .observe("sigma_z", std::move(sigma_z))
        .seed(42)
        .dt(1e-2)
        .stop_at_sem(0.08) // stop when relative standard error reaches 8%
        .min_trajectories(100)
        .max_trajectories(2000)
        .build();

    StateVector initial(2);
    initial[0] = Scalar{1.0, 0.0};
    auto result = sim.run(initial, 0.0, T);

    const auto& obs = result.observables[0];
    std::printf("<sigma_z> = %+.4f +/- %.4f\n", obs.mean, obs.sem);
    std::printf("relative SEM = %.4f\n", obs.rel_sem);
    std::printf("trajectories used = %zu\n", result.total_trajectories);
    std::printf("stopping reason = %s\n", result.convergence.reason.c_str());
}
      
