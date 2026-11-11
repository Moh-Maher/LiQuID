#include "liquid/liquid.hpp"
#include <cmath>
#include <cstdio>

using namespace liquid;
using namespace liquid::ensemble;

int main() {
    const double gamma = 1.0;
    const double T = 2.0;

    // Basis convention: |0> is excited and |1> is ground.
    DenseOperator H(2); // No coherent drive: H = 0.

    DenseOperator decay(2);
    decay(1, 0) = Scalar{std::sqrt(gamma), 0.0};

    DenseOperator sigma_z(2);
    sigma_z(0, 0) = Scalar{1.0, 0.0};
    sigma_z(1, 1) = Scalar{-1.0, 0.0};

    Simulation sim = SimulationBuilder{}
        .hamiltonian(std::move(H))
        .collapse_operator(std::move(decay))
        .observe("sigma_z", std::move(sigma_z))
        .seed(7)
        .dt(1e-2)
        .min_trajectories(200)
        .max_trajectories(200)
        .build();

    StateVector initial(2);
    initial[0] = Scalar{1.0, 0.0};
    auto result = sim.run(initial, 0.0, T);

    const double exact = 2.0 * std::exp(-gamma * T) - 1.0;
    const auto& obs = result.observables[0];
    std::printf("<sigma_z> = %+.4f +/- %.4f\n", obs.mean, obs.sem);
    std::printf("exact      = %+.4f\n", exact);
    std::printf("trajectories = %zu\n", result.total_trajectories);
}
      
