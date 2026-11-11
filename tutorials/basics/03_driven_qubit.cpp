#include "liquid/liquid.hpp"
#include <cmath>
#include <cstdio>

using namespace liquid;
using namespace liquid::ensemble;

int main() {
    const double omega = 0.6; // drive strength in H = omega*sigma_x
    const double gamma = 1.0;
    const double T = 8.0;

    DenseOperator H(2);
    H(0, 1) = Scalar{omega, 0.0};
    H(1, 0) = Scalar{omega, 0.0};

    DenseOperator decay(2);
    decay(1, 0) = Scalar{std::sqrt(gamma), 0.0};

    DenseOperator excited(2);
    excited(0, 0) = Scalar{1.0, 0.0};

    Simulation sim = SimulationBuilder{}
        .hamiltonian(std::move(H))
        .collapse_operator(std::move(decay))
        .observe("rho_ee", std::move(excited))
        .seed(21)
        .dt(2e-3)
        .min_trajectories(500)
        .max_trajectories(500)
        .build();

    StateVector initial(2);
    initial[1] = Scalar{1.0, 0.0}; // start in the ground state
    auto result = sim.run(initial, 0.0, T);

    const double r = omega / gamma;
    const double exact_ss = 4.0 * r * r / (1.0 + 8.0 * r * r);
    const auto& obs = result.observables[0];
    std::printf("driven-qubit excited population\n");
    std::printf("MCWF  = %.4f +/- %.4f\n", obs.mean, obs.sem);
    std::printf("exact steady state = %.4f\n", exact_ss);
}
