#include "liquid/liquid.hpp"
#include <cmath>
#include <cstdio>

using namespace liquid;
using namespace liquid::ensemble;

int main() {
    const double gamma = 0.8;
    const double T = 1.5;

    DenseOperator H(2);
    DenseOperator decay(2);
    decay(1, 0) = Scalar{std::sqrt(gamma), 0.0};

    // Projector onto the excited state: rho_ee = |0><0|.
    DenseOperator excited(2);
    excited(0, 0) = Scalar{1.0, 0.0};

    DenseOperator sigma_z(2);
    sigma_z(0, 0) = Scalar{1.0, 0.0};
    sigma_z(1, 1) = Scalar{-1.0, 0.0};

    Simulation sim = SimulationBuilder{}
        .hamiltonian(std::move(H))
        .collapse_operator(std::move(decay))
        .observe("rho_ee", std::move(excited))
        .observe("sigma_z", std::move(sigma_z))
        .seed(11)
        .dt(1e-2)
        .min_trajectories(300)
        .max_trajectories(300)
        .build();

    StateVector initial(2);
    initial[0] = Scalar{1.0, 0.0};
    auto result = sim.run(initial, 0.0, T);

    std::printf("rho_ee  = %.4f +/- %.4f\n",
        result.observables[0].mean, result.observables[0].sem);
    std::printf("sigma_z = %+.4f +/- %.4f\n",
        result.observables[1].mean, result.observables[1].sem);
    std::printf("identity check: sigma_z = 2*rho_ee - 1\n");
}
      
