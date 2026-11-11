#include "liquid/liquid.hpp"
#include <cmath>
#include <cstdio>
#include <vector>

using namespace liquid;
using namespace liquid::ensemble;

static SparseOperator oscillator_hamiltonian(Dim n, double drive) {
    std::vector<Triplet> terms;
    for (Dim k = 0; k < n; ++k)
        terms.push_back({k, k, Scalar{0.0, 0.0}});
    for (Dim k = 1; k < n; ++k) {
        const double v = drive * std::sqrt(static_cast<double>(k));
        terms.push_back({k - 1, k, Scalar{v, 0.0}});
        terms.push_back({k, k - 1, Scalar{v, 0.0}});
    }
    return SparseOperator(n, std::move(terms));
}

static SparseOperator loss_operator(Dim n, double kappa) {
    std::vector<Triplet> terms;
    for (Dim k = 1; k < n; ++k)
        terms.push_back({k - 1, k,
            Scalar{std::sqrt(kappa * static_cast<double>(k)), 0.0}});
    return SparseOperator(n, std::move(terms));
}

static ObservableDef photon_number(Dim n) {
    std::vector<Triplet> terms;
    for (Dim k = 0; k < n; ++k)
        terms.push_back({k, k, Scalar{static_cast<double>(k), 0.0}});
    SparseOperator number(std::move(n), std::move(terms));
    return {"photon_number", [op = std::move(number)](const StateVector& psi) {
        const Real norm = psi.norm_sq();
        return norm > 1e-30 ? sparse_expectation(op, psi).real() / norm : 0.0;
    }};
}

int main() {
    const Dim n = 12;
    const double drive = 0.2;
    const double kappa = 1.0;

    SparseOperator H = oscillator_hamiltonian(n, drive);
    SparseOperator loss = loss_operator(n, kappa);
    std::vector<SparseOperator> jumps;
    jumps.push_back(std::move(loss));

    SparseOpenSystem system(
        std::move(H), LindbladSet<SparseTag>(std::move(jumps)));

    StoppingCriteria stopping;
    stopping.min_trajectories = 200;
    stopping.max_trajectories = 400;
    stopping.target_rel_sem = 0.10;

    EnsembleConfig config;
    config.global_seed = 5;
    config.diag_level = DiagnosticLevel::None;
    config.propagator.dt_initial = 5e-3;

    Simulation sim = Simulation::make_sparse_dopri45(
        std::move(system), {photon_number(n)}, stopping, config);

    StateVector vacuum(n);
    vacuum[0] = Scalar{1.0, 0.0};
    auto result = sim.run(vacuum, 0.0, 5.0);

    const auto& obs = result.observables[0];
    std::printf("sparse dimension = %zu\n", static_cast<std::size_t>(n));
    std::printf("<n> = %.4f +/- %.4f\n", obs.mean, obs.sem);
    std::printf("trajectories = %zu\n", result.total_trajectories);
}
      
