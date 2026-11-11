#include "liquid/liquid.hpp"
#include <cmath>
#include <cstdio>
#include <vector>

using namespace liquid;
using namespace liquid::ensemble;

static bool bit(Idx state, int q) { return (state >> q) & 1U; }

static std::vector<SparseOperator> phase_flips(int nq, double rate) {
    const Dim dim = Dim{1} << nq;
    std::vector<SparseOperator> jumps;
    for (int q = 0; q < nq; ++q) {
        std::vector<Triplet> terms;
        for (Idx state = 0; state < dim; ++state) {
            const double sign = bit(state, q) ? -1.0 : 1.0;
            terms.push_back({state, state, Scalar{sign * std::sqrt(rate), 0.0}});
        }
        jumps.emplace_back(dim, std::move(terms));
    }
    return jumps;
}

static SparseOperator zero_hamiltonian(Dim dim) {
    return SparseOperator(dim, {});
}

static ObservableDef x_parity(int nq) {
    const Dim dim = Dim{1} << nq;
    std::vector<Triplet> terms = {
        {Idx{0}, dim - 1, Scalar{1.0, 0.0}},
        {dim - 1, Idx{0}, Scalar{1.0, 0.0}}};
    SparseOperator op(dim, std::move(terms));
    return {"X_parity", [op = std::move(op)](const StateVector& psi) {
        const Real norm = psi.norm_sq();
        return norm > 1e-30 ? sparse_expectation(op, psi).real() / norm : 0.0;
    }};
}

int main() {
    const int nq = 5;
    const Dim dim = Dim{1} << nq;
    SparseOpenSystem system(
        zero_hamiltonian(dim), LindbladSet<SparseTag>(phase_flips(nq, 0.08)));

    StoppingCriteria stop;
    stop.min_trajectories = 160;
    stop.max_trajectories = 160;
    EnsembleConfig config;
    config.global_seed = 607;
    config.propagator.dt_initial = 1e-2;

    Simulation sim = Simulation::make_sparse_dopri45(
        std::move(system), {x_parity(nq)}, stop, config);

    // |GHZ> = (|00000> + |11111>) / sqrt(2).
    StateVector initial(dim);
    initial[0] = Scalar{1.0 / std::sqrt(2.0), 0.0};
    initial[dim - 1] = Scalar{1.0 / std::sqrt(2.0), 0.0};
    auto result = sim.run(initial, 0.0, 1.0);

    std::printf("5 qubits: Hilbert dimension = %zu\n", static_cast<std::size_t>(dim));
    std::printf("<X parity> = %+.4f +/- %.4f\n",
        result.observables[0].mean, result.observables[0].sem);
}
      
