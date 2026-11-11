#include "liquid/liquid.hpp"
#include <cmath>
#include <cstdio>
#include <vector>

using namespace liquid;
using namespace liquid::ensemble;

static bool bit(Idx state, int q) { return (state >> q) & 1U; }
static Idx flip(Idx state, int q) { return state ^ (Idx{1} << q); }

static SparseOperator ising_hamiltonian(int nq, double J, double field) {
    const Dim dim = Dim{1} << nq;
    std::vector<Triplet> terms;
    for (Idx state = 0; state < dim; ++state) {
        double diagonal = 0.0;
        for (int q = 0; q + 1 < nq; ++q)
            diagonal += -J * (bit(state, q) == bit(state, q + 1) ? 1.0 : -1.0);
        terms.push_back({state, state, Scalar{diagonal, 0.0}});
        for (int q = 0; q < nq; ++q)
            terms.push_back({flip(state, q), state, Scalar{-field, 0.0}});
    }
    return SparseOperator(dim, std::move(terms));
}

static SparseOperator local_relaxation(int nq, double gamma) {
    const Dim dim = Dim{1} << nq;
    std::vector<Triplet> terms;
    for (Idx state = 0; state < dim; ++state)
        for (int q = 0; q < nq; ++q)
            if (bit(state, q))
                terms.push_back({flip(state, q), state,
                    Scalar{std::sqrt(gamma), 0.0}});
    return SparseOperator(dim, std::move(terms));
}

static ObservableDef magnetization(int nq) {
    const Dim dim = Dim{1} << nq;
    std::vector<Triplet> terms;
    for (Idx state = 0; state < dim; ++state) {
        double m = 0.0;
        for (int q = 0; q < nq; ++q) m += bit(state, q) ? -1.0 : 1.0;
        terms.push_back({state, state, Scalar{m / nq, 0.0}});
    }
    SparseOperator op(dim, std::move(terms));
    return {"magnetization", [op = std::move(op)](const StateVector& psi) {
        const Real norm = psi.norm_sq();
        return norm > 1e-30 ? sparse_expectation(op, psi).real() / norm : 0.0;
    }};
}

int main() {
    const int nq = 6;
    const Dim dim = Dim{1} << nq;
    std::vector<SparseOperator> jumps;
    jumps.push_back(local_relaxation(nq, 0.15));
    SparseOpenSystem system(
        ising_hamiltonian(nq, 0.7, 0.4), LindbladSet<SparseTag>(std::move(jumps)));

    StoppingCriteria stop;
    stop.min_trajectories = 100;
    stop.max_trajectories = 100;
    EnsembleConfig config;
    config.global_seed = 608;
    config.propagator.dt_initial = 1e-2;

    Simulation sim = Simulation::make_sparse_dopri45(
        std::move(system), {magnetization(nq)}, stop, config);

    StateVector initial(dim);
    initial[0] = Scalar{1.0, 0.0}; // all spins in the +Z basis state
    auto result = sim.run(initial, 0.0, 1.0);

    std::printf("6 qubits: Hilbert dimension = %zu\n", static_cast<std::size_t>(dim));
    std::printf("magnetization = %+.4f +/- %.4f\n",
        result.observables[0].mean, result.observables[0].sem);
}
      
