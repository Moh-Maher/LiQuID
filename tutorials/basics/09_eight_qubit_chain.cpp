#include "liquid/liquid.hpp"
#include <cmath>
#include <cstdio>
#include <vector>

using namespace liquid;
using namespace liquid::ensemble;

static bool excited(Idx state, int q) { return (state >> q) & 1U; }
static Idx flip(Idx state, int q) { return state ^ (Idx{1} << q); }

static SparseOperator chain_hamiltonian(int nq, double coupling, double field) {
    const Dim dim = Dim{1} << nq;
    std::vector<Triplet> terms;
    for (Idx state = 0; state < dim; ++state) {
        double diagonal = 0.0;
        for (int q = 0; q < nq; ++q)
            diagonal += field * (excited(state, q) ? -1.0 : 1.0);
        terms.push_back({state, state, Scalar{diagonal, 0.0}});
        for (int q = 0; q + 1 < nq; ++q) {
            if (excited(state, q) != excited(state, q + 1)) {
                const Idx target = flip(flip(state, q), q + 1);
                terms.push_back({target, state, Scalar{coupling, 0.0}});
            }
        }
    }
    return SparseOperator(dim, std::move(terms));
}

static SparseOperator loss(int nq, double rate) {
    const Dim dim = Dim{1} << nq;
    std::vector<Triplet> terms;
    for (Idx state = 0; state < dim; ++state)
        for (int q = 0; q < nq; ++q)
            if (excited(state, q))
                terms.push_back({flip(state, q), state,
                    Scalar{std::sqrt(rate), 0.0}});
    return SparseOperator(dim, std::move(terms));
}

static ObservableDef excitations(int nq) {
    const Dim dim = Dim{1} << nq;
    std::vector<Triplet> terms;
    for (Idx state = 0; state < dim; ++state) {
        int n = 0;
        for (int q = 0; q < nq; ++q) n += excited(state, q);
        terms.push_back({state, state, Scalar{static_cast<double>(n), 0.0}});
    }
    SparseOperator op(dim, std::move(terms));
    return {"N_exc", [op = std::move(op)](const StateVector& psi) {
        const Real norm = psi.norm_sq();
        return norm > 1e-30 ? sparse_expectation(op, psi).real() / norm : 0.0;
    }};
}

int main() {
    const int nq = 8;
    const Dim dim = Dim{1} << nq; // 256 basis states
    std::vector<SparseOperator> jumps;
    jumps.push_back(loss(nq, 0.10));
    SparseOpenSystem system(
        chain_hamiltonian(nq, 0.5, 0.2), LindbladSet<SparseTag>(std::move(jumps)));

    StoppingCriteria stop;
    stop.min_trajectories = 60;
    stop.max_trajectories = 60;
    EnsembleConfig config;
    config.global_seed = 609;
    config.propagator.dt_initial = 2e-2;

    Simulation sim = Simulation::make_sparse_dopri45(
        std::move(system), {excitations(nq)}, stop, config);

    StateVector initial(dim);
    initial[dim - 1] = Scalar{1.0, 0.0}; // all eight qubits excited
    auto result = sim.run(initial, 0.0, 0.8);

    std::printf("8 qubits: Hilbert dimension = %zu\n", static_cast<std::size_t>(dim));
    std::printf("<N_exc> = %.4f +/- %.4f\n",
        result.observables[0].mean, result.observables[0].sem);
    std::printf("trajectories = %zu\n", result.total_trajectories);
}
      
