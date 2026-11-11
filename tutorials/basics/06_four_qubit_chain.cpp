#include "liquid/liquid.hpp"
#include <cmath>
#include <cstdio>
#include <vector>

using namespace liquid;
using namespace liquid::ensemble;

static bool excited(Idx state, int q) { return (state >> q) & 1U; }
static Idx flip(Idx state, int q) { return state ^ (Idx{1} << q); }

static SparseOperator xy_chain(int nq, double coupling) {
    const Dim dim = Dim{1} << nq;
    std::vector<Triplet> terms;
    for (Idx state = 0; state < dim; ++state) {
        for (int q = 0; q + 1 < nq; ++q) {
            if (excited(state, q) != excited(state, q + 1)) {
                const Idx target = flip(flip(state, q), q + 1);
                terms.push_back({target, state, Scalar{coupling, 0.0}});
            }
        }
    }
    return SparseOperator(dim, std::move(terms));
}

static std::vector<SparseOperator> local_decay(int nq, double gamma) {
    const Dim dim = Dim{1} << nq;
    std::vector<SparseOperator> jumps;
    for (int q = 0; q < nq; ++q) {
        std::vector<Triplet> terms;
        for (Idx state = 0; state < dim; ++state) {
            if (excited(state, q)) {
                terms.push_back({flip(state, q), state,
                    Scalar{std::sqrt(gamma), 0.0}});
            }
        }
        jumps.emplace_back(dim, std::move(terms));
    }
    return jumps;
}

static ObservableDef excitation_number(int nq) {
    const Dim dim = Dim{1} << nq;
    std::vector<Triplet> terms;
    for (Idx state = 0; state < dim; ++state) {
        int count = 0;
        for (int q = 0; q < nq; ++q) count += excited(state, q);
        terms.push_back({state, state, Scalar{static_cast<double>(count), 0.0}});
    }
    SparseOperator op(dim, std::move(terms));
    return {"N_exc", [op = std::move(op)](const StateVector& psi) {
        const Real norm = psi.norm_sq();
        return norm > 1e-30 ? sparse_expectation(op, psi).real() / norm : 0.0;
    }};
}

int main() {
    const int nq = 4;
    const Dim dim = Dim{1} << nq;
    SparseOpenSystem system(
        xy_chain(nq, 0.8), LindbladSet<SparseTag>(local_decay(nq, 0.25)));

    StoppingCriteria stop;
    stop.min_trajectories = 120;
    stop.max_trajectories = 120;
    EnsembleConfig config;
    config.global_seed = 604;
    config.propagator.dt_initial = 1e-2;

    Simulation sim = Simulation::make_sparse_dopri45(
        std::move(system), {excitation_number(nq)}, stop, config);

    StateVector initial(dim);
    initial[Idx{1} << (nq - 1)] = Scalar{1.0, 0.0};
    auto result = sim.run(initial, 0.0, 2.0);

    std::printf("4 qubits: Hilbert dimension = %zu\n", static_cast<std::size_t>(dim));
    std::printf("<N_exc> = %.4f +/- %.4f\n",
        result.observables[0].mean, result.observables[0].sem);
}
      
