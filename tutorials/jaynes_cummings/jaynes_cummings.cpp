#include "liquid/liquid.hpp"
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <vector>

using namespace liquid;
using namespace liquid::trajectory;
using namespace liquid::ode;

static Idx index_of(int n, int atom) {
    return static_cast<Idx>(2 * n + atom);
}

static SparseOperator jaynes_cummings_hamiltonian(
    int n_fock, double wc, double wa, double g) {
    const Dim dim = static_cast<Dim>(2 * n_fock);
    std::vector<Triplet> terms;
    for (int n = 0; n < n_fock; ++n) {
        terms.push_back({index_of(n, 0), index_of(n, 0),
            Scalar{wc * n, 0.0}});
        terms.push_back({index_of(n, 1), index_of(n, 1),
            Scalar{wc * n + wa, 0.0}});
        if (n + 1 < n_fock) {
            const double coupling = g * std::sqrt(static_cast<double>(n + 1));
            // a^dagger sigma_- + a sigma_+ and its Hermitian counterpart.
            terms.push_back({index_of(n + 1, 0), index_of(n, 1),
                Scalar{coupling, 0.0}});
            terms.push_back({index_of(n, 1), index_of(n + 1, 0),
                Scalar{coupling, 0.0}});
        }
    }
    return SparseOperator(dim, std::move(terms));
}

static SparseOperator cavity_loss(int n_fock, double kappa) {
    const Dim dim = static_cast<Dim>(2 * n_fock);
    std::vector<Triplet> terms;
    for (int n = 1; n < n_fock; ++n) {
        const double value = std::sqrt(kappa * static_cast<double>(n));
        for (int atom = 0; atom < 2; ++atom)
            terms.push_back({index_of(n - 1, atom), index_of(n, atom),
                Scalar{value, 0.0}});
    }
    return SparseOperator(dim, std::move(terms));
}

static SparseOperator atom_relaxation(int n_fock, double gamma) {
    const Dim dim = static_cast<Dim>(2 * n_fock);
    std::vector<Triplet> terms;
    for (int n = 0; n < n_fock; ++n)
        terms.push_back({index_of(n, 0), index_of(n, 1),
            Scalar{std::sqrt(gamma), 0.0}});
    return SparseOperator(dim, std::move(terms));
}

static SparseOperator photon_number(int n_fock) {
    const Dim dim = static_cast<Dim>(2 * n_fock);
    std::vector<Triplet> terms;
    for (int n = 0; n < n_fock; ++n)
        for (int atom = 0; atom < 2; ++atom)
            terms.push_back({index_of(n, atom), index_of(n, atom),
                Scalar{static_cast<double>(n), 0.0}});
    return SparseOperator(dim, std::move(terms));
}

static SparseOperator atom_population(int n_fock) {
    const Dim dim = static_cast<Dim>(2 * n_fock);
    std::vector<Triplet> terms;
    for (int n = 0; n < n_fock; ++n)
        terms.push_back({index_of(n, 1), index_of(n, 1), Scalar{1.0, 0.0}});
    return SparseOperator(dim, std::move(terms));
}

static double observable(const SparseOperator& op, const StateVector& psi) {
    const Real norm = psi.norm_sq();
    return norm > 1e-30 ? sparse_expectation(op, psi).real() / norm : 0.0;
}

int main(int argc, char** argv) {
    const char* output = argc > 1 ? argv[1] : "liquid_jaynes_cummings.csv";
    const int n_fock = 15;
    const double wc = 2.0 * M_PI;
    const double wa = 2.0 * M_PI;
    const double g = 0.05 * 2.0 * M_PI;
    const double kappa = 0.005;
    const double gamma = 0.05;
    const double t_final = 25.0;
    const int n_times = 101;
    const int ntraj = 512;

    SparseOperator H = jaynes_cummings_hamiltonian(n_fock, wc, wa, g);
    std::vector<SparseOperator> jumps;
    jumps.push_back(cavity_loss(n_fock, kappa));
    jumps.push_back(atom_relaxation(n_fock, gamma));
    SparseOpenSystem system(
        std::move(H), LindbladSet<SparseTag>(std::move(jumps)));
    const SparseOperator n_cavity = photon_number(n_fock);
    const SparseOperator p_atom = atom_population(n_fock);

    PropagatorConfig cfg;
    cfg.dt_initial = 2e-3;
    cfg.atol = 1e-9;
    cfg.rtol = 1e-7;
    std::vector<double> times(n_times);
    for (int j = 0; j < n_times; ++j)
        times[j] = t_final * static_cast<double>(j) / (n_times - 1);

    std::vector<double> sum_n(n_times, 0.0), sum_n2(n_times, 0.0);
    std::vector<double> sum_p(n_times, 0.0), sum_p2(n_times, 0.0);
    for (int traj = 0; traj < ntraj; ++traj) {
        StateVector initial(static_cast<Dim>(2 * n_fock));
        initial[index_of(0, 1)] = Scalar{1.0, 0.0};
        auto ts = make_trajectory_state(initial, 0.0, t_final,
            static_cast<TrajId>(traj), 1212ULL, DiagnosticLevel::None);
        DormandPrince45 stepper;
        MCWFPropagator<SparseOpenSystem, DormandPrince45> prop(&system, stepper, cfg);
        for (int j = 0; j < n_times; ++j) {
            if (j > 0 && prop.advance(ts, times[j]) == StepOutcome::Failed)
                return 2;
            const double n = observable(n_cavity, ts.core.psi);
            const double p = observable(p_atom, ts.core.psi);
            sum_n[j] += n; sum_n2[j] += n * n;
            sum_p[j] += p; sum_p2[j] += p * p;
        }
    }

    std::ofstream out(output);
    if (!out) return 3;
    out << std::setprecision(12) << "time,photon_n,photon_sem,atom_p,atom_sem\n";
    for (int j = 0; j < n_times; ++j) {
        const double count = static_cast<double>(ntraj);
        const double mn = sum_n[j] / count;
        const double mp = sum_p[j] / count;
        const double vn = std::max(0.0, sum_n2[j] / count - mn * mn);
        const double vp = std::max(0.0, sum_p2[j] / count - mp * mp);
        out << times[j] << ',' << mn << ',' << std::sqrt(vn / count) << ','
            << mp << ',' << std::sqrt(vp / count) << '\n';
    }
    std::printf("wrote %s (%d trajectories, %d time points)\n",
        output, ntraj, n_times);
}
      
