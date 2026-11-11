#include "liquid/liquid.hpp"
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <vector>

using namespace liquid;
using namespace liquid::trajectory;
using namespace liquid::ode;
using namespace liquid::ensemble;

static SparseOperator number_operator(Dim n) {
    std::vector<Triplet> terms;
    for (Dim k = 0; k < n; ++k)
        terms.push_back({k, k, Scalar{static_cast<double>(k), 0.0}});
    return SparseOperator(n, std::move(terms));
}

static SparseOperator annihilation(Dim n, double scale) {
    std::vector<Triplet> terms;
    for (Dim k = 1; k < n; ++k)
        terms.push_back({k - 1, k,
            Scalar{scale * std::sqrt(static_cast<double>(k)), 0.0}});
    return SparseOperator(n, std::move(terms));
}

static SparseOperator creation(Dim n, double scale) {
    std::vector<Triplet> terms;
    for (Dim k = 0; k + 1 < n; ++k)
        terms.push_back({k + 1, k,
            Scalar{scale * std::sqrt(static_cast<double>(k + 1)), 0.0}});
    return SparseOperator(n, std::move(terms));
}

int main(int argc, char** argv) {
    const char* output = argc > 1 ? argv[1] : "liquid_birth_death.csv";
    const Dim N = 5;
    const double kappa = 1.0 / 0.129;
    const double nth = 0.063;
    const double t_final = 0.8;
    const int n_times = 100;
    const std::vector<int> requested = {1, 5, 15, 904};
    const int max_traj = requested.back();

    SparseOperator H = number_operator(N);
    std::vector<SparseOperator> jumps;
    jumps.push_back(annihilation(N, std::sqrt(kappa * (1.0 + nth))));
    jumps.push_back(creation(N, std::sqrt(kappa * nth)));
    SparseOpenSystem system(
        std::move(H), LindbladSet<SparseTag>(std::move(jumps)));

    SparseOperator observable = number_operator(N);
    PropagatorConfig pcfg;
    pcfg.dt_initial = 1e-3;
    pcfg.atol = 1e-9;
    pcfg.rtol = 1e-7;

    std::vector<double> times(n_times);
    for (int j = 0; j < n_times; ++j)
        times[j] = t_final * static_cast<double>(j) / (n_times - 1);

    std::vector<std::vector<double>> sum(requested.size(),
        std::vector<double>(n_times, 0.0));
    std::vector<std::vector<double>> sum2(requested.size(),
        std::vector<double>(n_times, 0.0));

    for (int traj = 0; traj < max_traj; ++traj) {
        StateVector psi0(N);
        psi0[1] = Scalar{1.0, 0.0}; // |1>
        auto ts = make_trajectory_state(
            psi0, 0.0, t_final, static_cast<TrajId>(traj), 20260912ULL,
            DiagnosticLevel::None);
        RK4Stepper stepper(pcfg.dt_initial);
        MCWFPropagator<SparseOpenSystem, RK4Stepper> prop(&system, stepper, pcfg);

        for (int j = 0; j < n_times; ++j) {
            if (j > 0) {
                const auto outcome = prop.advance(ts, times[j]);
                if (outcome == StepOutcome::Failed) {
                    std::fprintf(stderr, "trajectory %d failed at t=%.6g\n",
                        traj, times[j]);
                    return 2;
                }
            }
            const Real norm = ts.core.psi.norm_sq();
            const double value = norm > 1e-30
                ? sparse_expectation(observable, ts.core.psi).real() / norm
                : 0.0;

            for (std::size_t p = 0; p < requested.size(); ++p) {
                if (traj < requested[p]) {
                    sum[p][j] += value;
                    sum2[p][j] += value * value;
                }
            }
        }
    }

    std::ofstream csv(output);
    if (!csv) {
        std::fprintf(stderr, "cannot open output: %s\n", output);
        return 3;
    }
    csv << std::setprecision(12) << "time";
    for (int n : requested) csv << ",mean_n" << n << ",sem_n" << n;
    csv << "\n";
    for (int j = 0; j < n_times; ++j) {
        csv << times[j];
        for (std::size_t p = 0; p < requested.size(); ++p) {
            const double n = static_cast<double>(requested[p]);
            const double mean = sum[p][j] / n;
            const double variance = std::max(0.0,
                sum2[p][j] / n - mean * mean);
            const double sem = requested[p] > 1
                ? std::sqrt(variance / n) : 0.0;
            csv << "," << mean << "," << sem;
        }
        csv << "\n";
    }
    std::printf("wrote %s (%d trajectories, %d time points)\n",
        output, max_traj, n_times);
    return 0;
}
      
