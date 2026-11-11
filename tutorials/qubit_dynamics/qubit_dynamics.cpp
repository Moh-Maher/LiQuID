#include "liquid/liquid.hpp"
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <vector>

using namespace liquid;
using namespace liquid::trajectory;
using namespace liquid::ode;

static DenseOperator pauli_x() {
    DenseOperator op(2);
    op(0, 1) = Scalar{1.0, 0.0};
    op(1, 0) = Scalar{1.0, 0.0};
    return op;
}

static DenseOperator pauli_y() {
    DenseOperator op(2);
    op(0, 1) = Scalar{0.0, -1.0};
    op(1, 0) = Scalar{0.0, 1.0};
    return op;
}

static DenseOperator pauli_z() {
    DenseOperator op(2);
    op(0, 0) = Scalar{1.0, 0.0};
    op(1, 1) = Scalar{-1.0, 0.0};
    return op;
}

static DenseOperator scaled(DenseOperator op, double factor) {
    for (Dim i = 0; i < 2; ++i)
        for (Dim j = 0; j < 2; ++j)
            op(i, j) *= factor;
    return op;
}

static DenseOperator add(DenseOperator a, const DenseOperator& b) {
    for (Dim i = 0; i < 2; ++i)
        for (Dim j = 0; j < 2; ++j)
            a(i, j) += b(i, j);
    return a;
}

static DenseOperator sigma_minus(double scale) {
    DenseOperator op(2);
    op(1, 0) = Scalar{scale, 0.0};
    return op;
}

static DenseOperator zero_jump() {
    return DenseOperator(2);
}

static double expect(const DenseOperator& op, const StateVector& psi) {
    const Real norm = psi.norm_sq();
    return norm > 1e-30 ? expectation(op, psi).real() / norm : 0.0;
}

struct Trace {
    std::vector<double> t, x, y, z, x_sem, y_sem, z_sem;
};

static Trace run_case(DenseOperator H,
                      const std::vector<DenseOperator>& jumps,
                      const std::vector<double>& times,
                      int trajectories, Seed seed) {
    DenseOpenSystem system(std::move(H),
        LindbladSet<DenseTag>(std::vector<DenseOperator>(jumps)));
    const DenseOperator sx = pauli_x();
    const DenseOperator sy = pauli_y();
    const DenseOperator sz = pauli_z();
    const int nt = static_cast<int>(times.size());
    std::vector<double> sums(3 * nt, 0.0), sums2(3 * nt, 0.0);
    PropagatorConfig cfg;
    cfg.dt_initial = 2e-3;
    cfg.atol = 1e-9;
    cfg.rtol = 1e-8;

    for (int traj = 0; traj < trajectories; ++traj) {
        StateVector psi0(2);
        psi0[0] = Scalar{1.0, 0.0};
        auto ts = make_trajectory_state(psi0, 0.0, times.back(),
            static_cast<TrajId>(traj), seed, DiagnosticLevel::None);
        RK4Stepper stepper(cfg.dt_initial);
        MCWFPropagator<DenseOpenSystem, RK4Stepper> prop(&system, stepper, cfg);
        for (int j = 0; j < nt; ++j) {
            if (j > 0) {
                if (prop.advance(ts, times[j]) == StepOutcome::Failed)
                    throw std::runtime_error("LiQuID trajectory failed");
            }
            const double values[3] = {expect(sx, ts.core.psi),
                                      expect(sy, ts.core.psi),
                                      expect(sz, ts.core.psi)};
            for (int k = 0; k < 3; ++k) {
                sums[k * nt + j] += values[k];
                sums2[k * nt + j] += values[k] * values[k];
            }
        }
    }

    Trace out;
    out.t = times;
    out.x.resize(nt); out.y.resize(nt); out.z.resize(nt);
    out.x_sem.resize(nt); out.y_sem.resize(nt); out.z_sem.resize(nt);
    for (int j = 0; j < nt; ++j) {
        double* means[3] = {&out.x[j], &out.y[j], &out.z[j]};
        double* sems[3] = {&out.x_sem[j], &out.y_sem[j], &out.z_sem[j]};
        for (int k = 0; k < 3; ++k) {
            const double n = static_cast<double>(trajectories);
            *means[k] = sums[k * nt + j] / n;
            const double variance = std::max(0.0,
                sums2[k * nt + j] / n - *means[k] * *means[k]);
            *sems[k] = trajectories > 1 ? std::sqrt(variance / n) : 0.0;
        }
    }
    return out;
}

static void write_trace(std::ofstream& out, const char* name, const Trace& trace) {
    for (std::size_t j = 0; j < trace.t.size(); ++j) {
        out << name << ',' << trace.t[j] << ','
            << trace.x[j] << ',' << trace.y[j] << ',' << trace.z[j] << ','
            << trace.x_sem[j] << ',' << trace.y_sem[j] << ',' << trace.z_sem[j] << '\n';
    }
}

int main(int argc, char** argv) {
    const char* output = argc > 1 ? argv[1] : "liquid_qubit_dynamics.csv";
    const double delta = 2.0 * M_PI;
    const double g = 0.25;
    const double theta = 0.2 * M_PI;
    const int nt = 1000;
    std::vector<double> times(nt);
    for (int j = 0; j < nt; ++j) times[j] = 5.0 * j / (nt - 1);

    DenseOperator sx = pauli_x();
    DenseOperator sy = pauli_y();
    DenseOperator sz = pauli_z();
    DenseOperator basic_H = scaled(sx, delta / 2.0);
    DenseOperator phase = scaled(sz, std::sqrt(g));
    Trace basic = run_case(basic_H, {phase}, times, 512, 1101);

    DenseOperator rotating_H = add(scaled(sz, delta * std::cos(theta)),
                                   scaled(sx, delta * std::sin(theta)));
    // LiQuID v0.7 requires a nonempty Lindblad set. This zero operator is
    // physically inert and represents QuTiP's empty collapse-operator list.
    Trace rotating = run_case(rotating_H, {zero_jump()}, times, 1, 1102);
    Trace dephase = run_case(rotating_H, {scaled(sz, std::sqrt(0.5))},
                             times, 512, 1103);
    Trace relax = run_case(rotating_H, {sigma_minus(std::sqrt(0.5))},
                           times, 512, 1104);

    std::ofstream out(output);
    if (!out) return 2;
    out << std::setprecision(12)
        << "case,time,x,y,z,x_sem,y_sem,z_sem\n";
    write_trace(out, "basic", basic);
    write_trace(out, "rotating", rotating);
    write_trace(out, "dephase", dephase);
    write_trace(out, "relax", relax);

    std::ofstream analytic(std::string(output) + ".analytic.csv");
    analytic << "time,sz_analytic\n";
    for (double t : times)
        analytic << std::setprecision(12) << t << ','
                 << std::cos(delta * t) * std::exp(-g * t) << '\n';

    std::printf("wrote %s and %s.analytic.csv\n", output, output);
    return 0;
}
      
