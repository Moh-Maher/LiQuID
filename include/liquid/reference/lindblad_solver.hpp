#pragma once

// liquid/reference/lindblad_solver.hpp
// ─────────────────────────────────────────────────────────────────────────────
// Deterministic Lindblad master-equation reference solver + MCWF comparison.
//
// PURPOSE
//   Ground truth for validating MCWF ensembles inside LiQuID itself (tests, CI,
//   convergence studies) without QuTiP. It is a REFERENCE solver, not a general
//   mesolve replacement:
//     * time-independent systems only (Dense or Sparse OpenSystem)
//     * stores the full density matrix: O(d^2) memory, O(d^3) work per RHS call
//       (practical up to a few hundred states; beyond that MCWF is the right tool)
//     * returns means only; there is no variance, so sem = 0
//
// EQUATION
//   drho/dt = -i (H_eff rho - rho H_eff^†) + sum_k L_k rho L_k^†,
//   H_eff = H - (i/2) sum_k L_k^† L_k.
//   For Hermitian rho,  rho H_eff^† = (H_eff rho)^†  and  L rho L^† = L (L rho)^†,
//   so only the action of H_eff and L_k on columns is needed (no adjoints).
//   Integrated with the library's DormandPrince45 on the flattened d^2 vector.
//
// USAGE
//
//   auto mc  = TimeSeriesBuilder(system).times(0, 60, 401).stop_at_sem(0.01)
//                  .observe("Pe", p_atom).observe("n_cav", n_cav).run(psi0);
//
//   auto ref = LindbladSolver(system).times(mc.times)           // same grid
//                  .observe("Pe", p_atom).observe("n_cav", n_cav).run(psi0);
//
//   auto rep = compare(mc, ref);          // errors and z-scores per observable
//   rep.print();   assert(rep.passed);
//
// Z-SCORES
//   z = (mean_MC - mean_ref) / SEM_MC. Valid when SEM is a good estimate of the
//   noise, i.e. once enough trajectories hit the rare events that drive the
//   variance. At very early times, where only a handful of trajectories have
//   jumped, SEM is itself unreliable and z can have heavy tails.
//   z is correlated between neighbouring times, so a max over many points of
//   2 to 3 is normal. Default pass threshold: max |z| <= 4.
// ─────────────────────────────────────────────────────────────────────────────

#include "liquid/core/types.hpp"
#include "liquid/linalg/dense.hpp"
#include "liquid/linalg/sparse.hpp"
#include "liquid/ode/dopri45.hpp"
#include "liquid/simulation/time_series.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace liquid {

template<typename SystemType>
class LindbladSolver {
public:
    explicit LindbladSolver(const SystemType& system) : system_(&system) {}
    LindbladSolver(SystemType&&) = delete;   // refuse temporaries (dangling)

    // Output grid. The solution starts at the first time with rho(t0) = |psi0><psi0|.
    LindbladSolver& times(Real t_begin, Real t_end, std::size_t n_points) {
        if (n_points < 2) throw std::invalid_argument("times: need at least 2 points");
        times_.resize(n_points);
        for (std::size_t j = 0; j < n_points; ++j)
            times_[j] = t_begin + (t_end - t_begin) * static_cast<Real>(j)
                                / static_cast<Real>(n_points - 1);
        return *this;
    }
    LindbladSolver& times(std::vector<Real> grid) { times_ = std::move(grid); return *this; }

    // Observable Tr(O rho). O may be a Dense or Sparse operator.
    LindbladSolver& observe(std::string name, SparseOperator op) { return add(std::move(name), std::move(op)); }
    LindbladSolver& observe(std::string name, DenseOperator op)  { return add(std::move(name), std::move(op)); }

    // Reference-grade defaults: much tighter than MCWF's.
    LindbladSolver& tolerances(Real atol, Real rtol) { cfg_.atol = atol; cfg_.rtol = rtol; return *this; }
    LindbladSolver& dt(Real dt_initial) { cfg_.dt_initial = dt_initial; return *this; }
    LindbladSolver& dt_max(Real v)      { cfg_.dt_max = v; return *this; }

    // |Tr rho - 1| and worst |Im Tr(rho)| seen during the last run().
    Real last_trace_error() const noexcept { return trace_error_; }

    TimeSeriesResult run(const StateVector& psi0) {
        validate(psi0);

        const std::size_t d  = psi0.size();
        const std::size_t nt = times_.size();
        const std::size_t no = obs_.size();

        // ── Work buffers (columns of d x d matrices) ──────────────────────────
        using Mat = std::vector<StateVector>;
        auto make_mat = [&] { return Mat(d, StateVector(d)); };
        Mat R = make_mat(), B = make_mat(), Y = make_mat(), Yd = make_mat(), Z = make_mat();

        auto unpack = [&](const StateVector& y, Mat& M) {
            for (std::size_t j = 0; j < d; ++j)
                for (std::size_t i = 0; i < d; ++i) M[j][i] = y[j * d + i];
        };
        auto apply_cols = [&](auto&& apply, const Mat& in, Mat& out) {
            for (std::size_t j = 0; j < d; ++j) apply(in[j], out[j]);
        };
        auto op_apply = [&](const auto& op) {
            return [&op](const StateVector& in, StateVector& out) {
                out.set_zero();
                op.apply_add(in, Scalar{1.0, 0.0}, out);
            };
        };

        const auto& Heff = system_->H_eff();
        const auto& Lset = system_->lindblad();
        const std::size_t nch = Lset.num_channels();

        // drho/dt accumulated into `accum` (stepper contract: accum += f).
        auto rhs = [&](Real /*t*/, const StateVector& y, StateVector& accum) {
            unpack(y, R);
            apply_cols(op_apply(Heff), R, B);                       // B = H_eff rho
            for (std::size_t j = 0; j < d; ++j)
                for (std::size_t i = 0; i < d; ++i)                 // -i (B - B^†)
                    accum[j * d + i] += Scalar{0.0, -1.0} * (B[j][i] - std::conj(B[i][j]));
            for (std::size_t k = 0; k < nch; ++k) {
                const auto& L = Lset.channel_op(k);
                apply_cols(op_apply(L), R, Y);                      // Y  = L rho
                for (std::size_t j = 0; j < d; ++j)
                    for (std::size_t i = 0; i < d; ++i) Yd[j][i] = std::conj(Y[i][j]);   // Y^†
                apply_cols(op_apply(L), Yd, Z);                     // Z  = L Y^† = L rho L^†
                for (std::size_t j = 0; j < d; ++j)
                    for (std::size_t i = 0; i < d; ++i) accum[j * d + i] += Z[j][i];
            }
        };

        // ── Initial state rho0 = |psi><psi| / <psi|psi> ───────────────────────
        StateVector y(d * d), y_new(d * d);
        const Real n2 = psi0.norm_sq();
        for (std::size_t j = 0; j < d; ++j)
            for (std::size_t i = 0; i < d; ++i)
                y[j * d + i] = psi0[i] * std::conj(psi0[j]) / n2;

        // ── Sampling: Tr(O rho) = sum_j (O rho_col_j)[j] ──────────────────────
        std::vector<Real> mean(no * nt, 0.0);
        StateVector tmp(d);
        trace_error_ = 0.0;
        auto sample = [&](std::size_t j_t) {
            unpack(y, R);
            Scalar tr{0.0, 0.0};
            for (std::size_t j = 0; j < d; ++j) tr += R[j][j];
            trace_error_ = std::max(trace_error_, std::abs(tr - Scalar{1.0, 0.0}));
            for (std::size_t k = 0; k < no; ++k) {
                Scalar acc{0.0, 0.0};
                for (std::size_t j = 0; j < d; ++j) { obs_[k].apply(R[j], tmp); acc += tmp[j]; }
                mean[k * nt + j_t] = acc.real();
            }
        };

        // ── Integrate ─────────────────────────────────────────────────────────
        ode::DormandPrince45 stepper(cfg_);
        Real t = times_.front(), step = cfg_.dt_initial;
        sample(0);
        for (std::size_t jt = 1; jt < nt; ++jt) {
            std::size_t guard = 0;
            while (times_[jt] - t > 1e-13 * (1.0 + std::abs(t))) {
                const auto r = stepper.try_step(t, y, y_new, step, times_[jt], rhs);
                if (!r.accepted)
                    throw std::runtime_error("LindbladSolver: step size collapsed");
                if (++guard > 10000000)
                    throw std::runtime_error("LindbladSolver: too many steps");
                y.copy_from(y_new);
                t += r.dt_taken;
                step = r.dt_next;
            }
            sample(jt);
        }

        TimeSeriesResult res;
        res.times = times_;
        for (const auto& o : obs_) res.names.push_back(o.name);
        res.trajectories = 0;
        res.threads      = 1;
        res.converged    = true;
        res.stop_reason  = "deterministic";
        res.set_values(std::move(mean), std::vector<Real>(no * nt, 0.0));
        return res;
    }

private:
    struct Obs { std::string name; std::function<void(const StateVector&, StateVector&)> apply; };

    template<typename Op>
    LindbladSolver& add(std::string name, Op op) {
        auto p = std::make_shared<const Op>(std::move(op));
        obs_.push_back(Obs{std::move(name), [p](const StateVector& in, StateVector& out) {
            out.set_zero();
            p->apply_add(in, Scalar{1.0, 0.0}, out);
        }});
        return *this;
    }

    void validate(const StateVector& psi0) const {
        if (obs_.empty())
            throw std::invalid_argument("LindbladSolver: add at least one observable");
        if (times_.size() < 2)
            throw std::invalid_argument("LindbladSolver: set an output grid with .times(...)");
        for (std::size_t j = 1; j < times_.size(); ++j)
            if (!(times_[j] >= times_[j - 1]))
                throw std::invalid_argument("LindbladSolver: times must be non-decreasing");
        if (psi0.size() != system_->hilbert_dim())
            throw std::invalid_argument("LindbladSolver: psi0 dimension != system dimension");
        if (!(psi0.norm() > 0.0))
            throw std::invalid_argument("LindbladSolver: psi0 has zero norm");
    }

    static ode::DormandPrince45Config default_config() {
        ode::DormandPrince45Config c;
        c.atol = 1e-11; c.rtol = 1e-10; c.dt_initial = 1e-3; c.dt_max = 0.05;
        return c;
    }

    const SystemType*                system_;
    std::vector<Real>                times_;
    std::vector<Obs>                 obs_;
    ode::DormandPrince45Config       cfg_ = default_config();
    Real                             trace_error_ = 0.0;
};

template<typename SystemType>
LindbladSolver(const SystemType&) -> LindbladSolver<SystemType>;

// ── Comparison: MCWF ensemble vs deterministic reference ──────────────────────

struct ComparisonRow {
    std::string name;
    Real max_abs_err = 0.0;   // max_j |mc - ref|
    Real rms_err     = 0.0;
    Real z_mean      = 0.0;   // mean of z over times with SEM > 0
    Real z_rms       = 0.0;   // ~1 for a correct, well-sampled ensemble
    Real z_max       = 0.0;   // max |z|
    std::size_t exact_violations = 0;   // times with SEM == 0 but |err| > exact_tol
    bool passed      = true;
};

struct ComparisonReport {
    std::vector<ComparisonRow> rows;
    Real        z_limit = 4.0;
    std::size_t trajectories = 0;
    bool        passed = true;

    void print(std::FILE* f = stdout) const {
        std::fprintf(f, "MCWF (N = %zu) vs reference   [pass: max|z| <= %.1f]\n", trajectories, z_limit);
        std::fprintf(f, "  %-12s %11s %11s %8s %8s %8s  %s\n",
                     "observable", "max|err|", "rms err", "mean z", "rms z", "max|z|", "");
        for (const auto& r : rows)
            std::fprintf(f, "  %-12s %11.3e %11.3e %+8.2f %8.2f %8.2f  %s\n",
                         r.name.c_str(), r.max_abs_err, r.rms_err, r.z_mean, r.z_rms, r.z_max,
                         r.passed ? "ok" : "FAIL");
        std::fprintf(f, "  => %s\n", passed ? "PASS" : "FAIL");
    }
};

// Both results must share the same time grid. Observables are matched by name.
// Points where the MC SEM is exactly zero (e.g. t = t0, before any jump) must agree
// with the reference to exact_tol; they do not enter the z statistics.
inline ComparisonReport compare(const TimeSeriesResult& mc,
                                const TimeSeriesResult& ref,
                                Real z_limit = 4.0,
                                Real exact_tol = 1e-9) {
    if (mc.times.size() != ref.times.size())
        throw std::invalid_argument("compare: different number of time points");
    for (std::size_t j = 0; j < mc.times.size(); ++j)
        if (std::abs(mc.times[j] - ref.times[j]) > 1e-12 * (1.0 + std::abs(mc.times[j])))
            throw std::invalid_argument("compare: time grids differ");

    ComparisonReport rep;
    rep.z_limit = z_limit;
    rep.trajectories = mc.trajectories;
    const std::size_t nt = mc.times.size();

    for (std::size_t k = 0; k < mc.names.size(); ++k) {
        std::size_t kr = 0;
        bool found = false;
        for (; kr < ref.names.size(); ++kr)
            if (ref.names[kr] == mc.names[k]) { found = true; break; }
        if (!found) continue;

        ComparisonRow row;
        row.name = mc.names[k];
        Real sum_sq = 0.0, sum_z = 0.0, sum_z2 = 0.0;
        std::size_t nz = 0;
        for (std::size_t j = 0; j < nt; ++j) {
            const Real err = mc.mean(k, j) - ref.mean(kr, j);
            row.max_abs_err = std::max(row.max_abs_err, std::abs(err));
            sum_sq += err * err;
            const Real s = mc.sem(k, j);
            if (s > 0.0) {
                const Real z = err / s;
                sum_z += z; sum_z2 += z * z; ++nz;
                row.z_max = std::max(row.z_max, std::abs(z));
            } else if (std::abs(err) > exact_tol) {
                ++row.exact_violations;
            }
        }
        row.rms_err = std::sqrt(sum_sq / static_cast<Real>(nt));
        if (nz > 0) {
            row.z_mean = sum_z / static_cast<Real>(nz);
            row.z_rms  = std::sqrt(sum_z2 / static_cast<Real>(nz));
        }
        row.passed = row.z_max <= z_limit && row.exact_violations == 0;
        rep.passed = rep.passed && row.passed;
        rep.rows.push_back(std::move(row));
    }
    if (rep.rows.empty()) rep.passed = false;   // nothing was compared
    return rep;
}

} // namespace liquid
