#pragma once

// liquid/simulation/time_series.hpp
// ─────────────────────────────────────────────────────────────────────────────
// TimeSeriesBuilder: time-resolved MCWF ensembles, parallel by default.
//
// WHY THIS EXISTS
//   Simulation::run(psi0, t0, T) returns each observable at T only.
//   For <O>(t) curves the efficient method is to integrate every trajectory
//   ONCE and sample observables along the way. That is what this header does,
//   on top of MCWFPropagator, with threads, statistics and output handled for
//   you.
//
// USAGE
//
//   SparseOpenSystem system(H, LindbladSet<SparseTag>(std::move(jumps)));
//
//   auto res = TimeSeriesBuilder(system)
//       .times(0.0, 60.0, 4001)         // output grid, inclusive, t0 = 0.0
//       .stop_at_sem(0.01)              // adaptive N (or .trajectories(1000) for fixed N)
//       .seed(1212)
//       .dt(2e-3).tolerances(1e-9, 1e-7)
//       .observe("Pe",    p_atom)       // SparseOperator or DenseOperator
//       .observe("n_cav", n_cavity)
//       .observe("custom", [](const StateVector& psi) -> Real { ... })
//       .run(psi0);
//
//   res.mean(0, j), res.sem(0, j)       // observable index, time index
//   res.save_tsv("out.dat");
//
// STOPPING (adaptive N)
//   .trajectories(n)                fixed N, no stopping test
//   .stop_at_sem(eps)               max over ALL observables and ALL times of
//                                   SEM <= eps   (absolute, observable units)
//   .stop_at_rel_sem(eps, floor)    SEM / max(|mean|, floor * max_t|mean|) <= eps
//                                   per observable; the floor keeps zero
//                                   crossings and decaying tails from making
//                                   the target unreachable (floor = 0 gives the
//                                   plain relative SEM, which diverges there)
//   .min_trajectories(n)  .max_trajectories(n)  .max_wall_time(seconds)
//   If both stop_at_* are set, both must hold.
//   Trajectories are added in batches sized from SEM ~ 1/sqrt(N). Because
//   trajectory i always has seed (global_seed, i), an adaptive run that ends at
//   N is the same ensemble as a fixed run with .trajectories(N).
//   The result reports converged / stop_reason / achieved target ratio.
//
// BEHAVIOUR
//   * Threads: std::thread, no compiler flag beyond -pthread (Linux/macOS).
//     Default is hardware_concurrency(); change with .threads(n).
//   * Trajectory i always uses seed (global_seed, i), so the SAMPLES do not
//     depend on the thread count. Ensemble sums are merged per thread, so
//     means/SEMs can differ between thread counts at the 1e-15 rounding level.
//   * A trajectory that fails numerically is dropped entirely and counted in
//     result.failed. Partial trajectories never enter the statistics.
//   * Custom observables are called concurrently from several threads, so
//     they must be reentrant (no unsynchronised shared mutable state) and
//     must normalise by <psi|psi> themselves, like every LiQuID observable.
//   * The system must outlive run(). It is only read, never modified.
//
// SAMPLING NOTE (important)
//   MCWFPropagator::advance(ts, t) returns at the FIRST quantum jump, with
//   ts.core.t < t. Sampling right after a single advance() call therefore
//   reads the state at the jump time and labels it with t. This header keeps
//   calling advance() until the trajectory has really reached each output
//   time.
// ─────────────────────────────────────────────────────────────────────────────

#include "liquid/core/types.hpp"
#include "liquid/core/config.hpp"
#include "liquid/linalg/dense.hpp"
#include "liquid/linalg/sparse.hpp"
#include "liquid/ode/dopri45.hpp"
#include "liquid/trajectory/trajectory_state.hpp"
#include "liquid/trajectory/mcwf_propagator.hpp"
#include "liquid/ensemble/running_statistics.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <exception>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace liquid {

// ── SeriesObservable ──────────────────────────────────────────────────────────
// eval(psi, scratch): psi is the (possibly unnormalised) MCWF state;
// scratch is a per-thread StateVector of size dim, free for the callee to use.

struct SeriesObservable {
    std::string name;
    std::function<Real(const StateVector& psi, StateVector& scratch)> eval;
};

// <psi|O|psi> / <psi|psi> for a Dense or Sparse operator, without any
// per-call allocation (the scratch vector is reused).
template<typename Op>
SeriesObservable make_series_observable(std::string name, Op op) {
    auto p = std::make_shared<const Op>(std::move(op));
    return SeriesObservable{
        std::move(name),
        [p](const StateVector& psi, StateVector& scratch) -> Real {
            const Real norm_sq = psi.norm_sq();
            if (norm_sq < 1e-300) return 0.0;
            scratch.set_zero();
            p->apply_add(psi, Scalar{1.0, 0.0}, scratch);
            return StateVector::inner(psi, scratch).real() / norm_sq;
        }};
}

// ── TimeSeriesResult ──────────────────────────────────────────────────────────

class TimeSeriesResult {
public:
    std::vector<Real>        times;
    std::vector<std::string> names;
    std::size_t trajectories = 0;   // successful trajectories in the statistics
    std::size_t failed       = 0;   // dropped (numerical failure)
    std::size_t threads      = 0;   // worker threads used
    Real        wall_seconds = 0.0;
    bool        converged    = true;    // stopping target met (always true for fixed N)
    std::string stop_reason;            // "fixed N", "target met", "max trajectories", "wall time"
    Real        achieved     = 0.0;     // worst statistic / target; <= 1 means met (0 for fixed N)

    std::size_t num_times()       const noexcept { return times.size(); }
    std::size_t num_observables() const noexcept { return names.size(); }

    // Ensemble mean / standard error of observable k at time index j.
    Real mean(std::size_t k, std::size_t j) const { return mean_.at(k * times.size() + j); }
    Real sem (std::size_t k, std::size_t j) const { return sem_ .at(k * times.size() + j); }

    // Fill the value arrays (layout [k * num_times + j]). Used by deterministic
    // solvers (reference/lindblad_solver.hpp) that produce a result without Monte Carlo.
    void set_values(std::vector<Real> mean, std::vector<Real> sem) {
        mean_ = std::move(mean);
        sem_  = std::move(sem);
    }

    // Observable index from its name (throws std::out_of_range if unknown).
    std::size_t index_of(const std::string& name) const {
        for (std::size_t k = 0; k < names.size(); ++k)
            if (names[k] == name) return k;
        throw std::out_of_range("TimeSeriesResult: unknown observable '" + name + "'");
    }

    // Whole series by name.
    std::vector<Real> mean_series(const std::string& name) const { return slice(mean_, index_of(name)); }
    std::vector<Real> sem_series (const std::string& name) const { return slice(sem_,  index_of(name)); }

    // Tab-separated file: time_header, then <name> and <name>_sem per observable.
    // Times are multiplied by time_scale (e.g. pass g to write g*t).
    void save_tsv(const std::string& path,
                  const std::string& time_header = "t",
                  Real time_scale = 1.0,
                  bool with_sem = true) const {
        std::ofstream out(path);
        if (!out) throw std::runtime_error("TimeSeriesResult: cannot open " + path);
        out << std::setprecision(12) << time_header;
        for (const auto& n : names) {
            out << '\t' << n;
            if (with_sem) out << '\t' << n << "_sem";
        }
        out << '\n';
        for (std::size_t j = 0; j < times.size(); ++j) {
            out << times[j] * time_scale;
            for (std::size_t k = 0; k < names.size(); ++k) {
                out << '\t' << mean(k, j);
                if (with_sem) out << '\t' << sem(k, j);
            }
            out << '\n';
        }
    }

private:
    template<typename, typename> friend class TimeSeriesBuilder;

    std::vector<Real> slice(const std::vector<Real>& v, std::size_t k) const {
        const std::size_t nt = times.size();
        return std::vector<Real>(v.begin() + k * nt, v.begin() + (k + 1) * nt);
    }

    std::vector<Real> mean_;   // layout: [k * num_times + j]
    std::vector<Real> sem_;
};

// ── Stepper factory ───────────────────────────────────────────────────────────
// A default-constructed DormandPrince45 ignores PropagatorConfig (atol, rtol,
// dt_max ...). Build it from the config instead, as EnsembleManager does.

namespace detail {
template<typename StepperType>
StepperType make_series_stepper(const PropagatorConfig& pc) {
    if constexpr (std::is_same_v<StepperType, ode::DormandPrince45>) {
        ode::DormandPrince45Config c;
        c.atol = pc.atol;           c.rtol = pc.rtol;
        c.dt_initial = pc.dt_initial;
        c.dt_min = pc.dt_min;       c.dt_max = pc.dt_max;
        return StepperType(c);
    } else {
        return StepperType();
    }
}
} // namespace detail

// ── TimeSeriesBuilder ─────────────────────────────────────────────────────────

template<typename SystemType, typename StepperType = ode::DormandPrince45>
class TimeSeriesBuilder {
public:
    using Propagator = trajectory::MCWFPropagator<SystemType, StepperType>;

    // The builder keeps a pointer: the system must outlive run().
    explicit TimeSeriesBuilder(const SystemType& system) : system_(&system) {}
    TimeSeriesBuilder(SystemType&&) = delete;   // refuse temporaries (dangling)

    // ── Output grid ───────────────────────────────────────────────────────────
    // The trajectory starts at the FIRST grid time (that sample is psi0) and
    // ends at the last one.

    TimeSeriesBuilder& times(Real t_begin, Real t_end, std::size_t n_points) {
        if (n_points < 2) throw std::invalid_argument("times: need at least 2 points");
        times_.resize(n_points);
        for (std::size_t j = 0; j < n_points; ++j)
            times_[j] = t_begin + (t_end - t_begin) * static_cast<Real>(j)
                                / static_cast<Real>(n_points - 1);
        return *this;
    }
    TimeSeriesBuilder& times(std::vector<Real> grid) { times_ = std::move(grid); return *this; }

    // ── Observables ───────────────────────────────────────────────────────────

    TimeSeriesBuilder& observe(std::string name, SparseOperator op) {
        obs_.push_back(make_series_observable(std::move(name), std::move(op)));
        return *this;
    }
    TimeSeriesBuilder& observe(std::string name, DenseOperator op) {
        obs_.push_back(make_series_observable(std::move(name), std::move(op)));
        return *this;
    }
    // Callable: Real(const StateVector&). Must be reentrant and self-normalising.
    template<typename F,
             typename = std::enable_if_t<std::is_invocable_r_v<Real, F&, const StateVector&>>>
    TimeSeriesBuilder& observe(std::string name, F fn) {
        obs_.push_back(SeriesObservable{std::move(name),
            [fn = std::move(fn)](const StateVector& psi, StateVector&) -> Real {
                return fn(psi);
            }});
        return *this;
    }

    // ── Ensemble / solver settings ────────────────────────────────────────────

    TimeSeriesBuilder& trajectories(std::size_t n)      { fixed_n_ = n;  return *this; }
    TimeSeriesBuilder& seed(Seed s)                     { seed_    = s;  return *this; }
    TimeSeriesBuilder& threads(std::size_t n)           { threads_ = n;  return *this; }  // 0 = auto
    TimeSeriesBuilder& progress(bool on = true)         { progress_ = on; return *this; }
    TimeSeriesBuilder& dt(Real dt_initial)              { cfg_.dt_initial = dt_initial; return *this; }
    TimeSeriesBuilder& dt_max(Real v)                   { cfg_.dt_max = v; return *this; }
    TimeSeriesBuilder& tolerances(Real atol, Real rtol) { cfg_.atol = atol; cfg_.rtol = rtol; return *this; }
    TimeSeriesBuilder& propagator(const PropagatorConfig& c) { cfg_ = c; return *this; }

    // ── Adaptive stopping ─────────────────────────────────────────────────────

    // Absolute: max over all observables and times of SEM <= eps.
    TimeSeriesBuilder& stop_at_sem(Real eps) { abs_target_ = eps; return *this; }
    // Relative with floor: SEM / max(|mean|, floor * max_t |mean|) <= eps, per observable.
    TimeSeriesBuilder& stop_at_rel_sem(Real eps, Real floor_fraction = 0.05) {
        rel_target_ = eps; rel_floor_ = floor_fraction; return *this;
    }
    TimeSeriesBuilder& min_trajectories(std::size_t n) { min_n_ = n; return *this; }
    TimeSeriesBuilder& max_trajectories(std::size_t n) { max_n_ = n; return *this; }
    TimeSeriesBuilder& max_wall_time(Real seconds)     { wall_limit_ = seconds; return *this; }

    // ── Run ───────────────────────────────────────────────────────────────────

    TimeSeriesResult run(const StateVector& psi0) const {
        validate(psi0);

        const std::size_t nt = times_.size();
        const std::size_t no = obs_.size();
        const std::size_t ndim = no * nt;
        const Dim         dim = psi0.size();
        const Real        t_begin = times_.front();
        const Real        t_end   = times_.back();

        const bool adaptive = abs_target_ > 0.0 || rel_target_ > 0.0;
        const std::size_t n_min = adaptive ? (min_n_ ? min_n_ : 200)     : fixed_n_;
        const std::size_t n_max = adaptive ? (max_n_ ? max_n_ : 100000)  : fixed_n_;

        std::size_t n_threads = threads_ > 0
            ? threads_
            : std::max<std::size_t>(1, std::thread::hardware_concurrency());
        n_threads = std::max<std::size_t>(1, std::min(n_threads, n_max));

        const auto wall_start = std::chrono::steady_clock::now();
        auto elapsed = [&] {
            return std::chrono::duration<Real>(std::chrono::steady_clock::now() - wall_start).count();
        };

        ensemble::RunningStatistics total(ndim);
        std::size_t failed = 0;

        // Run trajectory ids [first, first + count) on the thread pool and
        // merge their statistics into `total`.
        auto run_batch = [&](std::size_t first, std::size_t count) {
            const std::size_t nth = std::min(n_threads, count);
            std::vector<ensemble::RunningStatistics> local(nth, ensemble::RunningStatistics(ndim));
            std::vector<std::size_t> local_failed(nth, 0);
            std::atomic<std::size_t> next{0};
            std::atomic<bool>        cancel{false};
            std::exception_ptr       first_error;
            std::mutex               err_mutex;

            auto worker = [&](std::size_t w) {
                try {
                    StateVector       scratch(dim);
                    std::vector<Real> sample(ndim);
                    Propagator prop(system_,
                                    detail::make_series_stepper<StepperType>(cfg_), cfg_);
                    for (;;) {
                        const std::size_t local_i = next.fetch_add(1);
                        if (local_i >= count || cancel.load()) break;
                        if (wall_limit_ > 0.0 && elapsed() > wall_limit_) break;

                        auto ts = trajectory::make_trajectory_state(
                            psi0, t_begin, t_end,
                            static_cast<TrajId>(first + local_i), seed_, DiagnosticLevel::None);
                        prop.stepper().reset(cfg_.dt_initial);

                        bool ok = true;
                        for (std::size_t j = 0; j < nt && ok; ++j) {
                            if (ts.core.status != TrajectoryStatus::Completed) {
                                // advance() stops at every jump; keep going until
                                // the trajectory has actually reached times_[j].
                                for (;;) {
                                    const auto out = prop.advance(ts, times_[j]);
                                    if (out == trajectory::StepOutcome::Failed) { ok = false; break; }
                                    if (out != trajectory::StepOutcome::JumpOccurred) break;
                                }
                                if (!ok) break;
                            }
                            for (std::size_t k = 0; k < no; ++k)
                                sample[k * nt + j] = obs_[k].eval(ts.core.psi, scratch);
                        }
                        if (ok) local[w].update(sample); else ++local_failed[w];
                    }
                } catch (...) {
                    cancel.store(true);
                    std::lock_guard<std::mutex> lk(err_mutex);
                    if (!first_error) first_error = std::current_exception();
                }
            };

            if (nth == 1) {
                worker(0);
            } else {
                std::vector<std::thread> pool;
                pool.reserve(nth);
                for (std::size_t w = 0; w < nth; ++w) pool.emplace_back(worker, w);
                for (auto& th : pool) th.join();
            }
            if (first_error) std::rethrow_exception(first_error);
            for (std::size_t w = 0; w < nth; ++w) { total.merge(local[w]); failed += local_failed[w]; }
        };

        // Batch loop: first batch = n_min, then sized from SEM ~ 1/sqrt(N).
        std::size_t started = 0, batch = n_min;
        bool converged = !adaptive;
        Real ratio = 0.0;
        std::string reason = adaptive ? "max trajectories" : "fixed N";

        while (started < n_max) {
            batch = std::min(batch, n_max - started);
            run_batch(started, batch);
            started += batch;
            if (!adaptive) break;

            if (total.count() >= 2) {
                ratio = worst_ratio(total, no, nt);
                if (progress_)
                    std::fprintf(stderr, "  N = %zu  worst SEM / target = %.3g\n", total.count(), ratio);
                if (ratio <= 1.0) { converged = true; reason = "target met"; break; }
            }
            if (wall_limit_ > 0.0 && elapsed() > wall_limit_) { reason = "wall time"; break; }

            // Needed N from SEM ~ 1/sqrt(N), +10% safety, at least one trajectory per thread.
            const Real need = std::ceil(static_cast<Real>(std::max<std::size_t>(total.count(), 1))
                                        * std::max(ratio, 1.0) * std::max(ratio, 1.0) * 1.1);
            const std::size_t need_n = need > static_cast<Real>(n_max) ? n_max : static_cast<std::size_t>(need);
            batch = std::max<std::size_t>(need_n > started ? need_n - started : 0, n_threads);
        }

        if (total.count() == 0)
            throw std::runtime_error("TimeSeriesBuilder: no trajectory completed");

        TimeSeriesResult res;
        res.times        = times_;
        res.trajectories = total.count();
        res.failed       = failed;
        res.threads      = n_threads;
        res.wall_seconds = elapsed();
        res.converged    = converged;
        res.stop_reason  = reason;
        res.achieved     = adaptive ? ratio : 0.0;
        for (const auto& o : obs_) res.names.push_back(o.name);
        res.mean_ = total.mean_vec();
        res.sem_.resize(ndim);
        for (std::size_t i = 0; i < ndim; ++i) res.sem_[i] = total.sem(i);
        return res;
    }

    // Access for fine tuning (jump_tol, jump_bisect_max, dt_min ...).
    PropagatorConfig& propagator_config() noexcept { return cfg_; }

private:
    // Worst (SEM / allowed SEM) over observables and times. <= 1 means every target is met.
    Real worst_ratio(const ensemble::RunningStatistics& st,
                     std::size_t no, std::size_t nt) const {
        Real worst = 0.0;
        for (std::size_t k = 0; k < no; ++k) {
            Real scale = 0.0;
            if (rel_target_ > 0.0)
                for (std::size_t j = 0; j < nt; ++j)
                    scale = std::max(scale, std::abs(st.mean(k * nt + j)));
            for (std::size_t j = 0; j < nt; ++j) {
                const Real s = st.sem(k * nt + j);
                if (!(s > 0.0)) continue;               // zero variance: already exact
                if (abs_target_ > 0.0) worst = std::max(worst, s / abs_target_);
                if (rel_target_ > 0.0) {
                    const Real denom = std::max(std::abs(st.mean(k * nt + j)), rel_floor_ * scale);
                    worst = std::max(worst, denom > 1e-300 ? s / (denom * rel_target_)
                                                           : std::numeric_limits<Real>::infinity());
                }
            }
        }
        return worst;
    }

    void validate(const StateVector& psi0) const {
        if (obs_.empty())
            throw std::invalid_argument("TimeSeriesBuilder: add at least one observable");
        if (times_.size() < 2)
            throw std::invalid_argument("TimeSeriesBuilder: set an output grid with .times(...)");
        for (std::size_t j = 1; j < times_.size(); ++j)
            if (!(times_[j] >= times_[j - 1]))
                throw std::invalid_argument("TimeSeriesBuilder: times must be non-decreasing");
        if (!(times_.back() > times_.front()))
            throw std::invalid_argument("TimeSeriesBuilder: last time must exceed first time");
        const bool adaptive = abs_target_ > 0.0 || rel_target_ > 0.0;
        if (adaptive && fixed_n_ != 1000)
            throw std::invalid_argument(
                "TimeSeriesBuilder: with stop_at_*, use min_trajectories/max_trajectories, not trajectories()");
        if (adaptive && min_n_ && max_n_ && min_n_ > max_n_)
            throw std::invalid_argument("TimeSeriesBuilder: min_trajectories > max_trajectories");
        if (fixed_n_ == 0)
            throw std::invalid_argument("TimeSeriesBuilder: trajectories must be >= 1");
        if (psi0.size() != system_->hilbert_dim())
            throw std::invalid_argument("TimeSeriesBuilder: psi0 dimension != system dimension");
        if (!(psi0.norm() > 0.0))
            throw std::invalid_argument("TimeSeriesBuilder: psi0 has zero norm");
    }

    const SystemType*            system_;
    std::vector<Real>            times_;
    std::vector<SeriesObservable> obs_;
    std::size_t                  fixed_n_  = 1000;   // used when no stop_at_* is set
    std::size_t                  min_n_    = 0;      // 0 = default (200) in adaptive mode
    std::size_t                  max_n_    = 0;      // 0 = default (100000) in adaptive mode
    Real                         abs_target_ = 0.0;
    Real                         rel_target_ = 0.0;
    Real                         rel_floor_  = 0.05;
    Real                         wall_limit_ = 0.0;
    Seed                         seed_     = 42;
    std::size_t                  threads_  = 0;
    bool                         progress_ = false;
    PropagatorConfig             cfg_{};
};

// C++17 CTAD: TimeSeriesBuilder b(system);  → TimeSeriesBuilder<SystemType, DormandPrince45>
template<typename SystemType>
TimeSeriesBuilder(const SystemType&) -> TimeSeriesBuilder<SystemType, ode::DormandPrince45>;

} // namespace liquid
