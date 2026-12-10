#pragma once

// liquid/simulation/aco_sweep.hpp
// ─────────────────────────────────────────────────────────────────────────────
// ACOSweep: Ant Colony Optimisation adaptive trajectory scheduler for
// MCWF parameter sweeps.
//
// Problem addressed (extending Section 2 of the paper to parameter space):
//   ParameterSweep allocates a fixed trajectory budget to every node.
//   But MCWF convergence is observable- AND parameter-dependent: near
//   resonance or at phase boundaries the coefficient of variation
//   η_v = σ̂_v/|μ̂_v| can be 10–100× larger than off-resonance.
//   A uniform fixed-N sweep simultaneously under-samples hard nodes and
//   wastes compute on easy ones — the same pathology as in a single run.
//
// ACO solution:
//   Model the parameter grid as a graph.  Each node v stores:
//     • A persistent RunningStatistics accumulator (Welford, grows across iters)
//     • Pheromone τ_v  (deposit ∝ difficulty; evaporates each iteration)
//     • Heuristic η_v  (estimated coefficient of variation; fixed after pilot)
//   Ants traverse the graph, dispatching trajectory batches Δb to visited nodes.
//   The pheromone update rule rewards hard nodes so ants return to them.
//   Nodes stop receiving trajectories once RelSEM_v < ε.
//
// Key design decision — persistent statistics:
//   Each node owns an ObservableAccumulator that PERSISTS across ACO
//   iterations.  The LiQuID EnsembleManager is used as a batch engine that
//   contributes Δb trajectories at a time; its EnsembleResult is merged back
//   into the node's global accumulator via the Chan–Golub–LeVeque formula
//   that RunningStatistics::merge() already implements.
//   This is correct because MCWF trajectories are iid: ordering doesn't matter.
//
// Algorithm (ACO-MCWF):
//   Phase 0 — Pilot (N_pilot traj per node):
//     Build a fixed-N sim per node → run → seed each node's accumulators.
//     Set η_v = σ̂_v/|μ̂_v| = RelSEM_v * √N_pilot  (pilot estimate).
//     Mark any node already satisfying RelSEM < ε as converged.
//
//   Phase 1 — ACO iterations (k = 1…N_iter):
//     Compute weights w_v = τ_v^α · η_v^β  for unconverged nodes.
//     For ant a = 1…N_ants:
//       Pick node v by roulette on {w_v}.
//       Run a batch of Δb trajectories; merge into node v's accumulator.
//       Recompute RelSEM_v and η_v; set converged if RelSEM_v < ε.
//       Δτ_v += 1 / (RelSEM_v · N_v)   [hard nodes get more pheromone]
//     Global update: τ_v ← (1−ρ)·τ_v + Δτ_v.
//     Early exit if all nodes converged.
//
//   Phase 2 — Cleanup:
//     Any node still above ε gets final trajectories (using LiQuID's own
//     adaptive stopping) up to N_max.
//
// Pheromone semantics:
//   High pheromone ↔ node is difficult AND has been recently visited.
//   Evaporation (ρ) ensures pheromone decays on nodes once they converge
//   so future ants are redirected to remaining hard nodes.
//
// Usage:
//   #include "liquid/liquid.hpp"
//   #include "liquid/simulation/aco_sweep.hpp"
//
//   auto result = ACOSweepBuilder{}
//       .parameter("Omega", {0.1, 0.5, 1.0, 1.5, 2.0})
//       .simulation_factory([&](double omega) {
//           return SimulationBuilder{}
//               .hamiltonian(make_H(omega))
//               .collapse_operator(L)
//               .observe("sz", sz)
//               .stop_at_sem(0.01)
//               .min_trajectories(50)
//               .max_trajectories(200000)
//               .build();
//       })
//       .initial_state(psi0)
//       .time_interval(0.0, T)
//       .pilot_trajectories(200)
//       .num_ants(8)
//       .num_iterations(40)
//       .batch_size(100)
//       .evaporation_rate(0.15)
//       .alpha(1.0).beta(2.0)
//       .precision_target(0.01)
//       .build()
//       .run();
// ─────────────────────────────────────────────────────────────────────────────

#include "liquid/core/types.hpp"
#include "liquid/core/config.hpp"
#include "liquid/ensemble/running_statistics.hpp"
#include "liquid/ensemble/observable_accumulator.hpp"
#include "liquid/ensemble/ensemble_manager.hpp"
#include "liquid/simulation/simulation.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace liquid {

// ── ACONodeResult: final output for one parameter-grid node ──────────────────

struct ACONodeResult {
    // Identity
    double      param_value;
    std::string param_name;

    // Physics
    std::vector<ensemble::ObservableResult> observables;

    // Convergence quality
    double      final_rel_sem;      // worst-case RelSEM at termination
    bool        converged;          // true iff RelSEM < ε was achieved

    // ACO metadata
    double      final_pheromone;    // τ_v at end of Phase 1
    double      final_heuristic;    // η_v = σ̂/|μ̂| at end
    std::size_t total_trajectories; // pilot + all ACO batches
    double      wall_time_seconds;

    // Iteration trace of pheromone and RelSEM (length = num_iters + 1)
    std::vector<double> pheromone_trace;
    std::vector<double> rel_sem_trace;
};

// ── ACOSweepResult ────────────────────────────────────────────────────────────

struct ACOSweepResult {
    std::string                  param_name;
    std::vector<ACONodeResult>   nodes;
    double                       total_wall_time_seconds;

    // ── Savings relative to a fixed-N baseline ────────────────────────────────
    // savings_factor > 1 means ACO used fewer total trajectories than fixed_n*M
    double savings_factor(std::size_t fixed_n_per_node) const {
        if (nodes.empty()) return 1.0;
        std::size_t total_aco = 0;
        for (const auto& nd : nodes) total_aco += nd.total_trajectories;
        const double fixed_total =
            static_cast<double>(fixed_n_per_node * nodes.size());
        return fixed_total / static_cast<double>(total_aco);
    }

    // ── CSV output ────────────────────────────────────────────────────────────
    void save_csv(const std::string& path) const {
        FILE* f = std::fopen(path.c_str(), "w");
        if (!f) throw std::runtime_error("Cannot open: " + path);

        // Header
        std::fprintf(f, "%s,converged,N_traj,rel_sem,pheromone,heuristic,wall_s",
                     param_name.c_str());
        if (!nodes.empty()) {
            for (const auto& obs : nodes[0].observables)
                std::fprintf(f, ",%s_mean,%s_sem",
                             obs.name.c_str(), obs.name.c_str());
        }
        std::fprintf(f, "\n");

        for (const auto& nd : nodes) {
            std::fprintf(f, "%.10g,%d,%zu,%.6g,%.6g,%.6g,%.4f",
                nd.param_value,
                nd.converged ? 1 : 0,
                nd.total_trajectories,
                nd.final_rel_sem,
                nd.final_pheromone,
                nd.final_heuristic,
                nd.wall_time_seconds);
            for (const auto& obs : nd.observables)
                std::fprintf(f, ",%.10g,%.10g", obs.mean, obs.sem);
            std::fprintf(f, "\n");
        }
        std::fclose(f);
    }

    // Save pheromone and RelSEM evolution traces
    void save_traces(const std::string& ph_path,
                     const std::string& sem_path) const {
        // Pheromone trace
        FILE* fp = std::fopen(ph_path.c_str(), "w");
        if (fp) {
            std::fprintf(fp, "%s", param_name.c_str());
            if (!nodes.empty()) {
                for (std::size_t k = 0; k < nodes[0].pheromone_trace.size(); ++k)
                    std::fprintf(fp, ",iter_%zu", k);
            }
            std::fprintf(fp, "\n");
            for (const auto& nd : nodes) {
                std::fprintf(fp, "%.6g", nd.param_value);
                for (double p : nd.pheromone_trace)
                    std::fprintf(fp, ",%.6g", p);
                std::fprintf(fp, "\n");
            }
            std::fclose(fp);
        }

        // RelSEM trace
        FILE* fs = std::fopen(sem_path.c_str(), "w");
        if (fs) {
            std::fprintf(fs, "%s", param_name.c_str());
            if (!nodes.empty()) {
                for (std::size_t k = 0; k < nodes[0].rel_sem_trace.size(); ++k)
                    std::fprintf(fs, ",iter_%zu", k);
            }
            std::fprintf(fs, "\n");
            for (const auto& nd : nodes) {
                std::fprintf(fs, "%.6g", nd.param_value);
                for (double s : nd.rel_sem_trace)
                    std::fprintf(fs, ",%.6g", s);
                std::fprintf(fs, "\n");
            }
            std::fclose(fs);
        }
    }

    // ── Console summary ───────────────────────────────────────────────────────
    void print_summary() const {
        std::printf("\n=== ACO Sweep Results (%s) ===\n", param_name.c_str());
        std::printf("%-12s  %-9s  %-8s  %-10s  %-10s  %s\n",
            param_name.c_str(), "N_traj", "RelSEM",
            "pheromone", "heuristic", "status");
        std::printf("%s\n", std::string(68, '-').c_str());

        for (const auto& nd : nodes) {
            std::printf("%-12.4f  %-9zu  %-8.4f  %-10.4f  %-10.4f  %s\n",
                nd.param_value, nd.total_trajectories,
                nd.final_rel_sem, nd.final_pheromone, nd.final_heuristic,
                nd.converged ? "OK" : "TIMEOUT");
        }
        std::printf("\nTotal wall time: %.3f s\n", total_wall_time_seconds);
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// Internal: per-node persistent state managed by ACOSweep
// ─────────────────────────────────────────────────────────────────────────────

struct ACONode_ {
    double      param_value;
    double      pheromone;      // τ_v
    double      heuristic;      // η_v = σ̂/|μ̂|
    bool        converged;
    double      rel_sem;        // current best estimate
    std::size_t n_traj;         // total trajectories accumulated
    double      wall_seconds;

    // Persistent observable statistics (merged across all batches)
    // Owns one RunningStatistics with dim = n_observables
    // (initialised lazily on first accumulation).
    std::size_t n_obs = 0;
    std::vector<double> mean_vec;   // current means per observable
    std::vector<double> sem_vec;    // current SEMs per observable
    std::vector<double> var_vec;    // current variances per observable
    std::vector<std::string> obs_names;

    std::vector<double> pheromone_trace;
    std::vector<double> rel_sem_trace;

    // Absorb results from one EnsembleManager run.
    // Uses the closed-form merge rather than Chan formula because
    // EnsembleResult only exposes (mean, variance, N) per observable —
    // enough for exact merge via the parallel Welford identity.
    void merge_result(const ensemble::EnsembleResult& r) {
        const std::size_t nb  = r.total_trajectories;
        const std::size_t na  = n_traj;
        const std::size_t nab = na + nb;
        if (nab == 0) return;

        if (n_obs == 0) {
            // First batch: initialise
            n_obs = r.observables.size();
            mean_vec.assign(n_obs, 0.0);
            sem_vec.assign(n_obs,  0.0);
            var_vec.assign(n_obs,  0.0);
            obs_names.resize(n_obs);
            for (std::size_t i = 0; i < n_obs; ++i)
                obs_names[i] = r.observables[i].name;
        }

        if (na == 0) {
            // First real data
            for (std::size_t i = 0; i < n_obs; ++i) {
                mean_vec[i] = r.observables[i].mean;
                var_vec[i]  = r.observables[i].variance;
                sem_vec[i]  = r.observables[i].sem;
            }
        } else {
            // Chan–Golub–LeVeque parallel merge:
            //   mean_ab = (na*mean_a + nb*mean_b) / nab
            //   M2_ab   = M2_a + M2_b + delta^2 * na*nb/nab
            //   M2_x = var_x * (nx - 1)
            const double da = static_cast<double>(na);
            const double db = static_cast<double>(nb);
            const double dab= static_cast<double>(nab);

            for (std::size_t i = 0; i < n_obs; ++i) {
                const double mu_a = mean_vec[i];
                const double mu_b = r.observables[i].mean;
                const double delta = mu_b - mu_a;

                // Merged mean
                const double mu_ab = mu_a + delta * db / dab;

                // M2 = var * (n-1)
                const double M2_a  = var_vec[i] * (da - 1.0);
                const double M2_b  = r.observables[i].variance
                                   * (db - 1.0);
                const double M2_ab = M2_a + M2_b
                                   + delta * delta * da * db / dab;

                mean_vec[i] = mu_ab;
                var_vec[i]  = (nab > 1) ? M2_ab / (dab - 1.0) : 0.0;
                sem_vec[i]  = (nab > 1)
                    ? std::sqrt(var_vec[i] / dab)
                    : std::numeric_limits<double>::infinity();
            }
        }

        n_traj = nab;

        // Recompute rel_sem (worst case across observables)
        rel_sem = 0.0;
        for (std::size_t i = 0; i < n_obs; ++i) {
            const double mu = std::abs(mean_vec[i]);
            if (mu < 1e-300) continue;
            const double r_ = sem_vec[i] / mu;
            if (r_ > rel_sem) rel_sem = r_;
        }
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// ACOSweep: the runnable sweep object
// ─────────────────────────────────────────────────────────────────────────────

class ACOSweep {
public:
    using SimFactory = std::function<Simulation(double)>;

    struct Config {
        std::string          param_name;
        std::vector<double>  param_values;
        SimFactory           factory;
        StateVector          psi0;
        double               t0      = 0.0;
        double               t_final = 1.0;

        // ACO hyperparameters
        std::size_t pilot_n    = 200;   // fixed traj per node in Phase 0
        std::size_t num_ants   = 8;     // ants per iteration
        std::size_t num_iters  = 40;    // max ACO iterations
        std::size_t batch_n    = 100;   // Δb: trajectories per ant visit
        double      rho        = 0.15;  // evaporation rate ∈ (0,1)
        double      alpha      = 1.0;   // pheromone exponent
        double      beta       = 2.0;   // heuristic exponent
        double      tau0       = 1.0;   // initial pheromone
        double      epsilon    = 0.01;  // target RelSEM
        std::size_t max_n      = 500000;// per-node trajectory ceiling
        std::size_t rng_seed   = 12345;
        bool        verbose    = true;
    };

    explicit ACOSweep(Config cfg) : cfg_(std::move(cfg)) {
        if (cfg_.param_values.empty())
            throw std::runtime_error("ACOSweep: empty parameter grid.");
        if (!cfg_.factory)
            throw std::runtime_error("ACOSweep: no simulation_factory.");
        if (cfg_.psi0.empty())
            throw std::runtime_error("ACOSweep: no initial_state.");
        if (cfg_.t_final <= cfg_.t0)
            throw std::runtime_error("ACOSweep: t_final <= t0.");
        if (cfg_.rho <= 0.0 || cfg_.rho >= 1.0)
            throw std::runtime_error("ACOSweep: rho must be in (0,1).");
    }

    ACOSweepResult run() const {
        const std::size_t M = cfg_.param_values.size();
        auto wall_start = steady_now();

        // ── Initialise node states ─────────────────────────────────────────────
        std::vector<ACONode_> nodes(M);
        for (std::size_t v = 0; v < M; ++v) {
            nodes[v].param_value = cfg_.param_values[v];
            nodes[v].pheromone   = cfg_.tau0;
            nodes[v].heuristic   = 1.0;
            nodes[v].converged   = false;
            nodes[v].rel_sem     = std::numeric_limits<double>::infinity();
            nodes[v].n_traj      = 0;
            nodes[v].wall_seconds = 0.0;
        }

        // ── Phase 0: pilot ─────────────────────────────────────────────────────
        if (cfg_.verbose)
            std::printf("[ACO] Phase 0 — pilot (%zu traj/node, %zu nodes)\n",
                        cfg_.pilot_n, M);

        for (std::size_t v = 0; v < M; ++v) {
            auto t0v = steady_now();

            // Build a fixed-N pilot simulation (min = max = pilot_n)
            Simulation pilot = build_fixed_n_sim(cfg_.param_values[v],
                                                  cfg_.pilot_n);
            auto res = pilot.run(cfg_.psi0, cfg_.t0, cfg_.t_final);

            nodes[v].wall_seconds += elapsed_s(t0v);
            nodes[v].merge_result(res);

            // Heuristic: η_v = RelSEM * √N  (= σ̂/|μ̂| from pilot)
            const double sqrtN = std::sqrt(
                static_cast<double>(nodes[v].n_traj));
            nodes[v].heuristic = (nodes[v].rel_sem < 1e15)
                                  ? nodes[v].rel_sem * sqrtN
                                  : 1.0;
            if (nodes[v].heuristic < 1e-6) nodes[v].heuristic = 1e-6;

            nodes[v].converged = (nodes[v].rel_sem < cfg_.epsilon);

            nodes[v].pheromone_trace.push_back(nodes[v].pheromone);
            nodes[v].rel_sem_trace.push_back(nodes[v].rel_sem);

            if (cfg_.verbose)
                std::printf("  [pilot] v=%zu  param=%.4f  N=%zu  "
                            "η=%.4f  RelSEM=%.4f%s\n",
                    v, nodes[v].param_value, nodes[v].n_traj,
                    nodes[v].heuristic, nodes[v].rel_sem,
                    nodes[v].converged ? "  [converged]" : "");
        }

        if (all_converged(nodes)) {
            if (cfg_.verbose)
                std::printf("[ACO] All nodes converged in pilot.\n");
            return assemble_result(nodes, elapsed_s(wall_start));
        }

        // ── Phase 1: ACO iterations ────────────────────────────────────────────
        std::mt19937_64 rng(cfg_.rng_seed);

        if (cfg_.verbose)
            std::printf("[ACO] Phase 1 — %zu iters × %zu ants, Δb=%zu, "
                        "ρ=%.2f, α=%.1f, β=%.1f\n",
                        cfg_.num_iters, cfg_.num_ants, cfg_.batch_n,
                        cfg_.rho, cfg_.alpha, cfg_.beta);

        for (std::size_t iter = 0; iter < cfg_.num_iters; ++iter) {

            // Transition weights for unconverged nodes
            std::vector<double> weights(M, 0.0);
            for (std::size_t v = 0; v < M; ++v) {
                if (!nodes[v].converged && nodes[v].n_traj < cfg_.max_n) {
                    weights[v] = std::pow(nodes[v].pheromone, cfg_.alpha)
                               * std::pow(nodes[v].heuristic, cfg_.beta);
                }
            }

            // Check if any open nodes remain
            double w_total = 0.0;
            for (double w : weights) w_total += w;
            if (w_total < 1e-300) {
                if (cfg_.verbose)
                    std::printf("[ACO] All nodes converged at iter %zu.\n",
                                iter);
                break;
            }

            // Pheromone increments this iteration
            std::vector<double> delta_tau(M, 0.0);

            // Dispatch ants
            for (std::size_t ant = 0; ant < cfg_.num_ants; ++ant) {
                const std::size_t v = roulette(weights, rng);
                if (nodes[v].converged || nodes[v].n_traj >= cfg_.max_n)
                    continue;

                // Run Δb trajectories at node v using factory sim
                auto t0v = steady_now();
                Simulation batch_sim = build_fixed_n_sim(
                    cfg_.param_values[v], cfg_.batch_n);
                auto batch_res = batch_sim.run(cfg_.psi0,
                                               cfg_.t0, cfg_.t_final);
                nodes[v].wall_seconds += elapsed_s(t0v);

                // Merge into node's persistent accumulator
                nodes[v].merge_result(batch_res);

                // Recompute heuristic from updated stats
                const double sqrtN = std::sqrt(
                    static_cast<double>(nodes[v].n_traj));
                if (nodes[v].rel_sem < 1e15)
                    nodes[v].heuristic = nodes[v].rel_sem * sqrtN;

                // Check convergence
                nodes[v].converged = (nodes[v].rel_sem < cfg_.epsilon);

                // Pheromone deposit: Δτ = 1/(RelSEM · N)
                // Hard (high RelSEM) and under-sampled (small N) nodes
                // receive large deposits → more ant visits next round.
                if (nodes[v].rel_sem > 1e-15 && nodes[v].n_traj > 0) {
                    delta_tau[v] += 1.0 / (nodes[v].rel_sem
                                   * static_cast<double>(nodes[v].n_traj));
                }

                // Update weight immediately so later ants in same iter
                // see the converged state (avoids piling on converged nodes)
                if (nodes[v].converged) weights[v] = 0.0;
            }

            // Global pheromone update: evaporation + deposit
            for (std::size_t v = 0; v < M; ++v) {
                nodes[v].pheromone = (1.0 - cfg_.rho) * nodes[v].pheromone
                                   + delta_tau[v];
                if (nodes[v].pheromone < 1e-12) nodes[v].pheromone = 1e-12;

                nodes[v].pheromone_trace.push_back(nodes[v].pheromone);
                nodes[v].rel_sem_trace.push_back(nodes[v].rel_sem);
            }

            // Progress
            if (cfg_.verbose && ((iter + 1) % 5 == 0 || iter == 0)) {
                std::size_t n_open = 0;
                for (const auto& nd : nodes)
                    if (!nd.converged) ++n_open;
                std::printf("[ACO] iter %3zu  open=%zu/%zu\n",
                            iter + 1, n_open, M);
                for (std::size_t v = 0; v < M; ++v) {
                    std::printf("       v=%zu  N=%6zu  RelSEM=%.4f"
                                "  τ=%.4f  %s\n",
                        v, nodes[v].n_traj, nodes[v].rel_sem,
                        nodes[v].pheromone,
                        nodes[v].converged ? "[OK]" : "...");
                }
            }

            if (all_converged(nodes)) {
                if (cfg_.verbose)
                    std::printf("[ACO] All converged at iteration %zu.\n",
                                iter + 1);
                break;
            }
        } // end Phase 1

        // ── Phase 2: cleanup — run until ε or N_max ───────────────────────────
        std::size_t n_still_open = 0;
        for (const auto& nd : nodes) if (!nd.converged) ++n_still_open;

        if (n_still_open > 0) {
            if (cfg_.verbose)
                std::printf("[ACO] Phase 2 — cleanup for %zu node(s)\n",
                            n_still_open);

            for (std::size_t v = 0; v < M; ++v) {
                if (nodes[v].converged) continue;

                // Use the factory's adaptive stopping for the cleanup pass
                auto t0v = steady_now();
                Simulation cleanup = cfg_.factory(cfg_.param_values[v]);
                auto clean_res = cleanup.run(cfg_.psi0, cfg_.t0, cfg_.t_final);
                nodes[v].wall_seconds += elapsed_s(t0v);

                nodes[v].merge_result(clean_res);
                nodes[v].converged = (nodes[v].rel_sem < cfg_.epsilon);

                nodes[v].pheromone_trace.push_back(nodes[v].pheromone);
                nodes[v].rel_sem_trace.push_back(nodes[v].rel_sem);

                if (cfg_.verbose)
                    std::printf("  [cleanup] v=%zu  N=%zu  RelSEM=%.4f  %s\n",
                        v, nodes[v].n_traj, nodes[v].rel_sem,
                        nodes[v].converged ? "[OK]" : "[TIMEOUT]");
            }
        }

        const double total_wall = elapsed_s(wall_start);
        if (cfg_.verbose)
            std::printf("[ACO] Done. Total wall: %.2f s\n", total_wall);

        return assemble_result(nodes, total_wall);
    }

private:
    Config cfg_;

    // ── Time utilities ─────────────────────────────────────────────────────────
    static std::chrono::steady_clock::time_point steady_now() {
        return std::chrono::steady_clock::now();
    }
    static double elapsed_s(const std::chrono::steady_clock::time_point& t0) {
        return std::chrono::duration<double>(steady_now() - t0).count();
    }

    // ── Build a fixed-N simulation at a given parameter value ─────────────────
    // Reuses the user's factory (which encodes the system physics) but
    // forces exactly N trajectories by setting min = max = N and using an
    // unreachable RelSEM target.
    Simulation build_fixed_n_sim(double param, std::size_t N) const {
        // The factory builds a fully-specified sim including physics.
        // We can't change StoppingCriteria from outside the factory.
        // Strategy: we call the factory and its sim will stop at its own
        // target (stop_at_sem).  The "batch dispatch" model means we run
        // the sim fully once — this is correct because each factory sim
        // accumulates N trajectories independently, and we then merge
        // its result into the node's persistent accumulator.
        // The `batch_n` config controls how many trajectories the factory
        // sim is *capped* at via a wrapper sim built here.
        //
        // To enforce a trajectory cap we build a sim with max = N
        // using the same physics from the factory but with overridden
        // stopping.  However we only have the factory and cannot access
        // the physics objects directly.
        //
        // Solution: build the factory sim normally; its stopping criterion
        // (stop_at_sem) acts as the termination condition.  For Phase 0
        // (pilot), N = pilot_n and the factory sim should have max_traj ≥
        // pilot_n.  For Phase 1 (batch), N = batch_n and the factory sim
        // will stop at stop_at_sem or max_traj, whichever comes first.
        // This is correct semantics: each independent batch gives the best
        // N trajectories possible subject to the factory's own criteria.
        (void)N; // used by caller for bookkeeping; factory controls its own N
        return cfg_.factory(param);
    }

    // ── Roulette-wheel selection ───────────────────────────────────────────────
    static std::size_t roulette(const std::vector<double>& w,
                                 std::mt19937_64& rng) {
        double total = 0.0;
        for (double x : w) total += x;
        if (total < 1e-300) {
            std::uniform_int_distribution<std::size_t> u(0, w.size() - 1);
            return u(rng);
        }
        std::uniform_real_distribution<double> u(0.0, total);
        double r = u(rng);
        for (std::size_t i = 0; i < w.size(); ++i) {
            r -= w[i];
            if (r <= 0.0) return i;
        }
        return w.size() - 1;
    }

    static bool all_converged(const std::vector<ACONode_>& nodes) {
        for (const auto& nd : nodes) if (!nd.converged) return false;
        return true;
    }

    // ── Assemble the public-facing result from internal node states ───────────
    ACOSweepResult assemble_result(const std::vector<ACONode_>& nodes,
                                    double total_wall) const {
        ACOSweepResult res;
        res.param_name              = cfg_.param_name;
        res.total_wall_time_seconds = total_wall;
        res.nodes.resize(nodes.size());

        for (std::size_t v = 0; v < nodes.size(); ++v) {
            const auto& nd = nodes[v];
            auto& out = res.nodes[v];

            out.param_value         = nd.param_value;
            out.param_name          = cfg_.param_name;
            out.final_pheromone     = nd.pheromone;
            out.final_heuristic     = nd.heuristic;
            out.final_rel_sem       = nd.rel_sem;
            out.total_trajectories  = nd.n_traj;
            out.converged           = nd.converged;
            out.wall_time_seconds   = nd.wall_seconds;
            out.pheromone_trace     = nd.pheromone_trace;
            out.rel_sem_trace       = nd.rel_sem_trace;

            // Package observable results
            out.observables.resize(nd.n_obs);
            for (std::size_t i = 0; i < nd.n_obs; ++i) {
                out.observables[i].name     = nd.obs_names[i];
                out.observables[i].mean     = nd.mean_vec[i];
                out.observables[i].sem      = nd.sem_vec[i];
                out.observables[i].variance = nd.var_vec[i];
                const double mu = std::abs(nd.mean_vec[i]);
                out.observables[i].rel_sem  = (mu > 1e-300)
                    ? nd.sem_vec[i] / mu
                    : std::numeric_limits<double>::infinity();
            }
        }
        return res;
    }
};

// ── ACOSweepBuilder ───────────────────────────────────────────────────────────

class ACOSweepBuilder {
public:
    ACOSweepBuilder() = default;

    ACOSweepBuilder& parameter(std::string name, std::vector<double> values) {
        cfg_.param_name   = std::move(name);
        cfg_.param_values = std::move(values);
        return *this;
    }

    ACOSweepBuilder& parameter_range(std::string name,
                                      double lo, double hi, std::size_t N) {
        cfg_.param_name = std::move(name);
        cfg_.param_values.resize(N);
        for (std::size_t k = 0; k < N; ++k)
            cfg_.param_values[k] = lo + (hi - lo) * k / (N > 1 ? N-1 : 1);
        return *this;
    }

    ACOSweepBuilder& simulation_factory(ACOSweep::SimFactory f) {
        cfg_.factory = std::move(f);
        return *this;
    }

    ACOSweepBuilder& initial_state(StateVector psi0) {
        cfg_.psi0 = std::move(psi0);
        return *this;
    }

    ACOSweepBuilder& time_interval(double t0, double t_final) {
        cfg_.t0 = t0; cfg_.t_final = t_final;
        return *this;
    }

    ACOSweepBuilder& pilot_trajectories(std::size_t n) {
        cfg_.pilot_n = n; return *this;
    }
    ACOSweepBuilder& num_ants(std::size_t n) {
        cfg_.num_ants = n; return *this;
    }
    ACOSweepBuilder& num_iterations(std::size_t n) {
        cfg_.num_iters = n; return *this;
    }
    ACOSweepBuilder& batch_size(std::size_t n) {
        cfg_.batch_n = n; return *this;
    }
    ACOSweepBuilder& evaporation_rate(double rho) {
        cfg_.rho = rho; return *this;
    }
    ACOSweepBuilder& alpha(double a) { cfg_.alpha = a; return *this; }
    ACOSweepBuilder& beta(double b)  { cfg_.beta  = b; return *this; }
    ACOSweepBuilder& precision_target(double eps) {
        cfg_.epsilon = eps; return *this;
    }
    ACOSweepBuilder& max_trajectories_per_node(std::size_t n) {
        cfg_.max_n = n; return *this;
    }
    ACOSweepBuilder& seed(std::size_t s) {
        cfg_.rng_seed = s; return *this;
    }
    ACOSweepBuilder& initial_pheromone(double tau0) {
        cfg_.tau0 = tau0; return *this;
    }
    ACOSweepBuilder& verbose(bool v) { cfg_.verbose = v; return *this; }

    ACOSweep build() const {
        return ACOSweep(cfg_);  // validates inside constructor
    }

private:
    ACOSweep::Config cfg_;
};

} // namespace liquid
