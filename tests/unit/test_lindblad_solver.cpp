// tests/unit/test_lindblad_solver.cpp
// Deterministic Lindblad reference solver and MCWF comparison.

#include "liquid/liquid.hpp"
#include "../test_framework.hpp"
#include <cmath>
#include <cstdio>

using namespace liquid;

static DenseOpenSystem make_system(double Omega, double gamma) {
    DenseOperator H(2);
    H(0,1) = Scalar{Omega, 0}; H(1,0) = Scalar{Omega, 0};
    DenseOperator L(2);
    L(1,0) = Scalar{std::sqrt(gamma), 0};
    std::vector<DenseOperator> ops;
    ops.push_back(std::move(L));
    return DenseOpenSystem(std::move(H), LindbladSet<DenseTag>(std::move(ops)));
}
static DenseOperator pe() { DenseOperator p(2); p(0,0) = Scalar{1,0}; return p; }
static StateVector excited() { StateVector psi(2); psi[0] = Scalar{1,0}; return psi; }

TEST("LindbladSolver: undriven decay matches exp(-gamma t)") {
    auto sys = make_system(0.0, 1.0);
    LindbladSolver solver(sys);
    auto ref = solver.times(0.0, 4.0, 41).observe("Pe", pe()).run(excited());
    for (std::size_t j = 0; j < ref.num_times(); ++j) {
        REQUIRE_CLOSE(ref.mean(0, j), std::exp(-ref.times[j]), 1e-6);
        REQUIRE_CLOSE(ref.sem(0, j), 0.0, 1e-15);
    }
}
END_TEST

TEST("LindbladSolver: driven damped qubit reaches the analytic steady state") {
    const double Om = 0.5, g = 1.0;
    auto sys = make_system(Om, g);
    LindbladSolver solver(sys);
    auto ref = solver.times(0.0, 40.0, 5).observe("Pe", pe()).run(excited());
    const double ss = 4.0 * Om * Om / (g * g + 8.0 * Om * Om);
    REQUIRE_CLOSE(ref.mean(0, ref.num_times() - 1), ss, 1e-4);
}
END_TEST

TEST("compare: MCWF ensemble agrees with the reference solver") {
    auto sys = make_system(1.0, 0.5);
    auto mc = TimeSeriesBuilder(sys).times(0.0, 6.0, 61).trajectories(4000)
                  .seed(21).dt(1e-3).observe("Pe", pe()).run(excited());
    auto ref = LindbladSolver(sys).times(mc.times).observe("Pe", pe()).run(excited());
    auto rep = compare(mc, ref);
    REQUIRE(rep.passed);
    REQUIRE(rep.rows.size() == 1);
}
END_TEST

TEST("compare: detects a wrong reference") {
    auto sys = make_system(1.0, 0.5);
    auto wrong = make_system(1.0, 1.5);     // different decay rate
    auto mc = TimeSeriesBuilder(sys).times(0.0, 6.0, 61).trajectories(4000)
                  .seed(21).dt(1e-3).observe("Pe", pe()).run(excited());
    auto ref = LindbladSolver(wrong).times(mc.times).observe("Pe", pe()).run(excited());
    REQUIRE(!compare(mc, ref).passed);
}
END_TEST

TEST("compare: mismatched time grids throw") {
    auto sys = make_system(1.0, 0.5);
    auto mc = TimeSeriesBuilder(sys).times(0.0, 2.0, 11).trajectories(50)
                  .seed(1).dt(1e-3).observe("Pe", pe()).run(excited());
    auto ref = LindbladSolver(sys).times(0.0, 2.0, 12).observe("Pe", pe()).run(excited());
    bool threw = false;
    try { compare(mc, ref); } catch (const std::invalid_argument&) { threw = true; }
    REQUIRE(threw);
}
END_TEST

int main() {
    std::printf("=== Lindblad Reference Solver Unit Tests ===\n");
    return RUN_ALL_TESTS();
}
