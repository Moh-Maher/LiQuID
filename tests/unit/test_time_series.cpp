// tests/unit/test_time_series.cpp
// TimeSeriesBuilder: time-resolved MCWF ensembles.
// Reference problem: two-level decay, <sigma_z>(t) = 2 exp(-gamma t) - 1.

#include "liquid/liquid.hpp"
#include "../test_framework.hpp"
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>

using namespace liquid;

static DenseOpenSystem make_decay_system(double gamma) {
    DenseOperator H(2);
    H(0,0) = Scalar{0.5, 0}; H(1,1) = Scalar{-0.5, 0};
    DenseOperator L(2);
    L(1,0) = Scalar{std::sqrt(gamma), 0};
    std::vector<DenseOperator> ops;
    ops.push_back(std::move(L));
    return DenseOpenSystem(std::move(H), LindbladSet<DenseTag>(std::move(ops)));
}
static DenseOperator sigma_z() {
    DenseOperator sz(2);
    sz(0,0) = Scalar{1,0}; sz(1,1) = Scalar{-1,0};
    return sz;
}
static StateVector excited() {
    StateVector psi(2); psi[0] = Scalar{1,0};
    return psi;
}

TEST("TimeSeries: fixed N reproduces the exact decay curve") {
    auto sys = make_decay_system(1.0);
    auto r = TimeSeriesBuilder(sys).times(0.0, 3.0, 31).trajectories(2000)
                 .seed(7).dt(1e-3).observe("sz", sigma_z()).run(excited());
    REQUIRE(r.trajectories == 2000);
    REQUIRE(r.failed == 0);
    REQUIRE(r.num_times() == 31);
    // The first sample is psi0 itself: exact, with zero spread.
    REQUIRE_CLOSE(r.mean(0, 0), 1.0, 1e-12);
    REQUIRE_CLOSE(r.sem(0, 0), 0.0, 1e-12);
    std::size_t outside = 0;
    for (std::size_t j = 1; j < r.num_times(); ++j) {
        const double exact = 2.0 * std::exp(-r.times[j]) - 1.0;
        if (std::abs(r.mean(0, j) - exact) > 4.0 * r.sem(0, j) + 1e-3) ++outside;
    }
    REQUIRE(outside == 0);
}
END_TEST

TEST("TimeSeries: same seed gives the same result for 1 and 2 threads") {
    auto sys = make_decay_system(1.0);
    auto run = [&](std::size_t th) {
        return TimeSeriesBuilder(sys).times(0.0, 2.0, 11).trajectories(400)
                   .seed(11).threads(th).dt(1e-3).observe("sz", sigma_z()).run(excited());
    };
    auto a = run(1), b = run(2);
    for (std::size_t j = 0; j < a.num_times(); ++j) {
        REQUIRE_CLOSE(a.mean(0, j), b.mean(0, j), 1e-9);
        REQUIRE_CLOSE(a.sem(0, j),  b.sem(0, j),  1e-9);
    }
}
END_TEST

TEST("TimeSeries: adaptive stopping meets its absolute SEM target") {
    auto sys = make_decay_system(1.0);
    const double eps = 0.03;
    auto r = TimeSeriesBuilder(sys).times(0.0, 2.0, 21).stop_at_sem(eps)
                 .min_trajectories(100).max_trajectories(20000)
                 .seed(5).dt(1e-3).observe("sz", sigma_z()).run(excited());
    REQUIRE(r.converged);
    double worst = 0.0;
    for (std::size_t j = 0; j < r.num_times(); ++j) worst = std::max(worst, r.sem(0, j));
    REQUIRE(worst <= eps);
    REQUIRE(r.trajectories >= 100);
}
END_TEST

TEST("TimeSeries: adaptive run equals a fixed run with the same N") {
    auto sys = make_decay_system(1.0);
    auto ad = TimeSeriesBuilder(sys).times(0.0, 1.5, 7).stop_at_sem(0.05)
                  .min_trajectories(50).max_trajectories(5000)
                  .seed(3).dt(1e-3).observe("sz", sigma_z()).run(excited());
    auto fx = TimeSeriesBuilder(sys).times(0.0, 1.5, 7).trajectories(ad.trajectories)
                  .seed(3).dt(1e-3).observe("sz", sigma_z()).run(excited());
    REQUIRE(ad.trajectories == fx.trajectories);
    for (std::size_t j = 0; j < ad.num_times(); ++j)
        REQUIRE_CLOSE(ad.mean(0, j), fx.mean(0, j), 1e-9);
}
END_TEST

TEST("TimeSeries: invalid grid throws") {
    auto sys = make_decay_system(1.0);
    bool threw = false;
    try { TimeSeriesBuilder(sys).times(0.0, 1.0, 1); }
    catch (const std::invalid_argument&) { threw = true; }
    REQUIRE(threw);
}
END_TEST

TEST("TimeSeries: save_tsv writes a header and one row per time") {
    auto sys = make_decay_system(1.0);
    auto r = TimeSeriesBuilder(sys).times(0.0, 1.0, 5).trajectories(50)
                 .seed(1).dt(1e-3).observe("sz", sigma_z()).run(excited());
    const std::string path = "test_time_series_out.tsv";
    r.save_tsv(path);
    std::ifstream in(path);
    std::string line; std::size_t rows = 0;
    std::getline(in, line);
    REQUIRE(line == "t\tsz\tsz_sem");
    while (std::getline(in, line)) ++rows;
    REQUIRE(rows == 5);
    std::remove(path.c_str());
}
END_TEST

int main() {
    std::printf("=== TimeSeriesBuilder Unit Tests ===\n");
    return RUN_ALL_TESTS();
}
