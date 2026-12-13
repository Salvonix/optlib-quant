#include <doctest/doctest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "optlib/math.hpp"
#include "optlib/rng.hpp"
#include "optlib/types.hpp"

using namespace optlib;

namespace {
double mean(const std::vector<double>& v) {
  double s = 0.0;
  for (double x : v) s += x;
  return s / static_cast<double>(v.size());
}
double var(const std::vector<double>& v) {
  const double m = mean(v);
  double s = 0.0;
  for (double x : v) s += (x - m) * (x - m);
  return s / static_cast<double>(v.size() - 1);
}
}  // namespace

TEST_CASE("norm_cdf reference values") {
  CHECK(norm_cdf(0.0) == doctest::Approx(0.5).epsilon(1e-15));
  CHECK(norm_cdf(1.96) == doctest::Approx(0.9750021048517795).epsilon(1e-14));
  CHECK(norm_cdf(-8.0) == doctest::Approx(6.220960574271785e-16).epsilon(1e-10));  // tail via erfc
}
TEST_CASE("norm_pdf reference values") {
  CHECK(norm_pdf(0.0) == doctest::Approx(0.3989422804014327).epsilon(1e-15));
}
TEST_CASE("norm_inv inverts norm_cdf") {
  for (double p : {1e-12, 1e-6, 0.01, 0.3, 0.5, 0.7, 0.99, 1 - 1e-6})
    CHECK(norm_cdf(norm_inv(p)) == doctest::Approx(p).epsilon(1e-12));
}
TEST_CASE("NormalRng reproducible and standard normal") {
  NormalRng a(42), b(42);
  for (int i = 0; i < 5; ++i) CHECK(a.next() == b.next());
  NormalRng g(7);
  std::vector<double> z(1'000'000);
  g.fill(z);
  // mean SE = 1e-3, var SE ~ sqrt(2/N) ~ 1.4e-3 -> 4*SE bounds
  CHECK(std::abs(mean(z)) < 4e-3);
  CHECK(std::abs(var(z) - 1.0) < 5.7e-3);
}
// Golden values. The standard fixes the 10000th output of a default-constructed mt19937_64, so the
// engine is the same on every conforming library; our uniform mapping uses only integer shifts and
// exact power-of-two scaling, so uniforms are bit-exact across platforms. The normal goes through
// norm_inv (std::exp / std::log / std::erfc), which may differ in the last bits between libms: 1e-14
// relative covers that.
TEST_CASE("RNG golden values") {
  std::mt19937_64 std_engine;
  std::uint64_t x = 0;
  for (int i = 0; i < 10000; ++i) x = std_engine();
  CHECK(x == 9981545732273789042ULL);

  std::mt19937_64 e42(42);
  const std::uint64_t raw = e42();
  CHECK(raw == 13930160852258120406ULL);
  const double u = (static_cast<double>(raw >> 12) + 0.5) * 0x1.0p-52;
  CHECK(u == 0x1.82a3befaddcbdp-1);  // bit-exact
  NormalRng g(42);
  const double z = g.next();
  CHECK(z == doctest::Approx(0.6908036617845846).epsilon(1e-14));
  CHECK(z == norm_inv(u));
}
TEST_CASE("NormalRng samples are all finite") {
  NormalRng g(123);
  bool ok = true;
  for (int i = 0; i < 1'000'000; ++i) ok = ok && std::isfinite(g.next());
  CHECK(ok);
}
TEST_CASE("norm_inv is odd about 1/2") {
  for (double p : {1e-10, 1e-6, 0.2})
    CHECK(norm_inv(p) == doctest::Approx(-norm_inv(1.0 - p)));
}
TEST_CASE("validate rejects non-positive inputs") {
  OptionSpec s{OptionType::Call, ExerciseStyle::European, 100, 1};
  CHECK_THROWS_AS(validate(s, {100, 0.05, 0, 0.0}), std::invalid_argument);
  CHECK_THROWS_AS(validate({OptionType::Call, ExerciseStyle::European, 100, 0.0}, {100, 0.05, 0, 0.2}),
                  std::invalid_argument);
  CHECK_NOTHROW(validate(s, {100, 0.05, 0, 0.2}));
}
TEST_CASE("validate rejects NaN and infinite inputs") {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  const OptionSpec s{OptionType::Call, ExerciseStyle::European, 100, 1};
  for (double bad : {nan, inf, -inf}) {
    CAPTURE(bad);
    CHECK_THROWS_AS(validate(s, {bad, 0.05, 0, 0.2}), std::invalid_argument);
    CHECK_THROWS_AS(validate(s, {100, bad, 0, 0.2}), std::invalid_argument);
    CHECK_THROWS_AS(validate(s, {100, 0.05, bad, 0.2}), std::invalid_argument);
    CHECK_THROWS_AS(validate(s, {100, 0.05, 0, bad}), std::invalid_argument);
    CHECK_THROWS_AS(validate({OptionType::Call, ExerciseStyle::European, bad, 1}, {100, 0.05, 0, 0.2}),
                    std::invalid_argument);
    CHECK_THROWS_AS(validate({OptionType::Call, ExerciseStyle::European, 100, bad}, {100, 0.05, 0, 0.2}),
                    std::invalid_argument);
  }
  CHECK_NOTHROW(validate(s, {100, -0.01, -0.02, 0.2}));  // negative finite rates are legitimate
}
