#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <vector>

#include "optlib/binomial.hpp"
#include "optlib/black_scholes.hpp"
#include "optlib/finite_difference.hpp"
#include "optlib/implied_vol.hpp"
#include "optlib/math.hpp"
#include "optlib/monte_carlo.hpp"
#include "optlib/rng.hpp"
#include "optlib/types.hpp"

namespace py = pybind11;
using namespace optlib;

PYBIND11_MODULE(_core, m) {
  m.doc() = "optlib C++ core";

  py::enum_<OptionType>(m, "OptionType").value("Call", OptionType::Call).value("Put", OptionType::Put);
  py::enum_<ExerciseStyle>(m, "ExerciseStyle")
      .value("European", ExerciseStyle::European)
      .value("American", ExerciseStyle::American);

  py::class_<OptionSpec>(m, "OptionSpec")
      .def(py::init<OptionType, ExerciseStyle, double, double>(), py::arg("type"), py::arg("style"),
           py::arg("K"), py::arg("T"))
      .def_readwrite("type", &OptionSpec::type)
      .def_readwrite("style", &OptionSpec::style)
      .def_readwrite("K", &OptionSpec::K)
      .def_readwrite("T", &OptionSpec::T);

  py::class_<MarketData>(m, "MarketData")
      .def(py::init<double, double, double, double>(), py::arg("S"), py::arg("r"), py::arg("q"),
           py::arg("sigma"))
      .def_readwrite("S", &MarketData::S)
      .def_readwrite("r", &MarketData::r)
      .def_readwrite("q", &MarketData::q)
      .def_readwrite("sigma", &MarketData::sigma);

  py::class_<Greeks>(m, "Greeks")
      .def(py::init<>())
      .def_readwrite("delta", &Greeks::delta)
      .def_readwrite("gamma", &Greeks::gamma)
      .def_readwrite("vega", &Greeks::vega)
      .def_readwrite("theta", &Greeks::theta)
      .def_readwrite("rho", &Greeks::rho);

  py::class_<PricingResult>(m, "PricingResult")
      .def(py::init<>())
      .def_readwrite("price", &PricingResult::price)
      .def_readwrite("std_error", &PricingResult::std_error)
      .def_readwrite("greeks", &PricingResult::greeks);

  m.def("bs_price", &bs_price, py::arg("spec"), py::arg("mkt"));
  py::class_<MCConfig>(m, "MCConfig")
      .def(py::init([](std::size_t n_paths, std::uint64_t seed, bool antithetic, bool control_variate) {
             MCConfig c;
             c.n_paths = n_paths;
             c.seed = seed;
             c.antithetic = antithetic;
             c.control_variate = control_variate;
             return c;
           }),
           py::arg("n_paths") = 100000, py::arg("seed") = 42, py::arg("antithetic") = true,
           py::arg("control_variate") = false)
      .def_readwrite("n_paths", &MCConfig::n_paths)
      .def_readwrite("seed", &MCConfig::seed)
      .def_readwrite("antithetic", &MCConfig::antithetic)
      .def_readwrite("control_variate", &MCConfig::control_variate);

  py::class_<MCGreeksSE>(m, "MCGreeksSE")
      .def_readonly("delta", &MCGreeksSE::delta)
      .def_readonly("gamma", &MCGreeksSE::gamma)
      .def_readonly("vega", &MCGreeksSE::vega);

  m.def("mc_price", &mc_price, py::arg("spec"), py::arg("mkt"), py::arg("cfg") = MCConfig{},
        "European Monte Carlo price with std_error and delta/gamma/vega (theta, rho NaN). The control "
        "variate applies to the price only; Greeks are plain (antithetic if enabled).");
  m.def("mc_greeks_se", &mc_greeks_se, py::arg("spec"), py::arg("mkt"), py::arg("cfg") = MCConfig{},
        "Standard errors of the MC delta, gamma, vega for the same sample as mc_price.");
  py::enum_<TreeSmoothing>(m, "TreeSmoothing")
      .value("None_", TreeSmoothing::None)  // "None" is a Python keyword
      .value("AverageNN1", TreeSmoothing::AverageNN1)
      .value("Richardson", TreeSmoothing::Richardson);
  py::class_<TreeConfig>(m, "TreeConfig")
      .def(py::init([](std::size_t n_steps, TreeSmoothing smoothing) {
             TreeConfig c;
             c.n_steps = n_steps;
             c.smoothing = smoothing;
             return c;
           }),
           py::arg("n_steps") = 500, py::arg("smoothing") = TreeSmoothing::None)
      .def_readwrite("n_steps", &TreeConfig::n_steps)
      .def_readwrite("smoothing", &TreeConfig::smoothing);
  m.def("binomial_price", &binomial_price, py::arg("spec"), py::arg("mkt"), py::arg("cfg") = TreeConfig{},
        "CRR binomial price (European or American) with delta, gamma, theta from the lattice "
        "(vega, rho NaN). cfg.smoothing: None_, AverageNN1 or Richardson.");
  m.def("exercise_boundary", &exercise_boundary, py::arg("spec"), py::arg("mkt"), py::arg("n_steps"),
        "Early-exercise boundary of an American option as a list of (t, S*) pairs.");
  py::class_<FDConfig>(m, "FDConfig")
      .def(py::init([](std::size_t n_space, std::size_t n_time, double width_sd, std::size_t rannacher_steps,
                       double psor_omega, double psor_tol, std::size_t psor_max_iter) {
             FDConfig c;
             c.n_space = n_space;
             c.n_time = n_time;
             c.width_sd = width_sd;
             c.rannacher_steps = rannacher_steps;
             c.psor_omega = psor_omega;
             c.psor_tol = psor_tol;
             c.psor_max_iter = psor_max_iter;
             return c;
           }),
           py::arg("n_space") = 400, py::arg("n_time") = 200, py::arg("width_sd") = 5.0,
           py::arg("rannacher_steps") = 2, py::arg("psor_omega") = 1.2, py::arg("psor_tol") = 1e-10,
           py::arg("psor_max_iter") = 10000)
      .def_readwrite("n_space", &FDConfig::n_space)
      .def_readwrite("n_time", &FDConfig::n_time)
      .def_readwrite("width_sd", &FDConfig::width_sd)
      .def_readwrite("rannacher_steps", &FDConfig::rannacher_steps)
      .def_readwrite("psor_omega", &FDConfig::psor_omega)
      .def_readwrite("psor_tol", &FDConfig::psor_tol)
      .def_readwrite("psor_max_iter", &FDConfig::psor_max_iter);
  m.def("fd_price", &fd_price, py::arg("spec"), py::arg("mkt"), py::arg("cfg") = FDConfig{},
        "Crank-Nicolson price in ln S (Rannacher start-up, PSOR for American) with delta, gamma, theta "
        "(vega, rho NaN). Raises RuntimeError if PSOR does not converge.");
  py::enum_<IVStatus>(m, "IVStatus")
      .value("Ok", IVStatus::Ok)
      .value("BelowIntrinsic", IVStatus::BelowIntrinsic)
      .value("AboveUpperBound", IVStatus::AboveUpperBound)
      .value("NoConvergence", IVStatus::NoConvergence);
  py::class_<IVResult>(m, "IVResult")
      .def_readonly("sigma", &IVResult::sigma)
      .def_readonly("status", &IVResult::status)
      .def_readonly("iterations", &IVResult::iterations);
  m.def("implied_vol", &implied_vol, py::arg("price"), py::arg("spec"), py::arg("S"), py::arg("r"), py::arg("q"),
        py::arg("tol") = 1e-10, py::arg("max_iter") = 100, py::arg("tree_steps") = 500,
        "Implied volatility. European: safeguarded Newton on Black-Scholes (bracket [1e-4, 5]). American: "
        "Brent on the AverageNN1 CRR tree with tree_steps steps. sigma is NaN unless status is IVStatus.Ok.");
  m.def("validate", &validate, py::arg("spec"), py::arg("mkt"));
  m.def("norm_pdf", py::vectorize(norm_pdf), py::arg("x"));
  m.def("norm_cdf", py::vectorize(norm_cdf), py::arg("x"));
  m.def("norm_inv", py::vectorize(norm_inv), py::arg("p"));

  py::class_<NormalRng>(m, "NormalRng")
      .def(py::init<std::uint64_t>(), py::arg("seed"))
      .def("next", &NormalRng::next)
      .def(
          "sample",
          [](NormalRng& rng, std::size_t n) {
            py::array_t<double> out(static_cast<py::ssize_t>(n));
            double* p = out.mutable_data();
            for (std::size_t i = 0; i < n; ++i) p[i] = rng.next();
            return out;
          },
          py::arg("n"));
}
