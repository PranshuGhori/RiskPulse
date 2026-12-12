// Python binding for rp_native (ADR-0019 §4).
//
// Inputs must be C-contiguous float32 arrays of shape (n, n_features). float64 is rejected
// rather than silently narrowed, because narrowing would change the model's inputs. The GIL
// is released while the engine runs.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <string>
#include <string_view>

#include "rp/engine.hpp"

namespace py = pybind11;

namespace {

using Rows = py::array_t<float, py::array::c_style>;

const float* checked_rows(const rp::Engine& e, const py::array& X, py::ssize_t& n) {
  if (X.dtype().kind() != 'f' || X.itemsize() != 4) {
    throw py::type_error("rp_native expects float32 rows; got dtype " +
                         std::string(py::str(X.dtype())));
  }
  if (X.ndim() != 2 || static_cast<std::size_t>(X.shape(1)) != e.n_features()) {
    throw py::value_error("rp_native expects shape (n, " + std::to_string(e.n_features()) + ")");
  }
  if ((X.flags() & py::array::c_style) == 0) {
    throw py::value_error("rp_native expects a C-contiguous array");
  }
  n = X.shape(0);
  return static_cast<const float*>(X.data());
}

template <class Fn>
py::array_t<double> run(const rp::Engine& e, const py::array& X, Fn fn) {
  py::ssize_t n = 0;
  const float* p = checked_rows(e, X, n);
  py::array_t<double> out(n);
  double* o = out.mutable_data();
  {
    py::gil_scoped_release release;
    fn(p, static_cast<std::size_t>(n), o);
  }
  return out;
}

}  // namespace

PYBIND11_MODULE(_engine, m) {
  m.doc() = "rp_native: native inference for RiskPulse bundles (ADR-0019)";
  m.attr("FORMAT_VERSION") = rp::kFormatVersion;
  py::register_exception<rp::FormatError>(m, "FormatError", PyExc_ValueError);

  py::class_<rp::Engine>(m, "Engine")
      .def_static(
          "from_bytes",
          [](const py::bytes& blob) {
            const std::string_view v = blob;
            return rp::Engine::load(reinterpret_cast<const std::uint8_t*>(v.data()), v.size());
          },
          py::arg("blob"), "Parse and validate a blob written by riskpulse.ml.native.export.")
      .def_property_readonly("n_features", &rp::Engine::n_features)
      .def_property_readonly("spec_version", &rp::Engine::spec_version)
      .def_property_readonly("base_names", &rp::Engine::base_names)
      .def_property_readonly("calibration", &rp::Engine::calibration)
      .def(
          "predict",
          [](const rp::Engine& e, const py::array& X) {
            return run(e, X, [&](const float* p, std::size_t n, double* o) { e.predict(p, n, o); });
          },
          py::arg("X"), "Calibrated fraud probability (Scorer.predict_proba).")
      .def(
          "score",
          [](const rp::Engine& e, const py::array& X) {
            return run(e, X, [&](const float* p, std::size_t n, double* o) { e.score(p, n, o); });
          },
          py::arg("X"), "Model score before calibration (Scorer.model.score).")
      .def(
          "base_scores",
          [](const rp::Engine& e, const py::array& X) {
            py::ssize_t n = 0;
            const float* p = checked_rows(e, X, n);
            const auto k = static_cast<py::ssize_t>(e.base_names().size());
            py::array_t<double> out({n, k});
            double* o = out.mutable_data();
            {
              py::gil_scoped_release release;
              e.base_scores(p, static_cast<std::size_t>(n), o);
            }
            return out;
          },
          py::arg("X"), "Per-base scores, shape (n, len(base_names)).");
}
