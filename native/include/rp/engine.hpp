// rp_native: inference engine for RiskPulse model bundles (ADR-0019).
//
// An Engine is built from a blob that the Python exporter (riskpulse.ml.native) writes from
// a registry bundle. It computes exactly what Scorer.predict_proba computes in Python,
// within the parity contract of ADR-0019 §3. The blob is treated as untrusted input: every
// length, index and dimension is validated before use, and a malformed blob throws
// FormatError instead of reading out of bounds.
//
// Thread safety: an Engine is immutable after load; predict/score may be called
// concurrently from several threads.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace rp {

inline constexpr std::uint32_t kFormatVersion = 1;

class FormatError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

class Engine {
 public:
  // Parses and validates a blob. Throws FormatError on any inconsistency.
  static Engine load(const std::uint8_t* data, std::size_t size);

  Engine(Engine&&) noexcept;
  Engine& operator=(Engine&&) noexcept;
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;
  ~Engine();

  // Width of a feature row (the feature spec's N_FEATURES).
  [[nodiscard]] std::size_t n_features() const noexcept;
  [[nodiscard]] const std::string& spec_version() const noexcept;
  [[nodiscard]] std::vector<std::string> base_names() const;
  [[nodiscard]] std::string calibration() const;

  // X is row-major float32 with shape (n, n_features). out has n entries.
  // Calibrated fraud probability: Scorer.predict_proba.
  void predict(const float* X, std::size_t n, double* out) const;
  // Model score before calibration: Scorer.model.score.
  void score(const float* X, std::size_t n, double* out) const;
  // Per-base scores, row-major (n, base_names().size()), for parity diagnostics.
  void base_scores(const float* X, std::size_t n, double* out) const;

 private:
  struct Impl;
  explicit Engine(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace rp
