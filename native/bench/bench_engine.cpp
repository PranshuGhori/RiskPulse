// Standalone rp_native benchmark (ADR-0019 §6): no Python in the timed path.
//
//   rp_bench <model.rpne> <rows.f32> [single_calls] [warmup]
//
// rows.f32 holds row-major float32 feature rows (n_features from the blob). Single-row calls
// cycle through the rows so the branch predictor does not see one repeated input. Prints one
// JSON object to stdout. benchmarks/bench_inference.py drives it and records the result.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "rp/engine.hpp"

namespace {

std::vector<std::uint8_t> read_file(const char* path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error(std::string("cannot open ") + path);
  return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

double pct(std::vector<double> v, double q) {
  std::sort(v.begin(), v.end());
  const auto i = static_cast<std::size_t>(q * static_cast<double>(v.size() - 1) + 0.5);
  return v[std::min(i, v.size() - 1)];
}

using Clock = std::chrono::steady_clock;

double us_since(Clock::time_point t0) {
  return std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: rp_bench <model.rpne> <rows.f32> [single_calls] [warmup]\n");
    return 2;
  }
  try {
    const auto blob = read_file(argv[1]);
    const auto raw = read_file(argv[2]);
    const long calls = argc > 3 ? std::stol(argv[3]) : 20000;
    const long warmup = argc > 4 ? std::stol(argv[4]) : 2000;
    const auto engine = rp::Engine::load(blob.data(), blob.size());
    const std::size_t w = engine.n_features();
    if (raw.size() % (w * sizeof(float)) != 0) throw std::runtime_error("rows file size");
    const std::size_t n_rows = raw.size() / (w * sizeof(float));
    if (n_rows < 1024) throw std::runtime_error("need at least 1024 rows");
    std::vector<float> X(n_rows * w);
    std::memcpy(X.data(), raw.data(), raw.size());

    double sink = 0.0;
    double out1 = 0.0;
    for (long i = 0; i < warmup; ++i) {
      engine.predict(X.data() + (static_cast<std::size_t>(i) % n_rows) * w, 1, &out1);
      sink += out1;
    }
    std::vector<double> single;
    single.reserve(static_cast<std::size_t>(calls));
    for (long i = 0; i < calls; ++i) {
      const float* row = X.data() + (static_cast<std::size_t>(i) % n_rows) * w;
      const auto t0 = Clock::now();
      engine.predict(row, 1, &out1);
      single.push_back(us_since(t0));
      sink += out1;
    }

    std::printf("{\"n_features\": %zu, \"rows\": %zu, \"single\": {\"calls\": %ld, ", w, n_rows,
                calls);
    std::printf("\"p50_us\": %.3f, \"p90_us\": %.3f, \"p99_us\": %.3f, \"p999_us\": %.3f, ",
                pct(single, 0.50), pct(single, 0.90), pct(single, 0.99), pct(single, 0.999));
    std::printf("\"max_us\": %.3f}, \"batches\": {", *std::max_element(single.begin(), single.end()));

    const std::size_t sizes[] = {1, 8, 32, 256, 1024};
    std::vector<double> out(1024);
    bool first = true;
    for (const std::size_t b : sizes) {
      const std::size_t reps = std::max<std::size_t>(200, 200000 / b);
      std::vector<double> t;
      t.reserve(reps);
      std::size_t start = 0;
      for (std::size_t r = 0; r < reps + 20; ++r) {
        if (start + b > n_rows) start = 0;
        const auto t0 = Clock::now();
        engine.predict(X.data() + start * w, b, out.data());
        const double us = us_since(t0);
        if (r >= 20) t.push_back(us);
        sink += out[0];
        start += b;
      }
      double total = 0.0;
      for (double v : t) total += v;
      std::printf("%s\"%zu\": {\"calls\": %zu, \"p50_us\": %.3f, \"p99_us\": %.3f, "
                  "\"rows_per_s\": %.0f}",
                  first ? "" : ", ", b, t.size(), pct(t, 0.5), pct(t, 0.99),
                  static_cast<double>(b * t.size()) / (total * 1e-6));
      first = false;
    }
    std::printf("}, \"sink\": %.6f}\n", sink);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rp_bench: %s\n", e.what());
    return 1;
  }
  return 0;
}
