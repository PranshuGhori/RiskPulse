// C++ tests for rp_native: hand-computed outputs for each component, and robustness of the
// parser against truncated and mutated blobs (run under ASan/UBSan in CI). Parity with the
// Python reference on real bundles is tested from Python (tests/unit/ml/test_native.py).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "rp/engine.hpp"

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++failures;
  }
}

void near(double got, double want, double tol, const std::string& what) {
  check(std::fabs(got - want) <= tol,
        what + ": got " + std::to_string(got) + ", want " + std::to_string(want));
}

// Mirror of riskpulse.ml.native._Writer.
class Writer {
 public:
  template <class T>
  void put(T v) {
    const auto* p = reinterpret_cast<const std::uint8_t*>(&v);
    buf_.insert(buf_.end(), p, p + sizeof(T));
  }
  template <class T>
  void array(const std::vector<T>& v) {
    put<std::uint64_t>(v.size());
    const auto* p = reinterpret_cast<const std::uint8_t*>(v.data());
    buf_.insert(buf_.end(), p, p + v.size() * sizeof(T));
  }
  void str(const std::string& s) {
    put<std::uint64_t>(s.size());
    buf_.insert(buf_.end(), s.begin(), s.end());
  }
  std::vector<std::uint8_t> finish() const {
    auto out = buf_;
    append_checksum(out);
    return out;
  }
  static void append_checksum(std::vector<std::uint8_t>& b) {  // CRC-32, as zlib.crc32
    std::uint32_t c = 0xFFFFFFFFU;
    for (auto byte : b) {
      c ^= byte;
      for (int k = 0; k < 8; ++k) c = (c & 1U) ? 0xEDB88320U ^ (c >> 1) : c >> 1;
    }
    c ^= 0xFFFFFFFFU;
    const auto* p = reinterpret_cast<const std::uint8_t*>(&c);
    b.insert(b.end(), p, p + 4);
  }

 private:
  std::vector<std::uint8_t> buf_;
};

constexpr std::uint32_t kF = 4;  // feature width of the test blobs

void header(Writer& w, std::uint32_t n_bases) {
  for (char c : std::string("RPNE")) w.put<std::uint8_t>(static_cast<std::uint8_t>(c));
  w.put<std::uint32_t>(rp::kFormatVersion);
  w.put<std::uint32_t>(kF);
  w.str("test-spec");
  w.put<std::uint32_t>(n_bases);
}

void calibration_none(Writer& w) {
  w.put<std::uint32_t>(0);
  w.put<std::uint8_t>(1);
  w.put<double>(0.0);
  w.put<double>(0.0);
  w.array<double>({});
  w.array<double>({});
  w.put<double>(0.0);
  w.put<double>(0.0);
}

// Trees: inputs (spec 0 numeric, spec 1 MCC categorical at model input 1).
// Tree 0: x0 <= 0.5 ? -1.0 : 2.0. Tree 1: categorical split on the MCC code:
// code 1 (value 20) goes left (+1.0); known codes 0 and 2 go right (-0.5);
// unknown values are missing and go left (missing_go_to_left).
void trees_base(Writer& w) {
  w.put<std::uint32_t>(1);
  w.str("hgb");
  w.array<std::int32_t>({0, 1});
  w.put<std::int32_t>(1);
  w.array<double>({10.0, 20.0, 30.0});
  w.array<double>({0.0, 1.0, 2.0});
  w.put<double>(0.25);
  w.array<std::uint32_t>({0, 3, 6});
  w.array<double>({0.0, -1.0, 2.0, 0.0, 1.0, -0.5});         // value
  w.array<double>({0.5, 0.0, 0.0, 0.0, 0.0, 0.0});           // threshold
  w.array<std::uint32_t>({0, 0, 0, 1, 0, 0});                // feature
  w.array<std::uint32_t>({1, 0, 0, 1, 0, 0});                // left
  w.array<std::uint32_t>({2, 0, 0, 2, 0, 0});                // right
  w.array<std::uint32_t>({0, 0, 0, 0, 0, 0});                // bitset_idx
  w.array<std::uint8_t>({0, 1, 1, 4 | 2, 1, 1});            // flags
  w.array<std::uint32_t>({1U << 1, 0, 0, 0, 0, 0, 0, 0});    // raw left: code 1
  w.array<std::uint32_t>({0b111, 0, 0, 0, 0, 0, 0, 0});      // known: codes 0..2
  w.array<std::uint32_t>({0, 0});                            // f_idx_map
}

std::vector<std::uint8_t> trees_blob() {
  Writer w;
  header(w, 1);
  trees_base(w);
  w.put<std::uint8_t>(0);
  calibration_none(w);
  return w.finish();
}

double expit(double x) { return 1.0 / (1.0 + std::exp(-x)); }

void test_trees() {
  const auto blob = trees_blob();
  const auto e = rp::Engine::load(blob.data(), blob.size());
  check(e.n_features() == kF && e.spec_version() == "test-spec", "trees: header");
  const float nan = std::nanf("");
  const std::vector<float> X = {
      0.0F, 20.0F, 0.0F, 0.0F,  // left (-1), code 1 -> left (+1)
      1.0F, 10.0F, 0.0F, 0.0F,  // right (+2), code 0 -> right (-0.5)
      nan,  40.0F, 0.0F, 0.0F,  // NaN: missing_go_to_left = false -> right (+2); unknown -> left
      0.5F, nan,   0.0F, 0.0F,  // threshold is inclusive (-1); missing MCC -> left (+1)
  };
  std::vector<double> p(4);
  e.predict(X.data(), 4, p.data());
  near(p[0], expit(0.25 - 1.0 + 1.0), 0, "trees row 0");
  near(p[1], expit(0.25 + 2.0 - 0.5), 0, "trees row 1");
  near(p[2], expit(0.25 + 2.0 + 1.0), 0, "trees row 2");
  near(p[3], expit(0.25 - 1.0 + 1.0), 0, "trees row 3");
}

void test_linear_and_calibration() {
  Writer w;
  header(w, 1);
  w.put<std::uint32_t>(2);
  w.str("logreg");
  w.array<std::int32_t>({0, 2});
  w.array<double>({1.0, -2.0});
  w.array<double>({2.0, 4.0});
  w.array<double>({0.5, -1.5});
  w.put<std::int32_t>(1);
  w.array<double>({7.0, 9.0});
  w.array<double>({0.3, -0.2});
  w.put<double>(0.0);
  w.put<double>(-0.1);
  w.put<std::uint8_t>(0);
  // Platt on logit(score), as Calibrator does for probability scores.
  w.put<std::uint32_t>(1);
  w.put<std::uint8_t>(1);
  w.put<double>(1.5);
  w.put<double>(0.2);
  w.array<double>({});
  w.array<double>({});
  w.put<double>(0.0);
  w.put<double>(0.0);
  const auto blob = w.finish();
  const auto e = rp::Engine::load(blob.data(), blob.size());
  const std::vector<float> X = {3.0F, 9.0F, 0.0F, 0.0F};
  std::vector<double> s(1), p(1);
  e.score(X.data(), 1, s.data());
  const double z = -0.2 + 0.5 * ((3.0F - 1.0F) / 2.0F) + -1.5 * ((0.0F + 2.0F) / 4.0F) - 0.1;
  near(s[0], expit(z), 1e-15, "linear score");
  e.predict(X.data(), 1, p.data());
  const double q = s[0];
  near(p[0], expit(1.5 * std::log(q / (1 - q)) + 0.2), 1e-15, "platt");
  check(e.calibration() == "platt", "calibration name");
}

void dense(Writer& w, std::uint32_t in, std::uint32_t out, bool relu, const std::vector<float>& W,
           const std::vector<float>& b) {
  w.put<std::uint32_t>(in);
  w.put<std::uint32_t>(out);
  w.put<std::uint8_t>(relu ? 1 : 0);
  w.array<float>(W);
  w.array<float>(b);
}

void test_stack_isotonic() {
  Writer w;
  header(w, 2);
  // MLP: standardise col 0; MCC from col 1 (vocab {5}); embedding dim 1; Dense(2 -> 1).
  w.put<std::uint32_t>(3);
  w.str("mlp");
  w.array<std::int32_t>({0});
  w.array<float>({1.0F});
  w.array<float>({2.0F});
  w.put<float>(8.0F);
  w.put<std::int32_t>(1);
  w.array<std::int64_t>({5});
  w.put<std::uint32_t>(1);
  w.array<float>({0.0F, 0.5F});  // row 0 unseen, row 1 code 5
  w.put<std::uint32_t>(1);
  dense(w, 2, 1, false, {1.0F, 2.0F}, {0.1F});
  // Autoencoder: standardise col 3; Dense(1 -> 1) with weight 0.5 (error = (0.5z - z)^2).
  w.put<std::uint32_t>(4);
  w.str("autoencoder");
  w.array<std::int32_t>({3});
  w.array<float>({0.0F});
  w.array<float>({1.0F});
  w.put<float>(8.0F);
  w.put<std::uint32_t>(1);
  dense(w, 1, 1, false, {0.5F}, {0.0F});
  // Stacker.
  w.put<std::uint8_t>(1);
  w.array<double>({0.0, -1.0});
  w.array<double>({1.0, 2.0});
  w.array<double>({1.0, 0.5});
  w.put<double>(-0.3);
  // Isotonic.
  w.put<std::uint32_t>(2);
  w.put<std::uint8_t>(1);
  w.put<double>(0.0);
  w.put<double>(0.0);
  w.array<double>({0.1, 0.5, 0.9});
  w.array<double>({0.0, 0.2, 1.0});
  w.put<double>(0.1);
  w.put<double>(0.9);
  const auto blob = w.finish();
  const auto e = rp::Engine::load(blob.data(), blob.size());
  check(e.base_names() == std::vector<std::string>{"mlp", "autoencoder"}, "base names");
  const std::vector<float> X = {3.0F, 5.0F, 0.0F, 2.0F};
  std::vector<double> parts(2), s(1), p(1);
  e.base_scores(X.data(), 1, parts.data());
  const double logit = 1.0 * 1.0 + 2.0 * 0.5 + 0.1;  // z = (3 - 1) / 2 = 1; emb = 0.5
  near(parts[0], 0.5 * (1.0 + std::tanh(0.5 * logit)), 1e-7, "mlp");
  near(parts[1], 1.0, 1e-7, "autoencoder error");  // z = 2, reconstruction 1
  e.score(X.data(), 1, s.data());
  const double t0 = std::log(parts[0] / (1 - parts[0]));
  const double t1 = std::log(parts[1] + 1e-6);
  near(s[0], expit((t0 - 0.0) / 1.0 * 1.0 + (t1 + 1.0) / 2.0 * 0.5 - 0.3), 1e-12, "stacker");
  e.predict(X.data(), 1, p.data());
  const double v = std::min(std::max(s[0], 0.1), 0.9);
  const double want = v < 0.5 ? (v - 0.1) / 0.4 * 0.2 : 0.2 + (v - 0.5) / 0.4 * 0.8;
  near(p[0], std::min(std::max(want, 1e-6), 1 - 1e-6), 1e-12, "isotonic");
}

// Many trees with leaf values whose sum depends on the order of addition: block evaluation
// (rows in lanes, then trees in lanes for one row) must equal a plain in-order walk bit for
// bit, across lane (8) and block (32) boundaries, with NaN inputs on both missing routes.
struct ManyTrees {
  std::uint32_t n_trees;
  std::vector<double> value, threshold;
  std::vector<std::uint32_t> feature, left, right;
  std::vector<std::uint8_t> flags;
  std::vector<std::uint32_t> offsets{0};
  explicit ManyTrees(std::uint32_t n) : n_trees(n) {
    for (std::uint32_t k = 0; k < n; ++k) {
      // 0: x[a] <= t0 ? 1 : 2;  1: x[b] <= t1 ? 3 : 4;  2, 3, 4: leaves.
      const std::uint32_t a = k % 2, b = 1 - a;
      const std::uint8_t miss = (k % 3 == 0) ? 2 : 0;
      value.insert(value.end(), {0.0, 0.0, 0.1 * (k + 1), -1e-3 * k, 1.0 / (k + 3)});
      threshold.insert(threshold.end(), {0.05 * k, -0.5 + 0.1 * k, 0, 0, 0});
      feature.insert(feature.end(), {a, b, 0, 0, 0});
      left.insert(left.end(), {1, 3, 0, 0, 0});
      right.insert(right.end(), {2, 4, 0, 0, 0});
      flags.insert(flags.end(), {miss, static_cast<std::uint8_t>(2 - miss), 1, 1, 1});
      offsets.push_back(offsets.back() + 5);
    }
  }
  void write(Writer& w, const std::string& name) const {
    w.put<std::uint32_t>(1);
    w.str(name);
    w.array<std::int32_t>({0, 2});
    w.put<std::int32_t>(-1);
    w.array<double>({});
    w.array<double>({});
    w.put<double>(-0.7);
    w.array<std::uint32_t>(offsets);
    w.array<double>(value);
    w.array<double>(threshold);
    w.array<std::uint32_t>(feature);
    w.array<std::uint32_t>(left);
    w.array<std::uint32_t>(right);
    w.array<std::uint32_t>(std::vector<std::uint32_t>(value.size(), 0));
    w.array<std::uint8_t>(flags);
    w.array<std::uint32_t>({});
    w.array<std::uint32_t>({});
    w.array<std::uint32_t>({0, 0});
  }
  // The reference: sklearn's walk and in-order sum.
  [[nodiscard]] double raw(const float* row) const {
    const double x[2] = {row[0], row[2]};
    double sum = 0.0;
    sum += -0.7;
    for (std::uint32_t k = 0; k < n_trees; ++k) {
      std::uint32_t i = 0;
      const std::uint32_t o = offsets[k];
      while (!(flags[o + i] & 1)) {
        const double v = x[feature[o + i]];
        const bool go_left = std::isnan(v) ? (flags[o + i] & 2) != 0 : v <= threshold[o + i];
        i = go_left ? left[o + i] : right[o + i];
      }
      sum += value[o + i];
    }
    return sum;
  }
};

void test_blocks_match_rows() {
  const ManyTrees t1(29), t2(8);
  std::vector<float> X;
  const std::size_t n = 77;
  for (std::size_t r = 0; r < n; ++r) {
    const float a = (r % 11 == 0) ? std::nanf("") : 0.13F * static_cast<float>(r % 17) - 0.4F;
    const float c = (r % 7 == 3) ? std::nanf("") : 1.7F - 0.05F * static_cast<float>(r);
    X.insert(X.end(), {a, 0.0F, c, 0.0F});
  }
  {
    Writer w;
    header(w, 1);
    t1.write(w, "hgb");
    w.put<std::uint8_t>(0);
    calibration_none(w);
    const auto blob = w.finish();
    const auto e = rp::Engine::load(blob.data(), blob.size());
    std::vector<double> all(n), one(1);
    e.score(X.data(), n, all.data());
    for (std::size_t r = 0; r < n; ++r) {
      e.score(X.data() + r * kF, 1, one.data());
      near(all[r], expit(t1.raw(X.data() + r * kF)), 0, "block trees vs reference walk");
      near(one[0], all[r], 0, "single-row trees vs block");
    }
  }
  {  // two tree bases under a stacker: the per-base block layout
    Writer w;
    header(w, 2);
    t1.write(w, "a");
    t2.write(w, "b");
    w.put<std::uint8_t>(1);
    w.array<double>({0.1, -0.2});
    w.array<double>({1.5, 0.7});
    w.array<double>({0.9, -1.1});
    w.put<double>(0.05);
    calibration_none(w);
    const auto blob = w.finish();
    const auto e = rp::Engine::load(blob.data(), blob.size());
    std::vector<double> all(n), parts(2 * n), one(1), one_parts(2);
    e.score(X.data(), n, all.data());
    e.base_scores(X.data(), n, parts.data());
    for (std::size_t r = 0; r < n; ++r) {
      e.score(X.data() + r * kF, 1, one.data());
      e.base_scores(X.data() + r * kF, 1, one_parts.data());
      near(one[0], all[r], 0, "single-row stack vs block");
      near(parts[2 * r], expit(t1.raw(X.data() + r * kF)), 0, "block base a");
      near(parts[2 * r + 1], expit(t2.raw(X.data() + r * kF)), 0, "block base b");
      near(one_parts[1], parts[2 * r + 1], 0, "single-row base b vs block");
    }
  }
}

void expect_rejected(const std::vector<std::uint8_t>& blob, const std::string& what) {
  try {
    (void)rp::Engine::load(blob.data(), blob.size());
    check(false, what + " was accepted");
  } catch (const rp::FormatError&) {
  }
}

void test_rejects() {
  auto good = trees_blob();
  for (std::size_t n = 0; n < good.size(); ++n) {
    expect_rejected(std::vector<std::uint8_t>(good.begin(), good.begin() + n), "truncation");
  }
  auto flipped = good;
  flipped[20] ^= 0x40;
  expect_rejected(flipped, "bit flip without checksum update");
  // A child pointing backwards (a cycle) must be rejected even with a valid checksum.
  Writer w;
  header(w, 1);
  w.put<std::uint32_t>(1);
  w.str("hgb");
  w.array<std::int32_t>({0});
  w.put<std::int32_t>(-1);
  w.array<double>({});
  w.array<double>({});
  w.put<double>(0.0);
  w.array<std::uint32_t>({0, 3});
  w.array<double>({0.0, 0.0, 1.0});
  w.array<double>({0.5, 0.0, 0.0});
  w.array<std::uint32_t>({0, 0, 0});
  w.array<std::uint32_t>({1, 0, 0});
  w.array<std::uint32_t>({0, 0, 0});  // right = 0: points at the root
  w.array<std::uint32_t>({0, 0, 0});
  w.array<std::uint8_t>({0, 1, 1});
  w.array<std::uint32_t>({});
  w.array<std::uint32_t>({});
  w.array<std::uint32_t>({0});
  w.put<std::uint8_t>(0);
  calibration_none(w);
  expect_rejected(w.finish(), "cyclic tree");
}

// Mutate body bytes, fix the checksum, and load. Each load must either succeed (and then
// score without crashing) or throw FormatError. ASan/UBSan turn any memory or arithmetic
// error into a failure.
void fuzz(const std::vector<std::uint8_t>& good, int rounds) {
  std::mt19937_64 rng(20261211);
  const std::vector<float> X = {0.3F, 20.0F, 1.0F, -2.0F, std::nanf(""), 1e30F, 0.0F, 7.0F};
  std::vector<double> out(2);
  int accepted = 0;
  for (int r = 0; r < rounds; ++r) {
    std::vector<std::uint8_t> b(good.begin(), good.end() - 4);
    const int flips = 1 + static_cast<int>(rng() % 4);
    for (int k = 0; k < flips; ++k) {
      b[rng() % b.size()] = static_cast<std::uint8_t>(rng());
    }
    Writer::append_checksum(b);
    try {
      const auto e = rp::Engine::load(b.data(), b.size());
      if (e.n_features() == kF) e.predict(X.data(), 2, out.data());
      ++accepted;
    } catch (const rp::FormatError&) {
    }
  }
  std::printf("fuzz: %d rounds, %d mutated blobs accepted and scored\n", rounds, accepted);
}

}  // namespace

int main() {
  test_trees();
  test_linear_and_calibration();
  test_stack_isotonic();
  test_blocks_match_rows();
  test_rejects();
  fuzz(trees_blob(), 20000);
  if (failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", failures);
    return 1;
  }
  std::printf("rp_engine_tests: all passed\n");
  return 0;
}
