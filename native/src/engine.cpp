// rp_native engine. See include/rp/engine.hpp and docs/adr/0019-native-inference-engine.md.
//
// Every component mirrors the Python reference operation by operation; comments name the
// reference. Compiled with -ffp-contract=off so a*b+c is never fused (ADR-0019 §3).
#include "rp/engine.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <span>
#include <string_view>
#include <utility>
#include <variant>

static_assert(std::endian::native == std::endian::little, "the blob format is little-endian");
static_assert(std::numeric_limits<double>::is_iec559 && std::numeric_limits<float>::is_iec559);

namespace rp {
namespace {

constexpr std::size_t kMaxString = 4096;

// CRC-32 (IEEE 802.3, reflected 0xEDB88320), identical to zlib.crc32.
std::uint32_t crc32(const std::uint8_t* p, std::size_t n) {
  static const auto table = [] {
    std::array<std::uint32_t, 256> t{};
    for (std::uint32_t i = 0; i < 256; ++i) {
      std::uint32_t c = i;
      for (int k = 0; k < 8; ++k) c = (c & 1U) ? 0xEDB88320U ^ (c >> 1) : c >> 1;
      t[i] = c;
    }
    return t;
  }();
  std::uint32_t c = 0xFFFFFFFFU;
  for (std::size_t i = 0; i < n; ++i) c = table[(c ^ p[i]) & 0xFFU] ^ (c >> 8);
  return c ^ 0xFFFFFFFFU;
}

[[noreturn]] void fail(const std::string& what) { throw FormatError("rp_native blob: " + what); }

void require(bool ok, const char* what) {
  if (!ok) fail(what);
}

// ------------------------------------------------------------------------------- reader
class Reader {
 public:
  Reader(const std::uint8_t* p, std::size_t n) : p_(p), end_(p + n) {}

  template <class T>
  T scalar() {
    need(sizeof(T));
    T v;
    std::memcpy(&v, p_, sizeof(T));
    p_ += sizeof(T);
    return v;
  }

  template <class T>
  std::vector<T> array() {
    const auto n = scalar<std::uint64_t>();
    if (n > remaining() / sizeof(T)) fail("array length exceeds the blob");
    std::vector<T> v(static_cast<std::size_t>(n));
    if (n != 0) std::memcpy(v.data(), p_, static_cast<std::size_t>(n) * sizeof(T));
    p_ += static_cast<std::size_t>(n) * sizeof(T);
    return v;
  }

  std::string str() {
    const auto n = scalar<std::uint64_t>();
    if (n > kMaxString || n > remaining()) fail("string length exceeds the blob");
    std::string s(reinterpret_cast<const char*>(p_), static_cast<std::size_t>(n));
    p_ += static_cast<std::size_t>(n);
    return s;
  }

  [[nodiscard]] std::size_t remaining() const { return static_cast<std::size_t>(end_ - p_); }

 private:
  void need(std::size_t k) const {
    if (remaining() < k) fail("truncated");
  }
  const std::uint8_t* p_;
  const std::uint8_t* end_;
};

// ------------------------------------------------------------------------------- math
// np.clip semantics: NaN passes through.
inline double clip(double x, double lo, double hi) { return x < lo ? lo : (x > hi ? hi : x); }
inline float clipf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }

// scipy.special.expit for float64: 1 / (1 + exp(-x)).
inline double expit(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// riskpulse.ml.deep._sigmoid: 0.5 * (1 + tanh(0.5 z)).
inline double sigmoid_tanh(double z) { return 0.5 * (1.0 + std::tanh(0.5 * z)); }

// riskpulse.ml.ensemble.transform_score.
inline double logit_clipped(double s, double eps) {
  const double p = clip(s, eps, 1.0 - eps);
  return std::log(p / (1.0 - p));
}

// Exact-match lookup in a sorted array; returns the index or -1.
template <class T>
std::ptrdiff_t find_sorted(const std::vector<T>& sorted, T v) {
  const auto it = std::lower_bound(sorted.begin(), sorted.end(), v);
  return (it != sorted.end() && *it == v) ? (it - sorted.begin()) : -1;
}

bool strictly_increasing(const std::vector<double>& v) {
  for (std::size_t i = 0; i < v.size(); ++i) {
    if (!std::isfinite(v[i])) return false;
    if (i > 0 && !(v[i - 1] < v[i])) return false;
  }
  return true;
}

bool all_finite(std::span<const double> v) {
  return std::all_of(v.begin(), v.end(), [](double x) { return std::isfinite(x); });
}
bool all_finite_f(std::span<const float> v) {
  return std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); });
}

std::vector<std::int32_t> read_columns(Reader& r, std::uint32_t n_features) {
  auto cols = r.array<std::int32_t>();
  for (auto c : cols) {
    require(c >= 0 && static_cast<std::uint32_t>(c) < n_features, "column index out of range");
  }
  return cols;
}

// ------------------------------------------------------------------------------- scratch
// Rows are processed in blocks of up to kBlock: each base scores the whole block, then the
// stacker and calibrator run per row. Per-row arithmetic is the same as one row at a time.
constexpr std::size_t kBlock = 32;

struct Scratch {
  std::vector<double> xin;    // tree inputs for a block (kBlock x width) / linear inputs
  std::vector<double> raw;    // tree raw sums for a block
  std::vector<double> parts;  // base scores for a block (n_bases x kBlock)
  std::vector<float> a, b;    // dense activations
  std::vector<float> z;       // standardised inputs (autoencoder target)
};

// ------------------------------------------------------------------------------- trees
// sklearn HistGradientBoostingClassifier behind ColumnTransformer(OrdinalEncoder(mcc),
// passthrough). Walk: sklearn/ensemble/_hist_gradient_boosting/_predictor.pyx
// (_predict_one_from_raw_data). Sum: gradient_boosting.py (_raw_predict).
struct Trees {
  static constexpr std::uint8_t kLeaf = 1, kMissingLeft = 2, kCategorical = 4;

  // 24 bytes (sklearn's node record is 48): a leaf needs only its value and a split only its
  // threshold, so they share `v`; the flags sit in the low bits of `meta`.
  struct Node {
    double v;  // leaf value, or split threshold
    std::uint32_t left, right, feature;
    std::uint32_t meta;  // bitset_idx << 3 | flags
    [[nodiscard]] std::uint32_t flags() const { return meta & 7U; }
    [[nodiscard]] std::uint32_t bitset_idx() const { return meta >> 3; }
  };
  static_assert(sizeof(Node) == 24);
  // Independent walks advanced in lockstep, so their memory loads overlap.
  static constexpr std::size_t kLanes = 8;

  std::vector<std::int32_t> cols;   // model input i <- spec column cols[i]
  std::int32_t cat_input = -1;      // model input that is ordinal-encoded (MCC), or -1
  std::vector<double> cat_values;   // sorted category values
  std::vector<double> cat_codes;    // OrdinalEncoder code of each value
  double baseline = 0.0;
  std::vector<std::uint32_t> offsets;  // tree t = nodes[offsets[t], offsets[t+1])
  std::vector<Node> nodes;
  std::vector<std::uint32_t> raw_left_cat;  // (n_bitsets, 8)
  std::vector<std::uint32_t> known_cat;     // (n_categorical_features, 8)
  std::vector<std::uint32_t> f_idx_map;     // model input -> row of known_cat

  static Trees read(Reader& r, std::uint32_t n_features) {
    Trees t;
    t.cols = read_columns(r, n_features);
    const auto m = t.cols.size();
    require(m > 0, "trees: no inputs");
    t.cat_input = r.scalar<std::int32_t>();
    require(t.cat_input >= -1 && t.cat_input < static_cast<std::int64_t>(m),
            "trees: categorical input out of range");
    t.cat_values = r.array<double>();
    t.cat_codes = r.array<double>();
    require(t.cat_values.size() == t.cat_codes.size(), "trees: category table sizes differ");
    require(strictly_increasing(t.cat_values), "trees: category values not sorted and finite");
    for (double c : t.cat_codes) {
      require(c >= 0.0 && c <= 255.0 && c == std::floor(c), "trees: category code not in [0, 255]");
    }
    t.baseline = r.scalar<double>();
    require(std::isfinite(t.baseline), "trees: baseline not finite");
    t.offsets = r.array<std::uint32_t>();
    auto value = r.array<double>();
    auto threshold = r.array<double>();
    auto feature = r.array<std::uint32_t>();
    auto left = r.array<std::uint32_t>();
    auto right = r.array<std::uint32_t>();
    auto bitset_idx = r.array<std::uint32_t>();
    auto flags = r.array<std::uint8_t>();
    t.raw_left_cat = r.array<std::uint32_t>();
    t.known_cat = r.array<std::uint32_t>();
    t.f_idx_map = r.array<std::uint32_t>();

    const auto n = value.size();
    require(threshold.size() == n && feature.size() == n && left.size() == n &&
                right.size() == n && bitset_idx.size() == n && flags.size() == n,
            "trees: node arrays differ in length");
    require(t.offsets.size() >= 2 && t.offsets.front() == 0 && t.offsets.back() == n,
            "trees: bad tree offsets");
    require(t.raw_left_cat.size() % 8 == 0 && t.known_cat.size() % 8 == 0,
            "trees: bitsets are not 8 words wide");
    require(t.f_idx_map.size() == m, "trees: f_idx_map has the wrong length");
    const auto n_raw = t.raw_left_cat.size() / 8;
    const auto n_known = t.known_cat.size() / 8;

    require(n_raw < (1U << 29), "trees: too many bitsets");
    t.nodes.resize(n);
    for (std::size_t k = 0; k + 1 < t.offsets.size(); ++k) {
      const std::size_t b = t.offsets[k], e = t.offsets[k + 1];
      require(b < e, "trees: empty tree");
      const std::size_t size = e - b;
      for (std::size_t i = b; i < e; ++i) {
        const std::size_t li = i - b;
        const std::uint8_t f = flags[i];
        require((f & ~(kLeaf | kMissingLeft | kCategorical)) == 0, "trees: unknown flag");
        Node& nd = t.nodes[i];
        if (f & kLeaf) {
          require(std::isfinite(value[i]), "trees: leaf value not finite");
          nd = {value[i], 0, 0, 0, f};
          continue;
        }
        // Children after their parent: rules out cycles, so every walk terminates.
        require(left[i] > li && left[i] < size && right[i] > li && right[i] < size,
                "trees: child index out of range");
        require(feature[i] < m, "trees: split feature out of range");
        std::uint32_t bits = 0;
        if (f & kCategorical) {
          require(t.cat_input >= 0 && feature[i] == static_cast<std::uint32_t>(t.cat_input),
                  "trees: categorical split on a non-categorical input");
          require(bitset_idx[i] < n_raw, "trees: bitset index out of range");
          require(t.f_idx_map[feature[i]] < n_known, "trees: known-category row out of range");
          bits = bitset_idx[i];
        } else {
          require(!std::isnan(threshold[i]), "trees: NaN threshold");
        }
        nd = {threshold[i], left[i], right[i], feature[i], (bits << 3) | f};
      }
    }
    return t;
  }

  static bool in_bitset(const std::vector<std::uint32_t>& bits, std::uint32_t row,
                        std::uint8_t v) {
    return (bits[row * 8 + v / 32] >> (v % 32)) & 1U;
  }

  // One step of sklearn's walk from split node `nd`: the index of the child to visit.
  [[nodiscard]] std::uint32_t next(const Node& nd, const double* x) const {
    const double v = x[nd.feature];
    const std::uint32_t f = nd.flags();
    if (std::isnan(v)) return (f & kMissingLeft) ? nd.left : nd.right;
    if (f & kCategorical) {
      // v is a category code in [0, 255] (validated encoder table), so the cast is exact.
      const auto c = static_cast<std::uint8_t>(v);
      if (in_bitset(raw_left_cat, nd.bitset_idx(), c)) return nd.left;
      if (in_bitset(known_cat, f_idx_map[nd.feature], c)) return nd.right;
      return (f & kMissingLeft) ? nd.left : nd.right;  // unknown category: as missing
    }
    return (v <= nd.v) ? nd.left : nd.right;
  }

  // Walks `lanes` (tree root, input row) pairs in lockstep; leaf values into `leaf`.
  void walk(const Node* const* root, const double* const* x, std::size_t lanes,
            double* leaf) const {
    const Node* cur[kLanes];
    for (std::size_t j = 0; j < lanes; ++j) cur[j] = root[j];
    for (bool active = true; active;) {
      active = false;
      for (std::size_t j = 0; j < lanes; ++j) {
        if (cur[j]->flags() & kLeaf) continue;
        cur[j] = root[j] + next(*cur[j], x[j]);
        active = true;
      }
    }
    for (std::size_t j = 0; j < lanes; ++j) leaf[j] = cur[j]->v;
  }

  void encode(const float* row, double* x) const {
    for (std::size_t i = 0; i < cols.size(); ++i) x[i] = static_cast<double>(row[cols[i]]);
    if (cat_input >= 0) {  // OrdinalEncoder: unknown and missing -> NaN
      double& v = x[cat_input];
      if (!std::isnan(v)) {
        const auto pos = find_sorted(cat_values, v);
        v = pos >= 0 ? cat_codes[static_cast<std::size_t>(pos)]
                     : std::numeric_limits<double>::quiet_NaN();
      }
    }
  }

  // Rows X[r * stride], r < n <= kBlock. Each row's sum is 0 + baseline, then every
  // iteration's tree in order, as sklearn's _raw_predict: the lanes change only which walks
  // overlap in time, never the order of the additions.
  void score_block(const float* X, std::size_t n, std::size_t stride, Scratch& s,
                   double* out) const {
    const std::size_t m = cols.size(), n_trees = offsets.size() - 1;
    double* raw = s.raw.data();
    const Node* root[kLanes];
    const double* xs[kLanes];
    double leaf[kLanes];
    for (std::size_t r = 0; r < n; ++r) {
      encode(X + r * stride, s.xin.data() + r * m);
      raw[r] = 0.0;
      raw[r] += baseline;
    }
    if (n == 1) {  // one row: overlap the walks of consecutive trees
      for (std::size_t j = 0; j < kLanes; ++j) xs[j] = s.xin.data();
      for (std::size_t k = 0; k < n_trees; k += kLanes) {
        const std::size_t lanes = std::min(kLanes, n_trees - k);
        for (std::size_t j = 0; j < lanes; ++j) root[j] = nodes.data() + offsets[k + j];
        walk(root, xs, lanes, leaf);
        for (std::size_t j = 0; j < lanes; ++j) raw[0] += leaf[j];  // tree order
      }
    } else {  // a block: tree by tree, overlap the walks of different rows
      for (std::size_t k = 0; k < n_trees; ++k) {
        for (std::size_t j = 0; j < kLanes; ++j) root[j] = nodes.data() + offsets[k];
        for (std::size_t r0 = 0; r0 < n; r0 += kLanes) {
          const std::size_t lanes = std::min(kLanes, n - r0);
          for (std::size_t j = 0; j < lanes; ++j) xs[j] = s.xin.data() + (r0 + j) * m;
          walk(root, xs, lanes, leaf);
          for (std::size_t j = 0; j < lanes; ++j) raw[r0 + j] += leaf[j];
        }
      }
    }
    for (std::size_t r = 0; r < n; ++r) out[r] = expit(raw[r]);
  }

  double score(const float* row, Scratch& s) const {
    double out = 0.0;
    score_block(row, 1, 0, s, &out);
    return out;
  }

  [[nodiscard]] std::size_t width() const { return cols.size(); }
};

// ------------------------------------------------------------------------------- linear
// riskpulse.ml.models.logreg: ColumnTransformer(OneHotEncoder(mcc), StandardScaler(numeric))
// + LogisticRegression. The scaler works on float32 input in float32 arithmetic.
struct Linear {
  std::vector<std::int32_t> cols;
  std::vector<double> mean, scale, coef;
  std::int32_t cat_col = -1;
  std::vector<double> cat_values, cat_contrib;
  double unknown_contrib = 0.0;
  double intercept = 0.0;

  static Linear read(Reader& r, std::uint32_t n_features) {
    Linear l;
    l.cols = read_columns(r, n_features);
    l.mean = r.array<double>();
    l.scale = r.array<double>();
    l.coef = r.array<double>();
    require(l.mean.size() == l.cols.size() && l.scale.size() == l.cols.size() &&
                l.coef.size() == l.cols.size(),
            "linear: parameter lengths differ");
    require(all_finite(l.mean) && all_finite(l.scale) && all_finite(l.coef),
            "linear: parameters not finite");
    for (double s : l.scale) require(s != 0.0, "linear: zero scale");
    l.cat_col = r.scalar<std::int32_t>();
    require(l.cat_col >= -1 && l.cat_col < static_cast<std::int64_t>(n_features),
            "linear: categorical column out of range");
    l.cat_values = r.array<double>();
    l.cat_contrib = r.array<double>();
    require(l.cat_values.size() == l.cat_contrib.size(), "linear: category table sizes differ");
    require(strictly_increasing(l.cat_values) && all_finite(l.cat_contrib),
            "linear: category table not sorted and finite");
    l.unknown_contrib = r.scalar<double>();
    l.intercept = r.scalar<double>();
    require(std::isfinite(l.unknown_contrib) && std::isfinite(l.intercept),
            "linear: intercept not finite");
    return l;
  }

  double score(const float* row, Scratch& /*unused*/) const {
    double acc = 0.0;
    if (cat_col >= 0) {  // one-hot columns come first in the transformed matrix
      const double v = row[cat_col];
      const auto pos = std::isnan(v) ? -1 : find_sorted(cat_values, v);
      acc += pos >= 0 ? cat_contrib[static_cast<std::size_t>(pos)] : unknown_contrib;
    }
    for (std::size_t j = 0; j < cols.size(); ++j) {
      // StandardScaler on float32 input casts mean_ and scale_ to float32 and works in float32.
      const float t = (row[cols[j]] - static_cast<float>(mean[j])) / static_cast<float>(scale[j]);
      acc += coef[j] * static_cast<double>(t);
    }
    return expit(acc + intercept);
  }
};

// ------------------------------------------------------------------------------- dense
// riskpulse.ml.deep: Standardizer, Dense, forward.
struct Standardizer {
  std::vector<std::int32_t> cols;
  std::vector<float> mean, scale;
  float clip_at = 8.0F;

  static Standardizer read(Reader& r, std::uint32_t n_features) {
    Standardizer s;
    s.cols = read_columns(r, n_features);
    s.mean = r.array<float>();
    s.scale = r.array<float>();
    s.clip_at = r.scalar<float>();
    require(s.mean.size() == s.cols.size() && s.scale.size() == s.cols.size(),
            "standardizer: lengths differ");
    require(all_finite_f(s.mean) && all_finite_f(s.scale) && std::isfinite(s.clip_at) &&
                s.clip_at > 0.0F,
            "standardizer: parameters not finite");
    for (float v : s.scale) require(v != 0.0F, "standardizer: zero scale");
    return s;
  }

  void apply(const float* row, float* out) const {
    for (std::size_t i = 0; i < cols.size(); ++i) {
      const float t = (row[cols[i]] - mean[i]) / scale[i];  // float32, as NumPy does
      out[i] = clipf(t, -clip_at, clip_at);
    }
  }
};

struct Dense {
  std::uint32_t in = 0, out = 0;
  bool relu = false;
  std::vector<float> W;  // (in, out), row-major
  std::vector<float> b;

  // h @ W + b in float32, accumulated in input order; then ReLU.
  void apply(const float* h, float* z) const {
    std::fill(z, z + out, 0.0F);
    for (std::uint32_t k = 0; k < in; ++k) {
      const float a = h[k];
      const float* w = W.data() + static_cast<std::size_t>(k) * out;
      for (std::uint32_t j = 0; j < out; ++j) z[j] += a * w[j];
    }
    for (std::uint32_t j = 0; j < out; ++j) {
      const float v = z[j] + b[j];
      z[j] = relu ? (v > 0.0F ? v : (v == v ? 0.0F : v)) : v;  // np.maximum keeps NaN
    }
  }
};

std::vector<Dense> read_layers(Reader& r) {
  const auto n = r.scalar<std::uint32_t>();
  require(n >= 1 && n <= 64, "layers: count out of range");
  std::vector<Dense> layers(n);
  for (auto& d : layers) {
    d.in = r.scalar<std::uint32_t>();
    d.out = r.scalar<std::uint32_t>();
    d.relu = r.scalar<std::uint8_t>() != 0;
    d.W = r.array<float>();
    d.b = r.array<float>();
    require(d.in >= 1 && d.out >= 1 && d.in <= 65536 && d.out <= 65536, "layers: bad shape");
    require(d.W.size() == static_cast<std::size_t>(d.in) * d.out && d.b.size() == d.out,
            "layers: weight shape mismatch");
    require(all_finite_f(d.W) && all_finite_f(d.b), "layers: weights not finite");
  }
  for (std::size_t i = 1; i < layers.size(); ++i) {
    require(layers[i].in == layers[i - 1].out, "layers: dimensions do not chain");
  }
  return layers;
}

std::size_t max_width(const std::vector<Dense>& layers) {
  std::size_t w = 0;
  for (const auto& d : layers) w = std::max<std::size_t>({w, d.in, d.out});
  return w;
}

// Runs the layers; returns a pointer to the output inside the scratch buffers.
const float* forward(const std::vector<Dense>& layers, Scratch& s) {
  float* cur = s.a.data();
  float* nxt = s.b.data();
  for (const auto& d : layers) {
    d.apply(cur, nxt);
    std::swap(cur, nxt);
  }
  return cur;
}

struct Mlp {
  Standardizer st;
  std::int32_t mcc_col = -1;
  std::vector<std::int64_t> vocab;  // sorted; row 0 of the embedding is rare/unseen
  std::uint32_t emb_dim = 0;
  std::vector<float> emb;
  std::vector<Dense> layers;

  static Mlp read(Reader& r, std::uint32_t n_features) {
    Mlp m;
    m.st = Standardizer::read(r, n_features);
    m.mcc_col = r.scalar<std::int32_t>();
    require(m.mcc_col >= 0 && static_cast<std::uint32_t>(m.mcc_col) < n_features,
            "mlp: MCC column out of range");
    m.vocab = r.array<std::int64_t>();
    require(std::is_sorted(m.vocab.begin(), m.vocab.end()) &&
                std::adjacent_find(m.vocab.begin(), m.vocab.end()) == m.vocab.end(),
            "mlp: vocabulary not sorted and unique");
    m.emb_dim = r.scalar<std::uint32_t>();
    m.emb = r.array<float>();
    require(m.emb_dim >= 1 && m.emb.size() == (m.vocab.size() + 1) * m.emb_dim,
            "mlp: embedding shape mismatch");
    require(all_finite_f(m.emb), "mlp: embedding not finite");
    m.layers = read_layers(r);
    require(m.layers.front().in == m.st.cols.size() + m.emb_dim, "mlp: input width mismatch");
    require(m.layers.back().out == 1, "mlp: output is not one logit");
    return m;
  }

  // MccVocabulary.index: np.asarray(mcc, dtype=int64), then exact match (+1), else row 0.
  [[nodiscard]] std::size_t vocab_row(float v) const {
    if (!std::isfinite(v) || std::fabs(v) >= 9.2e18F) return 0;
    const auto pos = find_sorted(vocab, static_cast<std::int64_t>(v));  // truncates, as NumPy
    return pos >= 0 ? static_cast<std::size_t>(pos) + 1 : 0;
  }

  double score(const float* row, Scratch& s) const {
    float* h = s.a.data();
    st.apply(row, h);
    const float* e = emb.data() + vocab_row(row[mcc_col]) * emb_dim;
    std::copy(e, e + emb_dim, h + st.cols.size());
    const float logit = forward(layers, s)[0];
    return sigmoid_tanh(static_cast<double>(logit));
  }

  [[nodiscard]] std::size_t width() const {
    return std::max(max_width(layers), st.cols.size() + emb_dim);
  }
};

struct Autoencoder {
  Standardizer st;
  std::vector<Dense> layers;

  static Autoencoder read(Reader& r, std::uint32_t n_features) {
    Autoencoder a;
    a.st = Standardizer::read(r, n_features);
    a.layers = read_layers(r);
    require(a.layers.front().in == a.st.cols.size() && a.layers.back().out == a.st.cols.size(),
            "autoencoder: input and output widths must equal the standardised width");
    return a;
  }

  // AutoencoderModel.score: mean over columns of (r.astype(float64) - z) ** 2.
  double score(const float* row, Scratch& s) const {
    const std::size_t n = st.cols.size();
    st.apply(row, s.z.data());
    std::copy(s.z.begin(), s.z.begin() + static_cast<std::ptrdiff_t>(n), s.a.begin());
    const float* rec = forward(layers, s);
    double acc = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      const double d = static_cast<double>(rec[i]) - static_cast<double>(s.z[i]);
      acc += d * d;
    }
    return acc / static_cast<double>(n);
  }

  [[nodiscard]] std::size_t width() const { return max_width(layers); }
};

// ------------------------------------------------------------------------------- composite
enum class Kind : std::uint32_t { kTrees = 1, kLinear = 2, kMlp = 3, kAutoencoder = 4 };

struct Base {
  std::string name;
  std::variant<Trees, Linear, Mlp, Autoencoder> model;
  [[nodiscard]] bool probability() const { return !std::holds_alternative<Autoencoder>(model); }
  double score(const float* row, Scratch& s) const {
    return std::visit([&](const auto& m) { return m.score(row, s); }, model);
  }
  // Scores rows X[r * stride], r < n <= kBlock, into out[r].
  void score_block(const float* X, std::size_t n, std::size_t stride, Scratch& s,
                   double* out) const {
    if (const auto* t = std::get_if<Trees>(&model)) {
      t->score_block(X, n, stride, s, out);
      return;
    }
    for (std::size_t r = 0; r < n; ++r) out[r] = score(X + r * stride, s);
  }
};

// riskpulse.ml.ensemble.StackedEnsemble: StandardScaler + LogisticRegression over
// transform_score of each base.
struct Stacker {
  std::vector<double> mean, scale, coef;
  double intercept = 0.0;
};

// riskpulse.ml.calibration.Calibrator.
struct Calibration {
  enum Method : std::uint32_t { kNone = 0, kPlatt = 1, kIsotonic = 2 };
  Method method = kNone;
  bool transform_logit = true;
  double coef = 0.0, intercept = 0.0;  // Platt
  std::vector<double> x, y;            // isotonic X_thresholds_, y_thresholds_
  double xmin = 0.0, xmax = 0.0;

  // np.interp(v, x, y) for v already clipped to [x[0], x[-1]] (numpy arr_interp).
  [[nodiscard]] double interp(double v) const {
    const std::size_t n = x.size();
    if (std::isnan(v)) return v;
    if (v < x[0]) return y[0];
    if (v > x[n - 1]) return y[n - 1];
    const std::size_t j =
        static_cast<std::size_t>(std::upper_bound(x.begin(), x.end(), v) - x.begin()) - 1;
    if (j == n - 1 || x[j] == v) return y[j];
    const double slope = (y[j + 1] - y[j]) / (x[j + 1] - x[j]);
    double res = slope * (v - x[j]) + y[j];
    if (std::isnan(res)) {
      res = slope * (v - x[j + 1]) + y[j + 1];
      if (std::isnan(res) && y[j] == y[j + 1]) res = y[j];
    }
    return res;
  }

  [[nodiscard]] double apply(double s) const {
    constexpr double kEps = 1e-6;
    switch (method) {
      case kNone:
        return s;
      case kPlatt: {
        const double z = transform_logit ? logit_clipped(s, kEps) : s;
        return expit(coef * z + intercept);
      }
      case kIsotonic: {
        const double v = clip(s, xmin, xmax);
        const double r = x.size() == 1 ? y[0] : interp(v);
        return clip(r, kEps, 1.0 - kEps);
      }
    }
    return std::numeric_limits<double>::quiet_NaN();
  }
};

}  // namespace

// ------------------------------------------------------------------------------- engine
struct Engine::Impl {
  std::uint32_t n_features = 0;
  std::string spec_version;
  std::vector<Base> bases;
  bool has_stacker = false;
  Stacker stacker;
  Calibration cal;
  std::size_t xin_width = 0, dense_width = 0, z_width = 0;

  [[nodiscard]] Scratch scratch() const {
    Scratch s;
    s.xin.resize(std::max<std::size_t>(xin_width * kBlock, 1));
    s.raw.resize(kBlock);
    s.parts.resize(bases.size() * kBlock);
    s.a.resize(dense_width);
    s.b.resize(dense_width);
    s.z.resize(z_width);
    return s;
  }

  // Base scores of rows X[r * n_features], r < n <= kBlock, into s.parts[i * kBlock + r].
  void base_block(const float* X, std::size_t n, Scratch& s) const {
    for (std::size_t i = 0; i < bases.size(); ++i) {
      bases[i].score_block(X, n, n_features, s, s.parts.data() + i * kBlock);
    }
  }

  // Model score of row r of the last base_block: the stacker adds the bases in order.
  [[nodiscard]] double model_score(const Scratch& s, std::size_t r) const {
    if (!has_stacker) return s.parts[r];
    double acc = 0.0;
    for (std::size_t i = 0; i < bases.size(); ++i) {
      const double v = s.parts[i * kBlock + r];
      const double t =
          bases[i].probability() ? logit_clipped(v, 1e-7) : std::log(std::max(v, 0.0) + 1e-6);
      acc += coef_term(i, t);
    }
    return expit(acc + stacker.intercept);
  }

  template <typename Emit>
  void blocks(const float* X, std::size_t n, Emit emit) const {
    auto s = scratch();
    for (std::size_t r0 = 0; r0 < n; r0 += kBlock) {
      const std::size_t b = std::min(kBlock, n - r0);
      base_block(X + r0 * n_features, b, s);
      for (std::size_t r = 0; r < b; ++r) emit(s, r, r0 + r);
    }
  }

  [[nodiscard]] double coef_term(std::size_t i, double t) const {
    return ((t - stacker.mean[i]) / stacker.scale[i]) * stacker.coef[i];
  }
};

Engine::Engine(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Engine::Engine(Engine&&) noexcept = default;
Engine& Engine::operator=(Engine&&) noexcept = default;
Engine::~Engine() = default;

Engine Engine::load(const std::uint8_t* data, std::size_t size) {
  if (data == nullptr || size < 4 + 4 + 4) fail("too short");
  const std::size_t body = size - 4;
  std::uint32_t stored = 0;
  std::memcpy(&stored, data + body, 4);
  if (crc32(data, body) != stored) fail("checksum mismatch (corrupt or truncated)");

  Reader r(data, body);
  char magic[4];
  for (char& c : magic) c = static_cast<char>(r.scalar<std::uint8_t>());
  if (std::string_view(magic, 4) != "RPNE") fail("bad magic");
  const auto version = r.scalar<std::uint32_t>();
  if (version != kFormatVersion) {
    fail("unsupported format version " + std::to_string(version));
  }
  auto impl = std::make_unique<Impl>();
  impl->n_features = r.scalar<std::uint32_t>();
  require(impl->n_features >= 1 && impl->n_features <= 4096, "feature count out of range");
  impl->spec_version = r.str();

  const auto n_bases = r.scalar<std::uint32_t>();
  require(n_bases >= 1 && n_bases <= 16, "base count out of range");
  for (std::uint32_t i = 0; i < n_bases; ++i) {
    const auto kind = static_cast<Kind>(r.scalar<std::uint32_t>());
    Base b;
    b.name = r.str();
    switch (kind) {
      case Kind::kTrees: {
        auto t = Trees::read(r, impl->n_features);
        impl->xin_width = std::max(impl->xin_width, t.width());
        b.model = std::move(t);
        break;
      }
      case Kind::kLinear:
        b.model = Linear::read(r, impl->n_features);
        break;
      case Kind::kMlp: {
        auto m = Mlp::read(r, impl->n_features);
        impl->dense_width = std::max(impl->dense_width, m.width());
        b.model = std::move(m);
        break;
      }
      case Kind::kAutoencoder: {
        auto a = Autoencoder::read(r, impl->n_features);
        impl->dense_width = std::max(impl->dense_width, a.width());
        impl->z_width = std::max(impl->z_width, a.st.cols.size());
        b.model = std::move(a);
        break;
      }
      default:
        fail("unknown component kind");
    }
    impl->bases.push_back(std::move(b));
  }

  impl->has_stacker = r.scalar<std::uint8_t>() != 0;
  if (impl->has_stacker) {
    auto& s = impl->stacker;
    s.mean = r.array<double>();
    s.scale = r.array<double>();
    s.coef = r.array<double>();
    s.intercept = r.scalar<double>();
    require(s.mean.size() == n_bases && s.scale.size() == n_bases && s.coef.size() == n_bases,
            "stacker: one weight per base required");
    require(all_finite(s.mean) && all_finite(s.scale) && all_finite(s.coef) &&
                std::isfinite(s.intercept),
            "stacker: parameters not finite");
    for (double v : s.scale) require(v != 0.0, "stacker: zero scale");
  } else {
    require(n_bases == 1, "several bases need a stacker");
  }

  auto& c = impl->cal;
  const auto method = r.scalar<std::uint32_t>();
  require(method <= Calibration::kIsotonic, "unknown calibration method");
  c.method = static_cast<Calibration::Method>(method);
  c.transform_logit = r.scalar<std::uint8_t>() != 0;
  c.coef = r.scalar<double>();
  c.intercept = r.scalar<double>();
  c.x = r.array<double>();
  c.y = r.array<double>();
  c.xmin = r.scalar<double>();
  c.xmax = r.scalar<double>();
  if (c.method == Calibration::kPlatt) {
    require(std::isfinite(c.coef) && std::isfinite(c.intercept), "platt: not finite");
  }
  if (c.method == Calibration::kIsotonic) {
    require(!c.x.empty() && c.x.size() == c.y.size(), "isotonic: table sizes");
    require(strictly_increasing(c.x) && all_finite(c.y), "isotonic: table not sorted and finite");
    require(std::isfinite(c.xmin) && std::isfinite(c.xmax) && c.xmin <= c.xmax,
            "isotonic: bad range");
  }
  const bool probability_model = impl->has_stacker || impl->bases[0].probability();
  require(c.method != Calibration::kNone || probability_model,
          "an uncalibrated score must be a probability");

  if (r.remaining() != 0) fail("trailing bytes");
  impl->dense_width = std::max<std::size_t>(impl->dense_width, 1);
  return Engine(std::move(impl));
}

std::size_t Engine::n_features() const noexcept { return impl_->n_features; }
const std::string& Engine::spec_version() const noexcept { return impl_->spec_version; }

std::vector<std::string> Engine::base_names() const {
  std::vector<std::string> out;
  out.reserve(impl_->bases.size());
  for (const auto& b : impl_->bases) out.push_back(b.name);
  return out;
}

std::string Engine::calibration() const {
  switch (impl_->cal.method) {
    case Calibration::kNone:
      return "none";
    case Calibration::kPlatt:
      return "platt";
    case Calibration::kIsotonic:
      return "isotonic";
  }
  return "unknown";
}

void Engine::predict(const float* X, std::size_t n, double* out) const {
  const Impl& m = *impl_;
  m.blocks(X, n, [&](const Scratch& s, std::size_t r, std::size_t i) {
    out[i] = m.cal.apply(m.model_score(s, r));
  });
}

void Engine::score(const float* X, std::size_t n, double* out) const {
  const Impl& m = *impl_;
  m.blocks(X, n,
           [&](const Scratch& s, std::size_t r, std::size_t i) { out[i] = m.model_score(s, r); });
}

void Engine::base_scores(const float* X, std::size_t n, double* out) const {
  const Impl& m = *impl_;
  const std::size_t k = m.bases.size();
  m.blocks(X, n, [&](const Scratch& s, std::size_t r, std::size_t i) {
    for (std::size_t j = 0; j < k; ++j) out[i * k + j] = s.parts[j * kBlock + r];
  });
}

}  // namespace rp
