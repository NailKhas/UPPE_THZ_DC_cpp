#include <array>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

#include "check.hpp"
#include "ftz.hpp"  // UPPE_HAS_MXCSR; read the hardware independently of the production guard
#include "hankel.hpp"
#include "nl_diagnostics.hpp"
#include "nonlinear.hpp"

using namespace uppe;
namespace {

constexpr int workers = 2, rows = 6;
const cplx sentinel(71., -83.);

void env(const char* key, const char* value) {
#ifdef _WIN32
  const int err = _putenv_s(key, value ? value : "");
#else
  const int err = value ? setenv(key, value, 1) : unsetenv(key);
#endif
  if (err) throw std::runtime_error(std::string("cannot set ") + key);
}

struct Output {
  std::vector<cplx> o, t;
  std::vector<double> ne;
  long long clamps = -1;
  explicit Output(const TimeFreq& tf, double ne_init = 0)
      : o(rows * tf.nqO, sentinel), t(rows * tf.nqT, sentinel), ne(rows, ne_init) {}
};

struct Problem {
  TimeFreq tf;
  Physics ph = make_physics();
  std::vector<cplx> thz = std::vector<cplx>(rows * tf.nqT);
  std::vector<double> et = std::vector<double>(rows * tf.ntO);
  NonlinearWorkspace ws{tf, workers};
  NonlinearInputs in;

  explicit Problem(int n = 4096) : tf(make_time_freq(n)) {
    ph.P_N2.assign(c::ion_table_size, 1e-4);
    ph.P_O2.assign(c::ion_table_size, 3e-4);
    in.tf = &tf; in.ph = &ph; in.et = et.data(); in.thz_r = thz.data();
    in.nr = rows; in.dz = 0.013;
  }
  void bind(Output& out) {
    in.k_opt = out.o.data(); in.k_thz = out.t.data(); in.ne_max = out.ne.data();
  }
  void thz_call(Output& out) {
    bind(out);
    out.clamps = nonlinear_response(in, ws);
  }
  // All FFT/medium inputs and intermediates are ordinary numbers. Only the final
  // multiplication by dz generates subnormal k at bin 1, in *both* output bands.
  void impulse() {
    for (int r = 0; r < rows; ++r) et[r * tf.ntO + tf.ntO / 2] = 0.25;
    ph.RKer = 1.;
    in.dz = std::numeric_limits<double>::min();
  }
};

void check_untouched(const Output& out) {
  for (auto v : out.o) CHECK(v == sentinel);
  for (auto v : out.t) CHECK(v == sentinel);
  for (auto v : out.ne) CHECK(v == -1.);
  CHECK(out.clamps == -1);
}

void expect_rejected(Problem& p, const char* reason) {
  Output out(p.tf, -1.);
  bool rejected = false;
  try {
    p.thz_call(out);
  } catch (const std::exception& e) {
    rejected = true;
    CHECK(std::string(e.what()).find(reason) != std::string::npos);
  }
  CHECK(rejected);
  check_untouched(out);
}

struct Capture {
  std::ostringstream text;
  std::streambuf* prev = std::cout.rdbuf(text.rdbuf());
  ~Capture() { std::cout.rdbuf(prev); }
};

// Section 2.5: test through the public row driver (including the real FFT workspace).
namespace skip_plasma {
enum Field { zero, weak, hot, clamped, outside, cancelled, almost_cancelled };
enum Channels { all, j_only, no_kerr, tiny_ohm };
struct Stage {
  const char* name;
  int rk;
  double dc;
  Channels channels;
  std::array<Field, rows> field;
};

const Stage stages[] = {
  {"zero", 1, 0., all, {}},
  {"DC alone", 1, -4., all, {}},
  {"Kerr with DC", 1, 0.25, all, {weak, weak, weak, weak, weak, weak}},
  {"mixed RK1", 1, 0.25, all, {hot, zero, clamped, weak, weak, zero}},
  {"flipped RK2", 2, 0.25, all, {weak, hot, zero, clamped, hot, hot}},
  {"THz outside optical window", 1, 0., all, {outside, zero, outside, zero, outside, zero}},
  {"J only", 1, -4., j_only, {hot, zero, almost_cancelled, zero, clamped, zero}},
  {"Ohm only", 1, -4., no_kerr, {cancelled, zero, cancelled, zero, cancelled, zero}},
  {"FTZ-sensitive Ohm", 1, 0., tiny_ohm, {hot, zero, hot, zero, hot, zero}},
};

void prepare(Problem& p, const Stage& s) {
  const auto nominal = make_physics();
  p.ph.RKer = s.channels == all ? nominal.RKer : 0.;
  p.ph.RDru = s.channels == tiny_ohm ? 0. : nominal.RDru;
  p.ph.ROhm = s.channels == j_only ? 0. : s.channels == tiny_ohm ? 0x1p-1023 : nominal.ROhm;
  // DAZ treats this subnormal ROhm as zero. With gradual underflow the large
  // single-sample ionization increment makes the FFT input NORMAL. This probes
  // the source decision without relying on backend FFT support for subnormals.
  const int hot_bin = static_cast<int>(std::floor(p.ph.I0 * 9. * 1e-11));
  p.ph.P_N2.at(hot_bin) = s.channels == tiny_ohm ? 8. : 1e-4;
  p.in.dz = s.channels == tiny_ohm ? 1e200 : 0.013;
  p.in.dc = s.dc;
  p.in.rk_stage = s.rk;
  std::fill(p.et.begin(), p.et.end(), 0.);
  std::fill(p.thz.begin(), p.thz.end(), cplx{});
  for (int r = 0; r < rows; ++r) {
    auto* thz = p.thz.data() + r * p.tf.nqT;
    const auto f = s.field[r];
    if (f == outside) {
      // Imaginary q=1 -> sine with nodes at the box centre and boundary, peaks at +/-N/4.
      // No optical input. Verify the entire short window is actually below threshold.
      thz[1] = cplx(0., 1.5 * p.tf.nt_all);
      auto& fft = *p.ws.fft[0];
      centered_backward(fft, thz, p.tf.nqT);
      const int start = (p.tf.nt_all - p.tf.ntO) / 2;
      for (int t = start; t < start + p.tf.ntO; ++t) CHECK(p.ph.I0 * sq(fft.time()[t]) < 1e11);
      CHECK(p.ph.I0 * sq(fft.time()[p.tf.nt_all / 4]) > 1e11);
    } else if (f == cancelled || f == almost_cancelled) {
      // Only q=0: E is constant on the FULL grid, including after the optical window.
      // E+DC is exactly zero, or one ulp above zero (no threshold on the current source).
      thz[0] = p.tf.nt_all * (f == cancelled ? 4. : std::nextafter(4., 5.));
    } else {
      p.et[r * p.tf.ntO + p.tf.ntO / 2] =
          f == weak ? 0.125 : f == hot ? 3. : f == clamped ? 400. : 0.;
    }
  }
}

void expect_fields(const std::string& log, const std::string& prefix,
                   std::initializer_list<std::pair<const char*, long long>> fields) {
  const auto start = log.find(prefix);
  if (start == std::string::npos) throw std::runtime_error("missing report: " + prefix);
  const auto line = log.substr(start, log.find('\n', start) - start) + " ";
  for (auto [key, count] : fields) {
    const std::string expected = " " + std::string(key) + "=" + std::to_string(count) + " ";
    if (line.find(expected) == std::string::npos)
      throw std::runtime_error("expected" + expected + "in: " + line);
  }
}

void check_log(const Problem& p, const Stage& s, const std::string& log, int threads, bool skip, bool ftz) {
  int ionized = 0, j = 0, ohm = 0;
  for (Field f : s.field) {
    const bool ion = f != zero && f != weak;
    ionized += ion;
    j += ion && f != cancelled;
    ohm += ion && s.channels != j_only && !(s.channels == tiny_ohm && ftz);
  }
  const int j_fft = skip ? j : rows, ohm_fft = skip ? ohm : rows;
  const int total = 2 * rows + j_fft + ohm_fft;
  expect_fields(log, "NL diagnostics:", {
    {"rk", s.rk}, {"R_nl", rows}, {"ionized_rows", ionized}, {"photocurrent_rows", j},
    {"threads", threads}, {"skip_zero_plasma", skip}, {"current_source_rows", j}, {"ohm_rows", ohm},
    {"fft_ifft_calls", rows}, {"fft_P_calls", rows}, {"fft_J_calls", j_fft},
    {"fft_Ohm_calls", ohm_fft}, {"fft_calls", total}, {"skipped_current_rows", rows - j_fft},
    {"skipped_fft_J", rows - j_fft}, {"skipped_fft_Ohm", rows - ohm_fft}
  });
  expect_fields(log, "NL FFT MXCSR:", {{"calls", total}, {"control_mismatch_before", 0}, {"control_mismatch_after", 0}});
  const int width = p.tf.nt_all + 2;  // 2 real components per stored R2C bin, including Nyquist
  expect_fields(log, "NL bits FFT_P:", {{"components", width * rows}, {"nan", 0}, {"inf", 0}});
  expect_fields(log, "NL bits FFT_J:", {{"components", width * j_fft}, {"nan", 0}, {"inf", 0}});
  expect_fields(log, "NL bits FFT_Ohm:", {{"components", width * ohm_fft}, {"nan", 0}, {"inf", 0}});
  for (const char* phase : {"current", "memcpy", "memcpy_J", "memcpy_Ohm", "fft_J", "fft_Ohm"})
    CHECK(log.find(std::string("NL profile ") + phase + ": thread_s=") != std::string::npos);
}

void check_band(const std::vector<cplx>& values, const std::vector<cplx>* baseline, int r,
                int bins, int masked, bool expect_zero) {
  for (int b = 0; b < bins; ++b) {
    const int i = r * bins + b;
    const cplx v = values[i];
    CHECK(v != sentinel && std::isfinite(v.real()) && std::isfinite(v.imag()));
    if (b < masked || expect_zero) CHECK(v == cplx{});
  }
  const auto first = values.begin() + r * bins;
  CHECK(std::any_of(first + masked, first + bins, [](cplx v) { return v != cplx{}; }) == !expect_zero);
  // Relative to this row and band; a tiny J-only row cannot hide behind a large Kerr response.
  if (baseline) CHECK(test::rel_err(values.data() + r * bins, baseline->data() + r * bins, bins)
                      <= 32. * std::numeric_limits<double>::epsilon());
}

using Results = std::vector<Output>;

Results sequence(Problem& p, int threads, bool ftz, bool skip, bool probe, const Results* baseline = nullptr) {
  omp_set_num_threads(threads);
  env("UPPE_NL_SKIP_ZERO_PLASMA", skip ? "1" : "0");
  env("UPPE_NL_PROFILE", probe ? "1" : "0");
  env("UPPE_NL_DENORMAL_DIAG", probe ? "1" : "0");
  for (auto& bins : p.ws.binsL) std::fill(bins.begin(), bins.end(), sentinel);
  Results results;
  for (const auto& s : stages) {
    prepare(p, s);
    Output out(p.tf);
    // Keep density history across the two complementary RK stages, including an old
    // maximum above any new density. Re-poison both output bands on EVERY call.
    if (s.rk == 2) out.ne = results.back().ne;
    else out.ne.back() = 2.;
    const auto prior = out.ne;
    // A Quiet implementation silently falling back to baseline would produce
    // identical public outputs. Check the skipped J gather on the all-weak stage.
    const bool weak_stage = std::all_of(s.field.begin(), s.field.end(), [](Field f) { return f == weak; });
    if (!probe && weak_stage) for (auto& bins : p.ws.binsL) bins[1] = sentinel;
    Capture capture;
    p.thz_call(out);
    const auto log = capture.text.str();
    const int old_failures = test::failures();
    if (probe) check_log(p, s, log, threads, skip, ftz);
    else for (const char* prefix : {"NL diagnostics:", "NL bits ", "NL profile ", "NL FFT MXCSR:"})
      CHECK(log.find(prefix) == std::string::npos);
    if (!probe && weak_stage) {
      const auto changed = std::any_of(p.ws.binsL.begin(), p.ws.binsL.end(),
                                       [](const auto& bins) { return bins[1] != sentinel; });
      CHECK(changed == !skip);
    }
    const auto* ref = baseline ? &(*baseline)[results.size()] : nullptr;
    CHECK(out.clamps == std::count(s.field.begin(), s.field.end(), clamped));
    if (ref) CHECK(out.clamps == ref->clamps);
    for (int r = 0; r < rows; ++r) {
      const Field f = s.field[r];
      CHECK(std::isfinite(out.ne[r]) && out.ne[r] >= prior[r]);
      if (f == zero || f == weak || prior[r] > 1.) CHECK(out.ne[r] == prior[r]);
      else CHECK(out.ne[r] > 0.);
      if (ref) CHECK_CLOSE(out.ne[r], ref->ne[r], 8. * std::numeric_limits<double>::epsilon() * ref->ne[r]);
      const int opt_mask = (p.tf.nqT + p.tf.ratio - 1) / p.tf.ratio;
      if (f == weak) CHECK(out.o[r * p.tf.nqO + opt_mask] != cplx{});
      const bool expect_zero = f == zero || (s.channels == tiny_ohm && ftz);
      check_band(out.o, ref ? &ref->o : nullptr, r, p.tf.nqO, opt_mask, expect_zero);
      check_band(out.t, ref ? &ref->t : nullptr, r, p.tf.nqT, 1, expect_zero);
    }
    if (test::failures() != old_failures)
      std::fprintf(stderr, "stage=%s threads=%d skip=%d probe=%d\n", s.name, threads, skip, probe);
    results.push_back(std::move(out));
  }
  return results;
}

void run(int threads, const char* ftz) {
  env("UPPE_NL_FTZ", ftz);
  Problem p(16384);  // two masked optical bins (including a non-DC bin) and an unmasked edge
  const bool flush = ftz[0] == '1';
  const auto serial = sequence(p, 1, flush, false, true);
  const auto baseline = threads == 1 ? serial : sequence(p, threads, flush, false, true, &serial);
  sequence(p, threads, flush, true, true, &baseline);
  sequence(p, threads, flush, false, false, &baseline);
  sequence(p, threads, flush, true, false, &baseline);
}

void environment() {
  env("UPPE_NL_FTZ", nullptr);
  Problem p;
  Output out(p.tf);
  env("UPPE_NL_PROFILE", "1");
  Capture log;
  p.thz_call(out);  // unset switch: only the THz inverse FFT and Kerr FFT on zero rows
  expect_fields(log.text.str(), "NL diagnostics:", {{"skip_zero_plasma", 1}, {"fft_calls", 2 * rows},
                                                     {"skipped_fft_J", rows}, {"skipped_fft_Ohm", rows}});
  env("UPPE_NL_SKIP_ZERO_PLASMA", "0");
  log.text.str("");
  p.thz_call(out);
  expect_fields(log.text.str(), "NL diagnostics:", {{"skip_zero_plasma", 0}, {"fft_calls", 4 * rows}});
  for (const char* bad : {"2", "01", " 1", "true"}) {
    env("UPPE_NL_SKIP_ZERO_PLASMA", bad);
    expect_rejected(p, "UPPE_NL_SKIP_ZERO_PLASMA");
  }
  // An unordered source is not zero. Row 0 has NaN in E and hence in F even
  // with Ne=0; row 1 has one ionizing sample and an infinite ohmic source.
  env("UPPE_NL_SKIP_ZERO_PLASMA", "1");
  env("UPPE_NL_DENORMAL_DIAG", "1");
  p.et[0] = std::numeric_limits<double>::quiet_NaN();
  p.et[p.tf.ntO] = 3.;
  p.ph.ROhm = std::numeric_limits<double>::infinity();
  log.text.str("");
  p.thz_call(out);
  expect_fields(log.text.str(), "NL diagnostics:", {
    {"current_source_rows", 2}, {"ohm_rows", 1}, {"fft_J_calls", 2}, {"fft_Ohm_calls", 1}
  });
  expect_fields(log.text.str(), "NL bits Ppl_source:", {{"nan", 1}});
  expect_fields(log.text.str(), "NL bits Ohm:", {{"inf", 1}});
}
}  // namespace skip_plasma

#if UPPE_HAS_MXCSR
using Csr = std::array<unsigned, workers>;
constexpr unsigned mode_bits = 0x8040u, sticky = 0x3fu, all_masks = 0x1f80u, underflow_mask = 0x800u;

Csr read_team() {
  Csr result{};
#pragma omp parallel
  { result[omp_get_thread_num()] = _mm_getcsr(); }
  return result;
}

void write_team(const Csr& state) {
#pragma omp parallel
  { _mm_setcsr(state[omp_get_thread_num()]); }
}

struct Team {
  const Csr original = read_team();
  ~Team() { write_team(original); }
  Csr seed(unsigned first, unsigned second, bool unmask_second = false) const {
    // Deliberately different pre-existing sticky bits. Keep underflow clear before
    // unmasking it; the rejected call uses all-zero inputs so even a regression
    // that starts a row cannot cause a hardware underflow exception.
    Csr s{};
    for (int i = 0; i < workers; ++i) {
      s[i] = ((original[i] | all_masks) & ~(mode_bits | sticky)) |
             (i ? second : first) | (i ? 0x01u : 0x24u);
    }
    if (unmask_second) s[1] &= ~underflow_mask;
    write_team(s);
    return s;
  }
};

std::uint64_t magnitude_bits(double x) {
  std::uint64_t bits;
  std::memcpy(&bits, &x, sizeof bits);
  return bits & 0x7fffffffffffffffULL;
}

void check_impulse(const std::vector<cplx>& k, int bins, bool flushed) {
  for (int r = 0; r < rows; ++r) {
    const cplx v = k[r * bins + 1];
    const auto mag = std::max(magnitude_bits(v.real()), magnitude_bits(v.imag()));
    // Test *bits*, not v != 0: the ambient DAZ bit may be set after return.
    CHECK(flushed ? mag == 0 : (mag != 0 && mag < (1ULL << 52)));
  }
}

void mode_case(const std::string& mode) {
  const bool inherited = mode == "inherited", on = mode == "on";
  env("UPPE_NL_FTZ", inherited ? nullptr : on ? "1" : "0");
  env("UPPE_HANKEL_FTZ", "unrelated-invalid");
  Problem p;
  p.impulse();
  Output out(p.tf);
  Team team;
  Capture capture;
  const auto before = inherited ? team.seed(mode_bits, 0) : on ? team.seed(0, 0) : team.seed(mode_bits, mode_bits);
  p.thz_call(out);
  const auto after = read_team();
  const auto log = capture.text.str();
  const unsigned compare = inherited ? ~sticky : ~0u;
  for (int i = 0; i < workers; ++i) CHECK((after[i] & compare) == (before[i] & compare));
  // The actual production team, including workers that received no dynamic rows.
  const std::string count = inherited ? "1/2" : on ? "2/2" : "0/2";
  CHECK(log.find("NL MXCSR active: ftz=" + count + " daz=" + count + " underflow_mask=2/2") != std::string::npos);
  CHECK(log.find("NL MXCSR restored: 2/2") != std::string::npos);
  if (!inherited) {
    check_impulse(out.o, p.tf.nqO, on);
    check_impulse(out.t, p.tf.nqT, on);
  } else {
    // A mixed pool can give any row to either worker. With homogeneous ambient
    // states the same impulse has a deterministic result in every row.
    for (unsigned bits : {0u, mode_bits}) {
      team.seed(bits, bits);
      p.thz_call(out);
      check_impulse(out.o, p.tf.nqO, bits != 0);
      check_impulse(out.t, p.tf.nqT, bits != 0);
    }
  }
}

void unmasked_case() {
  env("UPPE_NL_FTZ", "1");
  Problem p;
  Team team;
  // Check both the first call and the ordinary path after one successful call:
  // capability checks are not a once-per-workspace diagnostic.
  for (int i = 0; i < 2; ++i) {
    const auto before = team.seed(0, 0, true);
    CHECK(read_team() == before);  // only the non-primary worker is unmasked
    expect_rejected(p, "underflow");
    const auto after = read_team();
    team.seed(0, 0);
    for (int w = 0; w < workers; ++w) CHECK((after[w] & ~sticky) == (before[w] & ~sticky));
    Output ok(p.tf);
    p.thz_call(ok);
    CHECK(ok.clamps == 0);
  }
  // Bit 11 is a precondition for explicitly enabling FTZ, not for mode 0
  // or for leaving the worker's environment unchanged.
  for (const char* mode : std::array<const char*, 2>{nullptr, "0"}) {
    env("UPPE_NL_FTZ", mode);
    Output ok(p.tf);
    const auto before = team.seed(0, 0, true);
    p.thz_call(ok);
    const auto after = read_team();
    team.seed(0, 0);
    CHECK(ok.clamps == 0);
    CHECK((after[1] & ~sticky) == (before[1] & ~sticky));
  }
}

void optical_case() {
  Problem p;
  p.impulse();
  NonlinearOptWorkspace opt(p.tf, workers);
  Team team;
  env("UPPE_NL_SKIP_ZERO_PLASMA", "invalid");  // optical stage never consumes this switch
  for (const char* nl : {"0", "1", "invalid"}) {
    env("UPPE_NL_FTZ", nl);
    for (unsigned bits : {0u, mode_bits}) {
      Output out(p.tf);
      p.bind(out);
      const auto before = team.seed(bits, bits);
      CHECK(nonlinear_response_opt(p.in, opt) == 0);
      const auto after = read_team();
      for (int w = 0; w < workers; ++w) CHECK((after[w] & ~sticky) == (before[w] & ~sticky));
      check_impulse(out.o, p.tf.nqO, bits != 0);
      for (auto v : out.t) CHECK(v == sentinel);
    }
  }
}

void hankel_case() {
  // The addition a + beta*b happens in Hankel's own C++ region. Arrange for
  // DAZ to change a *normal* result, so BLAS subnormal handling is irrelevant.
  HankelMatrix h;
  h.n = 1; h.Y.resize(1); h.Y[0] = 1.;
  const cplx a = 0., b(0x1p-1023, 0.);
  const HankelInput in{&a, &b, 4., 1};
  Team team;
  for (const char* hankel : {"0", "1"}) {
    env("UPPE_HANKEL_FTZ", hankel);
    const bool on = hankel[0] == '1';
    team.seed(on ? 0 : mode_bits, on ? 0 : mode_bits);
    for (const char* nl : {"0", "1", "invalid"}) {
      env("UPPE_NL_FTZ", nl);
      cplx result = sentinel;
      hankel_spectral(h, in, &result, 1, 1, nullptr, nullptr);
      CHECK(result.real() == (on ? 0. : 2. * std::numeric_limits<double>::min()));
      CHECK(result.imag() == 0.);
    }
  }
}

void compare_band(const std::vector<cplx>& ieee, const std::vector<cplx>& ftz, int bins, bool zero) {
  for (int r = 0; r < rows; ++r) {
    double peak = 0., delta = 0.;
    for (int j = r * bins; j < (r + 1) * bins; ++j) {
      const auto a = ieee[j], b = ftz[j];
      CHECK(std::isfinite(a.real()) && std::isfinite(a.imag()) && a != sentinel);
      CHECK(std::isfinite(b.real()) && std::isfinite(b.imag()) && b != sentinel);
      peak = std::max(peak, std::abs(a));
      delta = std::max(delta, std::abs(a - b));
    }
    if (zero) { CHECK(peak == 0. && delta == 0.); }
    else { CHECK(peak > 0.); CHECK(delta <= 1e-10 * peak); }
  }
}

void physics_case() {
  Problem p;
  Team team;
  team.seed(0, 0);  // compare tiny IEEE outputs with gradual underflow on the test thread
  enum Input { zero, zero_thz, weak, dc, plasma, clamped };
  for (auto cs : {zero, zero_thz, weak, dc, plasma, clamped}) {
    std::fill(p.et.begin(), p.et.end(), 0.);
    std::fill(p.thz.begin(), p.thz.end(), cplx{});
    p.in.dc = cs >= dc ? -10. * p.ph.DC_norm : 0.;
    for (int r = 0; r < rows; ++r) {
      const double scale = 1. - 0.05 * r;
      if (cs >= weak) {
        p.thz[r * p.tf.nqT + 1] = scale * cplx(0.31, -0.07) * (cs == weak ? 1e-80 : 1.);
        p.thz[r * p.tf.nqT + p.tf.nqT - 1] = cplx(1e-310, -1e-310);
      }
      const double amp = cs == zero ? 0. : cs == weak ? 1e-80 : cs == plasma ? 3. : cs == clamped ? 400. : 0.2;
      p.et[r * p.tf.ntO + p.tf.ntO / 2] = scale * amp;
    }
    Output off(p.tf), on(p.tf);
    env("UPPE_NL_FTZ", "0"); p.thz_call(off);
    env("UPPE_NL_FTZ", "1"); p.thz_call(on);
    CHECK(off.clamps == on.clamps);
    CHECK(cs == clamped ? off.clamps > 0 : off.clamps == 0);
    for (int r = 0; r < rows; ++r) {
      CHECK(std::isfinite(off.ne[r]) && std::isfinite(on.ne[r]));
      CHECK(cs >= plasma ? off.ne[r] > 0. : off.ne[r] == 0.);
      CHECK_CLOSE(on.ne[r], off.ne[r], 1e-12 * off.ne[r]);
    }
    compare_band(off.o, on.o, p.tf.nqO, cs == zero);
    compare_band(off.t, on.t, p.tf.nqT, cs == zero);
  }
}

void diagnostics_case() {
  env("UPPE_NL_SKIP_ZERO_PLASMA", "0");  // exercise scans of all four baseline transforms
  env("UPPE_NL_FTZ", "1");
  env("UPPE_NL_PROFILE", "1");
  env("UPPE_NL_DENORMAL_DIAG", "1");
  Problem p;
  Output out(p.tf);
  const double tiny = std::numeric_limits<double>::denorm_min();
  p.thz[1] = {tiny, -tiny};
  p.et.front() = tiny;
  p.in.rk_stage = 2;
  Capture log;
  p.thz_call(out);
  const auto text = log.text.str();
  auto has = [&](const std::string& part) { return text.find(part) != std::string::npos; };
  CHECK(has("rk=2 R_nl=6 ionized_rows=0 photocurrent_rows=0 fft_calls=24 threads=2 wall_s="));
  CHECK(has("calls=24 control_mismatch_before=0 control_mismatch_after=0"));
  CHECK(has("thz_r: components=" + std::to_string(2 * rows * p.tf.nqT) + " subnormal=2 "));
  CHECK(has("et: components=" + std::to_string(rows * p.tf.ntO) + " subnormal=1 "));
  for (const std::string name : {"E1_ifft", "E1_merged", "P", "Ppl_source", "dJ_dt", "Ohm"})
    CHECK(has("NL bits " + name + ": components=" + std::to_string(rows * p.tf.nt_all) + " "));
  for (const std::string name : {"FFT_P", "FFT_J", "FFT_Ohm"})
    CHECK(has("NL bits " + name + ": components=" + std::to_string(rows * (p.tf.nt_all + 2)) + " "));
  for (const std::string name : {"ifft","merge","medium","current","fft_P","fft_J","fft_Ohm","memcpy","gather_source"})
    CHECK(has("NL profile " + name + ": thread_s="));
  CHECK(has("NL profile total: mean_measured_s=") && has("wall_minus_mean_s="));

  // Two ionizing rows among quiet ones, with profiling enabled but no buffer scans.
  env("UPPE_NL_DENORMAL_DIAG", nullptr);
  for (int r : {1, 4}) p.et[r * p.tf.ntO + p.tf.ntO / 2] = 3.;
  log.text.str("");
  p.thz_call(out);
  const auto profile = log.text.str();
  CHECK(profile.find("rk=2 R_nl=6 ionized_rows=2 photocurrent_rows=2 fft_calls=24") != std::string::npos);
  CHECK(profile.find("NL profile memcpy: thread_s=") != std::string::npos);
  CHECK(profile.find("NL bits ") == std::string::npos);
  for (int r = 0; r < rows; ++r) CHECK((out.ne[r] > 0) == (r == 1 || r == 4));

  nl_diag::Count counts;
  counts.add(-0.0); counts.add(tiny); counts.add(-tiny); counts.add(std::numeric_limits<double>::min());
  counts.add(std::numeric_limits<double>::infinity()); counts.add(std::numeric_limits<double>::quiet_NaN());
  CHECK(counts.total == 6 && counts.sub == 2 && counts.inf == 1 && counts.nan == 1);
}
#endif
}  // namespace

int main(int argc, char** argv) try {
  if (argc < 2) return 2;
  omp_set_dynamic(0);
  omp_set_num_threads(workers);
  test::init();
  env("UPPE_NL_PROFILE", nullptr);
  env("UPPE_NL_DENORMAL_DIAG", nullptr);
  env("UPPE_NL_SKIP_ZERO_PLASMA", nullptr);
  const std::string scenario = argv[1];
  if (scenario == "skip_plasma") {
    if (argc != 4 || (std::string(argv[2]) != "1" && std::string(argv[2]) != "2") ||
        (std::string(argv[3]) != "0" && std::string(argv[3]) != "1")) return 2;
    if (!UPPE_HAS_MXCSR) return 77;
    skip_plasma::run(std::stoi(argv[2]), argv[3]);
  } else if (argc != 2) return 2;
  else if (scenario == "skip_env") skip_plasma::environment();
  else if (scenario == "invalid") {
    Problem p;
    for (const char* invalid : {"2", "01", " 1", "true"}) {
      env("UPPE_NL_FTZ", invalid);
      expect_rejected(p, "UPPE_NL_FTZ");
    }
  } else {
#if UPPE_HAS_MXCSR
    int actual = 0;
#pragma omp parallel
    {
#pragma omp single
      { actual = omp_get_num_threads(); }
    }
    if (actual != workers) throw std::runtime_error("test requires two OpenMP workers");
    if (scenario == "inherited" || scenario == "on" || scenario == "off") mode_case(scenario);
    else if (scenario == "unmasked") unmasked_case();
    else if (scenario == "optical") optical_case();
    else if (scenario == "hankel") hankel_case();
    else if (scenario == "physics") physics_case();
    else if (scenario == "diagnostics") diagnostics_case();
    else return 2;
#else
    return 77;  // no x86 MXCSR to set or inspect
#endif
  }
  return test::finish(argv[1]);
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s: %s\n", argv[1], e.what());
  return 1;
}
