#pragma once

#include <array>
#include <iostream>
#include <limits>
#include <sstream>

#include "common.hpp"
#include "ftz.hpp"

namespace uppe::nl_diag {

enum Phase { ifft, merge, medium, current, fft_P, fft_J, fft_Ohm, memcpy_J, memcpy_Ohm, gather_source, phase_count };
enum Buffer { thz_r, et, inverse, merged, P, Ppl, dJ_dt, Ohm, spec_P, spec_J, spec_Ohm,
              k_thz, k_opt, buffer_count };

struct Count {
  std::uint64_t total = 0, sub = 0, nan = 0, inf = 0;
  void add(const double& x) noexcept {
    static_assert(sizeof(double) == sizeof(std::uint64_t) && std::numeric_limits<double>::is_iec559 &&
                  std::numeric_limits<double>::digits == 53);
    std::uint64_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    const auto exp = (bits >> 52) & 0x7ffu;
    const bool frac = (bits & 0x000fffffffffffffULL) != 0;
    ++total;
    sub += exp == 0 && frac;
    nan += exp == 0x7ff && frac;
    inf += exp == 0x7ff && !frac;
  }
  void add(const cplx& z) noexcept { add(z.real()); add(z.imag()); }
  void combine(const Count& o) {
    total += o.total; sub += o.sub; nan += o.nan; inf += o.inf;
  }
};

struct State { unsigned before = 0, active = 0, after = 0; };

inline void report_state(int mode, const std::vector<State>& states, int team) {
  std::ostringstream s;
  s << " NL FTZ/DAZ: requested=" << (mode < 0 ? "inherited" : mode ? "1" : "0") << ", threads=" << team << '\n';
  if (!UPPE_HAS_MXCSR) { std::cout << s.str() << " NL MXCSR unavailable\n"; return; }
  auto line = [&](const char* name, unsigned State::*member) {
    int ftz = 0, daz = 0, masked = 0;
    for (int i = 0; i < team; ++i) {
      const auto csr = states[i].*member;
      ftz += !!(csr & fp::ftz); daz += !!(csr & fp::daz); masked += !!(csr & fp::underflow_mask);
    }
    s << " NL MXCSR " << name << ": ftz=" << ftz << '/' << team << " daz=" << daz << '/' << team
      << " underflow_mask=" << masked << '/' << team << '\n';
  };
  line("before", &State::before);
  line("active", &State::active);
  int restored = 0;
  // With no override, sticky exception flags accumulate normally: compare control bits only.
  for (int i = 0; i < team; ++i)
    restored += ((states[i].before ^ states[i].after) & (mode < 0 ? ~fp::sticky_flags : ~0u)) == 0;
  s << " NL MXCSR restored: " << restored << '/' << team << (mode < 0 ? " (control bits, inherited)" : "") << '\n';
  std::cout << s.str();
  if (restored != team) throw std::runtime_error("THz NL: MXCSR was not restored");
}

// Separate instantiation for ordinary THz and optical calls: no clocks, scans or CSR probes.
struct Quiet {
  static constexpr bool count_sources = false;
  double start() const { return 0.; }
  void finish(Phase, double) const {}
  template<class F> void measure(Phase, F&& f) const { f(); }
  template<class F> void transform(Phase, F&& f) const { f(); }
  template<class T> void scan(Buffer, const T*, int) const {}
  void sample_current(bool&, const double&) const {}
  void row_activity(bool, bool, bool, bool, bool) const {}
};

struct Probe {
  static constexpr bool count_sources = true;
  bool profile = false, diagnose = false;
  unsigned expected = 0;
  std::array<double, phase_count> seconds{};
  std::array<Count, buffer_count> counts{};
  std::array<long long, phase_count> calls{};
  long long wrong_before = 0, wrong_after = 0;
  int ionized_rows = 0, photocurrent_rows = 0;
  int current_source_rows = 0, ohm_rows = 0, skipped_current_rows = 0;
  double start() const { return profile ? omp_get_wtime() : 0.; }
  void finish(Phase p, double start_time) { if (profile) seconds[p] += omp_get_wtime() - start_time; }
  template<class F> void measure(Phase p, F&& f) {
    if (!profile) { f(); return; }
    const double t = omp_get_wtime();
    f();
    seconds[p] += omp_get_wtime() - t;
  }
  template<class F> void transform(Phase p, F&& f) {
    ++calls[p];
    if (diagnose) wrong_before += ((fp::csr() ^ expected) & ~fp::sticky_flags) != 0;
    measure(p, f);
    if (diagnose) wrong_after += ((fp::csr() ^ expected) & ~fp::sticky_flags) != 0;
  }
  template<class T> void scan(Buffer b, const T* data, int n) {
    if (diagnose) for (int i = 0; i < n; ++i) counts[b].add(data[i]);
  }
  void sample_current(bool& seen, const double& J) const {
    if (seen) return;
    // Test stored bits so DAZ cannot hide a subnormal current, and ignore signed zeros and nonfinite values.
    std::uint64_t bits;
    std::memcpy(&bits, &J, sizeof(bits));
    const auto magnitude = bits & 0x7fffffffffffffffULL;
    seen = magnitude != 0 && magnitude < 0x7ff0000000000000ULL;
  }
  void row_activity(bool ionized, bool photocurrent, bool current_source, bool ohmic, bool skipped_current) {
    ionized_rows += ionized;
    photocurrent_rows += photocurrent;
    current_source_rows += current_source;
    ohm_rows += ohmic;
    skipped_current_rows += skipped_current;
  }
};

inline void report(const std::vector<Probe>& probes, int team, int rk, int nr, double wall, bool skip_zero) {
  Probe sum;
  for (int t = 0; t < team; ++t) {
    const auto& p = probes[t];
    for (int i = 0; i < phase_count; ++i) {
      sum.seconds[i] += p.seconds[i];
      sum.calls[i] += p.calls[i];
    }
    for (int i = 0; i < buffer_count; ++i) sum.counts[i].combine(p.counts[i]);
    sum.ionized_rows += p.ionized_rows; sum.photocurrent_rows += p.photocurrent_rows;
    sum.current_source_rows += p.current_source_rows; sum.ohm_rows += p.ohm_rows;
    sum.skipped_current_rows += p.skipped_current_rows;
    sum.wrong_before += p.wrong_before; sum.wrong_after += p.wrong_after;
  }
  std::ostringstream s;
  const auto fft_calls = sum.calls[ifft] + sum.calls[fft_P] + sum.calls[fft_J] + sum.calls[fft_Ohm];
  s << " NL diagnostics: rk=" << rk << " R_nl=" << nr << " ionized_rows=" << sum.ionized_rows
    << " photocurrent_rows=" << sum.photocurrent_rows << " fft_calls=" << fft_calls
    << " threads=" << team << " wall_s=" << wall << " skip_zero_plasma=" << skip_zero
    << " current_source_rows=" << sum.current_source_rows << " ohm_rows=" << sum.ohm_rows
    << " fft_ifft_calls=" << sum.calls[ifft] << " fft_P_calls=" << sum.calls[fft_P]
    << " fft_J_calls=" << sum.calls[fft_J] << " fft_Ohm_calls=" << sum.calls[fft_Ohm]
    << " skipped_current_rows=" << sum.skipped_current_rows
    << " skipped_fft_J=" << nr - sum.calls[fft_J] << " skipped_fft_Ohm=" << nr - sum.calls[fft_Ohm] << '\n';
  if (probes[0].profile) {
    const char* const names[] = {"ifft","merge","medium","current","fft_P","fft_J","fft_Ohm",
                                 "memcpy_J","memcpy_Ohm","gather_source"};
    static_assert(sizeof(names) / sizeof(*names) == phase_count);
    double measured = 0.;
    for (int i = 0; i < phase_count; ++i) {
      measured += sum.seconds[i];
      s << " NL profile " << names[i] << ": thread_s=" << sum.seconds[i]
        << " mean_thread_s=" << sum.seconds[i] / team << '\n';
    }
    // Keep the historical aggregate for log consumers; it is not an additional phase.
    const double copies = sum.seconds[memcpy_J] + sum.seconds[memcpy_Ohm];
    s << " NL profile memcpy: thread_s=" << copies << " mean_thread_s=" << copies / team << '\n';
    const double mean = measured / team;
    s << " NL profile total: mean_measured_s=" << mean << " wall_minus_mean_s=" << wall - mean << '\n';
  }
  if (probes[0].diagnose) {
    const char* const names[] = {"thz_r","et","E1_ifft","E1_merged","P","Ppl_source","dJ_dt","Ohm",
                                 "FFT_P","FFT_J","FFT_Ohm","k_thz","k_opt"};
    s << " NL FFT MXCSR: calls=" << fft_calls << " control_mismatch_before=" << sum.wrong_before
      << " control_mismatch_after=" << sum.wrong_after << '\n';
    for (int i = 0; i < buffer_count; ++i) {
      const auto& c = sum.counts[i];
      s << " NL bits " << names[i] << ": components=" << c.total << " subnormal=" << c.sub
        << " fraction=" << (c.total ? double(c.sub) / double(c.total) : 0.)
        << " nan=" << c.nan << " inf=" << c.inf << '\n';
    }
  }
  std::cout << s.str();
}

}  // namespace uppe::nl_diag
