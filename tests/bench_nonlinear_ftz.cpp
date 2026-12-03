// Manual timing of nonlinear_response (JefThread_THz) on the production nt_all grid, with the default MXCSR
// and with FTZ/DAZ set in every OpenMP thread, plus subnormal counts in its inputs, P and outputs.
// Run from the source directory (reads data/N2.dat, data/O2.dat):
//   bench_nonlinear_ftz [threads=4] [rows_per_thread=2] [repeats=3]
#include <immintrin.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "common.hpp"
#include "fft.hpp"
#include "grids.hpp"
#include "nonlinear.hpp"
#include "physics.hpp"

using namespace uppe;

namespace {

constexpr unsigned kFtzDaz = 0x8040u;

bool is_subnormal(double x) {
  std::uint64_t b;
  std::memcpy(&b, &x, sizeof b);
  return (b & 0x7ff0000000000000ULL) == 0 && (b & 0x000fffffffffffffULL) != 0;
}

long long count_subnormal(const double* p, std::size_t n) {
  long long k = 0;
  for (std::size_t i = 0; i < n; ++i) k += is_subnormal(p[i]);
  return k;
}

void set_ftz(bool on) {
#pragma omp parallel
  {
    const unsigned m = _mm_getcsr();
    _mm_setcsr(on ? (m | kFtzDaz) : (m & ~kFtzDaz));
  }
}

int threads_with_ftz() {
  int n = 0;
#pragma omp parallel reduction(+ : n)
  {
    if ((_mm_getcsr() & kFtzDaz) == kFtzDaz) n += 1;
  }
  return n;
}

enum class ThzCase { Zero, Physical, SubnormalHalf, TinyField };

const char* name(ThzCase c) {
  switch (c) {
    case ThzCase::Zero: return "zero THz (first RK stage of the first THz step)";
    case ThzCase::Physical: return "physical THz spectrum, filter exp(-(w/wmax)^20)";
    case ThzCase::SubnormalHalf: return "stress: upper half of the THz bins subnormal";
    case ThzCase::TinyField: return "stress: |E_THz(t)| ~ 1e-104, E^3 subnormal";
  }
  return "";
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
  const int threads = argc > 1 ? std::atoi(argv[1]) : 4;
  const int rows_per_thread = argc > 2 ? std::atoi(argv[2]) : 2;
  const int repeats = argc > 3 ? std::atoi(argv[3]) : 3;
  if (threads < 1 || rows_per_thread < 1 || repeats < 1) return 2;
  omp_set_dynamic(0);
  omp_set_num_threads(threads);

  const TimeFreq tf = make_time_freq(Sizes{}.nt_all);
  Physics ph = make_physics();
  load_ionization_tables(ph, "data");
  const int nr = threads * rows_per_thread;
  const int nqT = tf.nqT, nqO = tf.nqO, ntO = tf.ntO;
  const double dc_kV = 9.5613598462303;  // DC of step 633, the first THz step of thz-84-105

  // Optical field: Imax = 50 on the axis (as at z = 84 cm), 800 nm carrier, decreasing over the rows.
  std::vector<double> et(static_cast<std::size_t>(nr) * ntO);
  const double wc = c::w0 * c::t0;
  for (int ir = 0; ir < nr; ++ir) {
    const double x = ir / (0.5 * nr);
    const double amp = std::sqrt(50.0) * std::exp(-x * x);
    for (int t = 0; t < ntO; ++t) {
      const double tt = tf.tmin + t * tf.dt;
      et[static_cast<std::size_t>(ir) * ntO + t] = amp * std::exp(-tt * tt) * std::cos(wc * tt);
    }
  }

  std::mt19937_64 rng(12345);
  std::uniform_real_distribution<double> phase(0.0, 2.0 * c::pi);
  NonlinearWorkspace ws(tf, threads);
  std::vector<cplx> kOpt(static_cast<std::size_t>(nr) * nqO), kThz(static_cast<std::size_t>(nr) * nqT);
  std::vector<double> neMax(nr, 0.0);
  RealFFT probe(tf.nt_all);

  std::printf("nt_all=%d nqT=%d ntO=%d rows=%d threads=%d repeats=%d\n", tf.nt_all, nqT, ntO, nr, threads, repeats);
  for (ThzCase cs : {ThzCase::Zero, ThzCase::Physical, ThzCase::SubnormalHalf, ThzCase::TinyField}) {
    std::vector<cplx> thz(static_cast<std::size_t>(nr) * nqT, cplx(0.0, 0.0));
    if (cs != ThzCase::Zero) {
      for (int ir = 0; ir < nr; ++ir) {
        const double a = 1e-3 * std::exp(-sq(ir / (0.7 * nr)));
        for (int q = 1; q < nqT; ++q) {
          const double w = q * tf.dw_THz;
          double v = a * w * std::exp(-w) * std::exp(-pow20(w / c::omega_max_THz));
          if (cs == ThzCase::SubnormalHalf && q >= nqT / 2) v = 1e-310;
          thz[static_cast<std::size_t>(ir) * nqT + q] = std::polar(v, phase(rng));
        }
      }
      if (cs == ThzCase::TinyField) {
        centered_backward(probe, thz.data(), nqT);
        double emax = 0.0;
        for (int i = 0; i < tf.nt_all; ++i) emax = std::max(emax, std::abs(probe.time()[i]));
        const double s = 1e-104 / emax;
        for (cplx& z : thz) z *= s;
      }
    }

    // E1 and P = E^3 + 3E^2 DC + 3E DC^2 of row 0 with the default MXCSR, as in medium_response.
    const double dc = dc_kV * ph.DC_norm;
    centered_backward(probe, thz.data(), nqT);
    double* E1 = probe.time();
    const int optStart = tf.nt_all / 2 - ntO / 2;
    for (int t = 0; t < ntO; ++t) E1[optStart + t] += et[t];
    long long subE = 0, subP = 0;
    for (int i = 0; i < tf.nt_all; ++i) {
      const double E = E1[i];
      const double P = E * (E * E) + 3.0 * (E * E) * dc + 3.0 * E * dc * dc;
      subE += is_subnormal(E);
      subP += is_subnormal(P) || is_subnormal(E * (E * E));
    }

    NonlinearInputs in;
    in.tf = &tf;
    in.ph = &ph;
    in.thz_r = thz.data();
    in.et = et.data();
    in.nr = nr;
    in.dz = 0.043 / c::Ldifr;
    in.dc = dc;
    in.k_opt = kOpt.data();
    in.k_thz = kThz.data();
    in.ne_max = neMax.data();

    set_ftz(false);
    nonlinear_response(in, ws);  // warm-up
    const long long subIn = count_subnormal(reinterpret_cast<const double*>(thz.data()), 2 * thz.size());
    const long long subOut = count_subnormal(reinterpret_cast<const double*>(kThz.data()), 2 * kThz.size()) +
                             count_subnormal(reinterpret_cast<const double*>(kOpt.data()), 2 * kOpt.size());
    const std::vector<cplx> kThzRef = kThz, kOptRef = kOpt;

    std::vector<double> off, on;
    int ftz_seen = 0;
    for (int r = 0; r < repeats; ++r) {
      for (int mode = 0; mode < 2; ++mode) {
        const bool ftz = (r + mode) % 2 == 1;
        set_ftz(ftz);
        if (ftz) ftz_seen = threads_with_ftz();
        const double t0 = omp_get_wtime();
        nonlinear_response(in, ws);
        (ftz ? on : off).push_back(omp_get_wtime() - t0);
      }
    }
    double dmax = 0.0, smax = 0.0;
    for (std::size_t i = 0; i < kThz.size(); ++i) {
      dmax = std::max(dmax, std::abs(kThz[i] - kThzRef[i]));
      smax = std::max(smax, std::abs(kThzRef[i]));
    }
    for (std::size_t i = 0; i < kOpt.size(); ++i) {
      dmax = std::max(dmax, std::abs(kOpt[i] - kOptRef[i]));
      smax = std::max(smax, std::abs(kOptRef[i]));
    }
    set_ftz(false);

    const double toff = median(off), ton = median(on);
    std::printf("\n[%s]\n", name(cs));
    std::printf("  subnormal: THz input %lld / %zu, E1 row0 %lld, P row0 %lld / %d, k outputs %lld\n", subIn,
                2 * thz.size(), subE, subP, tf.nt_all, subOut);
    std::printf("  IEEE   : %.3f s per call, %.4f s per row-thread\n", toff, toff * threads / nr);
    std::printf("  FTZ/DAZ: %.3f s per call (%d/%d threads with FTZ|DAZ), speedup %.2fx\n", ton, ftz_seen,
                threads, toff / ton);
    std::printf("  max |k_FTZ - k_IEEE| / max |k| = %.3g\n", smax > 0 ? dmax / smax : dmax);
  }
  return 0;
}
