#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "common.hpp"
#include "grids.hpp"
#include "hankel.hpp"

using namespace uppe;

int main(int argc, char** argv) {
  const int nR = argc > 1 ? std::atoi(argv[1]) : 6000;
  const int repeats = argc > 2 ? std::atoi(argv[2]) : 4;
  const int threads = argc > 3 ? std::atoi(argv[3]) : 4;
  if (nR < 3 || repeats < 1) return 2;
  omp_set_dynamic(0);
  omp_set_num_threads(threads);

  const TimeFreq tf = make_time_freq(131072);
  const int nr = nR - 1;
  const int nq = tf.nqO;
  const std::vector<double> roots = bessel_j0_roots(nR);
  const double build0 = omp_get_wtime();
  const HankelMatrix H = make_hankel(roots, nR);
  const double build_s = omp_get_wtime() - build0;

  AlignedArray<cplx> a(static_cast<std::size_t>(nr) * nq);
  AlignedArray<cplx> b(a.size());
  for (int i = 0; i < nr; ++i) {
    const double x = 5.0 * roots[i] / roots[nR - 1];
    const cplx value(std::exp(-x*x), 0.25*std::exp(-x*x));
    std::fill_n(a.data() + static_cast<std::size_t>(i)*nq, nq, value);
  }

  const double run0 = omp_get_wtime();
  for (int k = 0; k < repeats; ++k) {
    hankel_spectral(H, HankelInput{a.data(), nullptr, 0.0, nr}, b.data(), nr, nq, nullptr, nullptr);
    std::swap(a, b);
  }
  const double run_s = omp_get_wtime() - run0;
  std::printf("nR=%d nq=%d transforms=%d threads=%d matrix_GB=%.3f build_s=%.3f transform_s=%.3f total_hnkO_s=%.3f\n",
              nR, nq, repeats, threads, static_cast<double>(nr)*nr*sizeof(double)/1e9,
              build_s, run_s/repeats, run_s);
  return 0;
}
