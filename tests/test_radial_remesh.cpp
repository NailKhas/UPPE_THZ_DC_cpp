#include <cmath>
#include <vector>

#include "check.hpp"
#include "grids.hpp"
#include "hankel.hpp"

using namespace uppe;

int main() {
  test::init();
  constexpr int reference_n = 120;
  constexpr int active_n = 80;
  constexpr int nq = 8;
  const std::vector<double> roots = bessel_j0_roots(reference_n);
  const RadialGrid full_grid = make_adaptive_optical_radial(roots, reference_n, reference_n);
  const RadialGrid active_grid = make_adaptive_optical_radial(roots, active_n, reference_n);
  const HankelMatrix full_h = make_hankel(roots, reference_n);
  const HankelMatrix active_h = make_hankel(roots, active_n);
  const int full_rows = reference_n - 1, active_rows = active_n - 1;

  AlignedArray<cplx> physical_full(static_cast<std::size_t>(full_rows) * nq);
  for (int i = 0; i < full_rows; ++i) {
    const double r = full_grid.r1[i];
    for (int q = 0; q < nq; ++q)
      physical_full[static_cast<std::size_t>(i) * nq + q] =
          std::exp(-80.0 * r * r) * cplx(std::cos(0.03 * q * i), std::sin(0.03 * q * i));
  }

  AlignedArray<cplx> physical_active(static_cast<std::size_t>(active_rows) * nq);
  std::copy(physical_full.data(), physical_full.data() + physical_active.size(), physical_active.data());
  AlignedArray<cplx> spectral_active(physical_active.size()), roundtrip_active(physical_active.size());
  hankel_spectral(active_h, HankelInput{physical_active.data(), nullptr, 0.0, active_rows},
                  spectral_active.data(), active_rows, nq, nullptr, nullptr);
  hankel_spectral(active_h, HankelInput{spectral_active.data(), nullptr, 0.0, active_rows},
                  roundtrip_active.data(), active_rows, nq, nullptr, nullptr);
  CHECK(test::rel_err(roundtrip_active.data(), physical_active.data(), physical_active.size()) < 3e-6);

  AlignedArray<cplx> physical_grown(physical_full.size());
  std::copy(roundtrip_active.data(), roundtrip_active.data() + roundtrip_active.size(), physical_grown.data());
  AlignedArray<cplx> spectral_grown(physical_full.size()), roundtrip_grown(physical_full.size());
  hankel_spectral(full_h, HankelInput{physical_grown.data(), nullptr, 0.0, full_rows},
                  spectral_grown.data(), full_rows, nq, nullptr, nullptr);
  hankel_spectral(full_h, HankelInput{spectral_grown.data(), nullptr, 0.0, full_rows},
                  roundtrip_grown.data(), full_rows, nq, nullptr, nullptr);
  CHECK(test::rel_err(roundtrip_grown.data(), physical_grown.data(), physical_grown.size()) < 3e-6);

  for (int i = 0; i < active_rows; ++i) CHECK(active_grid.r1[i] == full_grid.r1[i]);
  return test::finish("test_radial_remesh");
}
