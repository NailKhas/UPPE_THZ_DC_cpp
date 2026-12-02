#include "radial_adaptation.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace uppe {

namespace {

int clamp_and_quantize(int n, int lo, int hi, int quantum, bool upward) {
  n = std::max(lo, std::min(hi, n));
  if (quantum <= 1) return n;
  const int q = upward ? ((n + quantum - 1) / quantum) * quantum : (n / quantum) * quantum;
  return std::max(lo, std::min(hi, q));
}

}  // namespace

double radial_radius_mm(const std::vector<double>& roots, int n, int reference_n, double reference_radius_mm) {
  if (n < 3 || reference_n < n || static_cast<int>(roots.size()) < reference_n || !(reference_radius_mm > 0.0))
    throw std::invalid_argument("radial_radius_mm: invalid grid");
  return reference_radius_mm * roots[n - 1] / roots[reference_n - 1];
}

int radial_n_for_radius(const std::vector<double>& roots, int reference_n, double reference_radius_mm,
                        double radius_mm) {
  if (reference_n < 3 || static_cast<int>(roots.size()) < reference_n || !(reference_radius_mm > 0.0))
    throw std::invalid_argument("radial_n_for_radius: invalid reference grid");
  if (radius_mm <= 0.0) return 3;
  const double target = radius_mm / reference_radius_mm * roots[reference_n - 1];
  const auto end = roots.begin() + reference_n;
  const auto it = std::lower_bound(roots.begin() + 2, end, target);
  return it == end ? reference_n : static_cast<int>(it - roots.begin()) + 1;
}

RadialObservation observe_radial_field(const RadialGrid& grid, const std::vector<double>& maxsq,
                                       const std::vector<double>& fluence, double imax, const cplx* spectral,
                                       int nr, int nq, const Band& band, const RadialAdaptationConfig& cfg) {
  if (nr < 3 || grid.size() != nr || static_cast<int>(maxsq.size()) != nr ||
      static_cast<int>(fluence.size()) != nr || !spectral || nq < 1 || band.nq() != nq)
    throw std::invalid_argument("observe_radial_field: invalid dimensions");

  RadialObservation out;
  const double to_mm = c::a0 * 10.0;
  double total = 0.0;
  std::vector<double> radial_energy(nr);
  for (int i = 0; i < nr; ++i) {
    radial_energy[i] = std::max(0.0, fluence[i]) * grid.r1[i] * grid.dr1[i];
    total += radial_energy[i];
  }

  int field_i = 0;
  if (total > 0.0) {
    double tail = total;
    for (int i = 0; i < nr; ++i) {
      tail -= radial_energy[i];
      if (tail <= cfg.tail_fraction * total) {
        field_i = i;
        out.tail_fraction = std::max(0.0, tail) / total;
        break;
      }
    }
  }
  if (imax > 0.0) {
    for (int i = 0; i < nr; ++i)
      if (maxsq[i] > cfg.field_level * imax) field_i = std::max(field_i, i);
  }
  out.field_radius_mm = grid.r1[field_i] * to_mm;

  const int edge_rows = std::max(8, (nr + 49) / 50);
  double edge_energy = 0.0;
  double edge_peak = 0.0;
  for (int i = std::max(0, nr - edge_rows); i < nr; ++i) {
    edge_energy += radial_energy[i];
    edge_peak = std::max(edge_peak, maxsq[i]);
  }
  out.edge_fraction = std::max(total > 0.0 ? edge_energy / total : 0.0,
                               imax > 0.0 ? edge_peak / imax : 0.0);

  std::vector<double> spectral_rows(nr, 0.0);
  double spectral_total = 0.0;
#pragma omp parallel for reduction(+ : spectral_total) schedule(static)
  for (int i = 0; i < nr; ++i) {
    const cplx* row = spectral + static_cast<std::size_t>(i) * nq;
    double s = 0.0;
    for (int q = 1; q < nq; ++q) s += abs2(row[q]);
    spectral_rows[i] = s;
    spectral_total += s;
  }
  int spectral_i = 0;
  if (spectral_total > 0.0) {
    double tail = spectral_total;
    for (int i = 0; i < nr; ++i) {
      tail -= spectral_rows[i];
      if (tail <= cfg.spectral_tail_fraction * spectral_total) {
        spectral_i = i;
        break;
      }
    }
  }

  int carrier = 1;
  double carrier_distance = std::numeric_limits<double>::infinity();
  const double carrier_frequency = c::w0 * c::t0;
  for (int q = 1; q < nq; ++q) {
    const double d = std::abs(band.freqs[nq + q] - carrier_frequency);
    if (d < carrier_distance) {
      carrier_distance = d;
      carrier = q;
    }
  }
  const double f = band.freqs[nq + carrier];
  const double n = band.refrs[nq + carrier];
  const double sin_theta = f > 0.0 ? grid.kr[spectral_i] / c::a0 * c::cL * c::t0 / (f * (1.0 + n)) : 0.0;
  // The optical propagator keeps angles up to 80 degrees; do not underestimate its outermost retained rays.
  constexpr double sin_80_deg = 0.984807753012208;
  const double bounded = std::max(0.0, std::min(sin_80_deg, sin_theta));
  out.tan_theta = bounded / std::sqrt(std::max(1e-30, 1.0 - bounded * bounded));
  return out;
}

RadialDecision decide_radial_grid(const std::vector<double>& roots, double reference_radius_mm, double z_cm,
                                  double dz_cm, const RadialObservation& observation,
                                  const RadialAdaptationConfig& cfg, RadialAdaptationState& state) {
  if (state.reference_n < 3 || state.active_n < 3 || state.active_n > state.reference_n)
    throw std::invalid_argument("decide_radial_grid: invalid state");
  RadialDecision d;
  d.target_n = state.active_n;
  d.active_radius_mm = radial_radius_mm(roots, state.active_n, state.reference_n, reference_radius_mm);

  const int min_n_raw = radial_n_for_radius(roots, state.reference_n, reference_radius_mm, cfg.min_radius_mm);
  const int max_n_raw = radial_n_for_radius(roots, state.reference_n, reference_radius_mm, cfg.max_radius_mm);
  const int min_n = std::max(3, std::min(state.reference_n, min_n_raw));
  const int max_n = std::max(min_n, std::min(state.reference_n, max_n_raw));
  const double dr_mm = reference_radius_mm * 3.14159265358979323846 / roots[state.reference_n - 1];

  d.angular_walk_mm = 2.0 * std::max(0.0, dz_cm) * 10.0 * observation.tan_theta;
  if (state.previous_z_cm > 0.0 && z_cm > state.previous_z_cm) {
    const double slope = std::max(0.0, (observation.field_radius_mm - state.previous_field_radius_mm) /
                                           ((z_cm - state.previous_z_cm) * 10.0));
    d.empirical_walk_mm = 2.0 * std::max(0.0, dz_cm) * 10.0 * slope;
  }
  d.guard_mm = std::max({d.angular_walk_mm, d.empirical_walk_mm, cfg.guard_fraction * d.active_radius_mm,
                         cfg.guard_nodes * dr_mm});
  d.required_radius_mm = observation.field_radius_mm + d.guard_mm;
  d.required_n = radial_n_for_radius(roots, state.reference_n, reference_radius_mm, d.required_radius_mm);
  d.required_n = clamp_and_quantize(d.required_n, min_n, max_n, cfg.quantum, true);

  const bool hot_edge = observation.edge_fraction > cfg.lost_edge_fraction;
  const bool can_shrink = observation.edge_fraction < cfg.quiet_edge_fraction &&
                          observation.tail_fraction <= cfg.tail_fraction &&
                          d.required_n <= static_cast<int>(std::floor(cfg.shrink_ratio * state.active_n));
  if (can_shrink)
    ++state.stable_count;
  else
    state.stable_count = 0;

  if (hot_edge && state.active_n >= max_n) {
    state.field_lost = true;
    d.action = RadialAction::FieldLost;
  } else if (hot_edge || d.required_n > state.active_n) {
    const int emergency = static_cast<int>(std::ceil(1.25 * state.active_n));
    d.target_n = clamp_and_quantize(std::max(d.required_n, emergency), min_n, max_n, cfg.quantum, true);
    d.action = d.target_n > state.active_n ? RadialAction::Grow : RadialAction::Hold;
    state.stable_count = 0;
  } else if (cfg.enabled && state.stable_count >= cfg.stable_steps &&
             z_cm - state.last_remesh_z_cm >= cfg.stable_distance_cm) {
    // required_n was already rounded upward. Rounding it down here can cross the measured
    // safe radius when max_n is not a multiple of the quantum.
    d.target_n = d.required_n;
    if (d.target_n < state.active_n) d.action = RadialAction::Shrink;
  }

  state.previous_z_cm = z_cm;
  state.previous_field_radius_mm = observation.field_radius_mm;
  return d;
}

const char* radial_action_name(RadialAction action) {
  switch (action) {
    case RadialAction::Shrink: return "shrink";
    case RadialAction::Grow: return "grow";
    case RadialAction::FieldLost: return "field_lost";
    default: return "hold";
  }
}

}  // namespace uppe
