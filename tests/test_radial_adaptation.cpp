#include <cstring>
#include <vector>

#include "check.hpp"
#include "grids.hpp"
#include "radial_adaptation.hpp"

using namespace uppe;

int main() {
  test::init();
  const int reference_n = 120;
  const std::vector<double> roots = bessel_j0_roots(reference_n);

  const RadialGrid full = make_adaptive_optical_radial(roots, reference_n, reference_n);
  const RadialGrid small = make_adaptive_optical_radial(roots, 60, reference_n);
  CHECK(small.size() == 59);
  for (int i = 0; i < small.size(); ++i)
    CHECK(std::memcmp(&small.r1[i], &full.r1[i], sizeof(double)) == 0);
  CHECK(std::fabs(full.kr.back() / small.kr.back() - 1.0) < 0.01);

  RadialAdaptationConfig cfg;
  cfg.enabled = true;
  cfg.min_radius_mm = 4.5;
  cfg.max_radius_mm = 9.0;
  cfg.quantum = 8;
  cfg.guard_nodes = 4;
  cfg.stable_steps = 3;
  cfg.stable_distance_cm = 0.0;
  RadialAdaptationState state;
  state.reference_n = reference_n;
  state.active_n = reference_n;

  RadialObservation narrow;
  narrow.field_radius_mm = 1.0;
  narrow.tail_fraction = 0.0;
  narrow.edge_fraction = 0.0;
  RadialDecision d;
  for (int step = 0; step < 3; ++step)
    d = decide_radial_grid(roots, 9.0, 0.1 * step, 0.1, narrow, cfg, state);
  CHECK(d.action == RadialAction::Shrink);
  CHECK(d.target_n < reference_n);
  state.active_n = d.target_n;
  state.last_remesh_z_cm = 0.2;
  state.stable_count = 0;

  RadialObservation expanding;
  expanding.field_radius_mm = radial_radius_mm(roots, state.active_n, reference_n, 9.0) * 0.93;
  expanding.edge_fraction = 1e-6;
  expanding.tan_theta = 0.3;
  d = decide_radial_grid(roots, 9.0, 0.3, 0.1, expanding, cfg, state);
  CHECK(d.action == RadialAction::Grow);
  CHECK(d.target_n > state.active_n);

  state.active_n = reference_n;
  RadialObservation lost = expanding;
  lost.edge_fraction = 1e-3;
  d = decide_radial_grid(roots, 9.0, 0.4, 0.1, lost, cfg, state);
  CHECK(d.action == RadialAction::FieldLost);
  CHECK(state.field_lost);

  RadialAdaptationConfig capped = cfg;
  capped.max_radius_mm = radial_radius_mm(roots, 101, reference_n, 9.0);
  capped.guard_fraction = 0.0;
  capped.guard_nodes = 0;
  capped.stable_steps = 1;
  RadialAdaptationState capped_state;
  capped_state.reference_n = reference_n;
  capped_state.active_n = reference_n;
  RadialObservation at_cap;
  at_cap.field_radius_mm = capped.max_radius_mm;
  d = decide_radial_grid(roots, 9.0, 1.0, 0.1, at_cap, capped, capped_state);
  CHECK(d.required_n > 96 && d.required_n < reference_n);
  CHECK(d.action == RadialAction::Shrink);
  CHECK(d.target_n == d.required_n);

  return test::finish("test_radial_adaptation");
}
