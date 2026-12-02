#pragma once

#include <vector>

#include "common.hpp"
#include "grids.hpp"

namespace uppe {

struct RadialAdaptationConfig {
  bool enabled = false;
  double min_radius_mm = 4.5;
  double max_radius_mm = 9.0;
  double field_level = 1e-8;
  double tail_fraction = 1e-10;
  double spectral_tail_fraction = 1e-8;
  double quiet_edge_fraction = 1e-10;
  double lost_edge_fraction = 1e-4;
  double guard_fraction = 0.15;
  int guard_nodes = 64;
  int quantum = 256;
  int stable_steps = 10;
  double stable_distance_cm = 0.2;
  double shrink_ratio = 0.85;
};

struct RadialAdaptationState {
  int reference_n = 0;
  int active_n = 0;
  int generation = 0;
  int stable_count = 0;
  double last_remesh_z_cm = 0.0;
  double previous_z_cm = 0.0;
  double previous_field_radius_mm = 0.0;
  bool field_lost = false;
};

struct RadialObservation {
  double field_radius_mm = 0.0;
  double tail_fraction = 0.0;
  double edge_fraction = 0.0;
  double tan_theta = 0.0;
};

enum class RadialAction {
  Hold = 0,
  Shrink = -1,
  Grow = 1,
  FieldLost = 2,
};

struct RadialDecision {
  RadialAction action = RadialAction::Hold;
  int target_n = 0;
  int required_n = 0;
  double active_radius_mm = 0.0;
  double required_radius_mm = 0.0;
  double guard_mm = 0.0;
  double angular_walk_mm = 0.0;
  double empirical_walk_mm = 0.0;
};

double radial_radius_mm(const std::vector<double>& roots, int n, int reference_n, double reference_radius_mm);
int radial_n_for_radius(const std::vector<double>& roots, int reference_n, double reference_radius_mm,
                        double radius_mm);

RadialObservation observe_radial_field(const RadialGrid& grid, const std::vector<double>& maxsq,
                                       const std::vector<double>& fluence, double imax, const cplx* spectral,
                                       int nr, int nq, const Band& band, const RadialAdaptationConfig& cfg);

RadialDecision decide_radial_grid(const std::vector<double>& roots, double reference_radius_mm, double z_cm,
                                  double dz_cm, const RadialObservation& observation,
                                  const RadialAdaptationConfig& cfg, RadialAdaptationState& state);

const char* radial_action_name(RadialAction action);

}  // namespace uppe
