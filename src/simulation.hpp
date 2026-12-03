#pragma once

#include <csignal>
#include <filesystem>
#include <optional>
#include <vector>

#include "constants.hpp"
#include "kw_output.hpp"
#include "radial_adaptation.hpp"

namespace uppe {

struct RunConfig {
  Sizes sizes;
  std::optional<double> thz_start_cm;  // absent = optical survey
  std::filesystem::path seed_path;     // optical checkpoint at the start of the THz interval
  double max_dz_cm = 0.1;
  // Optional stability cap based on the peak electron density from the previous completed step:
  // Ne_max [cm^-3] * dz [cm] <= ne_dz_max_cm2.
  std::optional<double> ne_dz_max_cm2;
  RadialAdaptationConfig radial;
  std::filesystem::path radial_plan_path;  // optical-survey/res/radial.dat; fixes the compact THz-stage optical grid
  std::optional<double> z_max_cm;  // stop once z*Ldifr >= z_max_cm; empty = run until killed (as Fortran)
  long long max_steps = -1;         // stop after this many z steps in total (resumed runs included); < 0 = no limit
  std::filesystem::path data_dir = ".";  // N2.dat, O2.dat
  std::filesystem::path out_dir = ".";   // res/..., SpSIC.dat, Incident.dat
  std::filesystem::path checkpoint_path;  // written whenever the run stops before z_max; empty = never
  std::filesystem::path resume_path;      // continue from this checkpoint instead of FirstStep; empty = fresh run
  std::optional<double> wall_limit_s;     // stop early enough to stay within this wall time, s
  std::optional<double> min_free_bytes;   // stop once the free space on out_dir's disk drops below this
  // res/kw_THz is written once per target, on the first THz-stage step with z >= target (strictly ascending,
  // >= c::opt_stage_end); empty = with every THz-stage snapshot, as the Fortran code does.
  std::vector<double> kw_z_cm;
  KwFormat kw_format = KwFormat::Binary;
  // The nonlinear response is computed on the rows r_i up to the last one with max_t E(t,r_i)^2 > nl_eps*Imax,
  // plus max(nl_pad, a quarter) more rows (nonlinear_rows); 0 = on all rows.
  double nl_eps = 1e-12;
  int nl_pad = 64;
  const volatile std::sig_atomic_t* stop_flag = nullptr;  // nonzero = stop after the current step
};

enum class RunStatus {
  Finished,  // z_max reached
  Stopped,   // max_steps, wall_limit_s, min_free_bytes or stop_flag; the checkpoint (if requested) is written
};

// Program PARALLEL (PARALLEL.f90).
RunStatus run_simulation(const RunConfig& cfg);

}  // namespace uppe
