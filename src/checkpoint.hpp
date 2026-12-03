#pragma once

#include <cstdint>
#include <filesystem>

#include "common.hpp"
#include "constants.hpp"
#include "radial_adaptation.hpp"

namespace uppe {

// Everything the main loop of run_simulation carries from one z step to the next,
// apart from the fields E(w,kr) and E_THz(w,kr).
struct LoopState {
  long long iz = 0;
  long long clamped_total = 0;
  double z = 0.0;
  double z_flag = 0.0;
  double Imax = 0.0;
  double ne_peak = 0.0;       // max(Ne/N0) from the previous completed first RK stage
  double ne_dz_max = 0.0;     // RunConfig::ne_dz_max_cm2, or 0 when disabled
  int stage = 0;  // 0 = optical stage (z < c::opt_stage_end), 1 = THz stage
  double thz_start = -1;
  double dc_z_ref = 0;
  double prev_z_cm = 0, prev_de = 0, qe = 0;
  int kw_next = 0;              // index of the next kw_THz target in RunConfig::kw_z_cm
  std::uint64_t kw_hash = 0;    // kw_schedule_hash of the kw_THz targets and format
  RadialAdaptationState radial;
};

struct CheckpointInfo {
  int version = 0;
  Sizes sizes;
  int active_nR_opt = 0;
  std::uint64_t nO = 0, nT = 0;
  LoopState state;
};

// Reads and validates the small header before the field arrays are allocated. Version 8 checkpoints are
// imported as a fixed reference optical grid; versions 8/9 have no Ne*dz state; newly written checkpoints
// use version 10.
CheckpointInfo inspect_checkpoint(const std::filesystem::path& file);

// Binary dump of the loop state and both fields. The file is written as <file>.tmp and then
// renamed, so a write that is cut short never replaces a good checkpoint.
void write_checkpoint(const std::filesystem::path& file, const Sizes& sizes, const LoopState& state,
                      const AlignedArray<cplx>& E_O, const AlignedArray<cplx>& E_T);

// E_O and E_T must already have their production sizes. Throws if the file is damaged
// or was written for other grid sizes or another focus or zsic.
LoopState read_checkpoint(const std::filesystem::path& file, const Sizes& sizes, AlignedArray<cplx>& E_O,
                          AlignedArray<cplx>& E_T);

}  // namespace uppe
