#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

#include "check.hpp"
#include "checkpoint.hpp"
#include "simulation.hpp"

using namespace uppe;
namespace fs = std::filesystem;

namespace {

std::string read_file(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

RunConfig config(const fs::path& data, const fs::path& out) {
  RunConfig cfg;
  cfg.sizes.nt_all = 131072;
  cfg.sizes.nR_first = 200;
  cfg.sizes.nR_opt = 40;
  cfg.sizes.nR_THz = 60;
  cfg.z_max_cm = 50.5;
  cfg.max_dz_cm = 0.1;
  cfg.data_dir = data;
  cfg.out_dir = out;
  cfg.radial.enabled = true;
  cfg.radial.min_radius_mm = 4.5;
  cfg.radial.max_radius_mm = 9.0;
  cfg.radial.field_level = 1.0;
  cfg.radial.tail_fraction = 0.9;
  cfg.radial.spectral_tail_fraction = 0.9;
  cfg.radial.quiet_edge_fraction = 1.0;
  cfg.radial.lost_edge_fraction = 2.0;
  cfg.radial.guard_fraction = 0.0;
  cfg.radial.guard_nodes = 1;
  cfg.radial.quantum = 1;
  cfg.radial.stable_steps = 1;
  cfg.radial.stable_distance_cm = 0.0;
  return cfg;
}

}  // namespace

int main(int argc, char** argv) {
  test::init();
  const fs::path data = argc > 1 ? fs::path(argv[1]) : fs::path("data");
  const fs::path root = fs::temp_directory_path() / "uppe_test_adaptive";
  const fs::path continuous = root / "continuous";
  const fs::path resumed = root / "resumed";
  const fs::path checkpoint = root / "adaptive.ckpt";
  const fs::path lost = root / "lost";
  const fs::path lost_checkpoint = root / "lost.ckpt";
  fs::remove_all(root);
  fs::create_directories(continuous);
  fs::create_directories(resumed);

  c::zsic = 50.0;
  c::a0 = c::a00 * (1.0 - c::zsic / c::focus);
  c::Ldifr = c::k0 * c::a0 * c::a0;
  c::Rmax = 0.9 / c::a0;

  try {
    RunConfig a = config(data, continuous);
    CHECK(run_simulation(a) == RunStatus::Finished);

    RunConfig b = config(data, resumed);
    b.max_steps = 2;
    b.checkpoint_path = checkpoint;
    CHECK(run_simulation(b) == RunStatus::Stopped);
    const CheckpointInfo info = inspect_checkpoint(checkpoint);
    CHECK(info.active_nR_opt < b.sizes.nR_opt);
    CHECK(info.state.radial.generation > 0);

    b.max_steps = -1;
    b.resume_path = checkpoint;
    CHECK(run_simulation(b) == RunStatus::Finished);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "adaptive simulation failed: %s\n", e.what());
    return 1;
  }

  for (const char* name : {"Imax.dat", "Energy.dat", "Nemax.dat", "Den.dat", "radial.dat"}) {
    const std::string a = read_file(continuous / "res" / name);
    const std::string b = read_file(resumed / "res" / name);
    if (a != b) std::fprintf(stderr, "differs after adaptive resume: %s\n", name);
    CHECK(a == b);
  }

  // A guard stop happens after diagnostics have measured the field. Those unaccepted records and the
  // partial snapshot must be rolled back, so repeating the checkpoint cannot duplicate the z plane.
  try {
    fs::create_directories(lost);
    RunConfig stop = config(data, lost);
    stop.radial.lost_edge_fraction = -1.0;
    stop.checkpoint_path = lost_checkpoint;
    CHECK(run_simulation(stop) == RunStatus::Stopped);
    CHECK(read_file(lost / "res" / "Imax.dat").empty());
    CHECK(read_file(lost / "res" / "Energy.dat").empty());
    for (const char* dir : {"IS", "Fl", "Or", "Ne", "IO"})
      CHECK(fs::directory_iterator(lost / "res" / dir) == fs::directory_iterator{});

    stop.resume_path = lost_checkpoint;
    CHECK(run_simulation(stop) == RunStatus::Stopped);
    CHECK(read_file(lost / "res" / "Imax.dat").empty());
    CHECK(read_file(lost / "res" / "Energy.dat").empty());
    for (const char* dir : {"IS", "Fl", "Or", "Ne", "IO"})
      CHECK(fs::directory_iterator(lost / "res" / dir) == fs::directory_iterator{});
  } catch (const std::exception& e) {
    std::fprintf(stderr, "adaptive safe-stop failed: %s\n", e.what());
    return 1;
  }

  fs::remove_all(root);
  return test::finish("test_adaptive_simulation");
}
