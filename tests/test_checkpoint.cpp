// A run stopped at checkpoints and resumed, once in the optical stage and once in the THz stage, must give
// byte-identical output to an uninterrupted run.
// Usage: test_checkpoint <data dir with N2.dat and O2.dat>

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <set>
#include <string>

#include "check.hpp"
#include "checkpoint.hpp"
#include "simulation.hpp"

using namespace uppe;
namespace fs = std::filesystem;

namespace {

struct LegacyHeader {
  char magic[8];
  std::int32_t version;
  std::int32_t nt_all, nR_first, nR_opt, nR_THz;
  std::int32_t dc_profile;
  std::int32_t stage, kw_next;
  std::int64_t iz, clamped_total;
  double z, z_flag, Imax;
  std::uint64_t nO, nT;
  double focus, zsic, energy, radius_cm, thz_start, dc_z_ref, prev_z_cm, prev_de, qe;
  std::uint64_t kw_hash;
};

struct LegacyHeaderV9 {
  LegacyHeader base;
  std::int32_t nR_reference, nR_active, radial_generation, radial_stable_count;
  std::int32_t radial_field_lost;
  std::int32_t reserved[3];
  double radial_last_remesh_z_cm, radial_previous_z_cm, radial_previous_field_radius_mm;
};

std::uint64_t legacy_hash(const void* p, std::size_t n, std::uint64_t h = 0xcbf29ce484222325ULL) {
  constexpr std::uint64_t prime = 0x100000001b3ULL;
  const unsigned char* b = static_cast<const unsigned char*>(p);
  std::size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    std::uint64_t w = 0;
    std::memcpy(&w, b + i, 8);
    h = (h ^ w) * prime;
  }
  for (; i < n; ++i) h = (h ^ b[i]) * prime;
  return h;
}

// A short optical segment and several THz steps are enough to test both checkpoint stages.
double thz_start() { return c::zsic + 0.5; }
double z_max() { return thz_start() + 0.3; }

std::string read_file(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

// Relative paths of all regular files under dir.
std::set<std::string> list_files(const fs::path& dir) {
  std::set<std::string> names;
  for (const auto& e : fs::recursive_directory_iterator(dir))
    if (e.is_regular_file()) names.insert(fs::relative(e.path(), dir).generic_string());
  return names;
}

int count_lines(const fs::path& p) {
  const std::string s = read_file(p);
  int n = 0;
  for (char ch : s) n += ch == '\n';
  return n;
}

RunConfig base_config(const fs::path& data, const fs::path& out) {
  RunConfig cfg;
  cfg.sizes.nt_all = 131072;
  cfg.sizes.nR_first = 200;
  cfg.sizes.nR_opt = 20;
  cfg.sizes.nR_THz = 60;
  cfg.thz_start_cm = thz_start();
  cfg.z_max_cm = z_max();
  cfg.data_dir = data;
  cfg.out_dir = out;
  // The 71.0 cm file is written after the first resume, the 71.1 cm file after the second one.
  cfg.kw_z_cm = {thz_start(), thz_start() + 0.1};
  cfg.kw_format = KwFormat::Binary;
  cfg.ne_dz_max_cm2 = 100.0;
  fs::remove_all(out);
  fs::create_directories(out);
  return cfg;
}

// run_simulation throws before the first step.
bool run_throws(const RunConfig& cfg) {
  try {
    run_simulation(cfg);
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

bool throws_on_read(const fs::path& file, const Sizes& sizes) {
  const TimeFreq tf = make_time_freq(sizes.nt_all);
  AlignedArray<cplx> E_O(static_cast<std::size_t>(sizes.nR_opt - 1) * tf.nqO);
  AlignedArray<cplx> E_T(static_cast<std::size_t>(sizes.nR_THz - 1) * tf.nqT);
  try {
    read_checkpoint(file, sizes, E_O, E_T);
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

int stage_of(const fs::path& file, const Sizes& sizes) {
  const TimeFreq tf = make_time_freq(sizes.nt_all);
  AlignedArray<cplx> E_O(static_cast<std::size_t>(sizes.nR_opt - 1) * tf.nqO);
  AlignedArray<cplx> E_T(static_cast<std::size_t>(sizes.nR_THz - 1) * tf.nqT);
  return read_checkpoint(file, sizes, E_O, E_T).stage;
}

// Number of z steps that started in the optical stage (the z column of Imax.dat).
long long optical_steps(const fs::path& imax) {
  std::ifstream f(imax);
  long long n = 0;
  double z = 0.0, a = 0.0, b = 0.0;
  while (f >> z >> a >> b) n += z < thz_start();
  return n;
}

}  // namespace

int main(int argc, char** argv) {
  test::init();
  const fs::path data = argc > 1 ? fs::path(argv[1]) : fs::path("data");
  const fs::path root = fs::temp_directory_path() / "uppe_test_checkpoint";
  const fs::path dirR = root / "continuous";
  const fs::path dirB = root / "resumed";
  const fs::path dirA = root / "stopped";
  const fs::path ckA = root / "a.ckpt";
  const fs::path ckB1 = root / "b1.ckpt";
  const fs::path ckB2 = root / "b2.ckpt";
  const Sizes sizes = base_config(data, root / "scratch").sizes;

  try {
    // Uninterrupted run to kZmax.
    RunConfig r = base_config(data, dirR);
    r.z_max_cm = z_max();
    CHECK(run_simulation(r) == RunStatus::Finished);
    const long long nOpt = optical_steps(dirR / "res" / "Imax.dat");
    CHECK(nOpt >= 2);
    CHECK(count_lines(dirR / "res" / "Imax.dat") >= nOpt + 2);

    // Stop one step before the end of the optical stage, then one step into the THz stage, then finish.
    RunConfig b1 = base_config(data, dirB);
    b1.max_steps = nOpt - 1;
    b1.checkpoint_path = ckB1;
    CHECK(run_simulation(b1) == RunStatus::Stopped);
    CHECK(stage_of(ckB1, sizes) == 0);
    const int snapsBefore = count_lines(dirB / "res" / "snapshots.txt");

    RunConfig b2 = b1;
    b2.max_steps = nOpt + 1;
    b2.resume_path = ckB1;
    b2.checkpoint_path = ckB2;
    CHECK(run_simulation(b2) == RunStatus::Stopped);
    CHECK(stage_of(ckB2, sizes) == 1);
    CHECK(count_lines(dirB / "res" / "snapshots.txt") >= snapsBefore);

    RunConfig b3 = b2;
    b3.max_steps = -1;
    b3.z_max_cm = z_max();
    b3.resume_path = ckB2;
    b3.checkpoint_path.clear();
    CHECK(run_simulation(b3) == RunStatus::Finished);

    // An uninterrupted run stopped at the same step as b2 writes the same checkpoint.
    RunConfig a = base_config(data, dirA);
    a.max_steps = nOpt + 1;
    a.checkpoint_path = ckA;
    CHECK(run_simulation(a) == RunStatus::Stopped);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "run_simulation failed: %s\n", e.what());
    return 1;
  }

  const auto filesR = list_files(dirR);
  const auto filesB = list_files(dirB);
  CHECK(filesR == filesB);
  int kwFiles = 0;
  for (const auto& name : filesR) kwFiles += name.rfind("res/kw_THz/", 0) == 0;
  CHECK(kwFiles >= 1 && kwFiles <= 3);
  for (const auto& name : filesR) {
    if (!filesB.count(name)) continue;
    const bool same = read_file(dirR / name) == read_file(dirB / name);
    if (!same) std::fprintf(stderr, "  differs: %s\n", name.c_str());
    CHECK(same);
  }
  CHECK(read_file(ckA) == read_file(ckB2));
  CHECK(!fs::exists(fs::path(ckB2.string() + ".tmp")));

  // A damaged or foreign checkpoint is rejected.
  CHECK(!throws_on_read(ckA, sizes));
  {
    const std::string full = read_file(ckA);
    std::string flipped = full;
    flipped[full.size() / 2] ^= 1;
    // Header: magic[8], version, nt_all, nR_first, nR_opt, nR_THz (int32 each), then the int32 DC profile id.
    std::string otherProfile = full;
    otherProfile[28] ^= 1;
    std::ofstream(root / "short.ckpt", std::ios::binary)
        .write(full.data(), static_cast<std::streamsize>(full.size() / 2));
    std::ofstream(root / "flipped.ckpt", std::ios::binary)
        .write(flipped.data(), static_cast<std::streamsize>(flipped.size()));
    std::ofstream(root / "profile.ckpt", std::ios::binary)
        .write(otherProfile.data(), static_cast<std::streamsize>(otherProfile.size()));
  }
  CHECK(throws_on_read(root / "short.ckpt", sizes));
  CHECK(throws_on_read(root / "flipped.ckpt", sizes));
  CHECK(throws_on_read(root / "profile.ckpt", sizes));
  Sizes other = sizes;
  other.nR_THz = 64;
  CHECK(throws_on_read(ckA, other));

  // A resume with other kw_THz points or another format is rejected, and so is a bad list.
  {
    RunConfig list = base_config(data, root / "other_kw");
    list.resume_path = ckA;
    list.max_steps = 0;
    list.kw_z_cm = {thz_start(), thz_start() + 0.2};
    CHECK(run_throws(list));
    RunConfig format = list;
    format.kw_z_cm = base_config(data, root / "other_kw").kw_z_cm;
    format.kw_format = KwFormat::Text;
    CHECK(run_throws(format));
    RunConfig descending = base_config(data, root / "other_kw");
    descending.max_steps = 1;
    descending.kw_z_cm = {thz_start() + 0.1, thz_start()};
    CHECK(run_throws(descending));
    RunConfig early = descending;
    early.kw_z_cm = {thz_start() - 1.0};
    CHECK(run_throws(early));
    RunConfig stepCap = base_config(data, root / "other_cap");
    stepCap.resume_path = ckA;
    stepCap.ne_dz_max_cm2 = 200.0;
    CHECK(run_throws(stepCap));
  }

  // Version 10 stores an active optical grid smaller than the immutable reference grid and lets the
  // caller inspect it before allocating the spectral field.
  {
    const fs::path dynamic = root / "dynamic.ckpt";
    const TimeFreq tf = make_time_freq(sizes.nt_all);
    LoopState state;
    state.stage = 0;
    state.z = c::zsic / c::Ldifr;
    state.z_flag = state.z;
    state.Imax = 1.0;
    state.ne_peak = 2e-6;
    state.ne_dz_max = 100.0;
    state.radial.reference_n = sizes.nR_opt;
    state.radial.active_n = 12;
    state.radial.generation = 2;
    state.radial.stable_count = 3;
    state.radial.last_remesh_z_cm = c::zsic;
    AlignedArray<cplx> field(static_cast<std::size_t>(state.radial.active_n - 1) * tf.nqO), empty;
    for (std::size_t i = 0; i < field.size(); ++i) field[i] = cplx(static_cast<double>(i), -0.5);
    write_checkpoint(dynamic, sizes, state, field, empty);
    const CheckpointInfo info = inspect_checkpoint(dynamic);
    CHECK(info.version == 10);
    CHECK(info.active_nR_opt == state.radial.active_n);
    CHECK(info.state.radial.generation == 2);
    CHECK(info.state.ne_peak == state.ne_peak);
    CHECK(info.state.ne_dz_max == state.ne_dz_max);
    AlignedArray<cplx> loaded(field.size());
    const LoopState restored = read_checkpoint(dynamic, sizes, loaded, empty);
    CHECK(restored.radial.active_n == state.radial.active_n);
    CHECK(test::rel_err(loaded.data(), field.data(), field.size()) == 0.0);
  }

  // A version-9 adaptive-grid checkpoint is imported with no plasma-step state.
  {
    const fs::path legacy = root / "legacy-v9.ckpt";
    const TimeFreq tf = make_time_freq(sizes.nt_all);
    const int active = 12;
    AlignedArray<cplx> field(static_cast<std::size_t>(active - 1) * tf.nqO), loaded(field.size()), empty;
    for (std::size_t i = 0; i < field.size(); ++i) field[i] = cplx(0.5 * i, -1.0);
    LegacyHeaderV9 h{};
    std::memcpy(h.base.magic, "UPPECKPT", 8);
    h.base.version = 9;
    h.base.nt_all = sizes.nt_all;
    h.base.nR_first = sizes.nR_first;
    h.base.nR_opt = sizes.nR_opt;
    h.base.nR_THz = sizes.nR_THz;
    h.base.dc_profile = c::dc_profile;
    h.base.stage = 0;
    h.base.z = c::zsic / c::Ldifr;
    h.base.z_flag = h.base.z;
    h.base.Imax = 1.0;
    h.base.nO = field.size();
    h.base.focus = c::focus;
    h.base.zsic = c::zsic;
    h.base.energy = c::WW0;
    h.base.radius_cm = c::Rmax*c::a0;
    h.base.thz_start = -1;
    h.nR_reference = sizes.nR_opt;
    h.nR_active = active;
    std::uint64_t sum = legacy_hash(&h, sizeof h);
    sum = legacy_hash(field.data(), field.size()*sizeof(cplx), sum);
    std::ofstream out(legacy, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&h), sizeof h);
    out.write(reinterpret_cast<const char*>(field.data()), static_cast<std::streamsize>(field.size()*sizeof(cplx)));
    out.write(reinterpret_cast<const char*>(&sum), sizeof sum);
    out.close();
    const CheckpointInfo info = inspect_checkpoint(legacy);
    CHECK(info.version == 9);
    CHECK(info.active_nR_opt == active);
    CHECK(info.state.ne_peak == 0.0 && info.state.ne_dz_max == 0.0);
    const LoopState restored = read_checkpoint(legacy, sizes, loaded, empty);
    CHECK(restored.radial.reference_n == sizes.nR_opt && restored.radial.active_n == active);
    CHECK(test::rel_err(loaded.data(), field.data(), field.size()) == 0.0);
  }

  // A fixed-grid version-8 optical checkpoint from the previous package is imported without conversion.
  {
    const fs::path legacy = root / "legacy-v8.ckpt";
    const TimeFreq tf = make_time_freq(sizes.nt_all);
    AlignedArray<cplx> field(static_cast<std::size_t>(sizes.nR_opt - 1) * tf.nqO), loaded(field.size()), empty;
    for (std::size_t i = 0; i < field.size(); ++i) field[i] = cplx(0.25 * i, 1.0);
    LegacyHeader h{};
    std::memcpy(h.magic, "UPPECKPT", 8);
    h.version = 8;
    h.nt_all = sizes.nt_all;
    h.nR_first = sizes.nR_first;
    h.nR_opt = sizes.nR_opt;
    h.nR_THz = sizes.nR_THz;
    h.dc_profile = c::dc_profile;
    h.stage = 0;
    h.z = c::zsic / c::Ldifr;
    h.z_flag = h.z;
    h.Imax = 1.0;
    h.nO = field.size();
    h.focus = c::focus;
    h.zsic = c::zsic;
    h.energy = c::WW0;
    h.radius_cm = c::Rmax*c::a0;
    h.thz_start = -1;
    std::uint64_t sum = legacy_hash(&h, sizeof h);
    sum = legacy_hash(field.data(), field.size()*sizeof(cplx), sum);
    std::ofstream out(legacy, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&h), sizeof h);
    out.write(reinterpret_cast<const char*>(field.data()), static_cast<std::streamsize>(field.size()*sizeof(cplx)));
    out.write(reinterpret_cast<const char*>(&sum), sizeof sum);
    out.close();
    const CheckpointInfo info = inspect_checkpoint(legacy);
    CHECK(info.version == 8);
    CHECK(info.active_nR_opt == sizes.nR_opt);
    const LoopState restored = read_checkpoint(legacy, sizes, loaded, empty);
    CHECK(restored.radial.reference_n == sizes.nR_opt && restored.radial.active_n == sizes.nR_opt);
    CHECK(test::rel_err(loaded.data(), field.data(), field.size()) == 0.0);
  }

  fs::remove_all(root);
  return test::finish("test_checkpoint");
}
