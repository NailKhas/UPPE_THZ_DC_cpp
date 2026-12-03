#include "checkpoint.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

#include "output.hpp"

namespace uppe {

namespace {

namespace fs = std::filesystem;

constexpr char kMagic[8] = {'U', 'P', 'P', 'E', 'C', 'K', 'P', 'T'};
constexpr std::int32_t kVersion = 10;
constexpr std::int32_t kLegacyVersion8 = 8;
constexpr std::int32_t kLegacyVersion9 = 9;
constexpr std::uint64_t kHashSeed = 0xcbf29ce484222325ULL;

struct HeaderV8 {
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

struct HeaderV9 {
  HeaderV8 base;
  std::int32_t nR_reference, nR_active, radial_generation, radial_stable_count;
  std::int32_t radial_field_lost;
  std::int32_t reserved[3];
  double radial_last_remesh_z_cm, radial_previous_z_cm, radial_previous_field_radius_mm;
};

struct HeaderV10 {
  HeaderV9 base;
  double ne_peak, ne_dz_max;
};

// FNV-1a over 64-bit words: only detects truncated or damaged files.
std::uint64_t hash_bytes(const void* p, std::size_t n, std::uint64_t h) {
  constexpr std::uint64_t prime = 0x100000001b3ULL;
  const unsigned char* b = static_cast<const unsigned char*>(p);
  std::size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    std::uint64_t w;
    std::memcpy(&w, b + i, 8);
    h = (h ^ w) * prime;
  }
  for (; i < n; ++i) h = (h ^ b[i]) * prime;
  return h;
}

class BinaryFile {
 public:
  BinaryFile(const fs::path& p, bool write) : name_(path_string(p)) {
#if defined(_WIN32)
    fp_ = _wfopen(p.c_str(), write ? L"wb" : L"rb");
#else
    fp_ = std::fopen(p.c_str(), write ? "wb" : "rb");
#endif
    if (!fp_)
      throw std::runtime_error(std::string("cannot open checkpoint for ") + (write ? "writing: " : "reading: ") + name_);
  }
  ~BinaryFile() {
    if (fp_) std::fclose(fp_);
  }
  BinaryFile(const BinaryFile&) = delete;
  BinaryFile& operator=(const BinaryFile&) = delete;

  void write(const void* p, std::size_t n) {
    if (n && std::fwrite(p, 1, n, fp_) != n) throw std::runtime_error("checkpoint write failed: " + name_);
  }
  void read(void* p, std::size_t n) {
    if (n && std::fread(p, 1, n, fp_) != n) throw std::runtime_error("checkpoint is truncated: " + name_);
  }
  void seek(long offset) {
    if (std::fseek(fp_, offset, SEEK_SET) != 0) throw std::runtime_error("checkpoint seek failed: " + name_);
  }
  void close() {
    std::FILE* fp = fp_;
    fp_ = nullptr;
    if (std::fclose(fp) != 0) throw std::runtime_error("checkpoint close failed: " + name_);
  }

 private:
  std::FILE* fp_ = nullptr;
  std::string name_;
};

CheckpointInfo info_from_header(const HeaderV8& h, const HeaderV9* h9, const HeaderV10* h10,
                                const std::string& name) {
  if (std::memcmp(h.magic, kMagic, sizeof kMagic) != 0) throw std::runtime_error("not a checkpoint file: " + name);
  if (h.version != kLegacyVersion8 && h.version != kLegacyVersion9 && h.version != kVersion)
    throw std::runtime_error("unsupported checkpoint version in " + name);
  CheckpointInfo info;
  info.version = h.version;
  info.sizes.nt_all = h.nt_all;
  info.sizes.nR_first = h.nR_first;
  info.sizes.nR_opt = h.nR_opt;
  info.sizes.nR_THz = h.nR_THz;
  info.active_nR_opt = h9 ? h9->nR_active : h.nR_opt;
  info.nO = h.nO;
  info.nT = h.nT;
  LoopState& s = info.state;
  s.thz_start = h.thz_start;
  s.dc_z_ref = h.dc_z_ref;
  s.prev_z_cm = h.prev_z_cm;
  s.prev_de = h.prev_de;
  s.qe = h.qe;
  s.iz = h.iz;
  s.clamped_total = h.clamped_total;
  s.z = h.z;
  s.z_flag = h.z_flag;
  s.Imax = h.Imax;
  if (h10) {
    s.ne_peak = h10->ne_peak;
    s.ne_dz_max = h10->ne_dz_max;
  }
  s.stage = h.stage;
  s.kw_next = h.kw_next;
  s.kw_hash = h.kw_hash;
  s.radial.reference_n = h9 ? h9->nR_reference : h.nR_opt;
  s.radial.active_n = info.active_nR_opt;
  if (h9) {
    s.radial.generation = h9->radial_generation;
    s.radial.stable_count = h9->radial_stable_count;
    s.radial.field_lost = h9->radial_field_lost != 0;
    s.radial.last_remesh_z_cm = h9->radial_last_remesh_z_cm;
    s.radial.previous_z_cm = h9->radial_previous_z_cm;
    s.radial.previous_field_radius_mm = h9->radial_previous_field_radius_mm;
  }
  if (h.nt_all < 256 || h.nR_first < 3 || h.nR_opt < 3 || h.nR_THz < 3 ||
      s.radial.reference_n != h.nR_opt || info.active_nR_opt < 3 || info.active_nR_opt > h.nR_opt)
    throw std::runtime_error("checkpoint " + name + " has invalid grid sizes");
  if (h.stage != 0 && h.stage != 1) throw std::runtime_error("checkpoint " + name + " has a bad stage field");
  if (h.kw_next < 0) throw std::runtime_error("checkpoint " + name + " has a bad kw_THz index");
  if (h10 && (!(s.ne_peak >= 0.0) || !std::isfinite(s.ne_peak) ||
              !(s.ne_dz_max >= 0.0) || !std::isfinite(s.ne_dz_max)))
    throw std::runtime_error("checkpoint " + name + " has a bad plasma step state");
  return info;
}

CheckpointInfo read_info(BinaryFile& f, const std::string& name, HeaderV8* out8 = nullptr,
                         HeaderV9* out9 = nullptr, HeaderV10* out10 = nullptr) {
  HeaderV8 h8{};
  f.read(&h8, sizeof h8);
  if (std::memcmp(h8.magic, kMagic, sizeof kMagic) != 0) throw std::runtime_error("not a checkpoint file: " + name);
  if (h8.version == kLegacyVersion8) {
    if (out8) *out8 = h8;
    return info_from_header(h8, nullptr, nullptr, name);
  }
  if (h8.version != kLegacyVersion9 && h8.version != kVersion)
    throw std::runtime_error("unsupported checkpoint version in " + name);
  HeaderV9 h9{};
  h9.base = h8;
  f.read(reinterpret_cast<char*>(&h9) + sizeof h8, sizeof h9 - sizeof h8);
  if (h8.version == kLegacyVersion9) {
    if (out9) *out9 = h9;
    return info_from_header(h9.base, &h9, nullptr, name);
  }
  HeaderV10 h10{};
  h10.base = h9;
  f.read(reinterpret_cast<char*>(&h10) + sizeof h9, sizeof h10 - sizeof h9);
  if (out9) *out9 = h9;
  if (out10) *out10 = h10;
  return info_from_header(h10.base.base, &h10.base, &h10, name);
}

}  // namespace

CheckpointInfo inspect_checkpoint(const fs::path& file) {
  const std::string name = path_string(file);
  BinaryFile f(file, false);
  return read_info(f, name);
}

void write_checkpoint(const fs::path& file, const Sizes& sizes, const LoopState& state, const AlignedArray<cplx>& E_O,
                      const AlignedArray<cplx>& E_T) {
  HeaderV10 h{};
  HeaderV9& h9 = h.base;
  HeaderV8& b = h9.base;
  std::memcpy(b.magic, kMagic, sizeof kMagic);
  b.version = kVersion;
  b.nt_all = sizes.nt_all;
  b.nR_first = sizes.nR_first;
  b.nR_opt = sizes.nR_opt;
  b.nR_THz = sizes.nR_THz;
  b.dc_profile = c::dc_profile;
  b.stage = state.stage;
  b.iz = state.iz;
  b.clamped_total = state.clamped_total;
  b.z = state.z;
  b.z_flag = state.z_flag;
  b.Imax = state.Imax;
  b.nO = E_O.size();
  b.nT = E_T.size();
  b.focus = c::focus;
  b.zsic = c::zsic;
  b.energy = c::WW0;
  b.radius_cm = c::Rmax * c::a0;
  b.thz_start = state.thz_start;
  b.dc_z_ref = state.dc_z_ref;
  b.prev_z_cm = state.prev_z_cm;
  b.prev_de = state.prev_de;
  b.qe = state.qe;
  b.kw_next = state.kw_next;
  b.kw_hash = state.kw_hash;
  h9.nR_reference = state.radial.reference_n ? state.radial.reference_n : sizes.nR_opt;
  h9.nR_active = state.radial.active_n ? state.radial.active_n : sizes.nR_opt;
  h9.radial_generation = state.radial.generation;
  h9.radial_stable_count = state.radial.stable_count;
  h9.radial_field_lost = state.radial.field_lost ? 1 : 0;
  h9.radial_last_remesh_z_cm = state.radial.last_remesh_z_cm;
  h9.radial_previous_z_cm = state.radial.previous_z_cm;
  h9.radial_previous_field_radius_mm = state.radial.previous_field_radius_mm;
  h.ne_peak = state.ne_peak;
  h.ne_dz_max = state.ne_dz_max;

  const std::size_t bytesO = E_O.size() * sizeof(cplx);
  const std::size_t bytesT = E_T.size() * sizeof(cplx);
  std::uint64_t sum = hash_bytes(&h, sizeof h, kHashSeed);
  sum = hash_bytes(E_O.data(), bytesO, sum);
  sum = hash_bytes(E_T.data(), bytesT, sum);

  fs::path tmp = file;
  tmp += ".tmp";
  {
    BinaryFile f(tmp, true);
    f.write(&h, sizeof h);
    f.write(E_O.data(), bytesO);
    f.write(E_T.data(), bytesT);
    f.write(&sum, sizeof sum);
    f.close();
  }
  fs::rename(tmp, file);
}

LoopState read_checkpoint(const fs::path& file, const Sizes& sizes, AlignedArray<cplx>& E_O, AlignedArray<cplx>& E_T) {
  const std::string name = path_string(file);
  BinaryFile f(file, false);
  HeaderV8 h8{};
  HeaderV9 h9{};
  HeaderV10 h10{};
  const CheckpointInfo info = read_info(f, name, &h8, &h9, &h10);
  const HeaderV8& h = info.version == kLegacyVersion8 ? h8 :
                      info.version == kLegacyVersion9 ? h9.base : h10.base.base;
  if (h.nt_all != sizes.nt_all || h.nR_first != sizes.nR_first || h.nR_opt != sizes.nR_opt ||
      (h.nT && h.nR_THz != sizes.nR_THz) || h.nO != E_O.size() || h.nT != E_T.size())
    throw std::runtime_error("checkpoint " + name + " was written for other grid sizes");
  if (h.energy != c::WW0 || h.radius_cm != c::Rmax * c::a0 || h.focus != c::focus || h.zsic != c::zsic)
    throw std::runtime_error("checkpoint " + name + " was written for focus " + std::to_string(h.focus) +
                             " cm, zsic " + std::to_string(h.zsic) + " cm; this build has focus " +
                             std::to_string(c::focus) + " cm, zsic " + std::to_string(c::zsic) + " cm");
  if (h.dc_profile != c::dc_profile)
    throw std::runtime_error("checkpoint " + name + " was written for DC field profile " +
                             std::to_string(h.dc_profile) + "; this build has profile " +
                             std::to_string(c::dc_profile) +
                             " (UPPE_DC_PROFILE: 0 = CONST, 1 = SIGMOID_WINDOW, 2 = SUPERGAUSS, 3 = SINE, 4 = WINDOW)");

  const std::size_t bytesO = E_O.size() * sizeof(cplx);
  const std::size_t bytesT = E_T.size() * sizeof(cplx);
  f.read(E_O.data(), bytesO);
  f.read(E_T.data(), bytesT);
  std::uint64_t stored = 0;
  f.read(&stored, sizeof stored);
  f.close();

  std::uint64_t sum = info.version == kLegacyVersion8 ? hash_bytes(&h8, sizeof h8, kHashSeed) :
                      info.version == kLegacyVersion9 ? hash_bytes(&h9, sizeof h9, kHashSeed) :
                                                       hash_bytes(&h10, sizeof h10, kHashSeed);
  sum = hash_bytes(E_O.data(), bytesO, sum);
  sum = hash_bytes(E_T.data(), bytesT, sum);
  if (sum != stored) throw std::runtime_error("checkpoint " + name + " is damaged (checksum mismatch)");
  return info.state;
}

}  // namespace uppe
