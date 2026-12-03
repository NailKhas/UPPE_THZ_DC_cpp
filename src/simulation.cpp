#include "simulation.hpp"

#include <cstdio>
#include <fstream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "affinity.hpp"
#include "checkpoint.hpp"
#include "common.hpp"
#include "fft.hpp"
#include "first_step.hpp"
#include "grids.hpp"
#include "hankel.hpp"
#include "nonlinear.hpp"
#include "output.hpp"
#include "physics.hpp"
#include "propagation.hpp"
#include "radial_adaptation.hpp"

namespace uppe {

namespace {

namespace fs = std::filesystem;

void validate(const Sizes& s, const TimeFreq& tf) {
  if (s.nt_all < 256 || s.nt_all % 64 != 0) throw std::invalid_argument("nt_all must be a multiple of 64 (>= 256)");
  if (s.nR_opt < 3) throw std::invalid_argument("nR_opt must be >= 3");
  if (s.nR_first < s.nR_opt) throw std::invalid_argument("nR_first must be >= nR_opt (E = Ebuf(:,1:nR_opt-1))");
  if (s.nR_THz < s.nR_opt) throw std::invalid_argument("nR_THz must be >= nR_opt (JefThread fills k_THz(:,1:nR_opt-1))");
  if (tf.opt_lin_start < 0 || tf.opt_lin_start >= tf.nqO) throw std::invalid_argument("optical band is too narrow");
}

void create_output_dirs(const fs::path& out) {
  for (const char* d : {"IS", "Fl", "kw_THz", "Or", "Ne", "IO", "Front"}) fs::create_directories(out / "res" / d);
}

void validate_kw(const RunConfig& cfg) {
  const std::vector<double>& z = cfg.kw_z_cm;
  for (std::size_t k = 0; k < z.size(); ++k) {
    if (!cfg.thz_start_cm || !(z[k] >= *cfg.thz_start_cm))
      throw std::invalid_argument("kw_THz points must be >= " + std::to_string(cfg.thz_start_cm.value_or(0)) +
                                  " cm (no THz field before the THz stage)");
    if (k > 0 && !(z[k] > z[k - 1])) throw std::invalid_argument("kw_THz points must be strictly ascending");
  }
}

// kw_THz file name of the step at z_pos (= int(z*k0a0a0*1e2), as the snapshots).
fs::path kw_file(const fs::path& out, int z_pos, KwFormat format) {
  char name[32];
  std::snprintf(name, sizeof name, "Z%04d%s", z_pos, kw_extension(format));
  return out / "res" / "kw_THz" / name;
}

struct Snapshot {
  TextWriter is, fl, orr, ne, io;

  void close() {
    is.close();
    fl.close();
    orr.close();
    ne.close();
    io.close();
  }
};

std::unique_ptr<Snapshot> open_snapshot(const fs::path& out, int z_pos) {
  char name[32];
  std::snprintf(name, sizeof name, "Z%04d.dat", z_pos);
  const fs::path res = out / "res";
  auto s = std::make_unique<Snapshot>();
  s->is = TextWriter(res / "IS" / name);
  s->fl = TextWriter(res / "Fl" / name);
  s->orr = TextWriter(res / "Or" / name);
  s->ne = TextWriter(res / "Ne" / name);
  s->io = TextWriter(res / "IO" / name);
  return s;
}

void discard_snapshot(const fs::path& out, int z_pos, std::unique_ptr<Snapshot>& snapshot) {
  if (!snapshot) return;
  snapshot->close();
  snapshot.reset();
  char name[32];
  std::snprintf(name, sizeof name, "Z%04d.dat", z_pos);
  const fs::path res = out / "res";
  for (const char* dir : {"IS", "Fl", "Or", "Ne", "IO"}) {
    std::error_code ec;
    fs::remove(res / dir / name, ec);
  }
}

// FurThread with Dir = -1: Et(t,r) from the (w,r) spectrum.
void spectra_to_time(const cplx* W, int nr, int nq, double* Et, int nt, FftPool& pool) {
#pragma omp parallel for schedule(static)
  for (int i = 0; i < nr; ++i) {
    RealFFT& f = *pool[thread_id()];
    centered_backward(f, W + static_cast<std::size_t>(i) * nq, nq);
    std::memcpy(Et + static_cast<std::size_t>(i) * nt, f.time(), sizeof(double) * static_cast<std::size_t>(nt));
  }
}

// acc[q] = sum_i |A(q,i)|^2 * r1(i) * dr1(i), summed over i in increasing order.
void radial_power(const cplx* A, int nr, int nq, const RadialGrid& g, std::vector<double>& acc) {
  acc.assign(nq, 0.0);
  const int chunk = 256;
  const int nchunks = (nq + chunk - 1) / chunk;
#pragma omp parallel for schedule(static)
  for (int ci = 0; ci < nchunks; ++ci) {
    const int q0 = ci * chunk;
    const int q1 = std::min(nq, q0 + chunk);
    for (int i = 0; i < nr; ++i) {
      const cplx* row = A + static_cast<std::size_t>(i) * nq;
      const double r = g.r1[i];
      const double dr = g.dr1[i];
      for (int q = q0; q < q1; ++q) acc[q] += abs2(row[q]) * r * dr;
    }
  }
}

// Per radial point: sum over t of Et^2 and max over t of Et^2.
void row_stats(const double* Et, int nr, int nt, std::vector<double>& sumsq, std::vector<double>& maxsq) {
#pragma omp parallel for schedule(static)
  for (int i = 0; i < nr; ++i) {
    const double* row = Et + static_cast<std::size_t>(i) * nt;
    double s = 0.0;
    double m = 0.0;
    for (int t = 0; t < nt; ++t) {
      const double v = row[t] * row[t];
      s += v;
      m = std::max(m, v);
    }
    sumsq[i] = s;
    maxsq[i] = m;
  }
}

// Wall time of the parts of one z step, s.
struct PhaseTimes {
  double hnkT = 0.0;  // hankel_spectral with the THz matrix
  double hnkO = 0.0;  // hankel_spectral with the optical matrix
  double nl = 0.0;    // nonlinear_response, nonlinear_response_opt
  double fft = 0.0;   // spectra_to_time
  double lin = 0.0;   // linear_step, kdivkz, add_to
  double io = 0.0;    // snapshots and kw_THz
};

template <class F>
void timed(double& acc, F&& f) {
  const double t = omp_get_wtime();
  f();
  acc += omp_get_wtime() - t;
}

void add_to(cplx* E, const cplx* K, std::size_t n) {
  const long long nn = static_cast<long long>(n);
  const int chunk = 1 << 16;
  const int nchunks = static_cast<int>((nn + chunk - 1) / chunk);
#pragma omp parallel for schedule(static)
  for (int ci = 0; ci < nchunks; ++ci) {
    const std::size_t b = static_cast<std::size_t>(ci) * chunk;
    const std::size_t e = std::min(n, b + chunk);
    for (std::size_t j = b; j < e; ++j) E[j] += K[j];
  }
}

int planned_static_n(const fs::path& file, double begin_cm, double end_cm, int fallback, int reference_n) {
  if (file.empty()) return fallback;
  std::ifstream in(file);
  if (!in) throw std::runtime_error("cannot open radial plan " + path_string(file));
  std::string line;
  int planned = fallback;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream row(line);
    long long iz = 0;
    double z = 0.0, active_radius = 0.0, field_radius = 0.0, required_radius = 0.0;
    int active = 0, required = 0;
    if (!(row >> iz >> z >> active >> required >> active_radius >> field_radius >> required_radius)) continue;
    if (z >= begin_cm - 1e-9 && z <= end_cm + 1e-9) planned = std::max(planned, required);
  }
  return std::max(3, std::min(reference_n, planned));
}

void copy_radial_rows(const cplx* src, int src_rows, cplx* dst, int dst_rows, int nq) {
  const int rows = std::min(src_rows, dst_rows);
  const std::size_t count = static_cast<std::size_t>(rows) * nq;
#pragma omp parallel for schedule(static)
  for (long long i = 0; i < static_cast<long long>(count); ++i) dst[i] = src[i];
}

double relative_l2(const cplx* a, const cplx* b, std::size_t n) {
  double num = 0.0, den = 0.0;
#pragma omp parallel for reduction(+ : num, den) schedule(static)
  for (long long i = 0; i < static_cast<long long>(n); ++i) {
    num += abs2(a[i] - b[i]);
    den += abs2(a[i]);
  }
  return std::sqrt(num / std::max(den, 1e-300));
}

}  // namespace

RunStatus run_simulation(const RunConfig& cfg) {
  const double wall_start = omp_get_wtime();
  const Sizes& sz = cfg.sizes;
  const TimeFreq tf = make_time_freq(sz.nt_all);
  validate(sz, tf);
  validate_kw(cfg);
  const bool thz = cfg.thz_start_cm.has_value();
  if (!(cfg.z_max_cm && std::isfinite(*cfg.z_max_cm) && *cfg.z_max_cm > c::zsic))
    throw std::invalid_argument("specify a finite --z-max beyond the nonlinear start");
  if (!(cfg.max_dz_cm > 0 && std::isfinite(cfg.max_dz_cm))) throw std::invalid_argument("invalid --max-dz");
  if (cfg.ne_dz_max_cm2 && !(*cfg.ne_dz_max_cm2 > 0.0 && std::isfinite(*cfg.ne_dz_max_cm2)))
    throw std::invalid_argument("invalid --ne-dz-max");
  if (thz && !(*cfg.thz_start_cm >= c::zsic && *cfg.thz_start_cm < *cfg.z_max_cm))
    throw std::invalid_argument("THz start must be in [z0,z-max)");
  if (!cfg.seed_path.empty() && (!thz || !cfg.resume_path.empty()))
    throw std::invalid_argument("--optical-seed needs --thz-start and a fresh output directory");
  const std::uint64_t kw_hash = kw_schedule_hash(cfg.kw_z_cm, cfg.kw_format);
  const int nthreads = max_threads();
  const fs::path& out = cfg.out_dir;
  create_output_dirs(out);
  std::printf(" Nonlinear response rows: nl_eps = %g, nl_pad = %d\n", cfg.nl_eps, cfg.nl_pad);
  if (cfg.ne_dz_max_cm2)
    std::printf(" Plasma step cap: Ne_max*dz <= %.15g cm^-2 (using the previous completed step)\n",
                *cfg.ne_dz_max_cm2);
  // A resumed run continues the scalar files and does not rewrite what the first run already wrote.
  const bool resume = !cfg.resume_path.empty();
  const bool seed = !cfg.seed_path.empty();
  CheckpointInfo checkpoint_info;
  if (resume || seed) checkpoint_info = inspect_checkpoint(seed ? cfg.seed_path : cfg.resume_path);
  const int referenceNO = sz.nR_opt;
  int activeNO = resume || seed ? checkpoint_info.active_nR_opt : referenceNO;
  if (activeNO < 3 || activeNO > referenceNO) throw std::invalid_argument("invalid active optical radial grid");
  if (!(cfg.radial.min_radius_mm > 0.0 && cfg.radial.max_radius_mm >= cfg.radial.min_radius_mm &&
        cfg.radial.max_radius_mm <= c::Rmax*c::a0*10.0*(1.0+1e-12)))
    throw std::invalid_argument("invalid adaptive radial radii");
  std::printf(" Optical radial grid: reference nR = %d, active nR = %d, adaptive = %s\n", referenceNO, activeNO,
              cfg.radial.enabled && !thz ? "on" : "off/frozen");

  // InitConsts
  Physics ph = make_physics();
  load_ionization_tables(ph, cfg.data_dir);
  // PARALLEL.f90 calls write_params before PrepareKZ_opt, so ng = 0 and Ldisp = Infinity are reported.


  const int ntO = tf.ntO;
  const int nqO = tf.nqO;
  const int nqT = tf.nqT;
  int nrO = activeNO - 1;
  const int nrT = sz.nR_THz - 1;
  std::size_t nO = static_cast<std::size_t>(nrO) * nqO;
  const std::size_t nT = thz ? static_cast<std::size_t>(nrT) * nqT : 0;

  // PrepareHankel (roots) and the frequency part of PrepareKZ_opt
  const std::vector<double> roots =
      bessel_j0_roots(std::max({sz.nR_first, referenceNO, thz ? sz.nR_THz : 0}));
  const Band bandO = make_band(ntO, tf.dw, tf.wmin);
  const Dispersion disp = compute_dispersion(bandO, tf);

  if (!resume) {
    write_params(ph, disp.ng, disp.d2kdw2, nthreads, sz, tf, out, cfg.kw_z_cm, cfg.kw_format);
    TextWriter meta(out / "res" / "grid.txt");
    meta.text("z0_cm z_end_cm thz_start_cm(-1=off) nRfirst nRopt(reference) nRopt(active) nRthz ntOpt ntThz Ropt_ref_mm Ropt_active_mm Rthz_mm max_dz_cm").nl();
    meta.d(c::zsic).d(*cfg.z_max_cm).d(cfg.thz_start_cm.value_or(-1)).i(sz.nR_first).i(sz.nR_opt)
        .i(activeNO).i(thz ? sz.nR_THz : 0).i(ntO).i(thz ? tf.ntT : 0).d(c::a0*c::Rmax*10)
        .d(radial_radius_mm(roots, activeNO, referenceNO, c::a0*c::Rmax*10))
        .d(thz ? c::a0*c::Rmax*10*roots[sz.nR_THz-1]/roots[sz.nR_opt-1] : 0).d(cfg.max_dz_cm).nl();
  }
  TextWriter plasma(out / "res" / "Plasma.dat", resume);
  TextWriter ion_front(out / "res" / "IonFront.dat", resume);
  TextWriter fImax(out / "res" / "Imax.dat", resume);
  TextWriter fNemax(out / "res" / "Nemax.dat", resume);
  TextWriter fEnergy(out / "res" / "Energy.dat", resume);
  TextWriter fDen(out / "res" / "Den.dat", resume);
  TextWriter fDC(out / "res" / "DC.dat", resume);  // THz stage: z, DC of the first and of the second RK stage, kV/cm
  TextWriter fSnaps(out / "res" / "snapshots.txt", resume);  // z_pos of every completed snapshot
  const bool radial_existed = fs::exists(out / "res" / "radial.dat");
  TextWriter fRadial(out / "res" / "radial.dat", resume);
  if (!radial_existed)
    fRadial.text("# iz z_cm active_n required_n active_radius_mm field_radius_mm required_radius_mm guard_mm angular_walk_mm empirical_walk_mm tail_fraction edge_fraction action generation field_lost").nl();

  const double k0a0a0 = c::k0 * c::a0 * c::a0;
  // The optical stage runs while z < z_opt_end (do while (z.lt.71.0/(k0*a0*a0)) in PARALLEL.f90).
  const double z_opt_end = cfg.thz_start_cm.value_or(std::numeric_limits<double>::infinity()) / k0a0a0;

  AlignedArray<cplx> E_O(nO);   // E(w,kr)
  AlignedArray<cplx> E_T(nT);   // E_THz(w,kr)
  double dz = c::zsic / c::Ldifr;
  double z = 0.0;
  double z_flag = 0.0;
  double Imax = 0.0;
  double ne_peak = 0.0;  // max(Ne/N0) from the previous completed first RK stage
  long long iz = 0;
  long long clamped_total = 0;
  std::size_t kw_next = 0;  // index of the next kw_THz target in cfg.kw_z_cm
  double prev_z_cm = c::zsic, prev_de = 0, qe = 0;
  RadialAdaptationState radial_state;
  radial_state.reference_n = referenceNO;
  radial_state.active_n = activeNO;
  radial_state.last_remesh_z_cm = c::zsic;
  if (resume || seed) {
    AlignedArray<cplx> empty;
    const LoopState st = read_checkpoint(seed ? cfg.seed_path : cfg.resume_path, sz, E_O, seed ? empty : E_T);
    if (seed && (st.thz_start != -1 || std::abs(st.z*c::Ldifr - *cfg.thz_start_cm) > 1e-8))
      throw std::runtime_error("optical seed must end exactly at --thz-start");
    if (resume && st.thz_start != cfg.thz_start_cm.value_or(-1))
      throw std::runtime_error("checkpoint THz start differs");
    if (resume && st.dc_z_ref != c::dc_sz_z0)
      throw std::runtime_error("checkpoint DC sine phase (--dc-z-ref) differs");
    if (resume && checkpoint_info.version >= 10 &&
        st.ne_dz_max != cfg.ne_dz_max_cm2.value_or(0.0))
      throw std::runtime_error("checkpoint plasma step cap (--ne-dz-max) differs");
    prev_z_cm = st.prev_z_cm;
    prev_de = st.prev_de;
    qe = st.qe;
    radial_state = st.radial;
    if (!radial_state.reference_n) radial_state.reference_n = referenceNO;
    if (!radial_state.active_n) radial_state.active_n = activeNO;
    iz = st.iz;
    clamped_total = st.clamped_total;
    z = seed ? z_opt_end : st.z;
    // Keep the survey's next-snapshot plane so a seeded THz run has the same cadence as a continuous run.
    z_flag = st.z_flag;
    Imax = st.Imax;
    ne_peak = st.ne_peak;
    if (!seed && st.stage != (z < z_opt_end ? 0 : 1))
      throw std::runtime_error("checkpoint " + path_string(cfg.resume_path) + ": stage " + std::to_string(st.stage) +
                               " does not match z = " + std::to_string(z * c::Ldifr) + " cm");
    if (!seed && st.kw_hash != kw_hash)
      throw std::runtime_error("checkpoint " + path_string(cfg.resume_path) +
                               " was written with other kw_THz points or format (--kw-z, --kw-format)");
    if (st.kw_next < 0 || static_cast<std::size_t>(st.kw_next) > cfg.kw_z_cm.size())
      throw std::runtime_error("checkpoint " + path_string(cfg.resume_path) + " has a bad kw_THz index");
    kw_next = static_cast<std::size_t>(st.kw_next);
    std::printf(" --- Resumed from %s at step %lld, z = %.15g cm (%s stage) ---\n",
                path_string(seed ? cfg.seed_path : cfg.resume_path).c_str(), iz, z * c::Ldifr, st.stage == 0 ? "optical" : "THz");
    std::fflush(stdout);
  } else {
    std::printf(" --- Incoming ---\n");
    std::fflush(stdout);
    {
      const RadialGrid g1 = make_radial(roots, sz.nR_first, sz.nR_opt, RadialKind::First);
      const HankelMatrix H1 = make_hankel(roots, sz.nR_first);
      first_step(tf, bandO, g1, H1, disp.vg, dz, nrO, E_O.data(), out);
    }
    z = z + dz;
    z_flag = c::snap_start / k0a0a0;
    Imax = sq(c::a00 / c::a0);
  }

  // Prepare_R_opt and the second PrepareKZ_opt
  RadialGrid gO = make_adaptive_optical_radial(roots, activeNO, referenceNO);
  if (!resume) write_radial_files(out, gO, "rO1_um.dat", "rO1.dat", "krO1.dat");
  HankelMatrix HO = make_hankel(roots, activeNO);
  Propagator PO = make_propagator(bandO, gO, disp.vg, c::omega_max);
  if (!resume) {
    write_band_files(out, bandO, PO, BandKind::Optical);
    write_collision_file(out, tf);
  }

  AlignedArray<cplx> W_O(nO);   // Et before FurThread: E(w,r)
  AlignedArray<cplx> K_O(nO);   // k(w,kr)
  AlignedArray<cplx> Kr_O(nO);  // k(w,r) from JefThread

  if (!resume && !seed) {
    // E = Ebuf(:,1:nR-1); call ParallelThis(HnkThread,E)
    hankel_spectral(HO, HankelInput{E_O.data(), nullptr, 0.0, nrO}, W_O.data(), nrO, nqO, nullptr, nullptr);
    std::swap(E_O, W_O);
    std::printf(" E(w,kr) is obtained on new grid\n");
  }

  // PrepareKZ
  const RadialGrid gT = thz ? make_radial(roots, sz.nR_THz, referenceNO, RadialKind::THz) : RadialGrid{};
  if (thz && !resume) write_radial_files(out, gT, "r1T_um.dat", "r1T.dat", "krT.dat");
  const HankelMatrix HT = thz ? make_hankel(roots, sz.nR_THz) : HankelMatrix{};
  const Band bandT = make_band(tf.ntT, tf.dw_THz, tf.wmin_THz);
  const Propagator PT = thz ? make_propagator(bandT, gT, disp.vg, c::omega_max_THz) : Propagator{};
  if (thz && !resume) write_band_files(out, bandT, PT, BandKind::THz);
  if (thz) {
    const double matrix_gb = static_cast<double>(nrT) * nrT * sizeof(double) / 1e9;
    const double fields_gb = static_cast<double>(nT) * sizeof(cplx) * 3 / 1e9;
    std::printf(" Static THz grid: nR = %d, radius %.3f mm, Hankel %.2f GB, three spectral fields %.2f GB\n",
                sz.nR_THz, c::a0*c::Rmax*10*roots[sz.nR_THz-1]/roots[referenceNO-1], matrix_gb, fields_gb);
  }

  AlignedArray<cplx> K_T(nT);   // k_THz(w,kr)
  AlignedArray<cplx> B_T(nT);   // Ebuf(w,r); rows >= R_nl are valid only in the first RK stage of snapshot steps
  AlignedArray<cplx> Kr_T(thz ? static_cast<std::size_t>(nrO) * nqT : 0);  // k_THz(w,r) from JefThread
  AlignedArray<double> Et_O(static_cast<std::size_t>(nrO) * ntO);  // Et(t,r)
  std::vector<double> neMax(nrO, 0.0), Fl(nrO, 0.0), sumsq(nrO, 0.0), maxsq(nrO, 0.0), intSp;
  FftPool fftO = make_fft_pool(ntO, nthreads);
  std::unique_ptr<NonlinearWorkspace> nlws;
  if (thz) nlws = std::make_unique<NonlinearWorkspace>(tf, nthreads);
  NonlinearOptWorkspace nlwsO(tf, nthreads);

  NonlinearInputs nl;
  nl.tf = &tf;
  nl.ph = &ph;
  nl.thz_r = B_T.data();
  nl.et = Et_O.data();
  nl.nr = nrO;
  nl.k_opt = Kr_O.data();
  nl.k_thz = Kr_T.data();
  nl.ne_max = neMax.data();

  auto count_clamped = [&](long long cnt) {
    if (cnt > 0 && clamped_total == 0)
      std::printf(" WARNING: I0*|E|^2 >= 1e15 W/cm^2 is beyond the N2.dat/O2.dat tables; "
                  "the last table entry is used (the Fortran code reads past the array)\n");
    clamped_total += cnt;
  };

  std::vector<double> radial_weight(nrO);
  for (int i = 0; i < nrO; ++i)
    radial_weight[i] = 2*c::pi*c::N0*c::a0*c::a0*gO.r1[i]*gO.dr1[i];
  nl.radial_weight = radial_weight.data();
  std::vector<std::vector<double>> front(nthreads, std::vector<double>(ntO));
  PhaseTimes pt;
  // Rows of the nonlinear response (R_nl), set from the full optical diagnostics of each step: farther
  // out the field is too weak for the response to matter, and k(w,r), k_THz(w,r) there are taken as 0.
  int nrNl = nrO;
  // Spectral rows that are zero in E(w,kr), E_THz(w,kr) and K(w,kr) are skipped by the Hankel transforms.
  const int* hcO = PO.hcut.data();
  const int* hcT = PT.hcut.data();

  auto refresh_radial_bindings = [&]() {
    radial_weight.resize(nrO);
    for (int i = 0; i < nrO; ++i)
      radial_weight[i] = 2*c::pi*c::N0*c::a0*c::a0*gO.r1[i]*gO.dr1[i];
    nl.radial_weight = radial_weight.data();
    nl.et = Et_O.data();
    nl.nr = nrO;
    nl.k_opt = Kr_O.data();
    nl.k_thz = Kr_T.data();
    nl.ne_max = neMax.data();
    hcO = PO.hcut.data();
  };

  auto write_radial_generation = [&]() {
    char um[48], rr[48], kr[48];
    std::snprintf(um, sizeof um, "rO_g%03d_um.dat", radial_state.generation);
    std::snprintf(rr, sizeof rr, "rO_g%03d.dat", radial_state.generation);
    std::snprintf(kr, sizeof kr, "krO_g%03d.dat", radial_state.generation);
    write_radial_files(out, gO, um, rr, kr);
  };

  auto remesh_optical = [&](int target_n, double z_cm) {
    if (target_n == activeNO) return;
    if (target_n < 3 || target_n > referenceNO) throw std::runtime_error("invalid adaptive optical nR");
    const int old_nr = nrO;
    AlignedArray<cplx> physical_old = std::move(W_O);

    E_O.release();
    K_O.release();
    Kr_O.release();
    Et_O.release();
    if (thz) Kr_T.release();
    HO = HankelMatrix{};
    PO = Propagator{};

    activeNO = target_n;
    nrO = activeNO - 1;
    nO = static_cast<std::size_t>(nrO) * nqO;
    gO = make_adaptive_optical_radial(roots, activeNO, referenceNO);
    HO = make_hankel(roots, activeNO);
    PO = make_propagator(bandO, gO, disp.vg, c::omega_max);

    AlignedArray<cplx> physical_expected(nO);
    copy_radial_rows(physical_old.data(), old_nr, physical_expected.data(), nrO, nqO);
    E_O.resize(nO);
    timed(pt.hnkO, [&] {
      hankel_spectral(HO, HankelInput{physical_expected.data(), nullptr, 0.0, nrO}, E_O.data(), nrO, nqO,
                      nullptr, nullptr);
    });
    W_O.resize(nO);
    timed(pt.hnkO, [&] {
      hankel_spectral(HO, HankelInput{E_O.data(), nullptr, 0.0, nrO}, W_O.data(), nrO, nqO, nullptr, nullptr);
    });
    const double l2 = relative_l2(physical_expected.data(), W_O.data(), nO);
    if (!(l2 <= 3e-6))
      throw std::runtime_error("adaptive radial remesh failed complex-field check: relative L2 = " +
                               std::to_string(l2));

    K_O.resize(nO);
    Kr_O.resize(nO);
    Et_O.resize(static_cast<std::size_t>(nrO) * ntO);
    if (thz) Kr_T.resize(static_cast<std::size_t>(nrO) * nqT);
    neMax.assign(nrO, 0.0);
    Fl.assign(nrO, 0.0);
    sumsq.assign(nrO, 0.0);
    maxsq.assign(nrO, 0.0);
    radial_state.active_n = activeNO;
    radial_state.generation += 1;
    radial_state.stable_count = 0;
    radial_state.last_remesh_z_cm = z_cm;
    refresh_radial_bindings();
    write_radial_generation();
    std::printf(" Adaptive radial remesh: nR %d -> %d, radius %.6g mm, complex L2 %.3g\n",
                old_nr + 1, activeNO,
                radial_radius_mm(roots, activeNO, referenceNO, c::a0*c::Rmax*10), l2);
  };

  refresh_radial_bindings();

  // A THz run freezes one optical grid. If an optical-survey radial plan is supplied, use the largest
  // required grid in the selected interval and remesh the complex seed once before starting the THz field.
  if (thz && seed && !cfg.radial_plan_path.empty()) {
    const int static_n = planned_static_n(cfg.radial_plan_path, *cfg.thz_start_cm, *cfg.z_max_cm,
                                          activeNO, referenceNO);
    if (static_n != activeNO) {
      timed(pt.hnkO, [&] {
        hankel_spectral(HO, HankelInput{E_O.data(), nullptr, 0.0, nrO}, W_O.data(), nrO, nqO, hcO, nullptr);
      });
      remesh_optical(static_n, *cfg.thz_start_cm);
    }
  }

  // JefThread_THz; z_stage (in units of Ldifr) is where this RK stage samples the external field.
  auto run_nonlinear = [&](double step, double z_stage, int rk_stage) {
    nl.dz = step;
    nl.rk_stage = rk_stage;
    nl.dc = dc_field(ph, z_stage * c::Ldifr);
    nl.nr = nrNl;
    timed(pt.nl, [&] { count_clamped(nonlinear_response(nl, *nlws)); });
  };

  // JefThread: the optical stage has no DC field (DC_Field = 0d0 before the loop in PARALLEL.f90).
  auto run_nonlinear_opt = [&](double step) {
    nl.dz = step;
    nl.dc = 0.0;
    nl.nr = nrNl;
    timed(pt.nl, [&] { count_clamped(nonlinear_response_opt(nl, nlwsO)); });
  };

  // HnkThread(k), KdivKZ_opt
  auto to_kr_and_divide_opt = [&]() {
    timed(pt.hnkO, [&] {
      hankel_spectral(HO, HankelInput{Kr_O.data(), nullptr, 0.0, nrNl}, K_O.data(), nrO, nqO, nullptr, hcO);
    });
    timed(pt.lin, [&] { kdivkz(K_O.data(), PO, gO, bandO); });
  };

  // HnkThread(k), HnkThread(k_THz), KdivKZ
  auto to_kr_and_divide = [&]() {
    timed(pt.hnkO, [&] {
      hankel_spectral(HO, HankelInput{Kr_O.data(), nullptr, 0.0, nrNl}, K_O.data(), nrO, nqO, nullptr, hcO);
    });
    timed(pt.hnkT, [&] {
      hankel_spectral(HT, HankelInput{Kr_T.data(), nullptr, 0.0, nrNl}, K_T.data(), nrT, nqT, nullptr, hcT);
    });
    timed(pt.lin, [&] {
      kdivkz(K_T.data(), PT, gT, bandT);
      kdivkz(K_O.data(), PO, gO, bandO);
    });
  };

  // Et = E; HnkThread(E, Et); FurThread(Et, Dir=-1), with the optical rows of IS and IO, Fl, Or,
  // Imax and Energy, on all rows. Both stages do the same; nrNl is set from the result.
  auto optical_diagnostics = [&](Snapshot* snap) {
    timed(pt.hnkO, [&] {
      hankel_spectral(HO, HankelInput{E_O.data(), nullptr, 0.0, nrO}, W_O.data(), nrO, nqO, hcO, nullptr);
    });
    if (snap) {
      timed(pt.io, [&] {
        radial_power(W_O.data(), nrO, nqO, gO, intSp);
        for (int p = tf.opt_lin_start; p < nqO; ++p) {
          const int itt = nqO + p;
          snap->is.f(bandO.fr[itt]).d(2.0 * intSp[p]).nl();
          snap->io.f(bandO.fr[itt]).d(W_O[p].real()).d(W_O[p].imag()).nl();
        }
      });
    }

    timed(pt.fft, [&] { spectra_to_time(W_O.data(), nrO, nqO, Et_O.data(), ntO, fftO); });

    row_stats(Et_O.data(), nrO, ntO, sumsq, maxsq);
    for (int i = 0; i < nrO; ++i) {
      Fl[i] = tf.dt * sumsq[i];
      if (snap) snap->fl.d(gO.r1[i]).d(Fl[i]).nl();
    }
    if (snap) {
      timed(pt.io, [&] {
        for (int t = 0; t < ntO; ++t) snap->orr.d((t * tf.dt + tf.tmin) * c::t0 * 1e15).d(Et_O[t]).d(0.0).nl();
      });
    }

    const double ImaxO = maxsq[0];
    Imax = 0.0;
    for (int i = 0; i < nrO; ++i) Imax = std::max(Imax, maxsq[i]);
    std::printf(" %14.7g Imax = %.15g\n", static_cast<double>(static_cast<float>(z * c::Ldifr)), Imax);
    fImax.d(z * c::Ldifr).d(Imax).d(ImaxO).nl();
    fImax.flush();

    double flsum = 0.0;
    for (int i = 0; i < nrO; ++i) flsum += Fl[i] * gO.r1[i] * gO.dr1[i];
    const double Energy = 2.0 * c::pi * flsum;
    std::printf(" %14.7g Energy = %.15g\n", static_cast<double>(static_cast<float>(z * c::Ldifr)), Energy);
    fEnergy.d(z * c::Ldifr).d(Energy).nl();
    fEnergy.flush();

    nrNl = nonlinear_rows(maxsq, Imax, cfg.nl_eps, ph.I0, cfg.nl_pad);
  };

  auto recompute_after_remesh = [&]() {
    timed(pt.fft, [&] { spectra_to_time(W_O.data(), nrO, nqO, Et_O.data(), ntO, fftO); });
    row_stats(Et_O.data(), nrO, ntO, sumsq, maxsq);
    Imax = 0.0;
    for (int i = 0; i < nrO; ++i) {
      Fl[i] = tf.dt * sumsq[i];
      Imax = std::max(Imax, maxsq[i]);
    }
    nrNl = nonlinear_rows(maxsq, Imax, cfg.nl_eps, ph.I0, cfg.nl_pad);
  };

  auto adapt_optical_grid = [&](bool allow_shrink, std::unique_ptr<Snapshot>& pending_snapshot,
                                 int pending_z_pos) -> bool {
    const RadialObservation observation =
        observe_radial_field(gO, maxsq, Fl, Imax, E_O.data(), nrO, nqO, bandO, cfg.radial);
    RadialDecision decision =
        decide_radial_grid(roots, c::a0*c::Rmax*10, z*c::Ldifr, dz*c::Ldifr, observation,
                           cfg.radial, radial_state);
    if (!allow_shrink && decision.action == RadialAction::Shrink) {
      decision.action = RadialAction::Hold;
      decision.target_n = activeNO;
    }
    // A snapshot mixes optical diagnostics from before the RK step with plasma diagnostics produced
    // during it. Growth cannot be delayed safely, so discard this one snapshot before changing its grid.
    if (!allow_shrink && decision.action == RadialAction::Grow)
      discard_snapshot(out, pending_z_pos, pending_snapshot);
    fRadial.i(iz).d(z*c::Ldifr).i(activeNO).i(decision.required_n).d(decision.active_radius_mm)
        .d(observation.field_radius_mm).d(decision.required_radius_mm).d(decision.guard_mm)
        .d(decision.angular_walk_mm).d(decision.empirical_walk_mm).d(observation.tail_fraction)
        .d(observation.edge_fraction).i(static_cast<int>(decision.action)).i(radial_state.generation)
        .i(radial_state.field_lost ? 1 : 0).nl();
    fRadial.flush();
    if (decision.action == RadialAction::FieldLost) {
      std::printf(" ERROR: optical field reached the maximum radial boundary at z = %.15g cm; stopping safely\n",
                  z*c::Ldifr);
      return false;
    }
    if (decision.action == RadialAction::Shrink || decision.action == RadialAction::Grow) {
      remesh_optical(decision.target_n, z*c::Ldifr);
      recompute_after_remesh();
    }
    return true;
  };

  // Nemax and Den after the first RK stage, Ne(r) into the snapshot, which is then closed.
  auto plasma_diagnostics = [&](std::unique_ptr<Snapshot>& snap, int z_pos, double dc_kV) {
    double Nemax = 0.0;
    for (int i = 0; i < nrO; ++i) Nemax = std::max(Nemax, neMax[i]);
    ne_peak = Nemax;
    std::printf(" %14.7g Ne_max = %.15g\n", static_cast<double>(static_cast<float>(z * c::Ldifr)), Nemax);
    fNemax.d(z * c::Ldifr).d(Nemax).nl();
    fNemax.flush();
    // Den = sum (Ne/N0)*(r/a0)*d(r/a0) over the optical nodes, without 2*pi.
    double Den = 0.0;
    for (int i = 0; i < nrO; ++i) Den += neMax[i] * gO.r1[i] * gO.dr1[i];
    std::printf(" %14.7g Den = %.15g\n", static_cast<double>(static_cast<float>(z * c::Ldifr)), Den);
    fDen.d(z * c::Ldifr).d(Den).nl();
    fDen.flush();
    const double de = Den * 2*c::pi*c::N0*c::a0*c::a0;
    const double z_cm = z*c::Ldifr;
    qe += 0.5*(prev_de+de)*(z_cm-prev_z_cm);
    prev_z_cm = z_cm;
    prev_de = de;
    plasma.d(z_cm).d(de).d(qe).d(Nemax*c::N0).d(Imax*ph.I0).nl();
    plasma.flush();
    if (nl.front) {
      for (int tid = 1; tid < nthreads; ++tid)
        for (int t = 0; t < ntO; ++t) front[0][t] += front[tid][t];
      auto peak = std::max_element(front[0].begin(), front[0].end());
      const double dt_fs = tf.dt*c::t0*1e15;
      if (*peak > 0)
        ion_front.d(z_cm).d((tf.tmin + (peak-front[0].begin()-0.5)*tf.dt)*c::t0*1e15).d(*peak/dt_fs).nl();
      if (snap) {
        char name[32];
        std::snprintf(name, sizeof name, "Z%04d.dat", z_pos);
        TextWriter profile(out / "res" / "Front" / name);
        for (int t = 1; t < ntO; ++t)
          profile.d((tf.tmin+(t-0.5)*tf.dt)*c::t0*1e15).d(front[0][t]/dt_fs).nl();
      }
      nl.front = nullptr;
    }
    std::printf(" %14.7g DC = %.15g kV/cm\n", static_cast<double>(static_cast<float>(z * c::Ldifr)), dc_kV);
    std::printf(" ----------------------------------------------------------- \n");

    if (snap) {
      for (int i = 0; i < nrO; ++i) snap->ne.d(gO.r1[i]).d(neMax[i]).nl();
      snap->close();
      snap.reset();
      fSnaps.i(z_pos).nl();
      fSnaps.flush();
    }
  };

  RunStatus status = RunStatus::Stopped;
  double max_step_time = 0.0;
  // After every z step of either stage: true when the run has to stop (status Finished at z_max).
  auto end_of_step = [&](double wall0) -> bool {
    const double step_time = omp_get_wtime() - wall0;
    std::printf(" phases hnkT %.3f hnkO %.3f nl %.3f fft %.3f lin %.3f io %.3f R_nl %d\n", pt.hnkT, pt.hnkO, pt.nl,
                pt.fft, pt.lin, pt.io, nrNl);
    std::printf(" step time %.3f s\n", step_time);
    if (const int fixed = check_affinity()) std::printf(" WARNING: thread binding restored for %d threads\n", fixed);
    std::fflush(stdout);
    max_step_time = std::max(max_step_time, step_time);

    if (z >= *cfg.z_max_cm / c::Ldifr) {
      status = RunStatus::Finished;
      return true;
    }
    if (cfg.max_steps >= 0 && iz >= cfg.max_steps) return true;
    // The next step may be a snapshot step, which is slower than the slowest one seen so far.
    if (cfg.wall_limit_s && omp_get_wtime() - wall_start + 1.5 * max_step_time > *cfg.wall_limit_s) {
      std::printf(" Wall-clock limit is near, stopping\n");
      return true;
    }
    if (cfg.min_free_bytes) {
      std::error_code ec;
      const fs::space_info si = fs::space(out, ec);
      if (!ec && static_cast<double>(si.available) < *cfg.min_free_bytes) {
        std::printf(" Free disk space is %.2f GB, stopping\n", static_cast<double>(si.available) / 1e9);
        return true;
      }
    }
    if (cfg.stop_flag && *cfg.stop_flag) {
      std::printf(" Stop requested by a signal\n");
      return true;
    }
    return false;
  };

  bool stopped = false;

  auto next_dz = [&]() {
    double step_cm = std::min(static_cast<double>(0.02f)*c::focus/Imax, cfg.max_dz_cm);
    if (cfg.ne_dz_max_cm2 && ne_peak > 0.0)
      step_cm = std::min(step_cm, *cfg.ne_dz_max_cm2/(ne_peak*c::N0));
    return step_cm/c::Ldifr;
  };

  auto output_size = [](const fs::path& path) {
    std::error_code ec;
    const std::uintmax_t size = fs::file_size(path, ec);
    return ec ? std::uintmax_t{0} : size;
  };
  auto rollback_unaccepted_diagnostics = [&](std::uintmax_t imax_size, std::uintmax_t energy_size,
                                              double previous_z_flag, std::unique_ptr<Snapshot>& snap,
                                              int z_pos) {
    // The guard runs after the field diagnostics. Remove those unaccepted records so resume can
    // recompute the same z plane without duplicate scalars or a half-written snapshot.
    fImax.close();
    fEnergy.close();
    std::error_code ec;
    fs::resize_file(out / "res" / "Imax.dat", imax_size, ec);
    ec.clear();
    fs::resize_file(out / "res" / "Energy.dat", energy_size, ec);
    discard_snapshot(out, z_pos, snap);
    z_flag = previous_z_flag;
  };

  // Optical stage: the optical field alone, JefThread, KdivKZ_opt and LinThread_opt.
  if (z < z_opt_end) std::printf(" --- Optical stage up to %g cm ---\n", cfg.thz_start_cm.value_or(*cfg.z_max_cm));
  while (!stopped && z < z_opt_end) {
    const double wall0 = omp_get_wtime();
    pt = PhaseTimes{};
    dz = next_dz();
    const double stop_z = z < z_opt_end ? std::min(z_opt_end, *cfg.z_max_cm / c::Ldifr) : *cfg.z_max_cm / c::Ldifr;
    dz = std::min(dz, stop_z-z);
    std::printf(" Step %lld\n", iz);

    const std::uintmax_t imax_size = output_size(out / "res" / "Imax.dat");
    const std::uintmax_t energy_size = output_size(out / "res" / "Energy.dat");
    const double previous_z_flag = z_flag;
    std::unique_ptr<Snapshot> snap;
    int z_pos = 0;
    std::fill(Fl.begin(), Fl.end(), 0.0);
    if (z >= z_flag) {
      z_flag = z_flag + (z < c::snap_dense_begin / k0a0a0 ? c::snap_sparse : c::snap_opt_dense) / k0a0a0;
      z_pos = static_cast<int>(z * k0a0a0 * 1e2);
      timed(pt.io, [&] {
        snap = open_snapshot(out, z_pos);
        // No THz field yet: its rows of IS and IO are zeros.
        for (int q = 1; thz && q < nqT; ++q) {
          const float fr = bandT.fr[nqT + q];
          snap->is.f(fr).d(0.0).nl();
          snap->io.f(fr).d(0.0).nl();
        }
      });
    }

    optical_diagnostics(snap.get());
    if (cfg.radial.enabled && !thz && !adapt_optical_grid(!snap, snap, z_pos)) {
      rollback_unaccepted_diagnostics(imax_size, energy_size, previous_z_flag, snap, z_pos);
      stopped = true;
      status = RunStatus::Stopped;
      break;
    }

    // First RK stage
    for (auto& row : front) std::fill(row.begin(), row.end(), 0.0);
    nl.front = &front;
    run_nonlinear_opt(dz);
    timed(pt.io, [&] { plasma_diagnostics(snap, z_pos, 0.0); });
    to_kr_and_divide_opt();

    // Second RK stage at E + k/2, on the rows of the nonlinear response
    timed(pt.hnkO, [&] {
      hankel_spectral(HO, HankelInput{E_O.data(), K_O.data(), .5, nrO}, W_O.data(), nrNl, nqO, hcO, nullptr);
    });
    timed(pt.fft, [&] { spectra_to_time(W_O.data(), nrNl, nqO, Et_O.data(), ntO, fftO); });
    run_nonlinear_opt(dz);
    to_kr_and_divide_opt();

    timed(pt.lin, [&] { add_to(E_O.data(), K_O.data(), nO); });

    z = dz == stop_z-z ? stop_z : z+dz;
    iz = iz + 1;
    std::fill(neMax.begin(), neMax.end(), 0.0);

    // LinThread_opt
    timed(pt.lin, [&] { linear_step(E_O.data(), PO, gO, bandO, tf.opt_lin_start, dz); });

    stopped = end_of_step(wall0);
  }

  // THz stage: the THz field joins, JefThread_THz on nt_all, the external DC field is on.
  if (!stopped) std::printf(" --- Start propagation ---\n");
  while (!stopped) {
    const double wall0 = omp_get_wtime();
    pt = PhaseTimes{};
    dz = next_dz();
    const double stop_z = z < z_opt_end ? std::min(z_opt_end, *cfg.z_max_cm / c::Ldifr) : *cfg.z_max_cm / c::Ldifr;
    dz = std::min(dz, stop_z-z);
    std::printf(" Step %lld\n", iz);

    const std::uintmax_t imax_size = output_size(out / "res" / "Imax.dat");
    const std::uintmax_t energy_size = output_size(out / "res" / "Energy.dat");
    const double previous_z_flag = z_flag;
    std::unique_ptr<Snapshot> snap;
    int z_pos = 0;
    std::fill(Fl.begin(), Fl.end(), 0.0);
    if (z >= z_flag) {
      if ((z < c::snap_dense_begin / k0a0a0) || (z >= c::snap_dense_end / k0a0a0)) {
        z_flag = z_flag + c::snap_sparse / k0a0a0;
      } else {
        z_flag = z_flag + c::snap_dense / k0a0a0;
      }
      z_pos = static_cast<int>(z * k0a0a0 * 1e2);
      timed(pt.io, [&] { snap = open_snapshot(out, z_pos); });
    }
    // kw_THz: with every snapshot, or once per target of cfg.kw_z_cm (several targets passed in one step
    // give one file).
    bool kw_due = cfg.kw_z_cm.empty() ? static_cast<bool>(snap) : false;
    while (kw_next < cfg.kw_z_cm.size() && z * k0a0a0 >= cfg.kw_z_cm[kw_next]) {
      kw_due = true;
      ++kw_next;
    }
    if (kw_due) {
      timed(pt.io, [&] {
        const int kw_pos = static_cast<int>(z * k0a0a0 * 1e2);
        if (cfg.kw_format == KwFormat::Binary)
          write_kw_binary(kw_file(out, kw_pos, cfg.kw_format), E_T.data(), nrT, nqT, gT, bandT, z * k0a0a0);
        else
          write_kw_text(kw_file(out, kw_pos, cfg.kw_format), E_T.data(), nrT, nqT, gT, bandT);
      });
    }
    const bool fluence = static_cast<bool>(snap);
    // Distinguish the expensive full inverse Hankel from kw-only and ordinary steps in A/B logs.
    std::printf(" THz outputs: full_snapshot=%d kw_THz=%d\n", int(fluence), int(kw_due));

    // Ebuf = E_THz; HnkThread(E_THz, Ebuf) on the first `rows` rows.
    auto thz_to_r = [&](int rows) {
      timed(pt.hnkT, [&] {
        hankel_spectral(HT, HankelInput{E_T.data(), nullptr, 0.0, nrT}, B_T.data(), rows, nqT, hcT, nullptr);
      });
    };
    // Snapshot steps need all rows for the THz rows of IS and IO, which come before the optical rows;
    // otherwise only the rows of the nonlinear response, known after the optical diagnostics.
    if (fluence) {
      thz_to_r(nrT);
      timed(pt.io, [&] {
        radial_power(B_T.data(), nrT, nqT, gT, intSp);
        for (int q = 1; q < nqT; ++q) {
          const int itt = nqT + q;
          snap->is.f(bandT.fr[itt]).d(2.0 * intSp[q]).nl();
          snap->io.f(bandT.fr[itt]).d(B_T[q].real()).d(B_T[q].imag()).nl();
        }
      });
    }

    optical_diagnostics(snap.get());
    if (activeNO < referenceNO || !cfg.radial_plan_path.empty()) {
      const RadialObservation observation =
          observe_radial_field(gO, maxsq, Fl, Imax, E_O.data(), nrO, nqO, bandO, cfg.radial);
      const RadialAdaptationState radial_before_decision = radial_state;
      const RadialDecision decision =
          decide_radial_grid(roots, c::a0*c::Rmax*10, z*c::Ldifr, dz*c::Ldifr, observation,
                             cfg.radial, radial_state);
      const bool unsafe = decision.required_n > activeNO || decision.action == RadialAction::Grow ||
                          decision.action == RadialAction::FieldLost;
      fRadial.i(iz).d(z*c::Ldifr).i(activeNO).i(decision.required_n).d(decision.active_radius_mm)
          .d(observation.field_radius_mm).d(decision.required_radius_mm).d(decision.guard_mm)
          .d(decision.angular_walk_mm).d(decision.empirical_walk_mm).d(observation.tail_fraction)
          .d(observation.edge_fraction).i(unsafe ? static_cast<int>(RadialAction::FieldLost) : 0)
          .i(radial_state.generation).i(unsafe ? 1 : 0).nl();
      fRadial.flush();
      if (unsafe) {
        // This plane was not accepted. Preserve the previous empirical baseline so resume evaluates
        // the same one-step expansion instead of treating the rejected plane as already observed.
        radial_state = radial_before_decision;
        radial_state.field_lost = true;
        rollback_unaccepted_diagnostics(imax_size, energy_size, previous_z_flag, snap, z_pos);
        std::printf(" ERROR: frozen THz-stage optical grid has insufficient radial guard at z = %.15g cm; "
                    "stopping safely\n", z*c::Ldifr);
        stopped = true;
        status = RunStatus::Stopped;
        break;
      }
    }
    if (!fluence) thz_to_r(nrNl);

    // The Fortran window sets DC_Field once per step; the smooth profiles are sampled at the midpoint z + dz/2
    // in the second RK stage.
    const double z_dc2 = c::dc_profile == 4 ? z : z + 0.5 * dz;
    timed(pt.io, [&] {
      fDC.d(z * c::Ldifr).d(dc_field_kV(z * c::Ldifr)).d(dc_field_kV(z_dc2 * c::Ldifr)).nl();
      fDC.flush();
    });

    // First RK stage, field at z
    run_nonlinear(dz, z, 1);
    timed(pt.io, [&] { plasma_diagnostics(snap, z_pos, dc_field_kV(z * c::Ldifr)); });
    to_kr_and_divide();

    // Second RK stage at E + k/2: Ebuf = E_THz + .5*k_THz, Et = E + .5*k, on the rows of the nonlinear response
    timed(pt.hnkT, [&] {
      hankel_spectral(HT, HankelInput{E_T.data(), K_T.data(), .5, nrT}, B_T.data(), nrNl, nqT, hcT, nullptr);
    });
    timed(pt.hnkO, [&] {
      hankel_spectral(HO, HankelInput{E_O.data(), K_O.data(), .5, nrO}, W_O.data(), nrNl, nqO, hcO, nullptr);
    });
    timed(pt.fft, [&] { spectra_to_time(W_O.data(), nrNl, nqO, Et_O.data(), ntO, fftO); });
    run_nonlinear(dz, z_dc2, 2);
    to_kr_and_divide();

    timed(pt.lin, [&] {
      add_to(E_O.data(), K_O.data(), nO);
      add_to(E_T.data(), K_T.data(), nT);
    });

    z = dz == stop_z-z ? stop_z : z+dz;
    iz = iz + 1;
    std::fill(neMax.begin(), neMax.end(), 0.0);

    // LinThread
    timed(pt.lin, [&] {
      linear_step(E_T.data(), PT, gT, bandT, 0, dz);
      linear_step(E_O.data(), PO, gO, bandO, tf.opt_lin_start, dz);
    });

    stopped = end_of_step(wall0);
  }

  fImax.close();
  fNemax.close();
  fEnergy.close();
  fDen.close();
  fDC.close();
  fSnaps.close();
  fRadial.close();
  if (thz && status == RunStatus::Finished) {
    const auto path = kw_file(out, static_cast<int>(std::llround(z*k0a0a0*100)), cfg.kw_format);
    if (cfg.kw_format == KwFormat::Binary) write_kw_binary(path, E_T.data(), nrT, nqT, gT, bandT, z*k0a0a0);
    else write_kw_text(path, E_T.data(), nrT, nqT, gT, bandT);
  }
  // A finished optical-only run is itself a reusable THz seed. A finished THz run does not
  // need another very large checkpoint; THz checkpoints are written only for interrupted runs.
  if (!cfg.checkpoint_path.empty() && (status == RunStatus::Stopped || !thz)) {
    LoopState st;
    st.thz_start = cfg.thz_start_cm.value_or(-1);
    st.dc_z_ref = c::dc_sz_z0;
    st.prev_z_cm = prev_z_cm;
    st.prev_de = prev_de;
    st.qe = qe;
    st.iz = iz;
    st.clamped_total = clamped_total;
    st.z = z;
    st.z_flag = z_flag;
    st.Imax = Imax;
    st.ne_peak = ne_peak;
    st.ne_dz_max = cfg.ne_dz_max_cm2.value_or(0.0);
    st.stage = z < z_opt_end ? 0 : 1;
    st.kw_next = static_cast<int>(kw_next);
    st.kw_hash = kw_hash;
    st.radial = radial_state;
    st.radial.reference_n = referenceNO;
    st.radial.active_n = activeNO;
    write_checkpoint(cfg.checkpoint_path, sz, st, E_O, E_T);
    std::printf(" Checkpoint written to %s at step %lld, z = %.15g cm\n", path_string(cfg.checkpoint_path).c_str(),
                iz, z * c::Ldifr);
  }
  if (clamped_total > 0) std::printf(" Ionization-table lookups clamped: %lld\n", clamped_total);
  std::printf(" That's it %.15g\n", z);
  std::fflush(stdout);
  return status;
}

}  // namespace uppe
