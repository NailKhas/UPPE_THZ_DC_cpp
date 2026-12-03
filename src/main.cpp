#include <omp.h>

#include <cmath>
#include <csignal>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

#include "affinity.hpp"
#include "blas.hpp"
#include "simulation.hpp"

namespace {

// Exit code of a run that stopped early and left a checkpoint to continue from (EX_TEMPFAIL).
constexpr int kExitContinue = 75;

volatile std::sig_atomic_t g_stop = 0;

// The first signal asks for a stop after the current step; a second one kills the process.
extern "C" void on_stop_signal(int sig) {
  g_stop = 1;
  std::signal(sig, SIG_DFL);
}

void usage() {
  std::printf(
      "Usage: uppe_thz_dc [options]\n"
      "  --z-max <cm>          stop once z reaches this distance (default: run until killed, as the Fortran code)\n"
      "  --threads <n>         number of OpenMP threads (default: OMP_NUM_THREADS or one per physical core)\n"
      "  --affinity cores|none cores: pin the threads to the cores of all processor groups (Windows, default);\n"
      "                        none: leave the placement to the OS\n"
      "  --threads-info        print the processors and the thread placement, then exit\n"
      "  --data-dir <dir>      directory with N2.dat and O2.dat (default: current directory)\n"
      "  --out-dir <dir>       directory for res/, SpSIC.dat and Incident.dat (default: current directory)\n"
      "  --checkpoint <file>   on an early stop (time limit, SIGINT/SIGTERM, --max-steps) save the state here\n"
      "  --resume <file>       continue from a checkpoint; res/Imax.dat, Nemax.dat, Energy.dat, Den.dat, DC.dat are appended to\n"
      "  --wall-limit-min <m>  stop before the run exceeds m minutes of wall time\n"
      "  --min-free-gb <g>     stop once less than g GB (1e9 bytes) are free on the disk of --out-dir\n"
      "  --max-steps <n>       stop after n z steps in total\n"
      "  --z0 <cm>             nonlinear start, from 0 to below focus (default 24.18)\n"
      "  --max-dz <cm>         cap adaptive z-step (default 0.1)\n"
      "  --ne-dz-max <cm^-2>   cap each step using the previous Ne_max: Ne_max*dz <= this value\n"
      "  --adaptive-radial     adapt the optical radius and point count before the THz stage\n"
      "  --radial-min-mm <mm>  minimum adaptive optical radius (default 4.5)\n"
      "  --radial-max-mm <mm>  maximum adaptive optical radius (default 9)\n"
      "  --radial-plan <file>  radial.dat from the optical survey; use its maximum need in the THz interval\n"
      "  --thz-start <cm>      enable THz/DC from this plane; default is optical only\n"
      "  --optical-seed <file> start THz from an optical checkpoint at --thz-start\n"
      "  --dc-z-ref <cm>       zero-phase plane of the 5 cm DC sine (default 0)\n"
      "  --thz-radius-mm <mm>  THz window radius (same radial spacing as optics)\n"
      "  --kw-z <a,b,...>      write res/kw_THz only at these z (cm, ascending, >= THz start), once each, on the first step\n"
      "                        with z >= the point (default: with every THz-stage snapshot)\n"
      "  --kw-format bin|text  res/kw_THz format: bin = Z<pos>.kwb, float32 |E|^2 (default), text = Fortran-like Z<pos>.dat\n"
      "  --nl-eps <x>          compute the nonlinear response only on the rows r with max_t E^2 > x*Imax, plus a margin\n"
      "                        (default 1e-12; 0 = on all rows)\n"
      "Exit code: 0 when --z-max is reached, %d when the run stopped early, 1 on error.\n",
      kExitContinue);
}

// Comma-separated numbers, e.g. "77,80,85".
std::vector<double> parse_list(const std::string& s, const std::string& opt) {
  std::vector<double> v;
  std::size_t begin = 0;
  while (true) {
    const std::size_t end = s.find(',', begin);
    const std::string tok = s.substr(begin, end == std::string::npos ? std::string::npos : end - begin);
    std::size_t used = 0;
    double x = 0.0;
    try {
      x = std::stod(tok, &used);
    } catch (const std::exception&) {
      used = 0;
    }
    if (tok.empty() || used != tok.size()) throw std::runtime_error(opt + ": bad number '" + tok + "'");
    v.push_back(x);
    if (end == std::string::npos) break;
    begin = end + 1;
  }
  return v;
}

}  // namespace

int main(int argc, char** argv) {
  if (const char* f = uppe::missing_cpu_feature()) {
    std::fprintf(stderr, "error: this build needs %s, which this CPU or OS does not support\n", f);
    return 1;
  }
  try {
    uppe::RunConfig cfg;
    bool threads_given = false;
    bool pin = true;
    bool threads_info = false;
    for (int a = 1; a < argc; ++a) {
      const std::string opt = argv[a];
      auto value = [&]() -> std::string {
        if (a + 1 >= argc) throw std::runtime_error("missing value for " + opt);
        return argv[++a];
      };
      if (opt == "--z0") {
        const double z0 = std::stod(value());
        if (!(z0 >= 0 && z0 < uppe::c::focus)) throw std::runtime_error("invalid --z0");
        uppe::c::zsic = z0;
        uppe::c::a0 = uppe::c::a00 * (1 - z0 / uppe::c::focus);
        uppe::c::Ldifr = uppe::c::k0 * uppe::c::a0 * uppe::c::a0;
        uppe::c::Rmax = 0.9 / uppe::c::a0;
      } else if (opt == "--max-dz") {
        cfg.max_dz_cm = std::stod(value());
      } else if (opt == "--ne-dz-max") {
        const double x = std::stod(value());
        if (!(x > 0.0 && std::isfinite(x))) throw std::runtime_error("--ne-dz-max must be finite and positive");
        cfg.ne_dz_max_cm2 = x;
      } else if (opt == "--adaptive-radial") {
        cfg.radial.enabled = true;
      } else if (opt == "--radial-min-mm") {
        cfg.radial.min_radius_mm = std::stod(value());
      } else if (opt == "--radial-max-mm") {
        cfg.radial.max_radius_mm = std::stod(value());
      } else if (opt == "--radial-plan") {
        cfg.radial_plan_path = value();
      } else if (opt == "--thz-start") {
        cfg.thz_start_cm = std::stod(value());
      } else if (opt == "--optical-seed") {
        cfg.seed_path = value();
      } else if (opt == "--dc-z-ref") {
        uppe::c::dc_sz_z0 = std::stod(value());
        if (!std::isfinite(uppe::c::dc_sz_z0)) throw std::runtime_error("invalid --dc-z-ref");
      } else if (opt == "--thz-radius-mm") {
        const double mm = std::stod(value());
        if (!(mm >= 9 && mm <= 1000)) throw std::runtime_error("THz radius must be 9..1000 mm");
        cfg.sizes.nR_THz = static_cast<int>(std::ceil(mm * cfg.sizes.nR_opt / 9.0));
      } else if (opt == "--z-max") {
        cfg.z_max_cm = std::stod(value());
      } else if (opt == "--threads") {
        const int n = std::stoi(value());
        if (n < 1) throw std::runtime_error("--threads must be positive");
        omp_set_num_threads(n);
        threads_given = true;
      } else if (opt == "--affinity") {
        const std::string v = value();
        if (v == "cores")
          pin = true;
        else if (v == "none")
          pin = false;
        else
          throw std::runtime_error("--affinity must be cores or none");
      } else if (opt == "--threads-info") {
        threads_info = true;
      } else if (opt == "--data-dir") {
        cfg.data_dir = value();
      } else if (opt == "--out-dir") {
        cfg.out_dir = value();
      } else if (opt == "--checkpoint") {
        cfg.checkpoint_path = value();
      } else if (opt == "--resume") {
        cfg.resume_path = value();
      } else if (opt == "--wall-limit-min") {
        const double m = std::stod(value());
        if (!(m > 0.0)) throw std::runtime_error("--wall-limit-min must be positive");
        cfg.wall_limit_s = m * 60.0;
      } else if (opt == "--min-free-gb") {
        const double g = std::stod(value());
        if (!(g > 0.0)) throw std::runtime_error("--min-free-gb must be positive");
        cfg.min_free_bytes = g * 1e9;
      } else if (opt == "--max-steps") {
        cfg.max_steps = std::stoll(value());
      } else if (opt == "--kw-z") {
        cfg.kw_z_cm = parse_list(value(), opt);
      } else if (opt == "--kw-format") {
        const std::string f = value();
        if (f == "bin")
          cfg.kw_format = uppe::KwFormat::Binary;
        else if (f == "text")
          cfg.kw_format = uppe::KwFormat::Text;
        else
          throw std::runtime_error("--kw-format must be bin or text");
      } else if (opt == "--nl-eps") {
        const double x = std::stod(value());
        if (!(x >= 0.0 && x < 1.0)) throw std::runtime_error("--nl-eps must be in [0, 1)");
        cfg.nl_eps = x;
      } else if (opt == "-h" || opt == "--help") {
        usage();
        return 0;
      } else {
        throw std::runtime_error("unknown option " + opt);
      }
    }
    const double reference_radius_mm = uppe::c::Rmax * uppe::c::a0 * 10.0;
    if (!(cfg.radial.min_radius_mm > 0.0 && cfg.radial.max_radius_mm >= cfg.radial.min_radius_mm &&
          cfg.radial.max_radius_mm <= reference_radius_mm * (1.0 + 1e-12)))
      throw std::runtime_error("adaptive radial radii must satisfy 0 < min <= max <= " +
                               std::to_string(reference_radius_mm) + " mm");
    std::signal(SIGINT, on_stop_signal);
    std::signal(SIGTERM, on_stop_signal);
    cfg.stop_flag = &g_stop;
    uppe::blas_init();
    uppe::setup_threads(threads_given, pin);
    if (threads_info) return 0;
    if (uppe::run_simulation(cfg) == uppe::RunStatus::Stopped) return kExitContinue;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
