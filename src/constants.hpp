#pragma once

// Parameters of module FME_r (FME_r.f90). Expressions keep the Fortran operation order.
// Fortran default-real literals (single precision) are reproduced as static_cast<double>(...f).

namespace uppe {
namespace c {

// The Fortran value of pi is truncated; every derived grid depends on it, so it is kept.
inline constexpr double pi = 3.1415926536;
inline constexpr double h = 1.055e-34;
inline constexpr double el = -4.8e-10;
inline constexpr double me = 9.1e-28;
inline constexpr double cL = 29979245800.0;
inline constexpr double N0 = 2.7e19;

inline constexpr double tmin_THz = -2000.0;
inline constexpr double tmax_THz = 2000.0;



// Focal distance, cm; set at configure time with -DUPPE_FOCUS_CM=<cm> (the Fortran value is 75).
#ifndef UPPE_FOCUS_CM
#define UPPE_FOCUS_CM 75.0
#endif
inline constexpr double focus = UPPE_FOCUS_CM;
// Start distance of the propagation (the first step), cm; -DUPPE_ZSIC_CM=<cm> (the Fortran value is 56.25).
#ifndef UPPE_ZSIC_CM
#define UPPE_ZSIC_CM 56.25
#endif
inline double zsic = UPPE_ZSIC_CM;
inline constexpr double t1 = 44.0e-15;
inline constexpr double t0 = 30.0e-15;
inline constexpr double t00 = 20.4e-15;
inline constexpr double a00 = 0.3;
inline double a0 = a00 * (1 - zsic / focus);
inline constexpr double err = static_cast<double>(1e-12f);

inline constexpr double lmbd0 = 800e-7;
inline constexpr double lmbd1 = 400e-7;
inline constexpr double w0 = 2 * pi * cL / lmbd0;
inline constexpr double k0 = 2 * pi / lmbd0;
inline double Rmax = 0.9 / a0;
inline double Ldifr = k0 * a0 * a0;
inline constexpr double w1 = 2 * pi * cL / lmbd1;

inline constexpr double omega_max = 7 * w0 * t0;
inline constexpr double omega_max_THz = 90.e12 * t0 * 2. * pi;
inline constexpr double alpha_max = pi / 180.0 * 80.0;

inline constexpr double omega_collide = 5e12 * t0;

inline constexpr double n2 = 1.0e-19;

// Medium 1 (air): ionization potentials of N2 and O2, eV.
inline constexpr double WN2 = 15.5;
inline constexpr double WO2 = 12.2;

inline constexpr double WW0 = 6.e-3;

// External DC field profile along z; -DUPPE_DC_PROFILE=<id>.
//   0: constant 10 kV/cm;
//   1: dc_amp*(1/(1+exp(-dc_rate*(z-dc_z0))) - 1/2)*exp(-((z-dc_z0)/dc_width)^dc_order) kV/cm, z in cm;
//   2: dc_sg_amp*exp(-((z-dc_sg_z0)/dc_width)^dc_sg_order) kV/cm, z in cm;
//   3: dc_sin_amp*sin(z*2*pi*dc_sin_cycles/dc_sin_span) kV/cm, z in cm;
//   4: 10 kV/cm for dc_win_begin <= z < dc_win_end, 0 elsewhere (the Fortran f75 value);
//   5: dc_sz_amp*sin((z-dc_sz_z0)*2*pi*dc_sz_cycles/dc_sz_span) kV/cm, z in cm.
#ifndef UPPE_DC_PROFILE
#define UPPE_DC_PROFILE 4
#endif
inline constexpr int dc_profile = UPPE_DC_PROFILE;
static_assert(dc_profile >= 0 && dc_profile <= 5,
              "UPPE_DC_PROFILE must be 0 (constant), 1 (sigmoid window), 2 (super-Gaussian), 3 (sine), 4 (window) "
              "or 5 (shifted sine)");
inline constexpr double dc_win_begin = 71.0;
inline constexpr double dc_win_end = static_cast<double>(76.1f);
inline constexpr double dc_amp = 20.0;
inline constexpr double dc_rate = 5.0;
inline constexpr double dc_z0 = 20.373;
inline constexpr double dc_width = 3.0;
inline constexpr double dc_order = 10.0;
inline constexpr double dc_sg_z0 = 20.5;
inline constexpr double dc_sg_amp = 10.0;
inline constexpr double dc_sg_order = 8.0;
inline constexpr double dc_sin_amp = 15.0;
inline constexpr double dc_sin_cycles = 50.0;
inline constexpr double dc_sin_span = 3.0;
// Full-precision pi for the spatial sine phase (c::pi is the truncated Fortran value).
inline constexpr double dc_sin_pi = 3.14159265358979323846;
// Profile 5: 15*sin((z - z_ref)*2*pi/5) kV/cm, full period 5 cm.
inline constexpr double dc_sz_amp = 15.0;
inline double dc_sz_z0 = 0.0;
inline constexpr double dc_sz_cycles = 1.0;
inline constexpr double dc_sz_span = 5.0;

// The optical stage (no THz field, no DC field) runs up to opt_stage_end cm; the THz stage follows.
inline constexpr double opt_stage_end = 120.0;
// The first snapshot is due at snap_start cm. Spacing in the optical stage: snap_sparse cm below
// snap_dense_begin, snap_opt_dense cm from there on. In the THz stage: snap_dense cm for
// snap_dense_begin <= z < snap_dense_end, snap_sparse cm elsewhere.
inline double& snap_start = zsic;
inline constexpr double snap_sparse = 1.0;
inline constexpr double snap_opt_dense = 0.1;
inline constexpr double snap_dense = static_cast<double>(0.1f);
inline constexpr double snap_dense_begin = 60.0;
inline constexpr double snap_dense_end = 120.0;

// InitConsts reads indices 0..9998 of P_N2/P_O2 from N2.dat/O2.dat.
inline constexpr int ion_table_size = 9999;

}  // namespace c

// Grid sizes. The defaults are the Fortran parameters; tests use smaller grids.
struct Sizes {
  int nt_all = 1048576;
  int nR_first = 14000;  // initial value of nR, used by FirstStep
  int nR_opt = 6000;
  int nR_THz = 20000;
};

struct TimeFreq {
  int nt_all = 0, ntO = 0, ntT = 0;
  int nqO = 0, nqT = 0;  // number of stored non-negative frequencies (ntO/2, ntT/2)
  int ratio = 0;         // nt_all / ntO
  double tmin = 0, tmax = 0, dt = 0, dw = 0, wmax = 0, wmin = 0;
  double dt_THz = 0, dw_THz = 0, wmax_THz = 0, wmin_THz = 0;
  int opt_lin_start = 0;  // int(wmax_THz/dw): first optical bin above the centre propagated by LinThread
};

inline TimeFreq make_time_freq(int nt_all) {
  TimeFreq g;
  g.nt_all = nt_all;
  g.ntO = nt_all / 128;
  g.ntT = nt_all / 32;
  g.nqO = g.ntO / 2;
  g.nqT = g.ntT / 2;
  g.ratio = nt_all / g.ntO;
  g.tmin = c::tmin_THz * g.ntO / nt_all;
  g.tmax = c::tmax_THz * g.ntO / nt_all;
  g.dt = (g.tmax - g.tmin) / g.ntO;
  g.dw = 2 * c::pi / (g.tmax - g.tmin);
  g.wmax = (g.dw * g.ntO / 2 - g.dw);
  g.wmin = -g.dw * g.ntO / 2;
  g.dt_THz = (c::tmax_THz - c::tmin_THz) / g.ntT;
  g.dw_THz = 2 * c::pi / (c::tmax_THz - c::tmin_THz);
  g.wmax_THz = (g.dw_THz * g.ntT / 2 - g.dw_THz);
  g.wmin_THz = -g.dw_THz * g.ntT / 2;
  g.opt_lin_start = static_cast<int>(g.wmax_THz / g.dw);
  return g;
}

}  // namespace uppe
