#pragma once

#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <immintrin.h>
#define UPPE_HAS_MXCSR 1
#else
#define UPPE_HAS_MXCSR 0
#endif

namespace uppe::fp {

constexpr unsigned daz = 1u << 6, underflow_mask = 1u << 11, ftz = 1u << 15;
constexpr unsigned mode_mask = ftz | daz;
constexpr unsigned sticky_flags = 0x3fu;

inline int env_mode(const char* name) {
  // Read only before entering OpenMP. Never retain the CRT's environment pointer.
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
  const char* v = std::getenv(name);
#ifdef _MSC_VER
#pragma warning(pop)
#endif
  if (!v) return -1;
  if (std::strcmp(v, "0") == 0) return 0;
  if (std::strcmp(v, "1") == 0) return 1;
  throw std::invalid_argument(std::string(name) + " must be 0 or 1");
}

inline int ftz_mode(const char* name) {
  const int mode = env_mode(name);
  if (!UPPE_HAS_MXCSR && mode >= 0)
    throw std::invalid_argument(std::string(name) + " requires x86 MXCSR");
  return mode;
}

inline unsigned csr() noexcept {
#if UPPE_HAS_MXCSR
  return _mm_getcsr();
#else
  return 0;
#endif
}

class ScopedFtzDaz {
 public:
  explicit ScopedFtzDaz(int mode) noexcept : old_(csr()), changed_(mode >= 0) {
#if UPPE_HAS_MXCSR
    if (changed_) _mm_setcsr(mode == 1 ? old_ | mode_mask : old_ & ~mode_mask);
#endif
  }
  ~ScopedFtzDaz() noexcept {
#if UPPE_HAS_MXCSR
    if (changed_) _mm_setcsr(old_);
#endif
  }
  ScopedFtzDaz(const ScopedFtzDaz&) = delete;
  ScopedFtzDaz& operator=(const ScopedFtzDaz&) = delete;

 private:
  unsigned old_;
  bool changed_;
};

}  // namespace uppe::fp
