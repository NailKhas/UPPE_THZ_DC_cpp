#include "affinity.hpp"

#include <omp.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <intrin.h>
#endif

namespace uppe {

#if defined(_WIN32)

namespace {

struct Slot {
  WORD group = 0;
  KAFFINITY mask = 0;
};

std::vector<Slot> g_slots;  // binding of OpenMP thread i; empty = not pinned

int lowest_bit(KAFFINITY m) {
  int b = 0;
  while (b < 64 && !((m >> b) & 1)) ++b;
  return b;
}

int popcount(KAFFINITY m) {
  int n = 0;
  for (; m; m &= m - 1) ++n;
  return n;
}

// Physical cores of all processor groups, ordered by group and by the first logical processor.
std::vector<Slot> physical_cores() {
  DWORD len = 0;
  GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
  if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || len == 0) return {};
  std::vector<char> buf(len);
  if (!GetLogicalProcessorInformationEx(RelationProcessorCore,
                                        reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data()), &len))
    return {};
  std::vector<Slot> cores;
  for (DWORD off = 0; off < len;) {
    const auto* e = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
    if (e->Size == 0) break;
    if (e->Relationship == RelationProcessorCore)
      for (WORD g = 0; g < e->Processor.GroupCount; ++g)
        if (e->Processor.GroupMask[g].Mask) cores.push_back({e->Processor.GroupMask[g].Group, e->Processor.GroupMask[g].Mask});
    off += e->Size;
  }
  std::sort(cores.begin(), cores.end(), [](const Slot& a, const Slot& b) {
    return a.group != b.group ? a.group < b.group : lowest_bit(a.mask) < lowest_bit(b.mask);
  });
  return cores;
}

// Logical processors, the first ones of every core, then the second ones (Hyper-Threading siblings), and so on.
std::vector<Slot> logical_processors(const std::vector<Slot>& cores) {
  std::vector<Slot> out;
  for (int k = 0;; ++k) {
    bool any = false;
    for (const Slot& c : cores) {
      int seen = 0;
      for (int b = 0; b < 64; ++b) {
        if (!((c.mask >> b) & 1)) continue;
        if (seen++ == k) {
          out.push_back({c.group, static_cast<KAFFINITY>(1) << b});
          any = true;
          break;
        }
      }
    }
    if (!any) break;
  }
  return out;
}

bool bind_current_thread(const Slot& s) {
  GROUP_AFFINITY ga{};
  ga.Group = s.group;
  ga.Mask = s.mask;
  return SetThreadGroupAffinity(GetCurrentThread(), &ga, nullptr) != 0;
}

}  // namespace

void setup_threads(bool threads_given, bool pin) {
  const std::vector<Slot> cores = physical_cores();
  const WORD ngroups = GetActiveProcessorGroupCount();
  const DWORD nlogical = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
  const int ncores = static_cast<int>(cores.size());
  const bool env_threads = std::getenv("OMP_NUM_THREADS") != nullptr;
  if (!threads_given && !env_threads && ncores > 0) omp_set_num_threads(ncores);
  const int nthreads = omp_get_max_threads();

  std::vector<int> cores_in_group(ngroups > 0 ? ngroups : 1, 0);
  for (const Slot& c : cores)
    if (c.group < cores_in_group.size()) ++cores_in_group[c.group];
  std::string per_group;
  for (std::size_t g = 0; g < cores_in_group.size(); ++g)
    per_group += (g ? "+" : "") + std::to_string(cores_in_group[g]);
  std::printf(" Processors: %d physical cores (%s in %u processor group%s), %lu logical\n", ncores, per_group.c_str(),
              static_cast<unsigned>(ngroups), ngroups == 1 ? "" : "s", static_cast<unsigned long>(nlogical));

  g_slots.clear();
  if (pin && ncores > 0) {
    std::vector<Slot> slots(nthreads);
    if (nthreads <= ncores) {
      for (int i = 0; i < nthreads; ++i)
        slots[i] = cores[static_cast<std::size_t>(static_cast<long long>(i) * ncores / nthreads)];
    } else {
      const std::vector<Slot> lps = logical_processors(cores);
      for (int i = 0; i < nthreads; ++i) slots[i] = lps[static_cast<std::size_t>(i) % lps.size()];
    }
    std::vector<int> ok(nthreads, 0);
#pragma omp parallel num_threads(nthreads)
    {
      const int t = omp_get_thread_num();
      if (t < nthreads) ok[t] = bind_current_thread(slots[t]) ? 1 : 0;
    }
    int failed = 0;
    for (int v : ok) failed += v == 0;
    if (failed == 0) g_slots = slots;
    std::vector<int> threads_in_group(cores_in_group.size(), 0);
    for (const Slot& s : slots)
      if (s.group < threads_in_group.size()) ++threads_in_group[s.group];
    std::string tg;
    for (std::size_t g = 0; g < threads_in_group.size(); ++g) tg += (g ? "+" : "") + std::to_string(threads_in_group[g]);
    if (failed == 0)
      std::printf(" Threads: %d (%s by processor group), pinned to %s\n", nthreads, tg.c_str(),
                  nthreads <= ncores ? "physical cores" : "logical processors");
    else
      std::printf(" WARNING: could not pin %d of %d threads (SetThreadGroupAffinity failed); threads are not pinned\n",
                  failed, nthreads);
  } else {
    std::printf(" Threads: %d, not pinned%s\n", nthreads,
                ngroups > 1 ? " (WARNING: Windows keeps them in one processor group)" : "");
  }
  std::fflush(stdout);
}

int check_affinity() {
  if (g_slots.empty()) return 0;
  const int n = static_cast<int>(g_slots.size());
  int fixed = 0;
#pragma omp parallel num_threads(n) reduction(+ : fixed)
  {
    const int t = omp_get_thread_num();
    if (t < n) {
      GROUP_AFFINITY cur{};
      if (!GetThreadGroupAffinity(GetCurrentThread(), &cur) || cur.Group != g_slots[t].group ||
          cur.Mask != g_slots[t].mask) {
        bind_current_thread(g_slots[t]);
        ++fixed;
      }
    }
  }
  return fixed;
}

const char* missing_cpu_feature() {
#if defined(__AVX2__)
  int r[4] = {0, 0, 0, 0};
  __cpuid(r, 0);
  const int max_leaf = r[0];
  __cpuid(r, 1);
  const bool osxsave = (r[2] >> 27) & 1;
  const bool avx = (r[2] >> 28) & 1;
  const bool fma = (r[2] >> 12) & 1;
  if (!avx || !osxsave) return "AVX";
  // The OS must save the YMM registers on context switches (XCR0 bits 1 and 2).
  if ((_xgetbv(0) & 6) != 6) return "AVX (not enabled by the OS)";
  if (max_leaf < 7) return "AVX2";
  __cpuidex(r, 7, 0);
  if (!((r[1] >> 5) & 1)) return "AVX2";
  if (!fma) return "FMA";
#endif
  return nullptr;
}

#else  // !_WIN32

void setup_threads(bool threads_given, bool pin) {
  (void)threads_given;
  (void)pin;
  std::printf(" Threads: %d\n", omp_get_max_threads());
  std::fflush(stdout);
}

int check_affinity() { return 0; }

const char* missing_cpu_feature() {
#if defined(__AVX2__) && (defined(__GNUC__) || defined(__clang__))
  __builtin_cpu_init();
  if (!__builtin_cpu_supports("avx2")) return "AVX2";
  if (!__builtin_cpu_supports("fma")) return "FMA";
#endif
  return nullptr;
}

#endif

}  // namespace uppe
