#pragma once

namespace uppe {

// Placement of the OpenMP threads. A Windows process starts in one processor group (at most 64 logical
// processors, usually one socket of a two-socket server with Hyper-Threading), and its threads stay there unless
// they are assigned to another group explicitly; the OpenMP runtime does not do that.
//
// setup_threads: unless the thread count was given (--threads or OMP_NUM_THREADS), uses one thread per physical
// core of all processor groups; with pin, binds thread i to core floor(i*ncores/nthreads) (to single logical
// processors when there are more threads than cores). Prints a summary. Must run before the large arrays are
// allocated, so that their pages are first touched by threads on both sockets. Pinning works on Windows only;
// elsewhere only the summary is printed.
void setup_threads(bool threads_given, bool pin);

// Re-applies the binding of setup_threads to the threads of the current OpenMP team that lost it (a runtime that
// recreated its workers); returns how many were fixed. Does nothing without pinning.
int check_affinity();

// Name of an instruction set the build relies on (AVX2, FMA) that this CPU or OS lacks; nullptr if all are there.
const char* missing_cpu_feature();

}  // namespace uppe
